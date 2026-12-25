# Copyright (c) 2026 Minachist
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tokens left out of the matrix products of a block: right padding, and tokens that a training step does not use.

Rows of one length hold the padding of the shorter conversations. In a causal decoder a token reaches only the ones
after it, so what comes after a row's last token in the loss changes neither the loss nor a gradient, but it costs as
much as any other token. The MLP takes the remaining tokens of a batch as one row; the quantized linears of the mixer
multiply only those and hand on zeros for the others, so that the mixer still sees rows of one length.

The tokens of a row are also alike: the block loss of a quarter of them gives almost the update that all of them give
(``share``). A training step then draws its loss tokens, and only what reaches them is computed: the MLP and the mixer's
linears whose output at a token stays at that token (queries, gates, the output projection) run on the drawn tokens; the
linears that later tokens look back on (keys, values, the inputs of a linear attention's state) run on all real ones.
:func:`context_linears` tells the two kinds apart by following the gradient of one token's output.

A MoE block whose decoder layer takes several rows joined along the tokens (``supports_row_tokens``) gets the drawn
tokens as :class:`RowTokens` and hands back their outputs alone: only the mixers run on whole rows, so the experts and
the exchange between the ranks see the drawn tokens and nothing else.
"""

from __future__ import annotations

import itertools
import types
from contextlib import contextmanager

import torch

#: Below this share of padding in a batch the tokens stay as they are (gathering and scattering cost a little).
LEAST_PADDING = 0.03


def _packed_mlp(self, hidden_states):
    tokens = self._bap_pack.tokens
    run = type(self).forward
    shape = hidden_states.shape
    if tokens is None or shape[:2] != self._bap_pack.shape:
        return run(self, hidden_states)
    kept = hidden_states.reshape(-1, shape[-1]).index_select(0, tokens)
    out = run(self, kept.unsqueeze(0)).squeeze(0)
    return out.new_zeros(shape[0] * shape[1], out.shape[-1]).index_copy(0, tokens, out).view(*shape[:2], -1)


def draw_evenly(probability: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """A random subset, as a mask, that takes entry ``i`` with ``probability[i]`` (<= 1) and is spread evenly along the
    entries: systematic sampling, one entry for each unit of the cumulated probabilities."""
    start = torch.rand((), dtype=torch.float64, device=probability.device, generator=generator)
    count = (probability.double().cumsum(0) + start).floor()
    return torch.diff(count, prepend=count.new_zeros(1)) >= 1


def proportional(weight: torch.Tensor, share: float) -> torch.Tensor:
    """Probabilities (<= 1) in proportion to ``weight`` whose sum is ``share`` x the number of entries."""
    p = (weight * (share / weight.mean())).clamp(max=1.0)
    for _ in range(3):  # what the capped entries cannot take goes to the others
        free = p < 1
        rest = share * p.numel() - (~free).sum()
        p = torch.where(free, p * (rest / (p * free).sum().clamp_min(1e-9)), p).clamp(max=1.0)
    return p.clamp_min(1e-4)


class RowTokens:
    """The drawn tokens of a forward on joined rows. ``positions``: where they are in the joined row, ascending."""

    def __init__(self, positions: torch.Tensor, row_lengths: list, linears: list):
        self.positions, self._linears = positions, linears
        ends = list(itertools.accumulate(row_lengths))
        cuts = [0, *torch.searchsorted(positions, torch.tensor(ends, device=positions.device)).tolist()]
        self._rows = [
            (positions[a:b] - (end - n), (1, n)) for a, b, end, n in zip(cuts, cuts[1:], ends, row_lengths)
        ]

    @contextmanager
    def mixer(self, row: int):
        """The mixer of row ``row`` runs inside this: its linears whose output stays at its token take the drawn ones."""
        for w in self._linears:
            w._tokens = self._rows[row]
        try:
            yield
        finally:
            for w in self._linears:
                w._tokens = None

    def take(self, *tensors) -> list:
        """The drawn tokens of ``tensors`` [1, tokens, ...]."""
        return [t.index_select(1, self.positions.to(t.device)) for t in tensors]


def context_linears(block, wrappers: list, forward, units: list | None = None) -> set:
    """``id`` of the ``wrappers`` whose output at one token reaches the block's output at another one.

    ``forward()`` runs the block on one sample, ``[1, tokens, hidden]``. The gradient of one token's output is followed
    back to every wrapper's output; it leaves zeros at the tokens that do not matter to it. ``units``: everything that
    collects a weight gradient in the block, when that is more than the wrappers."""
    seen, hooks = {}, []

    def keep(module, _args, out):
        if out.requires_grad:
            out.register_hook(lambda grad: seen.__setitem__(id(module), grad.detach().flatten(0, -2).any(-1)))

    for w in wrappers:
        hooks.append(w.register_forward_hook(keep))
    try:
        with torch.enable_grad():
            out = forward()
        at = out.shape[1] // 2
        out[0, at].float().sum().backward()
    finally:
        for hook in hooks:
            hook.remove()
        for w in wrappers if units is None else units:
            w.begin_step()  # the weight gradients of this pass are not the training's
        for param in block.parameters():
            param.grad = None
    context = set()
    for w in wrappers:
        reached = seen.get(id(w))
        if reached is None or reached.numel() != out.shape[1]:
            context.add(id(w))  # not on the way, or rows of another shape: takes its inputs as they are
        elif bool(reached[:at].any()) or bool(reached[at + 1 :].any()):
            context.add(id(w))
    return context


class TokenPack:
    """The packing of one block. ``masks``: per calibration sample, 1 for the tokens in the loss, ``[1, tokens]``.
    ``share``: of them, how many a training step's loss takes (:meth:`draw`)."""

    def __init__(self, block, masks: list, share: float = 1.0, seed: int = 0):
        self.length = [int(m.shape[-1]) for m in masks]
        self.keep = [int(m.reshape(-1).nonzero()[-1]) + 1 if bool(m.any()) else 0 for m in masks]
        self.masks, self.loss_share, self.seed = masks, float(share), seed
        self.counted = [int(torch.count_nonzero(m)) for m in masks]  # the tokens in the loss, per sample
        self.tokens = self.shape = None
        self.linears = []  # the quantized linears outside the MLP that need every real token
        self.local = []  # and those that run on the loss tokens alone
        self.drawn = None  # the loss tokens of the next forward
        self.level = None  # the mean importance of the tokens of the first draw
        self.over_ranks = None  # torchrun: sums a tensor over the ranks in place (each draws for itself)
        self._generator = None
        self.mlps = [
            m for m in block.children() if type(m).__name__.endswith("MLP") and "forward" not in m.__dict__
        ]
        self._inside = {id(x) for m in self.mlps for x in m.modules()}
        for m in self.mlps:
            m._bap_pack = self
            m.forward = types.MethodType(_packed_mlp, m)

    @property
    def share(self) -> float:
        """The tokens after a sample's last one in the loss, as a share of all."""
        return 1 - sum(self.keep) / max(1, sum(self.length))

    def attach(self, block, wrappers: list, context: set | None = None) -> None:
        """Pack the inputs of ``wrappers`` (the block's quantized linears) too, except the ones inside the MLP.
        ``context``: the ones that need every real token (:func:`context_linears`); ``None``: all."""
        self._inside = {id(x) for m in self.mlps for x in m.modules()}
        outside = [w for w in wrappers if id(w) not in self._inside]
        self.linears = [w for w in outside if context is None or id(w) in context]
        self.local = [w for w in outside if not (context is None or id(w) in context)]

    def start(self, seed: int) -> None:
        """The draws of a block's training start here."""
        self.seed, self._generator, self.level = seed, None, None

    def detach(self) -> None:
        self.linears, self.local, self.drawn = [], [], None

    def close(self) -> None:
        self.detach()
        for m in self.mlps:
            m.__dict__.pop("forward", None)
            m.__dict__.pop("_bap_pack", None)

    def index(self, samples, shape, device):
        """Positions, in the batch of ``samples`` flattened to tokens, of the tokens to compute; ``None``: all."""
        if len(shape) != 3 or shape[0] != len(samples) or any(self.length[i] != shape[1] for i in samples):
            return None
        keep = [self.keep[i] for i in samples]
        if sum(keep) > (1 - LEAST_PADDING) * shape[0] * shape[1] or not any(keep):
            return None
        rows = [torch.arange(b * shape[1], b * shape[1] + k) for b, k in enumerate(keep)]
        tokens = torch.cat(rows)
        if torch.device(device).type == "cuda":
            tokens = tokens.pin_memory()
        return tokens.to(device, non_blocking=True)

    def draw(self, samples, device, share: float | None = None, importance: torch.Tensor | None = None) -> torch.Tensor:
        """Draw the loss tokens of the next forward, a forward of ``samples``: a ``share`` of their tokens in the loss,
        spread evenly along the rows. Returns the weight of every token of the batch, flattened (0: not drawn), so that
        the weighted sum of the errors estimates the sum over all tokens in the loss.

        ``importance`` [tokens of the batch]: what a token's error counts, in any unit (the first draw sets it). The
        tokens are then drawn in proportion to it; the ones that count the most are always taken."""
        share = self.loss_share if share is None else share
        if self._generator is None:
            self._generator = torch.Generator(device).manual_seed(self.seed)
        mask = torch.cat([self.masks[i].reshape(-1) for i in samples]).to(device, non_blocking=True) != 0
        valid = mask.nonzero().squeeze(1)
        counts = None
        if importance is not None:
            counts = importance.to(device).index_select(0, valid)
            if self.level is None:  # one constant for the block's whole training, the same on every rank
                seen = torch.stack([counts.sum().double(), counts.new_tensor(float(counts.numel())).double()])
                if self.over_ranks is not None:
                    self.over_ranks(seen)
                self.level = float(seen[0] / seen[1].clamp_min(1))
            counts = counts / self.level
        if share >= 1:
            self.drawn = valid
            weight = mask.float() if counts is None else torch.zeros(mask.shape, device=device).index_copy_(0, valid, counts)
            return weight
        if counts is None:
            probability = torch.full(valid.shape, share, device=device)
        else:
            probability = proportional(counts, share)
        taken = draw_evenly(probability, self._generator)
        if not bool(taken.any()):
            taken[:1] = True  # a batch of a few tokens
        self.drawn = valid[taken]
        weight = 1 / probability[taken] if counts is None else counts[taken] / probability[taken]
        return torch.zeros(mask.shape, device=device).index_copy_(0, self.drawn, weight)

    def row_means(self, samples, device) -> torch.Tensor:
        """For the tokens of ``samples`` joined along them: 1 / the number of tokens in the loss of the token's row."""
        each = torch.tensor([1 / max(1, self.counted[i]) for i in samples])
        return each.repeat_interleave(torch.tensor([self.length[i] for i in samples])).to(device, non_blocking=True)

    def take_rows(self, row_lengths) -> RowTokens:
        """The tokens drawn for a forward on joined rows of ``row_lengths``."""
        drawn, self.drawn = self.drawn, None
        return RowTokens(drawn, list(row_lengths), self.local)

    @contextmanager
    def forward(self, samples, hidden_states):
        """One forward of the block on the rows of ``samples``."""
        drawn, self.drawn = self.drawn, None
        real = self.index(samples, hidden_states.shape, hidden_states.device)
        self.shape = hidden_states.shape[:2]
        self.tokens = real if drawn is None else drawn
        # a linear with inputs of another shape (an expert of a MoE: the rows routed to it) takes them as they are
        shape = tuple(hidden_states.shape[:2])
        for w in self.linears:
            w._tokens = None if real is None else (real, shape)
        for w in self.local:
            w._tokens = None if self.tokens is None else (self.tokens, shape)
        try:
            yield
        finally:
            self.tokens = None
            for w in self.linears + self.local:
                w._tokens = None
