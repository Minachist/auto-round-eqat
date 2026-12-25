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
"""Right padding left out of the matrix products of a block.

Rows of one length hold the padding of the shorter conversations. In a causal decoder a token reaches only the ones
after it, so what comes after a row's last token in the loss changes neither the loss nor a gradient, but it costs as
much as any other token. The MLP takes the remaining tokens of a batch as one row; the quantized linears of the mixer
multiply only those and hand on zeros for the others, so that the mixer still sees rows of one length.
"""

from __future__ import annotations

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


class TokenPack:
    """The packing of one block. ``masks``: per calibration sample, 1 for the tokens in the loss, ``[1, tokens]``."""

    def __init__(self, block, masks: list):
        self.length = [int(m.shape[-1]) for m in masks]
        self.keep = [int(m.reshape(-1).nonzero()[-1]) + 1 if bool(m.any()) else 0 for m in masks]
        self.tokens = self.shape = None
        self.linears = []  # the quantized linears outside the MLP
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

    def attach(self, block, wrappers: list) -> None:
        """Pack the inputs of ``wrappers`` (the block's quantized linears) too, except the ones inside the MLP."""
        self._inside = {id(x) for m in self.mlps for x in m.modules()}
        self.linears = [w for w in wrappers if id(w) not in self._inside]

    def detach(self) -> None:
        self.linears = []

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

    @contextmanager
    def forward(self, samples, hidden_states):
        """One forward of the block on the rows of ``samples``."""
        self.tokens = self.index(samples, hidden_states.shape, hidden_states.device)
        self.shape = hidden_states.shape[:2]
        # a linear with inputs of another shape (an expert of a MoE: the rows routed to it) takes them as they are
        batch = None if self.tokens is None else (self.tokens, tuple(hidden_states.shape[:2]))
        for w in self.linears:
            w._tokens = batch
        try:
            yield
        finally:
            self.tokens = None
            for w in self.linears:
                w._tokens = None
