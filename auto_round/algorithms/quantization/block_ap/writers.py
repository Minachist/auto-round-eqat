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
"""The linears that write to a block's output, solved after the training (``solve_writers``).

The attention's output projection and the MLP's down projection add to the residual stream. For their inputs ``m_i`` and
the error ``e`` that the block still has, moving their weights ``V_i`` by ``D_i`` leaves

    ``e' = e - sum_i m_i D_i^T``,

so the squared error to the reference output is a quadratic form of the weights, and one forward pass over the
calibration rows gives all of its coefficients: ``H_ij = mean m_i^T m_j`` and ``G_i = mean e^T m_i``. (The MLP's reaction
to a change of the attention's output is left out.) Gradient steps only sample that form; :func:`descent.descend`
minimizes it over the integers and scales themselves, one linear after the other, each seeing what the others did. It
starts from the trained state and changes an integer only where that lowers the error, so a short training followed by
this reaches the error of a several times longer one. ``RIDGE`` keeps the weights from drifting off the original ones in
directions the rows say little about.
"""

from __future__ import annotations

import torch

from auto_round.algorithms.quantization.block_ap.descent import descend
from auto_round.algorithms.quantization.block_ap.kernels import grid_range

#: The linears solved, by the last part of their names, in this order.
WRITERS = (("o_proj", "out_proj"), ("down_proj",))
#: Weight of ``|V - W|^2`` (``W``: the original weight) in units of the mean of ``diag H``.
RIDGE = 0.3
#: Turns that every linear gets, and passes of coordinate descent in each.
ROUNDS, SWEEPS = 2, 2
#: Share of the tokens in the sums: the tokens of a row are alike, and a solve sees all rows.
TOKEN_SHARE = 0.25


def find_writers(block, wrappers: list, hidden: int) -> list:
    """``(name, wrapper)`` of the block's quantized linears to solve, in the order to solve them."""
    known = {id(w) for w in wrappers}
    named = [(n, m) for n, m in block.named_modules() if id(m) in known and m.out_features == hidden]
    return [(n, m) for last in WRITERS for n, m in named if n.rpartition(".")[2] in last]


def _add_product(total: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> None:
    torch.addmm(total, a.t(), b, out_dtype=torch.float32, out=total)


class WritersForm:
    """The quadratic form of ``wrappers``, which all write to the block's output, summed over the batches of a pass."""

    def __init__(self, wrappers: list):
        self.wrappers = list(wrappers)
        device, sizes = wrappers[0].device, [w.in_features for w in wrappers]
        zeros = lambda *shape: torch.zeros(*shape, device=device)  # noqa: E731
        self.H = {(i, j): zeros(sizes[i], sizes[j]) for i in range(len(sizes)) for j in range(i, len(sizes))}
        self.G = [zeros(w.out_features, w.in_features) for w in wrappers]
        self.totals = torch.zeros(2, dtype=torch.float64, device=device)  # tokens (their weight), squared error
        self._inputs = [None] * len(wrappers)
        self._hooks = [w.register_forward_pre_hook(self._keep(i)) for i, w in enumerate(wrappers)]

    def _keep(self, index):
        def hook(_module, args):
            self._inputs[index] = args[0].detach()

        return hook

    @torch.no_grad()
    def add(self, pred: torch.Tensor, ref: torch.Tensor, tokens: torch.Tensor, weight: torch.Tensor | None = None) -> None:
        """The batch just run: its output, its reference, the positions, flattened, of the tokens to count, and what
        each of them counts (``None``: the same)."""
        root = None if weight is None else weight.sqrt().unsqueeze(1)
        inputs = []
        for m in self._inputs:
            m = m.reshape(-1, m.shape[-1])
            if m.shape[0] != tokens.numel():  # else the forward itself ran on these tokens only
                m = m.index_select(0, tokens)
            inputs.append((m if root is None else m.float() * root).to(torch.bfloat16))
        self._inputs = [None] * len(self.wrappers)
        error = ref.reshape(-1, ref.shape[-1]).index_select(0, tokens).float()
        error -= pred.detach().reshape(-1, pred.shape[-1]).index_select(0, tokens).float()
        if root is not None:
            error *= root
        total = error.new_tensor(float(tokens.numel())) if weight is None else weight.sum()
        self.totals += torch.stack([total, error.square().sum()]).double()
        error = error.to(torch.bfloat16)
        for (i, j), H in self.H.items():
            _add_product(H, inputs[i], inputs[j])
        for m, G in zip(inputs, self.G):
            _add_product(G, error, m)

    def reduce(self) -> None:
        """Sum over the torchrun ranks, each of which ran its own rows."""
        import torch.distributed as dist

        for t in (*self.H.values(), *self.G, self.totals):
            dist.all_reduce(t)

    def close(self) -> None:
        for hook in self._hooks:
            hook.remove()

    def _between(self, i: int, j: int) -> torch.Tensor:
        return self.H[i, j] if i <= j else self.H[j, i].t()

    @torch.no_grad()
    def solve(self, ridge: float = RIDGE, rounds: int = ROUNDS, sweeps: int = SWEEPS) -> dict:
        """Move the wrappers to the solution. Returns the block's mean squared error before and, by the form, after,
        and the share of changed integers per wrapper."""
        tokens, squared = self.totals.tolist()
        for t in (*self.H.values(), *self.G):
            t.div_(tokens)
        count = len(self.wrappers)
        states = [w.grid_state() for w in self.wrappers]  # integers (minus the zero point), signed scales
        first = [q for q, _ in states]
        start = [q * _spread(s, w) for w, (q, s) in zip(self.wrappers, states)]
        now = [v.clone() for v in start]
        zeros = [
            None if w.zero_point is None else w.zero_point.detach().round().clamp(0, w.qmax).contiguous()
            for w in self.wrappers
        ]
        for turn in range(rounds):
            for i, w in enumerate(self.wrappers):
                H = self.H[i, i].clone()
                C = start[i] @ H + self.G[i]
                for j in range(count):
                    if j != i:
                        C -= (now[j] - start[j]) @ self._between(j, i)
                lam = ridge * H.diagonal().mean()
                H.diagonal().add_(lam)
                C.add_(w.orig_layer.weight.to(H.device, torch.float32), alpha=float(lam))
                scale = states[i][1]
                grid = (*grid_range(w.bits, w.sym), w.group_size)
                q, _ = descend(now[i], H, C, scale, zeros[i], *grid, sweeps, fit=True)
                if turn == rounds - 1:  # the scale as it is stored, then the integers once more for it
                    scale = scale.to(w.scale_dtype).float()
                    q, _ = descend(q * _spread(scale, w), H, C, scale, zeros[i], *grid, 1, fit=False)
                states[i], now[i] = (q, scale), q * _spread(scale, w)
        moved = [b - a for a, b in zip(start, now)]
        gain = sum(2 * _dot(d, G) for d, G in zip(moved, self.G))
        gain -= sum(_dot(moved[i] @ self._between(i, j), moved[j]) for i in range(count) for j in range(count))
        for w, (q, scale) in zip(self.wrappers, states):
            w.set_quantized(q, scale)
        width = self.wrappers[0].out_features
        self.H = self.G = None
        return {
            "before": squared / tokens / width,
            "after": squared / tokens / width - gain / width,
            "changed": [float((q != q0).float().mean()) for q0, (q, _) in zip(first, states)],
        }


def _spread(scale: torch.Tensor, wrapper) -> torch.Tensor:
    return scale.repeat_interleave(wrapper.group_size, dim=1)


def _dot(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a * b).sum(dtype=torch.float64))
