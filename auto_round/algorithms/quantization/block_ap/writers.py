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

With everything else in the block fixed, the block's output is linear in the weight ``V`` of a linear that adds to the
residual stream: ``out = rest + m V^T`` for its inputs ``m``. The squared error to the reference output is then a
quadratic form of ``V``, and one forward pass over the calibration rows gives its coefficients: with ``e`` the error
that the block still has,

    ``H = mean m^T m``,  ``C = V H + mean e^T m``.

Gradient steps only sample that form; :func:`descent.descend` minimizes it over the integers and scales themselves. It
starts from the trained ones and changes an integer only where that lowers the error, so a short training followed by
this reaches the error of a several times longer one. ``RIDGE`` keeps the weights from drifting off the original ones in
directions the rows say little about.

The attention's output projection comes first and the MLP's down projection last. The MLP that follows the former is
taken as constant for its step; the latter's form is exact.
"""

from __future__ import annotations

import torch

from auto_round.algorithms.quantization.block_ap.descent import descend
from auto_round.algorithms.quantization.block_ap.kernels import grid_range

#: The linears solved, by the last part of their names, in this order.
WRITERS = (("o_proj", "out_proj"), ("down_proj",))
#: Weight of ``|V - W|^2`` (``W``: the original weight) in units of the mean of ``diag H``.
RIDGE = 0.3
#: Passes of coordinate descent.
SWEEPS = 2
#: Share of the tokens in the sums: the tokens of a row are alike, and a solve sees all rows.
TOKEN_SHARE = 0.25


def find_writers(block, wrappers: list, hidden: int) -> list:
    """``(name, wrapper)`` of the block's quantized linears to solve, in the order to solve them."""
    known = {id(w) for w in wrappers}
    named = [(n, m) for n, m in block.named_modules() if id(m) in known and m.out_features == hidden]
    return [(n, m) for last in WRITERS for n, m in named if n.rpartition(".")[2] in last]


class WriterForm:
    """The quadratic form of one writer, summed over the batches of a pass through the block."""

    def __init__(self, wrapper):
        self.wrapper = wrapper
        device = wrapper.device
        self.H = torch.zeros(wrapper.in_features, wrapper.in_features, device=device)
        self.C = torch.zeros(wrapper.out_features, wrapper.in_features, device=device)
        self.totals = torch.zeros(2, dtype=torch.float64, device=device)  # tokens (their weight), squared error
        self._input = None
        self._hook = wrapper.register_forward_pre_hook(self._keep)

    def _keep(self, _module, args):
        self._input = args[0].detach()

    @torch.no_grad()
    def add(self, pred: torch.Tensor, ref: torch.Tensor, tokens: torch.Tensor, weight: torch.Tensor | None = None) -> None:
        """The batch just run: its output, its reference, the positions, flattened, of the tokens to count, and what
        each of them counts (``None``: the same)."""
        m, self._input = self._input, None
        m = m.reshape(-1, m.shape[-1])
        if m.shape[0] != tokens.numel():  # else the forward itself ran on these tokens only
            m = m.index_select(0, tokens)
        error = ref.reshape(-1, ref.shape[-1]).index_select(0, tokens).float()
        error -= pred.detach().reshape(-1, pred.shape[-1]).index_select(0, tokens).float()
        if weight is not None:
            root = weight.sqrt().unsqueeze(1)
            m, error = m.float() * root, error * root
        total = error.new_tensor(float(tokens.numel())) if weight is None else weight.sum()
        self.totals += torch.stack([total, error.square().sum()]).double()
        m = m.to(torch.bfloat16)
        torch.addmm(self.H, m.t(), m, out_dtype=torch.float32, out=self.H)
        torch.addmm(self.C, error.to(torch.bfloat16).t(), m, out_dtype=torch.float32, out=self.C)

    def reduce(self) -> None:
        """Sum over the torchrun ranks, each of which ran its own rows."""
        import torch.distributed as dist

        for t in (self.H, self.C, self.totals):
            dist.all_reduce(t)

    def close(self) -> None:
        self._hook.remove()

    @torch.no_grad()
    def solve(self, ridge: float = RIDGE, sweeps: int = SWEEPS) -> dict:
        """Move the wrapper to the solution. Returns its mean squared error before and after and the share of changed
        integers."""
        w = self.wrapper
        tokens, squared = self.totals.tolist()
        H, C = self.H.div_(tokens), self.C.div_(tokens)
        q0, scale = w.grid_state()
        spread = scale.repeat_interleave(w.group_size, dim=1)
        before = q0 * spread
        C += before @ H
        lam = ridge * H.diagonal().mean()

        def form(V):
            return float((((V @ H) - 2 * C) * V).sum(dtype=torch.float64))

        start = form(before)
        # the ridge joins the form for the descent only
        original = w.orig_layer.weight.to(H.device, torch.float32)
        diagonal = H.diagonal().clone()
        H.diagonal().add_(lam)
        C.add_(original, alpha=float(lam))
        zero = None if w.zero_point is None else w.zero_point.detach().round().clamp(0, w.qmax).contiguous()
        low, high = grid_range(w.bits, w.sym)
        q, _ = descend(before, H, C, scale, zero, low, high, w.group_size, sweeps, fit=True)
        # the scale as it is stored, then the integers once more for it
        scale = scale.to(w.scale_dtype).float()
        q, _ = descend(q * scale.repeat_interleave(w.group_size, dim=1), H, C, scale, zero, low, high, w.group_size, 1, fit=False)
        after = q * scale.repeat_interleave(w.group_size, dim=1)
        H.diagonal().copy_(diagonal)
        C.sub_(original, alpha=float(lam))
        width = w.out_features
        first = squared / tokens / width
        result = {
            "before": first,
            "after": first + (form(after) - start) / width,
            "changed": float((q != q0).float().mean()),
        }
        w.set_quantized(q, scale)
        self.H = self.C = None
        return result
