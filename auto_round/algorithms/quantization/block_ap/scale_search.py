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
"""The scale of each group that rounds its weights with the least squared error.

The min/max scale never clips. At few bits a narrower grid that clips the largest weights of a group leaves a smaller
error, and Block-AP's training goes there step by step. ``--bap_scale_init search`` starts from it.
"""

from __future__ import annotations

import torch

try:  # pragma: no cover - import guard
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _scale_search_kernel(
        W, S0, Z, S, O, I, G, GS, LO, HI, FROM, STEP, N, ASYM: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr
    ):
        """Per group the multiple of S0 with the least squared rounding error."""
        rows = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
        g = tl.program_id(1)
        rmask = rows < O
        cols = tl.arange(0, BLOCK)
        s0 = tl.load(S0 + rows * G + g, mask=rmask, other=1.0)
        if ASYM:
            z = tl.load(Z + rows * G + g, mask=rmask, other=0.0)[:, None]
        least = tl.full([ROWS], 3.4e38, dtype=tl.float32)
        best = s0
        for t in range(0, N):
            s = s0 * (FROM + STEP * t)
            error = tl.zeros([ROWS], dtype=tl.float32)
            for start in range(0, GS, BLOCK):
                m = rmask[:, None] & (start + cols < GS)[None, :]
                w = tl.load(W + rows[:, None] * I + g * GS + start + cols[None, :], mask=m, other=0.0)
                if ASYM:
                    q = tl.minimum(tl.maximum(libdevice.rint(w / s[:, None]) + z, LO), HI) - z
                else:
                    q = tl.minimum(tl.maximum(libdevice.rint(w / s[:, None]), LO), HI)
                d = tl.where(m, q * s[:, None] - w, 0.0)
                error += tl.sum(d * d, axis=1)
            better = error < least
            least = tl.where(better, error, least)
            best = tl.where(better, s, best)
        tl.store(S + rows * G + g, best, mask=rmask)


@torch.no_grad()
def search_scale(w, s0, z, lo, hi, group_size, start=0.45, stop=1.05, steps=41):
    """``s0`` [out, groups] (signed) times the factor among ``steps`` in ``[start, stop]`` that rounds the fp32 ``w``
    [out, in] with the least squared error, group by group. ``z`` [out, groups]: the integer zero points, which stay
    (``None``: symmetric); ``lo``, ``hi``: the ends of the integer grid."""
    O, I = w.shape
    G, step = I // group_size, (stop - start) / (steps - 1)
    if HAS_TRITON and w.is_cuda:
        out = torch.empty_like(s0)
        block, rows = min(64, triton.next_power_of_2(group_size)), 16
        _scale_search_kernel[(triton.cdiv(O, rows), G)](
            w.contiguous(),
            s0.contiguous(),
            z.contiguous() if z is not None else s0,
            out,
            O,
            I,
            G,
            group_size,
            float(lo),
            float(hi),
            start,
            step,
            steps,
            ASYM=z is not None,
            BLOCK=block,
            ROWS=rows,
            num_warps=4,
        )
        return out
    groups, shift = w.view(O, G, group_size), 0 if z is None else z.unsqueeze(-1)
    least, out = torch.full_like(s0, float("inf")), s0.clone()
    for t in range(steps):
        s = s0 * (start + step * t)
        q = ((groups / s.unsqueeze(-1)).round() + shift).clamp(lo, hi) - shift
        error = (q * s.unsqueeze(-1) - groups).square().sum(-1)
        out, least = torch.where(error < least, s, out), torch.minimum(error, least)
    return out
