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
"""KL(teacher || student) over a full vocabulary, and its gradient, in one kernel per chunk of positions.

From the two fp32 logit matrices PyTorch takes two log-softmaxes, two exponentials, three more elementwise operations, a
sum and a conversion, each over 4 bytes x positions x vocabulary: more time than the matrix products the logits come
from. The kernel here reads each matrix twice (for the normalizers, then for the terms) and writes the gradient once.
"""

from __future__ import annotations

import torch

try:  # pragma: no cover - import guard
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _kl_kernel(ZS, ZT, KL, G, V, SCALE, GRAD: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        base = row.to(tl.int64) * V
        max_s, max_t, sum_s, sum_t = -1e30, -1e30, 0.0, 0.0
        for start in range(0, V, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            zs = tl.load(ZS + base + cols, mask=cols < V, other=-1e30)
            zt = tl.load(ZT + base + cols, mask=cols < V, other=-1e30)
            top_s, top_t = tl.maximum(max_s, tl.max(zs)), tl.maximum(max_t, tl.max(zt))
            sum_s = sum_s * tl.exp(max_s - top_s) + tl.sum(tl.exp(zs - top_s))
            sum_t = sum_t * tl.exp(max_t - top_t) + tl.sum(tl.exp(zt - top_t))
            max_s, max_t = top_s, top_t
        norm_s, norm_t = tl.log(sum_s), tl.log(sum_t)
        kl = 0.0
        for start in range(0, V, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            m = cols < V
            log_q = (tl.load(ZS + base + cols, mask=m, other=0.0) - max_s) - norm_s
            log_p = (tl.load(ZT + base + cols, mask=m, other=0.0) - max_t) - norm_t
            p = tl.exp(log_p)
            kl += tl.sum(tl.where(m, p * (log_p - log_q), 0.0))
            if GRAD:
                tl.store(G + base + cols, ((tl.exp(log_q) - p) * SCALE).to(G.dtype.element_ty), mask=m)
        tl.store(KL + row, kl)


def kl_terms(z_s: torch.Tensor, z_t: torch.Tensor, n: int, dtype: torch.dtype, need_grad: bool):
    """``(sum over the rows of KL(softmax(z_t) || softmax(z_s)), (q - p) / n in dtype or None)`` for fp32 logits
    [positions, vocabulary]. The logits may be overwritten."""
    if not (HAS_TRITON and z_s.is_cuda and z_s.dtype == z_t.dtype == torch.float32 and z_s.numel()):
        ls, lt = z_s.log_softmax(-1), z_t.log_softmax(-1)
        pt = lt.exp()
        total = (pt * (lt - ls)).sum()
        return total, ls.exp_().sub_(pt).div_(n).to(dtype) if need_grad else None
    rows, vocab = z_s.shape
    kl = torch.empty(rows, dtype=torch.float32, device=z_s.device)
    grad = torch.empty((rows, vocab), dtype=dtype, device=z_s.device) if need_grad else None
    _kl_kernel[(rows,)](
        z_s.contiguous(),
        z_t.contiguous(),
        kl,
        grad if need_grad else kl,
        vocab,
        1.0 / n,
        GRAD=need_grad,
        BLOCK=4096,
        num_warps=8,
    )
    return kl.sum(), grad
