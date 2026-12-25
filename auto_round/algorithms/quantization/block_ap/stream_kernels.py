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
"""Fused kernels for what works on the whole residual stream, one read and one write per pass.

Qwen4 carries ``C`` = 4 streams of ``N`` = 2048 channels (hyper connections); every elementwise step on them moves four
times the data of an ordinary residual, and eager PyTorch takes one kernel per step.

``mix(logits, x, C)``
    ``mean_c(sigmoid(logits_c) * x_c)``: what a sublayer reads.
``inject(stream, y, weights)``
    ``stream_c + y * weights_c``: how its output ``y`` goes back.
``row_mse(pred, ref, row_lengths)``
    the mean squared error of every joined row, in fp32.

The arithmetic is fp32 inside a kernel with eager's roundings to bf16 in the forward passes; the backward passes round
once, where eager rounds at every step. Without CUDA or Triton they fall back to the PyTorch operations.
"""

from __future__ import annotations

import types

import torch

try:  # pragma: no cover - import guard
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _mix_kernel(L, X, Y, n_rows, N, C: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr):
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = (rows < n_rows)[:, None] & (cols < N)[None, :]
        at = rows.to(tl.int64)[:, None] * (C * N) + cols[None, :]
        acc = tl.zeros((ROWS, BLOCK), dtype=tl.float32)
        for c in tl.static_range(C):
            s = 1.0 / (1.0 + tl.exp(-tl.load(L + at + c * N, mask=m, other=0.0).to(tl.float32)))
            x = tl.load(X + at + c * N, mask=m, other=0.0).to(tl.float32)
            acc += (s.to(Y.dtype.element_ty).to(tl.float32) * x).to(Y.dtype.element_ty).to(tl.float32)
        tl.store(Y + rows.to(tl.int64)[:, None] * N + cols[None, :], (acc / C).to(Y.dtype.element_ty), mask=m)

    @triton.jit
    def _mix_bwd_kernel(G, L, X, DL, DX, n_rows, N, C: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr):
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = (rows < n_rows)[:, None] & (cols < N)[None, :]
        at = rows.to(tl.int64)[:, None] * (C * N) + cols[None, :]
        g = tl.load(G + rows.to(tl.int64)[:, None] * N + cols[None, :], mask=m, other=0.0).to(tl.float32) / C
        for c in tl.static_range(C):
            s = 1.0 / (1.0 + tl.exp(-tl.load(L + at + c * N, mask=m, other=0.0).to(tl.float32)))
            x = tl.load(X + at + c * N, mask=m, other=0.0).to(tl.float32)
            tl.store(DX + at + c * N, (g * s).to(DX.dtype.element_ty), mask=m)
            tl.store(DL + at + c * N, (g * x * (s * (1.0 - s))).to(DL.dtype.element_ty), mask=m)

    @triton.jit
    def _inject_kernel(H, Y, W, OUT, n_rows, N, C: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr):
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        rmask = rows < n_rows
        m = rmask[:, None] & (cols < N)[None, :]
        r64 = rows.to(tl.int64)
        at = r64[:, None] * (C * N) + cols[None, :]
        y = tl.load(Y + r64[:, None] * N + cols[None, :], mask=m, other=0.0).to(tl.float32)
        for c in tl.static_range(C):
            w = tl.load(W + r64 * C + c, mask=rmask, other=0.0).to(tl.float32)
            h = tl.load(H + at + c * N, mask=m, other=0.0).to(tl.float32)
            part = (y * w[:, None]).to(OUT.dtype.element_ty).to(tl.float32)
            tl.store(OUT + at + c * N, (h + part).to(OUT.dtype.element_ty), mask=m)

    @triton.jit
    def _inject_bwd_kernel(G, Y, W, DY, DW, n_rows, N, C: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr):
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        cols = tl.arange(0, BLOCK)
        rmask = rows < n_rows
        m = rmask[:, None] & (cols < N)[None, :]
        r64 = rows.to(tl.int64)
        at = r64[:, None] * (C * N) + cols[None, :]
        y = tl.load(Y + r64[:, None] * N + cols[None, :], mask=m, other=0.0).to(tl.float32)
        dy = tl.zeros((ROWS, BLOCK), dtype=tl.float32)
        for c in tl.static_range(C):
            w = tl.load(W + r64 * C + c, mask=rmask, other=0.0).to(tl.float32)
            g = tl.load(G + at + c * N, mask=m, other=0.0).to(tl.float32)
            dy += g * w[:, None]
            tl.store(DW + r64 * C + c, tl.sum(g * y, axis=1).to(DW.dtype.element_ty), mask=rmask)
        tl.store(DY + r64[:, None] * N + cols[None, :], dy.to(DY.dtype.element_ty), mask=m)

    @triton.jit
    def _mse_kernel(P, R, S, n_rows, N, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        total = 0.0
        for start in range(0, N, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            m = (cols < N) & (row < n_rows)
            at = row.to(tl.int64) * N + cols
            d = tl.load(P + at, mask=m, other=0.0).to(tl.float32) - tl.load(R + at, mask=m, other=0.0).to(tl.float32)
            total += tl.sum(d * d)
        tl.store(S + row, total)

    @triton.jit
    def _mse_bwd_kernel(P, R, K, DP, N, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        k = tl.load(K + row)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = cols < N
        at = row.to(tl.int64) * N + cols
        d = tl.load(P + at, mask=m, other=0.0).to(tl.float32) - tl.load(R + at, mask=m, other=0.0).to(tl.float32)
        tl.store(DP + at, (d * k).to(DP.dtype.element_ty), mask=m)


#: a multiply-add would skip the rounding to bf16 between eager's product and its sum
_AS_EAGER = dict(enable_fp_fusion=False)


def _dense(t: torch.Tensor, *shape) -> torch.Tensor:
    t = t.reshape(*shape)
    return t if t.is_contiguous() else t.contiguous()


def _tile(n: int) -> dict:
    return dict(ROWS=2, BLOCK=1024 if n % 1024 == 0 else min(1024, triton.next_power_of_2(n)), num_warps=4)


def _grid(rows: int, n: int, tile: dict) -> tuple[int, int]:
    return triton.cdiv(rows, tile["ROWS"]), triton.cdiv(n, tile["BLOCK"])


class _Mix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, x, count):
        n = x.shape[-1] // count
        lo, xs = _dense(logits, -1, count * n), _dense(x, -1, count * n)
        out = torch.empty(lo.shape[0], n, dtype=x.dtype, device=x.device)
        tile = _tile(n)
        _mix_kernel[_grid(lo.shape[0], n, tile)](lo, xs, out, lo.shape[0], n, C=count, **tile, **_AS_EAGER)
        ctx.save_for_backward(lo, xs)
        ctx.shape, ctx.count = x.shape, count
        return out.view(*x.shape[:-1], n)

    @staticmethod
    def backward(ctx, g):
        lo, xs = ctx.saved_tensors
        n = g.shape[-1]
        dl, dx = torch.empty_like(lo), torch.empty_like(xs)
        tile = _tile(n)
        _mix_bwd_kernel[_grid(lo.shape[0], n, tile)](
            _dense(g, -1, n), lo, xs, dl, dx, lo.shape[0], n, C=ctx.count, **tile
        )
        return dl.view(ctx.shape), dx.view(ctx.shape), None


class _Inject(torch.autograd.Function):
    @staticmethod
    def forward(ctx, stream, y, weights):
        n, count = y.shape[-1], weights.shape[-1]
        h, ys, w = _dense(stream, -1, count * n), _dense(y, -1, n), _dense(weights, -1, count)
        out = torch.empty_like(h)
        tile = _tile(n)
        _inject_kernel[_grid(h.shape[0], n, tile)](h, ys, w, out, h.shape[0], n, C=count, **tile, **_AS_EAGER)
        ctx.save_for_backward(ys, w)
        ctx.shapes = (y.shape, weights.shape)
        return out.view(stream.shape)

    @staticmethod
    def backward(ctx, g):
        ys, w = ctx.saved_tensors
        n, count = ys.shape[-1], w.shape[-1]
        dy, dw = torch.empty_like(ys), torch.empty_like(w)
        tile = dict(ROWS=1, BLOCK=triton.next_power_of_2(n), num_warps=8)
        _inject_bwd_kernel[(ys.shape[0],)](
            _dense(g, -1, count * n), ys, w, dy, dw, ys.shape[0], n, C=count, **tile
        )
        return g, dy.view(ctx.shapes[0]), dw.view(ctx.shapes[1])


class _RowMSE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pred, ref, lengths, counts, mask):
        n = pred.shape[-1]
        p, r = _dense(pred, -1, n), _dense(ref, -1, n)
        sums = torch.empty(p.shape[0], dtype=torch.float32, device=p.device)
        _mse_kernel[(p.shape[0],)](p, r, sums, p.shape[0], n, BLOCK=1024, num_warps=4)
        if mask is not None:
            sums.mul_(mask)
        ctx.save_for_backward(p, r, mask)
        ctx.lengths, ctx.counts, ctx.shape = lengths, counts, pred.shape
        return torch.stack([part.sum() / (k * n) for part, k in zip(sums.split(lengths), counts)])

    @staticmethod
    def backward(ctx, g):
        p, r, mask = ctx.saved_tensors
        n = p.shape[-1]
        parts = zip(g.unbind(), ctx.lengths, ctx.counts)
        k = torch.cat([(row * (2.0 / (count * n))).expand(length) for row, length, count in parts])
        if mask is not None:
            k = k * mask
        dp = torch.empty_like(p)
        _mse_bwd_kernel[(p.shape[0], triton.cdiv(n, 1024))](p, r, k, dp, n, BLOCK=1024, num_warps=4)
        return dp.view(ctx.shape), None, None, None, None


def _fused(*tensors) -> bool:
    return HAS_TRITON and all(t.is_cuda for t in tensors) and len({t.dtype for t in tensors}) == 1


def mix(logits: torch.Tensor, x: torch.Tensor, count: int) -> torch.Tensor:
    if _fused(logits, x) and x.dtype == torch.bfloat16:
        return _Mix.apply(logits, x, count)
    parts = (count, x.shape[-1] // count)
    return (torch.sigmoid(logits).unflatten(-1, parts) * x.unflatten(-1, parts)).mean(dim=-2)


def inject(stream: torch.Tensor, y: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    if _fused(stream, y, weights) and y.dtype == torch.bfloat16:
        return _Inject.apply(stream, y, weights)
    return stream + (y.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


def row_mse(pred: torch.Tensor, ref: torch.Tensor, lengths: list[int]) -> torch.Tensor:
    """``[rows]``: each joined row's mean squared error; ``pred`` and ``ref`` are ``[1, sum(lengths), N]``."""
    if _fused(pred, ref) and pred.dtype == torch.bfloat16:
        return _RowMSE.apply(pred, ref.detach(), list(lengths), list(lengths), None)
    pairs = zip(pred.split(lengths, dim=1), ref.split(lengths, dim=1))
    return torch.stack([torch.nn.functional.mse_loss(p.float(), r.float()) for p, r in pairs])


def batch_mse(pred: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor | None, count: int) -> torch.Tensor | None:
    """The mean squared error of a batch over all its tokens, or over the ``count`` tokens where ``mask`` [tokens] is 1;
    ``None`` when the kernel does not apply."""
    if not (_fused(pred, ref) and pred.dtype == torch.bfloat16):
        return None
    tokens = pred.shape[:-1].numel()
    mask = None if mask is None else mask.view(-1).to(pred.device, torch.float32, non_blocking=True)
    return _RowMSE.apply(pred, ref.detach(), [tokens], [tokens if mask is None else max(1, count)], mask)[0]


def weighted_mse(pred: torch.Tensor, ref: torch.Tensor, weight: torch.Tensor, count: int) -> torch.Tensor:
    """``sum_t weight_t |pred_t - ref_t|^2 / (count x hidden)`` over the tokens of a batch, ``weight`` [tokens]."""
    fused = batch_mse(pred, ref, weight, count)
    if fused is not None:
        return fused
    error = (pred.float() - ref.float()).square().sum(-1).view(-1)
    return (error * weight.to(error.device)).sum() / (max(1, count) * pred.shape[-1])


def _residual_forward(self, hyper_input):
    """``Qwen4*TextGatedResidual.forward`` with the mixture in one kernel."""
    if hyper_input.shape[-1] != self.hc_count * self.hidden_size:
        return type(self).forward(self, hyper_input)
    normed = self.hc_norm(hyper_input)
    low = torch.nn.functional.silu(self.input_mix_weight_down(normed) / self.hc_count)
    mixed = mix(self.input_mix_weight_up(low), normed, self.hc_count)
    if self.block_inject_weight is None:
        return mixed
    return mixed, hyper_input, 2 * torch.sigmoid(self.block_inject_weight(normed) / self.hc_count)


def fuse_streams(module: torch.nn.Module):
    """Switch the hyper connections under ``module`` to the fused mixture; return a restore callable."""
    patched = []
    if HAS_TRITON:
        for m in module.modules():
            known = type(m).__name__ in ("Qwen4MoeTextGatedResidual", "Qwen4ExpTextGatedResidual")
            if known and "forward" not in m.__dict__:
                m.forward = types.MethodType(_residual_forward, m)
                patched.append(m)

    def restore():
        for m in patched:
            m.__dict__.pop("forward", None)
        patched.clear()

    restore.count = len(patched)
    return restore
