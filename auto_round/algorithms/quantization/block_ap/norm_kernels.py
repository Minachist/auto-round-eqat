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
"""Fused RMSNorm for the Qwen3.5 and Qwen4 families (one read, one write per pass).

The eager modules run each step as its own fp32 kernel (cast, square, mean, rsqrt, two
multiplies, cast back) and keep fp32 intermediates for the backward pass. These kernels do
the same arithmetic per row in registers:

``Qwen3_5RMSNorm`` (zero-centred weight)
    ``y = (x * r) * (1 + w)`` in fp32, rounded once to the input dtype, ``r = rsqrt(mean(x^2) + eps)``.
``Qwen3_5RMSNormGated``
    ``y = round(round(w * round(x * r)) * silu(z))`` with the eager module's roundings to the input dtype
    (Qwen4: ``sigmoid(z)``).
``Qwen4MoeTextRMSNorm`` with ``group_size``
    the first form on each group of ``group_size`` channels, with that group's part of the weight.

The mean is a different summation order than torch's reduction, so a small fraction of the
outputs differ from eager by one unit in the last place of bf16. The backward passes
return the gradients of ``x`` (and ``z``) and, when it requires grad (Block-AP trains the norm weights),
of the weight, summed over the rows in fp32.

``fuse_rmsnorms(module)`` switches every supported norm under ``module`` to the fused path (an
instance attribute over the class ``forward``) and returns a callable that restores them.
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
    def _rms_fwd_kernel(
        X,
        W,
        Y,
        R,
        sx,
        sy,
        n_rows,
        N,
        eps,
        offset,
        groups,
        GROUPED: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        cols = tl.arange(0, BLOCK)
        rmask = rows < n_rows
        cmask = cols < N
        m = rmask[:, None] & cmask[None, :]
        r64 = rows.to(tl.int64)[:, None]
        x = tl.load(X + r64 * sx + cols[None, :], mask=m, other=0.0).to(tl.float32)
        r = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / N + eps)
        if GROUPED:
            at = W + (rows % groups)[:, None] * N + cols[None, :]
            y = (x * r[:, None]) * (tl.load(at, mask=m, other=0.0).to(tl.float32) + offset)
        else:
            y = (x * r[:, None]) * (tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32) + offset)[None, :]
        tl.store(Y + r64 * sy + cols[None, :], y.to(Y.dtype.element_ty), mask=m)
        tl.store(R + rows, r, mask=rmask)

    @triton.jit
    def _rms_bwd_kernel(
        DY,
        X,
        W,
        R,
        DX,
        DW,
        sdy,
        sx,
        sdx,
        n_rows,
        N,
        offset,
        rows_per_prog,
        groups,
        COMPUTE_DW: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        cmask = cols < N
        group = pid % groups  # a program takes the rows of one group: every ``groups``-th
        w = tl.load(W + group * N + cols, mask=cmask, other=0.0).to(tl.float32) + offset
        dw = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, rows_per_prog, ROWS):
            rows = ((pid // groups) * rows_per_prog + start + tl.arange(0, ROWS)) * groups + group
            rmask = rows < n_rows
            m = rmask[:, None] & cmask[None, :]
            r64 = rows.to(tl.int64)[:, None]
            dy = tl.load(DY + r64 * sdy + cols[None, :], mask=m, other=0.0).to(tl.float32)
            x = tl.load(X + r64 * sx + cols[None, :], mask=m, other=0.0).to(tl.float32)
            r = tl.load(R + rows, mask=rmask, other=0.0)
            dyw = dy * w[None, :]
            xhat = x * r[:, None]
            c = tl.sum(dyw * xhat, axis=1) / N
            dx = r[:, None] * (dyw - xhat * c[:, None])
            tl.store(DX + r64 * sdx + cols[None, :], dx.to(DX.dtype.element_ty), mask=m)
            if COMPUTE_DW:
                dw += tl.sum(dy * xhat, axis=0)
        if COMPUTE_DW:
            tl.store(DW + pid.to(tl.int64) * N + cols, dw, mask=cmask)

    @triton.jit
    def _grms_fwd_kernel(
        X,
        Z,
        W,
        Y,
        R,
        sx,
        sz,
        sy,
        n_rows,
        N,
        eps,
        ROUND_A: tl.constexpr,
        SILU: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        cols = tl.arange(0, BLOCK)
        rmask = rows < n_rows
        cmask = cols < N
        m = rmask[:, None] & cmask[None, :]
        r64 = rows.to(tl.int64)[:, None]
        x = tl.load(X + r64 * sx + cols[None, :], mask=m, other=0.0).to(tl.float32)
        r = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / N + eps)
        n = (x * r[:, None]).to(Y.dtype.element_ty).to(tl.float32)
        w = tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32)
        a = w[None, :] * n
        if ROUND_A:
            a = a.to(Y.dtype.element_ty).to(tl.float32)
        z = tl.load(Z + r64 * sz + cols[None, :], mask=m, other=0.0).to(tl.float32)
        if SILU:
            y = a * (z / (1.0 + tl.exp(-z)))
        else:
            y = a * (1.0 / (1.0 + tl.exp(-z)))
        tl.store(Y + r64 * sy + cols[None, :], y.to(Y.dtype.element_ty), mask=m)
        tl.store(R + rows, r, mask=rmask)

    @triton.jit
    def _grms_bwd_kernel(
        DY,
        X,
        Z,
        W,
        R,
        DX,
        DZ,
        DW,
        sdy,
        sx,
        sz,
        sdx,
        sdz,
        n_rows,
        N,
        rows_per_prog,
        ROUND_A: tl.constexpr,
        SILU: tl.constexpr,
        COMPUTE_DW: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        cmask = cols < N
        w = tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32)
        dw = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, rows_per_prog, ROWS):
            rows = pid * rows_per_prog + start + tl.arange(0, ROWS)
            rmask = rows < n_rows
            m = rmask[:, None] & cmask[None, :]
            r64 = rows.to(tl.int64)[:, None]
            dy = tl.load(DY + r64 * sdy + cols[None, :], mask=m, other=0.0).to(tl.float32)
            x = tl.load(X + r64 * sx + cols[None, :], mask=m, other=0.0).to(tl.float32)
            z = tl.load(Z + r64 * sz + cols[None, :], mask=m, other=0.0).to(tl.float32)
            r = tl.load(R + rows, mask=rmask, other=0.0)
            xhat = x * r[:, None]
            n = xhat.to(DX.dtype.element_ty).to(tl.float32)
            a = w[None, :] * n
            if ROUND_A:
                a = a.to(DX.dtype.element_ty).to(tl.float32)
            sig = 1.0 / (1.0 + tl.exp(-z))
            if SILU:
                act = z * sig
                slope = sig * (1.0 + z * (1.0 - sig))
            else:
                act = sig
                slope = sig * (1.0 - sig)
            da = dy * act
            if ROUND_A:
                da = da.to(DX.dtype.element_ty).to(tl.float32)
            dn = (da * w[None, :]).to(DX.dtype.element_ty).to(tl.float32)
            c = tl.sum(dn * xhat, axis=1) / N
            dx = r[:, None] * (dn - xhat * c[:, None])
            dz = dy * a * slope
            tl.store(DX + r64 * sdx + cols[None, :], dx.to(DX.dtype.element_ty), mask=m)
            tl.store(DZ + r64 * sdz + cols[None, :], dz.to(DZ.dtype.element_ty), mask=m)
            if COMPUTE_DW:
                dw += tl.sum(da * n, axis=0)
        if COMPUTE_DW:
            tl.store(DW + pid.to(tl.int64) * N + cols, dw, mask=cmask)


def _rows(t: torch.Tensor, n: int) -> torch.Tensor:
    """``t`` as a 2-D (rows, n) tensor with unit column stride (a view when possible)."""
    t2 = t.reshape(-1, n)
    if t2.stride(-1) != 1:
        t2 = t2.contiguous()
    return t2


def _cfg(n: int) -> tuple[int, int, int]:
    block = triton.next_power_of_2(n)
    rows = max(1, min(64, 4096 // block))
    warps = 4 if block * rows <= 4096 else (8 if block <= 4096 else 16)
    return block, rows, warps


def _bwd_grid(n_rows: int, rows: int, device) -> tuple[int, int]:
    """(programs, rows per program) for the backward kernels: a few programs per SM, each looping over
    whole tiles of rows (its weight-gradient partial stays in registers)."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    tiles = triton.cdiv(n_rows, rows)
    per = max(1, triton.cdiv(tiles, 4 * sms))
    return triton.cdiv(tiles, per), per * rows


class _RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, offset, groups):
        n = x.shape[-1] // groups
        x2 = _rows(x, n)
        y = torch.empty((x2.shape[0], n), dtype=x.dtype, device=x.device)
        r = torch.empty(x2.shape[0], dtype=torch.float32, device=x.device)
        block, rows, warps = _cfg(n)
        grid = (triton.cdiv(x2.shape[0], rows),)
        _rms_fwd_kernel[grid](
            x2,
            weight,
            y,
            r,
            x2.stride(0),
            y.stride(0),
            x2.shape[0],
            n,
            float(eps),
            float(offset),
            groups,
            GROUPED=groups > 1,
            ROWS=rows,
            BLOCK=block,
            num_warps=warps,
        )
        ctx.save_for_backward(x2, weight, r)
        ctx.offset, ctx.shape, ctx.groups = float(offset), x.shape, groups
        return y.view(x.shape)

    @staticmethod
    def backward(ctx, dy):
        x2, weight, r = ctx.saved_tensors
        n = x2.shape[-1]
        dy2 = _rows(dy, n)
        dx = torch.empty((x2.shape[0], n), dtype=x2.dtype, device=x2.device)
        block, rows, warps = _cfg(n)
        progs, per = _bwd_grid(x2.shape[0] // ctx.groups, rows, x2.device)
        progs *= ctx.groups
        want_dw = ctx.needs_input_grad[1]
        dw = torch.empty((progs, n), dtype=torch.float32, device=x2.device) if want_dw else r
        _rms_bwd_kernel[(progs,)](
            dy2,
            x2,
            weight,
            r,
            dx,
            dw,
            dy2.stride(0),
            x2.stride(0),
            dx.stride(0),
            x2.shape[0],
            n,
            ctx.offset,
            per,
            ctx.groups,
            COMPUTE_DW=want_dw,
            ROWS=rows,
            BLOCK=block,
            num_warps=warps,
        )
        gw = dw.view(-1, ctx.groups * n).sum(0).to(weight.dtype) if want_dw else None
        return dx.view(ctx.shape), gw, None, None, None


class _GatedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, z, weight, eps, silu):
        n = x.shape[-1]
        x2, z2 = _rows(x, n), _rows(z, n)
        y = torch.empty((x2.shape[0], n), dtype=x.dtype, device=x.device)
        r = torch.empty(x2.shape[0], dtype=torch.float32, device=x.device)
        round_a = weight.dtype == x.dtype
        block, rows, warps = _cfg(n)
        grid = (triton.cdiv(x2.shape[0], rows),)
        _grms_fwd_kernel[grid](
            x2,
            z2,
            weight,
            y,
            r,
            x2.stride(0),
            z2.stride(0),
            y.stride(0),
            x2.shape[0],
            n,
            float(eps),
            ROUND_A=round_a,
            SILU=silu,
            ROWS=rows,
            BLOCK=block,
            num_warps=warps,
        )
        ctx.save_for_backward(x2, z2, weight, r)
        ctx.round_a, ctx.silu, ctx.xshape, ctx.zshape, ctx.zdtype = round_a, silu, x.shape, z.shape, z.dtype
        return y.view(x.shape)

    @staticmethod
    def backward(ctx, dy):
        x2, z2, weight, r = ctx.saved_tensors
        n = x2.shape[-1]
        dy2 = _rows(dy, n)
        dx = torch.empty((x2.shape[0], n), dtype=x2.dtype, device=x2.device)
        dz = torch.empty((x2.shape[0], n), dtype=ctx.zdtype, device=x2.device)
        block, rows, warps = _cfg(n)
        progs, per = _bwd_grid(x2.shape[0], rows, x2.device)
        want_dw = ctx.needs_input_grad[2]
        dw = torch.empty((progs, n), dtype=torch.float32, device=x2.device) if want_dw else r
        _grms_bwd_kernel[(progs,)](
            dy2,
            x2,
            z2,
            weight,
            r,
            dx,
            dz,
            dw,
            dy2.stride(0),
            x2.stride(0),
            z2.stride(0),
            dx.stride(0),
            dz.stride(0),
            x2.shape[0],
            n,
            per,
            ROUND_A=ctx.round_a,
            SILU=ctx.silu,
            COMPUTE_DW=want_dw,
            ROWS=rows,
            BLOCK=block,
            num_warps=warps,
        )
        gw = dw.sum(0).to(weight.dtype) if want_dw else None
        return dx.view(ctx.xshape), dz.view(ctx.zshape), gw, None, None


def rms_norm(x, weight, eps, offset=1.0, groups=1):
    """``(x * rsqrt(mean(x^2) + eps)) * (offset + weight)`` in fp32, in the dtype of ``x``; the mean is over each of
    ``groups`` equal parts of the channels."""
    return _RMSNormFn.apply(x, weight, eps, offset, groups)


def gated_rms_norm(x, z, weight, eps, activation="silu"):
    """The eager ``Qwen3_5RMSNormGated`` (norm before the gate, ``silu`` or ``sigmoid``)."""
    return _GatedRMSNormFn.apply(x, z, weight, eps, activation == "silu")


def _usable(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and weight.device == x.device
        and x.shape[-1] == weight.shape[-1]
        and weight.is_contiguous()
    )


def _norm_forward(self, x):
    if not _usable(x, self.weight):
        return type(self).forward(self, x)
    size = getattr(self, "group_size", None)
    return rms_norm(x, self.weight, self.eps, 1.0, 1 if size is None else x.shape[-1] // size)


def _plain_norm_forward(self, x):
    if not _usable(x, self.weight) or self.weight.dtype != x.dtype:
        return type(self).forward(self, x)
    return rms_norm(x, self.weight, self.variance_epsilon, 0.0)


def _gated_forward(self, hidden_states, gate):
    if not (_usable(hidden_states, self.weight) and gate.shape == hidden_states.shape and gate.is_cuda):
        return type(self).forward(self, hidden_states, gate)
    activation = getattr(self, "activation", "silu")
    if activation not in ("silu", "sigmoid"):
        return type(self).forward(self, hidden_states, gate)
    return gated_rms_norm(hidden_states, gate, self.weight, self.variance_epsilon, activation)


#: class name -> fused forward. The zero-centred RMSNorm (``(1 + w)``, weight in fp32 before the
#: cast) and the gated one of the Qwen3.5 / Qwen3-Next and Qwen4 families; the plain one of Mistral 5.
SUPPORTED = {
    "Qwen3_5RMSNorm": _norm_forward,
    "Qwen3_5TextRMSNorm": _norm_forward,
    "Qwen3_5MoeRMSNorm": _norm_forward,
    "Qwen3NextRMSNorm": _norm_forward,
    "Qwen4MoeTextRMSNorm": _norm_forward,
    "Qwen4ExpTextRMSNorm": _norm_forward,
    "MistralLarge5RMSNorm": _plain_norm_forward,
    "Qwen3_5RMSNormGated": _gated_forward,
    "Qwen3_5MoeRMSNormGated": _gated_forward,
    "Qwen3NextRMSNormGated": _gated_forward,
    "Qwen4MoeTextRMSNormGated": _gated_forward,
    "Qwen4ExpTextRMSNormGated": _gated_forward,
}


def fuse_rmsnorms(module: torch.nn.Module):
    """Switch the supported norms under ``module`` to the fused kernels; return a restore callable."""
    patched = []
    if HAS_TRITON:
        for m in module.modules():
            fn = SUPPORTED.get(type(m).__name__)
            if fn is not None and "forward" not in m.__dict__:
                m.forward = types.MethodType(fn, m)
                patched.append(m)

    def restore():
        for m in patched:
            m.__dict__.pop("forward", None)
        patched.clear()

    restore.count = len(patched)
    return restore
