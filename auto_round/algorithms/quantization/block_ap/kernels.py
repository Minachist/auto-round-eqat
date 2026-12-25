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
"""Fused fake quantization for Block-AP: one pass forward, one pass backward.

The unfused graph of :meth:`WrapperLinearBlockAP.qdq_weight` runs about a dozen fp32
elementwise kernels over the weight in the forward pass and twice as many in the
backward pass. These kernels do the same arithmetic in one read of the weight:

forward
    ``w = u * s0`` (relative) or ``w`` (abs), ``t = w / s`` (IEEE division),
    ``q = clamp(rint(t) + z, qmin, qmax)``, ``wq = (q - z) * s`` (``z = 0`` when
    symmetric), written in the output dtype with round-to-nearest-even. Bit for bit
    the values of the torch graph (``round_ste`` returns ``rint(t)`` exactly).

backward (straight-through rounding, clamp of ``q`` with an inclusive mask (torch <= 2.12's clamp backward, :func:`clamp_inclusive`))
    ``inr = qmin <= rint(t) + z <= qmax``,
    ``dL/dw = g * inr`` (times ``s0`` for ``u``),
    ``dL/ds = sum_group g * ((q - z) - inr * t)``,
    ``dL/dz = -s * sum_group g * (1 - inr)``.

``s`` and ``z`` are the per-group scale and zero point *after* the wrapper's own
(straight-through) clamps and rounding; the caller chains their gradients back to the
trained tensors with autograd on those small tensors.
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


def clamp_inclusive(x: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """``torch.clamp(x, low, high)`` whose gradient passes where ``low <= x <= high`` (both ends included).

    This is the ``inr`` mask of the fused kernels and torch <= 2.12's clamp backward. torch 2.15 passes no
    gradient at ``x == low`` or ``x == high``, which drops every weight whose rounded value sits on the
    grid's end from the unfused graph (1-3 % of a group's weights) and splits fused from unfused.
    """
    return torch.where((x >= low) & (x <= high), x, x.detach().clamp(low, high))


def grid_range(bits: int, sym: bool) -> tuple[float, float]:
    """``(qmin, qmax)`` of the integer grid."""
    if sym:
        return float(-(2 ** (bits - 1))), float(2 ** (bits - 1) - 1)
    return 0.0, float(2**bits - 1)


def fused_available(device) -> bool:
    return HAS_TRITON and torch.device(device).type == "cuda"


if HAS_TRITON:

    @triton.jit
    def _qdq_fwd_kernel(
        W,
        S0,
        S,
        Z,
        OUT,
        O,
        I,
        G,
        GS,
        QMIN,
        QMAX,
        REL: tl.constexpr,
        ASYM: tl.constexpr,
        BLOCK_O: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_o = tl.program_id(0)
        pid_g = tl.program_id(1)
        rows = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        rmask = rows < O
        gofs = rows.to(tl.int64) * G + pid_g
        s = tl.load(S + gofs, mask=rmask, other=1.0)
        if ASYM:
            z = tl.load(Z + gofs, mask=rmask, other=0.0)
        if REL:
            s0 = tl.load(S0 + gofs, mask=rmask, other=1.0)
        row_base = rows.to(tl.int64)[:, None] * I + pid_g * GS
        for k0 in range(0, GS, BLOCK_K):
            kk = k0 + tl.arange(0, BLOCK_K)
            m = rmask[:, None] & (kk < GS)[None, :]
            offs = row_base + kk[None, :]
            w = tl.load(W + offs, mask=m, other=0.0)
            if REL:
                w = w * s0[:, None]
            t = libdevice.div_rn(w, s[:, None])
            r = libdevice.rint(t)
            if ASYM:
                q = tl.minimum(tl.maximum(r + z[:, None], QMIN), QMAX)
                wq = (q - z[:, None]) * s[:, None]
            else:
                q = tl.minimum(tl.maximum(r, QMIN), QMAX)
                wq = q * s[:, None]
            tl.store(OUT + offs, wq.to(OUT.dtype.element_ty), mask=m)

    @triton.jit
    def _clamped_relu2_kernel(X, Y, N, SCALE, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + i, mask=i < N, other=0.0).to(tl.float32)
        c = (libdevice.tanh(libdevice.div_rn(x, SCALE)) * SCALE).to(X.dtype.element_ty).to(tl.float32)
        c = tl.maximum(c, 0.0)
        tl.store(Y + i, (c * c).to(Y.dtype.element_ty), mask=i < N)

    @triton.jit
    def _clamped_relu2_bwd_kernel(X, GY, GX, N, SCALE, BLOCK: tl.constexpr):
        # each step rounded to the dtype of x where autograd's graph rounds it
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + i, mask=i < N, other=0.0).to(tl.float32)
        g = tl.load(GY + i, mask=i < N, other=0.0).to(tl.float32)
        t = libdevice.tanh(libdevice.div_rn(x, SCALE))
        c = tl.maximum((t * SCALE).to(X.dtype.element_ty).to(tl.float32), 0.0)
        g = (g * (2.0 * c)).to(X.dtype.element_ty).to(tl.float32)
        g = libdevice.div_rn((g * SCALE) * (1.0 - t * t), SCALE)
        tl.store(GX + i, g.to(GX.dtype.element_ty), mask=i < N)

    @triton.jit
    def _glu_kernel(G, U, Y, N, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        g = tl.load(G + i, mask=i < N, other=0.0).to(tl.float32)
        u = tl.load(U + i, mask=i < N, other=0.0).to(tl.float32)
        s = (g / (1.0 + tl.exp(-g))).to(G.dtype.element_ty).to(tl.float32)  # rounded as silu's output is
        tl.store(Y + i, (s * u).to(Y.dtype.element_ty), mask=i < N)

    @triton.jit
    def _glu_bwd_kernel(G, U, GY, GG, GU, N, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        g = tl.load(G + i, mask=i < N, other=0.0).to(tl.float32)
        u = tl.load(U + i, mask=i < N, other=0.0).to(tl.float32)
        d = tl.load(GY + i, mask=i < N, other=0.0).to(tl.float32)
        p = 1.0 / (1.0 + tl.exp(-g))
        tl.store(GG + i, (d * u * p * (1.0 + g * (1.0 - p))).to(GG.dtype.element_ty), mask=i < N)
        tl.store(GU + i, (d * g * p).to(GU.dtype.element_ty), mask=i < N)

    @triton.jit
    def _glu2_kernel(X, Y, n_rows, I, ROWS: tl.constexpr, COLS: tl.constexpr):
        """``_glu_kernel`` with the gate and ``up`` side by side in ``X`` [rows, 2 I]."""
        rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        cols = tl.program_id(1) * COLS + tl.arange(0, COLS)
        m = (rows < n_rows)[:, None] & (cols < I)[None, :]
        at = rows[:, None] * (2 * I) + cols[None, :]
        g = tl.load(X + at, mask=m, other=0.0).to(tl.float32)
        u = tl.load(X + at + I, mask=m, other=0.0).to(tl.float32)
        s = (g / (1.0 + tl.exp(-g))).to(X.dtype.element_ty).to(tl.float32)
        tl.store(Y + rows[:, None] * I + cols[None, :], (s * u).to(Y.dtype.element_ty), mask=m)

    @triton.jit
    def _glu2_bwd_kernel(X, GY, GX, n_rows, I, ROWS: tl.constexpr, COLS: tl.constexpr):
        rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        cols = tl.program_id(1) * COLS + tl.arange(0, COLS)
        m = (rows < n_rows)[:, None] & (cols < I)[None, :]
        at = rows[:, None] * (2 * I) + cols[None, :]
        g = tl.load(X + at, mask=m, other=0.0).to(tl.float32)
        u = tl.load(X + at + I, mask=m, other=0.0).to(tl.float32)
        d = tl.load(GY + rows[:, None] * I + cols[None, :], mask=m, other=0.0).to(tl.float32)
        p = 1.0 / (1.0 + tl.exp(-g))
        tl.store(GX + at, (d * u * p * (1.0 + g * (1.0 - p))).to(GX.dtype.element_ty), mask=m)
        tl.store(GX + at + I, (d * g * p).to(GX.dtype.element_ty), mask=m)

    @triton.jit
    def _qdq_bwd_kernel(
        GW,
        W,
        S0,
        S,
        Z,
        GP,
        DS,
        DZ,
        SQ,
        O,
        I,
        G,
        GS,
        QMIN,
        QMAX,
        REL: tl.constexpr,
        ASYM: tl.constexpr,
        NORM: tl.constexpr,
        BLOCK_O: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_o = tl.program_id(0)
        pid_g = tl.program_id(1)
        rows = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        rmask = rows < O
        gofs = rows.to(tl.int64) * G + pid_g
        s = tl.load(S + gofs, mask=rmask, other=1.0)
        if ASYM:
            z = tl.load(Z + gofs, mask=rmask, other=0.0)
        if REL:
            s0 = tl.load(S0 + gofs, mask=rmask, other=1.0)
        ds = tl.zeros([BLOCK_O], dtype=tl.float32)
        dz = tl.zeros([BLOCK_O], dtype=tl.float32)
        sq = tl.zeros([BLOCK_O], dtype=tl.float32)
        row_base = rows.to(tl.int64)[:, None] * I + pid_g * GS
        for k0 in range(0, GS, BLOCK_K):
            kk = k0 + tl.arange(0, BLOCK_K)
            m = rmask[:, None] & (kk < GS)[None, :]
            offs = row_base + kk[None, :]
            g = tl.load(GW + offs, mask=m, other=0.0).to(tl.float32)
            w = tl.load(W + offs, mask=m, other=0.0)
            if REL:
                w = w * s0[:, None]
            t = libdevice.div_rn(w, s[:, None])
            r = libdevice.rint(t)
            if ASYM:
                qpre = r + z[:, None]
            else:
                qpre = r
            inr = (qpre >= QMIN) & (qpre <= QMAX)
            q = tl.minimum(tl.maximum(qpre, QMIN), QMAX)
            if ASYM:
                qz = q - z[:, None]
                dz += tl.sum(tl.where(inr, 0.0, g), axis=1)
            else:
                qz = q
            ds += tl.sum(g * (qz - tl.where(inr, t, 0.0)), axis=1)
            gp = tl.where(inr, g, 0.0)
            if REL:
                gp = gp * s0[:, None]
            tl.store(GP + offs, gp, mask=m)
            if NORM:
                sq += tl.sum(gp * gp, axis=1)
        tl.store(DS + gofs, ds, mask=rmask)
        if NORM:
            tl.store(SQ + gofs, sq, mask=rmask)
        if ASYM:
            tl.store(DZ + gofs, -dz * s, mask=rmask)


def _launch_cfg(group_size: int) -> tuple[int, int, int]:
    block_k = min(128, triton.next_power_of_2(group_size))
    block_o = max(1, 4096 // block_k)
    return block_o, block_k, 4


def qdq_forward(w, scale, zero, s0, bits, sym, group_size, out=None, out_dtype=torch.bfloat16):
    """Fake-quantized weight (no autograd). ``w``: fp32 [O, I] weight, or ``u`` when ``s0``
    is given; ``scale``, ``zero`` (rounded, clamped; ``None`` if symmetric) and ``s0``:
    fp32 [O, I // group_size]."""
    O, I = w.shape
    G = I // group_size
    if out is None:
        out = torch.empty((O, I), dtype=out_dtype, device=w.device)
    if not fused_available(w.device):
        return out.copy_(qdq_reference(w, scale, zero, s0, bits, sym, group_size)[0])
    qmin, qmax = grid_range(bits, sym)
    block_o, block_k, warps = _launch_cfg(group_size)
    grid = (triton.cdiv(O, block_o), G)
    _qdq_fwd_kernel[grid](
        w,
        s0 if s0 is not None else scale,
        scale,
        zero if zero is not None else scale,
        out,
        O,
        I,
        G,
        group_size,
        qmin,
        qmax,
        REL=s0 is not None,
        ASYM=zero is not None,
        BLOCK_O=block_o,
        BLOCK_K=block_k,
        num_warps=warps,
    )
    return out


def qdq_backward(grad, w, scale, zero, s0, bits, sym, group_size, grad_out=None, sq_out=None):
    """``(dL/dw or dL/du, dL/dscale, dL/dzero or None)`` for the upstream gradient ``grad``
    ([O, I], fp32 or bf16). ``grad_out`` may be ``grad`` itself (fp32): it is overwritten.
    ``sq_out`` (fp32 [O, I // group_size]) receives the squared norm of the weight gradient per group."""
    O, I = w.shape
    G = I // group_size
    if not fused_available(w.device):
        return qdq_reference_backward(grad, w, scale, zero, s0, bits, sym, group_size)
    if grad_out is None:
        grad_out = torch.empty((O, I), dtype=torch.float32, device=w.device)
    ds = torch.empty((O, G), dtype=torch.float32, device=w.device)
    dz = torch.empty((O, G), dtype=torch.float32, device=w.device) if zero is not None else None
    qmin, qmax = grid_range(bits, sym)
    block_o, block_k, warps = _launch_cfg(group_size)
    grid = (triton.cdiv(O, block_o), G)
    _qdq_bwd_kernel[grid](
        grad,
        w,
        s0 if s0 is not None else scale,
        scale,
        zero if zero is not None else scale,
        grad_out,
        ds,
        dz if dz is not None else ds,
        sq_out if sq_out is not None else ds,
        O,
        I,
        G,
        group_size,
        qmin,
        qmax,
        REL=s0 is not None,
        ASYM=zero is not None,
        NORM=sq_out is not None,
        BLOCK_O=block_o,
        BLOCK_K=block_k,
        num_warps=warps,
    )
    return grad_out, ds, dz


class _ClampedReLU2(torch.autograd.Function):
    """``relu((s * tanh(x / s)).to(x.dtype)).square()`` in one pass each way."""

    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = float(scale)
        x = x.contiguous()
        ctx.save_for_backward(x)
        y = torch.empty_like(x)
        n = x.numel()
        _clamped_relu2_kernel[(triton.cdiv(n, 4096),)](x, y, n, ctx.scale, BLOCK=4096, num_warps=4)
        return y

    @staticmethod
    def backward(ctx, gy):
        (x,) = ctx.saved_tensors
        gx = torch.empty_like(x)
        n = x.numel()
        _clamped_relu2_bwd_kernel[(triton.cdiv(n, 4096),)](
            x, gy.contiguous(), gx, n, ctx.scale, BLOCK=4096, num_warps=4
        )
        return gx, None


def clamped_relu2(x: torch.Tensor, scale: float) -> torch.Tensor | None:
    """The fused activation of Mistral 5's MLPs, or ``None`` where it does not apply (no CUDA, not bf16)."""
    if not (HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16 and x.numel()):
        return None
    return _ClampedReLU2.apply(x, scale)


class _GLU(torch.autograd.Function):
    """``silu(gate) * up`` in one pass each way."""

    @staticmethod
    def forward(ctx, gate, up):
        gate, up = gate.contiguous(), up.contiguous()
        ctx.save_for_backward(gate, up)
        y = torch.empty_like(up)
        n = y.numel()
        _glu_kernel[(triton.cdiv(n, 4096),)](gate, up, y, n, BLOCK=4096, num_warps=4)
        return y

    @staticmethod
    def backward(ctx, gy):
        gate, up = ctx.saved_tensors
        gg, gu = torch.empty_like(gate), torch.empty_like(up)
        n = gate.numel()
        _glu_bwd_kernel[(triton.cdiv(n, 4096),)](gate, up, gy.contiguous(), gg, gu, n, BLOCK=4096, num_warps=4)
        return gg, gu


class _JoinedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.contiguous()
        ctx.save_for_backward(x)
        n, inner = x.shape[0], x.shape[1] // 2
        y = torch.empty(n, inner, dtype=x.dtype, device=x.device)
        cols = min(1024, triton.next_power_of_2(inner))
        grid = (triton.cdiv(n, 4096 // cols), triton.cdiv(inner, cols))
        _glu2_kernel[grid](x, y, n, inner, ROWS=4096 // cols, COLS=cols, num_warps=4)
        return y

    @staticmethod
    def backward(ctx, gy):
        (x,) = ctx.saved_tensors
        gx = torch.empty_like(x)
        n, inner = gy.shape
        cols = min(1024, triton.next_power_of_2(inner))
        grid = (triton.cdiv(n, 4096 // cols), triton.cdiv(inner, cols))
        _glu2_bwd_kernel[grid](x, gy.contiguous(), gx, n, inner, ROWS=4096 // cols, COLS=cols, num_warps=4)
        return gx


def joined_silu_glu(x: torch.Tensor) -> torch.Tensor:
    """:func:`silu_glu` of the two halves of ``x`` [rows, 2 I]."""
    if HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.numel():
        return _JoinedGLU.apply(x)
    gate, up = x.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate) * up


def silu_glu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """``silu(gate) * up``: fused on CUDA in bf16, else torch's."""
    if HAS_TRITON and gate.is_cuda and gate.dtype == up.dtype == torch.bfloat16 and gate.numel():
        return _GLU.apply(gate, up)
    return torch.nn.functional.silu(gate) * up


# ---------------------------------------------------------------------- torch reference
def qdq_reference(w, scale, zero, s0, bits, sym, group_size):
    """The wrapper's unfused graph: ``(wq fp32, q)`` with autograd through every input."""
    from auto_round.data_type.utils import round_ste

    O, I = w.shape
    groups = w.view(O, -1, group_size)
    if s0 is not None:
        groups = groups * s0.unsqueeze(-1)
    s = scale.unsqueeze(-1)
    qmin, qmax = grid_range(bits, sym)
    if zero is None:
        q = clamp_inclusive(round_ste(groups / s), qmin, qmax)
        qdq = q * s
    else:
        z = zero.unsqueeze(-1)
        q = clamp_inclusive(round_ste(groups / s) + z, qmin, qmax)
        qdq = (q - z) * s
    return qdq.reshape(O, I), q


def qdq_reference_backward(grad, w, scale, zero, s0, bits, sym, group_size):
    with torch.enable_grad():
        leaves = [t.detach().requires_grad_(True) for t in (w, scale)]
        z = zero.detach().requires_grad_(True) if zero is not None else None
        wq, _ = qdq_reference(leaves[0], leaves[1], z, s0, bits, sym, group_size)
        inputs = leaves + ([z] if z is not None else [])
        grads = torch.autograd.grad(wq, inputs, grad.float())
    return grads[0], grads[1], (grads[2] if z is not None else None)


# ------------------------------------------------ fixed integers, trained scale (E2E-QP)
#
# Stage 2 keeps every quantized linear's integers and trains only its per-group scales. The
# integers are stored at their bit width in a container of ``cbits`` (2, 4 or 8) bits, packed
# along the input dimension (``8 // cbits`` codes per byte), with a per-group offset:
# ``d = code - zoff`` (the zero point when asymmetric, ``2^(bits-1)`` when symmetric), and
# ``w = d * scale`` rounded to the compute dtype -- the same values as
# ``(d.float() * scale).to(dtype)``.


def container_bits(bits: int) -> int:
    return 2 if bits <= 2 else 4 if bits <= 4 else 8


def pack_codes(codes: torch.Tensor, cbits: int) -> torch.Tensor:
    """``[O, I]`` integer codes in ``[0, 2^cbits)`` -> ``[O, I * cbits // 8]`` uint8."""
    per = 8 // cbits
    O, I = codes.shape
    if I % per:
        raise ValueError(f"in_features {I} is not a multiple of {per}")
    c = codes.to(torch.int32).view(O, I // per, per)
    packed = torch.zeros(O, I // per, dtype=torch.int32, device=codes.device)
    for j in range(per):
        packed |= (c[:, :, j] & ((1 << cbits) - 1)) << (j * cbits)
    return packed.to(torch.uint8)


def unpack_codes(packed: torch.Tensor, cbits: int, in_features: int) -> torch.Tensor:
    per = 8 // cbits
    p = packed.to(torch.int32)
    parts = [(p >> (j * cbits)) & ((1 << cbits) - 1) for j in range(per)]
    return torch.stack(parts, dim=-1).reshape(packed.shape[0], in_features)


if HAS_TRITON:

    @triton.jit
    def _dq_fwd_kernel(
        P,
        ZOFF,
        S,
        OUT,
        O,
        I,
        IP,
        G,
        GS,
        PER,
        SKIP,
        CBITS: tl.constexpr,
        BLOCK_O: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_o = tl.program_id(0)
        pid_g = tl.program_id(1)
        per: tl.constexpr = 8 // CBITS
        mask_v: tl.constexpr = (1 << CBITS) - 1
        rows = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        rmask = rows < O
        gofs = rows.to(tl.int64) * G + pid_g
        s = tl.load(S + gofs, mask=rmask, other=0.0)
        zo = tl.load(ZOFF + gofs, mask=rmask, other=0).to(tl.float32)
        r64 = rows.to(tl.int64)[:, None]
        for k0 in range(0, GS, BLOCK_K):
            kk = k0 + tl.arange(0, BLOCK_K)
            m = rmask[:, None] & (kk < GS)[None, :]
            col = pid_g * GS + kk
            byte = tl.load(P + r64 * IP + (col // per)[None, :], mask=m, other=0).to(tl.int32)
            code = (byte >> ((col % per) * CBITS)[None, :]) & mask_v
            w = (code.to(tl.float32) - zo[:, None]) * s[:, None]
            tl.store(OUT + (r64 + (r64 // PER) * SKIP) * I + col[None, :], w.to(OUT.dtype.element_ty), mask=m)

    @triton.jit
    def _dq_bwd_kernel(
        GW,
        P,
        ZOFF,
        DS,
        O,
        I,
        IP,
        G,
        GS,
        PER,
        SKIP,
        CBITS: tl.constexpr,
        BLOCK_O: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_o = tl.program_id(0)
        pid_g = tl.program_id(1)
        per: tl.constexpr = 8 // CBITS
        mask_v: tl.constexpr = (1 << CBITS) - 1
        rows = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        rmask = rows < O
        gofs = rows.to(tl.int64) * G + pid_g
        zo = tl.load(ZOFF + gofs, mask=rmask, other=0).to(tl.float32)
        r64 = rows.to(tl.int64)[:, None]
        acc = tl.zeros([BLOCK_O], dtype=tl.float32)
        for k0 in range(0, GS, BLOCK_K):
            kk = k0 + tl.arange(0, BLOCK_K)
            m = rmask[:, None] & (kk < GS)[None, :]
            col = pid_g * GS + kk
            byte = tl.load(P + r64 * IP + (col // per)[None, :], mask=m, other=0).to(tl.int32)
            code = (byte >> ((col % per) * CBITS)[None, :]) & mask_v
            d = code.to(tl.float32) - zo[:, None]
            g = tl.load(GW + (r64 + (r64 // PER) * SKIP) * I + col[None, :], mask=m, other=0.0).to(tl.float32)
            acc += tl.sum(tl.where(m, g * d, 0.0), axis=1)
        tl.store(DS + gofs, acc, mask=rmask)


def _spread_rows(t: torch.Tensor, O: int, rows: tuple[int, int]) -> torch.Tensor:
    """The rows of ``t`` that a pass over ``O`` rows with ``rows=(per, skip)`` touches."""
    r = torch.arange(O, device=t.device)
    return r + r // rows[0] * rows[1]


def dq_forward(packed, zoff, scale, cbits, group_size, in_features, out_dtype=torch.bfloat16, out=None, rows=None):
    """``w = (code - zoff) * scale`` in ``out_dtype`` ([O, in_features]). ``rows=(per, skip)``: ``skip`` rows of ``out``
    are left out after every ``per`` rows (another projection of the same expert goes there)."""
    O = packed.shape[0]
    G = in_features // group_size
    if out is None:
        out = torch.empty((O, in_features), dtype=out_dtype, device=packed.device)
    if not fused_available(packed.device):
        d = unpack_codes(packed, cbits, in_features).float().view(O, G, group_size) - zoff.float().unsqueeze(-1)
        w = (d * scale.unsqueeze(-1)).view(O, in_features)
        if rows is None:
            return out.copy_(w)
        out[_spread_rows(out, O, rows)] = w.to(out.dtype)
        return out
    block_o, block_k, warps = _launch_cfg(group_size)
    grid = (triton.cdiv(O, block_o), G)
    _dq_fwd_kernel[grid](
        packed,
        zoff,
        scale,
        out,
        O,
        in_features,
        packed.shape[1],
        G,
        group_size,
        *(rows or (O, 0)),
        CBITS=cbits,
        BLOCK_O=block_o,
        BLOCK_K=block_k,
        num_warps=warps,
    )
    return out


def dq_backward(grad_w, packed, zoff, cbits, group_size, in_features, rows=None):
    """``dL/dscale[o, g] = sum_{k in g} grad_w[o, k] * (code - zoff)`` (fp32); ``rows`` as in :func:`dq_forward`."""
    O = packed.shape[0]
    G = in_features // group_size
    if not fused_available(packed.device):
        d = unpack_codes(packed, cbits, in_features).float().view(O, G, group_size) - zoff.float().unsqueeze(-1)
        if rows is not None:
            grad_w = grad_w[_spread_rows(grad_w, O, rows)]
        return (grad_w.float().view(O, G, group_size) * d).sum(-1)
    ds = torch.empty((O, G), dtype=torch.float32, device=packed.device)
    block_o, block_k, warps = _launch_cfg(group_size)
    grid = (triton.cdiv(O, block_o), G)
    _dq_bwd_kernel[grid](
        grad_w,
        packed,
        zoff,
        ds,
        O,
        in_features,
        packed.shape[1],
        G,
        group_size,
        *(rows or (O, 0)),
        CBITS=cbits,
        BLOCK_O=block_o,
        BLOCK_K=block_k,
        num_warps=warps,
    )
    return ds


class DequantLinear(torch.autograd.Function):
    """``y = x @ w.T`` with ``w = (code - zoff) * scale`` built in the forward and again in the
    backward (not saved: one transient weight at a time); only ``scale`` gets a gradient, from
    ``module.grad_share`` of the rows (:func:`sample_products`; all without that attribute)."""

    @staticmethod
    def forward(ctx, x, scale, module):
        w = dq_forward(
            module.packed,
            module.zoff,
            scale.detach(),
            module.cbits,
            module.group_size,
            module.in_features,
            out_dtype=x.dtype,
        )
        ctx.save_for_backward(x, scale)
        ctx.module = module
        return torch.nn.functional.linear(x, w)  # pylint: disable=not-callable

    @staticmethod
    def backward(ctx, gy):
        x, scale = ctx.saved_tensors
        m = ctx.module
        w = dq_forward(m.packed, m.zoff, scale.detach(), m.cbits, m.group_size, m.in_features, out_dtype=x.dtype)
        gy = gy.to(x.dtype)
        gx = gy @ w if ctx.needs_input_grad[0] else None
        del w
        gy, x = gy.reshape(-1, gy.shape[-1]), x.reshape(-1, x.shape[-1])
        share = getattr(m, "grad_share", 1.0)
        if share < 1:
            gy, x = sample_products(gy, x, share)
        gw = gy.t() @ x
        gs = dq_backward(gw, m.packed, m.zoff, m.cbits, m.group_size, m.in_features)
        return gx, gs, None


def sample_products(g: torch.Tensor, x: torch.Tensor, share: float) -> tuple[torch.Tensor, torch.Tensor]:
    """About ``share`` of the rows of ``g`` [n, out] and ``x`` [n, in], those of ``g`` scaled so that ``g^T x`` is the
    same on average. Row ``t`` is taken with a probability in proportion to ``|g_t| |x_t|``, the size of its product,
    which is the draw with the least variance: a few tokens make up most of a gradient that comes back from the KL."""
    from auto_round.algorithms.quantization.block_ap.token_pack import draw_evenly, proportional

    size = g.float().norm(dim=1) * x.float().norm(dim=1)
    if not bool(size.any()):
        return g[:0], x[:0]
    probability = proportional(size, share)
    taken = draw_evenly(probability).nonzero().squeeze(1)
    scale = 1 / probability.index_select(0, taken)
    return (g.index_select(0, taken).float() * scale.unsqueeze(1)).to(g.dtype), x.index_select(0, taken)


# ------------------------------------------------------------- linear with cached weight
def _spread_tokens(rows: torch.Tensor, tokens: torch.Tensor, shape) -> torch.Tensor:
    """``rows`` at the positions ``tokens`` of a batch of ``shape``, zeros elsewhere."""
    out = rows.new_zeros(shape[:-1].numel(), rows.shape[-1])
    return out.index_copy_(0, tokens, rows).view(*shape[:-1], rows.shape[-1])


class CachedQLinear(torch.autograd.Function):
    """``y = x @ wq.T + b`` with the wrapper's cached fake-quantized weight ``wq``.

    The weight gradient is not returned to autograd: ``dy.T @ x`` is accumulated in fp32
    (cuBLAS, bf16 inputs) into the wrapper's buffer, across the micro batches of one
    optimizer step, and :meth:`WrapperLinearBlockAP.backward_qdq` pushes it through the
    fake quantization once per step. ``anchor`` is a trained tensor of the wrapper: it
    makes autograd call this backward even when ``x`` needs no gradient.
    """

    @staticmethod
    def forward(ctx, x, anchor, wrapper):
        wq = wrapper._wq
        ctx.wrapper, ctx.tokens, ctx.shape = wrapper, None, x.shape
        if wrapper._tokens is not None and wrapper._tokens[1] == tuple(x.shape[:-1]):
            ctx.tokens = wrapper._tokens[0]  # the other tokens are padding (token_pack.py): their outputs are zeros
            x = x.reshape(-1, x.shape[-1]).index_select(0, ctx.tokens)
        y = torch.nn.functional.linear(x.to(wq.dtype), wq, None)  # pylint: disable=not-callable
        ctx.save_for_backward(x)
        return y if ctx.tokens is None else _spread_tokens(y, ctx.tokens, ctx.shape)

    @staticmethod
    def backward(ctx, gy):
        (x,) = ctx.saved_tensors
        wrapper = ctx.wrapper
        wq = wrapper._wq
        gy = gy.to(wq.dtype)
        if ctx.tokens is not None:
            gy = gy.reshape(-1, gy.shape[-1]).index_select(0, ctx.tokens)
        gx = None
        if ctx.needs_input_grad[0]:
            gx = (gy @ wq).to(x.dtype)
            if ctx.tokens is not None:
                gx = _spread_tokens(gx, ctx.tokens, ctx.shape)
        g2 = gy.reshape(-1, gy.shape[-1]).t()
        x2 = x.reshape(-1, x.shape[-1]).to(wq.dtype)
        buf = wrapper._gbuf
        if wrapper._accum_fresh:
            torch.mm(g2, x2, out_dtype=torch.float32, out=buf)
            wrapper._accum_fresh = False
        else:
            torch.addmm(buf, g2, x2, out_dtype=torch.float32, out=buf)
        wrapper._pending_bwd -= 1
        hook = wrapper._grad_ready_hook
        if hook is not None and wrapper._pending_bwd <= 0:
            hook(wrapper)  # the last use of the weight in this backward: its gradient is final
        return gx, None, None
