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
"""Coordinate descent over the integers and group scales of a linear whose error is a quadratic form.

A linear that sees the inputs ``x`` and should produce ``t`` has the squared error

    ``sum_tokens |x V^T - t|^2 = tr(V H V^T) - 2 tr(C V^T) + const``,  ``H = sum x^T x``, ``C = sum t^T x``

for the weight ``V = (q - z) s``: the tokens enter through ``H`` [in, in] and ``C`` [out, in] only. :func:`descend`
starts from given integers and scales and never raises that error: ``E = V H - C`` is half the gradient; for one integer
the best value given all the others is ``v - E / H_ii`` rounded to the grid, for the scale of a group
``s - (E . q) / (q H q)``. The rows of ``V`` are independent, so a kernel walks the columns of a group in order for many
rows at once, then fits the group's scale, and one matrix product carries the change to the other columns.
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
    def _descend_kernel(
        E,
        V,
        Q,
        U,
        D,
        S,
        Z,
        H,
        O,
        I,
        G,
        A,
        LO,
        HI,
        ASYM: tl.constexpr,
        FIT: tl.constexpr,
        GS: tl.constexpr,
        NG: tl.constexpr,
        B: tl.constexpr,
        R: tl.constexpr,
    ):
        """The columns A .. A + B - 1 (NG groups of GS) of R rows: integers, then the scale, group by group."""
        rows = (tl.program_id(0) * R + tl.arange(0, R)).to(tl.int64)
        rmask = rows < O
        jj = tl.arange(0, B)
        at = rows[:, None] * I + A + jj[None, :]
        m = rmask[:, None]
        e = tl.load(E + at, mask=m, other=0.0)
        v = tl.load(V + at, mask=m, other=0.0)
        old = v
        qz = tl.zeros([R, B], dtype=tl.float32)
        best = tl.zeros([R, B], dtype=tl.float32)
        for k in range(0, NG):
            gat = rows * G + A // GS + k
            s = tl.load(S + gat, mask=rmask, other=1.0)
            if ASYM:
                z = tl.load(Z + gat, mask=rmask, other=0.0)
            for j in range(0, GS):
                c = k * GS + j
                one = (jj == c)[None, :]
                h = tl.load(H + (A + c).to(tl.int64) * I + A + jj)
                d = tl.sum(tl.where(jj == c, h, 0.0), axis=0)
                ej = tl.sum(tl.where(one, e, 0.0), axis=1)
                vj = tl.sum(tl.where(one, v, 0.0), axis=1)
                u = (vj - ej / d) / s
                if ASYM:
                    q = tl.minimum(tl.maximum(libdevice.rint(u + z), LO), HI) - z
                else:
                    q = tl.minimum(tl.maximum(libdevice.rint(u), LO), HI)
                step = q * s - vj
                e += step[:, None] * h[None, :]
                v = tl.where(one, (q * s)[:, None], v)
                qz = tl.where(one, q[:, None], qz)
                best = tl.where(one, u[:, None], best)
            if FIT:
                hq = tl.zeros([R, B], dtype=tl.float32)
                mine = (jj >= k * GS) & (jj < (k + 1) * GS)
                for j in range(0, GS):
                    c = k * GS + j
                    h = tl.load(H + (A + c).to(tl.int64) * I + A + jj)
                    qj = tl.sum(tl.where((jj == c)[None, :], qz, 0.0), axis=1)
                    hq += qj[:, None] * h[None, :]
                qg = tl.where(mine[None, :], qz, 0.0)
                den = tl.sum(qg * hq, axis=1)
                num = tl.sum(qg * e, axis=1)
                new = s - tl.where(den > 0, num / tl.where(den > 0, den, 1.0), 0.0)
                new = s * tl.minimum(tl.maximum(new / s, 0.5), 2.0)  # keeps the sign
                step = new - s
                e += step[:, None] * hq
                v = tl.where(mine[None, :], qz * new[:, None], v)
                best = tl.where(mine[None, :], best * (s / new)[:, None], best)
                tl.store(S + gat, new, mask=rmask)
        tl.store(V + at, v, mask=m)
        tl.store(Q + at, qz, mask=m)
        tl.store(U + at, best, mask=m)
        tl.store(D + rows[:, None] * B + jj[None, :], v - old, mask=m)


def _walk_reference(E, V, Q, U, H, s, z, lo, hi, gs, fit):
    """One sweep in plain PyTorch (any device): what the kernel computes."""
    for g in range(V.shape[1] // gs):
        zero = 0.0 if z is None else z[:, g]
        cols = range(g * gs, (g + 1) * gs)
        for i in cols:
            u = (V[:, i] - E[:, i] / H[i, i]) / s[:, g]
            q = (u + zero).round().clamp(lo, hi) - zero
            E += ((q * s[:, g]) - V[:, i]).unsqueeze(1) * H[i]
            V[:, i], Q[:, i], U[:, i] = q * s[:, g], q, u
        if fit:
            qg = Q[:, cols.start : cols.stop]
            hq = qg @ H[cols.start : cols.stop]
            den = (qg * hq[:, cols.start : cols.stop]).sum(1)
            num = (qg * E[:, cols.start : cols.stop]).sum(1)
            new = s[:, g] - torch.where(den > 0, num / den.clamp_min(1e-38), torch.zeros_like(den))
            new = s[:, g] * (new / s[:, g]).clamp(0.5, 2.0)
            E += (new - s[:, g]).unsqueeze(1) * hq
            V[:, cols.start : cols.stop] = qg * new.unsqueeze(1)
            U[:, cols.start : cols.stop] *= (s[:, g] / new).unsqueeze(1)
            s[:, g] = new


@torch.no_grad()
def descend(V, H, C, s, z, lo, hi, group_size, sweeps=2, fit=True):
    """``sweeps`` passes over the columns of ``V`` [out, in] (fp32, on the grid of ``s`` and ``z``).

    ``H`` [in, in] and ``C`` [out, in] are the quadratic form, ``s`` [out, groups] the signed scales (updated in place
    when ``fit``), ``z`` [out, groups] the integer zero points (``None``: symmetric), ``lo`` .. ``hi`` the ends of the
    integer grid. Returns ``(q, u)``: the integers minus the zero point, and each weight's best unrounded value given
    the others, in units of its scale."""
    O, I = V.shape
    V = V.contiguous().clone()
    E = torch.addmm(C, V, H, beta=-1)  # V H - C
    Q, U = torch.empty_like(V), torch.empty_like(V)
    if not (HAS_TRITON and V.is_cuda):
        for _ in range(sweeps):
            _walk_reference(E, V, Q, U, H, s, z, lo, hi, group_size, fit)
        return Q, U
    if not s.is_contiguous():
        raise ValueError("`s` is updated in place and must be contiguous")
    block = max(group_size, 128 // group_size * group_size)
    if I % block:
        block = group_size
    H = H.contiguous()
    zero = s if z is None else z.float().contiguous()
    D, R = torch.empty((O, block), device=V.device), 16
    for _ in range(sweeps):
        for a in range(0, I, block):
            _descend_kernel[(triton.cdiv(O, R),)](
                E,
                V,
                Q,
                U,
                D,
                s,
                zero,
                H,
                O,
                I,
                I // group_size,
                a,
                float(lo),
                float(hi),
                ASYM=z is not None,
                FIT=fit,
                GS=group_size,
                NG=block // group_size,
                B=block,
                R=R,
                num_warps=8,
            )
            E.addmm_(D, H[a : a + block])
    return Q, U
