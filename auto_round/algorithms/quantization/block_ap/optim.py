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
"""AdamW whose moment estimates can be kept in bf16 (Block-AP's ``adam_state_dtype="bf16"``)."""

from __future__ import annotations

import math

import torch

try:  # pragma: no cover - import guard
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False

_LOW16 = -65536  # 0xFFFF0000 as int32: keeps the bits a bf16 holds


def store_bf16_stochastic(dst: torch.Tensor, src: torch.Tensor, generator: torch.Generator | None) -> None:
    """Write the fp32 ``src`` into the bf16 ``dst`` with stochastic rounding (unbiased in expectation).

    Round-to-nearest cannot hold AdamW's second moment in bf16: with beta2 = 0.999 the per-step decay
    (0.1 %) is below half a bf16 ulp (0.2 to 0.4 %), so exp_avg_sq would never shrink. Adding uniform
    noise to the 16 bits bf16 drops and truncating rounds up with probability equal to the dropped
    fraction. On the int32 view the add carries into the magnitude for either sign, so it is the same
    rule for negative values."""
    bits = src.contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, device=bits.device, generator=generator)
    dst.copy_((bits + noise).bitwise_and_(_LOW16).view(torch.float32))


if HAS_TRITON:

    @triton.jit
    def _noise(offs, SEED):
        """2 x 16 random bits from a hash of the position (for the rounding of :func:`store_bf16_stochastic`)."""
        h = offs.to(tl.uint32) * 0x9E3779B1 + SEED
        h = (h ^ (h >> 16)) * 0x85EBCA6B
        h = (h ^ (h >> 13)) * 0xC2B2AE35
        return h ^ (h >> 16)

    @triton.jit
    def _adamw_stack_kernel(
        P,
        G,
        M,
        V,
        HYPER,
        COEF,
        N,
        SEED,
        BETA1,
        BETA2,
        EPS,
        DECAY,
        BF16: tl.constexpr,
        CLIP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        member = tl.program_id(1)
        live = tl.load(HYPER + member * 3) != 0.0
        if live:
            step_size = tl.load(HYPER + member * 3 + 1)
            root_bias2 = tl.load(HYPER + member * 3 + 2)
            inner = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = inner < N
            offs = member.to(tl.int64) * N + inner
            g = tl.load(G + offs, mask=mask, other=0.0)
            if CLIP:
                g = g * tl.load(COEF)
            p = tl.load(P + offs, mask=mask, other=0.0) * DECAY
            m = tl.load(M + offs, mask=mask, other=0.0).to(tl.float32)
            v = tl.load(V + offs, mask=mask, other=0.0).to(tl.float32)
            m = m + (g - m) * (1.0 - BETA1)
            v = v * BETA2 + g * g * (1.0 - BETA2)
            tl.store(P + offs, p - step_size * m / (tl.sqrt(v) / root_bias2 + EPS), mask=mask)
            if BF16:
                h = _noise(offs, SEED)
                mb = (m.to(tl.uint32, bitcast=True) + (h & 0xFFFF)) & 0xFFFF0000
                vb = (v.to(tl.uint32, bitcast=True) + (h >> 16)) & 0xFFFF0000
                m = mb.to(tl.float32, bitcast=True)
                v = vb.to(tl.float32, bitcast=True)
            tl.store(M + offs, m.to(M.dtype.element_ty), mask=mask)
            tl.store(V + offs, v.to(V.dtype.element_ty), mask=mask)


    @triton.jit
    def _unit_step_kernel(
        GW,
        U,
        MU,
        VU,
        S0,
        SIGN,
        LS,
        ML,
        VL,
        Z,
        MZ,
        VZ,
        OUT,
        SQ,
        HYPER,
        ROWS_M,
        I,
        G,
        SEED,
        BETA1,
        BETA2,
        EPS_U,
        EPS_L,
        EPS_Z,
        DECAY_U,
        DECAY_L,
        DECAY_Z,
        SMIN,
        SMAX,
        QMIN,
        QMAX,
        ASYM: tl.constexpr,
        BF16: tl.constexpr,
        BLOCK_O: tl.constexpr,
        GS: tl.constexpr,
    ):
        member = tl.program_id(1)
        hyper = HYPER + member * 7
        if tl.load(hyper) != 0.0:
            inner = tl.program_id(0) * BLOCK_O + tl.arange(0, BLOCK_O)
            rmask = inner < ROWS_M
            rows = member.to(tl.int64) * ROWS_M + inner
            pid_g = tl.program_id(2)
            gofs = rows * G + pid_g
            offs = rows[:, None] * I + pid_g * GS + tl.arange(0, GS)[None, :]
            m = rmask[:, None]
            s0 = tl.load(S0 + gofs, mask=rmask, other=1.0)
            sign = tl.load(SIGN + gofs, mask=rmask, other=1.0)
            ls = tl.load(LS + gofs, mask=rmask, other=0.0)
            e = libdevice.exp(ls)
            s = tl.minimum(tl.maximum(e, SMIN), SMAX) * sign
            u = tl.load(U + offs, mask=m, other=0.0)
            g = tl.load(GW + offs, mask=m, other=0.0).to(tl.float32)
            # the gradients of u, log|s| and the zero point: as _qdq_bwd_kernel
            t = libdevice.div_rn(u * s0[:, None], s[:, None])
            r = libdevice.rint(t)
            if ASYM:
                zf = tl.load(Z + gofs, mask=rmask, other=0.0)
                z = tl.minimum(tl.maximum(libdevice.rint(zf), 0.0), QMAX)
                r = r + z[:, None]
            inr = (r >= QMIN) & (r <= QMAX)
            q = tl.minimum(tl.maximum(r, QMIN), QMAX)
            if ASYM:
                q = q - z[:, None]
                gz = tl.sum(tl.where(inr, 0.0, g), axis=1) * -s
            gl = tl.sum(g * (q - tl.where(inr, t, 0.0)), axis=1) * sign * e
            gu = tl.where(inr, g, 0.0) * s0[:, None]
            tl.store(SQ + gofs, tl.sum(gu * gu, axis=1), mask=rmask)
            # AdamW on u: as _adamw_stack_kernel
            mu = tl.load(MU + offs, mask=m, other=0.0).to(tl.float32)
            vu = tl.load(VU + offs, mask=m, other=0.0).to(tl.float32)
            mu = mu + (gu - mu) * (1.0 - BETA1)
            vu = vu * BETA2 + gu * gu * (1.0 - BETA2)
            u = u * DECAY_U - tl.load(hyper + 1) * mu / (tl.sqrt(vu) / tl.load(hyper + 2) + EPS_U)
            tl.store(U + offs, u, mask=m)
            if BF16:
                h = _noise(offs, SEED)
                mu = ((mu.to(tl.uint32, bitcast=True) + (h & 0xFFFF)) & 0xFFFF0000).to(tl.float32, bitcast=True)
                vu = ((vu.to(tl.uint32, bitcast=True) + (h >> 16)) & 0xFFFF0000).to(tl.float32, bitcast=True)
            tl.store(MU + offs, mu.to(MU.dtype.element_ty), mask=m)
            tl.store(VU + offs, vu.to(VU.dtype.element_ty), mask=m)
            # on log|s|
            ml = tl.load(ML + gofs, mask=rmask, other=0.0)
            vl = tl.load(VL + gofs, mask=rmask, other=0.0)
            ml = ml + (gl - ml) * (1.0 - BETA1)
            vl = vl * BETA2 + gl * gl * (1.0 - BETA2)
            ls = ls * DECAY_L - tl.load(hyper + 3) * ml / (tl.sqrt(vl) / tl.load(hyper + 4) + EPS_L)
            tl.store(LS + gofs, ls, mask=rmask)
            tl.store(ML + gofs, ml, mask=rmask)
            tl.store(VL + gofs, vl, mask=rmask)
            s = tl.minimum(tl.maximum(libdevice.exp(ls), SMIN), SMAX) * sign
            r = libdevice.rint(libdevice.div_rn(u * s0[:, None], s[:, None]))
            # on the zero point (a step size of 0: not trained)
            if ASYM:
                step_z = tl.load(hyper + 5)
                if step_z != 0.0:
                    mz = tl.load(MZ + gofs, mask=rmask, other=0.0)
                    vz = tl.load(VZ + gofs, mask=rmask, other=0.0)
                    mz = mz + (gz - mz) * (1.0 - BETA1)
                    vz = vz * BETA2 + gz * gz * (1.0 - BETA2)
                    zf = zf * DECAY_Z - step_z * mz / (tl.sqrt(vz) / tl.load(hyper + 6) + EPS_Z)
                    tl.store(Z + gofs, zf, mask=rmask)
                    tl.store(MZ + gofs, mz, mask=rmask)
                    tl.store(VZ + gofs, vz, mask=rmask)
                z = tl.minimum(tl.maximum(libdevice.rint(zf), 0.0), QMAX)
                wq = (tl.minimum(tl.maximum(r + z[:, None], QMIN), QMAX) - z[:, None]) * s[:, None]
            else:
                wq = tl.minimum(tl.maximum(r, QMIN), QMAX) * s[:, None]
            # the fake-quantized weight of the next step: as _qdq_fwd_kernel
            tl.store(OUT + offs, wq.to(OUT.dtype.element_ty), mask=m)


#: Largest group the one-pass update takes (a group is one tile of its kernel).
UNIT_STEP_GROUP = 128


class AdamWStates(torch.optim.Optimizer):
    """AdamW (decoupled weight decay, bias-corrected) with a per-group ``state_dtype``.

    Groups with ``state_dtype=torch.bfloat16`` keep exp_avg and exp_avg_sq in bf16 (half the optimizer
    memory) and do the update in fp32: the moments are read into fp32, updated, used for this step's
    update unrounded and written back with stochastic rounding. Other groups keep fp32 states and do
    the same arithmetic as ``torch.optim.AdamW`` (non-fused).

    The random stream is one generator per device seeded with ``seed``: under data parallelism the
    replicated parameters stay identical across ranks as long as every rank steps the same bf16-state
    parameters in the same order (Block-AP keeps the expert-parallel experts, which differ by rank, as the
    only bf16 groups in that case, or replicates all of them).

    A parameter with ``bap_members`` (an :class:`ExpertStack`'s) holds that many experts along its first dimension
    and is updated by one fused kernel with the same arithmetic, as are other fp32 parameters on the GPU (as one
    member; the noise of bf16 states is a hash there). Each expert has its own step count, and the ones
    ``bap_live`` marks as without a gradient are left alone. ``bap_grad_scale`` (a 0-dim tensor, the clipping
    factor) multiplies the gradient on the way in."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, seed: int = 0):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, state_dtype=torch.float32)
        super().__init__(params, defaults)
        self._seed = int(seed) & 0x7FFFFFFFFFFFFFFF
        self._generators: dict = {}

    def _generator(self, device: torch.device) -> torch.Generator:
        key = str(device)
        gen = self._generators.get(key)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(self._seed)
            self._generators[key] = gen
        return gen

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        stacks = []
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            sdtype = group.get("state_dtype") or torch.float32
            for p in group["params"]:
                if p.grad is None:
                    continue
                plain = p.dtype == torch.float32 and p.is_cuda and p.is_contiguous()
                if getattr(p, "bap_members", None) or (HAS_TRITON and plain):
                    stacks.append((group, p))
                    continue
                grad = p.grad if p.grad.dtype == torch.float32 else p.grad.float()
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, dtype=sdtype, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=sdtype, memory_format=torch.preserve_format)
                state["step"] += 1
                t = state["step"]
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                if exp_avg.dtype == torch.float32:
                    m = exp_avg.lerp_(grad, 1 - beta1)
                    v = exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                else:
                    m = exp_avg.float().lerp_(grad, 1 - beta1)
                    v = exp_avg_sq.float().mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                    gen = self._generator(p.device)
                    store_bf16_stochastic(exp_avg, m, gen)
                    store_bf16_stochastic(exp_avg_sq, v, gen)
                if wd:
                    p.mul_(1 - lr * wd)
                bias1 = 1 - beta1**t
                bias2 = 1 - beta2**t
                denom = v.sqrt().div_(math.sqrt(bias2)).add_(eps)
                if p.dtype == torch.float32:
                    p.addcdiv_(m, denom, value=-lr / bias1)
                else:
                    p.copy_(p.float().addcdiv_(m, denom, value=-lr / bias1))
        if stacks:
            self._step_stacks(stacks)
        return loss

    def _step_stacks(self, stacks) -> None:
        if not HAS_TRITON:
            raise RuntimeError("expert stacks need Triton")
        hyper, jobs = [], []
        for group, p in stacks:
            members = getattr(p, "bap_members", None) or 1
            live = getattr(p, "bap_live", None) or [True] * members
            state = self._stack_state(group, p, members)
            hyper += [(float(on), *n) for on, n in zip(live, self._advance(group, state, live))]
            jobs.append((group, p, state, members))
        self._stack_steps = getattr(self, "_stack_steps", 0) + 1
        # every stack's per-expert numbers in one copy to the device
        device = stacks[0][1].device
        hyper = torch.tensor(hyper, dtype=torch.float32).pin_memory().to(device, non_blocking=True)
        start = 0
        for group, p, state, members in jobs:
            n = p.numel() // members
            coef = getattr(p, "bap_grad_scale", None)
            seed = hash((self._seed, self._stack_steps, state["index"])) & 0x7FFFFFFF
            _adamw_stack_kernel[(triton.cdiv(n, 4096), members)](
                p,
                p.grad.float().contiguous(),
                state["exp_avg"],
                state["exp_avg_sq"],
                hyper[start : start + members],
                coef if coef is not None else hyper,
                n,
                seed,
                group["betas"][0],
                group["betas"][1],
                group["eps"],
                1.0 - group["lr"] * group["weight_decay"],
                BF16=state["exp_avg"].dtype == torch.bfloat16,
                CLIP=coef is not None,
                BLOCK=4096,
                num_warps=4,
            )
            start += members

    def _stack_state(self, group, p, members: int) -> dict:
        state = self.state[p]
        if not state:
            sdtype = group.get("state_dtype") or torch.float32
            state["step"] = [0] * members
            state["index"] = len(self.state)
            state["exp_avg"] = torch.zeros_like(p, dtype=sdtype, memory_format=torch.preserve_format)
            state["exp_avg_sq"] = torch.zeros_like(p, dtype=sdtype, memory_format=torch.preserve_format)
        return state

    @staticmethod
    def _advance(group, state, live) -> list[tuple[float, float]]:
        """Count the step of the members with a gradient; each member's (bias-corrected step size, sqrt of bias 2)."""
        beta1, beta2 = group["betas"]
        out = []
        for k, on in enumerate(live):
            state["step"][k] += int(on)
            t = max(1, state["step"][k])
            out.append((group["lr"] / (1 - beta1**t), math.sqrt(1 - beta2**t)))
        return out

    # ------------------------------------------------------------- one pass per linear
    @staticmethod
    def takes_unit(unit) -> bool:
        """Whether :meth:`unit_step` can update this wrapper (or :class:`ExpertStack`)."""
        size = unit.group_size
        return (
            HAS_TRITON
            and unit.fused
            and unit.param_mode == "relative"
            and size <= UNIT_STEP_GROUP
            and size & (size - 1) == 0
            and unit.weight_param().requires_grad
            and unit.scale_param().requires_grad
        )

    @torch.no_grad()
    def unit_step(self, units, grads: dict | None = None) -> torch.Tensor | None:
        """The whole update of cached wrappers in one read and one write of their tensors: ``backward_qdq``, the AdamW
        step of the weight, the scale and the zero point, and ``refresh``, with the same arithmetic. No gradient norm
        is applied; the squared norm of the weight gradients is returned (``None``: nothing had a gradient).
        ``grads``: ``id(unit)`` -> a buffer to read its weight gradient from instead of its own."""
        groups = {id(p): group for group in self.param_groups for p in group["params"]}
        hyper, jobs = [], []
        for unit in units:
            members = getattr(unit, "_members", None)
            live = [not m._accum_fresh for m in members] if members else [not unit._accum_fresh]
            if not any(live):
                continue
            trained = [unit.weight_param(), unit.scale_param()] + ([] if unit.sym else [unit.zero_point])
            states, columns = [], [[float(on) for on in live]]
            for p in trained:
                group = groups.get(id(p))
                if group is None:  # the zero point with a learning rate of 0
                    states.append((None, None))
                    columns += [[0.0] * len(live), [1.0] * len(live)]
                    continue
                state = self._stack_state(group, p, len(live))
                states.append((group, state))
                columns += [list(c) for c in zip(*self._advance(group, state, live))]
            columns += [[0.0] * len(live)] * (7 - len(columns))
            hyper += zip(*columns)
            jobs.append((unit, trained, states, len(live)))
        if not jobs:
            return None
        self._stack_steps = getattr(self, "_stack_steps", 0) + 1
        device = jobs[0][1][0].device
        hyper = torch.tensor(hyper, dtype=torch.float32).pin_memory().to(device, non_blocking=True)
        from auto_round.algorithms.quantization.block_ap import wrapper as W

        start, norms = 0, []
        for unit, trained, states, members in jobs:
            u, log_scale = trained[0], trained[1]
            (gu, su), (gl, sl) = states[:2]
            zero, (gz, sz) = (trained[2], states[2]) if len(trained) > 2 else (log_scale, (None, None))
            size, rows = unit.group_size, unit.out_features // members
            low, high = (0.0, float(unit.qmax)) if not unit.sym else (-float(unit.half_range), unit.half_range - 1.0)
            block = max(1, min(rows, 4096 // size))
            gw = (grads or {}).get(id(unit), unit._gbuf)
            sq = torch.zeros_like(unit.s0)
            beta1, beta2 = gu["betas"]
            decay = [1.0 - g["lr"] * g["weight_decay"] if g else 1.0 for g in (gu, gl, gz)]
            _unit_step_kernel[(triton.cdiv(rows, block), members, unit.in_features // size)](
                gw,
                u,
                su["exp_avg"],
                su["exp_avg_sq"],
                unit.s0,
                unit.scale_sign,
                log_scale,
                sl["exp_avg"],
                sl["exp_avg_sq"],
                zero,
                sz["exp_avg"] if sz else sl["exp_avg"],
                sz["exp_avg_sq"] if sz else sl["exp_avg_sq"],
                unit._wq,
                sq,
                hyper[start : start + members],
                rows,
                unit.in_features,
                unit.in_features // size,
                hash((self._seed, self._stack_steps, su["index"])) & 0x7FFFFFFF,
                beta1,
                beta2,
                gu["eps"],
                gl["eps"],
                gz["eps"] if gz else 0.0,
                *decay,
                W.SCALE_MIN,
                W.SCALE_MAX,
                low,
                high,
                ASYM=not unit.sym,
                BF16=su["exp_avg"].dtype == torch.bfloat16,
                BLOCK_O=block,
                GS=size,
                num_warps=4,
            )
            start += members
            norms.append(sq.sum())
        return torch.stack(norms).sum()
