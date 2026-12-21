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
                # stochastic rounding as in store_bf16_stochastic; 2 x 16 random bits from a hash of the position
                h = offs.to(tl.uint32) * 0x9E3779B1 + SEED
                h = (h ^ (h >> 16)) * 0x85EBCA6B
                h = (h ^ (h >> 13)) * 0xC2B2AE35
                h = h ^ (h >> 16)
                mb = (m.to(tl.uint32, bitcast=True) + (h & 0xFFFF)) & 0xFFFF0000
                vb = (v.to(tl.uint32, bitcast=True) + (h >> 16)) & 0xFFFF0000
                m = mb.to(tl.float32, bitcast=True)
                v = vb.to(tl.float32, bitcast=True)
            tl.store(M + offs, m.to(M.dtype.element_ty), mask=mask)
            tl.store(V + offs, v.to(V.dtype.element_ty), mask=mask)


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
    and is updated by one fused kernel with the same arithmetic. Each expert has its own step count, and the ones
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
                if getattr(p, "bap_members", None):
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
            state = self.state[p]
            sdtype = group.get("state_dtype") or torch.float32
            members = p.bap_members
            if not state:
                state["step"] = [0] * members
                state["index"] = len(self.state)
                state["exp_avg"] = torch.zeros_like(p, dtype=sdtype, memory_format=torch.preserve_format)
                state["exp_avg_sq"] = torch.zeros_like(p, dtype=sdtype, memory_format=torch.preserve_format)
            beta1, beta2 = group["betas"]
            live = getattr(p, "bap_live", None) or [True] * members
            for k in range(members):
                state["step"][k] += int(live[k])
                t = max(1, state["step"][k])
                hyper.append((float(live[k]), group["lr"] / (1 - beta1**t), math.sqrt(1 - beta2**t)))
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
                p.grad,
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
