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


class AdamWStates(torch.optim.Optimizer):
    """AdamW (decoupled weight decay, bias-corrected) with a per-group ``state_dtype``.

    Groups with ``state_dtype=torch.bfloat16`` keep exp_avg and exp_avg_sq in bf16 (half the optimizer
    memory) and do the update in fp32: the moments are read into fp32, updated, used for this step's
    update unrounded and written back with stochastic rounding. Other groups keep fp32 states and do
    the same arithmetic as ``torch.optim.AdamW`` (non-fused).

    The random stream is one generator per device seeded with ``seed``: under data parallelism the
    replicated parameters stay identical across ranks as long as every rank steps the same bf16-state
    parameters in the same order (Block-AP keeps the expert-parallel experts, which differ by rank, as the
    only bf16 groups in that case, or replicates all of them)."""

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
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            sdtype = group.get("state_dtype") or torch.float32
            for p in group["params"]:
                if p.grad is None:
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
        return loss
