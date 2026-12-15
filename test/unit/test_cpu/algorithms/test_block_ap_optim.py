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
"""AdamWStates (Block-AP adam_state_dtype): fp32 states match torch AdamW, bf16 states track them."""

import torch

from auto_round.algorithms.quantization.block_ap.optim import AdamWStates, store_bf16_stochastic


def _run(opt_cls, state_dtype=None, steps=200, seed=0, **kw):
    torch.manual_seed(seed)
    target = torch.randn(64, 48, dtype=torch.float64).float()
    p = torch.nn.Parameter(torch.zeros(64, 48))
    group = {"params": [p], "lr": 1e-2, "eps": 1e-15}
    if state_dtype is not None:
        group["state_dtype"] = state_dtype
    opt = opt_cls([group], **kw)
    gen = torch.Generator().manual_seed(seed + 1)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        noise = torch.randn(p.shape, generator=gen) * 0.3
        loss = ((p - target - noise) ** 2).sum()
        loss.backward()
        opt.step()
    return p.detach(), opt


def test_fp32_states_match_torch_adamw():
    ref, _ = _run(torch.optim.AdamW, weight_decay=0.01, foreach=False)
    got, opt = _run(AdamWStates, weight_decay=0.01)
    assert opt.state[opt.param_groups[0]["params"][0]]["exp_avg"].dtype == torch.float32
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)


def test_bf16_states_track_fp32():
    ref, _ = _run(AdamWStates)
    got, opt = _run(AdamWStates, state_dtype=torch.bfloat16)
    st = opt.state[opt.param_groups[0]["params"][0]]
    assert st["exp_avg"].dtype == torch.bfloat16 and st["exp_avg_sq"].dtype == torch.bfloat16
    rel = (got - ref).norm() / ref.norm()
    assert rel < 2e-2, rel


def test_stochastic_rounding_is_unbiased_and_lets_v_decay():
    gen = torch.Generator().manual_seed(0)
    x = torch.full((200000,), 1.0 + 1.0 / 1024, dtype=torch.float32)  # between two bf16 values
    out = torch.empty_like(x, dtype=torch.bfloat16)
    store_bf16_stochastic(out, x, gen)
    assert abs(out.float().mean().item() - x[0].item()) < 2e-5
    neg = torch.empty_like(out)
    store_bf16_stochastic(neg, -x, gen)
    assert abs(neg.float().mean().item() + x[0].item()) < 2e-5
    # exp_avg_sq decaying by beta2 with no new gradient: round-to-nearest sticks, stochastic rounding decays
    v_rn = torch.ones(100000, dtype=torch.bfloat16)
    v_sr = torch.ones(100000, dtype=torch.bfloat16)
    for _ in range(500):
        v_rn = (v_rn.float() * 0.999).to(torch.bfloat16)
        store_bf16_stochastic(v_sr, v_sr.float() * 0.999, gen)
    assert v_rn.float().mean().item() == 1.0
    assert abs(v_sr.float().mean().item() - 0.999**500) < 5e-3
