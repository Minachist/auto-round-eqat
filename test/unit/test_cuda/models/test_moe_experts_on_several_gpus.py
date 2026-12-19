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
"""Grouped MoE forward with the wrapped experts of one layer on several GPUs, with and without AR_MOE_QDQ_RECOMPUTE."""

import pytest
import torch
from torch import nn

from auto_round.modeling.fused_moe.grouped_experts import grouped_linear_experts_forward
from auto_round.wrapper import WrapperLinear

pytestmark = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs at least 2 GPUs")

NUM_EXPERTS, HIDDEN, INTERMEDIATE, TOKENS, TOP_K = 48, 256, 128, 512, 4


def _projection(in_features, out_features, device, generator):
    linear = nn.Linear(in_features, out_features, bias=False, dtype=torch.bfloat16)
    linear.weight.data.copy_(torch.randn(linear.weight.shape, generator=generator) * 0.02)
    linear.to(device)
    linear.bits, linear.sym, linear.group_size, linear.data_type = 4, True, 32, "int"
    linear.scale_dtype = torch.float16
    linear.act_bits, linear.act_data_type, linear.act_sym, linear.act_dynamic = 16, "int", True, True
    linear.act_group_size = -1
    linear.iters, linear.tuning_device = 200, str(device)
    wrapper = WrapperLinear(linear, device=str(device), enable_torch_compile=False, disable_opt_rtn=True)
    with torch.no_grad():
        wrapper.value.copy_(torch.rand(wrapper.value.shape, generator=generator) - 0.5)
    return wrapper


def _experts(devices):
    generator = torch.Generator().manual_seed(0)
    experts = nn.Module()
    experts.num_experts, experts.act_fn = NUM_EXPERTS, nn.SiLU()
    for i in range(NUM_EXPERTS):
        device = devices[i * len(devices) // NUM_EXPERTS]
        expert = nn.Module()
        expert.gate_proj = _projection(HIDDEN, INTERMEDIATE, device, generator)
        expert.up_proj = _projection(HIDDEN, INTERMEDIATE, device, generator)
        expert.down_proj = _projection(INTERMEDIATE, HIDDEN, device, generator)
        experts.add_module(str(i), expert)
    return experts


def _step(experts):
    """Output, tuning gradients and the memory that the forward keeps for the backward, per GPU."""
    generator = torch.Generator().manual_seed(1)
    hidden_states = torch.randn(TOKENS, HIDDEN, generator=generator).to("cuda:0", torch.bfloat16)
    weights, index = torch.topk(torch.randn(TOKENS, NUM_EXPERTS, generator=generator).softmax(-1), TOP_K)
    devices = range(torch.cuda.device_count())
    before = [torch.cuda.memory_allocated(device) for device in devices]
    out = grouped_linear_experts_forward(
        experts, hidden_states, index.to("cuda:0"), weights.to("cuda:0", torch.bfloat16)
    )
    kept = [torch.cuda.memory_allocated(device) - start for device, start in zip(devices, before)]
    out.float().square().mean().backward()
    grads = {name: param.grad.cpu() for name, param in experts.named_parameters() if param.grad is not None}
    return out.detach().cpu(), grads, kept


def test_recompute_is_exact_and_keeps_less_memory(monkeypatch):
    devices = [torch.device("cuda", i) for i in range(torch.cuda.device_count())]
    monkeypatch.setenv("AR_MOE_QDQ_RECOMPUTE", "0")
    reference, reference_grads, kept = _step(_experts(devices))
    monkeypatch.setenv("AR_MOE_QDQ_RECOMPUTE", "1")
    out, grads, kept_recompute = _step(_experts(devices))

    assert torch.equal(out, reference)
    assert any("value" in name for name in grads) and grads.keys() == reference_grads.keys()
    for name, grad in reference_grads.items():
        assert grad.isfinite().all() and torch.equal(grads[name], grad), name
    assert all(less < more for less, more in zip(kept_recompute, kept)), (kept_recompute, kept)
