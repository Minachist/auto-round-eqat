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
"""The fused kernels of Qwen4's residual streams, the row loss and the fused AdamW against PyTorch's operations."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from auto_round.algorithms.quantization.block_ap import norm_kernels as NK
from auto_round.algorithms.quantization.block_ap import stream_kernels as SK
from auto_round.algorithms.quantization.block_ap.optim import AdamWStates

pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEV, C, N, T = "cuda", 4, 256, 301


def _randn(*shape, scale=1.0, seed=0):
    g = torch.Generator(DEV).manual_seed(seed)
    return (scale * torch.randn(*shape, device=DEV, generator=g)).to(torch.bfloat16)


def _run(fn, inputs, gradient):
    inputs = [x.detach().clone().requires_grad_(True) for x in inputs]
    y = fn(*inputs)
    y.backward(gradient.to(y.dtype))
    return y.detach(), [x.grad for x in inputs]


def _check(fused, eager, inputs, gradient, same=1.0):
    """The forward as eager's, the gradients no further from fp64 than bf16 allows."""
    y, grads = _run(fused, inputs, gradient)
    assert float((y == _run(eager, inputs, gradient)[0]).float().mean()) >= same
    for got, want in zip(grads, _run(eager, [x.double() for x in inputs], gradient)[1]):
        torch.testing.assert_close(got.double(), want, rtol=4.1e-3, atol=4e-3 * float(want.abs().max()))


def test_mixture_and_injection():
    def mix(logits, x):
        return (torch.sigmoid(logits).unflatten(-1, (C, N)) * x.unflatten(-1, (C, N))).mean(dim=-2)

    def inject(stream, y, weights):
        return stream + (y.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)

    logits, x, stream = _randn(1, T, C * N, scale=2), _randn(1, T, C * N, seed=1), _randn(1, T, C * N, scale=3, seed=2)
    y, weights = _randn(1, T, N, seed=3), _randn(1, T, C, seed=4)
    _check(lambda a, b: SK.mix(a, b, C), mix, (logits, x), _randn(1, T, N, seed=5))
    _check(SK.inject, inject, (stream, y, weights), _randn(1, T, C * N, seed=6))


def test_row_mse():
    lengths, pred = [100, 200, 1], _randn(1, T, C * N, scale=3)
    ref, weights = pred + _randn(1, T, C * N, scale=0.1, seed=1), torch.tensor([0.5, 0.2, 0.3], device=DEV)

    def eager(p):
        wide = torch.promote_types(p.dtype, torch.float32)
        rows = zip(p.split(lengths, dim=1), ref.split(lengths, dim=1))
        return torch.stack([nn.functional.mse_loss(a.to(wide), b.to(wide)) for a, b in rows])

    got, want = _run(lambda p: SK.row_mse(p, ref, lengths), (pred,), weights), _run(eager, (pred.double(),), weights)
    torch.testing.assert_close(got[0].double(), want[0], rtol=1e-5, atol=0)
    torch.testing.assert_close(got[1][0].double(), want[1][0], rtol=4e-3, atol=1e-12)


def test_qwen4_hyper_connection_and_norms():
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    torch.manual_seed(0)
    cfg = SimpleNamespace(hc_count=C, hidden_size=N, hc_lowrank=32, rms_norm_eps=1e-6)
    eager = M.Qwen4MoeTextGatedResidual(cfg).to(DEV, torch.bfloat16)
    eager.hc_norm.weight.data.copy_(_randn(C * N, scale=0.3))
    gate = M.Qwen4MoeTextRMSNormGated(128, activation="sigmoid").to(DEV, torch.bfloat16)
    gate.weight.data.copy_(1 + _randn(128, scale=0.3))
    fused, fused_gate = copy.deepcopy(eager), copy.deepcopy(gate)
    restores = [NK.fuse_rmsnorms(fused), SK.fuse_streams(fused), NK.fuse_rmsnorms(fused_gate)]
    assert [r.count for r in restores] == [1, 1, 1]
    x, g = _randn(1, T, C * N, scale=3), _randn(1, T, N, seed=1)

    def run(module):
        h = x.clone().requires_grad_(True)
        mixed, stream, weights = module(h)
        ((mixed * g).float().sum() + weights.float().square().sum()).backward()
        return [mixed.detach(), weights.detach(), h.grad, *(p.grad for p in module.parameters())]

    def run_gate(module):
        a, b = _randn(T, 128).requires_grad_(True), _randn(T, 128, seed=1).requires_grad_(True)
        y = module(a, b)
        y.backward(_randn(T, 128, seed=2))
        return [y.detach(), a.grad, b.grad, module.weight.grad]

    for got, want in list(zip(run(fused), run(eager))) + list(zip(run_gate(fused_gate), run_gate(gate))):
        torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=1e-2 * float(want.abs().max()))
    for restore in restores:
        restore()
    assert "forward" not in fused.__dict__ and "forward" not in fused.hc_norm.__dict__


def test_fused_adamw_matches_torch():
    torch.manual_seed(0)
    shapes = [(300, 70), (5,), (4096, 3)]
    ours = [nn.Parameter(torch.randn(*s, device=DEV)) for s in shapes]
    theirs = [nn.Parameter(p.detach().clone()) for p in ours]
    kw = dict(lr=3e-3, eps=1e-15, weight_decay=0.01)
    a, b = AdamWStates(ours, **kw), torch.optim.AdamW(theirs, **kw)
    for step in range(5):
        for p, q in zip(ours, theirs):
            p.grad = torch.randn_like(p) if step != 2 or p.ndim > 1 else None  # without a gradient: left alone
            q.grad = None if p.grad is None else p.grad.clone()
        a.step()
        b.step()
    for p, q in zip(ours, theirs):
        torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("vocab", [5000, 8192])
def test_kl_terms_match_fp64(vocab):
    from auto_round.algorithms.quantization.block_ap.kl_kernels import kl_terms

    g = torch.Generator(DEV).manual_seed(0)
    z_t = 4 * torch.randn(40, vocab, device=DEV, generator=g) + 20
    z_s = z_t + 0.3 * torch.randn(40, vocab, device=DEV, generator=g)
    log_q, log_p = z_s.double().log_softmax(-1), z_t.double().log_softmax(-1)
    want = (log_p.exp() * (log_p - log_q)).sum()
    kl, grad = kl_terms(z_s.clone(), z_t.clone(), 100, torch.bfloat16, True)
    torch.testing.assert_close(kl.double(), want, rtol=2e-5, atol=0)
    ref = ((log_q.exp() - log_p.exp()) / 100).float()
    torch.testing.assert_close(grad.float(), ref, rtol=5e-3, atol=float(ref.abs().max()) * 1e-5)
    only, none = kl_terms(z_s.clone(), z_t.clone(), 100, torch.bfloat16, False)
    assert none is None
    torch.testing.assert_close(only, kl, rtol=2e-6, atol=0)
