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
"""Fused Block-AP / E2E-QP kernels against the reference torch graphs (CUDA + Triton)."""

import itertools

import pytest
import torch

from auto_round.algorithms.quantization.block_ap import e2e as E
from auto_round.algorithms.quantization.block_ap import kernels as K

pytestmark = pytest.mark.skipif(
    not K.fused_available("cuda") if torch.cuda.is_available() else True, reason="needs CUDA and Triton"
)


def _grid(bits, sym, rel, O, I, gs):
    w = torch.randn(O, I, device="cuda") * 0.02
    groups = w.view(O, -1, gs)
    qmin, qmax = K.grid_range(bits, sym)
    if sym:
        sign = torch.where(torch.rand(O, I // gs, device="cuda") < 0.5, -1.0, 1.0)
        s, z = groups.abs().amax(-1) / 2 ** (bits - 1) * sign, None
    else:
        s = (groups.amax(-1) - groups.amin(-1)) / qmax * 0.8
        z = (-(groups.amin(-1) / s)).round().clamp(0, qmax)
    s0 = s.abs() * 1.1 if rel else None
    p = (groups / s0.unsqueeze(-1)).reshape(O, I) if rel else w
    return p, s.contiguous(), None if z is None else z.contiguous(), s0


@pytest.mark.parametrize(
    "bits,sym,rel,gs", list(itertools.product([2, 3, 4, 8], [False, True], [False, True], [64, 128]))
)
def test_qdq_matches_reference(bits, sym, rel, gs):
    torch.manual_seed(bits * 10 + gs)
    p, s, z, s0 = _grid(bits, sym, rel, 130, 1024, gs)
    ref, _ = K.qdq_reference(p, s, z, s0, bits, sym, gs)
    out = K.qdq_forward(p, s, z, s0, bits, sym, gs)
    assert torch.equal(out, ref.to(torch.bfloat16))  # same bits as the torch graph
    g = torch.randn_like(p)
    want = K.qdq_reference_backward(g, p, s, z, s0, bits, sym, gs)
    got = K.qdq_backward(g.clone(), p, s, z, s0, bits, sym, gs)
    for a, b in zip(got, want):
        if b is not None:
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6 * float(b.abs().max()))


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_dequant_matches_scaled_ints(bits):
    torch.manual_seed(bits)
    O, I, gs = 96, 1024, 128
    cb = K.container_bits(bits)
    codes = torch.randint(0, 2**bits, (O, I), device="cuda")
    zoff = torch.randint(0, 2**bits, (O, I // gs), device="cuda").float()
    scale = torch.rand(O, I // gs, device="cuda") * 0.02 + 1e-3
    d = codes.float().view(O, -1, gs) - zoff.unsqueeze(-1)
    packed = K.pack_codes(codes, cb)
    assert torch.equal(K.unpack_codes(packed, cb, I), codes.to(torch.int32))
    assert torch.equal(K.dq_forward(packed, zoff, scale, cb, gs, I), (d * scale.unsqueeze(-1)).view(O, I).bfloat16())
    gw = torch.randn(O, I, device="cuda").bfloat16()
    torch.testing.assert_close(
        K.dq_backward(gw, packed, zoff, cb, gs, I), (gw.float().view(O, -1, gs) * d).sum(-1), rtol=1e-5, atol=1e-5
    )


def test_chunked_kl_matches_autograd():
    torch.manual_seed(0)
    n, H, V = 300, 256, 5000
    hs = torch.randn(n, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ht = torch.randn(n, H, device="cuda", dtype=torch.bfloat16)
    W = (torch.randn(V, H, device="cuda") * 0.05).bfloat16()
    loss = E.ChunkedKL.apply(hs, ht, W, 128)
    loss.backward()
    got = hs.grad.float().clone()
    hs.grad = None
    ls, lt = (hs.float() @ W.float().t()).log_softmax(-1), (ht.float() @ W.float().t()).log_softmax(-1)
    ref = (lt.exp() * (lt - ls)).sum() / n
    ref.backward()
    torch.testing.assert_close(loss.detach(), ref.detach(), rtol=1e-5, atol=1e-6)
    assert float((got - hs.grad.float()).abs().max() / hs.grad.float().abs().max()) < 1e-2  # bf16 gradient


def test_wrapper_fused_step_matches_unfused():
    """One optimizer step's gradients: cached weight + fp32 accumulation vs the autograd graph per micro batch."""
    from auto_round.algorithms.quantization.block_ap.wrapper import WrapperLinearBlockAP

    torch.manual_seed(0)
    for mode in ("abs", "relative"):
        grads = []
        for fused in (False, True):
            torch.manual_seed(0)
            lin = torch.nn.Linear(512, 384, bias=False, device="cuda", dtype=torch.bfloat16)
            lin.bits, lin.group_size, lin.sym, lin.data_type, lin.act_bits = 3, 128, False, "int", 16
            w = WrapperLinearBlockAP(lin, device="cuda", param_mode=mode, fused_qdq=fused)
            if fused:
                w.enable_cache(torch.bfloat16)
            xs = [torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
            for x in xs:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    (w(x).float().pow(2).mean() / len(xs)).backward()
            if fused:
                w.backward_qdq()
            grads.append([p.grad.detach().clone() for p in (w.weight_param(), w.scale_param(), w.zero_point)])
        for a, b in zip(*grads):
            # the unfused path has bf16 weight gradients per micro batch, the fused one fp32: compare loosely
            assert float((a - b).abs().max() / b.abs().max()) < 2e-2


def test_e2e_linear_matches_reference():
    torch.manual_seed(0)
    O, I, gs, bits = 384, 1024, 128, 3
    codes = torch.randint(0, 2**bits, (O, I), device="cuda")
    zoff = torch.randint(0, 2**bits, (O, I // gs), device="cuda").float()
    scale = torch.rand(O, I // gs, device="cuda") * 0.02 + 1e-3
    m = E.E2EQuantLinear(codes, zoff, scale, gs, bits, None, "log").cuda()
    x = torch.randn(2, 64, I, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    m(x).float().pow(2).mean().backward()
    th = scale.log().clone().requires_grad_(True)
    x2 = x.detach().clone().requires_grad_(True)
    w = ((codes.float().view(O, -1, gs) - zoff.unsqueeze(-1)) * th.exp().unsqueeze(-1)).view(O, I).bfloat16()
    torch.nn.functional.linear(x2, w).float().pow(2).mean().backward()
    torch.testing.assert_close(m.theta.grad, th.grad, rtol=1e-5, atol=1e-9)
    assert torch.equal(x.grad, x2.grad)
    assert torch.equal(m.to_linear().weight, w)


def test_rotating_shares():
    for gb, world in [(8, 3), (8, 2), (7, 4), (2, 3)]:
        seen = [0] * world
        for step in range(world * 5):
            s = E.rotating_shares(gb, world, step)
            assert sum(s) == gb and max(s) - min(s) <= 1
            seen = [a + b for a, b in zip(seen, s)]
        assert max(seen) - min(seen) <= 0  # every rank takes the same number over world steps


# ---- fused RMSNorm (norm_kernels) ----

from auto_round.algorithms.quantization.block_ap import norm_kernels as NK  # noqa: E402


def _qwen_norms():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    return M.Qwen3_5RMSNorm, M.Qwen3_5RMSNormGated


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


@pytest.mark.parametrize("n,rows", [(128, 4096), (256, 2048), (2560, 512), (5120, 256), (300, 77)])
def test_rms_norm_matches_eager(n, rows):
    norm_cls, _ = _qwen_norms()
    torch.manual_seed(0)
    m = norm_cls(n).to("cuda", torch.bfloat16)
    with torch.no_grad():
        m.weight.normal_(0, 0.3)
    m.weight.requires_grad_(False)
    x = (torch.randn(rows, n, device="cuda") * 3).to(torch.bfloat16).requires_grad_(True)
    gy = torch.randn(rows, n, device="cuda", dtype=torch.bfloat16)
    ye = m(x)
    (ge,) = torch.autograd.grad(ye, x, gy)
    yf = NK.rms_norm(x, m.weight, m.eps)
    (gf,) = torch.autograd.grad(yf, x, gy)
    assert yf.dtype == ye.dtype and yf.shape == ye.shape
    assert float((yf != ye).float().mean()) < 1e-3  # only last-place differences from the summation order
    assert float((yf.float() - ye.float()).abs().max()) <= float(ye.float().abs().max()) * 2**-7
    assert _rel(gf, ge) < 1e-3


def test_rms_norm_strided_rows():
    """q_norm runs on one half of a chunked projection (row stride twice the width)."""
    norm_cls, _ = _qwen_norms()
    m = norm_cls(256).to("cuda", torch.bfloat16)
    m.weight.requires_grad_(False)
    base = torch.randn(2, 64, 4, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q = torch.chunk(base, 2, dim=-1)[0]
    assert not q.is_contiguous()
    gy = torch.randn(2, 64, 4, 256, device="cuda", dtype=torch.bfloat16)
    ye = m(q)
    (ge,) = torch.autograd.grad(ye, base, gy)
    yf = NK.rms_norm(q, m.weight, m.eps)
    (gf,) = torch.autograd.grad(yf, base, gy)
    assert float((yf != ye).float().mean()) < 1e-3
    assert _rel(gf, ge) < 1e-3


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_gated_rms_norm_matches_eager(weight_dtype):
    _, gated_cls = _qwen_norms()
    torch.manual_seed(1)
    g = gated_cls(128).to("cuda")
    g.weight.data = (torch.randn(128, device="cuda") * 0.3 + 1).to(weight_dtype)
    g.weight.requires_grad_(False)
    x = torch.randn(8192, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    z = (torch.randn(8192, 128, device="cuda") * 2).to(torch.bfloat16).requires_grad_(True)
    gy = torch.randn(8192, 128, device="cuda", dtype=torch.bfloat16)
    ye = g(x, z)
    gxe, gze = torch.autograd.grad(ye, (x, z), gy)
    yf = NK.gated_rms_norm(x, z, g.weight, g.variance_epsilon)
    gxf, gzf = torch.autograd.grad(yf, (x, z), gy)
    assert yf.dtype == ye.dtype
    assert float((yf != ye).float().mean()) < 1e-3
    assert _rel(gxf, gxe) < 1e-3 and _rel(gzf, gze) < 1e-3


def test_fuse_rmsnorms_patch_and_restore():
    norm_cls, gated_cls = _qwen_norms()
    block = torch.nn.ModuleDict({"a": norm_cls(64), "b": gated_cls(64), "c": torch.nn.LayerNorm(64)}).to(
        "cuda", torch.bfloat16
    )
    for p in block.parameters():
        p.requires_grad_(False)
    restore = NK.fuse_rmsnorms(block)
    assert restore.count == 2 and "forward" in block["a"].__dict__ and "forward" not in block["c"].__dict__
    x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
    assert torch.equal(block["a"](x), NK.rms_norm(x, block["a"].weight, block["a"].eps))
    block["a"].float()  # not a supported input dtype: the eager forward
    assert block["a"](x.float()).dtype == torch.float32
    assert NK.fuse_rmsnorms(block).count == 0  # already patched: not patched twice
    restore()
    assert "forward" not in block["a"].__dict__ and "forward" not in block["b"].__dict__


@pytest.mark.parametrize("gated", [False, True])
def test_norm_weight_gradient(gated):
    """Block-AP trains the norm weights (train_fp_params="efficientqat"): the fused backward returns it."""
    norm_cls, gated_cls = _qwen_norms()
    torch.manual_seed(2)
    n, rows = (128, 20000) if gated else (2560, 3000)
    m = (gated_cls(n) if gated else norm_cls(n)).to("cuda", torch.bfloat16)
    with torch.no_grad():
        m.weight.normal_(1.0 if gated else 0.0, 0.3)
    x = torch.randn(rows, n, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    z = torch.randn(rows, n, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gy = torch.randn(rows, n, device="cuda", dtype=torch.bfloat16)
    args = (x, z) if gated else (x,)
    ye = m(*args)
    want = torch.autograd.grad(ye, (*args, m.weight), gy)
    restore = NK.fuse_rmsnorms(m)
    yf = m(*args)
    got = torch.autograd.grad(yf, (*args, m.weight), gy)
    restore()
    for g, w in zip(got, want):
        assert g.dtype == w.dtype and _rel(g, w) < 5e-3


def test_sampled_products_are_unbiased_and_beat_a_uniform_draw():
    g = torch.Generator("cuda").manual_seed(0)
    n, share = 512, 0.25
    size = torch.rand(n, 1, device="cuda", generator=g).pow(8) * 20 + 0.05  # a few rows make up most of the sum
    a = torch.randn(n, 24, device="cuda", generator=g) * size
    x = torch.randn(n, 40, device="cuda", generator=g)
    want = a.T @ x
    torch.manual_seed(1)
    draws, counts = [], []
    for _ in range(600):
        ga, xa = K.sample_products(a, x, share)
        draws.append(ga.T @ xa)
        counts.append(len(ga))
    draws = torch.stack(draws)
    assert max(counts) - min(counts) <= 1 and abs(sum(counts) / len(counts) - share * n) <= 2
    assert (draws.mean(0) - want).norm() < 0.05 * want.norm()
    error = float((draws - want).square().sum((1, 2)).mean())
    uniform = float((a.square().sum(1) * x.square().sum(1)).sum() * (1 / share - 1))  # of independent uniform draws
    assert error < 0.5 * uniform
    ga, xa = K.sample_products(a * 0, x, share)
    assert ga.shape == (0, 24) and xa.shape == (0, 40)


def test_the_scale_gradient_from_some_tokens():
    torch.manual_seed(0)
    layer = E.E2EQuantLinear(
        torch.randint(0, 8, (64, 256), device="cuda"), torch.full((64, 4), 4.0, device="cuda"), torch.rand(64, 4, device="cuda") + 0.1, 64, 3
    )
    x = torch.randn(2, 400, 256, device="cuda", dtype=torch.bfloat16)
    pull = torch.randn(2, 400, 64, device="cuda") * torch.rand(2, 400, 1, device="cuda").pow(6)
    grads = {}
    for share in (1.0, 0.25):
        layer.grad_share, total, inputs = share, 0.0, []
        for _ in range(1 if share == 1 else 200):
            z = x.clone().requires_grad_(True)
            layer.theta.grad = None
            (layer(z).float() * pull).sum().backward()
            total = total + layer.theta.grad
            inputs.append(z.grad)
        grads[share] = (total / len(inputs), inputs[0])
    assert torch.equal(grads[1.0][1], grads[0.25][1])  # what goes on to the layers below keeps all tokens
    assert (grads[1.0][0] - grads[0.25][0]).norm() < 0.1 * grads[1.0][0].norm()
