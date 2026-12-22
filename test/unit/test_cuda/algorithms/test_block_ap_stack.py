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
"""Expert stacks, grouped experts and joined rows of Block-AP against the per-expert, per-row computation."""

from test.mistral5_helpers import tiny_config

import pytest
import torch
from torch import nn

from auto_round.algorithms.quantization.block_ap import expert_parallel as ep
from auto_round.algorithms.quantization.block_ap.expert_stack import stack_wrappers
from auto_round.algorithms.quantization.block_ap.optim import AdamWStates
from auto_round.algorithms.quantization.block_ap.wrapper import WrapperLinearBlockAP

pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEV, H, I, E = "cuda", 128, 512, 7


def _wrapper(i, o, bits=3, sym=True, mode="relative"):
    layer = nn.Linear(i, o, bias=False, device=DEV, dtype=torch.bfloat16)
    layer.weight.data.normal_(0, 0.02)
    layer.bits, layer.group_size, layer.sym, layer.data_type, layer.act_bits = bits, 64, sym, "int", 16
    layer.scale_dtype = torch.float16
    return WrapperLinearBlockAP(layer, device=DEV, param_mode=mode, fused_qdq=True)


class _Experts(nn.Module):
    def __init__(self, gate=False, **kw):
        super().__init__()
        self.num_experts = E
        self.act_fn = nn.SiLU() if gate else lambda x: torch.relu((16 * torch.tanh(x.float() / 16)).to(x.dtype)).square()
        for e in range(E):
            expert = nn.Module()
            for name, i, o in [("gate_proj", H, I)] * gate + [("up_proj", H, I), ("down_proj", I, H)]:
                expert.add_module(name, _wrapper(i, o, **kw))
            self.add_module(str(e), expert)

    def wrappers(self):
        return [m for m in self.modules() if isinstance(m, WrapperLinearBlockAP)]


def _pair(**kw):
    """The same experts twice: on their own, and in stacks (of 3, so that one is not full)."""
    out = []
    for stacked in (False, True):
        torch.manual_seed(0)
        module = _Experts(**kw)
        units = stack_wrappers(module.wrappers(), 3) if stacked else module.wrappers()
        for u in units:
            u.enable_cache()
        for w in module.wrappers():
            w.weight_param().requires_grad_(True)
        out.append((module, units))
    return out


def _rows(n=600, skip=5, seed=1):
    g = torch.Generator(DEV).manual_seed(seed)
    x = torch.randn(n, H, device=DEV, generator=g).to(torch.bfloat16)
    eid = torch.randint(0, E - 1, (n,), device=DEV, generator=g)
    return x, eid + (eid >= skip), torch.randn(n, H, device=DEV, generator=g).to(torch.bfloat16)  # no row for `skip`


def _micro(module, x, eid, gout, grouped):
    plan = ep.EPPlan(owner=[0] * E, rank=0, world=1)
    x = x.clone().requires_grad_(True)
    keep = ep._grouped_experts
    if not grouped:
        ep._grouped_experts = lambda *a: None
    try:
        y = ep._local_experts(module, x, eid, plan)
        y.backward(gout)
    finally:
        ep._grouped_experts = keep
    return y.detach(), x.grad


@pytest.mark.parametrize("gate", [False, True])
def test_grouped_experts_match_the_loop(gate, monkeypatch):
    monkeypatch.setattr(ep, "MID_ROWS", 150)  # several chunks
    (loop, _), (grouped, _) = _pair(gate=gate)
    for seed in (1, 2):  # the second micro batch accumulates
        rows = _rows(seed=seed)
        want, got = _micro(loop, *rows, grouped=False), _micro(grouped, *rows, grouped=True)
        torch.testing.assert_close(got[0], want[0], rtol=0, atol=0)
        torch.testing.assert_close(got[1], want[1], rtol=2e-2 if gate else 0, atol=1e-3 if gate else 0)
    for a, b in zip(loop.wrappers(), grouped.wrappers()):
        assert a._accum_fresh == b._accum_fresh
        if not a._accum_fresh:
            torch.testing.assert_close(b._gbuf, a._gbuf, rtol=0, atol=0)


def test_grouped_experts_without_gradient_on_plain_linears():
    torch.manual_seed(0)
    module = _Experts()
    for e in range(E):
        for name in ("up_proj", "down_proj"):
            setattr(getattr(module, str(e)), name, getattr(getattr(module, str(e)), name).orig_layer)
    x, eid, _ = _rows()
    plan = ep.EPPlan(owner=[0] * E, rank=0, world=1)
    with torch.no_grad():
        got = ep._local_experts(module, x, eid, plan)
    want = torch.stack([ep._expert_mlp(module, getattr(module, str(int(e))), r[None])[0] for r, e in zip(x, eid)])
    torch.testing.assert_close(got.float(), want.detach().float(), rtol=2e-2, atol=2e-3)


@pytest.mark.parametrize("kw", [{}, {"bits": 4, "sym": False}, {"mode": "abs"}])
def test_stacked_steps_match_single_experts(kw):
    (single, units_a), (stacked, units_b) = _pair(**kw)

    def optimizer(units):
        scales = [p for u in units for n, p in u.params.items() if n not in ("u", "weight")]
        return AdamWStates(
            [{"params": scales, "lr": 3e-3}, {"params": [u.weight_param() for u in units], "lr": 2e-3}],
            eps=1e-15,
            weight_decay=0.01,
        )

    opt_a, opt_b = optimizer(units_a), optimizer(units_b)
    single_of = {id(b): a for a, b in zip(single.wrappers(), stacked.wrappers())}
    for t, skip in enumerate((5, 5, 0, 6)):  # expert 5 joins at the third step, with its own step count
        rows = _rows(skip=skip, seed=t)
        for module, units, opt in ((single, units_a, opt_a), (stacked, units_b, opt_b)):
            _micro(module, *rows, grouped=True)
            for u in units:
                u.backward_qdq()
            opt.step()
            opt.zero_grad(set_to_none=True)
            for u in units:
                u.refresh()
                u.begin_step()
        for a, b in zip(single.wrappers(), stacked.wrappers()):
            for name in a.params:
                torch.testing.assert_close(b.params[name], a.params[name], rtol=2e-6, atol=1e-7)
            assert (a._wq != b._wq).float().mean() < 5e-3  # a weight on a rounding edge, a scale one ulp away
            # the next step from the same state: a flipped integer changes every later gradient a little
            with torch.no_grad():
                for name in a.params:
                    b.params[name].copy_(a.params[name])
        for u in units_b:
            u.refresh()
            for name, q in u.params.items():
                rows = q.shape[0] // len(u._members)
                for k, m in enumerate(u._members):
                    single_state = opt_a.state.get(single_of[id(m)].params[name])
                    for key in ("exp_avg", "exp_avg_sq") if single_state else ():
                        opt_b.state[q][key][k * rows : (k + 1) * rows].copy_(single_state[key])
    steps = [s for u in units_b for s in opt_b.state[u.weight_param()]["step"]]
    assert sorted(set(steps)) == [2, 3, 4], steps


def test_bf16_moments_are_unbiased_and_track_fp32():
    n, members = 100_000, 3
    p = torch.nn.Parameter(torch.zeros(members, n, device=DEV))
    ref = torch.nn.Parameter(torch.zeros(members, n, device=DEV))
    p.bap_members, p.bap_grad_scale = members, torch.tensor(0.5, device=DEV)
    a = AdamWStates([{"params": [p], "lr": 1e-2, "eps": 1e-15, "state_dtype": torch.bfloat16}])
    b = AdamWStates([{"params": [ref], "lr": 1e-2, "eps": 1e-15}])
    g = torch.Generator(DEV).manual_seed(0)
    for _ in range(300):
        grad = torch.randn(members, n, device=DEV, generator=g) * 1e-7 + 3e-8
        p.grad, ref.grad = grad * 2, grad
        a.step()
        b.step()
    assert (p - ref).norm() / ref.norm() < 2e-2
    v, w = a.state[p]["exp_avg_sq"].float(), b.state[ref]["exp_avg_sq"]
    assert abs(v.mean() / w.mean() - 1) < 1e-3
    m, k = a.state[p]["exp_avg"].float(), b.state[ref]["exp_avg"]
    assert abs((m - k).mean() / k.abs().mean()) < 1e-3


@pytest.mark.parametrize("bits", [3, 8])
def test_set_quantized_survives_the_export_rounding(bits):
    torch.manual_seed(0)
    w = _wrapper(H, I, bits=bits)
    with torch.no_grad():
        w.u.add_(torch.randn_like(w.u) * 0.3)
        w.log_scale.add_(torch.randn_like(w.log_scale) * 0.05)
    done = w.unwrapper()
    q = (done.weight.float().view(I, -1, 64) / done.scale.to(DEV).float().unsqueeze(-1)).round().view(I, H)
    again = _wrapper(H, I, bits=bits)
    again.set_quantized(q, done.scale.float())
    redone = again.unwrapper()
    assert torch.equal(redone.weight, done.weight) and torch.equal(redone.scale, done.scale)


@pytest.mark.parametrize("ffn", ["moe", "dense"])
def test_joined_rows_match_separate_rows(ffn):
    pytest.importorskip("fla")
    from auto_round.modeling.mistral_large5 import MistralLarge5DecoderLayer

    cfg = tiny_config()
    seen = 0
    for idx in range(cfg.num_hidden_layers):
        if cfg.ffn_layer_types[idx] != ffn:
            continue
        seen += 1
        torch.manual_seed(idx)
        layer = MistralLarge5DecoderLayer(cfg, idx)
        for p in layer.parameters():
            nn.init.normal_(p, 0, 0.05)
        layer = layer.to(DEV, torch.bfloat16)
        lengths = [37, 5, 64]
        rows = [torch.randn(1, n, cfg.num_residual_streams * cfg.hidden_size, device=DEV).to(torch.bfloat16) for n in lengths]
        with torch.no_grad():
            want = torch.cat([layer(r) for r in rows], dim=1)
            got = layer(torch.cat(rows, dim=1), row_lengths=lengths)
        torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)
    assert seen


def test_packs():
    packs = ep.pack_rows([5000, 100, 3000, 8192, 200], 8192)
    assert sorted(j for p in packs for j in p) == list(range(5)) and len(packs) == 3
    assert ep.pack_rows([9000, 10], 8192) == [[0], [1]]
    assert sorted(map(len, ep.split_packs([[0, 1, 2]], 3))) == [1, 1, 1]
    by_rank = [[8000, 4000, 4000, 100], [7000, 4100, 4000, 50]]
    assert ep.consecutive_packs(by_rank, 8192) == [[0], [1, 2, 3]]
    for pack in ep.consecutive_packs(by_rank, 8192):
        assert all(sum(r[j] for j in pack) <= 8192 for r in by_rank)


def test_fused_activation_matches_the_graph():
    from auto_round.algorithms.quantization.block_ap import kernels

    torch.manual_seed(0)
    x = (torch.randn(513, 4096, device=DEV) * 6).to(torch.bfloat16)
    gy = torch.randn(513, 4096, device=DEV).to(torch.bfloat16)
    a, b = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    want = torch.relu((16.0 * torch.tanh(a.float() / 16.0)).to(a.dtype)).square()
    got = kernels.clamped_relu2(b, 16.0)
    want.backward(gy)
    got.backward(gy)
    assert torch.equal(got, want)
    assert (a.grad != b.grad).float().mean() < 1e-3
    torch.testing.assert_close(b.grad, a.grad, rtol=1e-2, atol=1e-6)


def test_fused_mistral_norm_matches_eager():
    from auto_round.algorithms.quantization.block_ap.norm_kernels import fuse_rmsnorms
    from auto_round.modeling.mistral_large5 import MistralLarge5RMSNorm

    torch.manual_seed(0)
    norm = MistralLarge5RMSNorm(3072).to(DEV, torch.bfloat16)
    nn.init.normal_(norm.weight, 1.0, 0.2)
    x, gy = torch.randn(2, 1, 300, 3072, device=DEV).to(torch.bfloat16).unbind(0)
    out = []
    for fused in (False, True):
        restore = fuse_rmsnorms(norm) if fused else None
        assert restore is None or restore.count == 1
        xi = x.clone().requires_grad_(True)
        norm.weight.grad = None
        y = norm(xi)
        y.backward(gy)
        out.append((y.detach(), xi.grad, norm.weight.grad))
    assert (out[0][0] != out[1][0]).float().mean() < 1e-3
    for a, b in zip(*out):
        assert (a.float() - b.float()).norm() / a.float().norm() < 2e-3


def test_gradient_norm_comes_with_the_backward():
    (module, units), _ = _pair()
    _micro(module, *_rows(), grouped=True)
    for u in units:
        u.backward_qdq()
        w = u.weight_param()
        if w.grad is not None:
            torch.testing.assert_close(w.bap_grad_sq, w.grad.pow(2).sum(), rtol=1e-4, atol=0)


@pytest.mark.parametrize("dim", [0, 1])
def test_prefetcher_reads_pool_files(dim, tmp_path, monkeypatch):
    from auto_round.algorithms.packed_pool import PackedArena
    from auto_round.algorithms.quantization.block_ap.quantizer import _HostBatchPrefetcher

    monkeypatch.setenv("AR_POOL_DIR", str(tmp_path))
    lengths = [40, 90, 64, 33] if dim else [64] * 4
    rows = [torch.randn(1, n, 1024, device=DEV).to(torch.bfloat16) for n in lengths]
    arena = PackedArena(rows[0], 8, remaining_bytes=1 << 24)
    pools = [[arena.take(r.shape).pack_(r * s) for r in rows] for s in (1, 2)]
    plan = [[2, 0], [1], [3], [0, 1, 3], [2]]
    fetch = _HostBatchPrefetcher(*pools, plan, DEV, None, dim=dim)
    assert fetch.reader is not None
    for k, idx in enumerate(plan):
        for got, pool in zip(fetch.get(k), pools):
            assert torch.equal(got, torch.cat([pool[i].to(DEV) for i in idx], dim=dim))
    fetch.close()
    assert not fetch.reads


def _tiny_qwen4():
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    return Qwen4MoeTextConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "full_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        hc_count=2,
        hc_lowrank=16,
        indexer_budget=16,
        indexer_compress_ratio=4,
        indexer_head_dim=16,
        indexer_n_heads=2,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        heads_per_ngram=2,
        ngram_vocab_size_base=100,
        split_ngram_parts=1,
        make_ngram_vocab_size_divisible_by=8,
        eos_token_id=0,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [4, 2, 2],
            "mrope_interleaved": True,
        },
    )


def _off(a, b):
    return float((a - b).norm() / b.norm())


def test_joined_qwen4_rows_match_separate_rows():
    """Every kind of Qwen4-MoE layer, rows on both sides of the indexer's budget, with the kwargs the model passes."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel

    from auto_round.algorithms.block_runner import BlockForwardRunner
    from auto_round.modeling.qwen4_moe_rows import enable_row_lengths

    torch.manual_seed(0)
    model = Qwen4MoeTextModel(_tiny_qwen4()).to(DEV).eval()  # fp32: a leak between rows is larger than the rounding
    lengths = [37, 5, 64, 16]
    model.layers[0].forward = model.layers[0].forward  # as the calibration leaves the first block
    captured = [[] for _ in model.layers]
    hooks = [
        layer.register_forward_pre_hook(lambda m, a, k, i=i: captured[i].append((a, k)), with_kwargs=True)
        for i, layer in enumerate(model.layers)
    ]
    with torch.no_grad():
        for n in lengths:
            ids = torch.randint(1, 128, (1, n), device=DEV)
            model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    for hook in hooks:
        hook.remove()
    runner = BlockForwardRunner.__new__(BlockForwardRunner)
    runner.batch_dim, runner.batch_size, runner.device = 0, 1, DEV
    runner.shared_cache_keys, runner.shared_cache_selector = ("position_embeddings",), None
    kinds = set()
    for layer, calls in zip(model.layers, captured):
        assert enable_row_lengths(layer) and layer.supports_row_lengths
        kinds.add((layer.layer_type, layer.ple is not None))
        rows = [(a[0] if a else k["hidden_states"]).detach() for a, k in calls]
        kwargs = [{n: v for n, v in k.items() if n != "hidden_states"} for _, k in calls]
        others = {n: [k[n] for k in kwargs] for n in kwargs[0] if kwargs[0][n] is not None}
        assert "position_embeddings" in others and "ple_input_ids" in others
        joined = runner._joined_others(layer, rows, others, torch.arange(len(rows)), lengths)
        x = [torch.cat(rows, dim=1).clone().requires_grad_(True), *(r.clone().requires_grad_(True) for r in rows)]
        got = layer(x[0], **joined)
        want = torch.cat([layer(r, **k) for r, k in zip(x[1:], kwargs)], dim=1)
        assert _off(got, want) < 1e-4
        weight = torch.randn_like(got)
        (got * weight).sum().backward()
        (want * weight).sum().backward()
        assert _off(x[0].grad, torch.cat([r.grad for r in x[1:]], dim=1)) < 1e-4
        # a row does not depend on the ones before it
        other = torch.cat([*(torch.randn_like(r) for r in rows[:-1]), rows[-1]], dim=1)
        with torch.no_grad():
            again = layer(other, **runner._joined_others(layer, rows, others, torch.arange(len(rows)), lengths))
        assert _off(again[:, -lengths[-1] :], got[:, -lengths[-1] :]) < 1e-4
    layer.forward = lambda *args, **kwargs: None  # a forward that would not know about the rows
    assert not enable_row_lengths(layer)
    assert kinds == {("linear_attention", False), ("linear_attention", True), ("indexed_attention", False)}
