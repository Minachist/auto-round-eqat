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
"""Block-AP on a share of the tokens, and the exact solve of the linears that write to the block's output."""

import pytest
import torch
from torch import nn

from auto_round.algorithms.quantization.block_ap import writers
from auto_round.algorithms.quantization.block_ap.descent import _walk_reference, descend
from auto_round.algorithms.quantization.block_ap.stream_kernels import weighted_mse
from auto_round.algorithms.quantization.block_ap.token_pack import TokenPack, context_linears, draw_evenly
from auto_round.algorithms.quantization.block_ap.wrapper import WrapperLinearBlockAP

pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEV, H, T = "cuda", 128, 40


def _layer(i, o, bits, sym):
    layer = nn.Linear(i, o, bias=False, device=DEV, dtype=torch.bfloat16)
    layer.weight.data.normal_(0, 0.05)
    layer.bits, layer.group_size, layer.sym, layer.data_type, layer.act_bits = bits, 64, sym, "int", 16
    layer.scale_dtype = torch.bfloat16
    return layer


class _MLP(nn.Module):
    def __init__(self, *kind):
        super().__init__()
        self.up_proj, self.down_proj = _layer(H, 256, *kind), _layer(256, H, *kind)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.up_proj(x)))


class _Block(nn.Module):
    """A causal mixer (a gated running mean) and an MLP."""

    def __init__(self, *kind):
        super().__init__()
        self.in_proj, self.gate, self.out_proj = (_layer(H, H, *kind) for _ in range(3))
        self.mlp = _MLP(*kind)

    def forward(self, x):
        y = self.in_proj(x).float().cumsum(1) / torch.arange(1, x.shape[1] + 1, device=x.device).view(1, -1, 1)
        x = x + self.out_proj((y * self.gate(x).float().sigmoid()).to(x.dtype))
        return x + self.mlp(x)


def _build(bits=4, sym=True):
    torch.manual_seed(0)
    block, wrappers = _Block(bits, sym), {}
    for parent, name in ((block, "in_proj"), (block, "gate"), (block, "out_proj"), (block.mlp, "up_proj"), (block.mlp, "down_proj")):
        w = WrapperLinearBlockAP(getattr(parent, name), device=DEV, param_mode="relative", fused_qdq=True)
        setattr(parent, name, w)
        w.enable_cache()
        w.u.requires_grad_(True)
        wrappers[name] = w
    return block, wrappers


def _rows(n, seed=1):
    g = torch.Generator(DEV).manual_seed(seed)
    mix = torch.randn(H, H, device=DEV, generator=g) / H**0.5  # inputs with correlated channels
    return (torch.randn(n, T, H, device=DEV, generator=g) @ mix * 2).to(torch.bfloat16)


@pytest.mark.parametrize("bits,sym,fit", [(3, True, True), (2, False, True), (4, False, False), (4, True, True)])
def test_descent_matches_the_reference_and_lowers_the_error(bits, sym, fit):
    g = torch.Generator(DEV).manual_seed(bits)
    O, I, GS = 37, 256, 64
    x = torch.randn(2000, I, device=DEV, generator=g) @ torch.randn(I, I, device=DEV, generator=g) / I**0.5
    W = torch.randn(O, I, device=DEV, generator=g) * 0.05
    form, target = x.T @ x / 2000, None
    target = W @ form
    low, high = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if sym else (0, 2**bits - 1)
    zero = None if sym else torch.full((O, I // GS), float(2 ** (bits - 1)), device=DEV)
    s0 = torch.full((O, I // GS), 0.3 / 2**bits, device=DEV)
    s0[::2] *= -1 if sym else 1
    spread = s0.repeat_interleave(GS, 1)
    z = 0.0 if zero is None else zero.repeat_interleave(GS, 1)
    start = (((W / spread).round() + z).clamp(low, high) - z) * spread

    def error(V):
        return float((((V - W) @ form) * (V - W)).sum())

    s = s0.clone().contiguous()
    q, u = descend(start, form, target, s, zero, low, high, GS, sweeps=2, fit=fit)
    assert error(q * s.repeat_interleave(GS, 1)) < 0.7 * error(start)
    assert fit or torch.equal(s, s0)
    # the same walk without the kernel
    V, sr = start.double().clone(), s0.double().clone()
    E, Q, U = V @ form.double() - target.double(), torch.empty_like(V), torch.empty_like(V)
    for _ in range(2):
        _walk_reference(E, V, Q, U, form.double(), sr, None if zero is None else zero.double(), low, high, GS, fit)
    assert (q != Q.float()).float().mean() < 2e-3  # ties of the rounding
    assert torch.allclose(s, sr.float(), rtol=2e-2)


def test_draws_are_spread_and_unbiased():
    g = torch.Generator(DEV).manual_seed(0)
    p = torch.rand(400, device=DEV, generator=g).clamp(0.05, 1)
    taken = torch.stack([draw_evenly(p, g) for _ in range(4000)]).float()
    assert (taken.sum(1) - p.sum()).abs().max() <= 1  # as many every time
    assert (taken.mean(0) - p).abs().max() < 0.05


def test_the_context_linears_are_the_ones_other_tokens_look_at():
    block, wrappers = _build()
    x = _rows(1)
    context = context_linears(block, list(wrappers.values()), lambda: block(x))
    assert context == {id(wrappers["in_proj"])}
    assert all(w._accum_fresh and w.u.grad is None for w in wrappers.values())


@pytest.mark.parametrize("share", [0.25, 1.0])
def test_a_step_on_drawn_tokens_equals_the_masked_step(share):
    lengths = [T, 13, 25]
    x, ref = _rows(3), _rows(3, seed=2)
    masks = [(torch.arange(T) < n).long().view(1, T) for n in lengths]

    def step(sparse):
        block, wrappers = _build()
        ws = list(wrappers.values())
        pack = TokenPack(block, masks, share)
        pack.start(7)
        pack.attach(block, ws, context_linears(block, ws, lambda: block(x[:1])))
        weight = pack.draw([0, 1, 2], DEV)
        if not sparse:
            pack.close()
            pred = block(x)
        else:
            with pack.forward([0, 1, 2], x):
                pred = block(x)
        loss = weighted_mse(pred, ref, weight, sum(lengths))
        loss.backward()
        return loss.detach(), {n: w._gbuf.clone() for n, w in wrappers.items()}, weight

    full, sparse = step(False), step(True)
    assert torch.equal(full[2], sparse[2]) and set(sparse[2].unique().tolist()) <= {0.0, 1 / share}
    assert torch.allclose(full[0], sparse[0], rtol=1e-3)
    for name, grad in full[1].items():
        assert (grad - sparse[1][name]).norm() < 2e-2 * grad.norm(), name


def test_weighted_draws_estimate_the_weighted_sum():
    lengths = [T, 13, 25]
    masks = [(torch.arange(T) < n).long().view(1, T) for n in lengths]
    pack = TokenPack(_Block(4, True), masks, 0.25)
    pack.start(3)
    g = torch.Generator(DEV).manual_seed(5)
    counts = torch.rand(3 * T, device=DEV, generator=g).pow(6) * 50  # a few tokens hold most of it
    valid = torch.cat(masks).view(-1).to(DEV) != 0
    drawn = torch.stack([pack.draw([0, 1, 2], DEV, importance=counts) for _ in range(3000)])
    rows = (counts * valid).view(3, T)  # each row's weights have mean 1: a row counts by its number of tokens
    want = (rows / rows.sum(1, keepdim=True) * torch.tensor(lengths, device=DEV).view(3, 1)).view(-1)
    assert ((drawn > 0).sum(1) - 0.25 * sum(lengths)).abs().max() <= 2
    assert (drawn.mean(0) - want).abs().max() < 0.12 * want.max() and not drawn[:, ~valid].any()
    assert drawn.view(-1, 3, T).sum(2).mean(0).tolist() == pytest.approx(lengths, rel=3e-2)


@pytest.mark.parametrize("bits,sym", [(3, True), (2, False), (4, True)])
def test_the_solve_lowers_the_error_as_it_says(bits, sym):
    block, wrappers = _build(bits, sym)
    x = _rows(64)
    reference, _ = _build(bits, sym)
    ws = list(wrappers.values())
    # the block's own weights before quantization are the target
    with torch.no_grad():
        for w in reference.modules():
            if isinstance(w, WrapperLinearBlockAP):
                w._wq.copy_(w.orig_layer.weight)
        ref = reference(x)
    every = torch.arange(64 * T, device=DEV)

    def error():
        with torch.no_grad():
            return float((block(x).float() - ref.float()).square().mean())

    found = writers.find_writers(block, ws, H)
    assert [n for n, _ in found] == ["out_proj", "mlp.down_proj"]
    layers = [w for _, w in found]

    def solve(those, **kw):
        form = writers.WritersForm(those)
        with torch.no_grad():
            form.add(block(x), ref, every)
        form.close()
        done = form.solve(ridge=0.01, **kw)
        for w in those:
            w.refresh()
        return done

    start = error()
    one = solve(layers[1:])  # nothing follows the last writer: its form is exact
    after = error()
    assert one["before"] == pytest.approx(start, rel=2e-2) and one["after"] == pytest.approx(after, rel=5e-2)
    assert after < start and 0 < one["changed"][0] < 0.6
    both = solve(layers)
    assert both["before"] == pytest.approx(after, rel=2e-2)
    assert error() < after and both["after"] < after
    assert error() < 0.8 * start
    for w in layers:  # what is exported is what was solved
        q, scale = w.grid_state()
        assert torch.allclose(scale, scale.to(w.scale_dtype).float(), rtol=1e-6)  # kept as its logarithm
        w.disable_cache()
        layer = w.unwrapper()
        exported = layer.weight.float().view(H, -1, 64) / layer.scale.to(DEV).float().unsqueeze(-1)
        assert torch.equal(exported.round().view_as(q), q)


def test_a_writer_whose_inputs_are_all_zero_goes_to_its_original_weights():
    block, wrappers = _build(4, True)
    a, b = wrappers["out_proj"], wrappers["down_proj"]

    def distance(w):
        q, scale = w.grid_state()
        weight = w.orig_layer.weight.float().view(w.out_features, -1, w.group_size)
        return float((q.view_as(weight) * scale.unsqueeze(-1) - weight).norm())

    before = distance(b)
    form = writers.WritersForm([a, b])
    with torch.no_grad():
        for w, x in ((a, _rows(8)[..., : a.in_features]), (b, torch.zeros(8, T, b.in_features, device=DEV))):
            w(x.to(torch.bfloat16))
        out = torch.randn(8, T, H, device=DEV)
        form.add(out, out + 0.1, torch.arange(8 * T, device=DEV))
    form.close()
    form.solve()
    assert 0 < distance(b) <= before and torch.isfinite(a.grid_state()[1]).all()


def test_the_joint_form_is_that_of_the_joined_inputs():
    """Two linears that add to one output are one linear of their inputs side by side."""
    block, wrappers = _build(4, True)
    a, b = wrappers["out_proj"], wrappers["down_proj"]
    x = _rows(8)
    seen = {}
    hooks = [w.register_forward_pre_hook(lambda m, args, k=k: seen.__setitem__(k, args[0])) for k, w in (("a", a), ("b", b))]
    form = writers.WritersForm([a, b])
    with torch.no_grad():
        out = block(x)
        ref = out + 0.1 * torch.randn_like(out)
        form.add(out, ref, torch.arange(8 * T, device=DEV))
    form.close()
    [h.remove() for h in hooks]
    joined = torch.cat([seen["a"].reshape(-1, H), seen["b"].reshape(-1, 256)], dim=1).float()
    want = joined.T @ joined
    got = torch.cat([torch.cat([form._between(i, j) for j in range(2)], dim=1) for i in range(2)])
    assert (got - want).norm() < 2e-2 * want.norm()
    error = (ref - out).float().reshape(-1, H)
    assert (torch.cat(form.G, dim=1) - error.T @ joined).norm() < 2e-2 * (error.T @ joined).norm()


def _wrap_all(block, group_size=32):
    """The quantized linears of a tiny decoder layer, by name: every ``nn.Linear`` a group size fits but the router."""
    wrappers = {}
    for name, layer in list(block.named_modules()):
        if type(layer) is not nn.Linear or layer.in_features % group_size or layer.bias is not None or name == "mlp.gate":
            continue
        layer.bits, layer.group_size, layer.sym, layer.data_type, layer.act_bits = 4, group_size, True, "int", 16
        layer.scale_dtype = torch.bfloat16
        w = WrapperLinearBlockAP(layer, device=DEV, param_mode="relative", fused_qdq=True)
        block.get_submodule(name.rpartition(".")[0]).__setattr__(name.rpartition(".")[2], w)
        w.enable_cache()
        w.u.requires_grad_(True)
        wrappers[name] = w
    return wrappers


def _check_drawn_rows(layer, rows, joined, plain):
    """``joined(pack)`` -> the kwargs of the joined rows (with the drawn tokens of ``pack``), ``plain`` -> the block on
    its first row. Returns the names of the linears that later tokens look back on."""
    lengths = [r.shape[1] for r in rows]
    wrappers = _wrap_all(layer)
    ws = list(wrappers.values())
    context = context_linears(layer, ws, plain)
    pack = TokenPack(layer, [torch.ones(1, n, dtype=torch.long) for n in lengths], 0.25)
    pack.start(11)
    pack.attach(layer, ws, context)
    pack.draw(range(len(rows)), DEV)
    at = pack.drawn
    assert torch.equal(at, at.sort().values) and 0 < at.numel() < 0.5 * sum(lengths)
    results = []
    cotangent = torch.randn(1, at.numel(), rows[0].shape[-1], device=DEV)
    for sparse in (True, False):
        x = torch.cat(rows, dim=1).clone().requires_grad_(True)
        kwargs = joined(pack if sparse else None)
        assert ("row_tokens" in kwargs) == sparse
        out = layer(x, **kwargs)
        if not sparse:
            out = out.index_select(1, at)
        assert out.shape == cotangent.shape
        (out.float() * cotangent).sum().backward()
        results.append((out.detach().float(), x.grad.float(), {n: w._gbuf.clone() for n, w in wrappers.items() if not w._accum_fresh}))
        for w in ws:
            assert w._tokens is None
            w.begin_step()
        layer.zero_grad(set_to_none=True)
    (out, gx, grads), (want, want_gx, want_grads) = results
    assert (out - want).norm() < 2e-2 * want.norm() and (gx - want_gx).norm() < 4e-2 * want_gx.norm()
    assert grads and grads.keys() <= want_grads.keys()
    for name, grad in want_grads.items():
        if name in grads:
            assert (grads[name] - grad).norm() < 5e-2 * grad.norm() + 1e-6, name
        else:  # an expert that none of the drawn tokens goes to: left out of the step, not given a gradient of zeros
            assert "experts" in name and not grad.any(), name
    return {n for n, w in wrappers.items() if id(w) in context}, set(wrappers)


def test_joined_qwen4_rows_on_drawn_tokens():
    from test.unit.test_cuda.algorithms.test_block_ap_stack import _tiny_qwen4

    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel

    from auto_round.algorithms.block_runner import BlockForwardRunner
    from auto_round.modeling.qwen4_moe_rows import enable_row_lengths

    torch.manual_seed(0)
    model = Qwen4MoeTextModel(_tiny_qwen4()).to(DEV, torch.bfloat16).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    lengths, captured = [37, 3, 64, 16], [[] for _ in model.layers]  # the row of 3 may get no token at all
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
    for layer, calls in zip(model.layers, captured):
        assert enable_row_lengths(layer) and layer.supports_row_tokens
        rows = [(a[0] if a else k["hidden_states"]).detach() for a, k in calls]
        kwargs = [{n: v for n, v in k.items() if n != "hidden_states"} for _, k in calls]
        others = {n: [k[n] for k in kwargs] for n in kwargs[0] if kwargs[0][n] is not None}

        def joined(pack):
            runner.token_pack = pack
            return runner._joined_others(layer, rows, others, torch.arange(len(rows)), lengths)

        first = rows[0].clone().requires_grad_(True)
        context, every = _check_drawn_rows(layer, rows, joined, lambda: layer(first, **kwargs[0]))
        mixer = {n for n in every if "attn" in n}
        assert context & mixer and mixer - context, (context, every)
        assert not {n for n in context if n.endswith(("out_proj", "o_proj", "q_proj"))}
        assert not {n for n in context if n.startswith("mlp.")}


@pytest.mark.parametrize("ffn", ["moe", "dense"])
def test_joined_mistral_rows_on_drawn_tokens(ffn):
    pytest.importorskip("fla")
    from test.mistral5_helpers import tiny_config

    from auto_round.modeling.mistral_large5 import MistralLarge5DecoderLayer

    cfg, lengths = tiny_config(), [37, 5, 64]
    kinds = [i for i in range(cfg.num_hidden_layers) if cfg.ffn_layer_types[i] == ffn]
    assert kinds
    for index in kinds:
        torch.manual_seed(index)
        layer = MistralLarge5DecoderLayer(cfg, index)
        for param in layer.parameters():
            nn.init.normal_(param, 0, 0.05)
        layer = layer.to(DEV, torch.bfloat16)
        layer.requires_grad_(False)
        width = cfg.num_residual_streams * cfg.hidden_size
        rows = [torch.randn(1, n, width, device=DEV).to(torch.bfloat16) for n in lengths]

        def joined(pack):
            return {"row_lengths": lengths, **({} if pack is None else {"row_tokens": pack.take_rows(lengths)})}

        first = rows[0].clone().requires_grad_(True)
        context, every = _check_drawn_rows(layer, rows, joined, lambda: layer(first))
        assert context and every - context
