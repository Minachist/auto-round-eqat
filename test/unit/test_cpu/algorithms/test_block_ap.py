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
"""Block-AP (EfficientQAT) quantizer: fake-quant parity, export grid, training, end to end."""

import copy

import pytest
import torch
from torch import nn

from auto_round.algorithms.quantization.block_ap.config import (
    RELATIVE_QUANT_LR,
    RELATIVE_WEIGHT_LR,
    BlockAPConfig,
)
from auto_round.algorithms.quantization.block_ap.wrapper import WrapperLinearBlockAP


# --------------------------------------------------------------------------------------
# Reference: EfficientQAT's UniformAffineQuantizer (quantize/quantizer.py of
# https://github.com/OpenGVLab/EfficientQAT, MIT License, Copyright (c) Mengzhao Chen),
# reduced to the parts the comparison needs.
# --------------------------------------------------------------------------------------
def _ref_round_ste(x):
    return (x.round() - x).detach() + x


def _ref_clamp_ste(x, low, high):
    return (x.clamp(low, high) - x).detach() + x


class _RefUniformAffineQuantizer(nn.Module):
    def __init__(self, n_bits, group_size, weight):
        super().__init__()
        self.qmin, self.qmax = 0, 2**n_bits - 1
        self.group_size = group_size
        with torch.no_grad():
            x = weight.reshape(-1, group_size)
            xmin, xmax = x.amin([-1], keepdim=True), x.amax([-1], keepdim=True)
            scale = ((xmax - xmin) / (2**n_bits - 1)).clamp(min=1e-4, max=1e4)
            zero_point = -(xmin / scale).clamp(min=-1e4, max=1e4)
            self.scale = nn.Parameter(scale)
            self.zero_point = nn.Parameter(zero_point.round())

    def forward(self, x):
        scale = _ref_clamp_ste(self.scale, 1e-4, 1e4)
        round_zero_point = _ref_clamp_ste(_ref_round_ste(self.zero_point), self.qmin, self.qmax)
        dim1, dim2 = x.shape
        x = x.reshape(-1, self.group_size)
        # EfficientQAT's .clamp: on the torch it was written for (<= 2.12) the gradient passes at both ends;
        # torch 2.15 drops it there, so spell the original behavior out
        x_int = _ref_round_ste(x / scale).add(round_zero_point)
        x_int = torch.where(
            (x_int >= self.qmin) & (x_int <= self.qmax), x_int, x_int.detach().clamp(self.qmin, self.qmax)
        )
        return x_int.sub(round_zero_point).mul(scale).reshape(dim1, dim2)


def _linear(out_f=48, in_f=64, bits=2, group_size=16, sym=False, seed=0):
    torch.manual_seed(seed)
    layer = nn.Linear(in_f, out_f, bias=True)
    layer.bits, layer.group_size, layer.sym = bits, group_size, sym
    layer.data_type, layer.act_bits, layer.scale_dtype = "int", 16, torch.float16
    return layer


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_fake_quant_and_gradients_match_efficientqat(bits):
    layer = _linear(bits=bits)
    wrapper = WrapperLinearBlockAP(layer, device="cpu")
    ref = _RefUniformAffineQuantizer(bits, 16, layer.weight.detach().float())
    ref_weight = nn.Parameter(layer.weight.detach().float().clone())

    torch.testing.assert_close(wrapper.scale.reshape(-1, 1), ref.scale, rtol=0, atol=0)
    torch.testing.assert_close(wrapper.zero_point.reshape(-1, 1), ref.zero_point, rtol=0, atol=0)

    probe = torch.randn(48, 64)
    ours = wrapper.qdq_weight()
    theirs = ref(ref_weight)
    torch.testing.assert_close(ours, theirs, rtol=0, atol=0)
    (ours * probe).sum().backward()
    (theirs * probe).sum().backward()
    torch.testing.assert_close(wrapper.weight.grad, ref_weight.grad, rtol=0, atol=0)
    torch.testing.assert_close(wrapper.scale.grad.reshape(-1, 1), ref.scale.grad, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(wrapper.zero_point.grad.reshape(-1, 1), ref.zero_point.grad, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("sym", [False, True])
def test_unwrapper_writes_weight_on_the_exported_grid(sym):
    bits, gs = 4, 16
    layer = _linear(bits=bits, group_size=gs, sym=sym)
    layer.weight.data = layer.weight.data.to(torch.bfloat16)
    wrapper = WrapperLinearBlockAP(layer, device="cpu")
    with torch.no_grad():  # move the trained state off the RTN init
        wrapper.weight.add_(0.01 * torch.randn_like(wrapper.weight))
        wrapper.scale.mul_(1.1)
        if not sym:
            wrapper.zero_point.add_(0.4)
        scale, zp = wrapper.final_scale_zero()
        _, ints = wrapper._quantize(wrapper.weight.float(), scale.float(), None if isinstance(zp, int) else zp.float())
        ints = ints.reshape(48, 64)
    out = wrapper.unwrapper(None)
    assert out is layer
    assert layer.scale.dtype == torch.float16 and layer.scale.shape == (48, 64 // gs)
    scale = layer.scale.float().repeat_interleave(gs, dim=1)
    if sym:
        assert layer.zp == 2 ** (bits - 1)
        decoded = layer.weight.float() / scale
        assert ints.min() >= -(2 ** (bits - 1)) and ints.max() <= 2 ** (bits - 1) - 1
    else:
        assert layer.zp.shape == (48, 64 // gs) and torch.equal(layer.zp.float(), layer.zp.float().round())
        decoded = layer.weight.float() / scale + layer.zp.float().repeat_interleave(gs, dim=1)
        assert ints.min() >= 0 and ints.max() <= 2**bits - 1
    # an exporter re-deriving the integers from the bf16 weight gets exactly the trained ones
    assert torch.equal(decoded.round(), ints.float())
    # bf16 storage keeps every value well inside its rounding cell
    assert (decoded - ints).abs().max() < 0.1


@pytest.mark.parametrize("sym", [False, True])
def test_relative_mode_is_the_same_fake_quant(sym):
    """param_mode="relative" describes the same weight, scale and export as "abs"."""
    layer = _linear(bits=3, sym=sym)
    absolute = WrapperLinearBlockAP(copy.deepcopy(layer), device="cpu")
    relative = WrapperLinearBlockAP(copy.deepcopy(layer), device="cpu", param_mode="relative")
    torch.testing.assert_close(relative.master_weight(), absolute.master_weight(), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(relative.current_scale(), absolute.current_scale(), rtol=1e-6, atol=0)
    torch.testing.assert_close(relative.qdq_weight(), absolute.qdq_weight(), rtol=1e-5, atol=1e-6)
    assert set(relative.params) == ({"u", "log_scale"} | (set() if sym else {"zero_point"}))
    with torch.no_grad():  # the same move expressed in each parameterization
        absolute.weight.add_(0.5 * absolute.s0.repeat_interleave(16, dim=1))
        absolute.scale.mul_(1.05)
        relative.u.add_(0.5)
        relative.log_scale.add_(torch.log(torch.tensor(1.05)))
    torch.testing.assert_close(relative.qdq_weight(), absolute.qdq_weight(), rtol=1e-5, atol=1e-6)
    a, r = absolute.unwrapper(None), relative.unwrapper(None)
    torch.testing.assert_close(r.weight, a.weight, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(r.scale, a.scale, rtol=0, atol=0)


def test_trust_halfwidth_is_in_grid_steps():
    layer = _linear(bits=4)
    absolute = WrapperLinearBlockAP(copy.deepcopy(layer), device="cpu")
    relative = WrapperLinearBlockAP(copy.deepcopy(layer), device="cpu", param_mode="relative")
    half = absolute.trust_halfwidth(2.0)
    assert half.shape == absolute.weight.shape
    torch.testing.assert_close(half[:, :16], 2.0 * absolute.s0[:, :1].expand(-1, 16))
    assert relative.trust_halfwidth(2.0) == 2.0


def test_held_out_indices_and_token_rel_loss():
    from auto_round.algorithms.quantization.block_ap.quantizer import _token_rel_loss, held_out_indices

    picked = held_out_indices(128, 16)
    assert picked == held_out_indices(128, 16) and len(set(picked)) == 16 and max(picked) < 128
    assert held_out_indices(128, 0) == []
    with pytest.raises(ValueError):
        held_out_indices(8, 8)
    ref = torch.tensor([[[3.0, 4.0], [30.0, 40.0]]])  # norms 5 and 50
    pred = ref + torch.tensor([[[0.5, 0.0], [0.5, 0.0]]])
    # each token: 0.25 / 25 and 0.25 / 2500
    torch.testing.assert_close(_token_rel_loss(pred, ref), torch.tensor((0.01 + 0.0001) / 2))
    mask = torch.tensor([[[1.0], [0.0]]])
    torch.testing.assert_close(_token_rel_loss(pred, ref, mask), torch.tensor(0.01))


def test_training_lowers_block_reconstruction_error():
    torch.manual_seed(0)
    block = nn.Sequential(_linear(64, 64, bits=2), nn.GELU(), _linear(64, 64, bits=2, seed=1))
    ref_block = copy.deepcopy(block)
    x = torch.randn(256, 64)
    with torch.no_grad():
        target = ref_block(x)
    wrappers = [WrapperLinearBlockAP(block[0]), WrapperLinearBlockAP(block[2])]
    model = nn.Sequential(wrappers[0], nn.GELU(), wrappers[1])
    params = [
        {"params": [w.scale for w in wrappers] + [w.zero_point for w in wrappers], "lr": 1e-2},
        {"params": [w.weight for w in wrappers], "lr": 1e-3},
    ]
    opt = torch.optim.AdamW(params, weight_decay=0.0)
    first = None
    for _ in range(100):
        loss = nn.functional.mse_loss(model(x), target)
        first = loss.item() if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.85 * first, (first, loss.item())


def test_config_defaults_follow_the_paper():
    cfg = BlockAPConfig()
    assert cfg.epochs == 2 and cfg.min_lr_factor == 20 and cfg.clip_grad == 0.3
    assert cfg.scale_lr() == 1e-4 and cfg.zero_lr() == 1e-4
    assert cfg.weight_lr_for(2) == 2e-5 and cfg.weight_lr_for(3) == 1e-5 and cfg.weight_lr_for(4) == 1e-5
    assert cfg.select == "last" and cfg.param_mode == "abs" and cfg.loss_type == "mse" and cfg.ema_decay == 0
    assert BlockAPConfig(weight_lr=3e-5).weight_lr_for(2) == 3e-5
    assert BlockAPConfig(weight_lr=3e-5).fp_lr_for(2) == 3e-5
    rel = BlockAPConfig(param_mode="relative", weight_lr=RELATIVE_WEIGHT_LR, quant_lr=RELATIVE_QUANT_LR)
    assert rel.weight_lr_for(2) == rel.weight_lr_for(4) == RELATIVE_WEIGHT_LR
    assert rel.scale_lr() == RELATIVE_QUANT_LR and rel.zero_lr() == 1e-4
    assert BlockAPConfig(param_mode="relative", weight_lr=1e-3).fp_lr_for(4) == 1e-5  # fp params stay absolute
    assert BlockAPConfig(zero_lr=3e-3).zero_lr() == 3e-3 and BlockAPConfig(zero_lr=3e-3).scale_lr() == 1e-4
    assert BlockAPConfig(param_mode="relative", zero_lr=0.0).zero_lr() == 0.0
    assert BlockAPConfig().adam_eps == 1e-8 and BlockAPConfig().zero_eps() == 1e-8
    assert BlockAPConfig(adam_eps=1e-12).zero_eps() == 1e-12
    assert BlockAPConfig(zero_eps=1e-15).zero_eps() == 1e-15 and BlockAPConfig(zero_eps=1e-15).adam_eps == 1e-8
    for bad in (
        {"zero_lr": -1.0},
        {"scale_init": 0.0},
        {"scale_init": 1.5},
        {"scale_init": "mse"},
        {"adam_eps": 0.0},
        {"zero_eps": 0.0},
    ):
        with pytest.raises(ValueError):
            BlockAPConfig(**bad)
    for bad in ({"param_mode": "x"}, {"loss_type": "x"}, {"select": "x"}, {"ema_decay": 1.0}, {"weight_trust": -1}):
        with pytest.raises(ValueError):
            BlockAPConfig(**bad)
    with pytest.raises(ValueError):
        BlockAPConfig(train_fp_params="all")
    with pytest.raises(ValueError):
        BlockAPConfig(enable_adam=True)


def test_auto_lr_rule():
    """relative: weight lr AUTO_LR_CONSTANT / sqrt(steps), scale lr a per-format multiple of it; numbers override."""
    import math

    from auto_round.algorithms.quantization.block_ap.config import AUTO_LR_CONSTANT

    rel = BlockAPConfig(param_mode="relative")
    assert rel.weight_lr_auto and rel.quant_lr_auto and rel.adam_eps == 1e-15 and rel.zero_lr() == 1e-4
    assert AUTO_LR_CONSTANT == 0.084
    assert rel.weight_lr_for(4, 225) == pytest.approx(0.084 / 15)
    assert rel.weight_lr_for(3, 676) == pytest.approx(0.084 / 26)
    assert rel.scale_lr(4, False, 225) == pytest.approx(1.5 * 0.084 / 15)
    assert rel.scale_lr(3, True, 676) == pytest.approx(1.5 * 0.084 / 26)
    assert rel.scale_lr(2, False, 225, group_size=128) == pytest.approx(0.0168)
    assert rel.scale_lr(2, False, 225, group_size=32) == pytest.approx(0.0084)
    assert rel.scale_lr(2, True, 225, group_size=128) == pytest.approx(0.0084)
    clipped = BlockAPConfig(param_mode="relative", scale_init=0.7)
    assert clipped.scale_lr(2, False, 225, group_size=128) == pytest.approx(0.0084)
    explicit_scale = BlockAPConfig(param_mode="relative", quant_lr=0.007)
    assert explicit_scale.scale_lr(2, False, 225, group_size=128) == 0.007
    assert rel.weight_lr_source(4) == "auto"
    assert BlockAPConfig.auto_scale_ratio(4, False) == (1.5, True) and BlockAPConfig.auto_scale_ratio(3, True) == (
        1.5,
        True,
    )
    assert BlockAPConfig.auto_scale_ratio(2, False) == (1.5, False) and BlockAPConfig.auto_scale_ratio(8, True) == (
        1.5,
        False,
    )
    with pytest.raises(ValueError):
        rel.weight_lr_for(4)  # the rule needs the block's steps
    with pytest.raises(ValueError):
        rel.scale_lr()  # and the format
    # a given weight lr: the automatic scale lr follows it
    given = BlockAPConfig(param_mode="relative", weight_lr=1e-3)
    assert given.weight_lr_for(3, 676) == 1e-3 and given.weight_lr_source(3) == "given"
    assert given.scale_lr(3, True, 676) == pytest.approx(1.5e-3)
    by_bits = BlockAPConfig(param_mode="relative", weight_lr_by_bits={3: 2e-3})
    assert by_bits.weight_lr_for(3, 676) == 2e-3 and by_bits.weight_lr_source(3) == "by_bits"
    assert by_bits.weight_lr_for(4, 676) == pytest.approx(0.084 / 26)
    both = BlockAPConfig(param_mode="relative", weight_lr="4e-3", quant_lr=5e-3, adam_eps=1e-12)
    assert both.weight_lr_for(4, 9) == 4e-3 and both.scale_lr(4, False, 9) == 5e-3 and both.adam_eps == 1e-12
    assert not both.weight_lr_auto and not both.quant_lr_auto
    explicit = BlockAPConfig(param_mode="relative", weight_lr="auto", quant_lr="AUTO", auto_lr_constant=0.1)
    assert explicit.weight_lr_for(4, 100) == pytest.approx(0.01) and explicit.scale_lr(4, False, 100) == pytest.approx(
        0.015
    )
    assert math.isclose(
        BlockAPConfig(param_mode="relative", quant_lr="auto", weight_lr=2e-3).scale_lr(2, True, 1), 3e-3
    )
    # abs keeps EfficientQAT's numbers and has no automatic rule
    assert not BlockAPConfig().weight_lr_auto and BlockAPConfig().adam_eps == 1e-8
    for bad in (
        {"weight_lr": "auto"},
        {"quant_lr": "auto"},
        {"param_mode": "relative", "weight_lr": "fast"},
        {"param_mode": "relative", "auto_lr_constant": 0.0},
    ):
        with pytest.raises(ValueError):
            BlockAPConfig(**bad)


def test_registry_resolves_block_ap():
    from auto_round.algorithms.config_resolver import get_algorithm_class
    from auto_round.algorithms.quantization.block_ap.quantizer import BlockAPQuantizer

    assert get_algorithm_class(BlockAPConfig()) is BlockAPQuantizer


@pytest.mark.parametrize(
    "options",
    [
        {},
        {
            "param_mode": "relative",
            "loss_type": "token_rel",
            "select": "best",
            "val_samples": 2,
            "ema_decay": 0.9,
            "weight_trust": 1.0,
            "gradient_accumulate_steps": 2,
        },
        {"select": "best", "eval_every": 1},
        {"zero_lr": 0.2, "scale_init": 0.8, "quant_lr": 1e-5},
        {"zero_lr": 0.02, "zero_eps": 1e-15, "adam_eps": 1e-12, "param_mode": "relative", "scale_init": 0.8},
        {"nblocks": 2, "select": "best", "val_samples": 2},
        {"val_samples": 2, "eval_every": 1},
        {"param_mode": "relative", "val_samples": 2},
    ],
    ids=["paper", "all-options", "best-on-train", "zero-lr", "adam-eps", "two-blocks", "last-with-held-out", "auto-lr"],
)
def test_end_to_end_tiny_model(tiny_opt_model_path, options, monkeypatch):
    """AutoRound(alg_configs=BlockAPConfig) runs, trains and leaves weights on the int grid."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from auto_round import AutoRound
    from auto_round.algorithms.quantization.block_ap.quantizer import BlockAPQuantizer

    reports = []
    monkeypatch.setattr(
        BlockAPQuantizer,
        "last_block_report",
        property(lambda self: reports[-1] if reports else None, lambda self, value: reports.append(value)),
        raising=False,
    )

    model = AutoModelForCausalLM.from_pretrained(tiny_opt_model_path, dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(tiny_opt_model_path)
    torch.manual_seed(0)
    data = [{"input_ids": torch.randint(10, 1000, (2, 32)), "attention_mask": None} for _ in range(4)]
    options = dict(options)
    nblocks = options.pop("nblocks", 1)
    ar = AutoRound(
        model=model,
        tokenizer=tokenizer,
        scheme="W4A16",
        bits=2,
        group_size=32,
        sym=False,
        alg_configs=[BlockAPConfig(epochs=2, **options)],
        dataset=data,
        nsamples=8,
        seqlen=32,
        batch_size=2,
        device_map="cpu",
        enable_torch_compile=False,
    )
    if nblocks > 1:  # the entry point does not forward nblocks; it is the compressor's attribute
        assert ar.nblocks == 1
        ar.nblocks = nblocks
    _, layer_config = ar.quantize()
    quantized = [n for n, c in layer_config.items() if isinstance(c, dict) and c.get("bits", 16) < 16]
    assert quantized
    name = quantized[0]
    layer = dict(ar.model_context.model.named_modules())[name]
    scale = layer.scale.float().repeat_interleave(32, dim=1)
    q = layer.weight.float() / scale + layer.zp.float().repeat_interleave(32, dim=1)
    torch.testing.assert_close(q, q.round(), rtol=0, atol=2e-2)
    assert q.round().min() >= 0 and q.round().max() <= 3
    if options.get("val_samples") and options.get("select", "last") == "last":
        # held-out with select="last": evaluated every step (and at step 0) but the last step is kept
        assert reports, "no Block-AP block report"
        report = reports[0]
        steps = [s for s, _ in report["evals"]]
        assert steps[0] == 0 and len(steps) >= 2 and report["kept_step"] == steps[-1]
    if options.get("param_mode") == "relative" and "quant_lr" not in options:
        # the automatic rule: 0.084 / sqrt(steps), scale x1.5 (W2 asym uses the fallback ratio)
        assert reports
        for report in reports:
            assert report["weight_lr"][2] == pytest.approx(0.084 / report["steps"] ** 0.5)
            assert report["scale_lr"] == pytest.approx(1.5 * report["weight_lr"][2])


def test_init_from_compressed_tensors_checkpoint(tmp_path):
    """init_from starts at the checkpoint's dequantized weight, scale and zero point."""
    import json

    from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
    from safetensors.torch import save_file

    from auto_round.algorithms.quantization.block_ap.init_source import CompressedTensorsInit

    bits, gs = 4, 16
    layer = _linear(bits=bits, group_size=gs)
    layer.global_name = "model.layers.0.proj"
    torch.manual_seed(1)
    q = torch.randint(0, 2**bits, (48, 64))
    zp = torch.randint(0, 2**bits, (48, 64 // gs))
    scale = torch.rand(48, 64 // gs) * 1e-2 + 1e-3
    offset = 2 ** (bits - 1)  # compressed-tensors stores signed integers
    tensors = {
        "model.layers.0.proj.weight_packed": pack_to_int32((q - offset).to(torch.int8), bits),
        "model.layers.0.proj.weight_zero_point": pack_to_int32(
            (zp - offset).to(torch.int8), bits, packed_dim=0
        ).contiguous(),
        "model.layers.0.proj.weight_scale": scale.to(torch.float16),
        "model.layers.0.proj.weight_shape": torch.tensor([48, 64]),
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    weights = {"num_bits": bits, "group_size": gs, "symmetric": False, "strategy": "group", "type": "int"}
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"config_groups": {"group_0": {"weights": weights}}}})
    )
    source = CompressedTensorsInit(str(tmp_path))
    for mode in ("abs", "relative"):
        wrapper = WrapperLinearBlockAP(copy.deepcopy(layer), device="cpu", param_mode=mode, init_source=source)
        s = scale.to(torch.float16).float()
        want = (q - zp.repeat_interleave(gs, 1)).float() * s.repeat_interleave(gs, 1)
        torch.testing.assert_close(wrapper.qdq_weight(), want, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(wrapper.zero_point, zp.float())
        out = wrapper.unwrapper(None)
        torch.testing.assert_close(out.zp.float(), zp.float())
        torch.testing.assert_close(out.weight.float(), want, rtol=1e-6, atol=1e-7)
    other = copy.deepcopy(layer)
    other.global_name = "model.layers.1.proj"
    with pytest.raises(ValueError):
        WrapperLinearBlockAP(other, device="cpu", init_source=source)


def test_zero_point_moves_only_with_a_large_enough_zero_lr():
    """EfficientQAT's 1e-4 cannot move the rounded zero point in a few hundred steps; a larger zero_lr can."""
    torch.manual_seed(0)

    def run(zero_lr, eps=1e-8, loss_scale=1.0):
        layer = nn.Linear(32, 8, bias=False)
        with torch.no_grad():
            layer.weight[:, 0] += 3.0  # one-sided outliers: the best clipping window is not centred
        layer.bits, layer.group_size, layer.sym, layer.data_type = 2, 32, False, "int"
        layer.scale_dtype = torch.float32
        ref = copy.deepcopy(layer)
        wrapper = WrapperLinearBlockAP(layer, scale_init=0.5)
        z0 = wrapper.zero_point.detach().clone()
        wrapper.weight.requires_grad_(False)
        opt = torch.optim.AdamW(
            [{"params": [wrapper.scale], "lr": 1e-3}, {"params": [wrapper.zero_point], "lr": zero_lr, "eps": eps}],
            weight_decay=0.0,
        )
        x = torch.randn(256, 32)
        for _ in range(200):
            loss = (wrapper(x) - ref(x)).pow(2).mean() * loss_scale
            opt.zero_grad()
            loss.backward()
            opt.step()
        return int((wrapper.zero_point.detach().round() != z0).sum())

    assert run(1e-4) == 0
    assert run(2e-2) > 0
    # gradients far below AdamW's eps (a block loss averaged over millions of outputs): the step is
    # lr * grad / eps, so the zero point stays put whatever its lr, unless eps is lowered too
    assert run(2e-2, loss_scale=1e-9) == 0
    assert run(2e-2, eps=1e-20, loss_scale=1e-9) > 0


def test_auto_lr_warnings_cover_what_the_rule_was_measured_for(monkeypatch):
    """The automatic lr warns once per setting it was not measured for: rows per step outside 9..18, steps outside
    224..1350; nothing when both lrs are given."""
    from types import SimpleNamespace

    from auto_round.algorithms.quantization.block_ap import quantizer as q

    warned = []
    monkeypatch.setattr(q.logger, "warning", lambda msg, *args: warned.append(msg % args))
    w4 = SimpleNamespace(bits=4, sym=False, group_size=128)

    def warnings_for(cfg, rows, steps):
        warned.clear()
        q.BlockAPQuantizer._log_block_lrs(
            SimpleNamespace(), cfg, "block 0", nn.Linear(2, 2), [w4], w4, steps, rows, 1e-3, scale_group_size=128
        )
        return list(warned)

    auto = BlockAPConfig(param_mode="relative")
    for rows in (9, 12, 18):
        for steps in (224, 675, 1350):
            assert warnings_for(auto, rows, steps) == [], (rows, steps)
    for rows in (8, 19):
        (msg,) = warnings_for(auto, rows, 675)
        assert f"{rows} rows per step" in msg and "9 rows and at 18 rows" in msg
    for steps in (223, 1351):
        (msg,) = warnings_for(auto, 9, steps)
        assert f"{steps} steps (measured from 224 to 1350)" in msg
    given = BlockAPConfig(param_mode="relative", weight_lr=1e-3, quant_lr=1e-3)
    assert warnings_for(given, 32, 50) == []


def test_e2e_auto_lr_table():
    """E2E-QP lr="auto": one lr per bit width (x3.40 per bit), measured formats flagged, other widths refused."""
    from auto_round.algorithms.quantization.e2e_qp.policy import E2E_LR_BY_BITS, e2e_auto_lr

    assert E2E_LR_BY_BITS == {2: 2.56e-3, 3: 7.52e-4, 4: 2.21e-4, 5: 6.51e-5, 6: 1.92e-5}
    for b in range(2, 6):
        assert E2E_LR_BY_BITS[b] / E2E_LR_BY_BITS[b + 1] == pytest.approx(3.40, rel=0.01)
    assert e2e_auto_lr(3, True, 128) == (7.52e-4, True)
    assert e2e_auto_lr(4, True, 128) == (2.21e-4, True)
    assert e2e_auto_lr(2, False, 128) == (2.56e-3, True)
    assert e2e_auto_lr(4, False, 128) == (2.21e-4, False)  # asym W4 takes the W4 entry, not measured
    assert e2e_auto_lr(4, True, 64) == (2.21e-4, False)
    assert e2e_auto_lr(5) == (6.51e-5, False)
    for bad in ((8, True, 128), (1, False, 128), (None, None, None)):
        with pytest.raises(ValueError):
            e2e_auto_lr(*bad)
    with pytest.raises(ValueError):
        e2e_auto_lr(4, True, 128, mode="abs")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("bits,sym", [(2, False), (3, True), (4, True), (4, False)])
def test_searched_scale_rounds_better(device, bits, sym):
    """``scale_init="search"``: the same latents, a scale that rounds every group at least as well as min/max."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    torch.manual_seed(0)
    layer = nn.Linear(256, 48, bias=False, device=device)
    layer.weight.data.normal_(0, 0.02)
    layer.bits, layer.group_size, layer.sym, layer.data_type, layer.scale_dtype = bits, 64, sym, "int", torch.float32
    errors, wrappers = [], []
    for init in (1.0, "search"):
        w = WrapperLinearBlockAP(copy.deepcopy(layer), device=device, param_mode="relative", scale_init=init)
        torch.testing.assert_close(w.master_weight(), layer.weight, rtol=1e-6, atol=1e-8)
        errors.append((w.qdq_weight() - layer.weight).view(48, -1, 64).square().sum(-1).detach())
        wrappers.append(w)
    torch.testing.assert_close(wrappers[1].s0, wrappers[0].s0, rtol=0, atol=0)  # the unit of the learning rate
    assert bool((torch.sign(wrappers[1].current_scale()) == torch.sign(wrappers[0].current_scale())).all())
    # the factors tried do not hold 1.0 itself: a group may lose a little
    assert float((errors[1] / errors[0]).max()) < 1.05
    assert float(errors[1].sum() / errors[0].sum()) < {2: 0.75, 3: 0.9, 4: 0.97}[bits]


@pytest.mark.parametrize(
    "options, message",
    [
        ({"token_share": 0.0}, "token_share"),
        ({"token_share": 1.5}, "token_share"),
        ({"solve_writers": 2.0}, "share of the tokens"),
        ({"solve_writers": 0.25, "select": "best"}, "last step"),
        ({"solve_writers": 0.25, "select": "last", "ema_decay": 0.9}, "last step"),
        ({"sync_every": 0}, "sync_every"),
        ({"sync_every": 8, "select": "last", "ema_decay": 0.9}, "ema_decay"),
        ({"token_probes": "probes.npz"}, "token_share"),
        ({"token_share": 0.25, "loss_type": "token_rel"}, "mse"),
    ],
)
def test_options_for_fewer_products_refuse_what_they_cannot_do(options, message):
    from auto_round.algorithms.quantization.block_ap.config import BlockAPConfig

    with pytest.raises(ValueError, match=message):
        BlockAPConfig(**options)
