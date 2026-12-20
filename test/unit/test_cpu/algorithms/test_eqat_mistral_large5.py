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
"""CPU checks of Mistral 5 (`mistral_large5`): MXFP4 decoding, the checkpoint name map, the disk stream, the model's
causality and sparse attention, expert parallel, and the names vLLM loads."""

import json
import os
import re
from pathlib import Path
from test.mistral5_helpers import TOPK, tiny_config, write_export, write_rows, write_source

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors import safe_open

from auto_round.modeling import mistral_large5 as M

FINALIZE = Path(__file__).parents[4] / "examples" / "EfficientQAT" / "mistral5_w3g64_ct_finalize.json"


def _names(directory):
    return set(json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"])


def _tensors(directory):
    out = {}
    for path in directory.glob("*.safetensors"):
        with safe_open(str(path), "pt") as f:
            out.update({k: f.get_tensor(k) for k in f.keys()})
    return out


def test_mxfp4_decoding_matches_the_format_definition():
    codes = torch.arange(256, dtype=torch.uint8).view(2, 128)
    scales = torch.tensor([[127, 120, 130, 1, 127, 127, 127, 127], [100, 127, 127, 127, 127, 127, 127, 140]]).byte()
    want = torch.empty(2, 256)
    for r in range(2):
        for i in range(256):
            byte = int(codes[r, i // 2])
            code = byte & 0xF if i % 2 == 0 else byte >> 4  # the low nibble comes first
            sign, exp, frac = -1.0 if code & 8 else 1.0, (code >> 1) & 3, code & 1
            value = frac / 2 if exp == 0 else (1 + frac / 2) * 2.0 ** (exp - 1)  # E2M1, subnormals at exp 0
            want[r, i] = sign * value * 2.0 ** (int(scales[r, i // 32]) - 127)
    assert torch.equal(M.dequantize_mxfp4_e8m0(codes, scales, torch.float32), want)


def test_layer_pattern_and_params_json(tmp_path):
    mixers, ffns, msub, fsub = M.parse_hybrid_layer_pattern("M-*EMEM")
    assert mixers == ["linear_attention", "full_attention", "linear_attention", "linear_attention"]
    assert ffns == ["dense", "moe", "moe", "none"] and msub == [0, 2, 4, 6] and fsub == [1, 3, 5, None]
    with pytest.raises(ValueError, match="Unexpected"):
        M.parse_hybrid_layer_pattern("-M")
    params = {
        "dim": 256,
        "hidden_dim": 256,
        "n_heads": 8,
        "n_kv_heads": 1,
        "head_dim": 32,
        "norm_eps": 1e-5,
        "vocab_size": 266,
        "max_position_embeddings": 1048576,
        "hybrid_layer_pattern": "M-*EMEM",
        "gdp": {
            "n_qk_heads": 8,
            "n_v_heads": 8,
            "qk_head_dim": 32,
            "v_head_dim": 32,
            "conv_kernel_size": 4,
            "num_householder": 3,
        },
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        "moe": {
            "num_experts": 6,
            "num_experts_per_tok": 2,
            "expert_hidden_dim": 256,
            "expert_latent_dim": 128,
            "routed_scale": 3.16,
        },
        "dsa": {"topk": TOPK, "n_heads": 2, "head_dim": 16},
    }
    (tmp_path / "params.json").write_text(json.dumps(params))
    got = M.MistralLarge5Config.from_mistral_params(tmp_path / "params.json").to_dict()
    assert got == tiny_config().to_dict()


def test_disk_stream_reads_the_published_layout(tmp_path, monkeypatch):
    from auto_round.utils import disk_stream_util as D

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg = tiny_config()
    source = write_source(tmp_path / "src", cfg)
    model, tokenizer, index = D.build_meta_model(str(tmp_path / "src"))
    assert isinstance(model, M.MistralLarge5ForCausalLM)
    ids = tokenizer("héllo")["input_ids"]
    assert ids[0] == tokenizer.bos_token_id and tokenizer.decode(ids, skip_special_tokens=True) == "héllo"
    D.materialize_non_block_params(model, ["model.layers"], index, "cpu")
    for i, layer in enumerate(model.model.layers):
        D.materialize_module(layer, f"model.layers.{i}", index, "cpu")
    mapper = M.MistralLarge5KeyMapper(cfg.hybrid_layer_pattern)
    used = set()
    for name, p in model.named_parameters():
        wk, sk = mapper.resolve(name)
        want = source[wk]
        used.add(wk)
        if sk is not None:
            want = M.dequantize_mxfp4_e8m0(want, source[sk])
            used.add(sk)
        assert not p.is_meta and torch.equal(p.float(), want.float()), name
    # every tensor that the example's ct_finalize declares as exported by the text model has a place in it
    (exported,) = json.loads(FINALIZE.read_text())["check_source"]["exported"]
    assert used == {n for n in source if re.search(exported, n)}


def _random_model(**overrides):
    torch.manual_seed(0)
    model = M.MistralLarge5ForCausalLM(tiny_config(**overrides)).float().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape) * 0.1)
    return model


@torch.no_grad()
def test_logits_do_not_depend_on_later_tokens():
    # enough indexer heads that no key scores exactly 0 (relu on every head): top-k may break such a tie either way
    model = _random_model(index_n_heads=16)
    ids = torch.randint(10, 266, (1, 3 * TOPK))
    full = model(ids).logits
    for n in (TOPK - 2, TOPK, TOPK + 5):  # inside, at and past the dense part of the sparse attention
        torch.testing.assert_close(model(ids[:, :n]).logits, full[:, :n], atol=1e-4, rtol=1e-4)


@torch.no_grad()
def test_sparse_attention_keys_are_causal_and_exact():
    attn = _random_model().model.layers[1].self_attn
    x = torch.randn(1, 3 * TOPK, 256)
    idx = attn.indexer.select_topk(x)
    assert idx.shape == (1, 2 * TOPK, TOPK) and attn.indexer.select_topk(x[:, :TOPK]) is None
    for t, row in enumerate(idx[0].tolist(), TOPK):
        assert len(set(row)) == TOPK and max(row) <= t
    got = attn(x)
    q = attn.wq(x).view(-1, 8, 32)
    k, v = attn.wk(x)[0], attn.wv(x)[0]
    want = []
    for t in range(3 * TOPK):
        keys = list(range(t + 1)) if t < TOPK else idx[0, t - TOPK].tolist()
        want.append(torch.softmax(q[t] @ k[keys].T * 32**-0.5, -1) @ v[keys])
    torch.testing.assert_close(got[0], attn.o_proj(torch.stack(want).flatten(1)), atol=1e-5, rtol=1e-4)


WORLD = 3
SIZES = [7, 0, 5]  # one rank has no tokens


def _experts():
    torch.manual_seed(0)
    return M.MistralLarge5RoutedExperts(tiny_config()).double()


def _expert_inputs(rank):
    g = torch.Generator().manual_seed(100 + rank)
    n = SIZES[rank]
    hs = torch.randn(n, 128, generator=g, dtype=torch.float64)
    w, idx = torch.softmax(torch.randn(n, 6, generator=g, dtype=torch.float64), -1).topk(2, -1)
    return hs, idx, w


def _worker(rank, init_file, out_file):
    from auto_round.algorithms.quantization.block_ap import expert_parallel as ep

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    mod = _experts()
    assert [n for n, _ in ep.expert_modules(torch.nn.ModuleDict({"experts": mod}))] == ["experts"]
    plan = ep.EPPlan(owner=ep.round_robin_owner(6, WORLD), rank=rank, world=WORLD)
    ep.attach(mod, plan)
    hs, idx, w = _expert_inputs(rank)
    hs.requires_grad_(True)
    out = mod(hs, idx, w)
    out.square().sum().backward()
    grads = {f"{e}.{n}": p.grad for e in plan.local for n, p in getattr(mod, str(e)).named_parameters()}
    torch.save({"out": out.detach(), "dx": hs.grad, "grads": grads}, f"{out_file}.{rank}")
    dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is not available")
def test_expert_parallel_matches_one_process(tmp_path):
    mod = _experts()
    parts = [_expert_inputs(r) for r in range(WORLD)]
    hs = torch.cat([p[0] for p in parts]).requires_grad_(True)
    out = mod(hs, torch.cat([p[1] for p in parts]), torch.cat([p[2] for p in parts]))
    out.square().sum().backward()
    mp.spawn(_worker, args=(str(tmp_path / "init"), str(tmp_path / "out")), nprocs=WORLD, join=True)
    start, params = 0, dict(mod.named_parameters())
    for r in range(WORLD):
        got, n = torch.load(f"{tmp_path / 'out'}.{r}"), SIZES[r]
        torch.testing.assert_close(got["out"], out[start : start + n].detach())
        torch.testing.assert_close(got["dx"], hs.grad[start : start + n])
        for name, g in got["grads"].items():
            want = params[name].grad
            assert (g is None) == (want is None)
            if g is not None:
                torch.testing.assert_close(g, want)
        start += n


def test_finalized_checkpoint_has_the_names_vllm_loads(tmp_path):
    """The example's ct_finalize config on a stage 1 export: names, unchanged data, one expert target."""
    from auto_round.algorithms.quantization.e2e_qp.mistral_large5 import ML5Weights
    from auto_round.export.formats.compressed_tensors.finalize import main

    pytest.importorskip("compressed_tensors")
    cfg = tiny_config()
    write_source(tmp_path / "src", cfg)
    write_export(tmp_path / "export", tmp_path / "src", cfg)
    before = _tensors(tmp_path / "export")
    args = ["--src", str(tmp_path / "export"), "--out", str(tmp_path / "done"), "--source", str(tmp_path / "src")]
    main([*args, "--device", "cpu", "--config", str(FINALIZE)])
    after = _tensors(tmp_path / "done")
    assert set(after) == _names(tmp_path / "done") and set(before) == _names(tmp_path / "export")
    assert not [n for n in after if ".experts." in n and "_proj" in n or n.endswith(("_conv1d", "qscale_weight"))]
    source = _tensors(tmp_path / "src")
    vision = [n for n in source if n.startswith(("vision_", "patch_merger.", "pre_mm_projector_norm."))]
    assert len(vision) == 5 and all(torch.equal(after[n], source[n]) for n in vision)
    assert "mtp_layers.0.experts.1.w2.weight_packed" in after and "mtp_linear.weight" in after
    assert "model.layers.1.mlp.experts.5.w2.weight_packed" in after
    assert "model.layers.1.mlp.routed_expert_up_proj.weight" in after  # not a routed expert: keeps its name
    assert "model.layers.0.self_attn.q_conv1d.weight" in after
    back = {M.parameter_name(n): t for n, t in after.items()}
    same = [n for n in before if n not in ("model.embed_tokens.weight", "lm_head.weight")]
    assert len(back) == len(after) and all(torch.equal(back[n], before[n]) for n in same)
    quant = json.loads((tmp_path / "done" / "config.json").read_text())["quantization_config"]
    groups = {g["weights"]["num_bits"]: g["targets"] for g in quant["config_groups"].values()}
    assert groups[3] == [r"re:(model|language_model)\..*\.mlp\.experts\..*"]
    assert "model.layers.0.mlp.w1" in groups[8] and "lm_head" not in quant["ignore"]
    assert (tmp_path / "done" / "tekken.json").exists()
    # what vLLM reads: its own module names, the layer of the MTP head after the 40 of the published model
    params = json.loads((tmp_path / "done" / "params.json").read_text())
    assert "converted" not in params and params["dim"] == 256
    targets = {
        (g["weights"]["num_bits"], g["weights"]["group_size"]): g["targets"]
        for g in params["quantization"]["config_groups"].values()
    }

    def schemes(name):
        return [k for k, group in targets.items() if any(re.match(x[3:], name) for x in group)]

    for parent in ("", "language_model."):
        assert schemes(parent + "model.layers.1.mlp.experts.0.w1") == [(3, 64)]
        assert schemes(parent + "model.layers.40.mlp.experts.0.w1") == [(4, 32)]
        assert schemes(parent + "model.layers.40.self_attn.o_proj") == [(8, 128)]
        assert schemes(parent + "lm_head") == [(8, 128)]
        assert not schemes(parent + "model.layers.40.mlp.gate") and not schemes(parent + "model.eagle_linear")
    # the reader of refine and the evaluation sees the same tensors under both spellings
    old, new = ML5Weights(str(tmp_path / "export"), cfg), ML5Weights(str(tmp_path / "done"), cfg)
    assert set(same) <= set(new.keys()) and all(torch.equal(old.get_raw(n), new.get_raw(n)) for n in same)
    name = "model.layers.1.mlp.experts.0.up_proj.weight_scale"
    assert (old.file_name[name], new.file_name[name]) == (name, "model.layers.1.mlp.experts.0.w1.weight_scale")


def test_both_spellings_in_one_checkpoint_are_refused(tmp_path):
    from safetensors.torch import save_file

    from auto_round.algorithms.quantization.e2e_qp.mistral_large5 import ML5Weights

    stem = "model.layers.1.mlp.experts.0"
    save_file({f"{stem}.w1.weight": torch.ones(1)}, os.path.join(tmp_path, "a.safetensors"))
    save_file({f"{stem}.up_proj.weight": torch.ones(1)}, os.path.join(tmp_path, "b.safetensors"))
    with pytest.raises(ValueError, match="both"):
        ML5Weights(str(tmp_path))


def test_stage_2_layers_keep_the_router_biases_in_fp32(tmp_path):
    """The layers of the teacher and of the student: fp32 biases, bit for bit, and everything else in bf16."""
    from auto_round.algorithms.quantization.e2e_qp import mistral_large5 as Q

    cfg = tiny_config()
    write_source(tmp_path / "src", cfg)
    reader = Q.ML5Weights(str(tmp_path / "src"), cfg)
    seen = 0
    for i, ffn in enumerate(cfg.ffn_layer_types):
        layer = Q.make_layer_skeleton(cfg, i)
        wide = [n for n, p in layer.named_parameters() if p.dtype != torch.bfloat16]
        assert wide == (["mlp.router_biases"] if ffn == "moe" else [])
        layer.to_empty(device="cpu")
        Q._load_fp_ml5(layer, f"model.layers.{i}.", reader, reader)
        if ffn == "moe":
            stored = reader.get_model_tensor(f"model.layers.{i}.mlp.router_biases", dtype=torch.float32)
            assert not torch.equal(stored, stored.bfloat16().float())  # bf16 would show
            assert torch.equal(layer.mlp.router_biases, stored)
            seen += 1
    assert seen == 2


def test_reference_cache_of_the_rounded_router_biases_is_refused(tmp_path):
    """A cache filled before the biases were kept in fp32 has no entry for them in meta.json."""
    from auto_round.algorithms.quantization.e2e_qp import mistral_large5 as Q

    cfg = tiny_config()
    rows = Q.Rows(write_rows(tmp_path / "rows.npz", [5, 4]))
    args = (str(tmp_path / "old"), rows, cfg.hidden_size, str(tmp_path / "src"))
    Q.TeacherCache(*args, create=True, ngram=False)
    with pytest.raises(ValueError, match="router_biases"):
        Q._reference_cache(args[3], rows, args[0], cfg, create=False)
    Q._reference_cache(args[3], rows, str(tmp_path / "new"), cfg, create=True)
    assert not Q._reference_cache(args[3], rows, str(tmp_path / "new"), cfg, create=False).complete()
