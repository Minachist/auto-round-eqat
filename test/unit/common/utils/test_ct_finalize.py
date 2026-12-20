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
"""auto_round.export.formats.compressed_tensors.finalize on a small synthetic checkpoint."""

import json
import os

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from auto_round.export.formats.compressed_tensors.finalize import finalize_checkpoint, main

pytest.importorskip("compressed_tensors")

H = 256
V = 512


def _packed(out_f, in_f, bits, gs):
    return {
        "weight_packed": torch.zeros(out_f, in_f * bits // 32, dtype=torch.int32),
        "weight_scale": torch.ones(out_f, in_f // gs, dtype=torch.bfloat16),
        "weight_shape": torch.tensor([out_f, in_f], dtype=torch.int64),
    }


def _group(bits, gs, targets):
    return {
        "targets": targets,
        "weights": {
            "num_bits": bits,
            "group_size": gs,
            "symmetric": True,
            "strategy": "group",
            "type": "int",
            "observer": "memoryless_minmax",
            "dynamic": False,
        },
        "input_activations": None,
        "output_activations": None,
    }


@pytest.fixture
def dirs(tmp_path):
    torch.manual_seed(0)
    src = tmp_path / "source"
    src.mkdir()
    base = {
        "model.language_model.embed_tokens.weight": torch.randn(V, H, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(V, H, dtype=torch.bfloat16),
        "model.language_model.layers.0.ple.ngram.shard_0.weight": torch.randn(64, 32, dtype=torch.bfloat16),
        "mtp.layers.0.self_attn.q_proj.weight": torch.randn(H, H, dtype=torch.bfloat16),
        "mtp.layers.0.mlp.down_proj.weight": torch.randn(H, H, dtype=torch.bfloat16),
        "mtp.norm.weight": torch.ones(H, dtype=torch.bfloat16),
    }
    save_file(base, str(src / "model.safetensors"))
    (src / "config.json").write_text(
        json.dumps({"text_config": {"layer_types": ["linear_attention", "full_attention"]}})
    )
    (src / "generation_config.json").write_text('{"eos_token_id": [1, 2], "temperature": 0.6}')

    out = tmp_path / "export"
    out.mkdir()
    shard0 = {
        "model.language_model.embed_tokens.weight": base["model.language_model.embed_tokens.weight"],
        "model.language_model.layers.0.ple.ngram.shard_0.weight": torch.empty(0, dtype=torch.bfloat16),
    }
    for layer in (0, 1):
        for e in range(2):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                bits = 4 if layer == 0 else 6
                gs = 128 if layer == 0 else 64
                for k, v in _packed(H, H, bits, gs).items():
                    shard0[f"model.language_model.layers.{layer}.mlp.experts.{e}.{proj}.{k}"] = v
    for k, v in _packed(H, H, 6, 64).items():
        shard0[f"model.language_model.layers.0.self_attn.q_proj.{k}"] = v
    shard1 = {
        "lm_head.weight": base["lm_head.weight"],
        "mtp.layers.0.self_attn.q_proj.weight": base["mtp.layers.0.self_attn.q_proj.weight"],
    }
    save_file(shard0, str(out / "model-00001-of-00002.safetensors"))
    save_file(shard1, str(out / "model-00002-of-00002.safetensors"))
    wm = {k: "model-00001-of-00002.safetensors" for k in shard0}
    wm.update({k: "model-00002-of-00002.safetensors" for k in shard1})
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    quant = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {"group_0": _group(4, 128, ["Linear"]), "group_1": _group(6, 64, ["Linear"])},
        "ignore": ["lm_head", "model.language_model.embed_tokens", "model.visual.blocks.0.attn.qkv"],
    }
    (out / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": quant,
                "text_config": {"layer_types": ["linear_attention", "qwen_sparse_attention"]},
            }
        )
    )
    (out / "quantization_config.json").write_text(json.dumps(quant))
    (out / "generation_config.json").write_text('{"eos_token_id": 1}')
    return src, out


def _names(d):
    return json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]


def test_full_pipeline(dirs):
    src, out = dirs
    finalize_checkpoint(
        str(out),
        source_dir=str(src),
        device="cpu",
        prune_empty=True,
        rtn={"embed_tokens": {"bits": 8, "group_size": 128}, "lm_head": {"bits": 8, "group_size": 128}},
        mtp={"bits": 5, "group_size": 128, "sym": True},
        splice={"ngram": ["model.language_model.layers.0.ple.ngram."]},
        copy_files=["generation_config.json"],
    )
    wm = _names(out)
    # placeholder replaced by the real tensor from the source
    assert wm["model.language_model.layers.0.ple.ngram.shard_0.weight"].startswith("model-extra-ngram-")
    # embed / lm_head packed, BF16 gone
    for stem in ("model.language_model.embed_tokens", "lm_head"):
        assert f"{stem}.weight" not in wm and f"{stem}.weight_packed" in wm
    # MTP Linears packed from the source, BF16 copy dropped, norm kept
    assert "mtp.layers.0.self_attn.q_proj.weight_packed" in wm and "mtp.layers.0.self_attn.q_proj.weight" not in wm
    assert wm["mtp.norm.weight"] == "model-mtp.safetensors"
    for f in set(wm.values()):
        assert (out / f).exists()
    cfg = json.loads((out / "config.json").read_text())
    q = cfg["quantization_config"]
    by_bits = {
        (g["weights"]["num_bits"], g["weights"]["group_size"]): g["targets"] for g in q["config_groups"].values()
    }
    assert by_bits[(4, 128)] == [r"re:(model|language_model)\..*layers\.(0)\.mlp\.experts\."]
    assert r"re:(model|language_model)\..*layers\.(1)\.mlp\.experts\." in by_bits[(6, 64)]
    assert "model.language_model.layers.0.self_attn.q_proj" in by_bits[(6, 64)]
    assert sorted(by_bits[(8, 128)]) == ["re:.*embed_tokens", "re:.*lm_head"]
    assert sorted(by_bits[(5, 128)]) == ["mtp.layers.0.mlp.down_proj", "mtp.layers.0.self_attn.q_proj"]
    assert q["ignore"] == ["model.visual.blocks.0.attn.qkv"]
    assert cfg["text_config"]["layer_types"] == ["linear_attention", "full_attention"]
    assert json.loads((out / "quantization_config.json").read_text()) == q
    assert (out / "generation_config.json").read_bytes() == (src / "generation_config.json").read_bytes()


def test_rtn_matches_reference_formula(dirs):
    src, out = dirs
    finalize_checkpoint(str(out), device="cpu", rtn={"lm_head": {"bits": 8, "group_size": 128}})
    wm = _names(out)
    with safe_open(str(out / wm["lm_head.weight_scale"]), "pt") as f:
        scale = f.get_tensor("lm_head.weight_scale").float()
    w = safe_open(str(src / "model.safetensors"), "pt").get_tensor("lm_head.weight").float()
    expected = w.reshape(V, H // 128, 128).abs().amax(-1) / 127.5
    torch.testing.assert_close(scale, expected.to(torch.bfloat16).float(), rtol=0, atol=0)


def test_splice_link_from_shares_identical_shards(dirs, tmp_path):
    """--splice-link-from hardlinks a splice shard that holds the original's bytes, and writes it when it does not."""
    src, out = dirs
    cfg = '{"prune_empty": true, "splice": {"ngram": ["model.language_model.layers.0.ple.ngram."]}}'
    first = tmp_path / "first"
    main(["--src", str(out), "--out", str(first), "--source", str(src), "--device", "cpu", "--config", cfg])
    name = _names(first)["model.language_model.layers.0.ple.ngram.shard_0.weight"]
    second = tmp_path / "second"
    main(
        [
            "--src",
            str(out),
            "--out",
            str(second),
            "--source",
            str(src),
            "--device",
            "cpu",
            "--config",
            cfg,
            "--splice-link-from",
            str(first),
        ]
    )
    assert _names(second)["model.language_model.layers.0.ple.ngram.shard_0.weight"] == name
    assert os.path.samefile(first / name, second / name)
    # a shard with other bytes is not shared
    save_file(
        {"model.language_model.layers.0.ple.ngram.shard_0.weight": torch.zeros(64, 32, dtype=torch.bfloat16)},
        str(tmp_path / "wrong.safetensors"),
    )
    bad = tmp_path / "bad"
    bad.mkdir()
    os.replace(tmp_path / "wrong.safetensors", bad / name)
    third = tmp_path / "third"
    main(
        [
            "--src",
            str(out),
            "--out",
            str(third),
            "--source",
            str(src),
            "--device",
            "cpu",
            "--config",
            cfg,
            "--splice-link-from",
            str(bad),
        ]
    )
    assert not os.path.samefile(bad / name, third / name)
    with safe_open(str(third / name), "pt") as f, safe_open(str(src / "model.safetensors"), "pt") as g:
        key = "model.language_model.layers.0.ple.ngram.shard_0.weight"
        assert torch.equal(f.get_tensor(key), g.get_tensor(key))


def test_cli_out_leaves_src_untouched(dirs, tmp_path):
    src, out = dirs
    before = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()}
    dst = tmp_path / "finished"
    main(
        [
            "--src",
            str(out),
            "--out",
            str(dst),
            "--source",
            str(src),
            "--device",
            "cpu",
            "--config",
            '{"prune_empty": true, "rtn": {"embed_tokens": {"bits": 8, "group_size": 128}}}',
        ]
    )
    after = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()}
    assert before == after
    assert "model.language_model.embed_tokens.weight_packed" in _names(dst)


def _read(d):
    out = {}
    for path in d.glob("*.safetensors"):
        with safe_open(str(path), "pt") as f:
            out.update({k: f.get_tensor(k) for k in f.keys()})
    return out


def test_rename_changes_names_only(dirs, tmp_path):
    src, out = dirs
    rules = {r"(\.self_attn)\.q_proj\.": r"\1.wq.", r"^lm_head\.": "output."}
    cfg = json.dumps({"prune_empty": True, "config_groups": False, "rename": rules})
    quant = json.loads((out / "config.json").read_text())
    quant["quantization_config"]["config_groups"]["group_1"]["targets"] = [
        "model.language_model.layers.0.self_attn.q_proj",
        "re:.*self_attn.q_proj",
    ]
    (out / "config.json").write_text(json.dumps(quant))
    before, stamps = _read(out), {p.name: p.read_bytes() for p in out.iterdir()}
    dst = tmp_path / "renamed"
    main(["--src", str(out), "--out", str(dst), "--device", "cpu", "--config", cfg])
    assert {p.name: p.read_bytes() for p in out.iterdir()} == stamps  # --src is hardlinked, never written
    after = _read(dst)
    assert set(after) == set(_names(dst))
    for name, value in after.items():
        was = name.replace(".self_attn.wq.", ".self_attn.q_proj.").replace("output.", "lm_head.")
        assert torch.equal(value, before[was]) and value.dtype == before[was].dtype, name
    assert "model.language_model.layers.0.self_attn.wq.weight_packed" in after
    q = json.loads((dst / "config.json").read_text())["quantization_config"]
    # names follow, patterns are the user's
    assert q["config_groups"]["group_0"]["targets"] == ["Linear"]
    assert q["config_groups"]["group_1"]["targets"] == [
        "model.language_model.layers.0.self_attn.wq",
        "re:.*self_attn.q_proj",
    ]
    assert "output" in q["ignore"] and "lm_head" not in q["ignore"]


def test_rename_refuses_unused_rules_and_collisions(dirs):
    _, out = dirs
    with pytest.raises(ValueError, match="no tensor matches.*typo"):
        finalize_checkpoint(str(out), device="cpu", rename={r"^lm_head\.": "output.", "typo": "x"})
    with pytest.raises(ValueError, match="same name"):
        finalize_checkpoint(str(out), device="cpu", rename={r"\.experts\.\d+\.": ".experts.0."})
    assert "lm_head.weight" in _names(out)


def test_expert_targets_by_naming():
    """Experts of model.layers.N stay listed by name, except under Mistral 5's w1 / w2."""
    from auto_round.export.formats.compressed_tensors.finalize import _build_targets

    def targets(head, projs):
        names = [f"{head}.layers.{i}.mlp.experts.{e}.{p}" for i in range(2) for e in range(2) for p in projs]
        return names, _build_targets(dict.fromkeys(names, (4, 128, True)))[(4, 128, True)]

    pattern = [r"re:(model|language_model)\..*\.mlp\.experts\..*"]
    qwen = ("gate_proj", "up_proj", "down_proj")
    assert targets("model.language_model", qwen)[1] == pattern
    names, got = targets("model", qwen)
    assert got == sorted(names)
    assert targets("model", ("w1", "w2"))[1] == pattern


def test_source_may_be_in_mistral_format(dirs):
    """An original with consolidated.safetensors.index.json, read only when tensors are taken from it."""
    src, out = dirs
    os.rename(src / "model.safetensors", src / "consolidated-00001-of-00001.safetensors")
    finalize_checkpoint(str(out), source_dir=str(src), device="cpu", prune_empty=True, copy_files=True)
    with safe_open(str(src / "consolidated-00001-of-00001.safetensors"), "pt") as f:
        weight_map = dict.fromkeys(f.keys(), "consolidated-00001-of-00001.safetensors")
    (src / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    finalize_checkpoint(str(out), source_dir=str(src), device="cpu", mtp={"bits": 8, "group_size": 128})
    assert "mtp.layers.0.mlp.down_proj.weight_packed" in _names(out)


# ---- parts of an original that AutoRound does not export, for models this module knows nothing about ----

DRAFT = {
    "prefixes": ["draft."],
    "drop": [r"\.calib$"],
    "quantize": {
        r"\.experts\.\d+\.": {"bits": 4, "group_size": 32, "full_range": True},
        r"\.proj$": {"bits": 8, "group_size": 128},
    },
}


@pytest.fixture
def speech(tmp_path):
    """A made-up model: audio tower in BF16, a draft head with MXFP4 experts and one FP8 linear, engine.json."""
    torch.manual_seed(0)
    src, out = tmp_path / "speech", tmp_path / "speech-export"
    src.mkdir(), out.mkdir()
    base = {
        "blocks.0.q.weight": torch.randn(H, H, dtype=torch.bfloat16),
        "audio.layers.0.q.weight": torch.randn(H, H, dtype=torch.bfloat16),
        "audio.norm.weight": torch.ones(H, dtype=torch.bfloat16),
        "draft.0.proj.weight": torch.randint(0, 100, (H, H), dtype=torch.uint8).view(torch.float8_e4m3fn),
        "draft.0.proj.weight_scale_inv": torch.full((H, 1), 0.5),
        "draft.0.proj.calib": torch.ones(1),
        "draft.0.norm.weight": torch.ones(H, dtype=torch.bfloat16),
    }
    for e in range(2):
        base[f"draft.0.experts.{e}.up.weight"] = torch.randint(0, 256, (H, H // 2), dtype=torch.uint8)
        base[f"draft.0.experts.{e}.up.weight_scale"] = torch.randint(120, 125, (H, H // 32), dtype=torch.uint8)
    save_file(base, str(src / "model.safetensors"))
    (src / "engine.json").write_text('{"dim": 256, "stale": 1, "q": "old"}')
    export = {
        **{f"model.layers.{i}.q.{k}": v for i, gs in ((0, 128), (1, 128)) for k, v in _packed(H, H, 4, gs).items()},
        "model.layers.2.q.weight": torch.randn(H, H, dtype=torch.bfloat16),
        # what AutoRound's own copy of missing tensors leaves: raw tensors under the names of the packed ones
        "draft.0.experts.0.up.weight": base["draft.0.experts.0.up.weight"],
        "draft.0.experts.0.up.weight_scale": base["draft.0.experts.0.up.weight_scale"],
        "draft.0.proj.calib": base["draft.0.proj.calib"],
    }
    save_file(export, str(out / "model.safetensors"))
    quant = {"quant_method": "compressed-tensors", "config_groups": {"group_0": _group(4, 128, ["Linear"])}}
    (out / "config.json").write_text(json.dumps({"quantization_config": {**quant, "ignore": ["lm_head"]}}))
    return src, out, base


def _finish(src, out, **over):
    cfg = {
        "splice": {"audio": ["audio."], "draft": DRAFT},
        "check_source": {"exported": [r"^blocks\."]},
        "copy_files": ["engine.json"],
        "engine_config": {
            "file": "engine.json",
            "key": "q",
            "modules": {r"^draft\.0\.": "model.layers.3."},
            "ignore": ["re:extra"],
            "remove": ["stale"],
        },
    }
    finalize_checkpoint(str(out), source_dir=str(src), device="cpu", **{**cfg, **over})


def _scheme_of(quant, name):
    """As vLLM does: ignore first, then the first target that matches."""
    import re

    if any(re.match(x[3:], name) for x in quant["ignore"]):
        return None
    for group in quant["config_groups"].values():
        if any(re.match(x[3:], name) for x in group["targets"]):
            return group["weights"]["num_bits"], group["weights"]["group_size"]
    return None


def test_parts_of_an_unknown_model_by_config_only(speech):
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

    from auto_round.modeling.mistral_large5 import dequantize_mxfp4_e8m0

    src, out, base = speech
    _finish(src, out)
    got = _read(out)
    assert set(got) == set(_names(out))
    assert torch.equal(got["audio.layers.0.q.weight"], base["audio.layers.0.q.weight"])
    assert "draft.0.norm.weight" in got
    assert not [n for n in got if n.endswith((".calib", "scale_inv")) or n == "draft.0.proj.weight"]

    def restored(stem, bits):
        scale = got[f"{stem}.weight_scale"].float()
        codes = unpack_from_int32(got[f"{stem}.weight_packed"], bits, torch.Size((H, H))).float()
        return codes * scale.repeat_interleave(H // scale.shape[1], 1), scale.repeat_interleave(H // scale.shape[1], 1)

    for e in range(2):
        stem = f"draft.0.experts.{e}.up"
        assert f"{stem}.weight" not in got and got[f"{stem}.weight_scale"].dtype == torch.float16
        want = dequantize_mxfp4_e8m0(base[f"{stem}.weight"], base[f"{stem}.weight_scale"], torch.float32)
        back, scale = restored(stem, 4)
        # one step at the far end of the signed range, half a step elsewhere
        assert ((back - want).abs() <= scale.abs() * 1.001).all()
        assert (back - want).abs().mean() < scale.abs().mean() / 2
        groups = want.view(H, -1, 32)
        side = torch.where(groups.amax(-1) < -groups.amin(-1), 1.0, -1.0)
        assert torch.equal(got[f"{stem}.weight_scale"].float().sign(), side)
    back, scale = restored("draft.0.proj", 8)
    off = (back - base["draft.0.proj.weight"].float() * 0.5).abs()
    assert (off <= scale * 1.01).all() and off.mean() < scale.mean() * 0.3  # the bf16 scale moves large codes a little

    engine = json.loads((out / "engine.json").read_text())
    assert "stale" not in engine and engine["dim"] == 256
    q = engine["q"]
    for parent in ("", "wrapper."):
        assert _scheme_of(q, parent + "model.layers.0.q") == (4, 128)
        assert _scheme_of(q, parent + "model.layers.2.q") is None  # kept in BF16, between quantized siblings
        assert _scheme_of(q, parent + "model.layers.3.experts.1.up") == (4, 32)
        assert _scheme_of(q, parent + "model.layers.3.proj") == (8, 128)
        assert _scheme_of(q, parent + "audio.layers.0.q") is None
    targets = [t for g in q["config_groups"].values() for t in g["targets"]]
    assert "re:extra" in q["ignore"] and not [t for t in targets if "draft" in t]
    # config.json keeps the names of the tensors
    own = json.loads((out / "config.json").read_text())["quantization_config"]["config_groups"].values()
    assert any("draft.0.proj" in g["targets"] for g in own)

    before = {k: v.clone() for k, v in got.items()}
    _finish(src, out)  # a second run changes nothing
    again = _read(out)
    assert set(again) == set(before) and all(torch.equal(again[k], before[k]) for k in before)


def test_a_part_that_was_forgotten_stops_the_step(speech):
    src, out, _ = speech
    with pytest.raises(ValueError, match=r"2 tensors.*audio\.layers\.\*\.q\.weight \(x1\)"):
        _finish(src, out, splice={"draft": DRAFT})
    _finish(src, out, splice={"draft": DRAFT}, check_source={"exported": [r"^blocks\."], "dropped": [r"^audio\."]})


def test_configs_that_do_nothing_are_refused(speech):
    src, out, _ = speech
    cases = [
        ({"splice": {"x": {"prefixes": ["typo."]}}}, r"no tensor \['typo\.'\]"),
        ({"splice": {"x": {**DRAFT, "quantize": {"typo": {"bits": 4}}}}}, "no weight is quantized by.*typo"),
        ({"splice": {"x": {**DRAFT, "quant": {}}}}, "unknown keys"),
        ({"engine_config": {"file": "engine.json", "key": "q", "modules": {"typo": "x"}}}, "no module matches"),
        ({"engine_config": {"file": "none.json", "key": "q"}}, "no none.json"),
    ]
    for over, message in cases:
        with pytest.raises(ValueError, match=message):
            _finish(src, out, **over)


def test_an_unreadable_source_format_is_refused(speech, tmp_path):
    src, out, base = speech
    base["draft.0.experts.0.up.weight_scale"] = torch.ones(H, 3)
    save_file(base, str(src / "model.safetensors"))
    with pytest.raises(ValueError, match="cannot read draft.0.experts.0.up.weight"):
        _finish(src, out)


def test_module_patterns_refuse_siblings_of_two_schemes():
    from auto_round.export.formats.compressed_tensors.finalize import _module_patterns

    with pytest.raises(ValueError, match="differ in scheme"):
        _module_patterns({"layers.0.experts.0.w1": (4, 32, True), "layers.0.experts.1.w1": (3, 64, True)})
    with pytest.raises(ValueError, match="more than one scheme"):
        _module_patterns({"layers.0.q": (4, 32, True), "model.layers.0.q": None})
