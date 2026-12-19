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
