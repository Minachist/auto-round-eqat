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
"""CPU checks of the Qwen4-MoE pieces of EfficientQAT on the AutoRound commands: the .npz token rows, the n-gram
lookup, the finalizer's opt-in steps, the user's layer_config over predefined ignores, the Qwen4 reference cache and
checkpoint writer, refine's per-model defaults.
"""

import json
import os
import struct

import numpy as np
import pytest
import torch


def _npz(path, lengths, width=8, dynamic=True, **extra):
    ids = np.arange(len(lengths) * width, dtype=np.int32).reshape(len(lengths), width)
    np.savez(path, input_ids=ids, lengths=np.array(lengths, np.int32), dynamic=np.array(int(dynamic)), **extra)
    return ids


def test_npz_token_rows_trim_and_mask(tmp_path):
    from auto_round.calibration.token_rows import is_token_rows, load_token_rows

    ids = _npz(tmp_path / "r.npz", [7, 5, 3, 2])
    assert is_token_rows(str(tmp_path / "r.npz")) and is_token_rows("x.npy") and not is_token_rows("pile")
    b = load_token_rows(str(tmp_path / "r.npz"), nsamples=4, seqlen=8, batch_size=2)
    assert [x["input_ids"].shape[1] for x in b] == [7, 3]  # each batch cut to its longest row
    assert torch.equal(b[0]["input_ids"], torch.tensor(ids[:2, :7], dtype=torch.long))
    assert b[0]["attention_mask"].eq(1).all() and b[1]["loss_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    _npz(tmp_path / "s.npz", [3, 5], dynamic=False)
    s = load_token_rows(str(tmp_path / "s.npz"), nsamples=2, seqlen=8, batch_size=2)
    assert s[0]["input_ids"].shape == (2, 8) and s[0]["loss_mask"].sum().item() == 8
    _npz(tmp_path / "u.npz", [3, 5], dynamic=True)
    with pytest.raises(ValueError, match="sorted"):
        load_token_rows(str(tmp_path / "u.npz"), nsamples=2, seqlen=8, batch_size=1)


def _safetensors(path, tensors: dict):
    from safetensors.torch import save_file

    save_file(tensors, str(path))


def _ngram_model(tmp_path, shards=3, rows=5, dim=4):
    d = tmp_path / "model"
    d.mkdir()
    full = torch.randn(shards * rows, dim).bfloat16()
    wm = {}
    for i in range(shards):
        name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
        f = f"model-extra-ngram-{i}.safetensors"
        _safetensors(d / f, {name: full[i * rows : (i + 1) * rows].contiguous()})
        wm[name] = f
    _safetensors(d / "model-0.safetensors", {"model.language_model.norm.weight": torch.ones(dim)})
    wm["model.language_model.norm.weight"] = "model-0.safetensors"
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    return str(d), full


def test_ngram_lookup_from_shards_and_flat_table(tmp_path):
    from auto_round.modeling.qwen4_moe_ngram import NGramLookup, build, ngram_shards

    model, full = _ngram_model(tmp_path)
    assert [k.rsplit("shard_", 1)[1] for _, k in ngram_shards(model)] == ["0.weight", "1.weight", "2.weight"]
    look = NGramLookup(model, threads=2)
    assert (look.rows, look.dim) == (15, 4) and look.weight.device.type == "cpu"
    idx = torch.tensor([[14, 0, 7], [5, 5, 4]])
    assert torch.equal(look(idx), full[idx])
    sink = torch.empty(6, 4, dtype=torch.bfloat16)
    look.sinks = [None, sink]
    look(idx.flip(0))
    look(idx)
    assert torch.equal(sink, full[idx].view(6, 4)) and not look.sinks
    look.feed([torch.zeros(6, 4, dtype=torch.bfloat16), None])
    for _ in range(2):  # a forward and the backward that recomputes it: the kept row, then the one looked up
        assert look(idx).abs().sum() == 0
        assert torch.equal(look(idx.flip(0)), full[idx.flip(0)])
    build(model, str(tmp_path / "table"))
    flat = NGramLookup(model, str(tmp_path / "table"), threads=3)
    assert torch.equal(flat(idx), full[idx])
    look.feed(None)
    with pytest.raises(IndexError):
        look(torch.tensor([15]))


def test_ngram_lookup_reads_a_known_sample_from_its_file(tmp_path, monkeypatch):
    import copy

    from auto_round.modeling.qwen4_moe_ngram import NGramLookup, build

    model, full = _ngram_model(tmp_path)
    table = tmp_path / "table"
    build(model, str(table))
    look = NGramLookup(model, str(table), threads=3, keep_in=str(table))
    a, b, c = (torch.randint(0, 15, (1, 5, 2)) for _ in range(3))
    gathered = []
    gather = look._gather
    monkeypatch.setattr(look, "_gather", lambda idx: gathered.append(idx.size) or gather(idx))
    assert torch.equal(look(a), full[a]) and torch.equal(look(torch.cat([b, a])), full[torch.cat([b, a])])
    assert torch.equal(look(torch.cat([a, b])), full[torch.cat([a, b])])
    assert gathered == [10, 10]  # a sample once, whatever it is batched with
    assert os.listdir(table) == ["ngram_table.bf16.bin"]  # the file has no name
    other = copy.deepcopy(look)
    assert torch.equal(other(a), full[a]) and other._kept_bytes == a.numel() * 8  # a copy has a file of its own

    def full_disk(*args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "pwritev", full_disk)
    for _ in range(2):
        assert torch.equal(look(c), full[c]) and torch.equal(look(a), full[a])
    assert gathered == [10, 10] + [10] + [10, 10]  # the copy's; c from the table each time, a still from the file


def test_ngram_lookup_installed_on_a_meta_skeleton_once(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from auto_round.modeling.qwen4_moe_ngram import NGramLookup, build
    from auto_round.utils.model import install_qwen4_ngram_lookup_

    model_dir, full = _ngram_model(tmp_path)
    build(model_dir, str(tmp_path / "table"))
    monkeypatch.setenv("AR_QWEN4_NGRAM_TABLE", str(tmp_path / "table"))
    with torch.device("meta"):  # a disk-streamed skeleton: the table would be read when its block is materialised
        emb = torch.nn.Module()
        emb.ngram_embedding = torch.nn.Embedding(15, 4)
    ple, layer, root = torch.nn.Module(), torch.nn.Module(), torch.nn.Module()
    ple.ple_embedding, layer.ple = emb, ple
    root.layers = torch.nn.ModuleList([torch.nn.Module(), layer])
    root.config = SimpleNamespace(model_type="qwen4_moe_text")
    assert install_qwen4_ngram_lookup_(root, model_dir) == 0  # only the qwen4_moe model
    root.config = SimpleNamespace(model_type="qwen4_moe")
    assert install_qwen4_ngram_lookup_(root, model_dir) == 1
    look = emb.ngram_embedding
    assert isinstance(look, NGramLookup) and not any(t.is_meta for t in layer.buffers())
    assert look.keep_in == str(tmp_path / "table")
    assert install_qwen4_ngram_lookup_(root, model_dir) == 0 and emb.ngram_embedding is look  # once
    idx = torch.tensor([3, 14])
    assert torch.equal(look(idx), full[idx])


def test_finalizer_restores_config_copies_dirs_removes_strays(tmp_path):
    from auto_round.export.formats.compressed_tensors.finalize import _copy_dirs, _remove_stray, _restore_config

    src, out = tmp_path / "src", tmp_path / "out"
    (src / "tokenizer-compat").mkdir(parents=True)
    (src / "tokenizer-compat" / "tokenizer.json").write_text("{}")
    (src / "config.json").write_text(
        json.dumps(
            {
                "model_type": "x",
                "mtp": 1,
                "quantization_config": {"a": 1},
                "text_config": {"layer_types": ["a"], "mtp_num_hidden_layers": 1},
            }
        )
    )
    (src / "merges.txt").write_text("m")
    out.mkdir()
    (out / "config.json").write_text(
        json.dumps({"model_type": "x", "quantization_config": {"b": 2}, "text_config": {"layer_types": ["a"]}})
    )
    for f in ("tokenizer.json", "merges.txt"):
        (out / f).write_text("written by the export")
    _copy_dirs(str(out), str(src), ["tokenizer-compat", "missing"])
    _remove_stray(str(out), str(src), ["tokenizer.json", "merges.txt", "vocab.json"])
    _restore_config(str(out), str(src))
    cfg = json.loads((out / "config.json").read_text())
    assert (out / "tokenizer-compat" / "tokenizer.json").exists()
    assert not (out / "tokenizer.json").exists() and (out / "merges.txt").exists()  # the original has merges.txt
    assert (
        cfg["mtp"] == 1 and cfg["quantization_config"] == {"b": 2} and cfg["text_config"]["mtp_num_hidden_layers"] == 1
    )


def test_qwen4_keeps_in_proj_a_and_b_unless_the_layer_config_names_them():
    from types import SimpleNamespace

    from auto_round.compressors.base import _leave_layers_to_user_config
    from auto_round.special_model_handler.ignore_layers import get_predefined_ignore_layers

    m = torch.nn.Module()
    m.config = SimpleNamespace(architectures=["Qwen4MoeForConditionalGeneration"], model_type="qwen4_moe")
    m.layers = torch.nn.ModuleList([torch.nn.Module()])
    m.layers[0].linear_attn = torch.nn.Module()
    for proj in ("in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z"):
        setattr(m.layers[0].linear_attn, proj, torch.nn.Linear(4, 4))
    pre = get_predefined_ignore_layers(m)
    assert "linear_attn.in_proj_a" in pre and "linear_attn.in_proj_b" in pre
    assert not [n for n, _ in m.named_modules() if "in_proj_qkv" in n and any(p in n for p in pre)]
    kept = _leave_layers_to_user_config(m, pre, {"linear_attn.in_proj_a": {"bits": 8}})
    assert "layers.0.linear_attn.in_proj_b" in kept and "layers.0.linear_attn.in_proj_a" not in kept


def test_user_layer_config_outranks_predefined_ignores():
    from auto_round.compressors.base import _leave_layers_to_user_config

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_hyper_connection = torch.nn.Module()
            self.attn_hyper_connection.input_mix_weight_down = torch.nn.Linear(4, 4)
            self.attn_hyper_connection.block_inject_weight = torch.nn.Linear(4, 4)
            self.mlp = torch.nn.Module()
            self.mlp.gate = torch.nn.Linear(4, 4)

    m = torch.nn.Module()
    m.layers = torch.nn.ModuleList([Block(), Block()])
    pre = ["hyper_connection", "mlp.gate"]
    assert _leave_layers_to_user_config(m, pre, {"mlp.experts.": {"bits": 4}}) == pre  # nothing taken: unchanged
    kept = _leave_layers_to_user_config(m, pre, {"input_mix_weight_down": {"bits": 8}})
    assert sorted(kept) == [
        "layers.0.attn_hyper_connection.block_inject_weight",
        "layers.0.mlp.gate",
        "layers.1.attn_hyper_connection.block_inject_weight",
        "layers.1.mlp.gate",
    ]


def _rows(tmp_path, lengths, heldout=None):
    path = tmp_path / "rows.npz"
    extra = {
        "prompt_lens": np.array([2] * len(lengths), np.int32),
        "ids": np.array([f"r{i}" for i in range(len(lengths))]),
        "groups": np.array(["ja"] * len(lengths)),
    }
    if heldout is not None:
        extra["heldout"] = np.array(heldout)
    _npz(path, lengths, **extra)
    return str(path)


def test_qwen4_reference_cache_refuses_other_rows_and_short_files(tmp_path):
    from auto_round.algorithms.quantization.e2e_qp import qwen4_moe as Q

    rows = Q.Rows(_rows(tmp_path, [4, 3, 2]))
    d = str(tmp_path / "cache")
    c = Q.TeacherCache(d, rows, 8, str(tmp_path), create=True, ngram=True)
    c.view(1).copy_(torch.ones(3, 8))
    c.done[:] = 1
    del c
    r = Q.TeacherCache(d, rows, 8, str(tmp_path), create=False, ngram=None)
    assert r.has_ngram and r.complete() and torch.equal(r.view(1), torch.ones(3, 8).bfloat16())
    r.view(1).zero_()  # a read-only mapping: the file keeps its values
    assert Q.TeacherCache(d, rows, 8, str(tmp_path), create=False, ngram=None).view(1).sum() == 24
    with pytest.raises(ValueError, match="holds"):
        Q.TeacherCache(d, Q.Rows(rows.path, 2), 8, str(tmp_path), create=False, ngram=None)
    os.truncate(os.path.join(d, "hidden.bin"), 10)
    with pytest.raises(ValueError, match="broken"):
        Q.TeacherCache(d, rows, 8, str(tmp_path), create=False, ngram=None)


def test_qwen4_checkpoint_writer_replaces_exactly_the_trained_scales(tmp_path):
    from safetensors import safe_open

    from auto_round.algorithms.quantization.e2e_qp import qwen4_moe as Q

    src, scales = tmp_path / "s1", tmp_path / "scales"
    src.mkdir()
    scales.mkdir()
    _safetensors(
        src / "model-00001.safetensors",
        {"a.weight_scale": torch.ones(2, 2).half(), "a.weight_packed": torch.zeros(2, 1, dtype=torch.int32)},
    )
    _safetensors(src / "model-extra-ngram-0.safetensors", {"n": torch.zeros(3)})
    (src / "config.json").write_text("{}")
    (src / "e2e_qp_result.json").write_text("{}")
    (src / "tokenizer-compat").mkdir()
    _safetensors(scales / "rank0.safetensors", {"a.weight_scale": torch.full((2, 2), 3.0).half()})
    n = Q.write_ckpt(str(src), tmp_path / "s2", scales, ranks=1)
    assert (
        n == 1
        and not (tmp_path / "s2" / "e2e_qp_result.json").exists()
        and (tmp_path / "s2" / "tokenizer-compat").is_dir()
    )
    assert os.path.samefile(
        src / "model-extra-ngram-0.safetensors", tmp_path / "s2" / "model-extra-ngram-0.safetensors"
    )
    with safe_open(str(tmp_path / "s2" / "model-00001.safetensors"), "pt") as f:
        assert f.get_tensor("a.weight_scale").eq(3).all()
    _safetensors(scales / "rank0.safetensors", {"b.weight_scale": torch.ones(2, 2).half()})
    with pytest.raises(RuntimeError, match="replaced 0"):
        Q.write_ckpt(str(src), tmp_path / "s3", scales, ranks=1)


def test_qwen4_student_reads_a_bf16_head_and_embedding(tmp_path):
    """W8A16 with no layer_config keeps lm_head and the embedding in BF16: the student (stage 2 and the KL evaluation)
    reads them as written (a quantized lm_head was assumed before, KeyError 'lm_head')."""
    from auto_round.algorithms.quantization.e2e_qp import qwen4_moe as Q

    emb, head = torch.randn(6, 4).bfloat16(), torch.randn(6, 4).bfloat16()
    _safetensors(tmp_path / "model.safetensors", {Q.PFX + "embed_tokens.weight": emb, "lm_head.weight": head})
    got = Q.head_and_embed(Q.Weights(str(tmp_path)), {}, None)
    assert torch.equal(got[Q.PFX + "embed_tokens"], emb) and torch.equal(got["lm_head"], head)


@pytest.mark.parametrize("family", ["qwen4_moe", "mistral_large5"])
def test_student_reads_a_quantized_head_and_embedding_with_the_stored_scale(tmp_path, monkeypatch, family):
    """ct_finalize writes their scales in bf16, and fp16 cannot hold the small ones: they must not pass through it."""
    import importlib

    from compressed_tensors.compressors.pack_quantized import pack_to_int32

    from auto_round.algorithms.quantization.block_ap import kernels as K
    from auto_round.algorithms.quantization.e2e_qp import qwen4_moe as Q

    monkeypatch.setattr(Q, "DEV", torch.device("cpu"))
    monkeypatch.setattr(Q, "_ZOFF", {})
    mod = importlib.import_module(f"auto_round.algorithms.quantization.e2e_qp.{family}")
    gen = torch.Generator().manual_seed(0)
    rows, cols, gs = 6, 64, 32
    tensors, want = {}, {}
    for name in (mod.PFX + "embed_tokens", "lm_head"):
        codes = torch.randint(-128, 128, (rows, cols), dtype=torch.int8, generator=gen)
        scale = (torch.rand(rows, cols // gs, generator=gen) * 1e-5 + 1e-6).bfloat16()
        assert not torch.equal(scale.float(), scale.half().float())  # fp16 would show
        tensors[name + ".weight_packed"] = pack_to_int32(codes, 8)
        tensors[name + ".weight_scale"] = scale
        tensors[name + ".weight_shape"] = torch.tensor([rows, cols])
        want[name] = (codes.float() * scale.float().repeat_interleave(gs, dim=1)).bfloat16()
    _safetensors(tmp_path / "model.safetensors", tensors)
    largs = dict.fromkeys(want, (8, gs, True))
    if family == "qwen4_moe":
        got = mod.head_and_embed(mod.Weights(str(tmp_path)), largs, K)
    else:
        reader = mod.ML5Weights(str(tmp_path))
        got = mod._head_and_embed(reader, reader, largs, K)
    assert all(torch.equal(got[name], want[name]) for name in want)


def test_refine_dispatches_qwen4_and_refuses_dense_only_settings(tmp_path):
    from auto_round.algorithms.quantization.e2e_qp import qwen4_moe as Q
    from auto_round.algorithms.quantization.e2e_qp.config import E2EQPConfig, resolve_defaults

    cfg = resolve_defaults(E2EQPConfig(teacher_model="t", dataset="d.npz", embed_on_host=True), "qwen4_moe")
    with pytest.raises(ValueError, match="embed_on_host"):
        Q.train_scales_qwen4(cfg, str(tmp_path), str(tmp_path / "out"))
    cfg = resolve_defaults(E2EQPConfig(teacher_model="t", dataset="d.npz"), "qwen4_moe")
    with pytest.raises(ValueError, match="teacher_cache"):
        Q.train_scales_qwen4(cfg, str(tmp_path), str(tmp_path / "out"))
