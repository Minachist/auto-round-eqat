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
"""EfficientQAT through AutoRound's command line: Block-AP's --bap_* flags, the token-id dataset, --text_only,
``auto_round refine`` (E2E-QP) and ``auto_round eval --kld_dataset``."""

import json
import os

import numpy as np
import pytest
import torch


def _quantize_args(argv):
    from auto_round.cli.main import _apply_recipe_defaults, _extract_common_quantization_kwargs
    from auto_round.cli.parser import build_quantize_parser

    args = build_quantize_parser().parse_args(argv)
    _apply_recipe_defaults(args)
    return args, _extract_common_quantization_kwargs(args)


def test_block_ap_flags_build_its_config():
    from auto_round.algorithms.quantization.block_ap.config import BlockAPConfig
    from auto_round.cli.algorithms import AlgorithmHandler

    args, common = _quantize_args(
        [
            "m",
            "--alg_configs",
            "block_ap",
            "--bap_epochs",
            "3",
            "--bap_param",
            "relative",
            "--bap_val",
            "18",
            "--bap_eval_every",
            "45",
            "--gradient_accumulate_steps",
            "3",
            "--bap_weight_lr_bits",
            "4:1e-3,3:2e-3",
            "--no-bap_fused_norm",
        ]
    )
    (cfg,) = AlgorithmHandler.build_configs(args, common)
    assert isinstance(cfg, BlockAPConfig)
    assert (cfg.epochs, cfg.param_mode, cfg.val_samples, cfg.eval_every) == (3, "relative", 18, 45)
    assert cfg.gradient_accumulate_steps == 3 and cfg.weight_lr_by_bits == {4: 1e-3, 3: 2e-3}
    assert cfg.weight_lr_auto and cfg.quant_lr_auto and cfg.fused_qdq and not cfg.fused_norm
    # the flags left out take the constructor's defaults
    default = BlockAPConfig()
    for name in (
        "select",
        "loss_type",
        "train_fp_params",
        "clip_grad",
        "min_lr_factor",
        "scale_init",
        "nblocks",
        "expert_parallel",
        "adam_state_dtype",
        "ema_decay",
        "weight_trust",
        "init_from",
    ):
        assert getattr(cfg, name) == getattr(default, name), name


def test_block_ap_lr_flags_take_numbers_and_auto():
    from auto_round.cli.algorithms import AlgorithmHandler

    args, common = _quantize_args(
        ["m", "--alg_configs", "efficientqat", "--bap_weight_lr", "2e-5", "--bap_quant_lr", "1e-4"]
    )
    (cfg,) = AlgorithmHandler.build_configs(args, common)
    assert cfg.weight_lr == 2e-5 and cfg.quant_lr == 1e-4 and not cfg.weight_lr_auto
    args, common = _quantize_args(
        ["m", "--alg_configs", "block_ap", "--bap_param", "relative", "--bap_weight_lr", "auto"]
    )
    (cfg,) = AlgorithmHandler.build_configs(args, common)
    assert cfg.weight_lr is None and cfg.weight_lr_auto


def test_block_ap_help_lists_its_flags():
    from auto_round.cli.algorithms import AlgorithmHandler

    text = AlgorithmHandler.format_detail("block_ap")
    for flag in ("--bap_epochs", "--bap_param", "--bap_weight_lr", "--bap_val", "--gradient_accumulate_steps"):
        assert flag in text


def test_token_rows(tmp_path):
    from auto_round.calibration.token_rows import is_token_rows, load_token_rows

    ids = np.arange(5 * 6, dtype=np.int32).reshape(5, 6)
    path = tmp_path / "rows.npy"
    np.save(path, ids)
    assert is_token_rows(str(path)) and not is_token_rows("NeelNanda/pile-10k") and not is_token_rows(None)
    plain = load_token_rows(str(path), 4, 5, 3)
    assert [b["input_ids"].shape for b in plain] == [(3, 5), (1, 5)]
    assert all(b["attention_mask"] is None and "loss_mask" not in b for b in plain)
    assert plain[0]["input_ids"].dtype == torch.long and torch.equal(
        plain[0]["input_ids"], torch.tensor(ids[:3, :5]).long()
    )
    np.save(tmp_path / "rows_len.npy", np.array([2, 6, 1, 3, 4]))
    masked = load_token_rows(str(path), 4, 5, 2)
    assert torch.equal(
        torch.cat([b["loss_mask"] for b in masked]),
        torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0], [1, 1, 1, 0, 0]]),
    )
    assert load_token_rows(str(path), 4, 5, 2, lens="none")[0].get("loss_mask") is None
    with pytest.raises(ValueError, match="only 5 rows"):
        load_token_rows(str(path), 6, 5, 2)


def test_text_only_routes_a_multimodal_model_as_a_language_model(monkeypatch):
    import auto_round.utils.model as M
    from auto_round.compressors.builder import _build_model_type_ctor_kwargs

    monkeypatch.setattr(M, "detect_model_type", lambda model: "mllm")
    mllm = {"processor": object(), "template": None}
    kind, kwargs = _build_model_type_ctor_kwargs("m", {"dataset": "d"}, mllm, {}, text_only=True)
    assert kind == "llm" and "processor" not in kwargs
    kind, kwargs = _build_model_type_ctor_kwargs("m", {"dataset": "d"}, mllm, {})
    assert kind == "mllm" and "processor" in kwargs


def test_text_only_is_an_entry_route_kwarg():
    from auto_round.algorithms.config_resolver import _split_entry_kwargs

    assert _split_entry_kwargs({"text_only": True})["route"] == {"text_only": True}


def test_refine_cli_builds_the_config():
    from auto_round.algorithms.quantization.e2e_qp.cli import build_refine_parser
    from auto_round.algorithms.quantization.e2e_qp.config import E2EQPConfig

    a = build_refine_parser().parse_args(
        [
            "ck",
            "--teacher_model",
            "t",
            "--dataset",
            "d.npy",
            "--output_dir",
            "o",
            "--lr",
            "1.5e-4",
            "--ckpt_layers",
            "0",
            "--no-fused_norm",
            "--teacher",
            "online",
        ]
    )
    assert (a.model, a.lr, a.ckpt_layers, a.fused_norm, a.teacher) == ("ck", 1.5e-4, 0, False, "online")
    from auto_round.algorithms.quantization.e2e_qp.config import resolve_defaults

    d = resolve_defaults(E2EQPConfig(teacher_model="t", dataset="d.npy"), "dense")
    # the dense trainer's defaults (lr omitted: auto with the log scale)
    assert (
        d.nsamples,
        d.val_samples,
        d.epochs,
        d.accum,
        d.lr,
        d.mode,
        d.min_lr_factor,
        d.clip_grad,
        d.kl_chunk,
        d.teacher,
        d.ckpt_layers,
        d.select,
        d.seed,
    ) == (128, 16, 4, 8, "auto", "log", 20.0, 1.0, 256, "ram", "all", None, 42)
    assert (d.loss_positions, d.val_every, d.log_every) == ("all", 0, 100)
    # the Qwen4-Exp trainer's defaults; a given value stays
    q = resolve_defaults(E2EQPConfig(teacher_model="t", dataset="d.npz", epochs=2), "qwen4_exp")
    assert (q.val_samples, q.epochs, q.accum, q.loss_positions, q.val_every, q.log_every) == (
        30,
        2,
        9,
        "response",
        24,
        10,
    )
    c = build_refine_parser().parse_args(
        ["ck", "--teacher_model", "t", "--dataset", "d.npz", "--val_from_rows", "--teacher_chunk_gib", "18"]
    )
    assert (c.val_from_rows, c.teacher_chunk_gib, c.epochs, c.accum) == (True, 18.0, None, None)
    assert E2EQPConfig(teacher_model="t", dataset="d", mode="abs").lr is None
    assert E2EQPConfig(teacher_model="t", dataset="d", lr="2e-3").lr == 2e-3
    for bad in ({"teacher": "disk"}, {"mode": "exp"}, {"select": "first"}, {"ckpt_layers": -1}):
        with pytest.raises(ValueError):
            E2EQPConfig(teacher_model="t", dataset="d", **bad)


def test_refine_resolves_the_directory_quantize_wrote(tmp_path):
    from auto_round.algorithms.quantization.e2e_qp.refine import resolve_checkpoint

    sub = tmp_path / "Model-w4g128"
    sub.mkdir()
    (sub / "config.json").write_text("{}")
    assert resolve_checkpoint(str(tmp_path)) == str(sub) and resolve_checkpoint(str(sub)) == str(sub)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "config.json").write_text("{}")
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(str(tmp_path))


def _tiny_ct(path, sym=True, bits=4, gs=8):
    """A pack-quantized checkpoint of one 16x16 linear (16 rows: compressed-tensors 0.20 cannot unpack a zero point packed into one word), its dequantized weight, and a plain tensor."""
    from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
    from safetensors.torch import save_file

    torch.manual_seed(0)
    # compressed-tensors stores the integers and the zero point signed, in [-2^(bits-1), 2^(bits-1))
    half = 2 ** (bits - 1)
    q = torch.randint(-half, half, (16, 16))
    scale = torch.rand(16, 16 // gs).to(torch.bfloat16) + 0.1
    zp = torch.randint(-half, half, (16, 16 // gs)) if not sym else None
    tensors = {
        "lin.weight_packed": pack_to_int32(q.to(torch.int8), bits),
        "lin.weight_scale": scale,
        "lin.weight_shape": torch.tensor([16, 16]),
        "norm.weight": torch.full((16,), 2.0),
    }
    if zp is not None:
        tensors["lin.weight_zero_point"] = pack_to_int32(
            zp.to(torch.int8).contiguous(), bits, packed_dim=0
        ).contiguous()
    os.makedirs(path, exist_ok=True)
    save_file(tensors, os.path.join(path, "model.safetensors"))
    group = {"targets": ["lin"], "weights": {"num_bits": bits, "group_size": gs, "symmetric": sym}}
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump({"quantization_config": {"config_groups": {"group_0": group}}}, f)
    qf = q.float() - (zp.float().repeat_interleave(gs, 1) if zp is not None else 0)
    return (qf * scale.float().repeat_interleave(gs, 1)).to(torch.bfloat16)


@pytest.mark.parametrize("sym", [True, False])
def test_kld_eval_writes_the_checkpoint_over_the_model(tmp_path, sym):
    pytest.importorskip("compressed_tensors")
    from auto_round.eval.kld import apply_checkpoint

    want = _tiny_ct(str(tmp_path), sym=sym)
    model = torch.nn.Module()
    model.lin = torch.nn.Linear(16, 16, bias=False).to(torch.bfloat16)
    model.norm = torch.nn.Module()
    model.norm.weight = torch.nn.Parameter(torch.ones(16, dtype=torch.bfloat16))
    info = apply_checkpoint(model, str(tmp_path))
    assert info["quantized_linears"] == 1 and info["copied_tensors"] == 1
    assert torch.equal(model.lin.weight.data, want) and torch.equal(
        model.norm.weight.data, torch.full((16,), 2.0).bfloat16()
    )


def test_kld_datasets_and_sequences(tmp_path):
    from auto_round.eval.kld import load_sequences, parse_datasets

    assert parse_datasets(["val=/a/eval-val.npy", "/b/x.npy"]) == {"val": "/a/eval-val.npy", "x": "/b/x.npy"}
    with pytest.raises(ValueError):
        parse_datasets(["a=1.npy", "a=2.npy"])
    ids = np.arange(12).reshape(2, 6)
    np.save(tmp_path / "e.npy", ids)
    plain = load_sequences(str(tmp_path / "e.npy"))
    assert [len(s["ids"]) for s in plain] == [6, 6] and plain[0]["score_from"] == 0
    np.save(tmp_path / "e_len.npy", np.array([3, 5]))
    assert [len(s["ids"]) for s in load_sequences(str(tmp_path / "e.npy"))] == [3, 5]
    (tmp_path / "e_meta.json").write_text(
        json.dumps(
            [
                {"id": "a", "group": "ja", "len": 4, "prompt_len": 2},
                {"id": "b", "group": "en", "len": 6, "prompt_len": 3},
            ]
        )
    )
    meta = load_sequences(str(tmp_path / "e.npy"), limit=1)
    assert len(meta) == 1 and meta[0]["seq_id"] == "a" and meta[0]["domain"] == "ja" and meta[0]["score_from"] == 1


def test_kld_accumulator_token_row_and_group_means():
    from auto_round.eval.kld import KLDAccumulator

    acc = KLDAccumulator()
    f64 = lambda *v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
    acc.add_sequence("a", "ja", f64(0.1, 0.3), torch.tensor([True, False]), f64(1.0, 1.0), f64(0.5, 0.5))
    acc.add_sequence("b", "en", f64(0.5), torch.tensor([True]), f64(2.0), f64(1.0))
    acc.add_sequence("c", "en", f64(0.1), torch.tensor([True]), f64(2.0), f64(1.0))
    s = acc.summary()
    assert s["n_rows"] == 3 and s["n_tokens"] == 4 and abs(s["token_mean"] - 1.0 / 4) < 1e-12
    assert abs(s["row_mean"] - (0.2 + 0.5 + 0.1) / 3) < 1e-12 and abs(s["top1_agreement"] - 3 / 4) < 1e-12
    assert abs(s["group_equal_mean"] - (0.2 + 0.3) / 2) < 1e-12  # ja 0.2, en (0.5 + 0.1) / 2: groups at equal weight
    assert s["by_group"]["en"]["rows"] == 2 and abs(s["by_group"]["ja"]["token_mean"] - 0.2) < 1e-12
    assert [r["id"] for r in s["per_row"]] == ["a", "b", "c"] and s["per_row"][0]["positions"] == 2
    rows = KLDAccumulator()  # a scorer that reduces each row itself (Qwen4)
    rows.add_row("x", "code", 3, 0.2)
    rows.add_row("y", "ja", 1, 0.6)
    r = rows.summary()
    assert (
        abs(r["token_mean"] - 1.2 / 4) < 1e-12
        and abs(r["group_equal_mean"] - 0.4) < 1e-12
        and "top1_agreement" not in r
    )


def test_kld_npz_rows_and_device_map(tmp_path):
    from auto_round.eval.kld import load_sequences, parse_device_map

    ids = np.arange(20, dtype=np.int32).reshape(2, 10)
    np.savez(
        tmp_path / "r.npz",
        input_ids=ids,
        lengths=np.array([6, 9], np.int32),
        prompt_lens=np.array([2, 4], np.int32),
        ids=np.array(["ja-1", "code-2"]),
        groups=np.array(["ja", "code"]),
    )
    s = load_sequences(str(tmp_path / "r.npz"))
    assert [len(x["ids"]) for x in s] == [6, 9] and [x["score_from"] for x in s] == [1, 3]
    assert s[1]["seq_id"] == "code-2" and s[1]["domain"] == "code" and s[1]["ids"].dtype == torch.int64
    assert parse_device_map("0") == "0" and parse_device_map('{"model.layers.0": 1}') == {"model.layers.0": 1}
    (tmp_path / "m.json").write_text('{"lm_head": 2}')
    assert parse_device_map(str(tmp_path / "m.json")) == {"lm_head": 2}


def test_kld_reference_states_kept_and_refused(tmp_path):
    from auto_round.eval.kld import read_states, write_states

    states = [torch.randn(3, 8).bfloat16(), torch.randn(0, 8).bfloat16(), torch.randn(5, 8).bfloat16()]
    meta = {"format": "bf16-scored-states", "positions": [3, 0, 5], "hidden": 8, "dataset_sha256": {"a.npy": "x"}}
    d = str(tmp_path / "cache" / "val")
    assert read_states(d, meta) is None
    write_states(d, meta, states)
    back = read_states(d, meta)
    assert all(torch.equal(a, b) for a, b in zip(states, back))
    with pytest.raises(ValueError, match="something else"):
        read_states(d, {**meta, "dataset_sha256": {"a.npy": "y"}})
    (tmp_path / "cache" / "junk").mkdir()
    (tmp_path / "cache" / "junk" / "x").write_text("1")
    with pytest.raises(ValueError, match="no meta.json"):
        read_states(str(tmp_path / "cache" / "junk"), meta)


def test_kld_projection_is_fp32():
    from auto_round.eval.kld import project

    h, w = torch.randn(4, 16).bfloat16(), torch.randn(32, 16).bfloat16()
    want = h.float() @ w.float().t()
    assert project(h, w).dtype == torch.float32 and torch.allclose(project(h, w), want, atol=1e-5)
    assert torch.equal(project(h, w, logits_dtype="bf16"), torch.nn.functional.linear(h, w).float())


def test_kld_eval_refuses_a_linear_the_model_lacks(tmp_path):
    pytest.importorskip("compressed_tensors")
    from auto_round.eval.kld import apply_checkpoint

    _tiny_ct(str(tmp_path), sym=True)
    model = torch.nn.Module()
    model.other = torch.nn.Linear(16, 16, bias=False).to(torch.bfloat16)
    with pytest.raises(ValueError, match="no parameter in the model"):
        apply_checkpoint(model, str(tmp_path))


def test_refine_writes_scales_and_its_result(tmp_path):
    pytest.importorskip("compressed_tensors")
    from safetensors import safe_open

    from auto_round.algorithms.quantization.e2e_qp.dense import RESULT_NAME, save_ct

    src = tmp_path / "parent"
    _tiny_ct(str(src))
    (src / RESULT_NAME).write_text("{}")
    (src / "tokenizer.json").write_text("{}")
    new = torch.full((16, 2), 0.5)
    save_ct(str(src), str(tmp_path / "out"), {"lin": new}, result={"steps": 4})
    out = tmp_path / "out"
    assert sorted(os.listdir(out)) == ["config.json", "e2e_qp_result.json", "model.safetensors", "tokenizer.json"]
    with open(out / RESULT_NAME) as fh:
        assert json.load(fh) == {"steps": 4, "replaced_scales": 1}
    with safe_open(str(out / "model.safetensors"), "pt") as f, safe_open(str(src / "model.safetensors"), "pt") as g:
        assert torch.equal(f.get_tensor("lin.weight_scale"), new.to(torch.bfloat16))
        for key in ("lin.weight_packed", "lin.weight_shape", "norm.weight"):
            assert torch.equal(f.get_tensor(key), g.get_tensor(key))
    with pytest.raises(FileExistsError):
        save_ct(str(src), str(out), {"lin": new})
