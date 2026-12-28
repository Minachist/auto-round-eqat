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
"""block_ap/allocate.py: the bit widths of the linears from the error that short uniform runs leave."""

import itertools
import json
import os
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from auto_round.algorithms.quantization.block_ap import allocate as A

H, V = 16, 40


def test_fused_projections_share_a_unit():
    names = [f"m.layers.0.self_attn.{x}_proj" for x in "kqov"]
    names += [f"m.layers.0.mlp.{x}_proj" for x in ("up", "down", "gate")]
    names += [f"m.layers.1.linear_attn.{x}" for x in ("in_proj_qkv", "out_proj", "in_proj_z")]
    units = [sorted(names[i].rpartition(".")[2] for i in u) for u in A.fused_units(names)]
    assert units == [
        ["k_proj", "q_proj", "v_proj"],
        ["o_proj"],
        ["gate_proj", "up_proj"],
        ["down_proj"],
        ["in_proj_qkv", "in_proj_z"],
        ["out_proj"],
    ]
    # the same names in another module are another unit
    assert len(A.fused_units(["a.q_proj", "b.q_proj", "a.k_proj"])) == 2


def test_stored_bits():
    assert A.stored_bits((8, 256), 4, 128, True) == 8 * (256 * 4 + 2 * 16)
    assert A.stored_bits((8, 200), 3, 128, False) == 8 * (200 * 3 + 2 * 19)


def test_cheapest_is_the_best_of_all_choices():
    rng = np.random.default_rng(0)
    for _ in range(100):
        units, options = int(rng.integers(1, 6)), int(rng.integers(2, 5))
        cost = rng.random((units, options))
        size = np.sort(rng.integers(1, 30, (units, options)), axis=1) * 8
        budget = int(rng.integers(size.min(1).sum(), size.max(1).sum() + 1))
        rows = np.arange(units)
        every = [np.array(c) for c in itertools.product(range(options), repeat=units)]
        least = min(cost[rows, c].sum() for c in every if size[rows, c].sum() <= budget)
        found = A.cheapest(cost, size, budget)
        assert size[rows, found].sum() <= budget
        assert cost[rows, found].sum() == pytest.approx(least)
    with pytest.raises(ValueError):
        A.cheapest(np.ones((2, 2)), np.full((2, 2), 8), 15)


def test_moved_keeps_the_best_swaps():
    # equal units: option 0 is narrower and option 2 wider than the uniform one. Two swaps save a lot, the others little
    units = 20
    damage = np.tile([[1.1, 1.0, 0.95]], (units, 1))
    damage[[3, 7], 2] = 0.2
    size, weights = np.tile([[3, 4, 5]], (units, 1)) * 100, np.full(units, 100)
    choice = A.choose(damage, size, weights, 1, 0.2)
    assert set(np.flatnonzero(choice == 2)) == {3, 7} and (choice == 0).sum() == 2
    # nothing pays: everything stays, however much may move
    assert (A.choose(np.tile([[2.0, 1.0, 0.9]], (units, 1)), size, weights, 1, 1.0) == 1).all()
    # without a limit it is the best total at that size
    rng = np.random.default_rng(1)
    damage = np.sort(rng.random((units, 3)), axis=1)[:, ::-1].copy()
    free = A.choose(damage, size, weights, 1, 1.0)
    rows, budget = np.arange(units), units * 400
    assert damage[rows, free].sum() == pytest.approx(damage[rows, A.cheapest(damage, size, budget)].sum())
    moved = [(A.choose(damage, size, weights, 1, m) != 1).mean() for m in (0.1, 0.3, 1.0)]
    assert moved == sorted(moved) and moved[0] <= 0.2


class _Text(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(V, H)
        self.layers = nn.ModuleList([nn.ModuleDict({"a": nn.Linear(H, H), "b": nn.Linear(H, H)}) for _ in range(2)])

    def forward(self, input_ids=None, inputs_embeds=None, use_cache=False):
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        for layer in self.layers:
            x = x + layer["b"](torch.tanh(layer["a"](x)))
        return type("Out", (), {"last_hidden_state": x})()


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model, self.lm_head = _Text(), nn.Linear(H, V, bias=False)

    def get_output_embeddings(self):
        return self.lm_head


class _Shifted:
    """A "checkpoint" whose weights are the model's plus a small error."""

    def __init__(self, model, names, size, seed):
        generator = torch.Generator().manual_seed(seed)
        self.names = names
        self.weights = {}
        for name in names:
            w = model.get_submodule(name).weight.detach()
            self.weights[name] = w + size * torch.randn(w.shape, generator=generator)

    def weight(self, name, _device):
        return self.weights[name]


def test_scores_predict_the_kl_of_small_errors():
    torch.manual_seed(0)
    model = _Model()
    names = [f"model.layers.{i}.{x}" for i in range(2) for x in "ab"]
    checkpoints = [_Shifted(model, names, size, seed) for size, seed in ((0.02, 1), (0.01, 2))]
    ids = torch.randint(0, V, (12,))
    seqs = [{"ids": ids, "score_from": 3, "index": i} for i in range(1500)]  # one row, many draws of the labels
    scores, tokens = A.row_scores(model, checkpoints, seqs)
    assert scores.shape == (1500, 2, 4) and (tokens == 8).all()

    def logp():
        with torch.no_grad():
            return model.lm_head(model.model(ids[None]).last_hidden_state)[0, 3:11].log_softmax(-1)

    reference = logp()
    for k, checkpoint in enumerate(checkpoints):
        for i, name in enumerate(names):
            weight = model.get_submodule(name).weight
            kept = weight.detach().clone()
            weight.data.copy_(checkpoint.weights[name])
            kl = float((reference.exp() * (reference - logp())).sum())
            weight.data.copy_(kept)
            assert 0.5 * (scores[:, k, i] ** 2).mean() == pytest.approx(kl, rel=0.2)


def test_a_row_without_measured_positions_counts_nothing():
    model = _Model()
    names = ["model.layers.0.a"]
    seqs = [{"ids": torch.tensor([1, 2, 3]), "score_from": 2, "index": 0}]
    scores, tokens = A.row_scores(model, [_Shifted(model, names, 0.1, 0)], seqs)
    assert (scores == 0).all() and tokens.tolist() == [0]


def test_layer_config_of_the_scores():
    names = [f"model.layers.{i}.mlp.{x}_proj" for i in range(10) for x in ("down", "gate", "up")]
    shapes, formats = [(8, 128)] * len(names), [(3, 128, True), (4, 128, True), (5, 128, True)]
    scores = np.ones((2, 3, len(names))) * np.array([1.05, 1.0, 0.99])[None, :, None]
    scores[:, 2, names.index("model.layers.4.mlp.down_proj")] = 0.1
    config = A.allocate(names, shapes, formats, scores, 4, 0.07, log=lambda _text: None)
    assert list(config) == names and all(set(c) == {"bits", "group_size", "sym"} for c in config.values())
    bits = {n: c["bits"] for n, c in config.items()}
    assert bits["model.layers.4.mlp.down_proj"] == 5
    assert sum(b == 3 for b in bits.values()) == 1 and sum(b == 5 for b in bits.values()) == 1
    assert all(bits[f"model.layers.{i}.mlp.gate_proj"] == bits[f"model.layers.{i}.mlp.up_proj"] for i in range(10))


def _write_checkpoint(path, weights: dict, formats: dict, sym=True):
    """A pack-quantized checkpoint of random integers; returns the weights it stands for."""
    from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
    from safetensors.torch import save_file

    tensors, meant, groups = {}, {}, {}
    generator = torch.Generator().manual_seed(0)
    for name, shape in weights.items():
        bits, group_size = formats[name]
        low = -(2 ** (bits - 1))
        q = torch.randint(low, -low, shape, generator=generator, dtype=torch.int8)
        scale = torch.rand(shape[0], shape[1] // group_size, generator=generator).to(torch.bfloat16)
        tensors[f"{name}.weight_packed"] = pack_to_int32(q, bits)
        tensors[f"{name}.weight_scale"] = scale
        tensors[f"{name}.weight_shape"] = torch.tensor(shape)
        meant[name] = (q.float() * scale.float().repeat_interleave(group_size, 1)).to(torch.bfloat16)
        args = {"num_bits": bits, "group_size": group_size, "symmetric": sym}
        groups.setdefault((bits, group_size), {"targets": [], "weights": args})["targets"].append(name)
    path.mkdir()
    save_file(tensors, str(path / "model.safetensors"))
    config = {"config_groups": {f"group_{i}": g for i, g in enumerate(groups.values())}}
    (path / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "quantization_config": config}))
    return meant


def test_checkpoint_weights_and_formats(tmp_path):
    shapes = {"model.layers.0.a": (4, 64), "model.layers.1.a": (6, 32)}
    meant = _write_checkpoint(tmp_path / "w3", shapes, dict.fromkeys(shapes, (3, 32)))
    checkpoint = A._Checkpoint(str(tmp_path / "w3"))
    assert checkpoint.names == list(shapes) and checkpoint.format == (3, 32, True)
    for name, weight in meant.items():
        assert torch.equal(checkpoint.weight(name, "cpu"), weight)
    _write_checkpoint(tmp_path / "mixed", shapes, dict(zip(shapes, ((3, 32), (4, 32)))))
    with pytest.raises(ValueError, match="uniform"):
        A._Checkpoint(str(tmp_path / "mixed"))


def test_command_refuses(tmp_path):
    shapes = {"model.layers.0.a": (4, 64)}
    for bits in (3, 4):
        _write_checkpoint(tmp_path / f"w{bits}", shapes, dict.fromkeys(shapes, (bits, 32)))
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    args = ["--ref_model", str(reference), "--dataset", "rows.npy", "--output", str(tmp_path / "out.json"), "--bits"]
    two = [str(tmp_path / "w3"), str(tmp_path / "w4")]
    with pytest.raises(NotImplementedError):  # a mixture of experts
        A.run_allocate([*two, *args, "4"])
    (reference / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    for bad in (
        [two[0], *args, "3"],
        [*two, *args, "5"],
        [two[0], two[0], *args, "3"],
        [*two, *args, "4", "--moved", "0"],
    ):
        with pytest.raises(SystemExit):
            A.run_allocate(bad)
    assert not (tmp_path / "out.json").exists()


def test_kept_scores_are_used_for_the_same_inputs_only(tmp_path):
    names = [f"model.layers.{i}.mlp.down_proj" for i in range(8)]
    shapes = dict.fromkeys(names, (4, 64))
    for bits in (3, 4, 5):
        _write_checkpoint(tmp_path / f"w{bits}", shapes, dict.fromkeys(names, (bits, 32)))
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    paths = [str(tmp_path / f"w{b}") for b in (3, 4, 5)]
    argv = [*paths, "--ref_model", str(reference), "--dataset", "rows.npy", "--output", str(tmp_path / "out.json")]
    argv += ["--bits", "4", "--moved", "0.25", "--nsamples", "2", "--scores", str(tmp_path / "scores.npz")]
    scores = np.ones((2, 3, 8)) * np.array([1.05, 1.0, 0.9])[None, :, None]
    scores[:, 2, 5] = 0.1
    np.savez(
        tmp_path / "scores.npz",
        source=A._source(A.build_allocate_parser().parse_args(argv), paths),
        scores=scores,
        tokens=np.array([5, 5]),
        names=np.array(names),
        shapes=np.array([(4, 64)] * 8),
        formats=np.array([(3, 32, 1), (4, 32, 1), (5, 32, 1)]),
    )
    config = A.run_allocate(argv)
    assert config[names[5]]["bits"] == 5 and json.loads((tmp_path / "out.json").read_text()) == config
    with pytest.raises(SystemExit, match="other inputs"):
        A.run_allocate([*argv, "--seed", "2"])


def _fake_runs(monkeypatch, fail=()):
    """subprocess.run that records the runs and leaves a checkpoint of the asked width."""
    ran = []

    def run(command, env, check):
        ran.append((command[2:], env))
        option = {k: v for k, v in itertools.pairwise(command) if k.startswith("--")}
        bits = int(option["--bits"])
        if bits in fail:
            os.makedirs(option["--output_dir"])
            return types.SimpleNamespace(returncode=1)
        shapes = {"model.layers.0.a": (4, 64)}
        _write_checkpoint(Path(option["--output_dir"]), shapes, dict.fromkeys(shapes, (bits, 32)))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(A.subprocess, "run", run)
    return ran


def _runs_args(tmp_path, *extra):
    argv = [
        "bf16",
        "--bits",
        "4",
        "--dataset",
        "rows.npy",
        "--output",
        "out.json",
        "--runs_dir",
        str(tmp_path / "runs"),
    ]
    return A.build_allocate_parser().parse_args([*argv, *extra])


def test_short_runs(tmp_path, monkeypatch):
    ran = _fake_runs(monkeypatch)
    user = ["--dataset", "calib.npy", "--nsamples", "8192", "--bap_epochs", "3", "--group_size", "32"]
    paths = A.short_runs(_runs_args(tmp_path), user, [3, 4, 5])
    assert paths == [str(tmp_path / "runs" / f"w{b}") for b in (3, 4, 5)] and len(ran) == 3
    from auto_round.cli.parser import build_quantize_parser

    for (command, _env), bits, path in zip(ran, (3, 4, 5), paths):
        assert command[:3] == ["auto_round", "quantize", "bf16"]
        a = build_quantize_parser().parse_known_args(command[2:])[0]
        assert (a.nsamples, a.bits, a.group_size, a.output_dir) == (512, bits, 32, path)
        assert a.dataset == "calib.npy" and command[-1] == path
        assert command[::-1][command[::-1].index("--bap_epochs") - 1] == "2"
    # finished runs of the same arguments are kept, others are refused
    assert A.short_runs(_runs_args(tmp_path), user, [3, 4, 5]) == paths and len(ran) == 3
    assert len(A.short_runs(_runs_args(tmp_path), user, [3, 4, 5, 6])) == 4 and len(ran) == 4
    with pytest.raises(SystemExit, match="other arguments"):
        A.short_runs(_runs_args(tmp_path, "--run_nsamples", "256"), user, [3, 4, 5])
    assert len(ran) == 4


def test_a_failed_run_stops_and_is_not_taken_later(tmp_path, monkeypatch):
    ran = _fake_runs(monkeypatch, fail=(4,))
    with pytest.raises(SystemExit, match="failed"):
        A.short_runs(_runs_args(tmp_path), [], [3, 4, 5])
    assert len(ran) == 2
    with pytest.raises(SystemExit, match="unfinished"):
        A.short_runs(_runs_args(tmp_path), [], [3, 4, 5])


def test_the_runs_of_torchrun_have_their_own_rendezvous(tmp_path, monkeypatch):
    ran = _fake_runs(monkeypatch)
    for key, value in {"WORLD_SIZE": "2", "RANK": "0", "LOCAL_RANK": "0", "MASTER_PORT": "29500"}.items():
        monkeypatch.setenv(key, value)
    A.short_runs(_runs_args(tmp_path), [], [3, 4])
    assert [env["MASTER_PORT"] for _c, env in ran] == ["29501", "29502"]
    assert all(env["TORCHELASTIC_USE_AGENT_STORE"] == "False" for _c, env in ran)


def test_the_forms_of_the_command_are_not_mixed(tmp_path):
    common = ["--bits", "4", "--dataset", "rows.npy", "--output", str(tmp_path / "out.json")]
    runs = ["--runs_dir", str(tmp_path / "runs")]
    for bad in (
        ["bf16", *common],
        ["w3", "w4", *common],
        ["w3", "w4", "--ref_model", "bf16", *common, "--", "--nsamples", "8"],
        ["bf16", "--ref_model", "bf16", *common, *runs],
        ["bf16", "bf16", *common, *runs],
        ["bf16", *common, *runs, "--widths", "5,6"],
        ["bf16", *common, *runs, "--", "--bits", "3"],
        ["bf16", *common, *runs, "--", "--output_dir=x"],
    ):
        with pytest.raises(SystemExit):
            A.run_allocate(bad)
    assert not (tmp_path / "runs").exists()


def test_overview_and_help_know_the_command(capsys):
    from auto_round.cli import main

    assert main._normalize_cli_invocation(["allocate", "a", "b"]) == ("allocate", ["a", "b"])
    main._print_help("allocate")
    assert "--moved" in capsys.readouterr().out
    assert "allocate" in main._OVERVIEW_DESCRIPTION


def test_quantize_reads_a_layer_config_file(tmp_path, monkeypatch):
    from auto_round.cli import main

    class Stop(Exception):
        pass

    seen = []

    def parse(text):
        seen.append(text)
        raise Stop

    monkeypatch.setattr("auto_round.utils.parse_layer_config_arg", parse)
    config = '{"model.layers.0.a": {"bits": 3}}'
    (tmp_path / "layers.json").write_text(config)
    for given in (str(tmp_path / "layers.json"), config):
        with pytest.raises(Stop):
            main.start(argv=["model", "--layer_config", given])
    assert seen == [config, config]
