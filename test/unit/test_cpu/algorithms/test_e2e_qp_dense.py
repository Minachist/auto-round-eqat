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
"""E2E-QP dense trainer: adapters, the package's import hygiene, the teacher cache and the pieces of the training loop
that run without a GPU."""

import json
import os
import random
import subprocess
import sys

import numpy as np
import pytest

from auto_round.algorithms.quantization.e2e_qp import adapters as A

E2E_QP = os.path.join(os.path.dirname(A.__file__))


def test_package_init_stays_light():
    # the package's __init__ (policy, record) must not import the torch modules (dense, teacher, adapters)
    with open(os.path.join(E2E_QP, "__init__.py")) as fh:
        src = fh.read()
    for mod in ("dense", "teacher", "adapters"):
        assert f"e2e_qp.{mod}" not in src and f"import {mod}" not in src
    code = (
        "import auto_round.algorithms.quantization.block_ap.e2e, auto_round.algorithms.quantization.e2e_qp.dense as d; "
        "print(d.train_scales.__name__)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600, check=False)
    assert out.returncode == 0 and "train_scales" in out.stdout, out.stderr[-2000:]


def test_adapter_matches_and_refuses(tmp_path):
    assert isinstance(
        A.resolve_adapter({"model_type": "qwen3_5", "text_config": {"hidden_size": 8}}), A.Qwen35DenseAdapter
    )
    with pytest.raises(NotImplementedError):
        A.resolve_adapter({"model_type": "qwen3_5_moe", "text_config": {"num_experts": 8}})
    with pytest.raises(NotImplementedError):
        A.resolve_adapter({"model_type": "qwen3_5", "text_config": {"num_experts": 8}})
    with pytest.raises(NotImplementedError):
        A.resolve_adapter({"model_type": "llama"})
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "tie_word_embeddings": True}))
    assert A.Qwen35DenseAdapter.tied(str(tmp_path))


def _balanced_shares_reference(rows, costs, world):
    # longest row first, each to the least loaded rank (ties: the lower row / rank), written out plainly
    loads, parts = [0] * world, [[] for _ in range(world)]
    for j in sorted(range(len(rows)), key=lambda j: (-costs[j], j)):
        r = min(range(world), key=lambda r: (loads[r], r))
        loads[r] += costs[j]
        parts[r].append(rows[j])
    return parts


def test_balanced_shares_matches_reference():
    from auto_round.algorithms.quantization.e2e_qp.dense import balanced_shares

    rng = random.Random(0)
    for _ in range(200):
        n, world = rng.randint(1, 12), rng.randint(1, 4)
        rows = rng.sample(range(10000), n)
        costs = [rng.choice([5, 7, 7, 100, 2048]) for _ in rows]
        assert balanced_shares(rows, costs, world) == _balanced_shares_reference(rows, costs, world)


def test_load_lens(tmp_path):
    from auto_round.algorithms.quantization.e2e_qp.dense import load_lens

    calib = tmp_path / "c.npy"
    np.save(calib, np.zeros((3, 4), np.int32))
    assert load_lens(str(calib), "auto") is None and load_lens(str(calib), "none") is None
    np.save(tmp_path / "c_len.npy", np.array([1, 2, 3], np.int32))
    got = load_lens(str(calib), "auto")
    assert got.dtype == np.int64 and got.tolist() == [1, 2, 3]
    with pytest.raises(SystemExit):
        load_lens(str(calib), str(tmp_path / "missing.npy"))


def test_teacher_cache_meta_schema(tmp_path):
    # the keys of meta.json are the cache format: a change would invalidate every existing cache
    from auto_round.algorithms.quantization.e2e_qp.teacher import TeacherCache

    calib = tmp_path / "c.npy"
    np.save(calib, np.zeros((4, 8), np.int32))
    model = tmp_path / "m"
    model.mkdir()
    c = TeacherCache(
        str(tmp_path / "tc"),
        str(calib),
        8,
        64,
        str(model),
        create=True,
        barrier=lambda: None,
        rows_in_use=2,
        device="cpu",
    )
    with open(tmp_path / "tc" / "meta.json") as fh:
        meta = json.load(fh)
    assert sorted(meta) == ["calib", "calib_bytes", "format", "hidden", "model", "rows", "seqlen"]
    assert meta["format"] == "int8g32" and meta["rows"] == 4 and len(c) == 2 and c.missing() == [0, 1]
    assert os.path.getsize(tmp_path / "tc" / "codes.bin") == 4 * 8 * 64
    with pytest.raises(SystemExit):
        TeacherCache(
            str(tmp_path / "tc"),
            str(calib),
            8,
            32,
            str(model),
            create=False,
            barrier=lambda: None,
            rows_in_use=2,
            device="cpu",
        )


def test_teacher_cache_refuses_a_damaged_payload(tmp_path):
    # a cache whose codes are gone is refused, never mapped anew as zeros
    from auto_round.algorithms.quantization.e2e_qp.teacher import TeacherCache

    calib = tmp_path / "c.npy"
    np.save(calib, np.zeros((4, 8), np.int32))
    model = tmp_path / "m"
    model.mkdir()
    kw = dict(barrier=lambda: None, rows_in_use=2, device="cpu")
    TeacherCache(str(tmp_path / "tc"), str(calib), 8, 64, str(model), create=True, **kw)
    os.remove(tmp_path / "tc" / "codes.bin")
    with pytest.raises(SystemExit, match="damaged"):
        TeacherCache(str(tmp_path / "tc"), str(calib), 8, 64, str(model), create=False, **kw)
    assert not os.path.exists(tmp_path / "tc" / "codes.bin")
    with open(tmp_path / "tc" / "codes.bin", "wb") as f:
        f.truncate(4 * 8 * 64)
    (tmp_path / "tc" / "done.bin").write_bytes(bytes([1, 2, 0, 0]))
    with pytest.raises(SystemExit, match="damaged"):
        TeacherCache(str(tmp_path / "tc"), str(calib), 8, 64, str(model), create=False, **kw)


def test_train_scales_refuses_before_loading():
    # requests that cannot finish stop before a model is read (not after training)
    from auto_round.algorithms.quantization.e2e_qp.config import E2EQPConfig
    from auto_round.algorithms.quantization.e2e_qp.dense import train_scales

    base = dict(teacher_model="/nonexistent", dataset="/nonexistent.npy")
    for change, out, msg in (
        ({"cache_only": True}, None, "--cache_only needs"),
        ({}, None, "output directory"),
        ({"val_samples": 0}, "/tmp/x", "--val_samples"),
    ):
        with pytest.raises(SystemExit, match=msg):
            train_scales(E2EQPConfig(**base, **change), "/nonexistent", out)


def test_log_scale_does_not_depend_on_the_device():
    # theta = log|scale| is taken in fp64 and rounded once: the student built on the CPU (build_student_fast) and the
    # one built on the GPU (build_student_from_ct) start from the same bits (fp32 log differs between the two in the
    # last bit for about 3% of the fp16 values)
    import torch

    from auto_round.algorithms.quantization.block_ap.e2e import E2EQuantLinear

    s = torch.arange(1, 0x7C00, dtype=torch.int32).to(torch.int16).view(torch.float16)  # every positive finite fp16
    s = torch.where(torch.arange(s.numel()) % 2 == 0, s, -s).view(-1, 1)  # signed, as AutoRound's symmetric scales
    codes, zoff = torch.zeros(s.shape[0], 4, dtype=torch.int32), torch.full(s.shape, 8.0)
    want = s.float().abs().double().log().float()
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        w = E2EQuantLinear(codes.to(dev), zoff.to(dev), s.to(dev), 4, 4)
        assert torch.equal(w.theta.detach().cpu(), want), dev
        assert torch.equal(w.export_scale().cpu(), s), dev


def test_module_runs_nothing_on_its_own():
    # no entry point: running the module does nothing (it once called an undefined main)
    out = subprocess.run(
        [sys.executable, "-m", "auto_round.algorithms.quantization.e2e_qp.dense"],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert out.returncode == 0, out.stderr[-2000:]
