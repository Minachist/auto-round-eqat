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
"""auto_round rotate: the rotated model computes the same function, its MTP too, and refine / eval read it right."""

import json
import os

import numpy as np
import pytest
import torch

pytest.importorskip("transformers.models.qwen3_5")

from auto_round.algorithms.transforms.residual_rotation import keep as K
from auto_round.algorithms.transforms.residual_rotation import rotation as X
from auto_round.algorithms.transforms.residual_rotation.cli import build_rotate_parser, run_rotate

STRONG = 5
WIDTH = 48


def _config():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    c = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=WIDTH,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=12,
        linear_value_head_dim=12,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        tie_word_embeddings=True,
    )
    c._attn_implementation = "eager"
    return c


def _model():
    """fp32, gains of many sizes, and one coordinate that holds most of the energy behind small gains."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(0)
    m = Qwen3_5ForCausalLM(_config()).float().eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.ndim == 1 and p.numel() == WIDTH:
                p.copy_(0.4 * torch.rand(WIDTH) - 0.1)
                p[STRONG] = -0.9
        m.model.embed_tokens.weight[:, STRONG] = 2.0
    return m


def _logits(tensors, ids):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    c = _config()
    c.tie_word_embeddings = "lm_head.weight" not in tensors
    m = Qwen3_5ForCausalLM(c).float().eval()
    missing, unexpected = m.load_state_dict(
        {k: v for k, v in tensors.items() if not k.startswith("mtp.")}, strict=False
    )
    assert not unexpected and set(missing) <= {"lm_head.weight"}
    with torch.no_grad():
        out = m.model(input_ids=ids, use_cache=False).last_hidden_state
        return out, out @ (m.lm_head.weight if "lm_head.weight" in tensors else m.model.embed_tokens.weight).T


def _tensors(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items() if k != "lm_head.weight"}


@pytest.mark.parametrize("keep", [[STRONG], [], [STRONG, 0, 17]])
def test_the_rotated_model_computes_the_same(keep):
    T = _tensors(_model())
    ids = torch.randint(0, 128, (2, 20), generator=torch.Generator().manual_seed(1))
    before = {k: v.clone() for k, v in T.items()}
    _, want = _logits(before, ids)
    rot = X.ResidualRotation(T, keep, "cpu")
    R = rot.full(rot.learn(steps=5, log=lambda s: None))
    assert (R.T @ R - torch.eye(WIDTH)).abs().max() < 1e-5
    out = rot.apply(R)
    _, got = _logits(out, ids)
    # without kept coordinates the head holds the gains over their median: the same logits either way
    assert (got - want).abs().max() < 1e-3 * want.abs().max()
    for k, v in out.items():
        if k.endswith("layernorm.weight") or k == "model.norm.weight":
            assert torch.equal(v[keep], before[k][keep])
            rest = [i for i in range(WIDTH) if i not in keep]
            assert v[rest].unique().numel() == 1
    assert "lm_head.weight" in out


def test_the_descent_lowers_its_objective_and_low_gpu_mem_is_the_same():
    lines, R = [], []
    for low in (False, True):
        rot = X.ResidualRotation({k: v.bfloat16() for k, v in _tensors(_model()).items()}, [STRONG], "cpu")
        R.append(rot.learn(steps=26, low_gpu_mem=low, log=lines.append))
    first, last = (float(s.split("4th powers ")[1].split()[0]) for s in (lines[0], lines[1]))
    assert last < 0.95 * first
    assert (R[0] - R[1]).abs().max() < 0.05


def _mtp_tensors():
    T, g = {}, torch.Generator().manual_seed(3)
    src = {k: v for k, v in _model().state_dict().items() if k.startswith("model.layers.3.")}
    for k, v in src.items():
        T["mtp.layers.0." + k[len("model.layers.3.") :]] = v.clone()
    T["mtp.fc.weight"] = torch.randn(WIDTH, 2 * WIDTH, generator=g) * 0.1
    for n in ("mtp.norm", "mtp.pre_fc_norm_hidden", "mtp.pre_fc_norm_embedding"):
        T[n + ".weight"] = 0.3 * torch.rand(WIDTH, generator=g)
    return T


def _mtp_logits(T, ids):
    """The MTP forward of vLLM (qwen3_5_mtp.py): the embedding of the next token and the state behind the final norm."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    hidden, _ = _logits(T, ids)
    embed = T["model.embed_tokens.weight"]
    head = T.get("lm_head.weight", embed)

    def norm(name, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + _config().rms_norm_eps) * (1 + T[name])

    layer = M.Qwen3_5DecoderLayer(_config(), 3).float().eval()
    layer.load_state_dict({k[len("mtp.layers.0.") :]: v for k, v in T.items() if k.startswith("mtp.layers.0.")})
    x = torch.cat(
        [
            norm("mtp.pre_fc_norm_embedding.weight", embed[ids[:, 1:]]),
            norm("mtp.pre_fc_norm_hidden.weight", hidden[:, :-1]),
        ],
        -1,
    )
    x = x @ T["mtp.fc.weight"].T
    pos = torch.arange(x.shape[1]).view(1, 1, -1).expand(3, x.shape[0], -1)
    with torch.no_grad():
        x = layer(x, position_embeddings=M.Qwen3_5TextRotaryEmbedding(config=_config())(x, pos), attention_mask=None)
        return norm("mtp.norm.weight", x) @ head.T


def test_the_mtp_is_exact_where_the_two_final_norms_agree():
    T = {**_tensors(_model()), **_mtp_tensors()}
    # one gain for all rotated coordinates of the final norm, and mtp.norm the same up to a scalar: nothing is approximated
    T["model.norm.weight"] = torch.full((WIDTH,), 0.25)
    T["mtp.norm.weight"] = torch.full((WIDTH,), 0.25)
    ids = torch.randint(0, 128, (2, 20), generator=torch.Generator().manual_seed(2))
    want = _mtp_logits(T, ids)
    rot = X.ResidualRotation(T, [STRONG], "cpu")
    names = set(T) | {"lm_head.weight"}
    out = rot.apply(rot.full(rot.learn(steps=3, log=lambda s: None)))
    assert set(out) == names
    got = _mtp_logits(out, ids)
    assert (got - want).abs().max() < 1e-3 * want.abs().max()


def _write(path, tensors):
    from safetensors.torch import save_file

    c = _config().to_dict()
    os.makedirs(path)
    config = {"model_type": "qwen3_5", "tie_word_embeddings": True, "text_config": c}
    config["architectures"] = ["Qwen3_5ForConditionalGeneration"]
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)
    named = {
        k.replace("model.", "model.language_model.", 1) if k.startswith("model.") else k: v for k, v in tensors.items()
    }
    save_file({k: v.bfloat16().contiguous() for k, v in named.items()}, os.path.join(path, "model.safetensors"))


@pytest.mark.parametrize("keep", ["1", "auto"])
def test_rotate_writes_a_model(tmp_path, monkeypatch, capsys, keep):
    _write(str(tmp_path / "m"), {**_tensors(_model()), **_mtp_tensors()})
    np.save(tmp_path / "rows.npy", np.random.default_rng(0).integers(0, 128, (17, 512)).astype(np.int32))
    monkeypatch.setattr(X, "SHARD_BYTES", 60000)
    out = str(tmp_path / "r")
    argv = [str(tmp_path / "m"), "--dataset", str(tmp_path / "rows.npy"), "--output_dir", out, "--device", "cpu"]
    run_rotate([*argv, "--keep", keep, "--steps", "2", "--group_size", "8"])
    with open(os.path.join(out, "config.json")) as f:
        config = json.load(f)
    kept = config["residual_rotation"]["keep"]
    assert STRONG in kept and (keep == "auto" or kept == [STRONG])
    assert not config["tie_word_embeddings"] and not config["text_config"]["tie_word_embeddings"]
    with open(os.path.join(out, "model.safetensors.index.json")) as f:
        where = json.load(f)["weight_map"]
    T = X.load_tensors(out)
    assert set(where) == set(T) and len(set(where.values())) > 1
    assert ("<- taken" in capsys.readouterr().out) == (keep == "auto")
    with pytest.raises(SystemExit):  # never over a directory that exists
        run_rotate(argv)
    with pytest.raises(SystemExit):  # nor twice
        run_rotate(
            [out, "--dataset", str(tmp_path / "rows.npy"), "--output_dir", str(tmp_path / "rr"), "--device", "cpu"]
        )


def test_the_strongest_coordinate_comes_first():
    T = _tensors(_model())
    rows = [torch.randint(0, 128, (64,)) for _ in range(2)]
    share, saved = K.residual_energy(K.Layers(T, "model.", _config(), rows, torch.device("cpu")), [1])
    assert int(share.argmax()) == STRONG and abs(float(share.sum()) - 1) < 1e-4
    assert list(saved) == [1] and saved[1][0].shape == (1, 64, WIDTH)


def test_keep_takes_a_count_or_auto():
    p = build_rotate_parser()
    base = ["m", "--dataset", "d", "--output_dir", "o"]
    assert p.parse_args(base).keep == 1
    assert p.parse_args([*base, "--keep", "auto"]).keep == "auto"
    for bad in ("0", "-1", "x"):
        with pytest.raises(SystemExit):
            p.parse_args([*base, "--keep", bad])


def test_refine_wants_a_teacher_in_the_same_coordinates(tmp_path):
    from auto_round.algorithms.quantization.e2e_qp.config import E2EQPConfig
    from auto_round.algorithms.quantization.e2e_qp.refine import refine_and_save

    for name, ident in (("plain", None), ("a", "a1"), ("b", "b2")):
        (tmp_path / name).mkdir()
        cfg = {"model_type": "qwen3_5"}
        if ident:
            cfg["residual_rotation"] = {"id": ident, "keep": [5]}
        (tmp_path / name / "config.json").write_text(json.dumps(cfg))
    X.check_same_coordinates(str(tmp_path / "a"), str(tmp_path / "a"))
    X.check_same_coordinates(str(tmp_path / "plain"), str(tmp_path / "plain"))
    for ckpt, teacher in (("a", "plain"), ("plain", "a"), ("a", "b")):
        with pytest.raises(ValueError, match="residual rotation"):
            refine_and_save(str(tmp_path / ckpt), E2EQPConfig(teacher_model=str(tmp_path / teacher), dataset="x.npy"))


def test_eval_gives_a_tied_reference_the_head_of_the_checkpoint(tmp_path):
    pytest.importorskip("compressed_tensors")
    from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
    from safetensors.torch import save_file

    from auto_round.eval.kld import apply_checkpoint

    model = _model().bfloat16()
    assert model.lm_head.weight is model.model.embed_tokens.weight
    q = torch.randint(-8, 8, (WIDTH, 64))
    head, embed = torch.randn(128, WIDTH).bfloat16(), torch.randn(128, WIDTH).bfloat16()
    name = "model.layers.0.mlp.down_proj"
    save_file(
        {
            f"{name}.weight_packed": pack_to_int32(q.to(torch.int8), 4),
            f"{name}.weight_scale": torch.full((WIDTH, 8), 0.5).bfloat16(),
            f"{name}.weight_shape": torch.tensor([WIDTH, 64]),
            "lm_head.weight": head,
            "model.embed_tokens.weight": embed,
        },
        str(tmp_path / "model.safetensors"),
    )
    group = {"targets": [name], "weights": {"num_bits": 4, "group_size": 8, "symmetric": True}}
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"config_groups": {"group_0": group}}}))
    assert apply_checkpoint(model, str(tmp_path))["skipped_keys"] == 0
    assert torch.equal(model.lm_head.weight, head) and torch.equal(model.model.embed_tokens.weight, embed)
