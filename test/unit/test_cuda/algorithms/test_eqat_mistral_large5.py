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
"""Mistral 5 (`mistral_large5`) stage 2 and KL evaluation on one GPU, on a tiny random checkpoint."""

import json
from pathlib import Path
from test.mistral5_helpers import tiny_config, write_export, write_rows, write_source

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open

pytest.importorskip("fla")
pytest.importorskip("compressed_tensors")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

FINALIZE = Path(__file__).parents[4] / "examples" / "EfficientQAT" / "mistral5_w3g64_ct_finalize.json"


@pytest.fixture(scope="module")
def process_group(tmp_path_factory):
    """The experts exchange rows over the default group, which torchrun makes; here it has one member."""
    import torch.distributed as dist

    made = not dist.is_initialized()
    if made:
        init = tmp_path_factory.mktemp("group") / "init"
        dist.init_process_group("nccl", init_method=f"file://{init}", rank=0, world_size=1)
    yield
    if made:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory, process_group):
    """The original, and the same quantized export under the parameters' names and under vLLM's."""
    from auto_round.export.formats.compressed_tensors.finalize import main

    d = tmp_path_factory.mktemp("ml5")
    cfg = tiny_config()
    write_source(d / "src", cfg)
    write_export(d / "export", d / "src", cfg)
    rules = json.loads(FINALIZE.read_text())
    rules.pop("rename")
    for name, config in (("old", json.dumps(rules)), ("new", str(FINALIZE))):
        main(["--src", str(d / "export"), "--out", str(d / name), "--source", str(d / "src"), "--config", config])
    return d


def _dense_model(checkpoint, config):
    """The plain model with the checkpoint's weights, dequantized by compressed-tensors' own formula."""
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

    from auto_round.algorithms.quantization.e2e_qp.mistral_large5 import ML5Weights
    from auto_round.modeling.mistral_large5 import MistralLarge5ForCausalLM

    reader = ML5Weights(str(checkpoint), config)
    model = MistralLarge5ForCausalLM(config).bfloat16().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("router_biases"):
                p.data = p.data.float()
            stem = name.removesuffix(".weight")
            if reader.has_raw(stem + ".weight_packed"):
                packed, scale = reader.get_raw(stem + ".weight_packed"), reader.get_raw(stem + ".weight_scale").float()
                codes = unpack_from_int32(packed, packed.shape[1] * 32 // p.shape[1], p.shape).float()
                p.copy_(codes * scale.repeat_interleave(p.shape[1] // scale.shape[1], dim=1))
            else:
                p.copy_(reader.get_model_tensor(name, dtype=p.dtype))
    return model.cuda()


def _evaluate(d, name, rows):
    from auto_round.eval.kld import evaluate_kld

    return evaluate_kld(str(d / name), str(d / "src"), {"t": rows}, cache_dir=str(d / "cache"))["t"]


def test_kld_matches_the_plain_model_under_both_spellings(checkpoints, tmp_path):
    d, cfg = checkpoints, tiny_config()
    lengths = [30, 21, 12]
    rows = write_rows(d / "rows.npz", lengths)
    old, new = _evaluate(d, "old", rows), _evaluate(d, "new", rows)
    assert old["token_mean"] == new["token_mean"] > 0
    assert [r["kl"] for r in old["per_row"]] == [r["kl"] for r in new["per_row"]]

    teacher, student = _dense_model(d / "src", cfg), _dense_model(d / "new", cfg)
    ids = np.load(rows)["input_ids"]
    for row, n, got in zip(ids, lengths, new["per_row"]):
        x = torch.tensor(row[None, :n], device="cuda", dtype=torch.long)
        with torch.no_grad():
            p, q = (F.log_softmax(m(x).logits.double(), -1)[0] for m in (teacher, student))
        kl = (p.exp() * (p - q)).sum(-1)[1:-1]  # the positions that predict the response (prompt of 2)
        assert got["kl"] == pytest.approx(float(kl.mean()), rel=0.03)


def test_expert_gradients_match_autograd():
    """ML5LocalExpertsFn's manual backward: inputs and per-group scales, against the same computation in autograd."""
    from auto_round.algorithms.quantization.block_ap import kernels as K
    from auto_round.algorithms.quantization.e2e_qp import mistral_large5 as Q
    from auto_round.modeling.mistral_large5 import clamped_relu2

    Q.DEV = torch.device("cuda")
    hidden, inter, gs, bits, counts = 128, 192, 64, 3, [5, 1, 4]
    gen = torch.Generator("cuda").manual_seed(0)
    codes = torch.randint(0, 2**bits, (3, 2, inter * hidden), device="cuda", generator=gen)
    scales = 0.02 + 0.01 * torch.rand(3, 2, inter * hidden // gs, device="cuda", generator=gen)

    class Store:
        e_grad = [torch.zeros_like(scales)]

    mod = Q.ML5EPQuantExperts(0, 3, hidden, inter, 16.0, 3, Store, bits, gs)
    nibbles = codes.view(3, 2, -1, 2).to(torch.uint8)
    mod.packed, mod.s_slot = nibbles[..., 0] | nibbles[..., 1] << 4, scales
    shape = {0: (inter, hidden), 1: (hidden, inter)}
    got = mod.weights(K, 1, torch.float32)
    theta = scales.log().requires_grad_(True)

    def weight(expert, p):
        rows, cols = shape[p]
        s = theta[expert, p].exp().view(rows, cols // gs).repeat_interleave(gs, 1)
        return (codes[expert, p].view(rows, cols) - 2 ** (bits - 1)) * s

    for p in (0, 1):
        torch.testing.assert_close(got[p], weight(1, p).detach())

    x = (3 * torch.randn(sum(counts), hidden, device="cuda", generator=gen)).requires_grad_(True)
    gout = torch.randn(x.shape, device="cuda", generator=gen)
    out = Q.ML5LocalExpertsFn.apply(x, mod.anchor, mod, [0, 1, 2], counts)
    out.backward(gout)
    x2 = x.detach().clone().requires_grad_(True)
    want = torch.cat(
        [F.linear(clamped_relu2(F.linear(p, weight(e, 0)), 16.0), weight(e, 1)) for e, p in enumerate(x2.split(counts))]
    )
    want.backward(gout)
    torch.testing.assert_close(out, want, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(x.grad, x2.grad, rtol=1e-3, atol=1e-4 * float(x2.grad.abs().max()))
    torch.testing.assert_close(Store.e_grad[0], theta.grad, rtol=1e-3, atol=1e-4 * float(theta.grad.abs().max()))


def test_refine_lowers_the_kl_and_keeps_the_names(checkpoints, tmp_path):
    from auto_round.algorithms.quantization.e2e_qp.config import E2EQPConfig
    from auto_round.algorithms.quantization.e2e_qp.refine import refine_and_save

    d = checkpoints
    # the held-out rows are the training rows: on random tokens, the KL of other rows goes up or down by chance
    rows = write_rows(tmp_path / "s2.npz", [30, 30, 20, 20] * 2, heldout=4, distinct=4)
    results = {}
    for name in ("old", "new"):
        cfg = E2EQPConfig(
            teacher_model=str(d / "src"),
            dataset=rows,
            nsamples=8,
            teacher_cache=str(tmp_path / "cache"),
            val_from_rows=True,
            accum=4,
            epochs=12,
            val_every=100,
            lr_bits="3:2e-3,8:5e-4",  # large enough to show in bf16 scales,
        )
        results[name] = refine_and_save(str(d / name), cfg, str(tmp_path / name))
    (_, before), *_, (_, after) = results["new"]["held_out_kl"]
    assert after < 0.9 * before
    assert results["old"]["held_out_kl"] == results["new"]["held_out_kl"]
    with (
        safe_open(str(d / "new" / "model.safetensors"), "pt") as parent,
        safe_open(str(tmp_path / "new" / "model.safetensors"), "pt") as new,
        safe_open(str(tmp_path / "old" / "model.safetensors"), "pt") as old,
    ):
        from auto_round.modeling.mistral_large5 import parameter_name

        assert set(new.keys()) == set(parent.keys())
        changed = 0
        for k in new.keys():
            t = new.get_tensor(k)
            assert torch.equal(t, old.get_tensor(parameter_name(k))), k
            if k.endswith("weight_scale"):
                changed += not torch.equal(t, parent.get_tensor(k))
            else:
                assert torch.equal(t, parent.get_tensor(k)), k
        assert changed > 40  # of 49
    # the vision encoder, the MTP head and params.json come along
    others = [p.name for p in (d / "new").glob("model-extra-*.safetensors")]
    assert {n.split("-")[2] for n in others} == {"vision", "mtp"}
    for name in others:
        with safe_open(str(d / "new" / name), "pt") as f, safe_open(str(tmp_path / "new" / name), "pt") as g:
            assert set(f.keys()) == set(g.keys())
            assert all(torch.equal(f.get_tensor(k), g.get_tensor(k)) for k in f.keys())
    assert (tmp_path / "new" / "params.json").read_bytes() == (d / "new" / "params.json").read_bytes()
    assert (tmp_path / "new" / "config.json").read_bytes() == (d / "new" / "config.json").read_bytes()
