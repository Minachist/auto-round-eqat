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
"""Right-padded variable-length calibration samples with an explicit ``loss_mask``.

A calibration batch may carry ``loss_mask`` (1 = position in the block reconstruction loss).
The calibrator pops it before the forward and caches the token IDs with the masked positions
set to -100, so ``quantize_block`` drops them from the loss.  With right padding and a causal
model, the real positions do not see the pads, so with the mask the result must not depend on
which token ID the padding used.  Without the mask it does (negative control, same test).

* dense (OPT, the plain LLM calibrator): the quantized model is bit-identical across pad IDs.
* MoE VLM (Qwen3-VL-MoE, the MLLM calibrator): the pads change how
  many tokens each expert gets, so the per-expert matmuls change shape and the real positions move
  by float32 ulps (2e-7 on hidden size 2048); SignSGD then amplifies that into different rounding.
  So there the check is the first block loss: equal to 1e-5 with the mask, far apart without.
"""

import pytest
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

from auto_round import AutoRound
from auto_round.algorithms.quantization.base import BaseQuantizer
from auto_round.algorithms.quantization.sign_round.quantizer import SignRoundQuantizer
from auto_round.calibration.llm import masked_token_ids

SEQLEN = 32
LENGTHS = [32, 20, 9, 27]  # one full row, three right-padded rows


class PaddedRows(Dataset):
    def __init__(self, pad_id, with_mask):
        gen = torch.Generator().manual_seed(0)
        self.rows = []
        for n in LENGTHS:
            ids = torch.full((SEQLEN,), pad_id, dtype=torch.long)
            ids[:n] = torch.randint(10, 1000, (n,), generator=gen)
            mask = torch.zeros(SEQLEN, dtype=torch.long)
            mask[:n] = 1
            row = {"input_ids": ids, "attention_mask": torch.ones(SEQLEN, dtype=torch.long)}
            if with_mask:
                row["loss_mask"] = mask
            self.rows.append(row)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return dict(self.rows[i])


def _load(model_path):
    # float32: the bf16 tiny VLM fails on CPU with iters > 0 (dtype mismatch in the tuned block)
    # with or without loss_mask, unrelated to this test.
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if "qwen3_vl_moe" in model_path:
        from transformers import Qwen3VLMoeForConditionalGeneration

        model = Qwen3VLMoeForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.float32)
        return model, tokenizer, {"processor": AutoProcessor.from_pretrained(model_path)}
    return AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32), tokenizer, {}


def _quantize(model_path, pad_id, with_mask, recorded):
    loader = DataLoader(PaddedRows(pad_id, with_mask), batch_size=2, shuffle=False)
    model, tokenizer, extra = _load(model_path)
    ar = AutoRound(
        model,
        tokenizer,
        **extra,
        scheme="W4A16",
        iters=30,  # with fewer the best iter can stay at 0 (= RTN) and the comparison proves nothing
        nsamples=len(LENGTHS),
        seqlen=SEQLEN,
        batch_size=2,
        gradient_accumulate_steps=2,
        dataset=loader,
        device_map="cpu",
    )
    model, _ = ar.quantize()
    out = {}
    for name, module in model.named_modules():
        for attr in ("weight", "scale", "zp"):
            value = getattr(module, attr, None)
            if isinstance(value, torch.Tensor):
                out[f"{name}.{attr}"] = value.detach().clone()
    return out


@pytest.fixture
def record_masks(monkeypatch):
    """Records every valid-token mask quantize_block derives, and the first block loss of each run."""
    recorded = []
    orig = BaseQuantizer._compute_valid_token_mask

    def wrapped(self, input_ids):
        result = orig(self, input_ids)
        recorded.append(result)
        return result

    monkeypatch.setattr(BaseQuantizer, "_compute_valid_token_mask", wrapped)
    return recorded


@pytest.fixture
def first_losses(monkeypatch):
    losses = []
    orig = SignRoundQuantizer._get_loss
    state = {"seen": False}

    def wrapped(self, *args, **kwargs):
        loss = orig(self, *args, **kwargs)
        if not state["seen"]:
            state["seen"] = True
            losses.append(loss.item())
        return loss

    def reset():
        state["seen"] = False

    monkeypatch.setattr(SignRoundQuantizer, "_get_loss", wrapped)
    return losses, reset


def _assert_same(a, b):
    assert a.keys() == b.keys()
    differ = [k for k in a if not torch.equal(a[k], b[k])]
    assert not differ, f"{len(differ)} tensors differ, e.g. {differ[:3]}"


def _assert_differs(a, b):
    assert a.keys() == b.keys()
    assert any(not torch.equal(a[k], b[k]) for k in a), "pad ID did not matter even without loss_mask"


def test_masked_token_ids_keeps_real_eos():
    # Qwen pads with <|endoftext|>, which is also an EOS: matching by ID would drop the real one.
    ids = torch.tensor([[5, 6, 248044, 248044, 248044]])
    mask = torch.tensor([[1, 1, 1, 0, 0]])
    assert masked_token_ids(ids, mask).tolist() == [[5, 6, 248044, -100, -100]]
    with pytest.raises(ValueError):
        masked_token_ids(ids, mask[:, :4])


@pytest.mark.parametrize(
    "fixture_name, exact", [("tiny_opt_model_path", True), ("tiny_qwen3_vl_moe_model_path", False)]
)
def test_loss_mask_makes_pad_id_irrelevant(fixture_name, exact, request, record_masks, first_losses):
    model_path = request.getfixturevalue(fixture_name)
    losses, reset = first_losses
    runs = {}
    for with_mask in (True, False):
        for pad_id in (0, 777):
            reset()
            record_masks.clear()
            runs[with_mask, pad_id] = _quantize(model_path, pad_id=pad_id, with_mask=with_mask, recorded=record_masks)
            masks = [m for m in record_masks if m is not None]
            if with_mask:
                assert masks, "loss_mask did not reach quantize_block"
                expected = [[1] * n + [0] * (SEQLEN - n) for n in LENGTHS]
                assert [m.reshape(-1).tolist() for m in masks[0]] == expected
    masked_a, masked_b, plain_a, plain_b = losses
    assert abs(masked_a - masked_b) <= 1e-5 * abs(masked_a), (masked_a, masked_b)
    assert abs(plain_a - plain_b) > 1e-3 * abs(plain_a), (plain_a, plain_b)
    # negative control: without the mask the pads reach the result
    _assert_differs(runs[False, 0], runs[False, 777])
    if exact:
        _assert_same(runs[True, 0], runs[True, 777])
