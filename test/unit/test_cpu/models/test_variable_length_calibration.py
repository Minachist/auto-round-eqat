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
"""Calibration batches of different lengths: each batch padded only to its own longest row.

With ``loss_mask`` marking the real tokens, a batch no longer has to be ``seqlen`` wide.  Block
inputs are cached one sample at a time at the batch's width, so the cache and the tuning compute
scale with the real tokens; ``LengthGroupedIndexSampler`` keeps every forward chunk at one length,
and shared keys (rotary cos/sin) come from the calibration batch of the chunk.

Check: the same four right-padded rows, once all ``SEQLEN`` wide and once trimmed per batch.  The
real positions see no pads either way (causal), so the loss of the first iteration over the whole
global batch (= all rows) must agree; the trimmed run must cache narrower inputs, and it can only
run at all if no forward mixes widths (torch.cat would fail).  Dense OPT goes through the LLM
calibrator, Qwen3-VL-MoE through the MLLM one (with rotary position_embeddings).
"""

import random

import pytest
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

from auto_round import AutoRound
from auto_round.algorithms.quantization.base import BaseQuantizer
from auto_round.algorithms.quantization.sign_round.quantizer import SignRoundQuantizer
from auto_round.compressors.utils import LengthGroupedIndexSampler

SEQLEN = 32
LENGTHS = [32, 27, 20, 9]  # batches of 2: [32, 27] -> width 32, [20, 9] -> width 20


class PaddedRows(Dataset):
    def __init__(self):
        gen = torch.Generator().manual_seed(0)
        self.rows = []
        for n in LENGTHS:
            ids = torch.zeros(SEQLEN, dtype=torch.long)
            ids[:n] = torch.randint(10, 1000, (n,), generator=gen)
            mask = torch.zeros(SEQLEN, dtype=torch.long)
            mask[:n] = 1
            self.rows.append(
                {"input_ids": ids, "attention_mask": torch.ones(SEQLEN, dtype=torch.long), "loss_mask": mask}
            )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return dict(self.rows[i])


def trim_to_longest(batch):
    out = {k: torch.stack([row[k] for row in batch]) for k in batch[0]}
    width = int(out["loss_mask"].sum(dim=1).max())
    return {k: v[:, :width] for k, v in out.items()}


def _load(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if "qwen3_vl_moe" in model_path:
        from transformers import Qwen3VLMoeForConditionalGeneration

        model = Qwen3VLMoeForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.float32)
        return model, tokenizer, {"processor": AutoProcessor.from_pretrained(model_path)}
    return AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32), tokenizer, {}


def test_length_grouped_sampler_keeps_chunks_at_one_length():
    random.seed(0)
    lengths = [8] * 4 + [5] * 4 + [3] * 5  # the fifth 3 cannot fill a chunk of 4
    sampler = LengthGroupedIndexSampler(lengths, global_batch_size=8, batch_size=4)
    seen = set()
    for _ in range(20):
        batch = sampler.next_batch()
        assert len(batch) == 8
        for k in range(0, 8, 4):
            assert len({lengths[i] for i in batch[k : k + 4]}) == 1
        seen.update(batch)
    assert len(seen) >= 12
    with pytest.raises(ValueError):
        LengthGroupedIndexSampler(lengths, global_batch_size=8, batch_size=3)


@pytest.fixture
def probes(monkeypatch):
    """Records the valid-token masks of block 0 and every block loss in call order."""
    masks, losses = [], []
    orig_mask = BaseQuantizer._compute_valid_token_mask
    orig_loss = SignRoundQuantizer._get_loss

    def mask(self, input_ids):
        result = orig_mask(self, input_ids)
        masks.append(result)
        return result

    def loss(self, *args, **kwargs):
        value = orig_loss(self, *args, **kwargs)
        losses.append(value.item())
        return value

    monkeypatch.setattr(BaseQuantizer, "_compute_valid_token_mask", mask)
    monkeypatch.setattr(SignRoundQuantizer, "_get_loss", loss)
    return masks, losses


@pytest.mark.parametrize("fixture_name", ["tiny_opt_model_path", "tiny_qwen3_vl_moe_model_path"])
def test_batches_trimmed_to_longest_row_match_full_width(fixture_name, request, probes):
    model_path = request.getfixturevalue(fixture_name)
    masks, losses = probes
    runs = {}
    for trimmed in (False, True):
        masks.clear()
        losses.clear()
        random.seed(0)
        loader = DataLoader(PaddedRows(), batch_size=2, shuffle=False, collate_fn=trim_to_longest if trimmed else None)
        model, tokenizer, extra = _load(model_path)
        ar = AutoRound(
            model,
            tokenizer,
            **extra,
            scheme="W4A16",
            iters=10,
            nsamples=len(LENGTHS),
            seqlen=SEQLEN,
            batch_size=2,
            gradient_accumulate_steps=2,  # global batch = every row, so iteration 0 sees the same rows
            dataset=loader,
            device_map="cpu",
        )
        ar.quantize()
        first = next(m for m in masks if m is not None)
        runs[trimmed] = {
            "widths": [int(m.shape[-1]) for m in first],
            "valid": sum(int(m.sum()) for m in first),
            "iter0_loss": losses[0] + losses[1],  # sum reduction: the two chunks of the first iteration
        }
    assert runs[False]["widths"] == [SEQLEN] * 4
    assert runs[True]["widths"] == [32, 32, 20, 20]
    assert runs[False]["valid"] == runs[True]["valid"] == sum(LENGTHS)
    full, trim = runs[False]["iter0_loss"], runs[True]["iter0_loss"]
    assert abs(full - trim) <= 1e-5 * abs(full), (full, trim)
