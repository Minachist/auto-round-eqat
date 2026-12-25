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
"""block_ap/sensitivity.py: how much the final KL reacts to an error of each token, measured layer by layer, and predicted."""

import numpy as np
import pytest
import torch
from torch import nn

from auto_round.algorithms.quantization.block_ap import sensitivity as S

H, V, L = 24, 40, 4


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix, self.mlp = nn.Linear(H, H), nn.Linear(H, H)

    def forward(self, hidden_states, scale=1.0, **_kwargs):
        steps = torch.arange(1, hidden_states.shape[1] + 1).view(1, -1, 1)
        x = hidden_states + scale * self.mix(hidden_states).cumsum(1) / steps  # a token sees the ones before it
        return x + torch.tanh(self.mlp(x))


class _Text(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(V, H)
        self.layers = nn.ModuleList([_Layer() for _ in range(L)])
        self.norm = nn.LayerNorm(H)

    def forward(self, input_ids, use_cache=False):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, scale=0.7)
        return self.norm(x)


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model, self.lm_head = _Text(), nn.Linear(H, V, bias=False)

    def get_output_embeddings(self):
        return self.lm_head


def _model():
    torch.manual_seed(0)
    model = _Model()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


@pytest.mark.parametrize("first", [0, 2])
def test_layer_by_layer_equals_one_backward(first):
    model = _model()
    text, tail = model.model, lambda h: model.lm_head(model.model.norm(h))
    ids = torch.randint(0, V, (30,))
    torch.manual_seed(1)
    got = {i: (out, square) for i, out, square in S._row_sensitivities(text, tail, ids, first)}
    assert sorted(got) == list(range(first, L))
    # the whole graph at once, with the same labels
    outs = []
    x = text.embed_tokens(ids.view(1, -1)).requires_grad_(True)
    for layer in text.layers:
        x = layer(x, scale=0.7)
        x.retain_grad()
        outs.append(x)
    torch.manual_seed(1)
    x.backward(S._label_gradient(tail, x))
    for i, (out, square) in got.items():
        assert torch.allclose(out, outs[i], atol=1e-6)
        assert torch.allclose(square, outs[i].grad.square().mean(-1)[0], rtol=1e-4, atol=1e-12)


def test_the_probes_predict_and_the_first_blocks_weigh_all_tokens_the_same(tmp_path):
    model = _model()
    rows = [torch.randint(0, V, (int(n),)) for n in torch.randint(20, 60, (48,))]
    lines = []
    torch.manual_seed(2)
    probes = S.measure(model, rows, held_out=8, first=2, log=lines.append)
    assert probes.shape == (L, H + 1) and not probes[:2].any() and probes[2:].any(axis=1).all()
    explained = [float(v) for v in lines[-1].split(":")[-1].split()]
    assert len(explained) == 2 and "blocks 2 on" in lines[-1]
    np.savez(tmp_path / "probes.npz", probes=probes)
    loaded = S.TokenProbes(str(tmp_path / "probes.npz"))
    assert [loaded.weighs(i) for i in range(L)] == [False, False, True, True]
    assert loaded.layer("model.language_model.layers.3") == 3
    with pytest.raises(ValueError, match="no token probe"):
        loaded.layer("model.layers.4")
    reference = torch.randn(2, 5, H)
    weight = loaded.importance(3, reference)
    # the square root of the predicted sensitivity, which does not depend on the length of the hidden state
    want = (S.features(reference) @ torch.from_numpy(probes[3])).clamp(-9, 6).mul(0.5).exp()
    assert weight.shape == (10,) and torch.allclose(weight, want) and torch.allclose(loaded.importance(3, 7 * reference), want)
    with pytest.raises(ValueError, match="hidden size"):
        loaded.importance(3, torch.randn(2, 5, H + 1))
