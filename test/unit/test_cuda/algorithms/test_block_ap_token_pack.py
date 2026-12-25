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
"""Block-AP without the padding of the calibration rows: the same loss and gradients as with it."""

import pytest
import torch
from torch import nn

from auto_round.algorithms.quantization.block_ap.stream_kernels import batch_mse
from auto_round.algorithms.quantization.block_ap.token_pack import TokenPack
from auto_round.algorithms.quantization.block_ap.wrapper import WrapperLinearBlockAP

pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEV, H, T = "cuda", 128, 40


def _layer(i, o):
    layer = nn.Linear(i, o, bias=False, device=DEV, dtype=torch.bfloat16)
    layer.weight.data.normal_(0, 0.05)
    layer.bits, layer.group_size, layer.sym, layer.data_type, layer.act_bits = 4, 64, True, "int", 16
    layer.scale_dtype = torch.float16
    return layer


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj, self.down_proj = _layer(H, 256), _layer(256, H)
        self.seen = []

    def forward(self, x):
        self.seen.append(tuple(x.shape))
        return self.down_proj(nn.functional.silu(self.up_proj(x)))


class _Block(nn.Module):
    """A causal mixer (a running mean) between two projections, then an MLP."""

    def __init__(self):
        super().__init__()
        self.in_proj, self.out_proj, self.mlp = _layer(H, H), _layer(H, H), _MLP()

    def forward(self, x):
        y = self.in_proj(x)
        y = y.float().cumsum(1) / torch.arange(1, x.shape[1] + 1, device=x.device).view(1, -1, 1)
        x = x + self.out_proj(y.to(x.dtype))
        return x + self.mlp(x)


def _build():
    torch.manual_seed(0)
    block, wrappers = _Block(), []
    for parent, name in ((block, "in_proj"), (block, "out_proj"), (block.mlp, "up_proj"), (block.mlp, "down_proj")):
        w = WrapperLinearBlockAP(getattr(parent, name), device=DEV, param_mode="relative", fused_qdq=True)
        setattr(parent, name, w)
        w.enable_cache()
        wrappers.append(w)
    return block, wrappers


def test_padding_changes_nothing():
    lengths = [T, 13, 25, 1]
    g = torch.Generator(DEV).manual_seed(1)
    x = torch.randn(4, T, H, device=DEV, generator=g).to(torch.bfloat16)
    ref = torch.randn(4, T, H, device=DEV, generator=g).to(torch.bfloat16)
    masks = [(torch.arange(T) < n).long().view(1, T) for n in lengths]
    masks[1][0, 5] = 0  # left out of the loss, but later tokens see it
    mask = torch.cat([m.view(-1) for m in masks])
    results = []
    for packed in (False, True):
        block, wrappers = _build()
        pack = TokenPack(block, masks) if packed else None
        leaf = x.clone().requires_grad_(True)
        if packed:
            assert pack.share == pytest.approx(1 - sum(lengths) / (4 * T))
            pack.attach(block, wrappers)
            assert pack.linears == wrappers[:2]
            with pack.forward([0, 1, 2, 3], leaf):
                out = block(leaf)
            assert block.mlp.seen == [(1, sum(lengths), H)]
        else:
            out = block(leaf)
        loss = batch_mse(out, ref, mask, int(mask.sum()))
        loss.backward()
        results.append((out.detach(), loss.detach(), leaf.grad, [w._gbuf.clone() for w in wrappers]))
        if packed:  # nothing is left behind, and other shapes and full rows run as they are
            assert pack.index([0, 0], (2, T, H), DEV) is None and pack.index([0], (1, T + 1, H), DEV) is None
            pack.close()
            block(x)
            assert block.mlp.seen[-1] == (4, T, H) and "forward" not in block.mlp.__dict__
    (out_a, loss_a, dx_a, grads_a), (out_b, loss_b, dx_b, grads_b) = results
    real = torch.cat([torch.arange(T) < n for n in lengths]).view(4, T).to(DEV)
    torch.testing.assert_close(out_b[real], out_a[real], rtol=0, atol=2e-2)  # bf16 products of other shapes
    torch.testing.assert_close(loss_b, loss_a, rtol=2e-3, atol=0)
    assert float(dx_a[~real].abs().max()) == float(dx_b[~real].abs().max()) == 0
    for a, b in [(dx_a, dx_b), *zip(grads_a, grads_b)]:
        assert float((a.float() - b.float()).norm() / a.float().norm()) < 1e-2


def test_batch_mse_counts_the_masked_tokens():
    g = torch.Generator(DEV).manual_seed(0)
    pred, ref = (torch.randn(2, T, H, device=DEV, generator=g).to(torch.bfloat16) for _ in range(2))
    mask = (torch.arange(2 * T) % 3 > 0).long()
    p = pred.clone().requires_grad_(True)
    loss = batch_mse(p, ref, mask, int(mask.sum()))
    loss.backward()
    q = pred.double().requires_grad_(True)
    keep = mask.view(2, T, 1).to(DEV)
    want = ((q - ref.double()).square() * keep).sum() / (int(mask.sum()) * H)
    want.backward()
    torch.testing.assert_close(loss.double(), want, rtol=1e-5, atol=0)
    torch.testing.assert_close(p.grad.double(), q.grad, rtol=4e-3, atol=1e-12)
    torch.testing.assert_close(batch_mse(pred, ref, None, 0).double(), (pred.double() - ref.double()).square().mean())


def test_inputs_of_another_shape_stay_whole():
    """An expert of a MoE block gets the rows routed to it, not the batch: the token numbers do not apply."""
    block, wrappers = _build()
    masks = [(torch.arange(T) < n).long().view(1, T) for n in (T, 10)]
    pack = TokenPack(block, masks)
    pack.attach(block, wrappers)
    batch, rows = torch.randn(2, T, H, device=DEV).to(torch.bfloat16), torch.randn(50, H, device=DEV).to(torch.bfloat16)
    want = wrappers[0](rows).detach()
    with pack.forward([0, 1], batch):
        assert torch.equal(wrappers[0](rows), want)
        assert float(wrappers[0](batch)[1, 10:].abs().max()) == 0
    assert wrappers[0]._tokens is None and float(wrappers[0](batch)[1, 10:].abs().max()) > 0
