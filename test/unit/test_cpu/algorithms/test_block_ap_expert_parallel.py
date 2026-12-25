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
"""Block-AP expert parallel (block_ap/expert_parallel.py): 3 CPU ranks (gloo) against the single-process loop."""

import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from auto_round.modeling.fused_moe.moe_experts_interface import _ExpertContainer, linear_loop_experts_forward

E, H, I, K, WORLD = 8, 16, 12, 3, 3


class _Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts = E
        self.act_fn = nn.SiLU()
        for e in range(E):
            c = _ExpertContainer()
            c.gate_proj = nn.Linear(H, I, bias=False)
            c.up_proj = nn.Linear(H, I, bias=False)
            c.down_proj = nn.Linear(I, H, bias=False)
            self.add_module(str(e), c)


def _data(rank, n):  # the routing weights depend on nothing here; their gradient is checked too
    g = torch.Generator().manual_seed(100 + rank)
    hs = torch.randn(n, H, generator=g, dtype=torch.float64)
    # skew the routing so experts get different loads, and one rank routes nothing to expert 5
    logits = torch.randn(n, E, generator=g, dtype=torch.float64) + torch.linspace(0, 2, E, dtype=torch.float64)
    if rank == 1:
        logits[:, 5] = -1e9
    w, idx = torch.softmax(logits, -1).topk(K, -1)
    gout = torch.randn(n, H, generator=g, dtype=torch.float64)
    return hs, idx, w, gout


SIZES = [7, 0, 5]  # rank 1 has no tokens at all


class _Cached(nn.Module):
    """A linear as Block-AP's cached wrapper presents it: a matrix product with a gradient buffer of its own."""

    _cached, _pair = True, None

    def __init__(self, layer):
        super().__init__()
        self.orig_layer, self._wq = layer, layer.weight.detach().clone()
        self._gbuf, self._accum_fresh = torch.zeros_like(self._wq), True

    def weight_param(self):
        return self.orig_layer.weight


def _worker(rank, init_file, out_file, cached=False):
    from auto_round.algorithms.quantization.block_ap import expert_parallel as ep

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    torch.manual_seed(0)
    mod = _Experts().double()
    plan = ep.EPPlan(owner=ep.round_robin_owner(E, WORLD), rank=rank, world=WORLD)
    ep.attach(mod, plan)
    if cached:  # one row per token and rank

        def accumulate(layers, gbuf, gy, x):
            gbuf.add_(gy.t() @ x)
            for layer in layers:
                layer._accum_fresh = False

        ep._accumulate = accumulate
        for e in plan.local:
            expert = getattr(mod, str(e))
            for name, layer in list(expert.named_children()):
                setattr(expert, name, _Cached(layer))
    assert (ep._block_experts(mod, plan) is not None) == cached
    hs, idx, w, gout = _data(rank, SIZES[rank])
    hs.requires_grad_(True)
    w.requires_grad_(True)
    out = ep.ep_experts_forward(mod, hs, idx, w)
    (out * gout).sum().backward()
    if cached:
        grads = {
            f"{e}.{n}.weight": None if c._accum_fresh else c._gbuf.clone()
            for e in plan.local
            for n, c in getattr(mod, str(e)).named_children()
        }
    else:
        grads = {
            f"{e}.{n}": None if p.grad is None else p.grad.clone()
            for e in plan.local
            for n, p in getattr(mod, str(e)).named_parameters()
        }
    # no_grad forward (reference / output collection) must also run on every rank
    with torch.no_grad():
        out2 = ep.ep_experts_forward(mod, hs, idx, w)
    result = {"out": out.detach(), "out2": out2, "dx": hs.grad.clone(), "dw": w.grad.clone(), "grads": grads}
    torch.save(result, f"{out_file}.{rank}")
    dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is not available")
@pytest.mark.parametrize("cached", [False, True])
def test_expert_parallel_matches_loop(cached):
    torch.manual_seed(0)
    ref = _Experts().double()
    data = [_data(r, SIZES[r]) for r in range(WORLD)]
    hs = torch.cat([d[0] for d in data]).requires_grad_(True)
    idx = torch.cat([d[1] for d in data])
    w = torch.cat([d[2] for d in data]).requires_grad_(True)
    gout = torch.cat([d[3] for d in data])
    out = linear_loop_experts_forward(ref, hs, idx, w)
    (out * gout).sum().backward()
    with tempfile.TemporaryDirectory() as tmp:
        init_file, out_file = os.path.join(tmp, "init"), os.path.join(tmp, "out")
        mp.spawn(_worker, args=(init_file, out_file, cached), nprocs=WORLD, join=True)
        got = [torch.load(f"{out_file}.{r}") for r in range(WORLD)]
    start = 0
    for r in range(WORLD):
        n = SIZES[r]
        torch.testing.assert_close(got[r]["out"], out[start : start + n].detach())
        torch.testing.assert_close(got[r]["out2"], out[start : start + n].detach())
        torch.testing.assert_close(got[r]["dx"], hs.grad[start : start + n])
        torch.testing.assert_close(got[r]["dw"], w.grad[start : start + n])
        start += n
    seen = set()
    for r in range(WORLD):
        for name, g in got[r]["grads"].items():
            e, pname = name.split(".", 1)
            want = dict(getattr(ref, e).named_parameters())[pname].grad
            if want is None:  # an expert no rank routed to: no gradient, as in the loop
                assert g is None, name
            else:
                torch.testing.assert_close(g, want)
            seen.add(int(e))
    assert seen == set(range(E))


def _average_worker(rank, init_file, out_file):
    from auto_round.algorithms.quantization.block_ap.quantizer import _average_over_ranks
    from auto_round.algorithms.quantization.block_ap.token_pack import TokenPack

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    try:
        weights = [torch.full((4, 3), float(rank)), torch.arange(5.0) * (rank + 1)]
        _average_over_ranks(weights)
        # the unit of the tokens' importance is one number for all ranks, though each draws from its own rows
        pack = TokenPack(nn.Module(), [torch.ones(1, 50, dtype=torch.long)], 0.5)
        pack.start(rank)
        pack.over_ranks = dist.all_reduce
        pack.draw([0], "cpu", importance=torch.full((50,), 10.0**rank))
        torch.save((weights, pack.level), f"{out_file}.{rank}")
    finally:
        dist.destroy_process_group()


def test_ranks_average_their_weights(tmp_path):
    mp.spawn(_average_worker, args=(str(tmp_path / "init"), str(tmp_path / "out")), nprocs=WORLD, join=True)
    for rank in range(WORLD):
        (first, second), level = torch.load(tmp_path / f"out.{rank}")
        assert torch.equal(first, torch.full((4, 3), 1.0)) and torch.allclose(second, torch.arange(5.0) * 2)
        assert level == pytest.approx((1 + 10 + 100) / 3, rel=1e-6)
