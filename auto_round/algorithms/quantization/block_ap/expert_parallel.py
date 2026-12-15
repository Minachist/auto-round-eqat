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
"""Expert parallel for Block-AP under torchrun (MoE blocks whose experts do not fit replicated).

A Block-AP rank trains its fp32 master weights, scales and AdamW state: about 20 bytes per parameter. A block
of a large MoE (e.g. 512 experts x 3 projections, 2.5B parameters) then does not fit a 24 GB card as a
data-parallel replica. Here every rank owns a share of the experts of each MoE layer; only the
owner wraps, trains and holds that expert. The other parts of the block stay replicated (data parallel).

Forward of a MoE layer on every rank (its own tokens):

1. route its tokens (the router is replicated and not trained);
2. send each (token, expert) pair to the expert's owner (``all_to_all_single``, the counts first);
3. the owner runs its experts on the rows it received, from every rank;
4. send the outputs back, weight them with the routing weights and sum over top-k on the token's rank.

The two row exchanges are autograd functions (``torch.distributed.nn.functional.all_to_all_single``), so the
backward sends the output gradients to the owners and the input gradients back. An expert's weight gradient
then sums the contributions of every rank's tokens, which is what the data-parallel all-reduce gives the
replicated weights: the experts are left out of that all-reduce.

Every rank has to call the collectives the same number of times in the same order: every forward of the
block (reference collection, tuning micro batches, held-out evaluation, output collection) must run on every
rank, also when a rank has no tokens for some expert. The callers keep the per-rank sample and micro batch
counts equal (see :func:`check_equal_counts`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from torch import nn

from auto_round.utils import logger


@dataclass
class EPPlan:
    """Which rank owns which expert of one MoE layer."""

    owner: list[int]
    rank: int
    world: int
    group: object = None
    owner_dev: dict = field(default_factory=dict)  # device -> owner as an int64 tensor
    tokens_sent: int = 0  # routed rows this rank sent (statistics)
    tokens_computed: int = 0  # rows this rank's experts computed

    @property
    def local(self) -> list[int]:
        return [e for e, o in enumerate(self.owner) if o == self.rank]

    def owner_on(self, device) -> torch.Tensor:
        key = str(device)
        if key not in self.owner_dev:
            self.owner_dev[key] = torch.tensor(self.owner, dtype=torch.int64, device=device)
        return self.owner_dev[key]


def round_robin_owner(num_experts: int, world: int) -> list[int]:
    """Expert ``e`` to rank ``e % world`` (the routing load averages out over the ~170 experts per rank)."""
    return [e % world for e in range(num_experts)]


def is_expert_container(module: nn.Module) -> bool:
    """An unfused experts module: numbered expert children with up_proj / down_proj, and num_experts."""
    n = getattr(module, "num_experts", None)
    if not isinstance(n, int) or n <= 0:
        return False
    first = getattr(module, "0", None)
    return first is not None and hasattr(first, "up_proj") and hasattr(first, "down_proj")


def expert_modules(block: nn.Module) -> list[tuple[str, nn.Module]]:
    """The unfused experts modules of a block, by name."""
    return [(n, m) for n, m in block.named_modules() if is_expert_container(m)]


def _projections(expert: nn.Module) -> list[tuple[str, nn.Module]]:
    """The expert's weight-carrying children (gate_proj / up_proj / down_proj; not the activation)."""
    return [(n, c) for n, c in expert.named_children() if isinstance(getattr(c, "weight", None), torch.Tensor)]


def _a2a_counts(send_counts: torch.Tensor, group) -> torch.Tensor:
    recv = torch.empty_like(send_counts)
    dist.all_to_all_single(recv, send_counts, group=group)
    return recv


def _a2a_rows(x: torch.Tensor, out_rows: int, out_splits: list[int], in_splits: list[int], group) -> torch.Tensor:
    """Autograd all-to-all of rows (the backward sends the gradients back the reverse way)."""
    from torch.distributed.nn.functional import all_to_all_single

    out = x.new_empty((out_rows,) + tuple(x.shape[1:]))
    return all_to_all_single(out, x.contiguous(), out_splits, in_splits, group=group)


def _a2a_plain(x: torch.Tensor, out_rows: int, out_splits: list[int], in_splits: list[int], group) -> torch.Tensor:
    out = x.new_empty((out_rows,) + tuple(x.shape[1:]))
    dist.all_to_all_single(out, x.contiguous(), out_splits, in_splits, group=group)
    return out


def _expert_mlp(module: nn.Module, expert: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """One expert on its rows, as linear_loop_experts_forward computes it."""
    up_out = expert.up_proj(x)
    if hasattr(expert, "gate_proj"):
        gate_out = expert.gate_proj(x)
        if hasattr(module, "_apply_gate"):
            mid = module._apply_gate(torch.cat([gate_out, up_out], dim=-1))
        else:
            mid = module.act_fn(gate_out) * up_out
    else:
        mid = module.act_fn(up_out)
    return expert.down_proj(mid)


def _local_experts(module: nn.Module, x: torch.Tensor, eid: torch.Tensor, plan: EPPlan) -> torch.Tensor:
    """Run this rank's experts on the rows it received (any order of expert ids)."""
    if x.shape[0] == 0:
        # keep the graph connected so the backward exchange still runs on this rank
        return x * 0
    eid_sorted, perm = torch.sort(eid, stable=True)
    ids, counts = torch.unique_consecutive(eid_sorted, return_counts=True)
    ids, counts = ids.tolist(), counts.tolist()  # host sync (one per layer, as the grouped path)
    xs = x.index_select(0, perm)
    outs = []
    start = 0
    for e, c in zip(ids, counts):
        if plan.owner[e] != plan.rank:
            raise RuntimeError(
                f"expert parallel: rank {plan.rank} received rows for expert {e} of rank {plan.owner[e]}"
            )
        outs.append(_expert_mlp(module, getattr(module, str(e)), xs[start : start + c]).to(x.dtype))
        start += c
    ys = torch.cat(outs, dim=0)
    return torch.zeros_like(ys).index_copy(0, perm, ys)


def ep_experts_forward(
    module: nn.Module, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
) -> torch.Tensor:
    """Expert-parallel replacement of the experts forward (same contract as linear_loop_experts_forward)."""
    plan: EPPlan = module._bap_ep
    shape = hidden_states.shape
    hidden_dim = shape[-1]
    hs = hidden_states.reshape(-1, hidden_dim)
    idx = top_k_index.reshape(-1, top_k_index.size(-1))
    wts = top_k_weights.reshape(-1, top_k_weights.size(-1))
    num_tokens, top_k = idx.shape
    device = hs.device

    eid = idx.reshape(-1).to(torch.int64)
    own = plan.owner_on(device).index_select(0, eid)
    # pairs by destination rank, each rank's pairs by expert
    key = own * module.num_experts + eid
    _, perm = torch.sort(key, stable=True)
    send_counts = torch.bincount(own, minlength=plan.world)
    recv_counts = _a2a_counts(send_counts, plan.group)
    counts = torch.stack([send_counts, recv_counts]).tolist()  # one host sync for both
    send_splits, recv_splits = counts[0], counts[1]
    n_recv = sum(recv_splits)

    tok = torch.div(perm, top_k, rounding_mode="floor")
    x_send = hs.index_select(0, tok)
    e_send = eid.index_select(0, perm)
    x_recv = _a2a_rows(x_send, n_recv, recv_splits, send_splits, plan.group)
    e_recv = _a2a_plain(e_send, n_recv, recv_splits, send_splits, plan.group)
    y_recv = _local_experts(module, x_recv, e_recv, plan)
    y_back = _a2a_rows(y_recv, perm.numel(), send_splits, recv_splits, plan.group)

    w = wts.reshape(-1).index_select(0, perm).to(y_back.dtype)
    y = y_back * w.unsqueeze(-1)
    out = torch.zeros((num_tokens, hidden_dim), dtype=y.dtype, device=device).index_add(0, tok, y)
    plan.tokens_sent += perm.numel()
    plan.tokens_computed += n_recv
    return out.reshape(shape).to(hidden_states.dtype)


def attach(module: nn.Module, plan: EPPlan, drop_remote: bool = True) -> None:
    """Make ``module`` expert parallel. The other ranks' experts are marked ``_bap_remote`` (Block-AP does
    not wrap them) and, with ``drop_remote``, their weights are freed on this rank (to meta)."""
    module._bap_ep = plan
    for e in range(module.num_experts):
        expert = getattr(module, str(e))
        remote = plan.owner[e] != plan.rank
        for _, proj in _projections(expert):
            proj._bap_remote = remote
        if remote and drop_remote:
            expert.to("meta")


def detach(module: nn.Module) -> EPPlan | None:
    plan = getattr(module, "_bap_ep", None)
    if plan is not None:
        del module._bap_ep
    for e in range(module.num_experts):
        for _, proj in _projections(getattr(module, str(e))):
            if hasattr(proj, "_bap_remote"):
                del proj._bap_remote
    return plan


def check_equal_counts(n: int, device, what: str, group=None) -> None:
    """Raise unless every rank has the same ``n`` (sample / micro batch counts of the EP forwards)."""
    t = torch.tensor([n, -n], dtype=torch.int64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    if int(t[0]) != n or int(-t[1]) != n:
        raise ValueError(
            f"Block-AP expert parallel: the ranks have different {what} (this rank {n}, max {int(t[0])}, "
            f"min {int(-t[1])}); every rank must run the same number of block forwards. Use a calibration "
            "size and batch that split evenly over the ranks."
        )


@torch.no_grad()
def gather_to_rank0(module: nn.Module, plan: EPPlan, attrs=("scale", "zp")) -> None:
    """After unwrapping: rank 0 receives the quantized weight (and ``scale`` / ``zp``) of the experts other ranks
    own, so that it can export the whole layer. Other ranks keep their own experts only."""
    if plan.world == 1:
        return
    backend_dev = None
    for e in plan.local or [0]:
        p = next(getattr(module, str(e)).parameters(), None)
        if p is not None and p.device.type != "meta":
            backend_dev = p.device
            break
    use_cuda = dist.get_backend(plan.group) == "nccl"
    comm_dev = torch.device("cuda", torch.cuda.current_device()) if use_cuda else torch.device("cpu")
    for e in range(module.num_experts):
        src = plan.owner[e]
        if src == 0:
            continue
        expert = getattr(module, str(e))
        if plan.rank not in (0, src):
            continue
        for name, proj in _projections(expert):
            w = proj.weight
            if plan.rank == src:
                dist.send(w.detach().to(comm_dev).contiguous(), dst=0, group=plan.group)
                for a in attrs:
                    v = getattr(proj, a, None)
                    if isinstance(v, torch.Tensor):
                        dist.send(v.detach().to(comm_dev).contiguous(), dst=0, group=plan.group)
            else:
                buf = torch.empty(w.shape, dtype=w.dtype, device=comm_dev)
                dist.recv(buf, src=src, group=plan.group)
                target = backend_dev or torch.device("cpu")
                proj.to_empty(device=target)
                proj.weight.data.copy_(buf)
                ref = getattr(getattr(module, str(plan.local[0])), name) if plan.local else None
                for a in attrs:
                    v = getattr(ref, a, None) if ref is not None else None
                    if isinstance(v, torch.Tensor):
                        tb = torch.empty(v.shape, dtype=v.dtype, device=comm_dev)
                        dist.recv(tb, src=src, group=plan.group)
                        setattr(proj, a, tb.to(v.device))
                    elif v is not None:
                        setattr(proj, a, v)  # e.g. the symmetric zero point (an int)
    logger.debug("expert parallel: gathered %d remote experts on rank 0", sum(o != 0 for o in plan.owner))
