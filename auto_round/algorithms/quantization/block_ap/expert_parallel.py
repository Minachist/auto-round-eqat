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


def _experts_mid(module: nn.Module, parts: list[torch.Tensor]) -> torch.Tensor:
    """The input of down_proj from the outputs of up_proj (``[up]``) or of gate_proj and up_proj (``[gate, up]``);
    row by row, so rows of several experts go through together."""
    if len(parts) == 1:
        return module.act_fn(parts[0])
    if hasattr(module, "_apply_gate"):
        return module._apply_gate(torch.cat(parts, dim=-1))
    return module.act_fn(parts[0]) * parts[1]


def _plain_weight(layer: nn.Module):
    """The weight of a projection that is a matrix product and nothing else (a cached Block-AP wrapper, or a bare
    ``nn.Linear`` when no gradient is wanted), else ``None``."""
    if getattr(layer, "_cached", False):
        return layer._wq if layer.orig_layer.bias is None else None
    if type(layer) is not nn.Linear or layer.bias is not None or torch.is_grad_enabled():
        return None
    if layer._forward_hooks or layer._forward_pre_hooks or "forward" in layer.__dict__:
        return None
    return layer.weight


#: Rows whose activations are computed together (fp32 temporaries of the activation function).
MID_ROWS = 8192


def _accumulate(wrapper: nn.Module, gy: torch.Tensor, x: torch.Tensor) -> None:
    """Add ``gy.T @ x`` to the wrapper's fp32 weight gradient, as ``CachedQLinear.backward`` does."""
    if wrapper._accum_fresh:
        torch.mm(gy.t(), x, out_dtype=torch.float32, out=wrapper._gbuf)
        wrapper._accum_fresh = False
    else:
        torch.addmm(wrapper._gbuf, gy.t(), x, out_dtype=torch.float32, out=wrapper._gbuf)


class _GroupedExperts(torch.autograd.Function):
    """All of a rank's experts on rows sorted by expert, as one node of the graph.

    The values are those of :func:`_expert_mlp` per expert. The activation runs on many experts' rows at once and
    autograd sees one function instead of ~10 per expert, which is what the launches of a step were spent on. Kept
    for the backward are the inputs and the outputs of up_proj (and gate_proj); the activation is recomputed.
    ``anchor`` makes autograd call the backward when ``x`` needs no gradient.
    """

    @staticmethod
    def forward(ctx, x, anchor, module, experts, counts):
        inner = [n for n in ("gate_proj", "up_proj") if hasattr(experts[0], n)]
        weights = {n: [_plain_weight(getattr(e, n)) for e in experts] for n in inner + ["down_proj"]}
        dtype = weights["down_proj"][0].dtype
        rows = x.to(dtype)
        parts = []
        for n in inner:
            out = rows.new_empty(rows.shape[0], weights[n][0].shape[0])
            for xe, oe, w in zip(rows.split(counts), out.split(counts), weights[n]):
                torch.mm(xe, w.t(), out=oe)
            parts.append(out)
        # whole experts, MID_ROWS rows or more at a time
        chunks, first, n_rows, start = [], 0, 0, 0
        for k, c in enumerate(counts):
            n_rows += c
            if n_rows >= MID_ROWS or k == len(counts) - 1:
                chunks.append((first, k + 1, start, start + n_rows))
                first, start, n_rows = k + 1, start + n_rows, 0
        y = rows.new_empty(rows.shape[0], weights["down_proj"][0].shape[0])
        for a, b, lo, hi in chunks:
            mid = _experts_mid(module, [p[lo:hi] for p in parts]).to(dtype)
            sizes = counts[a:b]
            for me, ye, w in zip(mid.split(sizes), y[lo:hi].split(sizes), weights["down_proj"][a:b]):
                torch.mm(me, w.t(), out=ye)
        ctx.save_for_backward(rows, *parts)
        ctx.call = (module, experts, counts, inner, chunks, x.dtype)
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, gy):
        rows, *parts = ctx.saved_tensors
        module, experts, counts, inner, chunks, x_dtype = ctx.call
        gy = gy.to(rows.dtype)
        gx = torch.zeros_like(rows) if len(inner) > 1 else torch.empty_like(rows)
        for a, b, lo, hi in chunks:
            sizes = counts[a:b]
            with torch.enable_grad():
                leaves = [p[lo:hi].detach().requires_grad_(True) for p in parts]
                mid = _experts_mid(module, leaves).to(rows.dtype)
            gmid = torch.empty_like(mid)
            for e, ge, me, oe in zip(experts[a:b], gy[lo:hi].split(sizes), mid.detach().split(sizes), gmid.split(sizes)):
                torch.mm(ge, e.down_proj._wq, out=oe)
                _accumulate(e.down_proj, ge, me)
            for n, g in zip(inner, torch.autograd.grad(mid, leaves, gmid)):
                for e, ge, xe, oe in zip(experts[a:b], g.split(sizes), rows[lo:hi].split(sizes), gx[lo:hi].split(sizes)):
                    layer = getattr(e, n)
                    if len(inner) > 1:
                        oe.add_(ge @ layer._wq)
                    else:
                        torch.mm(ge, layer._wq, out=oe)
                    _accumulate(layer, ge, xe)
        return gx.to(x_dtype), None, None, None, None


def _grouped_experts(module: nn.Module, experts: list[nn.Module], xs: torch.Tensor, counts: list[int]):
    """:class:`_GroupedExperts` on the rows, or ``None`` when a projection is more than a matrix product."""
    layers = [getattr(e, n) for e in experts for n in ("gate_proj", "up_proj", "down_proj") if hasattr(e, n)]
    cached = [getattr(layer, "_cached", False) for layer in layers]
    if any(cached) != all(cached) or any(_plain_weight(layer) is None for layer in layers):
        return None
    if len({layer._wq.dtype if c else layer.weight.dtype for layer, c in zip(layers, cached)}) > 1:
        return None
    anchor = layers[0].weight_param() if cached[0] else None
    return _GroupedExperts.apply(xs, anchor, module, experts, counts)


def _local_experts(module: nn.Module, x: torch.Tensor, eid: torch.Tensor, plan: EPPlan) -> torch.Tensor:
    """Run this rank's experts on the rows it received (any order of expert ids)."""
    if x.shape[0] == 0:
        # keep the graph connected so the backward exchange still runs on this rank
        return x * 0
    eid_sorted, perm = torch.sort(eid, stable=True)
    ids, counts = torch.unique_consecutive(eid_sorted, return_counts=True)
    ids, counts = ids.tolist(), counts.tolist()  # host sync (one per layer, as the grouped path)
    xs = x.index_select(0, perm)
    for e in ids:
        if plan.owner[e] != plan.rank:
            raise RuntimeError(
                f"expert parallel: rank {plan.rank} received rows for expert {e} of rank {plan.owner[e]}"
            )
    experts = [getattr(module, str(e)) for e in ids]
    ys = _grouped_experts(module, experts, xs, counts)
    if ys is None:
        ys = torch.cat([_expert_mlp(module, e, r).to(x.dtype) for e, r in zip(experts, xs.split(counts))], dim=0)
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


def pack_rows(lengths: list[int], cap: int) -> list[list[int]]:
    """Positions of ``lengths`` in as few packs of at most ``cap`` tokens as first-fit decreasing finds (a longer row
    is a pack of its own)."""
    packs = []
    for j in sorted(range(len(lengths)), key=lambda j: -lengths[j]):
        for pack in packs:
            if sum(lengths[i] for i in pack) + lengths[j] <= cap:
                pack.append(j)
                break
        else:
            packs.append([j])
    return packs


def split_packs(packs: list[list[int]], n: int) -> list[list[int]]:
    """``packs`` split up until there are ``n`` (every rank runs the forwards of the rank that needs the most)."""
    packs = [list(p) for p in packs]
    while len(packs) < n:
        big = max(packs, key=len)
        if len(big) < 2:
            raise ValueError(f"{sum(map(len, packs))} rows cannot make {n} packs")
        packs.append([big.pop()])
    return packs


def consecutive_packs(lengths_by_rank: list[list[int]], cap: int) -> list[list[int]]:
    """Consecutive positions in packs that hold at most ``cap`` tokens on every rank: the same packs everywhere."""
    packs, used = [], None
    for j, row in enumerate(zip(*lengths_by_rank)):
        if used is not None and max(u + n for u, n in zip(used, row)) <= cap:
            packs[-1].append(j)
            used = [u + n for u, n in zip(used, row)]
        else:
            packs.append([j])
            used = list(row)
    return packs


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


def gather_ints(values: list[int], device, group=None) -> list[list[int]]:
    """Every rank's ``values`` (the same count on each), by rank."""
    t = torch.tensor(values, dtype=torch.int64, device=device)
    out = [torch.empty_like(t) for _ in range(dist.get_world_size(group))]
    dist.all_gather(out, t, group=group)
    return [o.tolist() for o in out]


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
