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
2. send each token once to every rank that owns one of its experts (:mod:`.expert_exchange`);
3. the owner runs its experts on the rows it received, from every rank, and sums their weighted outputs per token;
4. send the sums back and add the ranks' parts on the token's rank.

The backward sends the output gradients to the owners and the input gradients back the same way. An expert's weight
gradient then sums the contributions of every rank's tokens, which is what the data-parallel all-reduce gives the
replicated weights: the experts are left out of that all-reduce. Experts that are more than matrix products (hooks,
biases, activation quantization) take the general path: one row per (token, expert) pair, weighted on the token's rank.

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

from auto_round.algorithms.quantization.block_ap.expert_exchange import Owners, exchange, make_route
from auto_round.algorithms.quantization.block_ap.kernels import joined_silu_glu, silu_glu
from auto_round.utils import logger


@dataclass
class EPPlan:
    """Which rank owns which expert of one MoE layer."""

    owner: list[int]
    rank: int
    world: int
    group: object = None
    owner_dev: dict = field(default_factory=dict)  # device -> owner as an int64 tensor
    owners: Owners = None  # the same for the exchange of one row per token and rank
    tokens_sent: int = 0  # routed rows this rank sent (statistics)
    tokens_computed: int = 0  # rows this rank's experts computed

    def __post_init__(self):
        self.owners = Owners(self.owner, self.rank, self.world, self.group)
        self.local = [e for e, o in enumerate(self.owner) if o == self.rank]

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
    names = ("gate_proj", "up_proj", "down_proj")
    return [
        (n, c)
        for n, c in expert.named_children()
        if isinstance(getattr(c, "weight", None), torch.Tensor) or (n in names and hasattr(c, "orig_layer"))
    ]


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


def _experts_mid(module: nn.Module, parts: list[torch.Tensor], gated: bool) -> torch.Tensor:
    """The input of down_proj from the outputs of up_proj (``[up]``) or, ``gated``, of gate_proj and up_proj
    (``[gate, up]``, or both side by side in one tensor); row by row, so rows of several experts go through together."""
    if not gated:
        return module.act_fn(parts[0])
    if hasattr(module, "_apply_gate"):
        return module._apply_gate(parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1))
    if type(module.act_fn).__name__ in ("SiLU", "SiLUActivation"):
        return joined_silu_glu(parts[0]) if len(parts) == 1 else silu_glu(*parts)
    gate, up = parts[0].chunk(2, dim=-1) if len(parts) == 1 else parts
    return module.act_fn(gate) * up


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


def _accumulate(wrappers: tuple, gbuf: torch.Tensor, gy: torch.Tensor, x: torch.Tensor) -> None:
    """Add ``gy.T @ x`` to the wrappers' fp32 weight gradient, as ``CachedQLinear.backward`` does."""
    if wrappers[0]._accum_fresh:
        torch.mm(gy.t(), x, out_dtype=torch.float32, out=gbuf)
        for wrapper in wrappers:
            wrapper._accum_fresh = False
    else:
        torch.addmm(gbuf, gy.t(), x, out_dtype=torch.float32, out=gbuf)


def _joined(gate: nn.Module, up: nn.Module):
    """``(weight, gradient buffer)`` of an expert's gate_proj and up_proj as one matrix each, when they lie next to each
    other in an :class:`ExpertStack`, else ``None``: both take the same rows, so one matrix product serves both."""
    if not (getattr(gate, "_cached", False) and getattr(up, "_cached", False)):
        return None
    if gate._pair is None or gate._pair[0] is not gate._wq:
        for a, b in ((gate._wq, up._wq), (gate._gbuf, up._gbuf)):
            if a.shape != b.shape or b.data_ptr() != a.data_ptr() + a.nbytes or not a.is_contiguous():
                return None
        n, h = gate._wq.shape
        both = [t.as_strided((2 * n, h), (h, 1), t.storage_offset()) for t in (gate._wq, gate._gbuf)]
        gate._pair = (gate._wq, *both)
    return gate._pair[1:]


def _inner_products(experts: list[nn.Module]) -> list[list[tuple]]:
    """What the experts' rows are multiplied with before the activation: a list per part (gate and up joined, or each
    on its own, or only up) of ``(weight, gradient buffer, wrappers)`` per expert."""
    names = [n for n in ("gate_proj", "up_proj") if hasattr(experts[0], n)]
    if len(names) == 2:
        pairs = [_joined(e.gate_proj, e.up_proj) for e in experts]
        if all(p is not None for p in pairs):
            return [[(*p, (e.gate_proj, e.up_proj)) for p, e in zip(pairs, experts)]]
    layers = [[getattr(e, n) for e in experts] for n in names]
    return [[(_plain_weight(m), getattr(m, "_gbuf", None), (m,)) for m in part] for part in layers]


def _grouped_forward(module: nn.Module, experts: list[nn.Module], rows: torch.Tensor, counts: list[int]):
    """The experts on rows sorted by expert (in the weights' dtype): ``(outputs, what the backward needs)``. The values
    are those of :func:`_expert_mlp` per expert, the activation runs on many experts' rows at once."""
    inner = _inner_products(experts)
    gated = hasattr(experts[0], "gate_proj")
    down = [_plain_weight(e.down_proj) for e in experts]
    parts = []
    for products in inner:
        out = rows.new_empty(rows.shape[0], products[0][0].shape[0])
        for xe, oe, (w, _, _) in zip(rows.split(counts), out.split(counts), products):
            torch.mm(xe, w.t(), out=oe)
        parts.append(out)
    # whole experts, MID_ROWS rows or more at a time
    chunks, first, n_rows, start = [], 0, 0, 0
    for k, c in enumerate(counts):
        n_rows += c
        if n_rows >= MID_ROWS or k == len(counts) - 1:
            chunks.append((first, k + 1, start, start + n_rows))
            first, start, n_rows = k + 1, start + n_rows, 0
    y = rows.new_empty(rows.shape[0], down[0].shape[0])
    for a, b, lo, hi in chunks:
        mid = _experts_mid(module, [p[lo:hi] for p in parts], gated).to(rows.dtype)
        sizes = counts[a:b]
        for me, ye, w in zip(mid.split(sizes), y[lo:hi].split(sizes), down[a:b]):
            torch.mm(me, w.t(), out=ye)
    return y, (rows, parts, (module, experts, counts, inner, chunks, gated))


def _grouped_backward(saved, gy: torch.Tensor) -> torch.Tensor:
    """The gradient of the rows; the weights' is added to the wrappers. The activation is recomputed."""
    rows, parts, (module, experts, counts, inner, chunks, gated) = saved
    gx = torch.zeros_like(rows) if len(inner) > 1 else torch.empty_like(rows)
    for a, b, lo, hi in chunks:
        sizes = counts[a:b]
        with torch.enable_grad():
            leaves = [p[lo:hi].detach().requires_grad_(True) for p in parts]
            mid = _experts_mid(module, leaves, gated).to(rows.dtype)
        gmid = torch.empty_like(mid)
        for e, ge, me, oe in zip(experts[a:b], gy[lo:hi].split(sizes), mid.detach().split(sizes), gmid.split(sizes)):
            torch.mm(ge, e.down_proj._wq, out=oe)
            _accumulate((e.down_proj,), e.down_proj._gbuf, ge, me)
        for products, g in zip(inner, torch.autograd.grad(mid, leaves, gmid)):
            pieces = zip(g.split(sizes), rows[lo:hi].split(sizes), gx[lo:hi].split(sizes))
            for (w, gbuf, wrappers), (ge, xe, oe) in zip(products[a:b], pieces):
                if len(inner) > 1:
                    torch.addmm(oe, ge, w, out=oe)
                else:
                    torch.mm(ge, w, out=oe)
                _accumulate(wrappers, gbuf, ge, xe)
    return gx


class _GroupedExperts(torch.autograd.Function):
    """All of a rank's experts on rows sorted by expert, as one node of the graph, where autograd would see ~10 per
    expert. ``anchor`` makes autograd call the backward when ``x`` needs no gradient."""

    @staticmethod
    def forward(ctx, x, anchor, module, experts, counts):
        y, (rows, parts, call) = _grouped_forward(
            module, experts, x.to(_plain_weight(experts[0].down_proj).dtype), counts
        )
        ctx.save_for_backward(rows, *parts)
        ctx.call = (call, x.dtype)
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, gy):
        rows, *parts = ctx.saved_tensors
        call, x_dtype = ctx.call
        gx = _grouped_backward((rows, parts, call), gy.to(rows.dtype))
        return gx.to(x_dtype), None, None, None, None


class _BlockExperts:
    """This rank's experts of a MoE layer for :func:`.expert_exchange.exchange`."""

    def __init__(self, module: nn.Module, local: list[int], dtype: torch.dtype, anchor):
        self.module, self.local, self.dtype, self.anchor = module, local, dtype, anchor

    def run(self, rows, ids, counts, grad):
        if not ids:
            return rows.new_empty(0, rows.shape[1]), (rows, None, None)
        return _grouped_forward(self.module, [getattr(self.module, str(self.local[i])) for i in ids], rows, counts)

    def run_backward(self, saved, gy):
        return _grouped_backward(saved, gy) if saved[2] is not None else saved[0]


def _block_experts(module: nn.Module, plan: EPPlan) -> _BlockExperts | None:
    """The rank's experts when all of them are plain matrix products (the same answer on every rank), else ``None``."""
    layers = [m for e in plan.local for n, m in _projections(getattr(module, str(e)))]
    if not layers or not _groupable(layers):
        return None
    anchor = layers[0].weight_param() if getattr(layers[0], "_cached", False) else None
    return _BlockExperts(module, plan.local, _plain_weight(layers[0]).dtype, anchor)


def _groupable(layers: list[nn.Module]) -> bool:
    cached = [getattr(layer, "_cached", False) for layer in layers]
    if any(cached) != all(cached):
        return False
    weights = [_plain_weight(layer) for layer in layers]
    return all(w is not None for w in weights) and len({w.dtype for w in weights}) == 1


def _grouped_experts(module: nn.Module, experts: list[nn.Module], xs: torch.Tensor, counts: list[int]):
    """:class:`_GroupedExperts` on the rows, or ``None`` when a projection is more than a matrix product."""
    layers = [getattr(e, n) for e in experts for n in ("gate_proj", "up_proj", "down_proj") if hasattr(e, n)]
    if not _groupable(layers):
        return None
    anchor = layers[0].weight_param() if getattr(layers[0], "_cached", False) else None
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

    experts = _block_experts(module, plan)
    if experts is not None:  # one row per token and rank
        route = make_route(idx, plan.owners)
        plan.tokens_sent += sum(route.send)
        plan.tokens_computed += route.pairs
        return exchange(hs, wts, route, experts, experts.anchor, part_dtype=experts.dtype).view(shape)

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
