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
"""The rows of expert parallel, one per token and rank.

Every rank owns some of a MoE layer's experts and holds the tokens of its own samples. A token that routes to ``k``
experts could travel ``k`` times (once per expert) in each of the four exchanges of a step: its hidden state to the
experts, their outputs back, and the gradients of both. On few ranks most of these are copies for the same rank: with 8
experts per token and 3 ranks a token goes to 1.9 other ranks, not to 5.3 other experts.

Here a token's hidden state goes once to each rank that owns one of its experts, with the ids and the routing weights of
its experts there. That rank sums its experts' outputs for the token, weighted, in fp32 and returns one row; the token's
rank adds the ranks' parts. The backward runs the same way: one row per token and rank for the outputs' gradient, one
for the hidden state's. All sums run in a fixed order (no atomics), so equal inputs give equal bits.

:func:`exchange` is the whole layer as one autograd node. ``experts`` computes the rank's own experts, in its ``dtype``,
on rows sorted by expert: ``run(rows, ids, counts, grad) -> (outputs, saved)`` and ``run_backward(saved, gradient) ->
gradient of the rows`` (which also takes care of the weights' gradients).
"""

from __future__ import annotations

import dataclasses

import torch
import torch.distributed as dist

try:  # pragma: no cover - import guard
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _fold_kernel(Y, AT, W, OUT, R, K, H, WEIGHTED: tl.constexpr, BLOCK: tl.constexpr):
        """OUT[r] = sum over k of W[r, k] * Y[AT[r, k]] (AT < 0: nothing), in fp32, k ascending."""
        r = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for k in range(0, K):
            at = tl.load(AT + r * K + k).to(tl.int64)
            y = tl.load(Y + tl.maximum(at, 0) * H + h, mask=(h < H) & (at >= 0), other=0.0).to(tl.float32)
            if WEIGHTED:
                y = y * tl.load(W + r * K + k).to(tl.float32)
            acc += y
        tl.store(OUT + r * H + h, acc.to(OUT.dtype.element_ty), mask=h < H)

    @triton.jit
    def _spread_kernel(G, ROW, W, Y, OUT, DOT, H, BLOCK: tl.constexpr):
        """OUT[p] = W[p] * G[ROW[p]] and DOT[p] = G[ROW[p]] . Y[p]."""
        p = tl.program_id(0).to(tl.int64)
        row = tl.load(ROW + p).to(tl.int64)
        w = tl.load(W + p).to(tl.float32)
        dot = 0.0
        for start in range(0, H, BLOCK):
            h = start + tl.arange(0, BLOCK)
            g = tl.load(G + row * H + h, mask=h < H, other=0.0).to(tl.float32)
            y = tl.load(Y + p * H + h, mask=h < H, other=0.0).to(tl.float32)
            tl.store(OUT + p * H + h, (g * w).to(OUT.dtype.element_ty), mask=h < H)
            dot += tl.sum(g * y, axis=0)
        tl.store(DOT + p, dot)


def fold(y: torch.Tensor, at: torch.Tensor, w: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor:
    """``out[r] = sum_k w[r, k] y[at[r, k]]`` over the ``k`` with ``at[r, k] >= 0``: added in fp32, ``k`` ascending."""
    R, K = at.shape
    H = y.shape[1]
    out = torch.empty((R, H), dtype=dtype, device=y.device)
    if R == 0 or y.shape[0] == 0:
        return out.zero_()
    if HAS_TRITON and y.is_cuda:
        block = min(4096, triton.next_power_of_2(H))
        _fold_kernel[(R, triton.cdiv(H, block))](
            y, at, at if w is None else w, out, R, K, H, WEIGHTED=w is not None, BLOCK=block, num_warps=4
        )
        return out
    wide = torch.promote_types(y.dtype, torch.float32)
    acc = torch.zeros((R, H), dtype=wide, device=y.device)
    for k in range(K):
        part = y.index_select(0, at[:, k].clamp_min(0).long()).to(wide)
        if w is not None:
            part = part * w[:, k : k + 1].to(wide)
        acc += part * (at[:, k : k + 1] >= 0)
    return out.copy_(acc)


def _spread(g: torch.Tensor, row: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradient of each expert's output (its token's gradient times the routing weight) and of each weight."""
    P, H = y.shape
    if HAS_TRITON and g.is_cuda and P:
        out = torch.empty((P, H), dtype=y.dtype, device=g.device)
        dot = torch.empty((P,), dtype=torch.float32, device=g.device)
        block = min(4096, triton.next_power_of_2(H))
        _spread_kernel[(P,)](g, row, w, y, out, dot, H, BLOCK=block, num_warps=4)
        return out, dot
    wide = torch.promote_types(y.dtype, torch.float32)
    rows = g.index_select(0, row.long()).to(wide)
    return (rows * w.to(wide).unsqueeze(-1)).to(y.dtype), (rows * y.to(wide)).sum(-1)


class Owners:
    """Which rank owns which expert, and the number of each expert among its owner's."""

    def __init__(self, owner: list[int], rank: int, world: int, group=None):
        seen = [0] * world
        self.numbers = []
        for r in owner:
            self.numbers.append(seen[r])
            seen[r] += 1
        self.owner, self.rank, self.world, self.group = list(owner), rank, world, group
        self._on: dict = {}

    def on(self, device) -> tuple[torch.Tensor, torch.Tensor]:
        key = str(device)
        if key not in self._on:
            self._on[key] = tuple(torch.tensor(v, dtype=torch.int64, device=device) for v in (self.owner, self.numbers))
        return self._on[key]


@dataclasses.dataclass
class Route:
    """Where the tokens of a forward go. ``ids``: the experts with rows (own numbering), ``counts``: how many."""

    tokens: int
    top_k: int
    world: int
    group: object
    send: list[int]  # rows to each rank
    recv: list[int]  # rows from each rank
    token: torch.Tensor  # [sent rows] the token of each row, by rank, then by token
    parts: torch.Tensor  # [tokens, world] the sent row of a token for each rank, -1 where it has no expert
    slot: torch.Tensor  # [sent rows, top_k] 1 where the row's rank owns that expert of the token
    at: torch.Tensor  # [received rows, top_k] the position of each expert's output among the rows sorted by expert
    order: torch.Tensor  # [pairs] the (row, slot) of each of those positions, flat
    row: torch.Tensor  # [pairs] its row
    ids: list[int]
    counts: list[int]

    @property
    def pairs(self) -> int:
        return sum(self.counts)

    def forth(self, x: torch.Tensor) -> torch.Tensor:
        """Rows of this rank's tokens to the ranks of their experts."""
        return _all_to_all(x, self.send, self.recv, self.group)

    def back(self, y: torch.Tensor) -> torch.Tensor:
        return _all_to_all(y, self.recv, self.send, self.group)


def _all_to_all(x: torch.Tensor, send: list[int], recv: list[int], group) -> torch.Tensor:
    if len(send) == 1:
        return x
    out = x.new_empty((sum(recv),) + tuple(x.shape[1:]))
    dist.all_to_all_single(out, x.contiguous(), recv, send, group=group)
    return out


@torch.no_grad()
def make_route(top_k_index: torch.Tensor, owners: Owners) -> Route:
    """The :class:`Route` of ``top_k_index`` [tokens, k]. Every rank calls this; one host sync."""
    world, group = owners.world, owners.group
    owner, local = owners.on(top_k_index.device)
    eid = top_k_index.long()
    T, K = eid.shape
    dev, E = eid.device, owner.shape[0]
    own = owner[eid]
    has = torch.zeros((T, world), dtype=torch.bool, device=dev).scatter_(1, own, True)
    # what every rank gets from this one: its rows, then the rows of each expert
    counts = torch.zeros((world, E + 1), dtype=torch.int64, device=dev)
    counts[:, 0] = has.sum(0)
    counts.view(-1).index_add_(0, (own * (E + 1) + 1 + eid).view(-1), torch.ones(T * K, dtype=torch.int64, device=dev))
    got = counts
    if world > 1:
        got = torch.empty_like(counts)
        dist.all_to_all_single(got, counts, group=group)
    table = torch.cat([counts[:, 0], got[:, 0], got[:, 1:].sum(0)]).tolist()  # the one host sync
    send, recv, per_expert = table[:world], table[world : 2 * world], table[2 * world :]
    n_send, n_recv = sum(send), sum(recv)

    flat = has.t().reshape(-1)
    where = torch.nonzero_static(flat, size=n_send).view(-1)  # by rank, then by token
    token = where % max(1, T)
    parts = torch.full((world * T,), -1, dtype=torch.int32, device=dev)
    parts[where] = torch.arange(n_send, dtype=torch.int32, device=dev)
    parts = parts.view(world, T).t().contiguous()
    slot = own[token] == (where // max(1, T)).unsqueeze(1)
    ids = torch.where(slot, local[eid[token]], -1).to(torch.int32)  # [sent rows, k]

    ids = _all_to_all(ids, send, recv, group)
    pairs = sum(per_expert)
    key = torch.where(ids < 0, E, ids).view(-1)
    order = torch.sort(key, stable=True).indices[:pairs]
    at = torch.full((n_recv * K,), -1, dtype=torch.int32, device=dev)
    at[order] = torch.arange(pairs, dtype=torch.int32, device=dev)
    mine = sorted((owners.numbers[e], n) for e, n in enumerate(per_expert) if n)
    return Route(
        tokens=T,
        top_k=K,
        world=world,
        group=group,
        send=send,
        recv=recv,
        token=token,
        parts=parts,
        slot=slot,
        at=at.view(n_recv, K),
        order=order,
        row=torch.div(order, max(1, K), rounding_mode="floor").to(torch.int32),
        ids=[i for i, _ in mine],
        counts=[n for _, n in mine],
    )


class _Exchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hs, weights, anchor, route, experts, part_dtype):
        grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        rows = route.forth(hs.index_select(0, route.token).to(experts.dtype))
        wide = torch.promote_types(weights.dtype, torch.float32)
        table = route.forth(weights.index_select(0, route.token).to(wide) * route.slot)  # [received rows, k]
        xs = rows.index_select(0, route.row)
        ys, saved = experts.run(xs, route.ids, route.counts, grad)
        part = fold(ys, route.at, table, part_dtype)
        out = fold(route.back(part), route.parts, None, hs.dtype)
        if grad:
            ctx.save_for_backward(ys, table.view(-1).index_select(0, route.order))
            ctx.call = (route, experts, saved, hs.dtype, weights.dtype)
        return out

    @staticmethod
    def backward(ctx, gout):
        ys, w = ctx.saved_tensors
        route, experts, saved, h_dtype, w_dtype = ctx.call
        g = route.forth(gout.index_select(0, route.token).to(ys.dtype))
        gy, dot = _spread(g, route.row, w, ys)
        gxs = experts.run_backward(saved, gy)
        ghs = gw = None
        if ctx.needs_input_grad[0]:
            ghs = fold(route.back(fold(gxs, route.at, None, ys.dtype)), route.parts, None, h_dtype)
        if ctx.needs_input_grad[1]:
            table = torch.zeros((route.at.numel(),), dtype=dot.dtype, device=dot.device)
            table[route.order] = dot
            gw = fold(route.back(table.view(route.at.shape)), route.parts, None, w_dtype)
        ctx.call = None
        return ghs, gw, None, None, None, None


def exchange(hs, weights, route: Route, experts, anchor=None, part_dtype=torch.float32) -> torch.Tensor:
    """The routed experts' output [tokens, hidden] of this rank's tokens ``hs`` with the routing weights ``weights``
    [tokens, k]. ``anchor``: a tensor that needs a gradient, so that the backward runs when ``hs`` needs none.
    ``part_dtype``: how a rank's part of a token's output travels (its fp32 sum, or rounded once to bf16)."""
    return _Exchange.apply(hs, weights, anchor, route, experts, part_dtype)
