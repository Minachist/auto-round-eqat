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
"""The routed experts of a stage 2 (E2E-QP) student: fixed integers, trained scales, expert parallel.

The experts of a rank are dequantized :data:`EXPERT_STACK` at a time by one kernel, their activation runs at once, and
their scales' gradient comes from one kernel, so a layer launches a few kernels per stack and one matrix product per
expert and projection. The rows travel once per token and rank (:mod:`..block_ap.expert_exchange`).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from auto_round.algorithms.quantization.block_ap.expert_exchange import Owners, exchange, make_route
from auto_round.utils import logger

#: experts dequantized by one kernel launch
EXPERT_STACK = 32


class ScaleExperts(nn.Module):
    """One MoE layer's routed experts; expert ``e`` and its integers and scales live on rank ``e % world`` alone.

    An expert is ``down(mid(inner projections of x, side by side))``: ``inner`` 1 (up) or 2 (gate, up), every projection
    with ``hidden * inter`` weights of ``bits`` bits in groups of ``gs``, symmetric. ``packed`` [inner + 1, own experts,
    bytes] and ``s_slot`` [inner + 1, own experts, groups] are set for each use (``cur_layer`` says which layer's); the
    gradient with respect to log|s| is added to ``store.e_grad[cur_layer]``, shaped as ``s_slot``.

    ``routes``: a dict that remembers the route of each forward while ``routes_mode`` is "record" and gives it back,
    in order, while it is "replay": a backward that recomputes the layer takes the same way without a sort, an exchange
    of counts or a host sync.
    """

    routes: dict = {}
    routes_mode: str | None = None

    def __init__(
        self, layer_idx, num_experts, hidden, inter, inner, mid, store, bits, gs, rank, world, device, group=None
    ):
        super().__init__()
        self.layer_idx = self.cur_layer = layer_idx
        self.bits, self.gs = int(bits), int(gs)
        self.cbits = 2 if bits <= 2 else 4 if bits <= 4 else 8
        self.num_experts, self.hidden, self.inter, self.inner = num_experts, hidden, inter, inner
        self.mid = mid
        self.owners = Owners([e % world for e in range(num_experts)], rank, world, group)
        self.n_own = len(range(rank, num_experts, world))
        self.store = store  # the training state (theta / sign / grad) lives in the student, across layers
        self.packed = self.s_slot = None
        self.shape = ((inter, hidden),) * inner + ((hidden, inter),)  # [out, in] of every projection
        from auto_round.algorithms.quantization.e2e_qp.qwen4_moe import zoff_for

        n = min(EXPERT_STACK, self.n_own)
        self.zoff = [zoff_for((n * o, i // self.gs), 2 ** (self.bits - 1)) for o, i in self.shape]
        self.dtype = torch.bfloat16
        self.anchor = torch.zeros((), device=device, requires_grad=True)

    @property
    def grad(self):
        return self.store.e_grad

    @staticmethod
    def stacks(ids, counts):
        """(first expert of the stack, its experts with rows as positions in it, their row counts, rows lo..hi)."""
        out, lo = [], 0
        for l, c in zip(ids, counts):
            a = l // EXPERT_STACK * EXPERT_STACK
            if not out or out[-1][0] != a:
                out.append([a, [], [], lo, lo])
            out[-1][1].append(l - a)
            out[-1][2].append(c)
            lo += c
            out[-1][4] = lo
        return out

    def _stack(self, p, a):
        n = min(EXPERT_STACK, self.n_own - a)
        o, i = self.shape[p]
        return n, o, i, self.packed[p, a : a + n].view(n * o, i * self.cbits // 8), self.zoff[p][: n * o]

    def stack_weights(self, p, a, dtype, out=None, rows=None):
        """[n, out, in]: projection ``p`` of the experts a .. a + n - 1."""
        from auto_round.algorithms.quantization.block_ap import kernels as K

        n, o, i, packed, zoff = self._stack(p, a)
        s = self.s_slot[p, a : a + n].view(n * o, -1)
        w = K.dq_forward(packed, zoff, s, self.cbits, self.gs, i, out_dtype=dtype, out=out, rows=rows)
        return w.view(n, o, i) if out is None else w

    def add_scale_grad(self, p, a, gw, rows=None):
        """Adds the gradient with respect to log|s| that the weight gradient ``gw`` of a stack gives."""
        from auto_round.algorithms.quantization.block_ap import kernels as K

        n, o, i, packed, zoff = self._stack(p, a)
        g = K.dq_backward(gw, packed, zoff, self.cbits, self.gs, i, rows=rows)
        self.grad[self.cur_layer][p, a : a + n].addcmul_(g.view(n, -1), self.s_slot[p, a : a + n])

    # The inner projections of an expert lie next to each other, one matrix [inner * inter, hidden]: they take the same
    # rows, so one matrix product serves them all.
    def _inner(self, a, buffer):
        """Per inner projection: (its number, the part of ``buffer`` its rows start at, how they are spread)."""
        inter = self.inter
        flat = buffer.view(-1, self.hidden)
        return [(p, flat[p * inter :], (inter, (self.inner - 1) * inter)) for p in range(self.inner)]

    def inner_weights(self, a, dtype):
        """[n, inner * inter, hidden]: the inner projections of the experts a .. a + n - 1."""
        n = min(EXPERT_STACK, self.n_own - a)
        w = torch.empty(n, self.inner * self.inter, self.hidden, dtype=dtype, device=self.packed.device)
        for p, part, rows in self._inner(a, w):
            self.stack_weights(p, a, dtype, out=part, rows=rows)
        return w

    @staticmethod
    def _weight_grads(w, experts):
        """A gradient buffer for a stack's weights: zero for the experts without rows, the others' is written whole."""
        gw = torch.empty(w.shape, dtype=torch.float32, device=w.device)
        for l in set(range(w.shape[0])).difference(experts):
            gw[l].zero_()
        return gw

    # ---- the exchange's protocol
    def run(self, xs, ids, counts, grad):
        out = xs.new_empty(xs.shape)
        up = xs.new_empty(xs.shape[0], self.inner * self.inter)
        for a, experts, sizes, lo, hi in self.stacks(ids, counts):
            w = self.inner_weights(a, xs.dtype)
            for l, x, y in zip(experts, xs[lo:hi].split(sizes), up[lo:hi].split(sizes)):
                torch.mm(x, w[l].t(), out=y)
            del w
            mid = self.mid(up[lo:hi]).to(xs.dtype)
            w = self.stack_weights(self.inner, a, xs.dtype)
            for l, m, y in zip(experts, mid.split(sizes), out[lo:hi].split(sizes)):
                torch.mm(m, w[l].t(), out=y)
            del w
        return out, (xs, up, ids, counts) if grad else None

    def run_backward(self, saved, gy):
        xs, up, ids, counts = saved
        gx = torch.empty_like(xs)
        for a, experts, sizes, lo, hi in self.stacks(ids, counts):
            with torch.enable_grad():
                leaf = up[lo:hi].detach().requires_grad_(True)
                mid = self.mid(leaf).to(xs.dtype)
            gmid = torch.empty_like(mid)
            w = self.stack_weights(self.inner, a, xs.dtype)
            gw = self._weight_grads(w, experts)
            for l, g, m, o in zip(experts, gy[lo:hi].split(sizes), mid.detach().split(sizes), gmid.split(sizes)):
                torch.mm(g, w[l], out=o)
                torch.mm(g.t(), m, out_dtype=torch.float32, out=gw[l])
            self.add_scale_grad(self.inner, a, gw.view(-1, w.shape[-1]))
            del w, gw
            (gu,) = torch.autograd.grad(mid, leaf, gmid)
            w = self.inner_weights(a, xs.dtype)
            gw = self._weight_grads(w, experts)
            for l, g, x, o in zip(experts, gu.split(sizes), xs[lo:hi].split(sizes), gx[lo:hi].split(sizes)):
                torch.mm(g, w[l], out=o)
                torch.mm(g.t(), x, out_dtype=torch.float32, out=gw[l])
            for p, part, rows in self._inner(a, gw):
                self.add_scale_grad(p, a, part, rows=rows)
            del w, gw
        return gx

    def _route(self, top_k_index):
        key = self.cur_layer
        if self.routes_mode == "replay" and self.routes.get(key):
            return self.routes[key].pop(0)
        route = make_route(top_k_index, self.owners)
        if self.routes_mode == "record":
            self.routes.setdefault(key, []).append(route)
        return route

    def forward(self, hidden_states, top_k_index, top_k_weights):
        shape = hidden_states.shape
        k = top_k_index.shape[-1]
        route = self._route(top_k_index.reshape(-1, k))
        weights = top_k_weights.reshape(-1, k)
        states = hidden_states.reshape(-1, shape[-1])
        return exchange(states, weights, route, self, self.anchor, part_dtype=self.dtype).view(shape)


class HostStash:
    """The inputs of the layers of one forward, kept in page-locked host memory until the backward asks for them.
    The copies run on a stream of their own; :meth:`pop` starts the one of the layer below."""

    def __init__(self, device=None):
        self.device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
        self.buf, self.stream = None, torch.cuda.Stream(self.device)
        self.shape, self.n, self.back = None, 0, {}

    def clear(self):
        self.n, self.back = 0, {}

    def _slot(self, i):
        size = math.prod(self.shape)
        return self.buf[i * size : (i + 1) * size].view(self.shape)

    def reserve(self, shape, layers: int):
        """Room for ``layers`` tensors of ``shape`` (BF16)."""
        from auto_round.algorithms.quantization.e2e_qp.qwen4_moe import host_register

        self.clear()
        self.shape, need = tuple(shape), math.prod(shape) * layers
        if self.buf is None or self.buf.numel() < need:
            self.stream.synchronize()
            self.buf = None  # unlocks and frees the smaller one
            self.buf = torch.empty(need, dtype=torch.bfloat16)
            if not host_register(self.buf, until_freed=True):
                logger.warning("E2E-QP stash: %.1f GiB of host memory NOT pinned", need * 2 / 2**30)

    def append(self, h: torch.Tensor):
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self._slot(self.n).copy_(h, non_blocking=True)
        h.record_stream(self.stream)
        self.n += 1

    def _fetch(self, i):
        if i >= 0 and i not in self.back:
            with torch.cuda.stream(self.stream):
                x = self._slot(i).to(self.device, non_blocking=True)
            self.back[i] = (x, self.stream.record_event())

    def pop(self) -> torch.Tensor:
        self.n -= 1
        self._fetch(self.n)
        self._fetch(self.n - 1)
        x, ready = self.back.pop(self.n)
        torch.cuda.current_stream().wait_event(ready)
        x.record_stream(torch.cuda.current_stream())
        return x


def share_rows(rs: list[int], lengths, world: int, cap: int) -> list[list[list[int]]]:
    """The rows ``rs`` in forwards of at most ``cap`` tokens (a longer row runs alone), for ``world`` ranks:
    ``out[f][rank]`` are the rows of forward ``f`` on a rank, never none.

    The ranks wait for each other in every MoE layer, so a forward takes as long as its fullest rank: the rows go,
    longest first, to the emptiest of as few packs as hold them, and packs of about the same size run together.
    ``cap`` 0: one row per forward, in the order of their lengths."""
    rs = sorted(rs, key=lambda r: -int(lengths[r]))
    if len(rs) % world:
        raise ValueError(f"{len(rs)} rows do not split over {world} ranks")
    packs = [[r] for r in rs]
    if cap > 0:
        for n in range(world, len(rs), world):
            tokens, tried = [0] * n, [[] for _ in range(n)]
            for r in rs:
                k = tokens.index(min(tokens))
                tried[k].append(r)
                tokens[k] += int(lengths[r])
            if all(t <= cap or len(p) == 1 for t, p in zip(tokens, tried)):
                packs = sorted(tried, key=lambda p: -sum(int(lengths[r]) for r in p))
                break
    return [packs[f : f + world] for f in range(0, len(packs), world)]
