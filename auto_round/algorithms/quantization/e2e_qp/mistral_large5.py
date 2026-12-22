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
"""Mistral 5 / NemoChonk (`mistral_large5`) for EfficientQAT stage 2 (E2E-QP) and KLD evaluation.

Mirrors `e2e_qp/qwen4_moe.py`, adapted for NemoChonk's architecture:
- 3-stream Wide Residual (`3 * hidden_size`), 40 hybrid decoder layers (GDP + DSA, dense + shortcut latent MoE)
- On-the-fly MXFP4 (E2M1 + UE8M0) dequantization for the streamed reference teacher
- Expert-parallel 2-projection (`up_proj`, `down_proj`) clamped-ReLU2 MoE student streamed via 2 GPU slots
- DSA indexer top-k replay across gradient-checkpointed backward passes
"""

from __future__ import annotations

import concurrent.futures
import gc
import glob
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from auto_round.algorithms.quantization.e2e_qp.qwen4_moe import (
    BF16,
    STE_DTYPE,
    ChunkedKL2,
    QLin,
    Rows,
    TeacherCache,
    ct_codes_to_kernel,
    dequantize_frozen,
    host_register,
    policy_record,
    set_module,
    span,
    write_ckpt,
    zoff_for,
)
from auto_round.modeling.mistral_large5 import (
    MistralLarge5Config,
    MistralLarge5DecoderLayer,
    MistralLarge5Indexer,
    MistralLarge5KeyMapper,
    MistralLarge5RMSNorm,
    WideResidualReadout,
    clamped_relu2,
    dequantize_mxfp4_e8m0,
    parameter_name,
)

PFX = "model."
RANK, WORLD, DEV = 0, 1, None

RECIPE_LR_BITS = {3: 7.52e-4, 4: 2.21e-4, 5: 6.51e-5, 6: 1.92e-5, 8: 1e-5}
LR_DEFAULT = 1e-4
ADAM_EPS_DEFAULT = 1e-7


def log(*a):
    if RANK == 0:
        print(f"[e2e_qp ml5 {time.strftime('%m-%d %H:%M:%S')}]", *a, flush=True)


def init_dist():
    global RANK, WORLD, DEV
    import auto_round.algorithms.quantization.e2e_qp.qwen4_moe as q4

    q4.init_dist()
    RANK, WORLD, DEV = q4.RANK, q4.WORLD, q4.DEV


def barrier():
    if WORLD > 1:
        dist.barrier()


# ------------------------------------------------------------------ weights reader
class ML5Weights:
    """Safetensors reader supporting both HF (`model-*.safetensors`) and Mistral (`consolidated-*.safetensors`).

    Tensors go by the model's parameter names whichever spelling the checkpoint uses (its own, or vLLM's after
    ct_finalize ``rename``); `file_name` gives the name in the files.
    """

    def __init__(self, directory: str, cfg: MistralLarge5Config | None = None):
        from safetensors import safe_open

        self.dir = directory
        self.cfg = cfg
        self.mapper = MistralLarge5KeyMapper(cfg.hybrid_layer_pattern) if cfg is not None else None
        self.where: dict[str, str] = {}
        self.file_name: dict[str, str] = {}
        self.handles: dict[str, object] = {}
        for path in sorted(glob.glob(os.path.join(directory, "*.safetensors"))):
            h = safe_open(path, framework="pt", device="cpu")
            self.handles[path] = h
            for k in h.keys():
                name = parameter_name(k)
                if self.file_name.get(name, k) != k:
                    raise ValueError(f"{directory} holds both {self.file_name[name]} and {k}")
                self.where[name], self.file_name[name] = path, k

    def has_raw(self, key: str) -> bool:
        return key in self.where

    def get_raw(self, key: str) -> torch.Tensor:
        return self.handles[self.where[key]].get_tensor(self.file_name[key])

    def keys(self):
        return self.where.keys()

    def get_model_tensor(
        self, model_key: str, device: torch.device | str = "cpu", dtype: torch.dtype = BF16
    ) -> torch.Tensor:
        """Read a tensor by HF model-side key, auto-mapping Mistral consolidated keys & dequantizing MXFP4."""
        if model_key in self.where:
            return self.get_raw(model_key).to(device=device, dtype=dtype)
        if self.mapper is not None:
            res = self.mapper.resolve(model_key)
            if res is not None:
                wk, sk = res
                if wk in self.where:
                    if sk is not None and sk in self.where:
                        w_u8 = self.get_raw(wk).to(device=device)
                        s_u8 = self.get_raw(sk).to(device=device)
                        return dequantize_mxfp4_e8m0(w_u8, s_u8, out_dtype=dtype)
                    return self.get_raw(wk).to(device=device, dtype=dtype)
        raise KeyError(f"{model_key} not found in {self.dir}")


def load_ml5_config(model_dir: str) -> MistralLarge5Config:
    cfg_path = os.path.join(model_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            d = json.load(f)
        d.pop("quantization_config", None)
        return MistralLarge5Config(**{k: v for k, v in d.items() if k != "transformers_version"})
    params_path = os.path.join(model_dir, "params.json")
    if os.path.exists(params_path):
        return MistralLarge5Config.from_mistral_params(params_path)
    raise FileNotFoundError(f"Neither config.json nor params.json in {model_dir}")


# ------------------------------------------------------------------ indexer replay
class ML5IndexerReplay:
    """The top-k of a recorded forward, given back in the recomputing one. A layer selects once per row, so each key
    holds the results of its calls in order."""

    mode: str | None = None
    cache: dict[int, list[torch.Tensor | None]] = {}

    @classmethod
    def install(cls):
        if getattr(MistralLarge5Indexer.select_topk, "_e2e_replay", False):
            return
        orig = MistralLarge5Indexer.select_topk

        def select_topk(self, hidden_states: torch.Tensor):
            key = getattr(self, "_e2e_key", None)
            if cls.mode == "replay" and key in cls.cache:
                return cls.cache[key].pop(0)
            out = orig(self, hidden_states)
            if cls.mode == "record" and key is not None:
                cls.cache.setdefault(key, []).append(out.detach() if out is not None else None)
            return out

        select_topk._e2e_replay = True
        MistralLarge5Indexer.select_topk = select_topk


def make_layer_skeleton(cfg: MistralLarge5Config, i: int) -> MistralLarge5DecoderLayer:
    with torch.device("meta"):
        layer = MistralLarge5DecoderLayer(cfg, i)
    layer = layer.to(BF16)
    if getattr(layer.mlp, "router_biases", None) is not None:
        # fp32 in the checkpoint and in vLLM: bf16 moves the values enough to change close top-k choices
        layer.mlp.router_biases.data = layer.mlp.router_biases.data.to(torch.float32)
    if getattr(layer.self_attn, "indexer", None) is not None:
        layer.self_attn.indexer._e2e_key = i
    return layer


# ------------------------------------------------------------------ reference teacher
def _reference_cache(model: str, rows: Rows, directory: str, cfg: MistralLarge5Config, create: bool) -> TeacherCache:
    # caches without this entry were computed with the router biases rounded to bf16: they are refused
    extra = {"router_biases": "fp32"}
    return TeacherCache(directory, rows, cfg.hidden_size, model, create=create, ngram=False, extra=extra)


def fill_reference_cache(model: str, rows: Rows, directory: str, chunk_gib: float = 0.0) -> None:
    """Stream the reference NemoChonk model layer-by-layer (dequantizing MXFP4 on GPU) to fill `TeacherCache`."""
    cfg = load_ml5_config(model)
    cache = _reference_cache(model, rows, directory, cfg, create=True)
    if cache.complete():
        log("reference cache is complete already:", directory)
        return
    W = ML5Weights(model, cfg)
    H = cfg.hidden_size * cfg.num_residual_streams

    readout = WideResidualReadout(cfg.num_residual_streams).to(DEV, BF16)
    norm = MistralLarge5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(DEV, BF16)
    with torch.no_grad():
        readout.read_logit.copy_(W.get_model_tensor(PFX + "wide_residual_readout.read_logit", DEV, BF16))
        norm.weight.copy_(W.get_model_tensor(PFX + "norm.weight", DEV, BF16))
    readout.requires_grad_(False)
    norm.requires_grad_(False)

    if chunk_gib > 0:
        cap = int(chunk_gib * 2**30 / (H * 2)) * WORLD
        chunks, a, acc = [], 0, 0
        for r in range(rows.n):
            L_ = int(rows.lengths[r])
            if acc and acc + L_ > cap:
                chunks.append((a, r))
                a, acc = r, 0
            acc += L_
        chunks.append((a, rows.n))
    else:
        chunks = [(0, rows.n)]

    t_all = time.time()
    for c, (a, b) in enumerate(chunks):
        if bool(cache.done[a:b].all()):
            log(f"reference chunk {c + 1}/{len(chunks)} (rows {a}..{b - 1}) is done already")
            continue
        mine = list(range(a + RANK, b, WORLD))
        lens = rows.lengths[mine]
        offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        tokens = int(offs[-1])
        log(
            f"reference chunk {c + 1}/{len(chunks)}: rows {a}..{b - 1}, {int(rows.lengths[a:b].sum())} positions; "
            f"this rank holds {len(mine)} rows / {tokens} positions = {tokens * H * 2 / 2**30:.1f} GiB"
        )
        stash = torch.empty((tokens, H), dtype=BF16)
        reg = host_register(stash)
        emb = W.get_model_tensor(PFX + "embed_tokens.weight", "cpu", BF16)
        for j, r in enumerate(mine):
            stash[offs[j] : offs[j + 1]] = F.embedding(rows.row(r)[0], emb).repeat(1, cfg.num_residual_streams)
        del emb

        def read_layer_raw(i: int):
            # Read raw CPU tensors (MXFP4 stays compact uint8 on CPU, dequantized on GPU!)
            skel = make_layer_skeleton(cfg, i)
            out = {}
            for name, p in skel.named_parameters():
                full = f"{PFX}layers.{i}.{name}"
                if W.has_raw(full):
                    out[name] = (W.get_raw(full), None)
                else:
                    wk, sk = W.mapper.resolve(full)
                    if sk is not None and W.has_raw(sk):
                        out[name] = (W.get_raw(wk), W.get_raw(sk))
                    else:
                        out[name] = (W.get_raw(wk), None)
            return out

        pool = concurrent.futures.ThreadPoolExecutor(1)
        nxt = pool.submit(read_layer_raw, 0)
        t0 = time.time()
        for i in range(cfg.num_hidden_layers):
            tl0 = time.time()
            raw_sd = nxt.result()
            if i + 1 < cfg.num_hidden_layers:
                nxt = pool.submit(read_layer_raw, i + 1)
            layer = make_layer_skeleton(cfg, i)
            layer.to_empty(device=DEV)
            with torch.no_grad():
                for name, p in layer.named_parameters():
                    w_raw, s_raw = raw_sd.pop(name)
                    if s_raw is not None:
                        val = dequantize_mxfp4_e8m0(w_raw.to(DEV), s_raw.to(DEV), out_dtype=BF16)
                    else:
                        val = w_raw.to(DEV, dtype=p.dtype)
                    p.data.copy_(val)
                    p.requires_grad_(False)
            del raw_sd
            layer.eval()
            tload = time.time() - tl0
            with torch.no_grad():
                for j, r in enumerate(mine):
                    h = stash[offs[j] : offs[j + 1]].to(DEV, non_blocking=True).unsqueeze(0)
                    out = layer(h)
                    stash[offs[j] : offs[j + 1]].copy_(out[0], non_blocking=True)
                torch.cuda.synchronize()
            del layer
            gc.collect()
            torch.cuda.empty_cache()
            barrier()
            el = time.time() - t0
            log(
                f"reference chunk {c + 1}/{len(chunks)} layer {i}/{cfg.num_hidden_layers}: load {tload:.1f}s, "
                f"total {time.time() - tl0:.1f}s, chunk {el / 60:.1f} min"
            )
        pool.shutdown()
        with torch.no_grad():
            for j, r in enumerate(mine):
                h = stash[offs[j] : offs[j + 1]].to(DEV).unsqueeze(0)
                f = norm(readout.read(h))[0]
                cache.view(r).copy_(f.cpu())
                cache.done[r] = 1
        barrier()
        if reg:
            torch.cuda.cudart().cudaHostUnregister(stash.data_ptr())
        del stash
        gc.collect()
    missing = int((cache.done == 0).sum())
    if missing:
        raise RuntimeError(f"reference cache {directory}: {missing} rows missing after fill")
    log(f"reference cache done: {directory} ({cache.meta['tokens']} positions, {(time.time() - t_all) / 60:.1f} min)")


def open_reference_cache(model: str, rows: Rows, directory: str, chunk_gib: float = 0.0) -> TeacherCache:
    cfg = load_ml5_config(model)
    meta = os.path.join(directory, "meta.json")
    if not os.path.exists(meta) or not _reference_cache(model, rows, directory, cfg, create=False).complete():
        fill_reference_cache(model, rows, directory, chunk_gib)
    cache = _reference_cache(model, rows, directory, cfg, create=False)
    if not cache.complete():
        raise ValueError(f"reference cache {directory} is incomplete")
    return cache


# ------------------------------------------------------------------ student experts (2-proj clamped ReLU^2)
#: experts dequantized by one kernel launch
EXPERT_STACK = 32


class ML5LocalExpertsFn(torch.autograd.Function):
    """Expert-parallel local experts for NemoChonk: 2 projections (`up_proj`, `down_proj`) with clamped ReLU^2.

    ``xs`` holds the rows sorted by expert, ``li`` the local experts and ``counts`` their rows. The weights of
    `EXPERT_STACK` experts are dequantized together, their activation runs at once, and their scales' gradient comes
    from one kernel, so a layer launches a few kernels per stack and one matrix product per expert and projection.
    """

    @staticmethod
    def forward(ctx, xs, anchor, mod, li, counts):
        out = xs.new_empty(xs.shape)
        us = xs.new_empty(xs.shape[0], mod.inter)
        for a, experts, sizes, lo, hi in mod.stacks(li, counts):
            wu = mod.stack_weights(0, a, xs.dtype)
            for l, x, u in zip(experts, xs[lo:hi].split(sizes), us[lo:hi].split(sizes)):
                torch.mm(x, wu[l].t(), out=u)
            del wu
            mid = clamped_relu2(us[lo:hi], mod.clamp_scale).to(xs.dtype)
            wd = mod.stack_weights(1, a, xs.dtype)
            for l, m, y in zip(experts, mid.split(sizes), out[lo:hi].split(sizes)):
                torch.mm(m, wd[l].t(), out=y)
            del wd
        ctx.save_for_backward(xs, us)
        ctx.mod, ctx.li, ctx.counts = mod, li, counts
        return out

    @staticmethod
    def backward(ctx, gy):
        xs, us = ctx.saved_tensors
        mod = ctx.mod
        gy = gy.to(xs.dtype)
        gx = torch.empty_like(xs)
        for a, experts, sizes, lo, hi in mod.stacks(ctx.li, ctx.counts):
            with torch.enable_grad():
                u = us[lo:hi].detach().requires_grad_(True)
                mid = clamped_relu2(u, mod.clamp_scale).to(xs.dtype)
            gmid = torch.empty_like(mid)
            w = mod.stack_weights(1, a, xs.dtype)
            gw = torch.zeros(w.shape, dtype=torch.float32, device=w.device)
            for l, g, m, o in zip(experts, gy[lo:hi].split(sizes), mid.detach().split(sizes), gmid.split(sizes)):
                torch.mm(g, w[l], out=o)
                torch.mm(g.t(), m, out_dtype=torch.float32, out=gw[l])
            mod.add_scale_grad(1, a, gw)
            del w, gw
            (gu,) = torch.autograd.grad(mid, u, gmid)
            w = mod.stack_weights(0, a, xs.dtype)
            gw = torch.zeros(w.shape, dtype=torch.float32, device=w.device)
            for l, g, x, o in zip(experts, gu.split(sizes), xs[lo:hi].split(sizes), gx[lo:hi].split(sizes)):
                torch.mm(g, w[l], out=o)
                torch.mm(g.t(), x, out_dtype=torch.float32, out=gw[l])
            mod.add_scale_grad(0, a, gw)
            del w, gw
        return gx, None, None, None, None


class ML5EPQuantExperts(nn.Module):
    """One MoE layer's 512 routed experts (2 projections: up_proj, down_proj) distributed round-robin across ranks."""

    def __init__(
        self,
        layer_idx: int,
        num_experts: int,
        hidden: int,
        inter: int,
        clamp_scale: float,
        n_own: int,
        store,
        bits: int,
        gs: int,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.bits, self.gs = int(bits), int(gs)
        self.cbits = 2 if bits <= 2 else 4 if bits <= 4 else 8
        self.num_experts, self.hidden, self.inter, self.n_own = num_experts, hidden, inter, n_own
        self.clamp_scale = float(clamp_scale)
        self.store = store
        self.packed = None  # [2, n_own, I*H*cbits/8]
        self.s_slot = None  # [2, n_own, I*H/gs]
        self.cur_layer = layer_idx
        self.shape = ((inter, hidden), (hidden, inter))  # of up_proj and down_proj
        n = min(EXPERT_STACK, n_own)
        self.zoff = [zoff_for((n * o, i // self.gs), 2 ** (self.bits - 1)) for o, i in self.shape]
        self.anchor = torch.zeros((), device=DEV, requires_grad=True)

    @property
    def grad(self):
        return self.store.e_grad

    @staticmethod
    def stacks(li, counts):
        """(first expert of the stack, its experts with rows as positions in it, their row counts, rows lo..hi)."""
        out, lo = [], 0
        for l, c in zip(li, counts):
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

    def stack_weights(self, p, a, dtype):
        """[n, out, in]: projection ``p`` of the experts a .. a + n - 1."""
        from auto_round.algorithms.quantization.block_ap import kernels as K

        n, o, i, packed, zoff = self._stack(p, a)
        s = self.s_slot[p, a : a + n].view(n * o, -1)
        return K.dq_forward(packed, zoff, s, self.cbits, self.gs, i, out_dtype=dtype).view(n, o, i)

    def add_scale_grad(self, p, a, gw):
        """Adds the gradient with respect to log|s| that the weight gradient ``gw`` of a stack gives."""
        from auto_round.algorithms.quantization.block_ap import kernels as K

        n, o, i, packed, zoff = self._stack(p, a)
        g = K.dq_backward(gw.view(n * o, i), packed, zoff, self.cbits, self.gs, i)
        self.grad[self.cur_layer][p, a : a + n].addcmul_(g.view(n, -1), self.s_slot[p, a : a + n])

    def _local(self, x, eid):
        if x.shape[0] == 0:
            return x * 0
        eid_sorted, perm = torch.sort(eid, stable=True)
        ids, counts = torch.unique_consecutive(eid_sorted, return_counts=True)
        ids, counts = ids.tolist(), counts.tolist()
        for e in ids:
            if e % WORLD != RANK:
                raise RuntimeError(f"rank {RANK} received rows for expert {e}")
        li = [e // WORLD for e in ids]
        ys = ML5LocalExpertsFn.apply(x.index_select(0, perm), self.anchor, self, li, counts)
        return torch.zeros_like(ys).index_copy(0, perm, ys)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        from auto_round.algorithms.quantization.block_ap.expert_parallel import _a2a_counts, _a2a_plain, _a2a_rows

        shape = hidden_states.shape
        hs = hidden_states.reshape(-1, shape[-1])
        idx = top_k_index.reshape(-1, top_k_index.size(-1))
        wts = top_k_weights.reshape(-1, top_k_weights.size(-1))
        num_tokens, top_k = idx.shape
        eid = idx.reshape(-1).to(torch.int64)
        own = torch.remainder(eid, WORLD)
        key = own * self.num_experts + eid
        _, perm = torch.sort(key, stable=True)
        send_counts = torch.bincount(own, minlength=WORLD)
        recv_counts = _a2a_counts(send_counts, None)
        counts = torch.stack([send_counts, recv_counts]).tolist()
        send_splits, recv_splits = counts[0], counts[1]
        n_recv = sum(recv_splits)
        x_send = hs.index_select(0, torch.div(perm, top_k, rounding_mode="floor"))
        e_send = eid.index_select(0, perm)
        if torch.is_grad_enabled():
            x_recv = _a2a_rows(x_send, n_recv, recv_splits, send_splits, None)
        else:
            x_recv = _a2a_plain(x_send, n_recv, recv_splits, send_splits, None)
        e_recv = _a2a_plain(e_send, n_recv, recv_splits, send_splits, None)
        y_recv = self._local(x_recv, e_recv)
        if torch.is_grad_enabled():
            y_back = _a2a_rows(y_recv, perm.numel(), send_splits, recv_splits, None)
        else:
            y_back = _a2a_plain(y_recv, perm.numel(), send_splits, recv_splits, None)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(perm.numel(), device=perm.device)
        y = y_back.index_select(0, inv).view(num_tokens, top_k, -1).float()
        out = (y * wts.float().unsqueeze(-1)).sum(dim=1)
        return out.reshape(shape).to(hidden_states.dtype)


def _quantized_names(W: ML5Weights) -> list[str]:
    return sorted(
        k[: -len(".weight_packed")]
        for k in W.keys()
        if k.endswith(".weight_packed")
        and not k.startswith(("mtp_", "mtp.", "vision_encoder.", "patch_merger.", "vision_language_adapter."))
    )


def _load_fp_ml5(module: nn.Module, prefix: str, W: ML5Weights, fallback: ML5Weights):
    for name, t in list(module.named_parameters(recurse=True)) + list(module.named_buffers(recurse=True)):
        key = prefix + name
        if W.has_raw(key):
            src = W.get_raw(key)
        else:
            src = fallback.get_model_tensor(key, "cpu", t.dtype)
        if tuple(src.shape) != tuple(t.shape):
            raise ValueError(f"{key}: {tuple(src.shape)} != {tuple(t.shape)}")
        with torch.no_grad():
            t.data.copy_(src.to(t.dtype))
        if isinstance(t, nn.Parameter):
            t.requires_grad_(False)


def _head_and_embed(W: ML5Weights, Wb: ML5Weights, largs: dict, K) -> dict[str, torch.Tensor]:
    out = {}
    for n in (PFX + "embed_tokens", "lm_head"):
        if not W.has_raw(n + ".weight_packed"):
            if W.has_raw(n + ".weight"):
                out[n] = W.get_raw(n + ".weight").to(BF16)
            else:
                out[n] = Wb.get_model_tensor(n + ".weight", "cpu", BF16)
            log(f"student: {n} BF16 (not quantized)")
            continue
        bits, gs, _ = largs[n]
        shape = W.get_raw(n + ".weight_shape").tolist()
        out[n] = dequantize_frozen(K, W.get_raw(n + ".weight_packed"), W.get_raw(n + ".weight_scale"), bits, gs, shape)
    return out


class HostStash:
    """The inputs of the layers of one forward, kept in page-locked host memory until the backward asks for them.
    The copies run on a stream of their own; :meth:`pop` starts the one of the layer below."""

    def __init__(self):
        self.buf, self.stream = None, torch.cuda.Stream(DEV)
        self.shape, self.n, self.back = None, 0, {}

    def clear(self):
        self.n, self.back = 0, {}

    def _slot(self, i):
        size = math.prod(self.shape)
        return self.buf[i * size : (i + 1) * size].view(self.shape)

    def reserve(self, shape, layers: int):
        """Room for ``layers`` tensors of ``shape`` (BF16)."""
        self.clear()
        self.shape, need = tuple(shape), math.prod(shape) * layers
        if self.buf is None or self.buf.numel() < need:
            self.stream.synchronize()
            self.buf = None  # unlocks and frees the smaller one
            self.buf = torch.empty(need, dtype=BF16)
            if not host_register(self.buf, until_freed=True):
                log(f"stash: {need * 2 / 2**30:.1f} GiB of host memory NOT pinned")

    def append(self, h: torch.Tensor):
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self._slot(self.n).copy_(h, non_blocking=True)
        h.record_stream(self.stream)
        self.n += 1

    def _fetch(self, i):
        if i >= 0 and i not in self.back:
            with torch.cuda.stream(self.stream):
                x = self._slot(i).to(DEV, non_blocking=True)
            self.back[i] = (x, self.stream.record_event())

    def pop(self) -> torch.Tensor:
        self.n -= 1
        self._fetch(self.n)
        self._fetch(self.n - 1)
        x, ready = self.back.pop(self.n)
        torch.cuda.current_stream().wait_event(ready)
        x.record_stream(torch.cuda.current_stream())
        return x


class ML5Student:
    """Streamed expert-parallel NemoChonk student."""

    def __init__(self, ckpt: str, teacher_model: str, cfg: MistralLarge5Config):
        from auto_round.algorithms.quantization.block_ap import kernels as K
        from auto_round.algorithms.quantization.block_ap.e2e import ct_layer_args

        self.cfg, self.K = cfg, K
        self.L = cfg.num_hidden_layers
        H_lat, I, E = cfg.moe_latent_size, cfg.moe_intermediate_size, cfg.n_routed_experts
        self.H_lat, self.I, self.E = H_lat, I, E
        self.own = [e for e in range(E) if e % WORLD == RANK]
        n_own = len(self.own)
        self.n_own = n_own

        W = ML5Weights(ckpt, cfg)
        Wb = ML5Weights(teacher_model, cfg)
        with open(os.path.join(ckpt, "config.json")) as f:
            qcfg = json.load(f)["quantization_config"]
        qnames = _quantized_names(W)
        # the config groups target the names in the files
        files = {n: W.file_name[n + ".weight_packed"].removesuffix(".weight_packed") for n in qnames}
        by_file = ct_layer_args(qcfg, files.values())
        largs = {n: by_file[f] for n, f in files.items()}
        self.scale_name = {n: W.file_name[n + ".weight_scale"] for n in qnames}

        self.layers: list[MistralLarge5DecoderLayer] = []
        self.dense: list[list[tuple[QLin, int]]] = []
        self.layer_bytes: list[int] = []
        self.layer_off: list[int] = []
        self.is_moe: list[bool] = [cfg.ffn_layer_types[i] == "moe" for i in range(self.L)]
        self.e_scheme: list[tuple[int, int, int] | None] = []
        self.e_bytes: list[int] = []
        self.e_gn: list[int] = []

        for i in range(self.L):
            if not self.is_moe[i]:
                self.e_scheme.append(None)
                self.e_bytes.append(0)
                self.e_gn.append(0)
                continue
            sch = {
                largs[f"{PFX}layers.{i}.mlp.experts.{e}.{proj}"] for e in range(E) for proj in ("up_proj", "down_proj")
            }
            if len(sch) != 1:
                raise ValueError(f"layer {i}: routed experts with more than one scheme {sch}")
            bits, gs, sym = sch.pop()
            if not sym:
                raise ValueError(f"layer {i}: asymmetric experts are not supported in E2E-QP")
            cb = 2 if bits <= 2 else 4 if bits <= 4 else 8
            self.e_scheme.append((bits, gs, cb))
            self.e_bytes.append(n_own * 2 * (I * H_lat * cb // 8))
            self.e_gn.append(I * H_lat // gs)

        moe_schemes = [s for s in self.e_scheme if s is not None]
        log(
            "student: routed experts across "
            f"{len(moe_schemes)} MoE layers: "
            + ", ".join(
                f"W{b}g{g}x{sum(1 for x in moe_schemes if x[:2] == (b, g))}"
                for b, g in sorted({x[:2] for x in moe_schemes})
            )
        )

        # 1) Dense QLin & FP parameters per layer
        dense_codes = []
        checked = set()
        t0 = time.time()
        for i in range(self.L):
            lp = f"{PFX}layers.{i}."
            layer = make_layer_skeleton(cfg, i)
            mine = [n for n in qnames if n.startswith(lp) and ".mlp.experts." not in n]
            for n in mine:
                set_module(layer, n[len(lp) :], nn.Identity())
            if self.is_moe[i]:
                layer.mlp.experts = nn.Identity()
            layer.to_empty(device=DEV)
            _load_fp_ml5(layer, lp, W, Wb)
            off, items = 0, []
            for n in mine:
                bits, gs, sym = largs[n]
                if not sym:
                    raise ValueError(f"{n}: asymmetric is not supported here")
                shape = W.get_raw(n + ".weight_shape").tolist()
                q = QLin(shape[0], shape[1], bits, gs, W.get_raw(n + ".weight_scale"), n)
                codes = ct_codes_to_kernel(K, W.get_raw(n + ".weight_packed"), bits, shape)
                if bits not in checked:
                    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

                    ref = unpack_from_int32(W.get_raw(n + ".weight_packed").to(DEV), bits, torch.Size(shape)).float()
                    ref = ref * q.scale().detach().repeat_interleave(gs, dim=1)
                    got = K.dq_forward(
                        codes, q.zoff, q.scale().detach(), q.cbits, gs, shape[1], out_dtype=torch.float32
                    )
                    if not torch.equal(ref, got):
                        raise RuntimeError(f"{n}: dequantization mismatch")
                    checked.add(bits)
                set_module(layer, n[len(lp) :], q)
                off = (off + 255) // 256 * 256
                items.append((q, off))
                dense_codes.append((i, off, codes.cpu()))
                off += q.nbytes
            off = (off + 255) // 256 * 256
            self.dense.append(items)
            self.layer_bytes.append(off + self.e_bytes[i])
            if self.is_moe[i]:
                bits, gs, _ = self.e_scheme[i]
                layer.mlp.experts = ML5EPQuantExperts(
                    i, E, H_lat, I, cfg.activation_tanh_clamp_scale, n_own, self, bits, gs
                )
            layer.eval()
            self.layers.append(layer)

        tot = 0
        for b in self.layer_bytes:
            self.layer_off.append(tot)
            tot += b
        log(
            f"student: layers built in {time.time() - t0:.0f}s; host bytes/rank {tot / 2**30:.1f} GiB "
            f"(experts {sum(self.e_bytes) / 2**30:.1f} GiB)"
        )
        self.host = torch.empty(tot, dtype=torch.uint8)
        for i, off, codes in dense_codes:
            b = codes.reshape(-1)
            self.host[self.layer_off[i] + off : self.layer_off[i] + off + b.numel()].copy_(b)
        del dense_codes

        # 2) Routed experts: this rank's integers & scales
        self.e_theta: list[nn.Parameter | None] = []
        self.e_sign: list[torch.Tensor | None] = []
        self.e_grad: list[torch.Tensor | None] = []
        self.e_scale_dtype = None
        t0 = time.time()
        e_checked = set()
        for i in range(self.L):
            if not self.is_moe[i]:
                self.e_theta.append(None)
                self.e_sign.append(None)
                self.e_grad.append(None)
                continue
            bits, gs, cb = self.e_scheme[i]
            GN = self.e_gn[i]
            base_off = self.layer_off[i] + self.layer_bytes[i] - self.e_bytes[i]
            hv = self.host[base_off : base_off + self.e_bytes[i]].view(2, n_own, -1)
            sc = torch.empty((2, n_own, GN), dtype=torch.float32, device=DEV)
            for li, e in enumerate(self.own):
                for p, proj in enumerate(("up_proj", "down_proj")):
                    n = f"{PFX}layers.{i}.mlp.experts.{e}.{proj}"
                    shape = W.get_raw(n + ".weight_shape").tolist()
                    codes = ct_codes_to_kernel(K, W.get_raw(n + ".weight_packed"), bits, shape)
                    s_raw = W.get_raw(n + ".weight_scale")
                    if self.e_scale_dtype is None:
                        self.e_scale_dtype = s_raw.dtype
                    if (bits, gs, p) not in e_checked:
                        from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

                        s_ = s_raw.to(DEV).float()
                        ref = unpack_from_int32(
                            W.get_raw(n + ".weight_packed").to(DEV), bits, torch.Size(shape)
                        ).float()
                        ref = ref * s_.repeat_interleave(gs, dim=1)
                        got = K.dq_forward(
                            codes,
                            zoff_for(tuple(s_.shape), 2 ** (bits - 1)),
                            s_,
                            cb,
                            gs,
                            shape[1],
                            out_dtype=torch.float32,
                        )
                        if not torch.equal(ref, got):
                            raise RuntimeError(f"{n}: dequantization mismatch")
                        e_checked.add((bits, gs, p))
                    hv[p, li].copy_(codes.reshape(-1))
                    sc[p, li] = s_raw.to(DEV).float().reshape(-1)
            if not bool((sc != 0).all()):
                raise ValueError(f"layer {i}: zero expert scale")
            self.e_sign.append(torch.where(sc < 0, -1, 1).to(torch.int8) if bool((sc < 0).any()) else None)
            self.e_theta.append(nn.Parameter(sc.abs().log()))
            self.e_grad.append(torch.zeros_like(sc))
            del sc
            if i % 8 == 7:
                log(f"student: experts up to layer {i} loaded ({time.time() - t0:.0f}s)")

        self.registered = host_register(self.host, until_freed=True)
        log(f"student: host store {'pinned' if self.registered else 'NOT pinned'}")

        # 3) Embeddings, readout, final norm, lm_head
        deq = _head_and_embed(W, Wb, largs, K)
        self.embed = deq[PFX + "embed_tokens"].cpu()
        self.head = deq["lm_head"].to(DEV)
        del deq
        self.readout = WideResidualReadout(cfg.num_residual_streams).to(DEV, BF16)
        self.norm = MistralLarge5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(DEV, BF16)
        _load_fp_ml5(self.readout, PFX + "wide_residual_readout.", W, Wb)
        _load_fp_ml5(self.norm, PFX + "norm.", W, Wb)

        # 4) Two GPU streaming slots
        mx = max(self.layer_bytes)
        max_gn = max(self.e_gn) if any(self.e_gn) else 1
        self.slots = [torch.empty(mx, dtype=torch.uint8, device=DEV) for _ in range(2)]
        self.s_slots = [torch.empty(n_own * 2 * max_gn, dtype=torch.float32, device=DEV) for _ in range(2)]
        self.loaded = [None, None]
        self.ready = [None, None]
        self.done = [None, None]
        self.stream = torch.cuda.Stream(DEV)
        log(f"student ready: slot {mx / 2**30:.2f} GiB x2, cuda {torch.cuda.memory_allocated() / 2**30:.1f} GiB")

    def dense_params(self) -> list[QLin]:
        out = []
        for items in self.dense:
            out += [q for q, _ in items]
        return out

    def moe_layer_indices(self) -> list[int]:
        return [i for i in range(self.L) if self.is_moe[i]]

    def prefetch(self, i: int):
        if i < 0 or i >= self.L:
            return
        k = i % 2
        if self.loaded[k] == i:
            return
        with torch.cuda.stream(self.stream):
            if self.done[k] is not None:
                self.stream.wait_event(self.done[k])
            n = self.layer_bytes[i]
            if n > 0:
                self.slots[k][:n].copy_(self.host[self.layer_off[i] : self.layer_off[i] + n], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.stream)
        self.loaded[k], self.ready[k] = i, ev

    def use(self, i: int) -> MistralLarge5DecoderLayer:
        self.prefetch(i)
        k = i % 2
        torch.cuda.current_stream().wait_event(self.ready[k])
        slot = self.slots[k]
        for q, off in self.dense[i]:
            q.packed = slot[off : off + q.nbytes].view(q.out_features, -1)
        if self.is_moe[i]:
            ex = self.layers[i].mlp.experts
            eo = self.layer_bytes[i] - self.e_bytes[i]
            ex.packed = slot[eo : eo + self.e_bytes[i]].view(2, self.n_own, -1)
            with torch.no_grad():
                s = self.s_slots[k][: self.n_own * 2 * self.e_gn[i]].view(2, self.n_own, -1)
                torch.exp(self.e_theta[i], out=s)
                if self.e_sign[i] is not None:
                    s.mul_(self.e_sign[i])
                s.copy_(s.to(STE_DTYPE))
            ex.s_slot = s
            ex.cur_layer = i
        return self.layers[i]

    def release(self, i: int):
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        self.done[i % 2] = ev

    def embed_ids(self, ids: torch.Tensor) -> torch.Tensor:
        h = F.embedding(ids.cpu(), self.embed).to(DEV, non_blocking=True)
        return h.repeat(1, 1, self.cfg.num_residual_streams)

    def forward_final(self, ids: torch.Tensor, stash=None, row_lengths: list[int] | None = None) -> torch.Tensor:
        """``row_lengths``: ``ids`` [1, L] holds several rows end to end (see MistralLarge5DecoderLayer)."""
        h = self.embed_ids(ids)
        with torch.no_grad():
            for i in range(self.L):
                self.prefetch(i + 1)
                layer = self.use(i)
                if stash is not None:
                    stash.append(h)
                h = layer(h, row_lengths=row_lengths)
                self.release(i)
        return h

    def backward_layers(self, stash, g, row_lengths: list[int] | None = None):
        for i in reversed(range(self.L)):
            self.prefetch(i - 1)
            layer = self.use(i)
            x = stash.pop()
            if i > 0:
                x.requires_grad_(True)
            with torch.enable_grad():
                out = layer(x, row_lengths=row_lengths)
            torch.autograd.backward(out, g)
            g = x.grad if i > 0 else None
            del out, x
            self.release(i)


class ML5Scorer:
    def __init__(self, student: ML5Student, teacher_model: str, chunk: int, stash_on_host: bool = False):
        self.student, self.chunk = student, chunk
        self.host_stash = HostStash() if stash_on_host else None
        Wb = ML5Weights(teacher_model, student.cfg)
        self.w_t = Wb.get_model_tensor("lm_head.weight", DEV, BF16)
        del Wb

    def rows_kl(
        self, rows: Rows, cache: TeacherCache, rs: list[int], loss_positions: str, grad: bool, scale: float = 1.0
    ) -> list[float]:
        """The KL of each row of ``rs``, run end to end in one forward. ``grad``: also the backward of
        ``scale`` x their sum. Every rank must call this the same number of times (expert parallel)."""
        st = self.student
        lens = [int(rows.lengths[r]) for r in rs]
        ids = torch.cat([rows.row(r) for r in rs], dim=1).to(DEV)
        spans, o = [], 0
        for r, n in zip(rs, lens):
            a, b = span(rows, r, loss_positions)
            spans.append((o + a, o + b, cache.view(r)[a:b]))
            o += n

        def kls(f):
            for a, b, h_t in spans:
                yield ChunkedKL2.apply(f[a:b], h_t.to(DEV, non_blocking=True), st.head, self.w_t, self.chunk)

        if not grad:
            ML5IndexerReplay.mode = None
            h = st.forward_final(ids, row_lengths=lens)
            with torch.no_grad():
                return torch.stack(list(kls(st.norm(st.readout.read(h))[0]))).tolist()
        stash = []
        if self.host_stash is not None:
            stash = self.host_stash
            stash.reserve((1, sum(lens), st.cfg.hidden_size * st.cfg.num_residual_streams), st.L)
        ML5IndexerReplay.cache.clear()
        ML5IndexerReplay.mode = "record"
        h = st.forward_final(ids, stash, row_lengths=lens)
        x = h.detach().requires_grad_(True)
        with torch.enable_grad():
            losses = torch.stack(list(kls(st.norm(st.readout.read(x))[0])))
            (losses.sum() * scale).backward()
        g = x.grad
        del x, h
        ML5IndexerReplay.mode = "replay"
        st.backward_layers(stash, g, row_lengths=lens)
        ML5IndexerReplay.mode = None
        ML5IndexerReplay.cache.clear()
        return losses.detach().tolist()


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


# ------------------------------------------------------------------ evaluation
def evaluate_kld_ml5(
    ckpt: str,
    ref_model: str,
    datasets: dict[str, str],
    limit: int | None = None,
    cache_dir: str | None = None,
    chunk: int = 256,
    micro_tokens: int = 0,
) -> dict:
    from auto_round.eval.kld import KLDAccumulator

    if not cache_dir:
        raise ValueError("MistralLarge5 evaluation needs --kld_cache DIR")
    init_dist()
    ML5IndexerReplay.install()
    rows, caches = {}, {}
    for label, path in datasets.items():
        rows[label] = Rows(path)
        n = min(limit, rows[label].n) if limit else rows[label].n
        if n % WORLD:
            raise ValueError(f"{label}: {n} rows do not split over {WORLD} ranks")
        caches[label] = open_reference_cache(ref_model, rows[label], os.path.join(cache_dir, label))
    cfg = load_ml5_config(ckpt)
    t0 = time.time()
    student = ML5Student(ckpt, ref_model, cfg)
    scorer = ML5Scorer(student, ref_model, chunk)
    log(f"student built in {time.time() - t0:.0f}s")
    results = {
        "checkpoint": os.path.abspath(ckpt),
        "ref_model": os.path.abspath(ref_model),
        "logits_dtype": "fp32",
        "chunk": chunk,
        "world_size": WORLD,
    }
    for label, path in datasets.items():
        R, cache = rows[label], caches[label]
        n = min(limit, R.n) if limit else R.n
        loss_positions = "response" if R.prompt_lens is not None else "all"
        t0 = time.time()
        vals = {}
        for packs in share_rows(list(range(n)), R.lengths, WORLD, micro_tokens):
            mine = packs[RANK]
            vals.update(zip(mine, scorer.rows_kl(R, cache, mine, loss_positions, grad=False)))
        npos = {r: span(R, r, loss_positions)[1] - span(R, r, loss_positions)[0] for r in vals}
        parts = [None] * WORLD
        if WORLD > 1:
            dist.all_gather_object(parts, (vals, npos))
        else:
            parts = [(vals, npos)]
        acc = KLDAccumulator()
        per = {}
        for v, p in parts:
            for r in v:
                per[r] = (v[r], p[r])
        for r in sorted(per):
            acc.add_row(R.names[r], R.groups[r], per[r][1], per[r][0])
        results[label] = {
            "dataset": os.path.abspath(path),
            "reference_states": os.path.join(cache_dir, label),
            "loss_positions": loss_positions,
            "seconds": round(time.time() - t0, 1),
            **acc.summary(),
        }
        log(
            f"{label}: {n} rows, token mean {results[label]['token_mean']:.6f}, "
            f"group-equal {results[label]['group_equal_mean']:.6f} ({time.time() - t0:.0f}s)"
        )
    barrier()
    return results


# ------------------------------------------------------------------ training
def resolve_policy(cfg, ckpt: str) -> dict:
    from auto_round.algorithms.quantization.block_ap.e2e import ct_layer_args
    from auto_round.algorithms.quantization.e2e_qp.policy import (
        describe_plan,
        parse_lr_bits,
        resolve_eps,
        resolve_lr,
        resolve_select,
    )

    with open(os.path.join(ckpt, "config.json")) as f:
        qcfg = json.load(f)["quantization_config"]
    idx = os.path.join(ckpt, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx) as f:
            keys = list(json.load(f)["weight_map"])
    else:
        from safetensors import safe_open

        keys = []
        for p in sorted(glob.glob(os.path.join(ckpt, "*.safetensors"))):
            with safe_open(p, framework="pt") as f:
                keys += list(f.keys())
    qnames = sorted(
        k[: -len(".weight_packed")]
        for k in keys
        if k.endswith(".weight_packed")
        and not k.startswith(("mtp_", "mtp.", "vision_encoder.", "patch_merger.", "vision_language_adapter."))
    )
    formats = sorted(set(ct_layer_args(qcfg, qnames).values()))
    plan = resolve_lr(
        formats, lr=cfg.lr, lr_bits=parse_lr_bits(cfg.lr_bits), default_lr=LR_DEFAULT, recipe_lr_bits=RECIPE_LR_BITS
    )
    eps, eps_source = resolve_eps(cfg.adam_eps, ADAM_EPS_DEFAULT)
    select, select_source = resolve_select(cfg.select)
    return {
        "lr_plan": plan,
        "lr_line": describe_plan(plan),
        "formats": formats,
        "adam_eps": {"value": eps, "source": eps_source},
        "select": {"value": select, "source": select_source},
    }


def dump_scales(student: ML5Student, directory: Path) -> None:
    from safetensors.torch import save_file

    if RANK == 0:
        directory.mkdir(parents=True, exist_ok=True)
    barrier()
    mine = {}
    with torch.no_grad():
        for i in student.moe_layer_indices():
            s = student.e_theta[i].exp()
            if student.e_sign[i] is not None:
                s = s * student.e_sign[i]
            s = s.to(student.e_scale_dtype).cpu()
            for li, e in enumerate(student.own):
                for p, proj in enumerate(("up_proj", "down_proj")):
                    shp = (student.I, -1) if p == 0 else (student.H_lat, -1)
                    name = student.scale_name[f"{PFX}layers.{i}.mlp.experts.{e}.{proj}"]
                    mine[name] = s[p, li].view(shp).clone()
        if RANK == 0:
            for q in student.dense_params():
                mine[student.scale_name[q.name]] = q.scale().detach().to(q.scale_dtype).cpu().contiguous()
    save_file(mine, str(directory / f"rank{RANK}.safetensors.tmp"))
    os.replace(directory / f"rank{RANK}.safetensors.tmp", directory / f"rank{RANK}.safetensors")
    del mine
    barrier()


def train_scales_ml5(cfg, ckpt: str, output_dir: str | None = None) -> dict | None:
    if not cfg.teacher_cache:
        raise ValueError("MistralLarge5 E2E-QP needs --teacher_cache DIR")
    if not cfg.cache_only and not output_dir:
        raise ValueError("output_dir is required unless --cache_only")
    if output_dir:
        output_dir = os.path.abspath(output_dir)
        if os.path.exists(output_dir):
            raise ValueError(f"{output_dir} exists")
    policy = resolve_policy(cfg, ckpt)
    init_dist()
    rows = Rows(cfg.dataset, cfg.nsamples)
    t0 = time.time()
    if cfg.cache_only:
        fill_reference_cache(cfg.teacher_model, rows, cfg.teacher_cache, cfg.teacher_chunk_gib)
        barrier()
        return None
    cache = open_reference_cache(cfg.teacher_model, rows, cfg.teacher_cache, cfg.teacher_chunk_gib)
    t_teacher = time.time() - t0
    ML5IndexerReplay.install()
    mcfg = load_ml5_config(ckpt)
    adam_eps, select = policy["adam_eps"]["value"], policy["select"]["value"]
    rng = random.Random(cfg.seed)
    allrows = list(range(rows.n))
    if cfg.val_from_rows:
        if rows.heldout is None:
            raise ValueError(f"val_from_rows: {rows.path} has no heldout mask")
        val = [int(r) for r in np.flatnonzero(rows.heldout)]
    else:
        val = sorted(rng.sample(allrows, cfg.val_samples)) if cfg.val_samples else []
    if len(val) % WORLD:
        raise ValueError(f"{len(val)} held-out rows do not split over {WORLD} ranks")
    if cfg.accum % WORLD:
        raise ValueError(f"accum {cfg.accum} is not a multiple of {WORLD} ranks")
    if cfg.loss_positions == "response" and rows.prompt_lens is None:
        raise ValueError(f"loss_positions response: {rows.path} has no prompt_lens")
    vs = set(val)
    train = [r for r in allrows if r not in vs]
    steps_per_epoch = len(train) // cfg.accum
    total_steps = round(cfg.epochs * steps_per_epoch)
    if cfg.max_steps:
        total_steps = min(total_steps, cfg.max_steps)
    log(
        f"train {len(train)} rows, val {len(val)}, accum {cfg.accum}, "
        f"rows joined up to {cfg.micro_tokens} tokens per forward, "
        f"{steps_per_epoch} steps/epoch, total {total_steps}"
    )

    student = ML5Student(ckpt, cfg.teacher_model, mcfg)
    scorer = ML5Scorer(student, cfg.teacher_model, cfg.kl_chunk, cfg.stash_on_host)
    from auto_round.algorithms.quantization.e2e_qp.policy import lr_groups

    plan = policy["lr_plan"]
    lr_bits = {b: c.lr for b, c in sorted(plan.items())}
    moe_idx = student.moe_layer_indices()
    d_groups = lr_groups((q.theta, plan[q.bits].lr) for q in student.dense_params())
    e_groups = lr_groups((student.e_theta[i], plan[student.e_scheme[i][0]].lr) for i in moe_idx)
    groups = [{"params": ps, "lr": lr, "base_lr": lr} for lr, ps in d_groups]
    groups += [{"params": ps, "lr": lr, "base_lr": lr} for lr, ps in e_groups]
    for i in moe_idx:
        student.e_theta[i].grad = student.e_grad[i]
    opt = torch.optim.AdamW(groups, lr=min(lr_bits.values()), weight_decay=0.0, eps=adam_eps, fused=True)
    dense_thetas = [q.theta for q in student.dense_params()]
    expert_thetas = [student.e_theta[i] for i in moe_idx]
    expert_grads = [student.e_grad[i] for i in moe_idx]
    log(
        f"lr {policy['lr_line']}; AdamW eps {adam_eps:g} ({policy['adam_eps']['source']}); "
        f"kept step {select} ({policy['select']['source']}); cuda {torch.cuda.memory_allocated() / 2**30:.1f} GiB"
    )

    def rows_kl(rs, grad, scale=1.0):
        return scorer.rows_kl(rows, cache, rs, cfg.loss_positions, grad, scale)

    def held_out():
        vals = [v for packs in share_rows(val, rows.lengths, WORLD, cfg.micro_tokens) for v in rows_kl(packs[RANK], False)]
        t = torch.tensor([sum(vals), float(len(vals))], device=DEV, dtype=torch.float64)
        if WORLD > 1:
            dist.all_reduce(t)
        return float(t[0] / t[1])

    def snapshot():
        return (
            [p.detach().to("cpu", copy=True) for p in dense_thetas],
            [p.detach().to("cpu", copy=True) for p in expert_thetas],
        )

    t_start = time.time()
    v0 = held_out() if val else float("nan")
    log(f"step 0 held-out KL {v0:.6f} ({time.time() - t_start:.0f}s)")
    evals = [(0, v0)]
    best_value, best_step, best_state = v0, 0, snapshot() if (val and select == "best") else None
    order = []
    ep_rng = random.Random(cfg.seed + 1)
    losses, t_train, step = [], time.time(), 0
    while step < total_steps:
        if len(order) < cfg.accum:
            order = train[:]
            ep_rng.shuffle(order)
        batch, order = order[: cfg.accum], order[cfg.accum :]
        loss_sum = 0.0
        for packs in share_rows(batch, rows.lengths, WORLD, cfg.micro_tokens):
            loss_sum += sum(rows_kl(packs[RANK], grad=True, scale=1.0 / len(batch)))
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in dense_thetas]
        flat = torch.cat([g.reshape(-1) for g in grads] + [torch.tensor([loss_sum], device=DEV)])
        if WORLD > 1:
            dist.all_reduce(flat)
        o = 0
        for p, g in zip(dense_thetas, grads):
            p.grad = flat[o : o + g.numel()].view_as(p)
            o += g.numel()
        loss_step = float(flat[-1]) / len(batch)
        dn = sum(float(p.grad.float().pow(2).sum()) for p in dense_thetas)
        en = (
            torch.stack([g.pow(2).sum() for g in expert_grads]).sum().double()
            if expert_grads
            else torch.zeros((), device=DEV, dtype=torch.float64)
        )
        if WORLD > 1:
            dist.all_reduce(en)
        norm = math.sqrt(dn + float(en))
        if cfg.clip_grad > 0 and norm > cfg.clip_grad:
            c = cfg.clip_grad / (norm + 1e-6)
            for p in dense_thetas:
                p.grad.mul_(c)
            for g in expert_grads:
                g.mul_(c)
        opt.step()
        for p in dense_thetas:
            p.grad = None
        for g in expert_grads:
            g.zero_()
        del flat, grads
        step += 1
        f = 1 / cfg.min_lr_factor + (1 - 1 / cfg.min_lr_factor) * (1 + math.cos(math.pi * step / total_steps)) / 2
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f
        losses.append(loss_step)
        if cfg.log_every and (step % cfg.log_every == 0 or step <= 3):
            recent = losses[-cfg.log_every :]
            el = time.time() - t_train
            log(
                f"step {step}/{total_steps} train KL {sum(recent) / len(recent):.6f} grad norm {norm:.3e} "
                f"({el / step:.1f}s/step, left ~{el / step * (total_steps - step) / 3600:.1f}h, "
                f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)"
            )
        if cfg.stop_after_step and step >= cfg.stop_after_step:
            log(f"stop_after_step {cfg.stop_after_step}: stopped at step {step}/{total_steps}, nothing written")
            barrier()
            return None
        if val and ((cfg.val_every and step % cfg.val_every == 0) or step == total_steps):
            v = held_out()
            evals.append((step, v))
            mark = ""
            if v < best_value:
                best_value, best_step = v, step
                if select == "best":
                    best_state = snapshot()
                mark = " (best)"
            log(f"step {step}/{total_steps} held-out KL {v:.6f}{mark} ({(time.time() - t_train) / 60:.1f} min)")

    t_train = time.time() - t_train
    kept = best_step if select == "best" else total_steps
    log(
        f"trained {total_steps} steps in {t_train / 3600:.2f}h; best step {best_step} held-out {best_value:.6f}; "
        f"writing scales of step {kept} (select {select})"
    )
    if select == "best" and best_state is not None:
        with torch.no_grad():
            for p, s in zip(dense_thetas, best_state[0]):
                p.copy_(s.to(DEV))
            for p, s in zip(expert_thetas, best_state[1]):
                p.copy_(s.to(DEV))

    from auto_round.algorithms.quantization.e2e_qp.dense import RESULT_NAME
    from auto_round.algorithms.quantization.e2e_qp.record import partial_dir, publish, write_json_atomic

    name = (
        [f".{os.path.basename(output_dir)}.scales-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"]
        if RANK == 0
        else [None]
    )
    if WORLD > 1:
        dist.broadcast_object_list(name, src=0)
    tmp = Path(os.path.dirname(output_dir)) / name[0]
    dump_scales(student, tmp)
    result = None
    if RANK == 0:
        part = Path(partial_dir(output_dir))
        replaced = write_ckpt(ckpt, part, tmp, ranks=WORLD)
        result = {
            "parent": os.path.abspath(ckpt),
            "teacher_model": os.path.abspath(cfg.teacher_model),
            "dataset": rows.path,
            "dataset_sha256": rows.sha,
            "nsamples": rows.n,
            "val_rows": len(val),
            "val_from_rows": bool(cfg.val_from_rows),
            "loss_positions": cfg.loss_positions,
            "teacher_cache": os.path.abspath(cfg.teacher_cache),
            "policy": policy_record(policy),
            "accum": cfg.accum,
            "epochs": cfg.epochs,
            "steps": total_steps,
            "steps_per_epoch": steps_per_epoch,
            "micro_tokens": cfg.micro_tokens,
            "stash_on_host": cfg.stash_on_host,
            "clip_grad": cfg.clip_grad,
            "min_lr_factor": cfg.min_lr_factor,
            "seed": cfg.seed,
            "kept_step": kept,
            "best_step": best_step,
            "held_out_kl": evals,
            "world_size": WORLD,
            "replaced_scales": replaced,
            "seconds": {"teacher": round(t_teacher, 1), "train": round(t_train, 1)},
        }
        write_json_atomic(str(part / RESULT_NAME), result)
        publish(str(part), output_dir)
        shutil.rmtree(tmp, ignore_errors=True)
        log(f"wrote {output_dir}")
    from auto_round.parallel.distributed import export_barrier

    export_barrier()
    return result
