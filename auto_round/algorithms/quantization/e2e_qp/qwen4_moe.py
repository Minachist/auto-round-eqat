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
"""Qwen4-MoE for EfficientQAT's stage 2 and the KL evaluation: the streamed BF16 reference, the expert-parallel
student, the training loop:

* the reference (``fill_reference_cache``) streams the BF16 decoder layer by layer from the checkpoint files; each rank
  runs its share of the rows through a layer, the hidden states (hidden_size x hc_count wide) stay on the host, and the
  final hyper-connection mixer's output (the lm_head's input, bf16) is written per row into a cache directory, with the
  PLE n-gram rows of each position (so the student never reads the n-gram table);
* the student keeps the checkpoint's integers fixed and trains log|scale| (sign fixed; forward with the scale rounded
  to the checkpoint's fp16, straight-through); dense linears and the rank's own experts (expert e lives on rank
  e % world) are kept on the host and streamed into two GPU slots layer by layer; the experts' rows travel by
  all-to-all and come back in their (token, k) order, summed in fp32 (no atomics); the QSA indexer's selection is
  recorded in the forward and replayed in the recomputing backward;
* the KL of a row is the full-vocabulary KL(reference || student) at its measured positions: fp32 logits from the bf16
  heads (the reference's BF16 lm_head on the cached states, the student's own lm_head, dequantized or BF16 as
  written), chunks of 256, summed in fp32 and divided by the positions.

Rows are a .npz (``input_ids`` [N, L], ``lengths``; ``prompt_lens`` for the response positions, ``heldout`` for
``val_from_rows``, ``ids`` / ``groups`` for the results). Run under torchrun (one process per GPU); every rank must get
the same number of rows.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import gc
import glob
import hashlib
import json
import math
import os
import random
import shutil
import time
import types
import weakref
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

PFX = "model.language_model."
BF16 = torch.bfloat16
STE_DTYPE = torch.float16  # the forward uses the scale rounded to the checkpoint's dtype (straight-through gradient)
RANK, WORLD, DEV = 0, 1, None

# lr / eps / kept step (e2e_qp.policy resolves them with their source): lr omitted = auto (the table by bit width;
# a width the table lacks, W8, takes RECIPE_LR_BITS). RECIPE_LR_BITS are hand-tuned lrs for Qwen4-35B-A3B
# (W4-W6 g64 and a W8 head).
RECIPE_LR_BITS = {5: 6e-5, 4: 1e-4, 6: 3e-5, 8: 1e-5}
LR_DEFAULT = 1e-4
ADAM_EPS_DEFAULT = 1e-7

#: refine's settings whose default differs from the dense trainer's (config.resolve_defaults)
DEFAULTS = {"val_samples": 30, "epochs": 1, "accum": 9, "loss_positions": "response", "val_every": 24, "log_every": 10}


def log(*a):
    if RANK == 0:
        print(f"[e2e_qp qwen4 {time.strftime('%m-%d %H:%M:%S')}]", *a, flush=True)


def init_dist():
    global RANK, WORLD, DEV
    RANK = int(os.environ.get("RANK", "0"))
    WORLD = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    DEV = torch.device("cuda", local)
    if WORLD > 1 and not dist.is_initialized():
        dist.init_process_group("nccl", device_id=DEV)
    if WORLD > 1:
        from auto_round.parallel.distributed import ensure_export_group

        ensure_export_group()  # the others wait on it while rank 0 writes the checkpoint (no 10 min NCCL timeout)


def barrier():
    if WORLD > 1:
        dist.barrier()


def host_register(t: torch.Tensor, until_freed: bool = False) -> bool:
    """Page-locks ``t``'s memory. ``until_freed``: and unlocks it when ``t`` goes; otherwise the caller does. A freed
    range that stays registered makes a later registration at the same address fail."""
    cudart = torch.cuda.cudart()
    err = cudart.cudaHostRegister(t.data_ptr(), t.numel() * t.element_size(), 0)
    if (err.value if hasattr(err, "value") else int(err)) != 0:
        return False
    if until_freed:
        weakref.finalize(t, cudart.cudaHostUnregister, t.data_ptr()).atexit = False
    return True


# ------------------------------------------------------------------ files
class Weights:
    """The tensors of a safetensors directory by name (the n-gram table's extra shard files left out)."""

    def __init__(self, directory: str):
        from safetensors import safe_open

        self.dir = directory
        self.where, self.handles = {}, {}
        for path in sorted(glob.glob(os.path.join(directory, "*.safetensors"))):
            if "extra-ngram" in os.path.basename(path):
                continue
            h = safe_open(path, framework="pt", device="cpu")
            self.handles[path] = h
            for k in h.keys():
                self.where[k] = path

    def __contains__(self, key):
        return key in self.where

    def get(self, key) -> torch.Tensor:
        return self.handles[self.where[key]].get_tensor(key)

    def keys(self):
        return self.where.keys()


class Rows:
    """A .npz of rows (one conversation per row, right-padded, ``lengths``); the first n."""

    def __init__(self, path: str, n: int | None = None):
        z = np.load(path)
        total = len(z["lengths"])
        n = total if n is None else int(n)
        if total < n:
            raise ValueError(f"{path} has {total} rows < {n}")
        self.ids = z["input_ids"][:n]
        self.lengths = z["lengths"][:n].astype(np.int64)
        self.n = n
        self.heldout = z["heldout"][:n].astype(bool) if "heldout" in z.files else None
        self.prompt_lens = z["prompt_lens"][:n].astype(np.int64) if "prompt_lens" in z.files else None
        self.names = [str(x) for x in z["ids"][:n]] if "ids" in z.files else [str(i) for i in range(n)]
        self.groups = [str(x) for x in z["groups"][:n]] if "groups" in z.files else [""] * n
        self.sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        self.path = os.path.abspath(path)

    def row(self, i: int) -> torch.Tensor:
        return torch.from_numpy(self.ids[i, : int(self.lengths[i])].astype(np.int64)).view(1, -1)


class TeacherCache:
    """The reference's final states (bf16 [positions, hidden], the rows packed by real length) in one file, and with
    ``ngram`` the PLE n-gram rows of each position (same shape). ``create`` makes the files (rank 0) and maps them for
    writing; otherwise they are mapped read-only. A directory made for other rows, another model or another width is
    refused, and so are files of the wrong size. ``extra``: more entries of meta.json that must match."""

    def __init__(
        self, directory: str, rows: Rows, hidden: int, model: str, create: bool, ngram=True, extra: dict | None = None
    ):
        self.offsets = np.concatenate([[0], np.cumsum(rows.lengths)]).astype(np.int64)
        self.lengths = rows.lengths
        tokens = int(self.offsets[-1])
        meta_path = os.path.join(directory, "meta.json")
        if ngram is None:
            if not os.path.exists(meta_path):
                raise ValueError(f"reference cache {directory} has no meta.json")
            with open(meta_path) as f:
                ngram = json.load(f).get("format", "").endswith("+ngram")
        self.has_ngram = bool(ngram)
        self.meta = {
            "format": "bf16-packed-rows+ngram" if ngram else "bf16-packed-rows",
            "rows": rows.path,
            "rows_sha256": rows.sha,
            "n": rows.n,
            "tokens": tokens,
            "hidden": hidden,
            "model": os.path.abspath(model),
            **(extra or {}),
        }
        if create and RANK == 0:
            os.makedirs(directory, exist_ok=True)
            if not os.path.exists(meta_path):
                with open(os.path.join(directory, "hidden.bin"), "wb") as f:
                    f.truncate(tokens * hidden * 2)
                if ngram:
                    with open(os.path.join(directory, "ngram.bin"), "wb") as f:
                        f.truncate(tokens * hidden * 2)
                with open(os.path.join(directory, "done.bin"), "wb") as f:
                    f.truncate(rows.n)
                with open(meta_path + ".tmp", "w") as f:
                    json.dump(self.meta, f, indent=1)
                os.replace(meta_path + ".tmp", meta_path)
        barrier()
        with open(meta_path) as f:
            old = json.load(f)
        if old != self.meta:
            raise ValueError(f"reference cache {directory} holds {old}, this run needs {self.meta}")
        # the files are made at full size, so a missing or short one is a broken cache (mapping it would read zeros)
        want = {
            "hidden.bin": tokens * hidden * 2,
            "done.bin": rows.n,
            **({"ngram.bin": tokens * hidden * 2} if ngram else {}),
        }
        for name, size in want.items():
            p = os.path.join(directory, name)
            got = os.path.getsize(p) if os.path.isfile(p) else None
            if got != size:
                raise ValueError(
                    f"reference cache {directory}: {name} is {got if got is not None else 'missing'}, "
                    f"want {size} bytes (a broken cache: give another directory)"
                )
        if int(np.fromfile(os.path.join(directory, "done.bin"), np.uint8).max(initial=0)) > 1:
            raise ValueError(f"reference cache {directory}: done.bin holds values other than 0 and 1 (broken)")
        self.h = torch.from_file(
            os.path.join(directory, "hidden.bin"), shared=create, size=tokens * hidden, dtype=BF16
        ).view(tokens, hidden)
        self.ng = (
            torch.from_file(os.path.join(directory, "ngram.bin"), shared=create, size=tokens * hidden, dtype=BF16).view(
                tokens, hidden
            )
            if ngram
            else None
        )
        self.done = torch.from_file(os.path.join(directory, "done.bin"), shared=create, size=rows.n, dtype=torch.uint8)

    def view(self, i: int) -> torch.Tensor:
        return self.h[int(self.offsets[i]) : int(self.offsets[i + 1])]

    def ngram_view(self, i: int):
        """The row's n-gram rows (None when the cache has none: the lookup then reads the table)."""
        if self.ng is None:
            return None
        return self.ng[int(self.offsets[i]) : int(self.offsets[i + 1])]

    def complete(self) -> bool:
        return bool(self.done.all())


# ------------------------------------------------------------------ model pieces
def modeling():
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    require_batched_qsa(M)
    return M


def text_config(model_dir: str):
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_dir)
    t = cfg.get_text_config()
    cfg._attn_implementation = "sdpa"
    t._attn_implementation = "sdpa"
    if hasattr(t, "quantization_config"):
        try:
            del t.quantization_config
        except AttributeError:
            pass
    return t


def set_module(root: nn.Module, name: str, module: nn.Module):
    parent, _, child = name.rpartition(".")
    setattr(root.get_submodule(parent) if parent else root, child, module)


def load_fp(module: nn.Module, prefix: str, W: Weights, skip=(), fallback: Weights | None = None):
    """Read module's parameters and buffers from W (floats in the module's dtype); what W lacks from fallback."""
    for name, t in list(module.named_parameters(recurse=True)) + list(module.named_buffers(recurse=True)):
        if any(name == s or name.startswith(s + ".") for s in skip):
            continue
        key = prefix + name
        if key in W:
            src = W.get(key)
        elif fallback is not None and key in fallback:
            src = fallback.get(key)
            log(f"{key}: not in the checkpoint, read from {fallback.dir}")
        else:
            raise KeyError(f"{key} is not in {W.dir}")
        if tuple(src.shape) != tuple(t.shape):
            raise ValueError(f"{key}: {tuple(src.shape)} != {tuple(t.shape)}")
        with torch.no_grad():
            t.data.copy_(src.to(t.dtype))
        if isinstance(t, nn.Parameter):
            t.requires_grad_(False)


class IndexerReplay:
    """The QSA indexer's selection (top-k positions) recorded in the forward and replayed when the backward recomputes
    the layer (the selection has no gradient)."""

    mode = None
    cache: dict = {}

    @classmethod
    def install(cls, M):
        Ix = M.Qwen4MoeTextQSAIndexer
        if getattr(Ix.forward, "_e2e_replay", False):
            return
        orig = Ix.forward

        def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
            key = getattr(self, "_e2e_key", None)
            if cls.mode == "replay" and key in cls.cache:
                return cls.cache[key]
            out = orig(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
            if cls.mode == "record" and key is not None:
                cls.cache[key] = out.detach()
            return out

        forward._e2e_replay = True
        Ix.forward = forward


def require_batched_qsa(M):
    """transformers' batched QSA (5.26: the indexer takes ``cache`` and returns top-k positions; the mask comes from
    ``create_compression_mask``)."""
    import inspect

    params = inspect.signature(M.Qwen4MoeTextQSAIndexer.forward).parameters
    if "cache" not in params or not hasattr(M, "create_compression_mask"):
        raise RuntimeError(
            "Qwen4-MoE support needs transformers' batched QSA (indexer(cache=...) returning top-k indices)"
        )


def skeleton(M, tcfg, i: int) -> nn.Module:
    with torch.device("meta"):
        layer = M.Qwen4MoeTextDecoderLayer(tcfg, i)
    layer = layer.to(BF16)
    if layer.layer_type != "linear_attention":
        layer.self_attn.indexer._e2e_key = i
    return layer


def make_ctx(M, tcfg, rotary, ids: torch.Tensor) -> dict:
    """A decoder layer's arguments for one row (batch 1, no padding), built as transformers' Qwen4MoeTextModel.forward
    does (no cache, an all-ones attention mask): the compression mask, the recurrent mask, rotary on the (4, 1, T)
    positions without the text one, the PLE ids."""
    T = ids.shape[1]
    emb = torch.empty((1, T, tcfg.hidden_size), dtype=BF16, device=ids.device)
    pos3 = torch.arange(T, device=ids.device).view(1, 1, -1).expand(4, 1, -1)[1:]
    attn = torch.ones((1, T), dtype=torch.long, device=ids.device)
    kw = dict(config=tcfg, inputs_embeds=emb, attention_mask=attn, cache=None)
    causal = M.create_compression_mask(**kw)
    conv = M.create_recurrent_attention_mask(**kw)
    ple_ids = ids
    if tcfg.ple_layer_ids and conv is not None:
        eos = tcfg.eos_token_id[0] if isinstance(tcfg.eos_token_id, list) else tcfg.eos_token_id
        ple_ids = torch.where(conv.bool(), ids, eos)
    with torch.no_grad():
        pe = rotary(emb, pos3)
    return dict(position_embeddings=pe, attention_mask=causal, conv_mask=conv, ple_input_ids=ple_ids)


def dense_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """transformers' Qwen4MoeTextExperts computation without a host sync per expert (the rows sorted once)."""
    k = top_k_index.shape[-1]
    eid = top_k_index.reshape(-1)
    order = torch.argsort(eid, stable=True)
    ids, counts = torch.unique_consecutive(eid.index_select(0, order), return_counts=True)
    tok = torch.div(order, k, rounding_mode="floor")
    xs = hidden_states.index_select(0, tok)
    outs = torch.empty_like(xs)
    s = 0
    for e, c in zip(ids.tolist(), counts.tolist()):
        if e >= self.num_experts:
            s += c
            outs[s - c : s] = 0
            continue
        g, u = F.linear(xs[s : s + c], self.gate_up_proj[e]).chunk(2, dim=-1)
        outs[s : s + c] = F.linear(self.act_fn(g) * u, self.down_proj[e])
        s += c
    outs = outs * top_k_weights.reshape(-1).index_select(0, order)[:, None].to(outs.dtype)
    return torch.zeros_like(hidden_states).index_add_(0, tok, outs.to(hidden_states.dtype))


def ngram_lookup(model_dir: str):
    from auto_round.modeling.qwen4_moe_ngram import NGramLookup, table_dir_from_env

    return NGramLookup(model_dir, table_dir_from_env())


# ------------------------------------------------------------------ reference
def fill_reference_cache(model: str, rows: Rows, directory: str, chunk_gib: float = 0.0, ngram: bool = True) -> None:
    """Fill (or finish) the reference cache of rows in directory from the BF16 model (all ranks take part)."""
    M = modeling()
    tcfg = text_config(model)
    cache = TeacherCache(directory, rows, tcfg.hidden_size, model, create=True, ngram=ngram)
    if cache.complete():
        log("reference cache is complete already:", directory)
        return
    W = Weights(model)
    H = tcfg.hidden_size * tcfg.hc_count
    rotary = M.Qwen4MoeTextRotaryEmbedding(config=tcfg).to(DEV)
    with torch.device("meta"):
        mixer = M.Qwen4MoeTextGatedResidual(tcfg, use_combine=False)
    mixer = mixer.to(BF16).to_empty(device=DEV)
    load_fp(mixer, PFX + "hyper_connection_mixer.", W)
    # the rows go through the layers in chunks of consecutive rows whose positions fit chunk_gib of hidden states per
    # rank (0: all rows at once); each rank takes every world-th row of a chunk; a finished chunk is skipped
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
            f"this rank holds {len(mine)} rows / {tokens} positions = {tokens * H * 2 / 2**30:.1f} GiB of hidden states"
        )
        stash = torch.empty((tokens, H), dtype=BF16)
        reg = host_register(stash)
        emb = W.get(PFX + "embed_tokens.weight").to(BF16)
        for j, r in enumerate(mine):
            stash[offs[j] : offs[j + 1]] = F.embedding(rows.row(r)[0], emb).repeat(1, tcfg.hc_count)
        del emb

        def read_layer(i):
            prefix = f"{PFX}layers.{i}."
            return {
                k[len(prefix) :]: W.get(k) for k in W.keys() if k.startswith(prefix) and ".ngram_embedding." not in k
            }

        pool = concurrent.futures.ThreadPoolExecutor(1)
        nxt = pool.submit(read_layer, 0)
        t0 = time.time()
        for i in range(tcfg.num_hidden_layers):
            tl0 = time.time()
            sd = nxt.result()
            if i + 1 < tcfg.num_hidden_layers:
                nxt = pool.submit(read_layer, i + 1)
            layer = skeleton(M, tcfg, i)
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding = nn.Identity()
            layer.to_empty(device=DEV)
            for name, t in list(layer.named_parameters()) + list(layer.named_buffers()):
                if name not in sd:
                    raise KeyError(f"layer {i}: {name} missing in the BF16 checkpoint")
                with torch.no_grad():
                    t.data.copy_(sd[name].to(t.dtype))
                t.requires_grad_(False)
            del sd
            ng = None
            if layer.ple is not None:
                ng = ngram_lookup(model)
                layer.ple.ple_embedding.ngram_embedding = ng
            layer.mlp.experts.forward = types.MethodType(dense_experts_forward, layer.mlp.experts)
            layer.eval()
            tload = time.time() - tl0
            with torch.no_grad():
                for j, r in enumerate(mine):
                    ids = rows.row(r).to(DEV)
                    h = stash[offs[j] : offs[j + 1]].to(DEV, non_blocking=True).unsqueeze(0)
                    if ng is not None:
                        ng.sink = cache.ngram_view(r)  # None when the cache keeps no n-gram rows
                    out = layer(h, **make_ctx(M, tcfg, rotary, ids))
                    stash[offs[j] : offs[j + 1]].copy_(out[0], non_blocking=True)
                torch.cuda.synchronize()
            layer.mlp.experts.__dict__.pop("forward", None)  # break the bound method's cycle (else 5 GB stay)
            del layer, ng
            gc.collect()
            torch.cuda.empty_cache()
            barrier()
            el = time.time() - t0
            log(
                f"reference chunk {c + 1}/{len(chunks)} layer {i}: load {tload:.0f} s, {time.time() - tl0:.0f} s, "
                f"chunk {el / 60:.1f} min (left ~{el / (i + 1) * (tcfg.num_hidden_layers - i - 1) / 60:.0f} min)"
            )
        pool.shutdown()
        with torch.no_grad():  # the final hyper-connection mixer
            for j, r in enumerate(mine):
                h = stash[offs[j] : offs[j + 1]].to(DEV).unsqueeze(0)
                f = mixer(h)[0]
                cache.view(r).copy_(f.cpu())
                cache.done[r] = 1
        barrier()
        if reg:
            torch.cuda.cudart().cudaHostUnregister(stash.data_ptr())
        del stash
        gc.collect()
        log(
            f"reference chunk {c + 1}/{len(chunks)} done ({(time.time() - t0) / 60:.0f} min, "
            f"all {(time.time() - t_all) / 60:.0f} min)"
        )
    missing = int((cache.done == 0).sum())
    if missing:
        raise RuntimeError(f"reference cache {directory}: {missing} rows missing after the fill")
    log(f"reference cache done: {directory} ({cache.meta['tokens']} positions, {(time.time() - t_all) / 60:.0f} min)")


def open_reference_cache(model: str, rows: Rows, directory: str, chunk_gib: float = 0.0) -> TeacherCache:
    """The reference cache of rows in directory: filled first when the directory does not exist or is unfinished."""
    tcfg = text_config(model)
    meta = os.path.join(directory, "meta.json")
    if not os.path.exists(meta) or not TeacherCache(directory, rows, tcfg.hidden_size, model, False, None).complete():
        fill_reference_cache(model, rows, directory, chunk_gib)
    cache = TeacherCache(directory, rows, tcfg.hidden_size, model, create=False, ngram=None)
    if not cache.complete():
        raise ValueError(f"reference cache {directory} is incomplete")
    return cache


# ------------------------------------------------------------------ student
_ZOFF: dict = {}


def zoff_for(shape, off: int) -> torch.Tensor:
    key = (tuple(shape), off)
    if key not in _ZOFF:
        _ZOFF[key] = torch.full(shape, off, dtype=torch.uint8, device=DEV)
    return _ZOFF[key]


def ct_codes_to_kernel(K, packed_i32: torch.Tensor, bits: int, shape) -> torch.Tensor:
    """compressed-tensors' weight_packed (int32, signed values) as the container of Block-AP's kernels (uint8, unsigned codes)."""
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

    q = unpack_from_int32(packed_i32.to(DEV), bits, torch.Size(shape)).to(torch.int32)
    codes = q + 2 ** (bits - 1)
    return K.pack_codes(codes, K.container_bits(bits))


def dequantize_frozen(K, packed_i32: torch.Tensor, scale: torch.Tensor, bits: int, gs: int, shape) -> torch.Tensor:
    """The bf16 weight of a symmetric tensor that stays frozen, from its scale as stored. QLin rounds the scale to
    STE_DTYPE, as the export of a trained scale does; ct_finalize writes bf16 scales, which fp16 cannot always hold."""
    codes = ct_codes_to_kernel(K, packed_i32, bits, shape)
    s, zoff = scale.to(DEV).float(), zoff_for(scale.shape, 2 ** (bits - 1))
    return K.dq_forward(codes, zoff, s, K.container_bits(bits), gs, shape[1], out_dtype=BF16)


class QLin(nn.Module):
    """A dense quantized Linear: fixed integers (``packed``: a view of the layer's slot, or resident), trained log|s|."""

    def __init__(self, out_f, in_f, bits, gs, scale: torch.Tensor, name: str):
        super().__init__()
        self.out_features, self.in_features = int(out_f), int(in_f)
        self.bits, self.group_size = int(bits), int(gs)
        self.cbits = 2 if bits <= 2 else 4 if bits <= 4 else 8
        self.name = name
        s = scale.to(DEV).float()
        if not bool((s != 0).all()):
            raise ValueError(f"{name}: zero scale")
        self.sign = torch.where(s < 0, -1, 1).to(torch.int8) if bool((s < 0).any()) else None
        self.theta = nn.Parameter(s.abs().log())
        self.zoff = zoff_for(tuple(s.shape), 2 ** (self.bits - 1))
        self.scale_dtype = scale.dtype
        self.packed = None

    @property
    def nbytes(self):
        return self.out_features * self.in_features * self.cbits // 8

    def scale(self):
        s = self.theta.exp()
        s = s if self.sign is None else s * self.sign
        return s + (s.to(STE_DTYPE).float() - s).detach()

    def forward(self, x):
        from auto_round.algorithms.quantization.block_ap import kernels as K

        return K.DequantLinear.apply(x, self.scale(), self)


class LocalExpertsFn(torch.autograd.Function):
    """On the owning rank: the received rows (sorted by expert) through its experts. The scales' gradient (with respect
    to log|s|, fp32) is added to mod.grad[layer] directly, not returned to autograd. Weights are rebuilt each pass."""

    @staticmethod
    def forward(ctx, xs, anchor, mod, li, counts):
        from auto_round.algorithms.quantization.block_ap import kernels as K

        out = xs.new_empty(xs.shape)
        s0 = 0
        for l, c in zip(li, counts):
            wg, wu, wd = mod.weights(K, l, xs.dtype)
            x = xs[s0 : s0 + c]
            out[s0 : s0 + c] = F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd)
            s0 += c
        ctx.save_for_backward(xs)
        ctx.mod, ctx.li, ctx.counts = mod, li, counts
        return out

    @staticmethod
    def backward(ctx, gy):
        from auto_round.algorithms.quantization.block_ap import kernels as K

        (xs,) = ctx.saved_tensors
        mod = ctx.mod
        gy = gy.to(xs.dtype)
        gx = torch.empty_like(xs)
        I, H = mod.inter, mod.hidden
        s0 = 0
        for l, c in zip(ctx.li, ctx.counts):
            wg, wu, wd = mod.weights(K, l, xs.dtype)
            x, go = xs[s0 : s0 + c], gy[s0 : s0 + c]
            hg, hu = F.linear(x, wg), F.linear(x, wu)
            a = F.silu(hg) * hu
            ga = (go @ wd).float()
            gwd = go.t() @ a
            S, G, P = mod.s_slot, mod.grad[mod.cur_layer], mod.packed
            cb, gs = mod.cbits, mod.gs
            G[l, 2] += (
                K.dq_backward(gwd, P[l, 2].view(H, I * cb // 8), mod.z_d, cb, gs, I) * S[l, 2].view(H, -1)
            ).view(-1)
            hgf = hg.float()
            sg = torch.sigmoid(hgf)
            ghu = (ga * hgf * sg).to(xs.dtype)
            ghg = (ga * hu.float() * sg * (1 + hgf * (1 - sg))).to(xs.dtype)
            gx[s0 : s0 + c] = ghg @ wg + ghu @ wu
            G[l, 0] += (
                K.dq_backward(ghg.t() @ x, P[l, 0].view(I, H * cb // 8), mod.z_gu, cb, gs, H) * S[l, 0].view(I, -1)
            ).view(-1)
            G[l, 1] += (
                K.dq_backward(ghu.t() @ x, P[l, 1].view(I, H * cb // 8), mod.z_gu, cb, gs, H) * S[l, 1].view(I, -1)
            ).view(-1)
            s0 += c
        return gx, None, None, None, None


class EPQuantExperts(nn.Module):
    """One layer's routed experts. Expert e belongs to rank e % world; only its owner holds its integers (a view of the
    slot) and log|s|."""

    def __init__(
        self, layer_idx: int, num_experts: int, hidden: int, inter: int, n_own: int, store, bits: int, gs: int
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.bits, self.gs = int(bits), int(gs)
        self.cbits = 2 if bits <= 2 else 4 if bits <= 4 else 8
        self.num_experts, self.hidden, self.inter, self.n_own = num_experts, hidden, inter, n_own
        self.store = store  # the training state (theta / sign / grad) lives in the student, across layers
        self.packed = None  # [n_own, 3, I*H*cbits/8] uint8 (a view of the slot)
        self.s_slot = None  # [n_own, 3, I*H/gs] fp32: this layer's scales (rebuilt from theta when the layer is used)
        self.cur_layer = layer_idx
        self.z_gu = zoff_for((inter, hidden // self.gs), 2 ** (self.bits - 1))
        self.z_d = zoff_for((hidden, inter // self.gs), 2 ** (self.bits - 1))
        self.anchor = torch.zeros((), device=DEV, requires_grad=True)

    @property
    def grad(self):
        return self.store.e_grad

    def weights(self, K, l, dtype):
        I, H = self.inter, self.hidden
        P, S = self.packed, self.s_slot
        cb, gs = self.cbits, self.gs
        wg = K.dq_forward(P[l, 0].view(I, H * cb // 8), self.z_gu, S[l, 0].view(I, -1), cb, gs, H, out_dtype=dtype)
        wu = K.dq_forward(P[l, 1].view(I, H * cb // 8), self.z_gu, S[l, 1].view(I, -1), cb, gs, H, out_dtype=dtype)
        wd = K.dq_forward(P[l, 2].view(H, I * cb // 8), self.z_d, S[l, 2].view(H, -1), cb, gs, I, out_dtype=dtype)
        return wg, wu, wd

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
        ys = LocalExpertsFn.apply(x.index_select(0, perm), self.anchor, self, li, counts)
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
        # deterministic gather and sum: an index_add (atomic) adds in a varying order, which the routing of 40 layers
        # amplifies into losses that move by several % between runs on the same input. The rows sent are each token
        # repeated top_k times, permuted by perm (the backward sums the top_k copies); the rows that come back are put
        # in their (token, k) order and summed over k in fp32
        x_send = hs.unsqueeze(1).expand(num_tokens, top_k, shape[-1]).reshape(-1, shape[-1]).index_select(0, perm)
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


def quantized_names(W: Weights) -> list[str]:
    """The checkpoint's pack-quantized linears, the MTP branch left out (it is not trained or read)."""
    return sorted(
        k[: -len(".weight_packed")] for k in W.keys() if k.endswith(".weight_packed") and not k.startswith("mtp.")
    )


def head_and_embed(W: Weights, largs: dict, K) -> dict[str, torch.Tensor]:
    """The embedding and lm_head as bf16, by name: dequantized once where the checkpoint quantized them (K, the Block-AP
    kernels, on DEV), the BF16 weight as written otherwise (AutoRound keeps both in BF16 unless asked)."""
    out = {}
    for n in (PFX + "embed_tokens", "lm_head"):
        if n + ".weight_packed" not in W:
            out[n] = W.get(n + ".weight").to(BF16)
            log(f"student: {n.removeprefix(PFX)} BF16 (not quantized)")
            continue
        bits, gs, _ = largs[n]
        shape = W.get(n + ".weight_shape").tolist()
        out[n] = dequantize_frozen(K, W.get(n + ".weight_packed"), W.get(n + ".weight_scale"), bits, gs, shape)
    return out


class Student:
    """The student, streamed layer by layer: the integers of the dense linears and of the rank's experts on the host,
    read into two GPU slots."""

    def __init__(self, ckpt: str, model: str, M, tcfg):
        from auto_round.algorithms.quantization.block_ap import kernels as K
        from auto_round.algorithms.quantization.block_ap.e2e import ct_layer_args

        self.M, self.tcfg, self.K = M, tcfg, K
        self.L = tcfg.num_hidden_layers
        H, I, E = tcfg.hidden_size, tcfg.moe_intermediate_size, tcfg.num_experts
        self.H, self.I, self.E = H, I, E
        self.own = [e for e in range(E) if e % WORLD == RANK]
        n_own = len(self.own)
        W = Weights(ckpt)
        Wb = Weights(model)
        with open(os.path.join(ckpt, "config.json")) as f:
            qcfg = json.load(f)["quantization_config"]
        self.ngram = None
        qnames = quantized_names(W)
        largs = ct_layer_args(qcfg, qnames)
        self.layers, self.dense = [], []  # dense[i] = [(QLin, offset), ...]
        self.layer_bytes, self.layer_off = [], []
        # the routed experts' scheme is per layer (e.g. W5 g128 and W4 g32 mixed); one scheme inside a layer
        self.e_scheme, self.e_bytes, self.e_gn = [], [], []
        for i in range(self.L):
            sch = {
                largs[f"{PFX}layers.{i}.mlp.experts.{e}.{proj}"]
                for e in range(E)
                for proj in ("gate_proj", "up_proj", "down_proj")
            }
            if len(sch) != 1:
                raise ValueError(f"layer {i}: routed experts with more than one scheme {sch}")
            bits, gs, sym = sch.pop()
            if not sym:
                raise ValueError(f"layer {i}: asymmetric experts are not supported")
            cb = 2 if bits <= 2 else 4 if bits <= 4 else 8
            self.e_scheme.append((bits, gs, cb))
            self.e_bytes.append(n_own * 3 * (I * H * cb // 8))
            self.e_gn.append(I * H // gs)
        log(
            "student: routed experts by layer "
            + ", ".join(
                f"W{b}g{g}x{sum(1 for x in self.e_scheme if x[:2] == (b, g))}"
                for b, g in sorted({x[:2] for x in self.e_scheme})
            )
        )
        # 1) skeletons, float weights, the dense QLin (their host bytes gathered into one store below)
        dense_codes = []
        checked = set()
        t0 = time.time()
        for i in range(self.L):
            lp = f"{PFX}layers.{i}."
            layer = skeleton(M, tcfg, i)
            mine = [n for n in qnames if n.startswith(lp) and ".mlp.experts." not in n]
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding = nn.Identity()
            for n in mine:
                set_module(layer, n[len(lp) :], nn.Identity())
            layer.mlp.experts = nn.Identity()
            layer.to_empty(device=DEV)
            load_fp(layer, lp, W, fallback=Wb)
            off, items = 0, []
            for n in mine:
                bits, gs, sym = largs[n]
                if not sym:
                    raise ValueError(f"{n}: asymmetric is not supported here")
                shape = W.get(n + ".weight_shape").tolist()
                q = QLin(shape[0], shape[1], bits, gs, W.get(n + ".weight_scale"), n)
                codes = ct_codes_to_kernel(K, W.get(n + ".weight_packed"), bits, shape)
                if (
                    bits not in checked
                ):  # the container equals compressed-tensors' dequantization (one linear per width)
                    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

                    ref = unpack_from_int32(W.get(n + ".weight_packed").to(DEV), bits, torch.Size(shape)).float()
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
            if layer.ple is not None:
                self.ngram = ngram_lookup(model)
                layer.ple.ple_embedding.ngram_embedding = self.ngram
            layer.mlp.experts = EPQuantExperts(i, E, H, I, n_own, self, *self.e_scheme[i][:2])
            layer.eval()
            self.layers.append(layer)
        tot = 0
        for b in self.layer_bytes:
            self.layer_off.append(tot)
            tot += b
        log(
            f"student: dense of {len(qnames) - E * 3 * self.L} linears, layers built in {time.time() - t0:.0f} s; "
            f"host bytes per rank {tot / 2**30:.1f} GiB (experts {sum(self.e_bytes) / 2**30:.1f})"
        )
        self.host = torch.empty(tot, dtype=torch.uint8)
        for i, off, codes in dense_codes:
            b = codes.reshape(-1)
            self.host[self.layer_off[i] + off : self.layer_off[i] + off + b.numel()].copy_(b)
        del dense_codes
        # 2) experts: this rank's integers and scales
        self.e_theta, self.e_sign, self.e_grad = [], [], []
        t0 = time.time()
        e_checked = set()
        for i in range(self.L):
            bits, gs, cb = self.e_scheme[i]
            GN = self.e_gn[i]
            base_off = self.layer_off[i] + self.layer_bytes[i] - self.e_bytes[i]
            hv = self.host[base_off : base_off + self.e_bytes[i]].view(n_own, 3, -1)
            sc = torch.empty((n_own, 3, GN), dtype=torch.float32, device=DEV)
            for li, e in enumerate(self.own):
                for p, proj in enumerate(("gate_proj", "up_proj", "down_proj")):
                    n = f"{PFX}layers.{i}.mlp.experts.{e}.{proj}"
                    shape = W.get(n + ".weight_shape").tolist()
                    codes = ct_codes_to_kernel(K, W.get(n + ".weight_packed"), bits, shape)
                    if (bits, gs, p) not in e_checked:  # the container, once per scheme and projection
                        from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

                        s_ = W.get(n + ".weight_scale").to(DEV).float()
                        ref = unpack_from_int32(W.get(n + ".weight_packed").to(DEV), bits, torch.Size(shape)).float()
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
                    hv[li, p].copy_(codes.reshape(-1))
                    sc[li, p] = W.get(n + ".weight_scale").to(DEV).float().reshape(-1)
            if not bool((sc != 0).all()):
                raise ValueError(f"layer {i}: zero expert scale")
            self.e_sign.append(torch.where(sc < 0, -1, 1).to(torch.int8) if bool((sc < 0).any()) else None)
            self.e_theta.append(nn.Parameter(sc.abs().log()))
            self.e_grad.append(torch.zeros_like(sc))
            del sc
            if i % 8 == 7:
                log(f"student: experts of layer {i} read ({time.time() - t0:.0f} s)")
        self.e_scale_dtype = W.get(f"{PFX}layers.0.mlp.experts.0.gate_proj.weight_scale").dtype
        self.registered = host_register(self.host, until_freed=True)
        log(f"student: host store {'pinned' if self.registered else 'NOT pinned'}")
        # 3) outside the layers: the embedding (looked up on the host, frozen), the mixer (trained), lm_head (frozen)
        deq = head_and_embed(W, largs, K)
        self.embed = deq[PFX + "embed_tokens"].cpu()
        self.head = deq["lm_head"].to(DEV)
        del deq
        with torch.device("meta"):
            mixer = M.Qwen4MoeTextGatedResidual(tcfg, use_combine=False)
        mixer = mixer.to(BF16)
        mp = PFX + "hyper_connection_mixer."
        mq = [n for n in qnames if n.startswith(mp)]
        for n in mq:
            set_module(mixer, n[len(mp) :], nn.Identity())
        mixer.to_empty(device=DEV)
        load_fp(mixer, mp, W, fallback=Wb)
        self.mixer_q = []
        for n in mq:
            bits, gs, sym = largs[n]
            shape = W.get(n + ".weight_shape").tolist()
            q = QLin(shape[0], shape[1], bits, gs, W.get(n + ".weight_scale"), n)
            q.packed = ct_codes_to_kernel(K, W.get(n + ".weight_packed"), bits, shape)
            set_module(mixer, n[len(mp) :], q)
            self.mixer_q.append(q)
        self.mixer = mixer.eval()
        self.rotary = M.Qwen4MoeTextRotaryEmbedding(config=tcfg).to(DEV)
        # 4) two GPU slots
        mx = max(self.layer_bytes)
        self.slots = [torch.empty(mx, dtype=torch.uint8, device=DEV) for _ in range(2)]
        self.s_slots = [torch.empty(n_own * 3 * max(self.e_gn), dtype=torch.float32, device=DEV) for _ in range(2)]
        self.loaded = [None, None]
        self.ready = [None, None]
        self.done = [None, None]
        self.stream = torch.cuda.Stream(DEV)
        self.n_own = n_own
        log(f"student ready: slot {mx / 2**30:.2f} GiB x2, cuda {torch.cuda.memory_allocated() / 2**30:.1f} GiB")

    def dense_params(self):
        out = []
        for items in self.dense:
            out += [q for q, _ in items]
        return out + self.mixer_q

    def prefetch(self, i):
        if i < 0 or i >= self.L:
            return
        k = i % 2
        if self.loaded[k] == i:
            return
        with torch.cuda.stream(self.stream):
            if self.done[k] is not None:
                self.stream.wait_event(self.done[k])
            n = self.layer_bytes[i]
            self.slots[k][:n].copy_(self.host[self.layer_off[i] : self.layer_off[i] + n], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.stream)
        self.loaded[k], self.ready[k] = i, ev

    def use(self, i):
        """Make layer i computable (wait for its slot, point the views and the experts' scales at it)."""
        self.prefetch(i)
        k = i % 2
        torch.cuda.current_stream().wait_event(self.ready[k])
        slot = self.slots[k]
        for q, off in self.dense[i]:
            q.packed = slot[off : off + q.nbytes].view(q.out_features, -1)
        ex = self.layers[i].mlp.experts
        eo = self.layer_bytes[i] - self.e_bytes[i]
        ex.packed = slot[eo : eo + self.e_bytes[i]].view(self.n_own, 3, -1)
        with torch.no_grad():
            s = self.s_slots[k][: self.n_own * 3 * self.e_gn[i]].view(self.n_own, 3, -1)
            torch.exp(self.e_theta[i], out=s)
            if self.e_sign[i] is not None:
                s.mul_(self.e_sign[i])
            s.copy_(s.to(STE_DTYPE))
        ex.s_slot = s
        ex.cur_layer = i
        return self.layers[i]

    def release(self, i):
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        self.done[i % 2] = ev

    def embed_ids(self, ids):
        h = F.embedding(ids.cpu(), self.embed).to(DEV, non_blocking=True)
        return h.repeat(1, 1, self.tcfg.hc_count)

    def forward_final(self, ids, ctx, stash=None):
        """The forward without gradients (stash keeps each layer's input); returns the states before the mixer."""
        h = self.embed_ids(ids)
        with torch.no_grad():
            for i in range(self.L):
                self.prefetch(i + 1)
                layer = self.use(i)
                if stash is not None:
                    stash.append(h)
                h = layer(h, **ctx)
                self.release(i)
        return h

    def backward_layers(self, stash, g, ctx):
        for i in reversed(range(self.L)):
            self.prefetch(i - 1)
            layer = self.use(i)
            x = stash[i]
            if i > 0:
                x.requires_grad_(True)
            with torch.enable_grad():
                out = layer(x, **ctx)
            torch.autograd.backward(out, g)
            g = x.grad if i > 0 else None
            stash[i] = None
            del out, x
            self.release(i)


class ChunkedKL2(torch.autograd.Function):
    """KL(p_t || p_s) averaged over positions, the teacher's logits from w_t, the student's from w_s (fp32 outputs of
    bf16 matmuls); the forward also computes dKL/dh_s = (q - p) @ w_s / n."""

    @staticmethod
    def forward(ctx, h_s, h_t, w_s, w_t, chunk):
        n = h_s.shape[0]
        need = ctx.needs_input_grad[0]
        grad = torch.empty_like(h_s) if need else None
        total = torch.zeros((), dtype=torch.float32, device=h_s.device)
        for st in range(0, n, chunk):
            sp = min(n, st + chunk)
            ls = torch.mm(h_s[st:sp], w_s.t(), out_dtype=torch.float32).log_softmax(-1)
            lt = torch.mm(h_t[st:sp].to(w_t.dtype), w_t.t(), out_dtype=torch.float32).log_softmax(-1)
            pt = lt.exp()
            total += (pt * (lt - ls)).sum()
            if need:
                gq = ls.exp_().sub_(pt).div_(n)
                grad[st:sp] = (gq.to(w_s.dtype) @ w_s).to(grad.dtype)
            del ls, lt, pt
        ctx.save_for_backward(grad)
        return total / n

    @staticmethod
    def backward(ctx, go):
        (grad,) = ctx.saved_tensors
        return grad * go.to(grad.dtype), None, None, None, None


def span(rows: Rows, r: int, loss_positions: str):
    """The measured positions [a, b) of row r: the response (prompt_len - 1 .. len - 2) or every position."""
    if loss_positions == "response":
        return int(rows.prompt_lens[r]) - 1, int(rows.lengths[r]) - 1
    return 0, int(rows.lengths[r])


class Scorer:
    """Row KL (and its gradient) of the student against a reference cache."""

    def __init__(self, student: Student, model: str, chunk: int):
        self.student, self.chunk = student, chunk
        Wb = Weights(model)
        self.w_t = Wb.get("lm_head.weight").to(DEV, BF16)
        del Wb

    def row_kl(self, rows: Rows, cache: TeacherCache, r: int, loss_positions: str, grad: bool, scale: float = 1.0):
        st, M, tcfg = self.student, self.student.M, self.student.tcfg
        ids = rows.row(r).to(DEV)
        ctx = make_ctx(M, tcfg, st.rotary, ids)
        a, b = span(rows, r, loss_positions)
        h_t = cache.view(r)[a:b].to(DEV, non_blocking=True)
        # the n-gram rows: the cache's when it has them (no table read); otherwise read in the forward and the copy
        # reused when the backward recomputes
        ng_buf = None
        st.ngram.override = cache.ngram_view(r)
        st.ngram.sink = None
        if st.ngram.override is None and grad:
            ng_buf = torch.empty(
                (ids.shape[1], (tcfg.ngram_size - 1) * tcfg.heads_per_ngram * st.ngram.dim), dtype=BF16
            )
            st.ngram.sink = ng_buf
        if not grad:
            IndexerReplay.mode = None
            h = st.forward_final(ids, ctx)
            with torch.no_grad():
                f = st.mixer(h)[0][a:b]
                return float(ChunkedKL2.apply(f, h_t, st.head, self.w_t, self.chunk))
        stash = []
        IndexerReplay.cache.clear()
        IndexerReplay.mode = "record"
        h = st.forward_final(ids, ctx, stash)
        if ng_buf is not None:
            st.ngram.sink, st.ngram.override = None, ng_buf
        x = h.detach().requires_grad_(True)
        with torch.enable_grad():
            f = st.mixer(x)[0][a:b]
            loss = ChunkedKL2.apply(f, h_t, st.head, self.w_t, self.chunk)
            (loss * scale).backward()
        g = x.grad
        del x, f, h
        IndexerReplay.mode = "replay"
        st.backward_layers(stash, g, ctx)
        IndexerReplay.mode = None
        IndexerReplay.cache.clear()
        st.ngram.override = st.ngram.sink = None
        return float(loss.detach())


# ------------------------------------------------------------------ evaluation
def evaluate_kld_qwen4(
    ckpt: str,
    ref_model: str,
    datasets: dict[str, str],
    limit: int | None = None,
    cache_dir: str | None = None,
    chunk: int = 256,
) -> dict:
    """``auto_round eval --kld_dataset`` for Qwen4-MoE (under torchrun): each dataset's reference states come from
    cache_dir/<label> (filled first when it does not exist), then the student scores its rows."""
    from auto_round.eval.kld import KLDAccumulator

    if not cache_dir:
        raise ValueError("Qwen4-MoE evaluation needs --kld_cache DIR (the reference states of each dataset)")
    init_dist()
    M = modeling()
    IndexerReplay.install(M)
    rows, caches = {}, {}
    for label, path in datasets.items():
        rows[label] = Rows(path)
        n = min(limit, rows[label].n) if limit else rows[label].n
        if n % WORLD:
            raise ValueError(f"{label}: {n} rows do not split over {WORLD} ranks (every rank must run as many rows)")
        caches[label] = open_reference_cache(ref_model, rows[label], os.path.join(cache_dir, label))
    tcfg = text_config(ckpt)
    t0 = time.time()
    student = Student(ckpt, ref_model, M, tcfg)
    scorer = Scorer(student, ref_model, chunk)
    log(f"student built in {time.time() - t0:.0f} s")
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
        mine = list(range(n))[RANK::WORLD]
        vals = {r: scorer.row_kl(R, cache, r, loss_positions, grad=False) for r in mine}
        npos = {r: span(R, r, loss_positions)[1] - span(R, r, loss_positions)[0] for r in mine}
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
            f"group-equal {results[label]['group_equal_mean']:.6f} ({time.time() - t0:.0f} s)"
        )
    barrier()
    return results


# ------------------------------------------------------------------ training
def resolve_policy(cfg, ckpt: str) -> dict:
    """The lr of every bit width of the checkpoint (the MTP branch left out), the AdamW eps and the kept step, each with
    its source (e2e_qp.policy); a width without an lr raises ValueError before any weight is read."""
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
        k[: -len(".weight_packed")] for k in keys if k.endswith(".weight_packed") and not k.startswith("mtp.")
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


def policy_record(policy: dict) -> dict:
    return {
        "lr": {f"W{b}": c.as_dict() for b, c in sorted(policy["lr_plan"].items())},
        "adam_eps": policy["adam_eps"],
        "select": policy["select"],
        "formats": [{"bits": b, "group_size": g, "sym": s} for b, g, s in policy["formats"]],
    }


#: a refine setting the Qwen4-MoE trainer does not have, with the value that means "not asked for"
DENSE_ONLY = {
    "mode": "log",
    "teacher": "ram",
    "cache_batch": 8,
    "student_from_ct": False,
    "embed_on_host": False,
    "fused_norm": True,
    "ckpt_layers": "all",
    "calib_lens": "auto",
    "calib_meta": "auto",
}


def train_scales_qwen4(cfg, ckpt: str, output_dir: str | None = None) -> dict | None:
    """E2E-QP of a Qwen4-MoE checkpoint (under torchrun): train its scales as cfg (an E2EQPConfig with the defaults
    resolved) says and write the checkpoint with them to output_dir. With cfg.cache_only, fill the reference cache and
    stop. Returns the result on rank 0 (None elsewhere and with cache_only)."""
    asked = [k for k, v in DENSE_ONLY.items() if getattr(cfg, k) != v]
    if asked:
        raise ValueError(f"{', '.join(asked)}: not available for Qwen4-MoE (dense models only)")
    if not cfg.teacher_cache:
        raise ValueError("Qwen4-MoE needs --teacher_cache DIR (the reference states of the rows)")
    if not cfg.cache_only and not output_dir:
        raise ValueError("the trained checkpoint needs an output directory")
    if output_dir:
        output_dir = os.path.abspath(output_dir)
        if os.path.exists(output_dir):
            raise ValueError(f"{output_dir} exists")
    policy = resolve_policy(cfg, ckpt)  # before anything is loaded: a width without an lr stops here
    init_dist()
    M = modeling()
    rows = Rows(cfg.dataset, cfg.nsamples)
    t0 = time.time()
    if cfg.cache_only:
        fill_reference_cache(cfg.teacher_model, rows, cfg.teacher_cache, cfg.teacher_chunk_gib)
        barrier()
        return None
    cache = open_reference_cache(cfg.teacher_model, rows, cfg.teacher_cache, cfg.teacher_chunk_gib)
    t_teacher = time.time() - t0
    IndexerReplay.install(M)
    tcfg = text_config(ckpt)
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
        raise ValueError(f"accum {cfg.accum} is not a multiple of the {WORLD} ranks")
    if cfg.loss_positions == "response" and rows.prompt_lens is None:
        raise ValueError(f"loss_positions response: {rows.path} has no prompt_lens")
    vs = set(val)
    train = [r for r in allrows if r not in vs]
    steps_per_epoch = len(train) // cfg.accum
    total_steps = round(cfg.epochs * steps_per_epoch)
    if cfg.max_steps:
        total_steps = min(total_steps, cfg.max_steps)
    log(
        f"train {len(train)} rows, val {len(val)}, accum {cfg.accum} ({cfg.accum // WORLD} micro steps), "
        f"{steps_per_epoch} steps/epoch, total {total_steps}"
    )

    student = Student(ckpt, cfg.teacher_model, M, tcfg)
    scorer = Scorer(student, cfg.teacher_model, cfg.kl_chunk)
    from auto_round.algorithms.quantization.e2e_qp.policy import lr_groups

    plan = policy["lr_plan"]
    lr_bits = {b: c.lr for b, c in sorted(plan.items())}
    unplanned = sorted({q.bits for q in student.dense_params()} | {s[0] for s in student.e_scheme})
    unplanned = [b for b in unplanned if b not in plan]
    if unplanned:
        raise ValueError(f"no lr planned for W{unplanned}")
    # one group per lr in ascending lr, dense first, then the experts
    d_groups = lr_groups((q.theta, plan[q.bits].lr) for q in student.dense_params())
    e_groups = lr_groups((th, plan[student.e_scheme[i][0]].lr) for i, th in enumerate(student.e_theta))
    e_lr = {lr: len(ps) for lr, ps in e_groups}
    groups = [{"params": ps, "lr": lr, "base_lr": lr} for lr, ps in d_groups]
    groups += [{"params": ps, "lr": lr, "base_lr": lr} for lr, ps in e_groups]
    for p, g in zip(student.e_theta, student.e_grad):
        p.grad = g
    opt = torch.optim.AdamW(groups, lr=min(lr_bits.values()), weight_decay=0.0, eps=adam_eps, fused=True)
    log(
        "AdamW groups (lr: tensors): dense "
        + ", ".join(f"{lr:.3g}: {len(ps)}" for lr, ps in d_groups)
        + "; experts "
        + ", ".join(f"{lr:.3g}: {len(ps)}" for lr, ps in e_groups)
    )
    dense_thetas = [q.theta for q in student.dense_params()]
    n_dense = sum(p.numel() for p in dense_thetas)
    n_exp = sum(p.numel() for p in student.e_theta)
    log(
        f"lr {policy['lr_line']}; AdamW eps {adam_eps:g} ({policy['adam_eps']['source']}); "
        f"kept step {select} ({policy['select']['source']})"
    )
    log(
        f"scales: dense {n_dense / 1e6:.1f}M (lr by bits {lr_bits}), experts on this rank {n_exp / 1e6:.1f}M "
        f"(lr {e_lr}); cuda {torch.cuda.memory_allocated() / 2**30:.1f} GiB"
    )

    def row_kl(r, grad, scale=1.0):
        return scorer.row_kl(rows, cache, r, cfg.loss_positions, grad, scale)

    def held_out():
        mine = val[RANK::WORLD]
        vals = [row_kl(r, grad=False) for r in mine]
        t = torch.tensor([sum(vals), float(len(vals))], device=DEV, dtype=torch.float64)
        if WORLD > 1:
            dist.all_reduce(t)
        return float(t[0] / t[1])

    def snapshot():
        return (
            [p.detach().to("cpu", copy=True) for p in dense_thetas],
            [p.detach().to("cpu", copy=True) for p in student.e_theta],
        )

    def sqrt_v(step):
        beta2 = 0.999
        xs = torch.cat([opt.state[p]["exp_avg_sq"].flatten()[::97] for p in student.e_theta if p in opt.state])
        xd = torch.cat([opt.state[p]["exp_avg_sq"].flatten()[::7] for p in dense_thetas if p in opt.state])
        out = []
        for name, v in (("experts", xs), ("dense", xd)):
            v = (v / (1 - beta2**step)).sqrt()
            qs = torch.quantile(v[:4_000_000].float(), torch.tensor([0.1, 0.5, 0.9], device=v.device))
            out.append(f"{name} " + " / ".join(f"{float(q):.2e}" for q in qs))
        log(f"step {step} sqrt(v) p10/p50/p90: " + "; ".join(out) + f" (eps {adam_eps:.0e})")

    t_start = time.time()
    v0 = held_out() if val else float("nan")
    log(f"step 0 held-out KL {v0:.6f} ({time.time() - t_start:.0f} s)")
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
        batch = sorted(batch, key=lambda r: -int(rows.lengths[r]))  # the ranks' rows of a micro step of similar length
        loss_sum = 0.0
        for m in range(cfg.accum // WORLD):
            r = batch[m * WORLD + RANK]
            loss_sum += row_kl(r, grad=True, scale=1.0 / len(batch))
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in dense_thetas]
        flat = torch.cat([g.reshape(-1) for g in grads] + [torch.tensor([loss_sum], device=DEV)])
        if WORLD > 1:
            dist.all_reduce(flat)
        o = 0
        for p, g in zip(dense_thetas, grads):
            p.grad = flat[o : o + g.numel()].view_as(p)
            o += g.numel()
        loss_step = float(flat[-1]) / len(batch)
        # clip by the global norm (the dense gradients are the same on every rank: counted once; the experts' summed)
        dn = sum(float(p.grad.float().pow(2).sum()) for p in dense_thetas)
        en = torch.stack([g.pow(2).sum() for g in student.e_grad]).sum().double()
        if WORLD > 1:
            dist.all_reduce(en)
        norm = math.sqrt(dn + float(en))
        if cfg.clip_grad > 0 and norm > cfg.clip_grad:
            c = cfg.clip_grad / (norm + 1e-6)
            for p in dense_thetas:
                p.grad.mul_(c)
            for g in student.e_grad:
                g.mul_(c)
        opt.step()
        for p in dense_thetas:
            p.grad = None
        for g in student.e_grad:
            g.zero_()
        del flat, grads
        step += 1
        if step in (1, steps_per_epoch, total_steps):
            sqrt_v(step)
        f = 1 / cfg.min_lr_factor + (1 - 1 / cfg.min_lr_factor) * (1 + math.cos(math.pi * step / total_steps)) / 2
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f
        losses.append(loss_step)
        if cfg.log_every and (step % cfg.log_every == 0 or step <= 3):
            recent = losses[-cfg.log_every :]
            el = time.time() - t_train
            log(
                f"step {step}/{total_steps} train KL {sum(recent) / len(recent):.6f} grad norm {norm:.3e} "
                f"({el / step:.1f} s/step, left ~{el / step * (total_steps - step) / 3600:.1f} h, "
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
            log(f"step {step}/{total_steps} held-out KL {v:.6f}{mark} ({(time.time() - t_train) / 60:.0f} min)")
    t_train = time.time() - t_train
    kept = best_step if select == "best" else total_steps
    log(
        f"trained {total_steps} steps in {t_train / 3600:.2f} h; best step {best_step} held-out {best_value:.6f}; "
        f"writing the scales of step {kept} (select {select})"
    )
    if select == "best" and best_state is not None:
        with torch.no_grad():
            for p, s in zip(dense_thetas, best_state[0]):
                p.copy_(s.to(DEV))
            for p, s in zip(student.e_theta, best_state[1]):
                p.copy_(s.to(DEV))
    from auto_round.algorithms.quantization.e2e_qp.dense import RESULT_NAME
    from auto_round.algorithms.quantization.e2e_qp.record import partial_dir, publish, write_json_atomic

    # each rank writes its own experts' scales (rank 0 also the dense ones) to a directory of this attempt; rank 0
    # copies the parent with them into a partial directory next to output_dir and renames it when complete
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

    export_barrier()  # the others wait while rank 0 writes (on the gloo group of init_dist: it can take > 10 min)
    return result


def dump_scales(student: Student, directory: Path) -> None:
    """The current scales in the checkpoint's dtype to directory/rank<R>.safetensors (each rank its experts, rank 0
    also the dense ones and the mixer's)."""
    from safetensors.torch import save_file

    if RANK == 0:
        directory.mkdir(parents=True, exist_ok=True)
    barrier()
    mine = {}
    with torch.no_grad():
        for i in range(student.L):
            s = student.e_theta[i].exp()
            if student.e_sign[i] is not None:
                s = s * student.e_sign[i]
            s = s.to(student.e_scale_dtype).cpu()
            for li, e in enumerate(student.own):
                for p, proj in enumerate(("gate_proj", "up_proj", "down_proj")):
                    shp = (student.I, -1) if p < 2 else (student.H, -1)
                    mine[f"{PFX}layers.{i}.mlp.experts.{e}.{proj}.weight_scale"] = s[li, p].view(shp).contiguous()
        if RANK == 0:
            for q in student.dense_params():
                mine[q.name + ".weight_scale"] = q.scale().detach().to(q.scale_dtype).cpu().contiguous()
    save_file(mine, str(directory / f"rank{RANK}.safetensors.tmp"))
    os.replace(directory / f"rank{RANK}.safetensors.tmp", directory / f"rank{RANK}.safetensors")
    del mine
    barrier()


#: files of the parent that describe the parent's own run, not this checkpoint
PARENT_ONLY = ("e2e_qp_result.json",)


def write_ckpt(src: str, dst: Path, scales_dir: Path, ranks: int | None = None) -> int:
    """Copy the parent checkpoint src to dst with the scales of scales_dir/rank*.safetensors in place of its
    weight_scale tensors (every trained scale must replace one, with the same shape and dtype). The n-gram shard files
    are hard-linked (copied across file systems), directories copied, the parent's own result left out. Returns how
    many scales were replaced."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    files = sorted(scales_dir.glob("rank*.safetensors"))
    if ranks is not None and sorted(p.name for p in files) != sorted(f"rank{r}.safetensors" for r in range(ranks)):
        raise RuntimeError(f"{scales_dir}: {[p.name for p in files]}, want rank0..rank{ranks - 1}")
    new = {}
    for p in files:
        with safe_open(str(p), framework="pt") as f:
            for k in f.keys():
                if k in new:
                    raise RuntimeError(f"{k} in two rank files of {scales_dir}")
                new[k] = f.get_tensor(k)
    dst.mkdir(parents=True, exist_ok=True)
    replaced = 0
    for path in sorted(glob.glob(os.path.join(src, "*"))):
        name = os.path.basename(path)
        target = dst / name
        if os.path.isdir(path) and not name.startswith("."):
            if not target.exists():
                shutil.copytree(path, target)
            continue
        if not os.path.isfile(path) or name.startswith(".") or name in PARENT_ONLY:
            continue
        if name.endswith(".safetensors") and "extra-ngram" not in name:
            with safe_open(path, framework="pt") as f:
                meta = f.metadata()
                out = {}
                for k in f.keys():
                    t = f.get_tensor(k)
                    if k in new:
                        if new[k].shape != t.shape or new[k].dtype != t.dtype:
                            raise ValueError(f"{k}: {tuple(new[k].shape)} {new[k].dtype} vs {tuple(t.shape)} {t.dtype}")
                        t = new[k]
                        replaced += 1
                    out[k] = t
            save_file(out, str(target), metadata=meta)
            del out
        elif "extra-ngram" in name:
            try:
                os.link(path, target)
            except OSError:
                shutil.copy2(path, target)
        else:
            shutil.copy2(path, target)
    if replaced != len(new):
        raise RuntimeError(f"replaced {replaced} scales, trained {len(new)}")
    log(f"checkpoint: {replaced} weight_scale replaced -> {dst}")
    return replaced
