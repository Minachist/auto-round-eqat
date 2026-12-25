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
"""Block-AP quantizer: block-wise AdamW training of weights, scales and zero points."""

from __future__ import annotations

import math
import os
import random
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import torch

from auto_round.algorithms.quantization.block_ap import expert_parallel as _ep
from auto_round.algorithms.quantization.block_ap.config import BlockAPConfig
from auto_round.algorithms.quantization.block_ap.expert_stack import stack_wrappers
from auto_round.algorithms.quantization.block_ap.stream_kernels import batch_mse, row_mse, weighted_mse
from auto_round.algorithms.quantization.block_ap.token_pack import context_linears
from auto_round.algorithms.quantization.block_ap.wrapper import WrapperLinearBlockAP
from auto_round.algorithms.quantization.sign_round.quantizer import SignRoundQuantizer, resolve_loss_device
from auto_round.algorithms.registry import register_quantizer
from auto_round.compressors.utils import IndexSampler
from auto_round.logger import logger
from auto_round.utils.device_manager import device_manager
from auto_round.wrapper import wrapper_block


def _cosine_lr(base_lr: float, min_lr: float, step: int, total: int) -> float:
    """``CosineAnnealingLR`` (T_max=total, eta_min=min_lr) after ``step`` scheduler steps."""
    if total <= 0:
        return base_lr
    return min_lr + (base_lr - min_lr) * (1 + math.cos(math.pi * min(step, total) / total)) / 2


def _token_rel_loss(pred: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean over tokens of ``|pred - ref|^2 / |ref|^2`` (``mask``: [..., tokens, 1] of 0/1)."""
    pred, ref = pred.float(), ref.float()
    err = (pred - ref).pow(2).sum(-1)
    norm = ref.pow(2).sum(-1).clamp_min(1e-12)
    rel = err / norm
    if mask is None:
        return rel.mean()
    weight = mask.squeeze(-1).to(rel.dtype)
    return (rel * weight).sum() / weight.sum().clamp_min(1.0)


def _kl_full_loss(
    pred: torch.Tensor, ref: torch.Tensor, a_mat: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Mean over tokens of ``mean_c ((pred - ref) @ A)^2`` (``mask``: [..., tokens, 1] of 0/1)."""
    err = (pred.float() - ref.float()) @ a_mat
    per_token = err.pow(2).mean(-1)
    if mask is None:
        return per_token.mean()
    weight = mask.squeeze(-1).to(per_token.dtype)
    return (per_token * weight).sum() / weight.sum().clamp_min(1.0)


class _HostBatchPrefetcher:
    """Stage the next micro batch's inputs and targets from host pools on a side CUDA stream.

    ``plan`` is the whole sequence of micro-batch sample indices (drawn up front from the
    same sampler, so the order is unchanged). While micro batch ``k`` computes, the copies
    of ``k + 1`` run on the copy stream. ``dim=1`` joins the samples along the tokens (rows of any lengths).
    """

    #: micro batches read ahead into page-locked memory (pools in files or pageable memory)
    READ_AHEAD = 3

    def __init__(self, inputs, outputs, plan, device, loss_device, dim=0):
        self.dim = dim
        # A copy from pageable memory (a pool file: maybe a read from the drive) blocks the caller. A thread
        # collects those micro batches in page-locked memory, and the training thread only starts the transfers.
        self.reads, self.reader = {}, None
        if any(self._pageable(pool, i) for pool in (inputs, outputs) for i in {j for idx in plan for j in idx}):
            self.reader = ThreadPoolExecutor(1, thread_name_prefix="bap-read")
        self.inputs, self.outputs, self.plan = inputs, outputs, plan
        self.device = torch.device(device)
        self.loss_device = torch.device(loss_device) if loss_device is not None else self.device
        self.stream = torch.cuda.Stream(self.device)
        self.pending = {}
        self._submit(0)

    @staticmethod
    def _pageable(pool, i) -> bool:
        return pool[i].device.type == "cpu" and not pool[i].is_pinned()

    def _read(self, idx):
        """The micro batch joined in page-locked memory: ``(inputs, outputs)``."""
        from auto_round.algorithms.packed_pool import PackedActivation

        def join(parts):
            shape = list(parts[0].shape)
            shape[self.dim] = sum(p.shape[self.dim] for p in parts)
            out = torch.empty(shape, dtype=parts[0].dtype, pin_memory=True)
            for p, view in zip(parts, out.split([p.shape[self.dim] for p in parts], dim=self.dim)):
                view.copy_(p)
            return out

        def joined(pool):
            parts = [pool[i] for i in idx]
            if any(self._pageable(pool, i) for i in idx) and all(p.device.type == "cpu" for p in parts):
                if all(isinstance(p, PackedActivation) for p in parts):
                    return PackedActivation(
                        join([p.codes for p in parts]), join([p.scale for p in parts]), parts[0].dtype
                    )
                if not any(isinstance(p, PackedActivation) for p in parts):
                    return join(parts)
            return None

        return joined(self.inputs), joined(self.outputs)

    def close(self):
        if self.reader is not None:
            self.reader.shutdown(wait=True, cancel_futures=True)

    def _gather(self, pool, idx, device):
        first = pool[idx[0]]
        if self.dim == 1:
            return torch.cat([pool[i].to(device, non_blocking=True) for i in idx], dim=1)
        n0 = first.shape[0]
        out = torch.empty((n0 * len(idx),) + tuple(first.shape[1:]), dtype=first.dtype, device=device)
        for j, i in enumerate(idx):
            out[j * n0 : (j + 1) * n0].copy_(pool[i], non_blocking=True)
        return out

    def _submit(self, k):
        if k >= len(self.plan) or k in self.pending:
            return
        idx = self.plan[k]
        host = (None, None)
        if self.reader is not None:
            for j in range(k, min(len(self.plan), k + self.READ_AHEAD)):
                if j not in self.reads and j not in self.pending:
                    self.reads[j] = self.reader.submit(self._read, self.plan[j])
            host = self.reads.pop(k).result()
        with torch.cuda.stream(self.stream):
            pairs = ((self.inputs, host[0], self.device), (self.outputs, host[1], self.loss_device))
            x, ref = (
                self._gather(pool, idx, dev) if h is None else h.to(dev, non_blocking=True) for pool, h, dev in pairs
            )
            event = torch.cuda.Event()
            event.record(self.stream)
        self.pending[k] = (x, ref, event)

    def get(self, k):
        self._submit(k)
        x, ref, event = self.pending.pop(k)
        main = torch.cuda.current_stream(self.device)
        main.wait_event(event)
        x.record_stream(main)
        ref.record_stream(main)
        self._submit(k + 1)
        return x, ref


class _ShardStream:
    """An endless shuffled walk over one rank's training samples (reshuffled when exhausted)."""

    def __init__(self, indices, rng):
        self.indices, self.rng = list(indices), rng
        self.order, self.pos = [], 0

    def take(self, n):
        out = []
        while len(out) < n:
            if self.pos >= len(self.order):
                self.order = self.indices[:]
                self.rng.shuffle(self.order)
                self.pos = 0
            k = min(n - len(out), len(self.order) - self.pos)
            out.extend(self.order[self.pos : self.pos + k])
            self.pos += k
        return out


class _LengthMatchedStream(_ShardStream):
    """:class:`_ShardStream` for rows that cost more or less with their length (joined rows of a MoE block, rows whose
    padding is left out): the ranks wait for each other in every MoE layer and in the gradient reduction, so a step
    takes as long as the rank with the most tokens. Each rank orders its samples by length and all of them draw the same
    places in that order (``rng`` is the same on every rank), one from each of ``per_step`` bands from short to long:
    the ranks' forwards hold about as many tokens as each other, and a step's as the next one's. A pass still takes
    every sample at most once; the few that do not fill a step are drawn anew for each pass."""

    def __init__(self, indices, lengths, rng, per_step: int):
        super().__init__(sorted(indices, key=lambda i: (lengths[i], i)), rng)
        self.per_step = per_step

    def take(self, n):
        if self.pos >= len(self.order):
            steps = len(self.indices) // self.per_step
            places = sorted(self.rng.sample(range(len(self.indices)), steps * self.per_step))
            bands = [places[b * steps : (b + 1) * steps] for b in range(self.per_step)]
            for band in bands:
                self.rng.shuffle(band)
            self.order, self.pos = [self.indices[band[s]] for s in range(steps) for band in bands], 0
        out = self.order[self.pos : self.pos + n]
        self.pos += n
        return out


class _GradReducer:
    """Sum the step's gradients over the torchrun ranks, overlapped with the backward pass.

    The last micro batch's backward records, per quantized linear, a CUDA event right after
    it has written the fp32 weight-gradient buffer (the autograd thread only records events:
    collectives issued from it raced with the buffer writes). After ``backward()`` returns,
    while the GPU is still working through it, the main thread issues one all-reduce per
    buffer on a communication stream that waits only for that buffer's event, so each
    reduction starts as soon as its gradient exists. The collectives go out in one fixed
    order on every rank (reverse forward order), which NCCL needs; the trained fp
    parameters' gradients follow as one flat buffer.
    """

    def __init__(self, wrappers, fp_masters, comm_dtype=torch.float32):
        import torch.distributed as dist

        self.dist = dist
        self.order = list(reversed(wrappers))
        self.fp_masters = fp_masters
        self.comm_stream = torch.cuda.Stream()
        self.comm_dtype = comm_dtype
        # bf16 reduction: one staging buffer per layer (the fp32 sums are rounded once before the reduction)
        self.staging = (
            {id(w): torch.empty(w._gbuf.shape, dtype=comm_dtype, device=w._gbuf.device) for w in self.order}
            if comm_dtype != torch.float32
            else None
        )
        self.begin()

    def begin(self):
        self.events = {}
        self.works = []
        for w in self.order:
            w._grad_ready_hook = None

    def arm(self):
        for w in self.order:
            w._grad_ready_hook = self._on_ready

    def _on_ready(self, wrapper):
        event = torch.cuda.Event()
        event.record()
        self.events[id(wrapper)] = event
        wrapper._grad_ready_hook = None

    def finish(self):
        self.issue()
        self.wait()

    def issue(self):
        """Start the reductions of the weight gradients; the current stream does not wait for them."""
        main = torch.cuda.current_stream()
        for wrapper in self.order:
            if wrapper._accum_fresh:  # no micro batch of this rank reached it: contribute zeros
                wrapper._gbuf.zero_()
                wrapper._accum_fresh = False
            event = self.events.get(id(wrapper))
            if event is None:
                event = torch.cuda.Event()
                event.record(main)
            with torch.cuda.stream(self.comm_stream):
                self.comm_stream.wait_event(event)
                buf = wrapper._gbuf
                if self.staging is not None:
                    buf = self.staging[id(wrapper)]
                    buf.copy_(wrapper._gbuf)
                self.works.append(self.dist.all_reduce(buf, op=self.dist.ReduceOp.SUM, async_op=True))

    def wait(self, copy_back: bool = True) -> dict:
        """Reduce the fp parameters' gradients and make the current stream wait for everything. With a staging buffer
        per linear the sums are copied back into the gradient buffers, or left there: ``{id(wrapper): its sum}``."""
        if self.fp_masters:
            grads = [m.grad if m.grad is not None else torch.zeros_like(m) for m in self.fp_masters]
            flat = torch.cat([g.reshape(-1) for g in grads])
            self.dist.all_reduce(flat, op=self.dist.ReduceOp.SUM)
            offset = 0
            for m, g in zip(self.fp_masters, grads):
                n = g.numel()
                m.grad = flat[offset : offset + n].view_as(m)
                offset += n
        for work in self.works:
            work.wait()  # the current (main) stream waits for the reductions
        if self.staging is not None and copy_back:
            for wrapper in self.order:
                wrapper._gbuf.copy_(self.staging[id(wrapper)])
        self.works = []
        self.events = {}
        return self.staging if self.staging is not None and not copy_back else {}

    def check_in_sync(self, tensors, what="parameters"):
        """Raise if the ranks' tensors drifted apart (checked once per epoch)."""
        with torch.no_grad():
            local = torch.stack([t.detach().double().sum() for t in tensors])
            ref = local.clone()
            self.dist.broadcast(ref, src=0)
            mismatch = torch.tensor([0.0 if torch.equal(local, ref) else 1.0], device=local.device)
            self.dist.all_reduce(mismatch, op=self.dist.ReduceOp.MAX)  # every rank raises together
            if mismatch.item() and torch.equal(local, ref):
                raise RuntimeError(f"Block-AP data parallel: another rank's {what} differ from rank 0's")
            if not torch.equal(local, ref):
                bad = (local != ref).nonzero().flatten().tolist()
                raise RuntimeError(
                    f"Block-AP data parallel: the ranks' {what} differ (tensors {bad[:8]} of {len(tensors)})"
                )


class _DoneEvent:
    @staticmethod
    def synchronize():
        pass


@torch.no_grad()
def _average_over_ranks(tensors) -> None:
    """The mean of every tensor over the torchrun ranks, in place."""
    import torch.distributed as dist

    works = [dist.all_reduce(t, op=dist.ReduceOp.SUM, async_op=True) for t in tensors]
    for work in works:
        work.wait()
    torch._foreach_div_(tensors, dist.get_world_size())


def _comm_dtype(cfg):
    name = str(getattr(cfg, "ddp_comm_dtype", None) or os.environ.get("AR_BAP_COMM_DTYPE", "fp32")).lower()
    return {"fp32": torch.float32, "float32": torch.float32, "bf16": torch.bfloat16, "bfloat16": torch.bfloat16}[name]


def _memlog(tag: str, extra: str = "") -> None:
    """AR_BAP_MEMLOG=1: this rank's CUDA memory at a point of quantize_block (diagnosis only)."""
    if not os.environ.get("AR_BAP_MEMLOG") or not torch.cuda.is_available():
        return
    gib = 1024**3
    try:
        from auto_round.algorithms.packed_pool import PLACEMENT

        hs = torch.cuda.host_memory_stats()
        extra = (
            f"{extra} | pinned host: allocated {hs.get('allocated_bytes.current', 0) / gib:.2f} GiB, "
            f"reserved {hs.get('reserved_bytes.current', 0) / gib:.2f} GiB, allocations {hs.get('allocations.current', 0)}; "
            f"{PLACEMENT.summary()}"
        )
    except Exception as e:  # noqa: BLE001
        extra = f"{extra} | host stats: {e}"
    logger.info(
        "[memlog] %s: allocated %.2f GiB, max %.2f GiB, reserved %.2f GiB %s",
        tag,
        torch.cuda.memory_allocated() / gib,
        torch.cuda.max_memory_allocated() / gib,
        torch.cuda.memory_reserved() / gib,
        extra,
    )


def _memlog_tensors(tag: str, top: int = 12) -> None:
    """AR_BAP_MEMLOG=2: the largest live CUDA tensors grouped by (dtype, shape)."""
    if os.environ.get("AR_BAP_MEMLOG") != "2" or not torch.cuda.is_available():
        return
    import gc
    from collections import defaultdict

    agg = defaultdict(lambda: [0, 0])
    seen = set()
    for obj in gc.get_objects():
        try:
            if isinstance(obj, torch.Tensor) and obj.is_cuda:
                st = obj.untyped_storage()
                key_ptr = st.data_ptr()
                if key_ptr in seen:
                    continue
                seen.add(key_ptr)
                k = (str(obj.dtype), tuple(obj.shape))
                agg[k][0] += 1
                agg[k][1] += st.nbytes()
        except Exception:
            continue
    rows = sorted(agg.items(), key=lambda kv: -kv[1][1])[:top]
    total = sum(v[1] for v in agg.values())
    logger.info(
        "[memlog] %s: live tensors %.2f GiB; top %s",
        tag,
        total / 1024**3,
        "; ".join(f"{k[0]}{list(k[1])} x{v[0]} {v[1] / 1024**3:.2f}G" for k, v in rows),
    )


def _ep_clip_grad_norm(dense, local_experts, max_norm, device):
    """``clip_grad_norm_`` over all ranks' parameters under expert parallel: the replicated parameters' gradients
    are the same on every rank, the experts' are on their owners only, so the global norm adds the ranks' expert
    parts once and the replicated part once; every rank then scales by the same factor."""
    import torch.distributed as dist

    def sq(params):
        params = [p for p in params if p.grad is not None]
        known = [p.bap_grad_sq for p in params if getattr(p, "bap_grad_sq", None) is not None]
        rest = [p.grad.detach() for p in params if getattr(p, "bap_grad_sq", None) is None]
        parts = known + ([n.float().pow(2) for n in torch._foreach_norm(rest)] if rest else [])
        return torch.stack(parts).sum() if parts else torch.zeros((), device=device)

    ep_sq = sq(local_experts).to(device)
    dist.all_reduce(ep_sq, op=dist.ReduceOp.SUM)
    total = (sq(dense).to(device) + ep_sq).sqrt()
    coef = (max_norm / (total + 1e-6)).clamp(max=1.0)
    for p in list(dense) + list(local_experts):
        if p.grad is None:
            continue
        if getattr(p, "bap_members", None):
            p.bap_grad_scale = coef.to(p.grad.device, torch.float32)  # the fused AdamW kernel applies it
        else:
            p.grad.mul_(coef.to(p.grad.device, p.grad.dtype))
    return total


def _cat_to(parts, device, dim=0):
    if len({p.device for p in parts}) > 1:  # int8 pools split over RAM and the GPU (AR_POOL_VRAM_GB)
        parts = [p.to(device, non_blocking=True) for p in parts]
    return torch.cat(parts, dim=dim).to(device, non_blocking=True)


def _gather_pair(inputs, outputs, indices, device, loss_device, dim=0):
    """Inputs and targets of ``indices`` from list pools, as single tensors on the devices."""
    x = _cat_to([inputs[i] for i in indices], device, dim)
    ref = _cat_to([outputs[i] for i in indices], loss_device or device, dim)
    return x, ref


def _on_host(pool) -> bool:
    """A list pool the prefetcher can stage from: host tensors, or int8 pools (RAM, GPU or files; the prefetcher
    dequantizes each slot on the training device wherever it is held)."""
    if not (isinstance(pool, list) and bool(pool) and torch.is_tensor(pool[0])):
        return False
    from auto_round.algorithms.packed_pool import PackedActivation

    return pool[0].device.type == "cpu" or isinstance(pool[0], PackedActivation)


def _balanced_held_out(nsamples: int, val_samples: int, world: int, batch: int, seed: int = 0) -> list[int]:
    """``val_samples`` held-out global sample indices, ``val_samples / world`` of them on each rank (rank ``r`` holds the
    calibration batches r, r + world, ... of ``batch`` samples, see calib_batch_owner)."""
    rng = random.Random(seed)
    per_rank = val_samples // world
    held = []
    for r in range(world):
        own = [g for g in range(nsamples) if (g // batch) % world == r]
        if per_rank > len(own):
            raise ValueError(f"Block-AP: rank {r} has {len(own)} samples < {per_rank} held out")
        held += rng.sample(own, per_rank)
    return sorted(held)


def held_out_indices(nsamples: int, val_samples: int, seed: int = 0) -> list[int]:
    """The calibration samples Block-AP holds out (the same in every block)."""
    if val_samples <= 0:
        return []
    if val_samples >= nsamples:
        raise ValueError(f"val_samples ({val_samples}) must be < nsamples ({nsamples})")
    return sorted(random.Random(seed).sample(range(nsamples), val_samples))


@register_quantizer(BlockAPConfig)
class BlockAPQuantizer(SignRoundQuantizer):
    """Block-AP from EfficientQAT on top of AutoRound's block pipeline.

    Calibration, input caching, the quantized-input cascade, layer configs and export
    are AutoRound's; only the per-block optimization differs from SignRound: every
    quantized linear trains an fp32 master weight plus per-group scale and zero point
    (:class:`WrapperLinearBlockAP`), the block's other fp weights are trained alongside
    (``train_fp_params``), AdamW runs ``epochs`` passes over the calibration samples with
    a cosine schedule per group, and the last step's parameters are kept.
    """

    #: the composer may write a collection's outputs into its dead input pool (one pool less alive)
    collect_in_place = True

    def __init__(self, config: BlockAPConfig) -> None:
        super().__init__(config)
        self._fused_norms = 0
        self.epochs = config.epochs
        self.quant_lr = config.quant_lr
        self.min_lr_factor = config.min_lr_factor
        self.clip_grad = config.clip_grad
        self.weight_decay = config.weight_decay
        self.train_fp_params = config.train_fp_params
        self._block_ap_config = config

    @staticmethod
    def _one_pass_step(optimizer, reducer, own_experts, units, dense_wrappers, fp_masters) -> torch.Tensor:
        """A step's update of all quantized linears by ``AdamWStates.unit_step``; the experts' runs while the replicated
        linears' gradients are reduced. ``[2]``: the squared gradient norms of this rank's experts and of the rest."""
        zero = optimizer.param_groups[0]["params"][0].new_zeros(())
        if reducer is None:
            experts, rest = None, optimizer.unit_step(units)
        else:
            reducer.issue()
            experts = optimizer.unit_step(own_experts) if own_experts else None
            rest = optimizer.unit_step(dense_wrappers, reducer.wait(copy_back=False))
        grads = [m.grad for m in fp_masters if m.grad is not None]
        if grads:
            fp = torch.cat([g.reshape(-1) for g in grads]).float().square().sum()
            rest = fp if rest is None else rest + fp
        return torch.stack([zero if x is None else x.float() for x in (experts, rest)])

    def _join_steps(self, plan, pool, cap, device):
        """The micro batches of every step repacked to join up to ``cap`` tokens. A step has as many as the rank that
        needs the most: under expert parallel every rank runs the same number of forwards."""
        rows = [[i for chunk in chunks for i in chunk] for chunks in plan]
        packs = [_ep.pack_rows([int(pool[i].shape[1]) for i in idx], cap) for idx in rows]
        most = [max(n) for n in zip(*_ep.gather_ints([len(p) for p in packs], device))]
        logger.info(
            "Block-AP joined rows: %.2f forwards per step (up to %d tokens) for %d rows",
            sum(most) / max(1, len(most)),
            cap,
            len(rows[0]),
        )
        return [
            [[idx[j] for j in pack] for pack in _ep.split_packs(p, n)] for idx, p, n in zip(rows, packs, most)
        ]

    @contextmanager
    def block_forward_context(self, block, fp_inputs=None):
        """The whole per-block pipeline (reference collection, tuning, output collection) of the composer
        runs inside this: with ``fused_norm``, the block's RMSNorms use the fused kernels throughout; under
        torchrun the block's unfused MoE experts are expert parallel (``expert_parallel``) from the reference
        collection to the output collection, after which rank 0 receives the other ranks' quantized experts."""
        cfg = self._block_ap_config
        restores = []
        self._fused_norms = 0
        if cfg.fused_norm and torch.cuda.is_available():
            from auto_round.algorithms.quantization.block_ap.norm_kernels import fuse_rmsnorms
            from auto_round.algorithms.quantization.block_ap.stream_kernels import fuse_streams

            restores = [fuse_rmsnorms(block), fuse_streams(block)]
            self._fused_norms = restores[0].count
        plans = []
        try:
            plans = self._ep_attach(block, fp_inputs)
            self._set_row_packs(block, fp_inputs, bool(plans))
            self._pack_tokens(block, bool(plans))
            yield
            for module, plan in plans:
                self._ep_report(module, plan)
                _ep.gather_to_rank0(module, plan)
        finally:
            self.block_forward.row_packs = None
            for module, _ in plans:
                _ep.detach(module)
            for restore in restores:
                restore()
            if self.block_forward.token_pack is not None:
                self.block_forward.token_pack.close()
                self.block_forward.token_pack = None

    def _pack_tokens(self, block, ep_on: bool, pool=None) -> None:
        """Leave the calibration rows' padding out of the block's matrix products (``skip_padding``) for as long as the
        block's pipeline runs. The first block's reference collection comes before the masks are known. ``pool``: the
        block's inputs, once they are about to be trained on (``token_share`` and ``solve_writers`` need the packing)."""
        from auto_round.algorithms.quantization.block_ap.token_pack import LEAST_PADDING, TokenPack

        cfg = self._block_ap_config
        masks = getattr(self, "_cached_valid_token_mask", None)
        runner = self.block_forward
        draws = cfg.token_share < 1 or cfg.solve_writers  # a training step or the solve runs on some of the tokens
        if draws and not masks and pool is not None:
            masks = [torch.ones(1, t.shape[1], dtype=torch.long) for t in pool]
        if not (cfg.skip_padding or draws) or not masks or runner.token_pack is not None:
            return
        if ep_on and not (
            cfg.token_share < 1
            and pool is not None
            and getattr(type(block), "supports_row_tokens", False)
            and self._joins_rows(block, pool)
        ):
            return
        if runner.is_diffusion or runner.enable_torch_compile:
            return
        pack = TokenPack(block, masks, cfg.token_share)
        if pack.share < LEAST_PADDING and not (draws and pool is not None):
            pack.close()
            return
        runner.token_pack = pack

    def _joins_rows(self, block, pool) -> bool:
        """Whether this block's forwards take several rows joined along the tokens (``micro_tokens``)."""
        from auto_round.modeling.qwen4_moe_rows import enable_row_lengths

        return (
            self._block_ap_config.micro_tokens is not None
            and enable_row_lengths(block)
            and isinstance(pool, list)
            and bool(pool)
            and all(torch.is_tensor(t) and t.dim() == 3 and t.shape[0] == 1 for t in pool)
        )

    def _set_row_packs(self, block, fp_inputs, ep_on: bool) -> None:
        """The collections' forwards: samples joined up to ``micro_tokens``. The ranks run as many as each other and
        wait in every MoE layer, so each takes its samples in the order of their lengths, in the same packs."""
        self.block_forward.row_packs = None
        if not (ep_on and self._joins_rows(block, fp_inputs)):
            return
        lengths = [int(t.shape[1]) for t in fp_inputs]
        order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
        packs = _ep.consecutive_packs(
            _ep.gather_ints([lengths[i] for i in order], device_manager.device), self._block_ap_config.micro_tokens
        )
        self.block_forward.row_packs = [[order[k] for k in pack] for pack in packs]

    def _ep_attach(self, block, fp_inputs) -> list:
        """Make the block's unfused MoE experts expert parallel (torchrun only); [(module, plan)]."""
        from auto_round.parallel.distributed import dp_rank, dp_world_size, is_data_parallel

        if self._block_ap_config.expert_parallel == "off" or not is_data_parallel():
            return []
        modules = _ep.expert_modules(block)
        if not modules:
            return []
        world, rank = dp_world_size(), dp_rank()
        if fp_inputs is not None:
            _ep.check_equal_counts(self._count_samples(fp_inputs), device_manager.device, "calibration samples")
        plans = []
        for _, module in modules:
            plan = _ep.EPPlan(owner=_ep.round_robin_owner(module.num_experts, world), rank=rank, world=world)
            _ep.attach(module, plan)
            plans.append((module, plan))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info(
            "Block-AP expert parallel: %d MoE layer(s), rank %d of %d owns %d of %d experts each",
            len(plans),
            rank,
            world,
            len(plans[0][1].local),
            plans[0][0].num_experts,
        )
        return plans

    def _ep_report(self, module, plan) -> None:
        """Rows this rank sent and computed over the block (load balance of the round-robin owners)."""
        import torch.distributed as dist

        t = torch.tensor([plan.tokens_sent, plan.tokens_computed], dtype=torch.float64, device=device_manager.device)
        allt = [torch.zeros_like(t) for _ in range(plan.world)]
        dist.all_gather(allt, t)
        if plan.rank == 0:
            computed = [int(x[1]) for x in allt]
            mean = sum(computed) / max(1, len(computed))
            logger.info(
                "Block-AP expert parallel: rows computed per rank %s (max/mean %.3f)",
                computed,
                (max(computed) / mean) if mean else 0.0,
            )

    def _solve_writers(
        self, block, wrappers, inputs, outputs, input_others, samples, pack, importance, ddp, device, loss_device
    ):
        """Solve the linears that write to the block's output on this block's training samples (``writers.py``)."""
        from auto_round.algorithms.quantization.block_ap import writers

        found = writers.find_writers(block, wrappers, int(outputs[0].shape[-1]))
        if not found:
            return ""
        start = time.time()
        size = max(1, int(self.calibration_context.batch_size))
        plan = [samples[i : i + size] for i in range(0, len(samples), size)]
        form = writers.WritersForm([w for _, w in found])
        prefetcher = None
        if _on_host(inputs) and _on_host(outputs):
            prefetcher = _HostBatchPrefetcher(inputs, outputs, plan, device, loss_device)
        try:
            for k, indices in enumerate(plan):
                if prefetcher is not None:
                    x, ref = prefetcher.get(k)
                else:
                    x, ref = _gather_pair(inputs, outputs, indices, device, loss_device)
                counts = None if importance is None else importance(ref)
                weight = pack.draw(indices, device, self._block_ap_config.solve_writers, counts)
                tokens = pack.drawn
                with torch.no_grad():
                    pred = self.block_forward.forward_batch(block, x, inputs, input_others, indices, device)
                form.add(pred, ref.to(pred.device), tokens, None if counts is None else weight.index_select(0, tokens))
        finally:
            form.close()
            if prefetcher is not None:
                prefetcher.close()
        if ddp:
            form.reduce()
        done = form.solve()
        for _, wrapper in found:
            wrapper.refresh()
        return (
            f", solved {' and '.join(name.rpartition('.')[2] for name, _ in found)}: loss {done['before']:.3e} -> "
            f"{done['after']:.3e}, {' / '.join(f'{c:.1%}' for c in done['changed'])} of the integers changed "
            f"({time.time() - start:.1f} s)"
        )

    def _init_source(self):
        """The checkpoint Block-AP starts from (``init_from``), opened once."""
        path = self._block_ap_config.init_from
        if not path:
            return None
        if getattr(self, "_init_source_cache", None) is None:
            from auto_round.algorithms.quantization.block_ap.init_source import CompressedTensorsInit

            self._init_source_cache = CompressedTensorsInit(path)
        return self._init_source_cache

    # ------------------------------------------------------------------ parameters
    def _log_block_lrs(
        self, cfg, block_name, block, wrappers, low, total_steps, global_batch, scale_lr, *, scale_group_size=None
    ) -> None:
        """Log the block's learning rates and where they come from, once per distinct setting (and warn once about
        settings the automatic rule was not measured for)."""
        parts = []
        for bits in sorted({w.bits for w in wrappers}):
            lr = cfg.weight_lr_for(bits, total_steps)
            src = cfg.weight_lr_source(bits)
            how = f"{cfg.auto_lr_constant:g}/sqrt({total_steps})" if src == "auto" else src
            parts.append(f"W{bits} weight {lr:.3e} ({how})")
        if cfg.quant_lr_auto:
            ratio, measured = cfg.auto_scale_ratio(
                low.bits, low.sym, group_size=scale_group_size, scale_init=cfg.scale_init
            )
            fmt = f"W{low.bits} {'sym' if low.sym else 'asym'}"
            parts.append(
                f"scale {scale_lr:.3e} (auto x{ratio:g} of the W{low.bits} weight, {fmt}"
                + ("" if measured else ", not measured: fallback")
                + ")"
            )
        else:
            parts.append(f"scale {scale_lr:.3e} ({'given' if cfg.quant_lr is not None else 'default'})")
        msg = ", ".join(parts) + f"; {total_steps} steps of {global_batch} rows"
        if msg != getattr(self, "_last_lr_msg", None):
            logger.info("Block-AP lr from %s on: %s", block_name, msg)
            self._last_lr_msg = msg
        warned = getattr(self, "_lr_warned", set())
        auto = cfg.quant_lr_auto or any(cfg.weight_lr_source(w.bits) == "auto" for w in wrappers)
        if auto:
            notes = []
            if cfg.adam_eps > 1e-12:
                notes.append(
                    f"AdamW eps {cfg.adam_eps:g} (the rule was measured with 1e-15; a larger eps damps the steps)"
                )
            if not 9 <= global_batch <= 18:
                notes.append(
                    f"{global_batch} rows per step (tested at 9 rows and at 18 rows "
                    "on dense 4B W4 asym g128 at 224 steps)"
                )
            if not 224 <= total_steps <= 1350:
                notes.append(f"{total_steps} steps (measured from 224 to 1350)")
            formats = {(w.bits, w.sym, w.group_size) for w in wrappers}
            if any(group_size != 128 for _, _, group_size in formats):
                notes.append("group size other than 128 (measured at g128)")
            if len(formats) > 1:
                notes.append("mixed quantization formats (automatic block scale lr follows the lowest-bit weight lr)")
            for bits, sym in sorted({(bits, sym) for bits, sym, _ in formats}):
                if bits == 2 and not sym:
                    notes.append(
                        "W2 asym: only the scale ratio was compared, on dense 4B at g128, scale_init=1, "
                        "225 updates of 9 rows with weight lr 0.0056; the W2 weight lr was not swept"
                    )
                elif not cfg.auto_scale_ratio(bits, sym)[1]:
                    notes.append(f"W{bits} {'sym' if sym else 'asym'} (measured: W4 asym and W3 sym at g128)")
            if _ep.expert_modules(block):
                notes.append("routed experts (automatic lr measured on dense blocks)")
            for note in notes:
                if note not in warned:
                    logger.warning("Block-AP automatic lr outside what it was measured for: %s", note)
                    warned.add(note)
        self._lr_warned = warned

    def _fp_trainable_params(self, block: torch.nn.Module) -> list[tuple[str, torch.nn.Parameter]]:
        """The block's non-quantized parameters Block-AP trains (see ``FP_PARAM_MODES``)."""
        if self.train_fp_params == "none":
            return []
        wrapped = set()
        for _, module in block.named_modules():
            if isinstance(module, WrapperLinearBlockAP):
                wrapped.update(id(p) for p in module.parameters())
        picked = []
        for module_name, module in block.named_modules():
            if isinstance(module, WrapperLinearBlockAP):
                continue
            if getattr(module, "_bap_remote", False):
                continue  # expert parallel: another rank's expert (meta here)
            if isinstance(module, torch.nn.Embedding) or "ngram" in module_name:
                continue  # a lookup table (e.g. Qwen4-MoE's PLE n-gram shards), whatever its size
            if not self._block_ap_config.train_router and (
                "router" in type(module).__name__.lower() or module_name.split(".")[-1] == "gate"
            ):
                continue  # the MoE router keeps the original routing
            is_norm = "norm" in type(module).__name__.lower()
            for param_name, param in module.named_parameters(recurse=False):
                if id(param) in wrapped or not param.is_floating_point():
                    continue
                if param.numel() > 64 * 2**20:
                    continue  # never a norm/conv: e.g. a hashed n-gram table or fused experts
                if self.train_fp_params == "norms" and not is_norm:
                    continue
                if self.train_fp_params == "efficientqat" and "weight" not in param_name:
                    continue
                full = f"{module_name}.{param_name}" if module_name else param_name
                picked.append((full, param))
        return picked

    @torch.no_grad()
    def _load_tuned_block(self, block, block_name, wrappers, ddp, device) -> bool:
        """Fill the wrappers and the trained fp parameters from the shards of an interrupted run (``tuned_blocks``).
        Returns False, with nothing changed, unless every rank finds all of its tensors there."""
        from auto_round.algorithms.quantization.block_ap.init_source import ShardTensors

        if getattr(self, "_tuned_shards", None) is None:
            self._tuned_shards = ShardTensors(self._block_ap_config.tuned_blocks)
        shards = self._tuned_shards
        prefix = block_name + "."
        names = {id(m): prefix + n for n, m in block.named_modules()}
        linears = [(w, names[id(w)]) for w in wrappers]
        fp_named = self._fp_trainable_params(block)
        found = all(shards.has_linear(n) for _, n in linears) and all(prefix + n in shards for n, _ in fp_named)
        if ddp:
            from auto_round.parallel.distributed import all_reduce_values, dp_world_size

            found = round(all_reduce_values([float(found)], device)[0]) == dp_world_size()
        if not found:
            return False
        for w, name in linears:
            w.set_quantized(*shards.linear(name, w.bits, w.sym))
        for name, param in fp_named:
            param.copy_(shards[prefix + name].to(param.device, param.dtype))
        return True

    # ------------------------------------------------------------------ main loop
    def quantize_block(
        self,
        block,
        fp_inputs,
        input_others,
        fp_outputs,
        q_inputs,
        block_ctx,
        input_ids=None,
        **kwargs,
    ) -> dict:
        from auto_round.parallel.distributed import get_data_parallel_seed, is_data_parallel
        from auto_round.parallel.dp.spmd import current_rank

        if current_rank() is not None:
            raise NotImplementedError(
                "Block-AP does not support the in-process --data_parallel lane; launch it with torchrun instead"
            )
        ddp = is_data_parallel()
        _memlog(
            "block start",
            f"pools on host: in={_on_host(fp_inputs)} out={_on_host(fp_outputs)} q={q_inputs is not None and _on_host(q_inputs)}",
        )
        _memlog_tensors("block start")
        if os.environ.get("AR_BAP_MEMLOG") == "2" and isinstance(input_others, dict):
            parts = []
            for k, v in input_others.items():
                items = v if isinstance(v, (list, tuple)) else [v]
                flat = []
                for it in items:
                    flat.extend(it if isinstance(it, (list, tuple)) else [it])
                ts = [t for t in flat if isinstance(t, torch.Tensor)]
                if not ts:
                    parts.append(f"{k}: {type(v).__name__} x{len(items)}")
                    continue
                nbytes = sum(t.numel() * t.element_size() for t in ts)
                parts.append(
                    f"{k}: {len(ts)} x {ts[0].dtype!s}{list(ts[0].shape)} {ts[0].device} {nbytes / 1024**3:.2f}G"
                )
            pin = sum(
                1
                for k, v in input_others.items()
                for t in (v if isinstance(v, (list, tuple)) else [v])
                if isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.is_pinned()
            )
            logger.info("[memlog] block start: input_others %s (pinned tensors %d)", "; ".join(parts), pin)

            def _pool_bytes(pool):
                if not isinstance(pool, list):
                    return 0.0
                total = 0
                for t in pool:
                    codes = getattr(t, "codes", None)
                    total += (codes.numel() * 1.0625) if codes is not None else t.numel() * t.element_size()
                return total / 1024**3

            logger.info(
                "[memlog] block start: pools fp_inputs %.2fG fp_outputs %s q_inputs %.2fG",
                _pool_bytes(fp_inputs),
                "n/a",
                _pool_bytes(q_inputs) if q_inputs is not None else 0.0,
            )
        if not isinstance(fp_outputs, list):
            raise NotImplementedError("Block-AP supports LLM/MLLM blocks (list-cached outputs) only")

        device = device_manager.device
        loss_device = resolve_loss_device(getattr(self, "_loss_device", None), device)
        valid_token_mask = None
        if input_ids is not None:
            if not hasattr(self, "_cached_valid_token_mask"):
                self._cached_valid_token_mask = self._compute_valid_token_mask(input_ids)
            valid_token_mask = self._cached_valid_token_mask

        cfg = self._block_ap_config
        active_inputs = q_inputs if (q_inputs is not None and self.enable_quanted_input) else fp_inputs
        local_n = len(active_inputs) if isinstance(active_inputs, list) else self._count_samples(active_inputs)
        batch_size = self.calibration_context.batch_size
        accum = max(1, int(self.gradient_accumulate_steps or 1))
        global_batch = batch_size * accum
        if ddp:
            # torchrun: this rank holds calibration batches rank, rank + world, ... (calib_batch_owner);
            # held-out samples and step counts are decided on the global sample indices
            from auto_round.parallel.distributed import all_reduce_values, dp_rank, dp_world_size

            world, rank = dp_world_size(), dp_rank()
            counts = all_reduce_values([float(local_n if r == rank else 0) for r in range(world)], device)
            nsamples = round(sum(counts))
            cbs = max(1, int(batch_size))
            to_global = [(rank + world * (j // cbs)) * cbs + j % cbs for j in range(local_n)]
        else:
            world, rank, nsamples, to_global = 1, 0, local_n, list(range(local_n))
        ep_planned = ddp and any(getattr(m, "_bap_ep", None) is not None for _, m in _ep.expert_modules(block))
        if ep_planned and cfg.val_samples:
            # expert parallel: every rank evaluates the same number of held-out samples (its forwards must match the
            # other ranks'), so the held-out set takes val_samples / world from each rank's samples
            if cfg.val_samples % world:
                raise ValueError(
                    f"Block-AP expert parallel: val_samples ({cfg.val_samples}) must be a multiple of the ranks ({world})"
                )
            held = set(_balanced_held_out(nsamples, cfg.val_samples, world, cbs))
        else:
            held = set(held_out_indices(nsamples, cfg.val_samples))
        val_idx = [j for j in range(local_n) if to_global[j] in held]  # local indices
        train_idx = [j for j in range(local_n) if to_global[j] not in held]
        n_train = nsamples - len(held)
        if n_train < global_batch or len(train_idx) < 1:
            raise ValueError(f"Block-AP: {n_train} training samples < batch_size x accumulation {global_batch}")
        if ddp and not (cfg.fused_qdq and torch.cuda.is_available()):
            raise NotImplementedError("Block-AP data parallel needs fused_qdq (CUDA)")
        steps_per_epoch = max(1, n_train // global_batch)
        total_steps = self.epochs * steps_per_epoch
        eval_every = cfg.eval_every or steps_per_epoch
        selecting = cfg.select == "best"
        # select="last" with held-out samples: evaluate on the same schedule only to log the held-out loss
        evaluating = selecting or bool(held)

        quantized_names, unquantized_names = wrapper_block(
            block,
            False,
            False,
            enable_torch_compile=False,
            device=device,
            wrapper_cls=WrapperLinearBlockAP,
            param_mode=cfg.param_mode,
            init_source=self._init_source(),
            scale_init=cfg.scale_init,
            fused_qdq=cfg.fused_qdq,
        )
        wrappers = [m for m in block.modules() if isinstance(m, WrapperLinearBlockAP)]
        if not wrappers:
            logger.info("Block-AP: no quantized layer in %s", block_ctx.block_name)
            return {}
        # expert parallel: this rank's experts (trained here only) vs the replicated (data parallel) linears
        ep_on = any(getattr(m, "_bap_ep", None) is not None for _, m in _ep.expert_modules(block))
        ep_wrappers = [w for w in wrappers if getattr(w.orig_layer, "_bap_remote", None) is False]
        for w in ep_wrappers:
            w.release_orig_weight()  # its bf16 weight is not read again before unwrapping (fp32 master)
        dense_wrappers = [w for w in wrappers if getattr(w.orig_layer, "_bap_remote", None) is not False]
        _memlog("wrapped", f"ep {len(ep_wrappers)} dense {len(dense_wrappers)}")
        if ep_on:
            if global_batch % world:
                raise ValueError(
                    f"Block-AP expert parallel: batch_size x gradient_accumulate_steps ({global_batch}) must be a "
                    f"multiple of the ranks ({world}) so that every rank runs the same micro batches"
                )
        if cfg.tuned_blocks and self._load_tuned_block(block, block_ctx.block_name, wrappers, ddp, device):
            logger.infoclean(f"Block-AP {block_ctx.block_name}: taken from {cfg.tuned_blocks}, not trained")
            return {}
        # the linears of a block train jointly: with epochs per bit width it takes those of its lowest-bit one
        epochs = cfg.epochs_for(min(w.bits for w in wrappers))
        total_steps = epochs * steps_per_epoch
        # the scale lr ("auto") and the fp lr follow the block's lowest-bit linear, as the epochs do
        low = min(wrappers, key=lambda w: w.bits)
        # The W2 ratio experiment used uniform layers initialized from BF16 min/max.
        formats = {(w.bits, w.sym, w.group_size) for w in wrappers}
        scale_group_size = low.group_size if len(formats) == 1 and not cfg.init_from else None
        block_scale_lr = cfg.scale_lr(low.bits, low.sym, total_steps, group_size=scale_group_size)
        self._log_block_lrs(
            cfg,
            block_ctx.block_name,
            block,
            wrappers,
            low,
            total_steps,
            global_batch,
            block_scale_lr,
            scale_group_size=scale_group_size,
        )

        # ---- parameter groups: scale, zero point, weights (per lr), fp params ----
        for param in block.parameters():
            param.requires_grad_(False)
        # the experts' tensors go into stacks: one kernel per ~32 experts in the fake quantization and the optimizer
        stacks = stack_wrappers(ep_wrappers) if ep_wrappers and cfg.fused_qdq and all(w.fused for w in wrappers) else []
        units = stacks + dense_wrappers if stacks else wrappers  # what the optimizer step loops over
        for wrapper in ep_wrappers if stacks else []:
            wrapper.weight_param().requires_grad_(True)  # the anchor of its forward; its .grad stays None
        _memlog("stacked", f"{len(stacks)} stacks")
        scale_params, zero_params, weight_groups = [], [], {}
        for wrapper in units:
            scale_params.append(wrapper.scale_param())
            if wrapper.zero_point is not None:
                zero_params.append(wrapper.zero_point)
            weight_groups.setdefault(cfg.weight_lr_for(wrapper.bits, total_steps), []).append(wrapper.weight_param())
        fp_named = self._fp_trainable_params(block)
        fp_pairs = []  # (model param in its dtype, fp32 master)
        for _, param in fp_named:
            master = torch.nn.Parameter(param.detach().float().clone())
            fp_pairs.append((param, master))
            param.requires_grad_(True)
        fp_masters = [m for _, m in fp_pairs]

        groups = []

        def add_group(params, lr, kind, eps=None, state_dtype=None):
            if not params:
                return
            if lr > 0:
                eps = cfg.adam_eps if eps is None else eps
                group = {"params": params, "lr": lr, "base_lr": lr, "kind": kind, "eps": eps}
                if state_dtype is not None:
                    group["state_dtype"] = state_dtype
                groups.append(group)
                for p in params:
                    p.requires_grad_(True)
            else:
                for p in params:
                    p.requires_grad_(False)

        if cfg.param_mode == "abs" and block_scale_lr == cfg.zero_lr():
            add_group(scale_params + zero_params, block_scale_lr, "quant")  # EfficientQAT: one group
        else:
            add_group(scale_params, block_scale_lr, "scale")
            add_group(zero_params, cfg.zero_lr(), "zero", cfg.zero_eps())
        bf16_states = cfg.adam_state_dtype == "bf16"
        ep_weight_ids = {id(w.weight_param()) for w in (stacks or ep_wrappers)}
        for lr, params in weight_groups.items():
            if bf16_states and ep_on:
                # only this rank's experts: the replicated linears stay fp32 (and their updates identical across ranks)
                add_group([p for p in params if id(p) in ep_weight_ids], lr, "weight", state_dtype=torch.bfloat16)
                add_group([p for p in params if id(p) not in ep_weight_ids], lr, "weight")
            else:
                add_group(params, lr, "weight", state_dtype=torch.bfloat16 if bf16_states else None)
        add_group(fp_masters, cfg.fp_lr_for(min(w.bits for w in wrappers)), "fp")
        trainable = [p for g in groups for p in g["params"]]
        cached = cfg.fused_qdq and all(w.fused for w in wrappers)
        fused_adam = cached and all(p.is_cuda for p in trainable)
        from auto_round.algorithms.quantization.block_ap.optim import AdamWStates

        one_pass = cached and all(AdamWStates.takes_unit(u) for u in units)
        if bf16_states or stacks or one_pass:
            # the same seed on every rank: replicated bf16-state parameters get the same rounding noise
            optimizer = AdamWStates(
                groups, weight_decay=self.weight_decay, seed=zlib.crc32(block_ctx.block_name.encode())
            )
        else:
            optimizer = torch.optim.AdamW(groups, weight_decay=self.weight_decay, fused=fused_adam or None)
        if cached:
            dtype = wrappers[0].orig_layer.weight.dtype
            if dtype not in (torch.bfloat16, torch.float16):
                dtype = torch.bfloat16
            for wrapper in units:
                wrapper.enable_cache(dtype)

        def refresh():
            if cached:
                for wrapper in units:
                    wrapper.refresh()

        self._pack_tokens(block, ep_on, active_inputs)
        pack = self.block_forward.token_pack if cached else None
        if ep_on and cfg.solve_writers:
            raise NotImplementedError("Block-AP: `solve_writers` does not cover expert parallel blocks yet")
        if (cfg.token_share < 1 or cfg.solve_writers) and pack is None:
            raise NotImplementedError(
                "Block-AP: `token_share` and `solve_writers` need the fused fake quantization on CUDA; `token_share` on "
                "expert parallel blocks also needs `--bap_micro_tokens` and a decoder layer that takes joined rows"
            )
        if pack is not None:
            context = None
            if cfg.token_share < 1 or cfg.solve_writers:
                pack.start(zlib.crc32(block_ctx.block_name.encode()) ^ (rank << 16))
                if ddp:
                    pack.over_ranks = torch.distributed.all_reduce
                if not cfg.skip_padding:
                    pack.keep = list(pack.length)

                def one_sample():
                    x, _ = _gather_pair(active_inputs, fp_outputs, [0], device, loss_device)
                    self.block_forward.token_pack = None  # the plain forward
                    try:
                        return self.block_forward.forward_batch(block, x, active_inputs, input_others, [0], device)
                    finally:
                        self.block_forward.token_pack = pack

                context = context_linears(block, dense_wrappers, one_sample, units)
            pack.attach(block, dense_wrappers, context)
            if not getattr(self, "_padding_logged", False):
                self._padding_logged = True
                logger.info(
                    "Block-AP: %.1f%% of the calibration tokens are padding, left out of the matrix products",
                    100 * pack.share,
                )
                if cfg.token_share < 1:
                    logger.info(
                        "Block-AP: a step's loss takes %.3g of the tokens; %d of the %d linears run on all real tokens",
                        cfg.token_share,
                        len(pack.linears),
                        len(wrappers),
                    )

        importance = None  # what a token's error counts, from the reference outputs
        if cfg.token_probes:
            from auto_round.algorithms.quantization.block_ap.sensitivity import TokenProbes

            if getattr(self, "_token_probes", None) is None:
                self._token_probes = TokenProbes(cfg.token_probes)
            probed = self._token_probes.layer(block_ctx.block_name)
            if self._token_probes.weighs(probed):

                def importance(ref):
                    return self._token_probes.importance(probed, ref)

        # for the end-of-block report: where the grid started
        init_zero = [w.zero_point.detach().round().clone() if w.zero_point is not None else None for w in wrappers]
        init_scale = [w.current_scale().detach().abs().clone() for w in wrappers]

        # weight trust box (in grid steps of the initial scale)
        trust = []
        one_pass = one_pass and not cfg.weight_trust > 0 and not cfg.ema_decay > 0
        if cfg.weight_trust > 0:
            for wrapper in units:
                w = wrapper.weight_param()
                half = wrapper.trust_halfwidth(cfg.weight_trust)
                init = w.detach().clone()
                trust.append((w, init - half, init + half))

        mse_reduction = "sum" if valid_token_mask else "mean"
        mse_loss = torch.nn.MSELoss(reduction=mse_reduction).to(device)

        kl_mats = {}

        def block_loss(pred, ref, indices):
            if cfg.loss_type == "kl_full":
                if pred.device not in kl_mats:
                    import re

                    import numpy as np

                    arr = np.load(cfg.loss_weights, mmap_mode="r")
                    if arr.ndim == 3:  # one matrix per layer (fisher_layers.py): pick this block's
                        arr = arr[int(re.search(r"layers\.(\d+)", block_ctx.block_name).group(1))]
                    kl_mats[pred.device] = torch.from_numpy(np.ascontiguousarray(arr)).float().to(pred.device)
                mask = None
                if valid_token_mask:
                    mask = torch.cat([valid_token_mask[i] for i in indices], dim=0).to(pred.device).unsqueeze(-1)
                return _kl_full_loss(pred, ref, kl_mats[pred.device], mask)
            if cfg.loss_type == "token_rel":
                mask = None
                if valid_token_mask:
                    mask = torch.cat([valid_token_mask[i] for i in indices], dim=0).to(pred.device).unsqueeze(-1)
                return _token_rel_loss(pred, ref, mask)
            loss = self._get_loss(pred, ref, indices, mse_loss, loss_device, valid_token_mask)
            if valid_token_mask:
                # masked SUM -> mean over the valid elements (EfficientQAT's MSE is a mean)
                loss = loss / max(1, self._get_non_zero_cnt(valid_token_mask, indices) * pred.shape[-1])
            return loss

        session = self.tuning_session(
            block,
            active_inputs,
            input_others,
            fp_outputs,
            nsamples=local_n,
            global_batch_size=global_batch if ddp else batch_size,
            iters=total_steps * accum,
            loss_device=loss_device,
            prefetch=not selecting,  # evaluation reads samples out of the sampler's order
        )
        # micro batches come from the training samples only
        session.sampler = IndexSampler(len(train_idx), batch_size, indices=train_idx)
        if ddp:
            # every rank takes its share of each global batch; the remainder rotates over the ranks so
            # that every shard is read at the same rate
            base, extra = divmod(global_batch, world)
            seed = (get_data_parallel_seed() << 20) ^ zlib.crc32(block_ctx.block_name.encode())
            lengths = None  # the tokens a sample costs, when that differs from sample to sample
            if ep_on and self._joins_rows(block, active_inputs):
                lengths = [int(t.shape[1]) for t in active_inputs]
            elif self.block_forward.token_pack is not None:
                lengths = self.block_forward.token_pack.keep
            if lengths is not None and extra == 0 and len(train_idx) >= base:
                shard = _LengthMatchedStream(train_idx, lengths, random.Random(seed), base)
            else:
                shard = _ShardStream(train_idx, random.Random(seed ^ (rank << 16)))

            # the share goes through in one micro batch (AR_BAP_DDP_MICRO caps it), so the gradient
            # all-reduce overlaps the whole backward pass
            ddp_micro = int(os.environ.get("AR_BAP_DDP_MICRO") or global_batch)

            def step_chunks(t):
                share = shard.take(base + (1 if (rank - t) % world < extra else 0))
                return [share[i : i + ddp_micro] for i in range(0, len(share), ddp_micro)]

        else:

            def step_chunks(t):
                return [session.sampler.next_batch() for _ in range(accum)]

        n_quant = sum(p.numel() for p in scale_params + zero_params)
        n_weight = sum(p.numel() for ps in weight_groups.values() for p in ps)
        logger.info(
            "Block-AP %s: %d linears, %d steps (%d epochs x %d, micro batch %d x %d), %d held out, "
            "trainable %.1fM weights (+%d fp tensors) and %.2fM scale/zero [%s, %s, select=%s, ema=%g, trust=%g, "
            "init=%s, fused=%s, fused norms=%d, ranks=%s]",
            block_ctx.block_name,
            len(wrappers),
            total_steps,
            epochs,
            steps_per_epoch,
            batch_size,
            accum,
            len(held),
            n_weight / 1e6,
            len(fp_masters),
            n_quant / 1e6,
            cfg.param_mode,
            cfg.loss_type,
            cfg.select,
            cfg.ema_decay,
            cfg.weight_trust,
            "rtn" if not cfg.init_from else cfg.init_from,
            cached,
            self._fused_norms,
            f"{world}, averaged every {cfg.sync_every} steps" if ddp and not ep_on and cfg.sync_every > 1 else world,
        )

        # ---- EMA, snapshots and evaluation ----
        def snapshot(tensors):
            """The state select="best" keeps; on the host under expert parallel (a second GPU copy of this rank's
            experts' fp32 masters does not fit)."""
            if ep_on:
                return [t.detach().to("cpu", copy=True) for t in tensors]
            return [t.detach().clone() for t in tensors]

        ema = [p.detach().clone() for p in trainable] if cfg.ema_decay > 0 else None

        def swap_in(values):
            """Load ``values`` into the trainable tensors; return the previous values."""
            with torch.no_grad():
                previous = [p.detach().clone() for p in trainable]
                for p, v in zip(trainable, values):
                    p.copy_(v)
                for param, master in fp_pairs:
                    param.copy_(master)
            refresh()
            return previous

        def evaluate(tuning) -> float:
            """Mean block loss over the selection samples of the parameters that would be kept."""
            indices = val_idx if held else train_idx
            previous = swap_in(ema) if ema is not None else None
            total = torch.zeros((), dtype=torch.float64, device=device)
            count = 0
            with torch.no_grad():
                for i in range(0, len(indices), batch_size):
                    chunk = indices[i : i + batch_size]
                    pred, ref = tuning.forward(chunk)
                    if loss_device is not None:
                        pred = pred.to(loss_device)
                    total += block_loss(pred, ref, chunk).double().to(device) * len(chunk)
                    count += len(chunk)
            total, count = float(total), float(count)
            if ddp:
                total, count = all_reduce_values([total, count], device)
            if previous is not None:
                swap_in(previous)
            return total / max(1.0, count)

        start = time.time()
        epoch_losses: list[float] = []
        evals: list[tuple[int, float]] = []
        best_state, best_step, best_value = None, 0, float("inf")
        first_loss = None
        running = []
        step_losses = []  # this step's micro-batch losses, still on the device
        pending_losses = None  # the previous step's, being copied to the host

        def drain(pending):
            """Check and record one step's losses (one host sync per step, a step late)."""
            nonlocal first_loss
            if pending is None:
                return
            values, event, first_micro = pending
            event.synchronize()
            values = values.tolist()
            for j, value in enumerate(values):
                if not math.isfinite(value):
                    raise FloatingPointError(
                        f"Block-AP: non-finite loss at micro step {first_micro + j} of {block_ctx.block_name}"
                    )
            if first_loss is None:
                first_loss = values[0]
            running.extend(values)

        with session as tuning:
            active_inputs, fp_outputs = tuning.pull_pools(self.pull_tuning_pool, batch_size)
            if evaluating:
                best_value = evaluate(tuning)
                evals.append((0, best_value))
            if selecting:
                best_state = snapshot(trainable)
            optimizer.zero_grad(set_to_none=True)
            # the whole sample order up front (the same draws as drawing it step by step)
            plan = [step_chunks(t) for t in range(total_steps)]
            joined = ep_on and self._joins_rows(block, active_inputs)
            plain_mse = cfg.loss_type not in ("kl_full", "token_rel")
            counted = [int(torch.count_nonzero(m)) for m in valid_token_mask] if valid_token_mask else None
            if joined:
                plan = self._join_steps(plan, active_inputs, cfg.micro_tokens, device)
            flat = [chunk for chunks in plan for chunk in chunks]
            prefetcher = None
            if cached and flat and _on_host(active_inputs) and _on_host(fp_outputs) and str(device).startswith("cuda"):
                prefetcher = _HostBatchPrefetcher(active_inputs, fp_outputs, flat, device, loss_device, dim=int(joined))
            apart = ddp and not ep_on and cfg.sync_every > 1  # the ranks step on their own between two averages
            reducer = _GradReducer(dense_wrappers, fp_masters, _comm_dtype(cfg)) if ddp and not apart else None
            ep_ids = {id(p) for w in (stacks or ep_wrappers) for p in w.parameters()}
            dense_trainable = [p for p in trainable if id(p) not in ep_ids]
            ep_trainable = [p for p in trainable if id(p) in ep_ids]
            # The gradient, AdamW and the requantization of a linear in one pass over its tensors: for that the clipping
            # factor would have to be known before the pass that yields the norm. The first step runs separate passes;
            # if its norm is far below the limit the block goes on in one pass, and every epoch checks the largest norm.
            one_pass = one_pass and not os.environ.get("AR_BAP_DEBUG_SYNC")
            unclipped = one_pass and not self.clip_grad > 0
            largest = torch.zeros(2, device=device)  # squared gradient norms: this rank's experts, everything else
            micro = 0
            for t, chunks in enumerate(plan):
                if reducer is not None:
                    reducer.begin()
                for c, indices in enumerate(chunks):
                    if reducer is not None and c == len(chunks) - 1:
                        reducer.arm()  # the last micro batch's weight gradients are final: reduce them
                    if prefetcher is not None:
                        x, ref = prefetcher.get(micro)
                    else:
                        x, ref = _gather_pair(active_inputs, fp_outputs, indices, device, loss_device, int(joined))
                    # one forward for the whole micro batch (the runner would split it into batch_size
                    # pieces, and each piece would accumulate into the weight-gradient buffers again)
                    lengths = [int(active_inputs[i].shape[1]) for i in indices] if joined else None
                    drawn = None
                    if cfg.token_share < 1:
                        drawn = pack.draw(indices, device, importance=None if importance is None else importance(ref))
                        at = pack.drawn
                    pred = self.block_forward.forward_batch(
                        block, x, active_inputs, input_others, indices, tuning.forward_device, row_lengths=lengths
                    )
                    if loss_device is not None:
                        pred = pred.to(loss_device)
                    fused_loss = None
                    if drawn is not None and joined:  # the mean over the rows of each row's own loss
                        drawn = (drawn * pack.row_means(indices, device)).index_select(0, at).to(pred.device)
                        fused_loss = weighted_mse(pred, ref.index_select(1, at.to(ref.device)), drawn, len(indices))
                    elif drawn is not None:
                        fused_loss = weighted_mse(pred, ref, drawn, sum(pack.counted[i] for i in indices))
                    elif plain_mse and not joined:
                        mask = torch.cat([valid_token_mask[i].view(-1) for i in indices]) if valid_token_mask else None
                        fused_loss = batch_mse(pred, ref, mask, sum(counted[i] for i in indices) if counted else 0)
                    if fused_loss is not None:
                        losses = [fused_loss]
                    elif joined and plain_mse and not valid_token_mask:
                        losses = row_mse(pred, ref, lengths).unbind()
                    elif joined:
                        # the mean over the rows of each row's own loss, as with one micro batch per row
                        rows = zip(pred.split(lengths, dim=1), ref.split(lengths, dim=1), indices)
                        losses = [block_loss(p, r, [i]) for p, r, i in rows]
                    else:
                        losses = [block_loss(pred, ref, indices)]
                    if t < 2:
                        _memlog(f"step {t} micro {c} forward")
                    weight = len(indices) / len(losses) / (sum(map(len, chunks)) if apart else global_batch)
                    (torch.stack(losses).sum() * weight if joined else losses[0] * weight).backward()
                    if t < 2:
                        _memlog(f"step {t} micro {c} backward")
                    step_losses.extend(loss.detach().float() for loss in losses)
                    micro += 1
                if step_losses:
                    values = torch.stack(step_losses)
                    host = torch.empty(values.shape, dtype=values.dtype, pin_memory=values.is_cuda)
                    host.copy_(values, non_blocking=True)
                    event = torch.cuda.Event() if values.is_cuda else _DoneEvent()
                    if values.is_cuda:
                        event.record()
                    drain(pending_losses)
                    pending_losses = (host, event, micro - len(step_losses))
                    step_losses = []
                step = t + 1  # optimizer steps done after this one
                for param, master in fp_pairs:
                    master.grad = None if param.grad is None else param.grad.detach().float()
                    param.grad = None
                if unclipped:
                    own = stacks or ep_wrappers
                    squares = self._one_pass_step(optimizer, reducer, own, units, dense_wrappers, fp_masters)
                    largest = torch.maximum(largest, squares)
                elif reducer is not None:
                    reducer.issue()
                    for unit in stacks:  # this rank's experts take no part in the reduction: work while it runs
                        unit.backward_qdq()
                    reducer.wait()  # every rank now holds the global gradient sums
                    if os.environ.get("AR_BAP_DEBUG_SYNC"):
                        reducer.check_in_sync([w._gbuf for w in reducer.order], f"step {step} gradient buffers")
                        reducer.check_in_sync(dense_trainable, f"step {step} parameters before the update")
                if cached and not unclipped:
                    for wrapper in units if reducer is None else dense_wrappers:
                        wrapper.backward_qdq()
                    if reducer is not None and not stacks:
                        for wrapper in ep_wrappers:
                            wrapper.backward_qdq()
                in_one_pass = unclipped
                if self.clip_grad > 0 and not unclipped:
                    if ep_on:
                        norm = _ep_clip_grad_norm(dense_trainable, ep_trainable, self.clip_grad, device)
                    else:
                        norm = torch.nn.utils.clip_grad_norm_(trainable, self.clip_grad)
                    if t == 0:
                        unclipped = one_pass and float(norm) < self.clip_grad / 30
                optimizer.step()
                if t < 2:
                    _memlog(f"step {t} optimizer")
                    if t == 0:
                        _memlog_tensors("after step 0")
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for w, low, high in trust:
                        w.copy_(torch.clamp(w, low, high))
                    for param, master in fp_pairs:
                        param.copy_(master)
                    if ema is not None:
                        decay = min(cfg.ema_decay, (1 + step) / (10 + step))
                        for e, p in zip(ema, trainable):
                            e.lerp_(p.detach(), 1 - decay)
                evaluates = evaluating and (step % eval_every == 0 or step == total_steps)
                averages = apart and (step % cfg.sync_every == 0 or step == total_steps or evaluates)
                if averages:
                    _average_over_ranks([p.data for p in trainable])
                    with torch.no_grad():
                        for param, master in fp_pairs:
                            param.copy_(master)
                if not in_one_pass or averages:
                    refresh()
                if cached:
                    for wrapper in units:
                        wrapper.begin_step()
                if unclipped and self.clip_grad > 0 and step % steps_per_epoch == 0:
                    experts, rest = (float(x) for x in largest)
                    if ep_on:
                        experts = all_reduce_values([experts], device)[0]
                    if experts + rest > self.clip_grad**2:  # an upper bound of the largest norm of all ranks
                        logger.warning(
                            "Block-AP %s: the gradient norm reached up to %.3g, over the limit of %.3g, in steps that "
                            "did not clip it; clipping from here on",
                            block_ctx.block_name,
                            math.sqrt(experts + rest),
                            self.clip_grad,
                        )
                        unclipped = False
                if reducer is not None and step % steps_per_epoch == 0:
                    reducer.check_in_sync(dense_trainable)  # this rank's experts differ from the others' by design
                # cosine per group, stepped after the update as EfficientQAT does
                for group in optimizer.param_groups:
                    group["lr"] = _cosine_lr(group["base_lr"], group["base_lr"] / self.min_lr_factor, step, total_steps)
                if step % steps_per_epoch == 0:
                    drain(pending_losses)
                    pending_losses = None
                    epoch_losses.append(sum(running) / len(running))
                    running = []
                if evaluates:
                    drain(pending_losses)
                    pending_losses = None
                    value = evaluate(tuning)
                    evals.append((step, value))
                    if selecting and value < best_value:
                        best_value, best_step = value, step
                        best_state = snapshot(ema if ema is not None else trainable)
            drain(pending_losses)
            pending_losses = None
            if prefetcher is not None:
                prefetcher.close()
            optimizer.zero_grad(set_to_none=True)
            optimizer.state.clear()  # the moments' memory
            solved = ""
            if cfg.solve_writers:
                solved = self._solve_writers(
                    block,
                    wrappers,
                    active_inputs,
                    fp_outputs,
                    input_others,
                    train_idx,
                    pack,
                    importance,
                    ddp,
                    device,
                    loss_device,
                )
                if evaluating:
                    solved += f", held-out loss after it {evaluate(tuning):.3e}"
        if running:
            epoch_losses.append(sum(running) / len(running))

        del optimizer
        if os.environ.get("AR_BAP_MEMLOG"):
            f32 = [
                n for n, t in list(block.named_parameters()) + list(block.named_buffers()) if t.dtype == torch.float32
            ]
            logger.info("[memlog] after training: fp32 params/buffers in the block (%d): %s", len(f32), f32[:12])
        if self.block_forward.token_pack is not None:
            self.block_forward.token_pack.detach()
        if cached:
            for wrapper in units:
                wrapper.disable_cache()
        # the parameters to keep: best evaluated state, else the EMA, else the last step
        if selecting:
            swap_in(best_state)
        elif ema is not None:
            swap_in(ema)
        if ddp:
            # the ranks took identical steps; rank 0's copy is what every rank keeps
            import torch.distributed as dist

            with torch.no_grad():
                for p in trainable:
                    if ep_on and id(p) in ep_ids:
                        continue  # an expert lives on its owner only
                    dist.broadcast(p.data, src=0)
                for param, master in fp_pairs:
                    param.copy_(master)
        for param, _ in fp_pairs:
            param.requires_grad_(False)
        for p in trainable:
            p.grad = None
        ema = best_state = trust = None  # (not del: the closures above refer to them)
        # how far the kept grid is from where it started (zero points changed, median scale ratio)
        with torch.no_grad():
            zero_moved = zero_total = 0
            ratios = []
            for wrapper, z0, s0 in zip(wrappers, init_zero, init_scale):
                if z0 is not None:
                    zero_moved += int((wrapper.zero_point.detach().round().clamp(0, wrapper.qmax) != z0).sum())
                    zero_total += z0.numel()
                ratios.append((wrapper.current_scale().detach().abs() / s0).flatten().float().cpu())
            scale_ratio = float(torch.cat(ratios).median())
            zero_frac = zero_moved / max(1, zero_total)
        del init_zero, init_scale, ratios
        self.compress_context.clear_memory()
        selected = ""
        if evaluating:
            selected = (
                f", {'held-out' if val_idx else 'train'} loss "
                + " ".join(f"{s}:{v:.3e}" for s, v in evals)
                + f" -> kept step {best_step if selecting else total_steps}"
            )
        logger.infoclean(
            f"quantized {len(quantized_names)}/{len(quantized_names) + len(unquantized_names)} layers in the block, "
            f"Block-AP loss step 0: {first_loss:.3e} -> epoch means "
            + ", ".join(f"{v:.3e}" for v in epoch_losses)
            + selected
            + solved
            + f", zero moved {zero_frac:.1%}, scale x{scale_ratio:.3f}"
            + f" ({time.time() - start:.0f} s)"
        )
        self.last_block_report = {
            "block": block_ctx.block_name,
            "evals": evals,
            "kept_step": best_step if selecting else total_steps,
            "steps": total_steps,
            "weight_lr": {int(b): cfg.weight_lr_for(b, total_steps) for b in sorted({w.bits for w in wrappers})},
            "scale_lr": block_scale_lr,
            "zero_moved": zero_frac,
            "scale_ratio": scale_ratio,
        }
        # The composer unwraps with the live parameters (set to the kept state above).
        return {}
