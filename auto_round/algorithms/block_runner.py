# Copyright (c) 2026 Intel Corporation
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
"""BlockForwardRunner — stateless block-forward execution engine.

This module owns:

* ``_DIFFUSION_OUTPUT_REGISTRY`` — a global map from block class name → output key order.
* :func:`register_diffusion_output` — public API to register new diffusion architectures.
* :class:`BlockForwardRunner` — the shared, stateless forward engine used by both the
  compressor and quantizers.
"""

from __future__ import annotations

import os
import uuid
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import torch

from auto_round.compressors.utils import block_forward
from auto_round.logger import logger
from auto_round.utils.device_manager import device_manager

if TYPE_CHECKING:
    from auto_round.compressors.base import BaseOrchestrator


# ---------------------------------------------------------------------------
# Diffusion block output registry
# ---------------------------------------------------------------------------

#: Maps block class name → ordered list of output tensor keys.
#: Register new diffusion architectures with :func:`register_diffusion_output`.
_DIFFUSION_OUTPUT_REGISTRY: dict[str, list[str]] = {}

#: Maps decoder block class name to output keys that become the next block's inputs.
_BLOCK_OUTPUT_REGISTRY: dict[str, list[str]] = {}


def register_diffusion_output(block_cls_name: str, output_keys: list[str]) -> None:
    """Register the output key order for a diffusion transformer block class.

    Args:
        block_cls_name: The ``__class__.__name__`` of the diffusion block
            (e.g. ``"FluxTransformerBlock"``).
        output_keys: Ordered list of tensor keys returned by the block's
            forward pass (e.g. ``["encoder_hidden_states", "hidden_states"]``).
            ``"hidden_states"`` must be present.

    Example::

        register_diffusion_output("MyDiTBlock", ["hidden_states"])
    """
    _DIFFUSION_OUTPUT_REGISTRY[block_cls_name] = output_keys


def register_block_output(block_cls_name: str, output_keys: list[str]) -> None:
    """Register tuple output keys that should be forwarded to the next block."""
    _BLOCK_OUTPUT_REGISTRY[block_cls_name] = output_keys


# Built-in diffusion block registrations.
# Add new architectures here instead of editing BlockRunner internals.
register_diffusion_output("FluxTransformerBlock", ["encoder_hidden_states", "hidden_states"])
register_diffusion_output("FluxSingleTransformerBlock", ["encoder_hidden_states", "hidden_states"])
register_diffusion_output("OvisImageTransformerBlock", ["encoder_hidden_states", "hidden_states"])
register_diffusion_output("OvisImageSingleTransformerBlock", ["encoder_hidden_states", "hidden_states"])
register_diffusion_output("StableAudioDiTBlock", ["hidden_states"])
register_diffusion_output("WanTransformerBlock", ["hidden_states"])

# GLM DSA full indexer layers return top-k indices for subsequent shared layers.
register_block_output("GlmMoeDsaDecoderLayer", ["hidden_states", "prev_topk_indices"])


# ---------------------------------------------------------------------------
# BlockForwardRunner
# ---------------------------------------------------------------------------


# TODO wenhuach better follow heng's imp to decouple llm/diffusion
def _entry_shapes(value):
    if isinstance(value, torch.Tensor):
        return tuple(value.shape)
    if isinstance(value, (tuple, list)):
        return tuple(_entry_shapes(v) for v in value)
    if isinstance(value, dict):
        return tuple((k, _entry_shapes(v)) for k, v in value.items())
    return type(value).__name__


def _shared_entries_differ(entries: list) -> bool:
    first = _entry_shapes(entries[0])
    return any(_entry_shapes(e) != first for e in entries[1:])


def _cat_device_safe(tensors: list, dim: int) -> torch.Tensor:
    """Concatenate per-sample tensors that may live on different devices.

    Distributed calibration pools keep each sample on its owning DDP device;
    batch selection that crosses owners moves the minority to the first
    piece's device (same-device selections -- the common DDP case -- stay
    copy-free).
    """
    if not tensors:
        raise ValueError("_cat_device_safe: empty selection")
    dev = tensors[0].device
    if any(t.device != dev for t in tensors):
        logger.debug(
            "_cat_device_safe: moved %d/%d pieces to %s",
            sum(1 for t in tensors if t.device != dev),
            len(tensors),
            dev,
        )
        tensors = [t.to(dev) for t in tensors]
    return torch.cat(tensors, dim=dim)


class _PoolArena:
    """NVMe-backed storage for one calibration pool (a list of equally shaped per-sample tensors).

    Enabled by ``AR_POOL_DIR=<directory>``. The block-input / reference-output pools of a large
    calibration set (e.g. 2048 x 2048 tokens x 2560 dims in bf16 = 21 GB per pool, three pools alive at
    once) otherwise live in host RAM. Here each pool is one file mapped with ``MAP_SHARED`` and
    unlinked right away: the page cache holds what fits, the rest is read back from the drive, and the
    space is returned when the last per-sample view is freed (also when the process dies).
    The values are the same bits, so results are unchanged.
    """

    MIN_BYTES = 1 << 20  # smaller tensors (masks, ids) stay in RAM

    def __init__(self, directory: str, n_slots: int, like: torch.Tensor):
        os.makedirs(directory, exist_ok=True)
        self.shape, self.dtype, self.slot = tuple(like.shape), like.dtype, like.numel()
        path = os.path.join(directory, f"pool-{os.getpid()}-{uuid.uuid4().hex}.bin")
        self.flat = torch.from_file(path, shared=True, size=n_slots * self.slot, dtype=like.dtype)
        os.unlink(path)
        self.n_slots, self.next = n_slots, 0

    @classmethod
    def wants(cls, t: torch.Tensor) -> bool:
        return t.numel() * t.element_size() >= cls.MIN_BYTES

    def fits(self, t: torch.Tensor) -> bool:
        return tuple(t.shape) == self.shape and t.dtype == self.dtype and self.next < self.n_slots

    def put(self, t: torch.Tensor) -> torch.Tensor:
        k = self.next
        self.next += 1
        view = self.flat[k * self.slot : (k + 1) * self.slot].view(self.shape)
        view.copy_(t.detach())
        return view


class _PinnedArena:
    """Page-locked host storage for one per-sample pool, allocated in 1 GiB chunks.

    The chunks come from torch's pinned (caching) host allocator, so the next block's pool of
    the same shape reuses the freed chunks. Device-to-host copies into these views are
    asynchronous, and the next block's host-to-device copies out of them are too.
    """

    CHUNK_BYTES = 1 << 30

    def __init__(self, like: torch.Tensor, n_slots: int, remaining_bytes: int | None = None):
        """``remaining_bytes``: the bytes of all the slots still to come when their shapes differ (calibration
        rows of different lengths); ``None`` when all have the shape of ``like``."""
        self.shape, self.dtype = tuple(like.shape), like.dtype
        self.remaining = n_slots
        self.remaining_bytes = remaining_bytes
        self.slot_bytes = self.bytes_for(self.shape)  # one sample of the shape of ``like``
        self.chunk, self.used = None, 0  # used: bytes of the current chunk

    def bytes_for(self, shape) -> int:
        numel = 1
        for d in shape:
            numel *= d
        return numel * torch.empty((), dtype=self.dtype).element_size()

    def fits(self, t: torch.Tensor) -> bool:
        if t.dtype != self.dtype or self.remaining <= 0:
            return False
        return self.remaining_bytes is not None or tuple(t.shape) == self.shape

    def take(self, shape=None) -> torch.Tensor:
        shape = self.shape if shape is None else tuple(shape)
        need = self.bytes_for(shape)
        if self.chunk is None or self.used + need > self.chunk.numel():
            # a 1 GiB chunk (the pinned allocator rounds to powers of two anyway), or what the remaining
            # slots need when that is less
            rest = self.remaining_bytes if self.remaining_bytes is not None else need * self.remaining
            self.chunk, self.used = (
                torch.empty(max(need, min(self.CHUNK_BYTES, rest)), dtype=torch.uint8, pin_memory=True),
                0,
            )
        start = self.used
        view = self.chunk[start : start + need].view(self.dtype).view(shape)
        self.used += need
        self.remaining -= 1
        if self.remaining_bytes is not None:
            self.remaining_bytes -= need
        return view


def _int8_pools() -> bool:
    """AR_POOL_COMPRESS=int8: the pipelined collection writes int8 pools (with AR_POOL_DIR, what RAM cannot hold goes to files there)."""
    from auto_round.algorithms.packed_pool import pool_compression

    return pool_compression() is not None


def _fast_collect_enabled() -> bool:
    return os.environ.get("AR_FAST_COLLECT", "1").lower() not in ("0", "false", "no")


class BlockForwardRunner:
    """Stateless block-forward execution engine shared across quantizer & compressor.

    Created **once** by the compressor at init time and shared with quantizers
    via :class:`QuantizationRunContext`.

    Usage::

        # Orchestrator creates once:
        self.block_forward = BlockForwardRunner.from_orchestrator(self)

        # Quantizer (via _run_ctx):
        output = self._run_ctx.block_forward_runner(block, inputs, others, indices)

    To register a new diffusion block output layout::

        from auto_round.algorithms.block_runner import register_diffusion_output
        register_diffusion_output("MyDiTBlock", ["hidden_states"])
    """

    # Class-level reference to the module-level registry — read-only view for
    # tests and introspection (e.g. ``BlockForwardRunner.DIFFUSION_OUTPUT_CONFIGS``).
    DIFFUSION_OUTPUT_CONFIGS = _DIFFUSION_OUTPUT_REGISTRY

    def __init__(
        self,
        batch_dim: int = 0,
        batch_size: int = 8,
        device: str | torch.device = "cpu",
        cache_device: str | torch.device = "cpu",
        amp: bool = True,
        amp_dtype: torch.dtype | None = None,
        is_diffusion: bool = False,
        shared_cache_keys: tuple = (),
        output_config: list[str] | None = None,
        enable_torch_compile: bool = True,
        parallel_execution=None,
        shared_cache_selector=None,
    ) -> None:
        self.batch_dim = batch_dim
        self.batch_size = batch_size
        self.device = device
        self.cache_device = cache_device
        self.amp = amp
        self.amp_dtype = amp_dtype if amp_dtype is not None else torch.bfloat16
        self.is_diffusion = is_diffusion
        self.shared_cache_keys = shared_cache_keys
        self.output_config = output_config if output_config is not None else ["hidden_states"]
        self.enable_torch_compile = enable_torch_compile
        self.token_pack = None  # Block-AP: leaves the padding of the samples in a forward out of its products
        self._samples = None
        self.parallel_execution = parallel_execution
        self.shared_cache_selector = shared_cache_selector
        self.last_output_dict = None
        self.block_forward = block_forward
        # Keep the uncompiled function available for calibration passes that
        # install forward hooks.  Dynamo does not re-trace a cached graph when
        # hooks are added after the graph was built (torch 2.7), so hook
        # statistics such as ``act_max`` silently stay unset.  Those passes
        # must therefore call the eager function explicitly.
        self._eager_block_forward = block_forward
        if self.enable_torch_compile:
            from auto_round.utils import compile_func

            self.block_forward = compile_func(self.block_forward, device)

    # ── Factory ──────────────────────────────────────────────────────────────

    @classmethod
    def from_orchestrator(cls, orchestrator: BaseOrchestrator, enable_torch_compile=True) -> BlockForwardRunner:
        """Create from an orchestrator instance (called once at orchestrator init)."""
        model_ctx = getattr(orchestrator, "model_context", None)
        is_diffusion = getattr(model_ctx, "is_diffusion", False) if model_ctx else False
        output_config = getattr(model_ctx, "output_config", None) if model_ctx else None
        from auto_round.modeling.deepseek_v4 import is_deepseek_v4, select_shared_rope

        shared_selector = select_shared_rope if is_deepseek_v4(getattr(model_ctx, "model", None)) else None

        return cls(
            batch_dim=getattr(orchestrator, "batch_dim", 0),
            batch_size=getattr(orchestrator, "batch_size", 8),
            device=device_manager.device,
            cache_device=getattr(orchestrator, "cache_device", "cpu"),
            amp=getattr(orchestrator, "amp", True),
            amp_dtype=getattr(orchestrator, "amp_dtype", torch.bfloat16),
            is_diffusion=is_diffusion,
            shared_cache_keys=getattr(orchestrator, "shared_cache_keys", ()),
            output_config=output_config,
            enable_torch_compile=enable_torch_compile,
            parallel_execution=getattr(orchestrator, "parallel_execution", None),
            shared_cache_selector=shared_selector,
        )

    # ── Core forward ─────────────────────────────────────────────────────────

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        return self.forward(*args, **kwargs)

    def forward(
        self,
        block: torch.nn.Module,
        inputs: list[torch.Tensor] | dict,
        input_others: dict,
        indices: torch.Tensor | None = None,
        cache_device=None,
        eager: bool = False,
    ) -> list[torch.Tensor] | torch.Tensor:
        """Run block forward with batching, output normalization, and cache transfer.

        Args:
            block:        The transformer block.
            inputs:       Cached inputs (list[Tensor] for LLM/MLLM, dict for diffusion).
            input_others: Auxiliary kwargs (attention_mask, position_ids, etc.).
            indices:      Sample indices to forward. None = all samples.
            cache_device: Device for the returned tensor(s).  When ``None`` (default)
                          ``self.cache_device`` is used.  Pass an explicit device to
                          override for a single call without mutating shared state.

        Returns:
            if indices is not None, this func returns tensor, otherwise list
            Normalized output tensor on ``cache_device`` (or ``self.cache_device``).
        """
        if cache_device is None:
            from auto_round.parallel.dp.spmd import current_rank

            rank = current_rank()
            if rank is not None:
                # a data-parallel rank keeps its outputs on its own device: the
                # loss is staged there, and parking them on the shared cache
                # device would copy every rank's output out and back each step
                cache_device = rank.device
        out_device = cache_device if cache_device is not None else self.cache_device
        # Per-chunk calibration-data placement (--calibration_data_device): list mode (indices is
        # None -- the cat at the end of indices-mode requires same-device outputs)
        # and only when the caller did not pin a device for this call.
        placement = getattr(self, "pool_placement", None) if cache_device is None and indices is None else None
        is_returned_list = True
        if indices is not None:
            is_returned_list = False
        num_samples = self._count_samples(inputs)
        if isinstance(inputs, list):
            device = inputs[0].device
        elif isinstance(inputs, dict):
            first_val = next(iter(inputs.values()))
            device = first_val[0].device if isinstance(first_val, list) else first_val.device
        else:
            device = inputs.device

        self.last_output_dict = None
        output_dict = {}
        if indices is None:
            indices = torch.arange(num_samples, dtype=torch.long, device=device)
        elif not isinstance(indices, torch.Tensor):
            indices = torch.tensor(indices, dtype=torch.long, device=device)
        else:
            indices = indices.to(device=device)

        # pipelined host pool -> device -> pinned host pool collection (same batches, same values)
        if (
            is_returned_list
            and placement is None
            and (not os.environ.get("AR_POOL_DIR") or _int8_pools())
            and str(out_device) == "cpu"
            and isinstance(inputs, list)
            and inputs
            and torch.is_tensor(inputs[0])
            and not self.is_diffusion
            and (self.parallel_execution is None or not self.parallel_execution.is_tp)
            and _fast_collect_enabled()
        ):
            result = self._collect_pipelined(block, inputs, input_others, eager)
            if result is not None:
                return result

        outputs = []
        # AR_POOL_DIR: park the returned per-sample pool on a drive instead of in host RAM (see _PoolArena)
        pool_dir = os.environ.get("AR_POOL_DIR") if (is_returned_list and placement is None) else None
        if pool_dir is not None and str(out_device) != "cpu":
            pool_dir = None
        arena = None

        for i in range(0, len(indices), self.batch_size):
            batch_indices = indices[i : i + self.batch_size]
            batch_inputs, batch_others = self._select_batch(inputs, input_others, batch_indices)
            if eager:
                raw_output = self._forward_one_batch(block, batch_inputs, batch_others, eager=True)
            else:
                raw_output = self._forward_one_batch(block, batch_inputs, batch_others)
            if self.parallel_execution is not None and self.parallel_execution.is_tp:
                raw_output = self.parallel_execution.replicated(raw_output)
            batch_output_dict = self._get_output_dict(raw_output, block)
            output = self._normalize_output(raw_output, block)
            if is_returned_list and self.batch_size != 1:  # split  it to 1
                if batch_output_dict:
                    for key, value in batch_output_dict.items():
                        output_dict.setdefault(key, []).extend(
                            item.to(out_device) for item in self.split_outputs(value)
                        )
                output = self.split_outputs(output)
            else:
                if batch_output_dict:
                    for key, value in batch_output_dict.items():
                        output_dict.setdefault(key, []).append(value.to(out_device))
                output = [output]
            if placement is not None:
                base = len(outputs)
                outputs.extend(item.to(placement.device_for_index(base + j)) for j, item in enumerate(output))
            else:
                for item in output:
                    if pool_dir is not None and _PoolArena.wants(item):
                        if arena is None:
                            arena = _PoolArena(pool_dir, len(indices), item)
                        if arena.fits(item):
                            outputs.append(arena.put(item))
                            continue
                    outputs.append(item.to(out_device))
            del raw_output, batch_output_dict, output, batch_inputs, batch_others

        if not outputs:
            raise RuntimeError("BlockForwardRunner.forward: no outputs collected.")

        if is_returned_list:
            result = outputs
            if output_dict:
                self.last_output_dict = output_dict
                self.last_output_dict["hidden_states"] = result
            return result
        else:
            outputs = torch.cat(outputs, dim=self.batch_dim)
            if output_dict:
                self.last_output_dict = {
                    key: torch.cat(values, dim=self.batch_dim) for key, values in output_dict.items()
                }
                self.last_output_dict["hidden_states"] = outputs

        return outputs

    def _collect_pipelined(self, block, inputs, input_others, eager=False):
        """All samples of a list pool through ``block``, outputs into a pinned host pool.

        The batches are those of the plain loop (``batch_size`` consecutive samples; the
        environment variable ``AR_COLLECT_BATCH`` overrides the size), so the outputs are
        the same values. The next batch's inputs are copied to the device on a side stream
        while the current batch computes, and the outputs go to page-locked host memory
        with asynchronous copies; the call synchronizes once at the end.
        Returns ``None`` (nothing done) when the block's outputs need the general path.
        """
        fwd_device = torch.device(self._forward_device(block))
        if fwd_device.type != "cuda":
            return None
        bs = max(1, int(os.environ.get("AR_COLLECT_BATCH") or self.batch_size))
        n = len(inputs)
        chunks = [list(range(i, min(n, i + bs))) for i in range(0, n, bs)]
        # rows joined along the tokens (the quantizer sets the packs for blocks that support it)
        joined = getattr(self, "row_packs", None)
        if joined is not None:
            if sum(map(len, joined)) != n:
                raise RuntimeError(f"row packs of {sum(map(len, joined))} samples for a pool of {n}")
            chunks = joined
        from auto_round.algorithms.packed_pool import PoolFileIO

        io = PoolFileIO(inputs, chunks) if PoolFileIO.applies(inputs) else None
        try:
            return self._collect_chunks(block, inputs, input_others, eager, fwd_device, chunks, joined, io)
        finally:
            if io is not None:
                io.close()

    def _collect_chunks(self, block, inputs, input_others, eager, fwd_device, chunks, joined, io):
        """:meth:`_collect_pipelined` over ``chunks``; ``io`` moves the pools that are in files."""
        n = len(inputs)
        copy_stream = torch.cuda.Stream(fwd_device)
        d2h_stream = torch.cuda.Stream(fwd_device)
        main = torch.cuda.current_stream(fwd_device)

        def stage(c):
            idx = chunks[c]
            rows = dict(zip(idx, io.read(c))) if io is not None else inputs
            with torch.cuda.stream(copy_stream):
                first = rows[idx[0]]
                n0 = first.shape[self.batch_dim] if first.dim() > self.batch_dim else 1
                if joined is not None:
                    x = torch.cat([rows[i].to(fwd_device, non_blocking=True) for i in idx], dim=1)
                elif self.batch_dim != 0 or any(rows[i].shape != first.shape for i in idx):
                    parts = [rows[i] for i in idx]
                    if io is not None:
                        parts = [p.to(fwd_device, non_blocking=True) for p in parts]
                    if len({p.device for p in parts}) > 1:  # int8 pools split over RAM and the GPU (AR_POOL_VRAM_GB)
                        parts = [p.to(fwd_device, non_blocking=True) for p in parts]
                    x = torch.cat(parts, dim=self.batch_dim).to(fwd_device, non_blocking=True)
                else:
                    x = torch.empty((n0 * len(idx),) + tuple(first.shape[1:]), dtype=first.dtype, device=fwd_device)
                    for j, i in enumerate(idx):
                        x[j * n0 : (j + 1) * n0].copy_(rows[i], non_blocking=True)
                event = torch.cuda.Event()
                event.record(copy_stream)
            if io is not None:
                io.release(c, event)
            return x, event

        # in place: the composer marked the input pool dead after this pass, so each output goes into
        # its sample's input tensor (no second pool alive at once)
        in_place = bool(getattr(self, "in_place_next", False))
        self.in_place_next = False
        # AR_POOL_COMPRESS=int8: the outputs go to int8 pools (a bf16 input pool is not reused in place)
        from auto_round.algorithms.packed_pool import (
            PLACEMENT,
            PackedActivation,
            PackedArena,
            packable,
            pool_compression,
        )

        compress = pool_compression() is not None
        self.last_output_dict = None
        outputs, arena = [None] * n, None  # by sample: joined rows come in any order
        left = {}  # the shape of every output still to come (a block's output has its input's shape)
        if joined is not None:
            left = {i: tuple(t.shape[:-1]) for i, t in enumerate(inputs)}
        taken = 0
        staged = stage(0)
        for c, idx in enumerate(chunks):
            x, event = staged
            main.wait_event(event)
            x.record_stream(main)
            if c + 1 < len(chunks):
                staged = stage(c + 1)
            lengths = [inputs[i].shape[1] for i in idx] if joined is not None else None
            batch_others = self._joined_others(
                block, inputs, input_others, torch.tensor(idx, dtype=torch.long), lengths
            )
            self._samples = idx if joined is None else None
            raw_output = self._forward_one_batch(block, x, batch_others, eager=eager)
            if c == 0 and self._get_output_dict(raw_output, block):
                main.synchronize()
                return None  # extra outputs for the next block: the general path collects them
            output = self._normalize_output(raw_output, block)
            done = torch.cuda.Event()
            done.record(main)
            d2h_stream.wait_event(done)
            with torch.cuda.stream(d2h_stream):
                to_files = []
                pieces = self.split_outputs(output) if joined is None else output.split(lengths, dim=1)
                for i, piece in zip(idx, pieces):
                    src = inputs[i]
                    if compress and piece.dtype == torch.float32 and src.dtype in (torch.bfloat16, torch.float16):
                        # a trained block can hand back fp32 hidden states for bf16 inputs (the reference chain stays
                        # bf16); keep the pool in the input's dtype so it packs to int8 instead of a 4x larger fp32
                        # pinned pool (on a large MoE the host ran out of memory at the second block)
                        if not getattr(self, "_warned_fp32_pool", False):
                            self._warned_fp32_pool = True
                            logger.info("pipelined collection: fp32 block outputs stored as %s (int8 pool)", src.dtype)
                        piece = piece.to(src.dtype)
                    pack = compress and packable(piece)
                    if (
                        in_place
                        and (src.device.type == "cpu" or isinstance(src, PackedActivation))  # GPU-held int8 slots too
                        and src.shape == piece.shape
                        and src.dtype == piece.dtype
                        and isinstance(src, PackedActivation) == pack
                    ):
                        dst = src
                    else:
                        if arena is None or not arena.fits(piece) or isinstance(arena, PackedArena) != pack:
                            if compress and not pack and os.environ.get("AR_BAP_MEMLOG"):
                                f32 = [
                                    nm
                                    for nm, t in list(block.named_parameters()) + list(block.named_buffers())
                                    if t.dtype == torch.float32
                                ]
                                logger.info(
                                    "[memlog] pipelined pool not packed: %s %s; fp32 in block (%d): %s; input dtype %s",
                                    piece.dtype,
                                    tuple(piece.shape),
                                    len(f32),
                                    f32[:10],
                                    inputs[0].dtype,
                                )
                            arena = (PackedArena if pack else _PinnedArena)(piece, n - taken)
                            rest = left.values() if joined is not None else [t.shape[:-1] for t in inputs[taken:]]
                            if any(tuple(s) != tuple(piece.shape[:-1]) for s in rest):
                                # rows of different lengths (dynamic calibration): one arena carves every
                                # remaining output out of shared chunks, sized from the inputs' shapes
                                # (a block's output has its input's shape); per shape it would take a chunk each
                                arena.remaining_bytes = sum(
                                    arena.bytes_for(tuple(s) + tuple(piece.shape[-1:])) for s in rest
                                )
                        dst = arena.take(piece.shape)
                    if io is not None and getattr(dst, "store", None):
                        to_files.append((piece, dst))
                    else:
                        dst.copy_(piece, non_blocking=True)
                    piece.record_stream(d2h_stream)
                    outputs[i] = dst
                    taken += 1
                    left.pop(i, None)
                if to_files:
                    io.write([p for p, _ in to_files], [d for _, d in to_files], d2h_stream)
            del raw_output, output, x
        main.synchronize()
        d2h_stream.synchronize()
        if taken != n or any(o is None for o in outputs):
            raise RuntimeError(f"pipelined collection produced {taken} outputs for {n} samples")
        if compress:
            PLACEMENT.report()
        return outputs

    def forward_batch(self, block, hidden_states, inputs, input_others, indices, cache_device=None, row_lengths=None):
        """Forward one batch whose hidden states are already gathered on the device.

        ``hidden_states`` are the samples ``indices`` of the list pool ``inputs`` (e.g. staged by
        a prefetcher); the kwargs are selected from ``input_others`` as in :meth:`forward`. ``row_lengths``: the
        samples are joined along the tokens, for a block that declares ``supports_row_lengths``.
        """
        if not isinstance(indices, torch.Tensor):
            indices = torch.tensor(indices, dtype=torch.long)
        batch_others = self._joined_others(block, inputs, input_others, indices, row_lengths)
        self._samples = indices.tolist() if row_lengths is None else None
        raw_output = self._forward_one_batch(block, hidden_states, batch_others)
        if self.parallel_execution is not None and self.parallel_execution.is_tp:
            raw_output = self.parallel_execution.replicated(raw_output)
        output = self._normalize_output(raw_output, block)
        return output if cache_device is None else output.to(cache_device)

    def _joined_others(self, block, inputs, input_others, indices, row_lengths) -> dict:
        """The kwargs of a forward; for joined samples those of the first one plus ``row_lengths``, and, for a block
        that declares ``needs_row_kwargs``, those of every sample as ``row_kwargs`` (through its
        ``prepare_row_kwargs(kwargs, length)``, if it has one)."""
        if row_lengths is None:
            return self._select_batch(inputs, input_others, indices, gather_inputs=False)[1]
        every = len(indices) if getattr(block, "needs_row_kwargs", False) else 1
        rows = [
            self._select_batch(inputs, input_others, indices[j : j + 1], gather_inputs=False)[1] for j in range(every)
        ]
        prepare = getattr(block, "prepare_row_kwargs", None)
        if prepare is not None:
            rows = [prepare(kwargs, length) for kwargs, length in zip(rows, row_lengths)]
        others = {**rows[0], "row_lengths": list(row_lengths)}
        if getattr(block, "needs_row_kwargs", False):
            others["row_kwargs"] = rows
        pack = self.__dict__.get("token_pack")
        if pack is not None and pack.drawn is not None:  # Block-AP: the output is wanted at these tokens only
            others["row_tokens"] = pack.take_rows(row_lengths)
        return others

    # ── Input selection ──────────────────────────────────────────────────────

    @staticmethod
    def _gather_same_device(values: Any, target_device: str) -> Any:
        """Ensure per-sample tensors are same-device before torch.cat.

        With sharded calibration-data placement (--calibration_data_device)
        a selected batch can span several park
        devices; gather onto ``target_device`` (the compute device) in that
        case. Uniform-device selections are returned untouched -- byte-identical
        to the single-device behavior. Structured values (diffusion ``freqs``
        can be nested lists) pass through: the single-device lane never moves
        them either.
        """
        if not values or not all(hasattr(v, "device") for v in values):
            return values
        first = values[0].device
        if all(v.device == first for v in values):
            return values
        return [v.to(target_device) for v in values]

    def select_batch(
        self,
        inputs: Any,
        input_others: dict,
        indices: torch.Tensor,
    ) -> tuple[Any, dict]:
        """Slice inputs and others by sample indices (public for custom loops)."""
        return self._select_batch(inputs, input_others, indices)

    def count_samples(self, inputs: Any) -> int:
        """Return the number of cached calibration samples in ``inputs``."""
        return self._count_samples(inputs)

    # ── Helpers ──────────────────────────────────────────────────────────────

    def split_outputs(self, output: torch.Tensor) -> list[torch.Tensor]:
        """Split a batched output back into per-sample tensors."""
        return list(torch.split(output, 1, dim=self.batch_dim))

    # ── Private ──────────────────────────────────────────────────────────────

    def _forward_device(self, block) -> torch.device:
        """Staging device for a forward pass through ``block``.

        Normally the runner's global device. The one exception is a block
        that sits WHOLE on a single accelerator device other than the runner
        device -- a DDP mirror replica: staging its inputs to the global
        (primary) device would put the hidden states on a different GPU than
        the replica's weights. Blocks that span several accelerator devices
        (upstream sharded placement, routed by their align hooks) and
        mixed CPU/GPU blocks (CPU-pinned tables) keep the global device, so
        serial behavior is unchanged.
        """
        try:
            devs = {pp.device for pp in block.parameters()}
        except Exception as e:  # pragma: no cover - exotic modules
            logger.warning("block device sniff failed (%s); assuming the runner device", e)
            return self.device
        acc = {d for d in devs if d.type in ("cuda", "xpu", "hpu")}
        if len(acc) == 1 and devs <= (acc | {torch.device("cpu")}):
            (d,) = acc
            if d != self.device:
                return d
        return self.device

    def _forward_one_batch(self, block, batch_inputs, batch_others, eager: bool = False) -> Any:
        """Forward one already-selected batch through the block (raw output)."""
        # Stage on the block's actual device (see _forward_device). The shared
        # kwargs follow the hidden states so masks/position ids reach the same
        # GPU as the weights; for the serial path both are already there and
        # the moves are no-ops.
        from auto_round.utils.model import to_device

        fwd_device = self._forward_device(block)
        if isinstance(batch_inputs, dict):
            batch_inputs = dict(batch_inputs)
            batch_others = dict(batch_others)
            hidden_states = batch_inputs.pop("hidden_states")
            batch_others.update(batch_inputs)
        else:
            hidden_states = batch_inputs
        if torch.is_tensor(hidden_states) and hidden_states.device != fwd_device:
            hidden_states = hidden_states.to(fwd_device)
        batch_others = to_device(batch_others, fwd_device)
        forward_fn = self._eager_block_forward if eager else self.block_forward
        # an object that prepares the forward for the samples in it (Block-AP: which of their tokens are padding)
        samples, self._samples = self.__dict__.get("_samples"), None
        pack = self.__dict__.get("token_pack")
        with nullcontext() if pack is None or samples is None else pack.forward(samples, hidden_states):
            return forward_fn(
                block,
                hidden_states,
                batch_others,
                self.amp,
                self.amp_dtype,
                fwd_device,
                None,
            )

    def _count_samples(self, inputs: Any) -> int:
        if isinstance(inputs, dict):
            hs = inputs.get("hidden_states")
            return len(hs) if isinstance(hs, list) else hs.shape[self.batch_dim]
        elif isinstance(inputs, list):
            return len(inputs)
        else:
            return inputs.shape[self.batch_dim]

    def _normalize_output(self, output: Any, block: torch.nn.Module = None) -> torch.Tensor:
        """Normalize block output to a single tensor."""
        if isinstance(output, torch.Tensor):
            return output

        if not isinstance(output, (tuple, list)):
            raise TypeError(f"Block output must be tensor or tuple/list, got {type(output).__name__}.")

        if len(output) == 0:
            raise ValueError("Block output is an empty tuple/list.")

        if self.is_diffusion:
            # Look up per-block-type output config from the module-level registry;
            # fall back to instance-level output_config.
            block_cls_name = block.__class__.__name__ if block is not None else None
            oc = (
                _DIFFUSION_OUTPUT_REGISTRY.get(block_cls_name, self.output_config)
                if block_cls_name
                else self.output_config
            )
            idx = oc.index("hidden_states")
            if idx >= len(output):
                raise ValueError(f"Diffusion output has {len(output)} elements, but hidden_states index is {idx}.")
            hs = output[idx]
            if not isinstance(hs, torch.Tensor):
                raise TypeError(f"Expected hidden_states tensor, got {type(hs).__name__}.")
            return hs

        first = output[0]
        if isinstance(first, torch.Tensor):
            return first
        raise TypeError(f"Block output[0] must be tensor, got {type(first).__name__}.")

    def _get_output_dict(self, output: Any, block: torch.nn.Module = None) -> dict[str, torch.Tensor] | None:
        if isinstance(output, torch.Tensor) or not isinstance(output, (tuple, list)):
            return None
        block_cls_name = block.__class__.__name__ if block is not None else None
        if self.is_diffusion:
            output_config = (
                _DIFFUSION_OUTPUT_REGISTRY.get(block_cls_name, self.output_config)
                if block_cls_name
                else self.output_config
            )
        else:
            output_config = _BLOCK_OUTPUT_REGISTRY.get(block_cls_name)
            if output_config is None:
                return None
        output_dict = {}
        for idx, key in enumerate(output_config):
            if idx >= len(output):
                break
            if isinstance(output[idx], torch.Tensor):
                output_dict[key] = output[idx]
        return output_dict or None

    def _pick_shared(self, val, indices):
        """Value of a shared cache key (e.g. rotary cos/sin) for the samples ``indices``.

        A shared key is captured once, then stored once per calibration batch.  Normally
        every entry is the same, and the first is used.  With calibration batches padded
        only to their own longest row the entries differ in sequence length; a forward
        chunk then holds samples of one length (``LengthGroupedIndexSampler``), so the
        entry of the calibration batch its first sample came from fits it.
        """
        if not isinstance(val, list):
            return val
        if len(val) == 1:
            return val[0]
        if _shared_entries_differ(val):
            b = int(indices[0]) // max(1, int(self.batch_size))
            return val[b] if b < len(val) else val[-1]
        idx = int(indices[0]) if len(indices) == 1 else 0
        return val[idx] if idx < len(val) else val[0]

    def _select_batch(self, inputs, input_others, indices, gather_inputs: bool = True):
        """Select a subset of inputs by indices (``gather_inputs=False``: only the kwargs)."""
        batch_dim = self.batch_dim
        shared_cache_keys = self.shared_cache_keys
        # Host ints, resolved once. ``indices`` rides on the inputs' device, so a
        # per-element ``int(i)`` read syncs an accelerator once per element;
        # every host-side consumer below draws from this list instead. Device
        # consumers (index_select on the inputs) keep the original tensor.
        idx_list = indices.tolist() if isinstance(indices, torch.Tensor) else list(indices)

        if not gather_inputs:
            selected_inputs = None
        elif isinstance(inputs, dict):
            selected_inputs = {}
            for key, val in inputs.items():
                if key in shared_cache_keys:
                    if isinstance(val, list) and len(val) > 1 and _shared_entries_differ(val):
                        # Calibration batches padded only to their own longest row: the
                        # entry of the batch the drawn samples came from fits them.
                        selected_inputs[key] = self._pick_shared(val, idx_list)
                    elif isinstance(val, list) and len(val) == 1:
                        selected_inputs[key] = val[0]
                    elif isinstance(val, list) and len(val) > 1:
                        idx = idx_list[0] if len(idx_list) == 1 else 0
                        selected_inputs[key] = val[idx] if idx < len(val) else val[0]
                    else:
                        selected_inputs[key] = val
                else:
                    if isinstance(val, list):
                        batch_vals = self._gather_same_device([val[i] for i in idx_list], self.device)
                        selected_inputs[key] = torch.cat(batch_vals, dim=batch_dim)
                    elif isinstance(val, torch.Tensor):
                        # relocate indices like the input_others branch below:
                        # under spread pool placement a sharded tensor key can
                        # live on a park device while indices stay on the
                        # sampler's CPU device
                        selected_inputs[key] = torch.index_select(val, batch_dim, indices.to(device=val.device))
                    else:
                        selected_inputs[key] = val
        else:
            if isinstance(inputs, list):
                batch_vals = self._gather_same_device([inputs[i] for i in idx_list], self.device)
                selected_inputs = torch.cat(batch_vals, dim=batch_dim)
            else:
                selected_inputs = torch.index_select(inputs, batch_dim, indices)

        selected_others = {"positional_inputs": input_others.get("positional_inputs")}

        def _take_rows(t, rows):
            """Rows of ``t`` on the batch dim. A broadcast (size-1) batch dim
            passes through unsliced, as does a tensor too short for ``rows``
            (with a warning). The range is checked on the host: on CUDA an
            out-of-range index_select is a device-side assert, not an exception."""
            rows = rows.cpu()  # host-side bounds check (no-op for host rows)
            size = t.shape[batch_dim] if t.dim() > batch_dim else 0
            if size == 1:
                return t
            if not len(rows) or int(rows.max()) >= size:
                logger.warning_once(
                    "kwarg row slicing fell back to the unsliced tensor (batch size %d, rows up to %d); "
                    "sub-batch draws may see the wrong batch's entry",
                    size,
                    int(rows.max()) if len(rows) else -1,
                )
                return t
            return t.index_select(batch_dim, rows.to(device=t.device))

        def _slice_shared_entry(entry, rows):
            """Within-batch row slice of one shared-cache entry (batch pick already done)."""
            if isinstance(entry, torch.Tensor):
                return _take_rows(entry, rows)
            if isinstance(entry, tuple) and entry and all(torch.is_tensor(t) for t in entry):
                return tuple(_take_rows(t, rows) for t in entry)
            return entry

        for key, val in input_others.items():
            if "positional_inputs" in key:
                continue
            if key in shared_cache_keys:
                if self.shared_cache_selector is not None and (
                    isinstance(val, dict) or (isinstance(val, list) and val and isinstance(val[0], dict))
                ):
                    selected_others[key] = self.shared_cache_selector(
                        val, idx_list, self._count_samples(inputs), batch_dim
                    )
                elif isinstance(val, list) and len(val) > 1 and _shared_entries_differ(val):
                    # Calibration batches padded only to their own longest row (see _pick_shared).
                    selected_others[key] = self._pick_shared(val, idx_list)
                elif isinstance(val, list) and len(val) == 1:
                    selected_others[key] = val[0]
                elif isinstance(val, list) and len(val) > 1 and inputs is not None and len(indices) >= 1:
                    # Two cached-list layouts exist: per-SAMPLE (len == pool size)
                    # and per-BATCH (len == pool / collection batch; entries are
                    # whole collection-batch tensors/tuples). The collection batch
                    # comes from the cache itself: a data-parallel rank tunes with
                    # its share of the batch, so its own batch_size is smaller.
                    _n = self._count_samples(inputs)
                    _per_entry = -(-_n // len(val)) if _n > len(val) else 1
                    if len(val) == _n and len(indices) > 1:
                        # per-sample list: pick the drawn samples' entries
                        _picks = [val[i] if i < len(val) else val[0] for i in idx_list]
                        if len(_picks) == 1:
                            selected_others[key] = _picks[0]
                        elif all(isinstance(pp, tuple) and pp and all(torch.is_tensor(t) for t in pp) for pp in _picks):
                            selected_others[key] = tuple(
                                _cat_device_safe([pp[slot] for pp in _picks], dim=batch_dim)
                                for slot in range(len(_picks[0]))
                            )
                        elif all(torch.is_tensor(pp) for pp in _picks):
                            selected_others[key] = _cat_device_safe(_picks, dim=batch_dim)
                        else:
                            selected_others[key] = val[0]
                    elif len(indices) < _per_entry:
                        # draw smaller than the collection batch (a rank's share):
                        # the owning batch's entry, sliced to the drawn rows
                        _b = idx_list[0] // _per_entry
                        _entry = val[_b] if 0 <= _b < len(val) else val[0]
                        _rows = torch.tensor([i % _per_entry for i in idx_list], dtype=torch.long)
                        selected_others[key] = _slice_shared_entry(_entry, _rows)
                    else:
                        idx = idx_list[0] if len(idx_list) == 1 else 0
                        selected_others[key] = val[idx] if idx < len(val) else val[0]
                elif isinstance(val, list) and len(val) > 1:
                    idx = idx_list[0] if len(idx_list) == 1 else 0
                    selected_others[key] = val[idx] if idx < len(val) else val[0]
                else:
                    selected_others[key] = val
            elif isinstance(val, list):
                batch_vals = self._gather_same_device([val[i] for i in idx_list], self.device)
                if len(batch_vals) == 1:
                    selected_others[key] = batch_vals[0]
                else:
                    selected_others[key] = _cat_device_safe(batch_vals, dim=batch_dim)
            elif isinstance(val, torch.Tensor):
                # ``batch_indices`` are created on CPU by the sampler.  XPU
                # (and other accelerator backends) require index tensors on
                # the same device as the indexed value.
                selected_others[key] = torch.index_select(val, batch_dim, indices.to(device=val.device))
            elif isinstance(val, tuple) and val and all(torch.is_tensor(t) for t in val):
                # tuple-of-tensors kwargs (transformers v5 passes rope as
                # ``position_embeddings=(cos, sin)`` with a per-sample batch
                # dim). Slice each element like the tensor branch; elements
                # that are shared across samples (e.g. broadcast [1, S, D]
                # tables) fail the select and pass through unsliced, preserving their
                # broadcast behavior. Without this, shard/batch forwards
                # smaller than the cached batch crash in apply_rotary_pos_emb
                # (hidden batch N vs cos batch full).
                _idx = torch.tensor(idx_list, dtype=torch.long)
                selected_others[key] = tuple(_take_rows(t, _idx) for t in val)
            elif isinstance(val, (str, bool, type(None))):
                selected_others[key] = val
            else:
                selected_others[key] = val
        return selected_inputs, selected_others
