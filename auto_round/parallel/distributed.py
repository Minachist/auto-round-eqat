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

"""Data-parallel (DDP) execution support for AutoRound under ``torchrun``.

Overview
--------
Wrapping every block in ``torch.nn.parallel.DistributedDataParallel`` alone
splits no work: ``IndexSampler`` draws from the global :mod:`random` stream,
every rank is seeded identically by ``set_seed(seed)``, and every rank caches
the same calibration samples.  All ranks would evaluate **the same**
micro-batches, and the gradient all-reduce would average N identical tensors.

This module partitions the work instead:

* **Calibration** (:func:`calib_batch_owner`) – accepted calibration batches are
  dealt round-robin to the ranks, so rank *r* tokenizes, forwards and caches
  only ``nsamples / world_size`` samples.  The union over ranks is exactly the
  sample set a single-GPU run would have used.
* **Per-block reference forwards** – because each rank now holds only its own
  slice of the block-input cache, the two full-cache forward passes AutoRound
  runs per block (FP reference output, and the quantized output that seeds the
  next block) are automatically split across ranks with **zero** communication.
  These are ~25% of block time, so they matter.
* **Tuning loop** (:class:`ShardedIndexSampler`, :class:`GradientSynchronizer`)
  – each rank draws its share of every global batch out of its own shard, and
  the gradients are reduced once per optimizer step by a single coalesced,
  in-place, asynchronous all-reduce that is issued right after the last
  ``backward()`` and waited on right before ``optimizer.step()``, so it runs
  underneath the best-params snapshot rather than after it.

Equivalence with a single-GPU run
---------------------------------
Let ``B = batch_size * gradient_accumulate_steps`` be the global batch and ``W``
the world size.  AutoRound uses ``MSELoss(reduction="sum")`` whenever
``gradient_accumulate_steps != 1`` and ``reduction="mean"`` otherwise, and
accumulates the per-micro-batch gradients before a single optimizer step.

* ``sum`` – a sum over micro-batches does not depend on how the samples are
  grouped into micro-batches, so ``SUM``-reducing the per-rank gradients
  reproduces the single-GPU gradient exactly, up to floating-point summation
  order.
* ``mean`` – ``gradient_accumulate_steps == 1`` implies there is exactly one
  micro-batch of ``B`` samples, so a rank holding ``b_r`` of them scales its
  loss by ``b_r / B`` before ``backward()``; ``SUM``-reducing then yields the
  gradient of the mean over the full global batch.

:func:`loss_scale_for_shard` implements both cases.  On top of that, AutoRound
optimizes with SignSGD, which consumes only ``sign(grad)``: any world-size
uniform factor is irrelevant to the parameter update, so the scheme stays
correct even if the loss normalisation changes.

The reported loss is reduced the same way, so ``best_loss`` / ``best_iter`` /
the ``dynamic_max_gap`` early stop are computed from the *global* batch on every
rank.  All ranks therefore take identical optimizer steps, hold identical
parameters, and follow identical control flow — which is what keeps the
collectives from dead-locking and lets rank 0 export a model the other ranks
agree with.

Determinism
-----------
:class:`ShardedIndexSampler` owns a private :class:`random.Random` seeded from
``(seed, rank)`` instead of drawing from the global stream, so for a fixed
``world_size`` the *sampling sequence* is reproducible and does not depend on
how much unrelated code consumed the global RNG.  ``world_size == 1`` uses the
plain ``IndexSampler``, so a non-distributed run is unchanged.

That does **not** make the run bit-reproducible, and neither does single-GPU
execution.  SignSGD consumes only ``sign(grad)``, so a 1-ULP difference from a
non-deterministic CUDA kernel flips that coordinate's update and the trajectory
diverges from there.  Measured on Qwen3.5-4B: two single-GPU runs of identical
code, config and seed disagree on ~49% of the exported int8 codes, with the
first divergence traced to the backward pass of the first full-attention block
(flash / mem-efficient SDPA backward accumulates dq with atomics;
``torch.use_deterministic_algorithms`` neither detects nor replaces it).  So
"does the data-parallel result match the single-GPU result bit for bit" is not a
meaningful test of data parallelism — the run-to-run spread of a single-GPU
run is the floor to compare against.

Usage
-----
::

    torchrun --nproc_per_node=2 your_quantize_script.py

``init_distributed()`` is called from ``BaseOrchestrator.__init__``; it is a
no-op unless torchrun-style environment variables are present.

Environment variables:

``AR_DDP_DISABLE``
    ``1`` forces the single-process path even under ``torchrun``.
``AR_DDP_OMP_THREADS``
    Intra-op thread count per rank.  ``0`` keeps whatever the launcher set;
    unset lets :func:`_fix_torchrun_thread_default` undo ``torchrun``'s
    ``OMP_NUM_THREADS=1`` default, which otherwise starves the host-side
    activation copies.
``AR_DDP_BUCKET_MB``
    Bucket size (MiB, default 128) for the staged fallback reduction used when
    gradients are not all on the rank's comm device.
"""

from __future__ import annotations

import datetime
import os
import random
from collections.abc import Sequence
from typing import Optional

import torch

from auto_round.logger import logger

__all__ = [
    "NOOP_GRADIENT_SYNC",
    "GradientSynchronizer",
    "NoopGradientSynchronizer",
    "ShardedIndexSampler",
    "all_reduce_values",
    "barrier",
    "calib_batch_owner",
    "dp_rank",
    "dp_world_size",
    "ensure_export_group",
    "export_barrier",
    "get_local_rank",
    "get_rank",
    "get_world_size",
    "global_sample_count",
    "init_distributed",
    "is_data_parallel",
    "is_distributed",
    "is_main_process",
    "loss_scale_for_shard",
    "make_index_sampler",
    "set_data_parallel_seed",
    "setup_ddp_if_needed_",
    "split_global_batch",
]


_DDP_DISABLE_ENV = "AR_DDP_DISABLE"
_DDP_BUCKET_MB_ENV = "AR_DDP_BUCKET_MB"

_bootstrap_done = False
_data_parallel_seed = 42

#: How long the other ranks wait while rank 0 alone writes the export (the shards, the tensors copied from the original
#: model and --ct_finalize). A barrier of the default process group gives up after its timeout (NCCL: 10 minutes), and
#: torchrun then stops rank 0 in the middle of its writes. If rank 0 fails, torchrun stops the waiting ranks.
EXPORT_WAIT_TIMEOUT = datetime.timedelta(hours=24)
_export_group = None
_export_group_world = None  # the default group that _export_group was made with


def set_data_parallel_seed(seed: int) -> None:
    """Record the run's seed for :class:`ShardedIndexSampler`.

    ``seed`` lives on the orchestrator and is not reachable from the quantizer,
    so ``BaseOrchestrator.__init__`` hands it over here right after
    ``set_seed()``.
    """
    global _data_parallel_seed
    _data_parallel_seed = int(seed)


def get_data_parallel_seed() -> int:
    return _data_parallel_seed


def _dist():
    import torch.distributed as dist

    return dist


# ---------------------------------------------------------------------------
# Bootstrap / introspection
# ---------------------------------------------------------------------------


def init_distributed() -> bool:
    """Initialise the process group from torchrun environment variables.

    Idempotent and safe to call unconditionally: returns ``False`` immediately
    when the launcher did not set ``WORLD_SIZE`` (or when it is 1), when
    ``AR_DDP_DISABLE`` is set, or when a process group already exists.

    Returns:
        ``True`` when this process participates in a world of size > 1.
    """
    global _bootstrap_done

    dist = _dist()
    if dist.is_available() and dist.is_initialized():
        _bootstrap_done = True
        return dist.get_world_size() > 1

    if _bootstrap_done:
        return False
    _bootstrap_done = True

    if os.environ.get(_DDP_DISABLE_ENV, "").lower() in ("1", "true", "yes"):
        return False

    try:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
    except ValueError:
        world_size = 1
    if world_size <= 1:
        return False

    if not dist.is_available():
        logger.warning("WORLD_SIZE=%d but torch.distributed is unavailable; running single-process.", world_size)
        return False

    local_rank = get_local_rank()
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if backend == "nccl":
        torch.cuda.set_device(local_rank)

    init_kwargs = {}
    if backend == "nccl":
        # Pin the device on the process group so collectives never fall back to
        # guessing it from the current context (and so barrier() stops warning).
        init_kwargs["device_id"] = torch.device("cuda", local_rank)
    dist.init_process_group(backend=backend, **init_kwargs)
    _make_export_group()

    logger.info(
        "AutoRound data parallel enabled: rank %d/%d, local_rank %d, backend %s",
        dist.get_rank(),
        dist.get_world_size(),
        local_rank,
        backend,
    )
    _fix_torchrun_thread_default(dist.get_world_size())
    return True


def _fix_torchrun_thread_default(world_size: int) -> None:
    """Undo ``torchrun``'s ``OMP_NUM_THREADS=1`` default for the tuning loop.

    ``torchrun`` sets ``OMP_NUM_THREADS=1`` in every child unless the user set it,
    to stop N processes from each spawning a full thread pool.  That default is
    badly wrong here: with ``low_gpu_mem_usage`` the activation cache lives in
    host memory, so every micro-batch concatenates and uploads tens of MB from the
    CPU, and the best-params snapshot copies the whole tuned parameter set back
    down.  Measured on Qwen3.5-4B, leaving it at 1 cost ~12% of end-to-end time
    versus giving each rank an even share of the cores.

    Set ``AR_DDP_OMP_THREADS`` to pick the value yourself, or to ``0`` to leave
    whatever the launcher chose alone.
    """
    override = os.environ.get("AR_DDP_OMP_THREADS")
    if override is not None:
        try:
            requested = int(override)
        except ValueError:
            logger.warning("AR_DDP_OMP_THREADS=%r is not an integer; ignoring.", override)
            return
        if requested <= 0:
            return
        torch.set_num_threads(requested)
        logger.info("torch intra-op threads set to %d (AR_DDP_OMP_THREADS)", requested)
        return

    # Only step in on the launcher's default; respect a deliberate choice.
    if os.environ.get("OMP_NUM_THREADS") != "1" or torch.get_num_threads() != 1:
        return
    cpu_count = os.cpu_count() or world_size
    share = max(1, cpu_count // max(1, world_size))
    if share <= 1:
        return
    torch.set_num_threads(share)
    logger.info(
        "torch intra-op threads 1 -> %d (torchrun defaults OMP_NUM_THREADS=1, which "
        "starves the host-side activation copies; set AR_DDP_OMP_THREADS=0 to keep the default)",
        share,
    )


def is_distributed() -> bool:
    """``True`` when a process group with more than one rank is active."""
    dist = _dist()
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


# Callers (TP evaluation, setup paths) call ``is_distributed.cache_clear()``, as
# for a ``functools.cache`` function; this one is not cached, so that is a no-op.
is_distributed.cache_clear = lambda: None  # type: ignore[attr-defined]


def is_data_parallel() -> bool:
    """``True`` when this process group is the torchrun data parallel of this module.

    A tensor-parallel run (``tp_size > 1``) also runs under torchrun, but there the
    ranks hold weight shards of one model and must see the same samples, so none of
    the data partitioning here may apply.
    """
    if not is_distributed():
        return False
    from auto_round.utils.device_manager import device_manager

    return not device_manager.is_tensor_parallel


def get_rank() -> int:
    return _dist().get_rank() if is_distributed() else 0


def get_world_size() -> int:
    return _dist().get_world_size() if is_distributed() else 1


def dp_rank() -> int:
    """This process's rank in the data parallel run (0 outside one)."""
    return get_rank() if is_data_parallel() else 0


def dp_world_size() -> int:
    """Number of data parallel ranks (1 outside a data parallel run, also under TP)."""
    return get_world_size() if is_data_parallel() else 1


def get_local_rank() -> int:
    """Local rank as reported by the launcher (0 when not launched by one)."""
    for key in ("LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK", "MV2_COMM_WORLD_LOCAL_RANK"):
        value = os.environ.get(key)
        if value is not None:
            try:
                return int(value)
            except ValueError:
                pass
    return 0


def is_main_process() -> bool:
    """``True`` on rank 0, and always ``True`` outside distributed runs.

    Everything that touches the filesystem — shard writes, ``save_quantized``,
    tokenizer/config dumps — must be guarded by this.
    """
    return get_rank() == 0


def barrier() -> None:
    if is_distributed():
        _dist().barrier()


def _make_export_group() -> None:
    """Create the group of :func:`export_barrier` (every rank calls this, right after the default group)."""
    global _export_group, _export_group_world
    _export_group = _dist().new_group(backend="gloo", timeout=EXPORT_WAIT_TIMEOUT)
    _export_group_world = _dist().group.WORLD


def _live_export_group():
    """The export group if it was made with the current default group, else ``None`` (after
    ``destroy_process_group`` a new default group needs a new export group)."""
    if _export_group is not None and _export_group_world is _dist().group.WORLD:
        return _export_group
    return None


def ensure_export_group():
    """The gloo group of :func:`export_barrier`, made now if the current process group has none (a process group
    that :func:`init_distributed` did not create: native tensor parallel's, E2E-QP's, or one that existed before).

    Making the group is collective: every rank must call this at the same point. Returns ``None`` when no process
    group with more than one rank is active.
    """
    if not is_distributed():
        return None
    if _live_export_group() is None:
        _make_export_group()
    return _export_group


def export_barrier() -> None:
    """A barrier for ranks that wait while rank 0 writes the export: on a gloo group with the timeout
    :data:`EXPORT_WAIT_TIMEOUT`. Without such a group (see :func:`ensure_export_group`), the default group's
    barrier is used."""
    if not is_distributed():
        return
    group = _live_export_group()
    if group is None:
        _dist().barrier()
    else:
        _dist().barrier(group=group)


# ---------------------------------------------------------------------------
# Work partitioning
# ---------------------------------------------------------------------------


def split_global_batch(global_batch_size: int, world_size: int | None = None) -> list[int]:
    """Split ``global_batch_size`` samples over the ranks as evenly as possible.

    The first ``global_batch_size % world_size`` ranks take one extra sample, so
    the per-rank counts differ by at most one and always sum to
    ``global_batch_size``.
    """
    if world_size is None:
        world_size = dp_world_size()
    base, extra = divmod(global_batch_size, world_size)
    return [base + (1 if r < extra else 0) for r in range(world_size)]


def calib_batch_owner(accepted_batch_index: int, world_size: int | None = None) -> int:
    """Rank that owns the *n*-th accepted calibration batch.

    Round-robin over batches (not samples) so that a batch is never split, and
    so that the decision only depends on a counter every rank increments
    identically.
    """
    if world_size is None:
        world_size = dp_world_size()
    return accepted_batch_index % world_size


def loss_scale_for_shard(local_batch_size: int, global_batch_size: int, mse_reduction: str) -> float:
    """Factor a rank must apply to its loss before ``backward()``.

    See the module docstring: ``sum`` reduction is grouping-invariant and needs
    no scaling, ``mean`` reduction needs the share of the global batch this rank
    is responsible for.
    """
    if mse_reduction == "sum":
        return 1.0
    if global_batch_size <= 0:
        return 1.0
    return float(local_batch_size) / float(global_batch_size)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


class ShardedIndexSampler:
    """Cyclic shuffled sampler over one rank's slice of the calibration set.

    Mirrors the semantics of :class:`auto_round.compressors.utils.IndexSampler`
    — shuffle, walk in fixed-size batches, reshuffle and restart when fewer than
    ``batch_size`` indices remain — but over the ``nsamples`` this rank actually
    holds, and yielding ``batch_size`` = this rank's share of the global batch.

    Because the shards partition the calibration set, the union of the ranks'
    batches at step *t* is a global batch of the original size, drawn without
    replacement within an epoch just like the single-GPU sampler.

    Unlike :class:`IndexSampler` this uses a private RNG (seeded from ``seed`` and ``rank``)
    rather than the global :mod:`random` stream, so the sequence is reproducible
    regardless of what else consumed randomness first.
    """

    def __init__(self, nsamples: int, batch_size: int, seed: int = 42, rank: int | None = None) -> None:
        if batch_size <= 0 or batch_size > nsamples:
            raise ValueError(
                f"batch_size must be > 0 and <= nsamples (got batch_size={batch_size}, nsamples={nsamples}). "
                "With data parallel this usually means the per-rank shard is too small: "
                "raise `nsamples` or lower `batch_size * gradient_accumulate_steps`."
            )
        if rank is None:
            rank = get_rank()
        self.nsamples = nsamples
        self.batch_size = batch_size
        self.index = 0
        self._rng = random.Random((int(seed) << 16) ^ (int(rank) + 0x9E37))
        self.indices = list(range(nsamples))
        self._rng.shuffle(self.indices)

    def next_batch(self) -> list[int]:
        if self.index + self.batch_size > self.nsamples:
            self._rng.shuffle(self.indices)
            self.index = 0
        batch = self.indices[self.index : self.index + self.batch_size]
        self.index += self.batch_size
        return batch


def make_length_grouped_sampler(lengths: Sequence[int], global_batch_size: int, batch_size: int):
    """Sampler for cached samples of different lengths: every forward chunk of
    ``batch_size`` samples is drawn from one length (single process only)."""
    from auto_round.compressors.utils import LengthGroupedIndexSampler

    if is_data_parallel():
        raise NotImplementedError("calibration samples of different lengths are not supported under data parallel")
    return LengthGroupedIndexSampler(list(lengths), global_batch_size, batch_size)


def make_rank_index_sampler(
    nsamples: int,
    global_batch_size: int,
    seed: int | None = None,
    lengths: Sequence[int] | None = None,
    batch_size: int | None = None,
):
    """Return ``(sampler, local_batch_size)`` for the current rank.

    Outside a distributed run this is :class:`IndexSampler` with the full global
    batch size, so a single-process run samples exactly as without data
    parallelism.  When the cached samples differ in length (``lengths``),
    it is :class:`LengthGroupedIndexSampler`, which keeps every forward chunk of
    ``batch_size`` samples at one length.
    """
    from auto_round.compressors.utils import IndexSampler, LengthGroupedIndexSampler

    if lengths is not None and len(set(lengths)) > 1:
        return make_length_grouped_sampler(lengths, global_batch_size, batch_size), global_batch_size
    if not is_data_parallel():
        return IndexSampler(nsamples, global_batch_size), global_batch_size

    local_batch_size = split_global_batch(global_batch_size)[dp_rank()]
    if seed is None:
        seed = get_data_parallel_seed()
    return ShardedIndexSampler(nsamples, local_batch_size, seed=seed), local_batch_size


def global_sample_count(local_nsamples: int, device=None) -> int:
    """Total number of calibration samples held across all ranks."""
    if not is_data_parallel():
        return local_nsamples
    return round(all_reduce_values([float(local_nsamples)], device)[0])


# ---------------------------------------------------------------------------
# Collectives
# ---------------------------------------------------------------------------


def all_reduce_values(values: Sequence[float], device=None) -> list[float]:
    """SUM-reduce a short list of python scalars across ranks.

    Used for the loss and the loss normaliser so that every rank sees the same
    global-batch statistics (and therefore makes the same ``best_loss`` /
    early-stop decisions).
    """
    if not is_distributed() or not values:
        return list(values)
    dist = _dist()
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    tensor = torch.tensor(list(values), dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.tolist()


class GradientSynchronizer:
    """SUM-reduce the tuned parameters' gradients across ranks, once per step.

    Compared to wrapping the block in ``DistributedDataParallel`` this:

    * needs no ``find_unused_parameters`` graph traversal on every backward,
    * leaves the module tree untouched (no ``module.`` prefix leaking into
      ``collect_best_params`` / ``unwrapper_block``),
    * works unchanged when a rank spreads one block over several GPUs, where a
      DDP wrapper is not applicable at all, and
    * can be issued early and waited on late (see :meth:`start`).

    Two paths:

    ``coalesced`` (normal case, all gradients live on the comm device)
        the gradients are reduced **in place** inside a
        ``_coalescing_manager``, so the collectives go out as one grouped NCCL
        operation and **no staging memory is allocated at all**.  This is what
        allows the collective to be left in flight.

    ``staged`` (gradients spread over several devices, or non-contiguous)
        gradients are packed into a flat buffer on the comm device, reduced, and
        scattered back.  Bucketing bounds the extra device memory to
        ``AR_DDP_BUCKET_MB`` (128 MiB by default); at that size NCCL is already
        at peak bandwidth, so nothing is lost against one giant buffer.  This
        path is synchronous.

    The parameter list must be built in the same order on every rank — it is,
    because it comes from ``block.named_modules()`` over structurally identical
    replicas.
    """

    def __init__(self, params, device, bucket_bytes: int | None = None) -> None:
        # De-duplicate by identity: the callers build these lists by walking
        # ``params`` dicts and one of them (``quantize_layer_outside_block``)
        # appends the same tensor once per key.  Reducing a tensor twice would
        # double its gradient -- harmless for SignSGD, which only reads the sign,
        # but wrong for anything else, so filter it out here.
        seen: set[int] = set()
        deduped = []
        for param in params:
            if param is None or not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            deduped.append(param)
        self._params = deduped
        self._device = torch.device(device) if not isinstance(device, torch.device) else device
        if bucket_bytes is None:
            try:
                bucket_bytes = int(float(os.environ.get(_DDP_BUCKET_MB_ENV, "128")) * 1024 * 1024)
            except ValueError:
                bucket_bytes = 128 * 1024 * 1024
        self._bucket_numel = max(1, bucket_bytes // 4)
        self._buckets = self._build_buckets()
        self._buffer: torch.Tensor | None = None
        self._pending = None

    def _build_buckets(self) -> list[tuple[list[torch.nn.Parameter], int]]:
        buckets: list[tuple[list[torch.nn.Parameter], int]] = []
        current: list[torch.nn.Parameter] = []
        current_numel = 0
        for param in self._params:
            numel = param.numel()
            if current and current_numel + numel > self._bucket_numel:
                buckets.append((current, current_numel))
                current, current_numel = [], 0
            current.append(param)
            current_numel += numel
        if current:
            buckets.append((current, current_numel))
        return buckets

    def __call__(self) -> None:
        self.start()
        self.wait()

    def start(self) -> None:
        """Issue the reduction and return without waiting for it.

        Nothing between the last ``backward()`` and ``optimizer.step()`` reads
        the gradients: AutoRound reduces the loss, compares it against
        ``best_loss`` and, on an improvement, snapshots the whole tuned
        parameter set to the cache device.  That snapshot is a host copy of every
        rounding value in the block and is the single most expensive non-compute
        step in the loop, so issuing the collective first lets NCCL run
        underneath it instead of after it.

        :meth:`wait` must be called before the gradients are read.
        """
        if not self._params or not is_distributed():
            return

        dist = _dist()
        if self._can_coalesce():
            for param in self._params:
                if param.grad is None:
                    # A parameter that saw no gradient on this rank still has to
                    # take part: another rank may have one, and every rank must
                    # end up with the same reduced value.
                    param.grad = torch.zeros_like(param)
            # `_coalescing_manager` is a @contextmanager: the *yielded* value is
            # the handle carrying `.wait()`, not the context manager itself.
            ctx = dist._coalescing_manager(device=self._device, async_ops=True)
            handle = ctx.__enter__()
            try:
                for param in self._params:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            finally:
                ctx.__exit__(None, None, None)
            self._pending = handle
        else:
            self._staged_all_reduce()

    def wait(self) -> None:
        """Block until a reduction issued by :meth:`start` has landed."""
        if self._pending is not None:
            self._pending.wait()
            self._pending = None

    def _can_coalesce(self) -> bool:
        """In-place coalesced reduction needs every gradient on the comm device."""
        for param in self._params:
            grad = param.grad
            if grad is None:
                continue
            if grad.device != self._device or not grad.is_contiguous():
                return False
        return True

    def _staged_all_reduce(self) -> None:
        dist = _dist()
        largest = max(numel for _, numel in self._buckets)
        if self._buffer is None or self._buffer.numel() < largest:
            self._buffer = torch.empty(largest, dtype=torch.float32, device=self._device)

        for params, total_numel in self._buckets:
            flat = self._buffer[:total_numel]
            offset = 0
            for param in params:
                numel = param.numel()
                if param.grad is None:
                    flat[offset : offset + numel].zero_()
                else:
                    flat[offset : offset + numel].copy_(param.grad.reshape(-1))
                offset += numel

            dist.all_reduce(flat, op=dist.ReduceOp.SUM)

            offset = 0
            for param in params:
                numel = param.numel()
                if param.grad is None:
                    param.grad = torch.zeros_like(param)
                param.grad.copy_(flat[offset : offset + numel].view_as(param.grad))
                offset += numel


class NoopGradientSynchronizer:
    """Stand-in used when the run is not data parallel; every method is a no-op."""

    def __call__(self) -> None:
        pass

    def start(self) -> None:
        pass

    def wait(self) -> None:
        pass


#: Shared instance — the non-distributed path allocates nothing.
NOOP_GRADIENT_SYNC = NoopGradientSynchronizer()


# ---------------------------------------------------------------------------
# Backward-compatible entry point
# ---------------------------------------------------------------------------


def _as_comm_device(device) -> torch.device:
    """``torch.device`` for a device_list entry: an index (``0``, ``"0"``) or a name (``"cuda:0"``)."""
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str) and not device.strip().isdigit():
        return torch.device(device)
    return torch.device("cuda", int(device)) if torch.cuda.is_available() else torch.device("cpu")


def setup_ddp_if_needed_(ar, block: torch.nn.Module, device_list: list[int]):
    """Return ``(block, sync_fn)`` for the tuning loop.

    The block is not wrapped: ``sync_fn`` is a :class:`GradientSynchronizer` over the
    block's tuned parameters (see that class for why this beats a DDP wrapper
    here).  ``sync_fn()`` must be called after gradient accumulation and before
    ``optimizer.step()``.
    """
    from auto_round.parallel.dp.spmd import current_rank

    rank = current_rank()
    if rank is not None:
        # in-process thread ranks (--data_parallel): each rank tunes
        # its own replica; the hook averages gradients across the ranks
        return block, lambda: rank.sync_gradients(block)
    if not is_data_parallel():
        return block, NOOP_GRADIENT_SYNC

    if device_list:
        comm_device = _as_comm_device(device_list[0])
    elif torch.cuda.is_available():
        comm_device = torch.device("cuda", torch.cuda.current_device())
    else:
        comm_device = torch.device("cpu")

    params = []
    for _, module in block.named_modules():
        if hasattr(module, "orig_layer") and hasattr(module, "params"):
            for key in module.params.keys():
                params.append(module.params[key])
    return block, GradientSynchronizer(params, comm_device)


# ---------------------------------------------------------------------------
# Helpers shared with the in-process (``--data_parallel``) path and other
# callers.
# ---------------------------------------------------------------------------


def _noop_sync():
    pass


def make_index_sampler(nsamples: int, batch_size: int):
    """The tuning loop's sample sampler (``ParallelExecution.index_sampler``).

    An in-process thread rank (``--data_parallel``) draws from its own contiguous
    shard of the calibration pool. A torchrun data parallel rank draws its share of
    every global batch of ``batch_size`` from the shard it holds
    (:func:`make_rank_index_sampler`). Otherwise all ``nsamples`` are drawn from.
    """
    from auto_round.parallel.dp.spmd import current_rank

    rank = current_rank()
    if rank is not None:
        return rank.index_sampler(nsamples, batch_size)
    return make_rank_index_sampler(nsamples, batch_size)[0]


def all_reduce_loss(loss: float, weight: float = 1.0) -> float:
    """Global iteration loss across ranks; identity when not data-parallel.

    ``loss`` is the rank's normalized loss and ``weight`` its normalizer
    (element or valid-token count), so the result is the weighted mean
    sum(loss * weight) / sum(weight) -- the serial value over the union of
    the ranks' samples. Every rank must take the same best-iteration and
    early-stop decisions (it holds the same parameters after each synced
    step), so the decisions use the global loss.
    """
    from auto_round.parallel.dp.spmd import current_rank

    rank = current_rank()
    if rank is not None:
        return rank.all_reduce_weighted_mean(loss, weight)
    return loss


def _move_block_to_device(module: torch.nn.Module, device):
    """Move *module* to *device*."""
    module.to(device)


def _all_reduce_model_grads(module: torch.nn.Module):
    """All-reduce (AVG) gradients of all parameters in *module* across ranks."""
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return

    comm_device = torch.cuda.current_device() if torch.cuda.is_available() else None
    if comm_device is not None:
        comm_device = torch.device("cuda", comm_device)
    for param in module.parameters():
        if param.grad is not None:
            grad = param.grad
            if comm_device is not None and grad.is_cuda and grad.device != comm_device:
                synced = grad.to(comm_device)
                dist.all_reduce(synced, op=dist.ReduceOp.AVG)
                grad.copy_(synced.to(grad.device))
            else:
                dist.all_reduce(grad, op=dist.ReduceOp.AVG)
