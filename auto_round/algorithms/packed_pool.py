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
"""int8 calibration pools: per-sample hidden states at about half the host memory.

Enabled by ``AR_POOL_COMPRESS=int8``. The block runner's pipelined collection then writes each
block output into a :class:`PackedActivation`: int8 codes with one bf16 scale per group of
consecutive values of the last dimension (``AR_POOL_GROUP``, 32 by default) (``scale = absmax / 126.5`` rounded to bf16, codes
``round(x / scale)`` clamped to +-127), 1.06 bytes per value instead of 2. The quantization runs on
the GPU before the device-to-host copy and the dequantization on the GPU after the host-to-device
copy, so the copies also move half the bytes.

The pools are in host RAM. With ``AR_POOL_DIR=<directory>`` (``--pool_dir``) they are files in that directory
instead (mapped ``MAP_SHARED``, unlinked at once), but for the first ``AR_POOL_RAM_GB=<GB>`` (``--pool_ram_gb``, per
process) that stay in RAM: the page cache keeps what the machine has room for, and the
kernel writes the rest back to the drive each time a block rewrites the pools in place. Where the pools go is the
user's choice; nothing here reads the free memory.

A :class:`PackedActivation` looks like the bf16 tensor it stands for (shape, dtype, device):
``dst.copy_(packed)`` and ``packed.to(device)`` dequantize (on the destination device),
``packed.copy_(src)`` quantizes, ``record_stream`` reaches the storage, and any other op runs on
the dequantized values (a copy). The values change by the rounding: on Qwen3.5-4B hidden states
the relative error is 0.6-1.2 % (bf16 itself: 0.2-0.4 %).
"""

from __future__ import annotations

import errno
import os
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor

import torch
from torch.utils._pytree import tree_map

from auto_round.logger import logger

GROUP = 32  # default values per scale; AR_POOL_GROUP=8|16|32|64 picks another for new pools
_MARGIN = 126.5  # absmax / 126.5 rounded to bf16 is never below absmax / 127: no code clips
_ALIGN = 256


def pool_compression() -> str | None:
    """The pool format asked for by ``AR_POOL_COMPRESS`` (``"int8"`` or ``None``)."""
    value = os.environ.get("AR_POOL_COMPRESS", "").strip().lower()
    if value in ("", "0", "none", "bf16", "off", "false"):
        return None
    if value != "int8":
        raise ValueError(f"AR_POOL_COMPRESS={value!r}: only 'int8' is supported")
    return value


def pool_group() -> int:
    g = int(os.environ.get("AR_POOL_GROUP", GROUP))
    if g not in (8, 16, 32, 64, 128):
        raise ValueError(f"AR_POOL_GROUP={g}: one of 8, 16, 32, 64, 128")
    return g


class PoolFile:
    """An open pool file (already unlinked), read and written by offset next to its mapping."""

    def __init__(self, path: str, nbytes: int):
        self.fd = os.open(path, os.O_RDWR)
        try:
            os.posix_fallocate(self.fd, 0, nbytes)  # the drive's space now, not page by page
        except OSError as e:
            if e.errno == errno.ENOSPC:
                raise
            # a file system without it: the writes allocate

    def __del__(self, close=os.close):  # bound here: ``os`` may be gone when the interpreter exits
        if hasattr(self, "fd"):
            close(self.fd)

    def _all(self, call, host: torch.Tensor, offset: int) -> None:
        view, done = memoryview(host.numpy()), 0
        while done < len(view):
            n = call(self.fd, [view[done:]], offset + done)
            if n <= 0:
                raise OSError(f"pool file: {done} of {len(view)} bytes at {offset}")
            done += n

    def read(self, host: torch.Tensor, offset: int) -> None:
        self._all(os.preadv, host, offset)

    def write(self, host: torch.Tensor, offset: int) -> None:
        self._all(os.pwritev, host, offset)


class _RamShare:
    """Counts a chunk in host memory against ``AR_POOL_RAM_GB`` for as long as one of its slots is alive."""

    def __init__(self, placement: _Placement, nbytes: int):
        self.placement, self.nbytes = placement, nbytes
        placement.ram_live += nbytes

    def __del__(self):
        self.placement.ram_live -= self.nbytes


class _Placement:
    """Where this process's new int8 pool chunks go: host RAM, or with AR_POOL_DIR files there, after the first
    AR_POOL_RAM_GB that stay in (page-locked) host RAM; and how much went where."""

    def __init__(self):
        self.ram_bytes = 0
        self.file_bytes = 0
        self.ram_live = 0  # of AR_POOL_RAM_GB, in use now
        self.home = None  # what the slots of the last chunk hold on to: its PoolFile, its _RamShare or None

    def chunk(self, nbytes: int, pin: bool) -> torch.Tensor:
        directory = os.environ.get("AR_POOL_DIR")
        if not directory:
            self.ram_bytes += nbytes
            self.home = None
            return torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin)
        if self.ram_live + nbytes <= float(os.environ.get("AR_POOL_RAM_GB") or 0) * (1 << 30):
            self.ram_bytes += nbytes
            self.home = _RamShare(self, nbytes)
            return torch.empty(nbytes, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"pool-int8-{os.getpid()}-{uuid.uuid4().hex}.bin")
        chunk = torch.from_file(path, shared=True, size=nbytes, dtype=torch.uint8)
        try:
            self.home = PoolFile(path, nbytes)
        finally:
            os.unlink(path)
        self.file_bytes += nbytes
        return chunk

    def summary(self) -> str:
        return f"pools in RAM {self.ram_bytes / (1 << 30):.1f} GiB, in files {self.file_bytes / (1 << 30):.1f} GiB"

    def report(self) -> None:
        """Log where the pools are when that changed since the last report (with AR_POOL_DIR)."""
        if os.environ.get("AR_POOL_DIR"):
            text = self.summary()
            if text != getattr(self, "_reported", None):
                self._reported = text
                logger.info("int8 %s (this process)", text)


PLACEMENT = _Placement()


def packable(t: torch.Tensor) -> bool:
    return (
        torch.is_tensor(t)
        and not isinstance(t, PackedActivation)
        and t.dtype in (torch.bfloat16, torch.float16)
        and t.dim() >= 1
        and t.shape[-1] % pool_group() == 0
        and t.numel() >= 1 << 16
    )


class PackedActivation(torch.Tensor):
    """int8 codes + per-group bf16 scales standing for a bf16 (or fp16) tensor (see the module doc)."""

    codes: torch.Tensor
    scale: torch.Tensor

    @staticmethod
    def __new__(cls, codes: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype):
        return torch.Tensor._make_wrapper_subclass(
            cls, codes.shape, dtype=dtype, device=codes.device, requires_grad=False
        )

    def __init__(self, codes: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype):
        self.codes, self.scale = codes, scale
        self.store = None  # (PoolFile, offset, bytes) of a slot in a pool file
        self.home = None  # keeps the accounting of its chunk alive

    __torch_function__ = torch._C._disabled_torch_function_impl

    @property
    def group(self) -> int:
        return self.codes.shape[-1] // self.scale.shape[-1]

    def __repr__(self):
        return (
            f"PackedActivation(shape={tuple(self.shape)}, dtype={self.dtype}, device={self.device}, int8/g{self.group})"
        )

    @property
    def packed_nbytes(self) -> int:
        return self.codes.numel() * self.codes.element_size() + self.scale.numel() * self.scale.element_size()

    def dequantize(self, device=None, non_blocking: bool = False) -> torch.Tensor:
        codes, scale = self.codes, self.scale
        if device is not None and torch.device(device) != codes.device:
            codes = codes.to(device, non_blocking=non_blocking)
            scale = scale.to(device, non_blocking=non_blocking)
        x = codes.view(-1, self.group).to(torch.float32) * scale.view(-1, 1).to(torch.float32)
        return x.view(self.shape).to(self.dtype)

    def pack_(self, src: torch.Tensor, non_blocking: bool = False) -> PackedActivation:
        """Quantize ``src`` (any device; computed there) into this tensor's storage."""
        g = self.group
        x = src.detach().reshape(-1, g).to(torch.float32)
        s = (x.abs().amax(-1, keepdim=True) / _MARGIN).to(self.scale.dtype)
        s = torch.where(s > 0, s, torch.ones_like(s))
        q = torch.round(x / s.to(torch.float32)).clamp_(-127, 127).to(torch.int8)
        self.codes.view(-1, g).copy_(q, non_blocking=non_blocking)
        self.scale.view(-1, 1).copy_(s, non_blocking=non_blocking)
        return self

    @classmethod
    def empty_like_tensor(cls, t: torch.Tensor, device="cpu", pin_memory: bool = False) -> PackedActivation:
        codes = torch.empty(t.shape, dtype=torch.int8, device=device, pin_memory=pin_memory)
        scale = torch.empty(
            (*t.shape[:-1], t.shape[-1] // pool_group()), dtype=torch.bfloat16, device=device, pin_memory=pin_memory
        )
        return cls(codes, scale, t.dtype)

    @classmethod
    def from_tensor(cls, t: torch.Tensor, device="cpu") -> PackedActivation:
        return cls.empty_like_tensor(t, device=device).pack_(t)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        aten = torch.ops.aten
        if func is aten.copy_.default:
            dst, src = args[0], args[1]
            nb = bool(args[2]) if len(args) > 2 else bool(kwargs.get("non_blocking", False))
            if isinstance(dst, PackedActivation):
                if isinstance(src, PackedActivation):
                    dst.codes.copy_(src.codes, non_blocking=nb)
                    dst.scale.copy_(src.scale, non_blocking=nb)
                    return dst
                return dst.pack_(src, non_blocking=nb)
            dst.copy_(src.dequantize(dst.device, nb))
            return dst
        if func is aten._to_copy.default:
            src = args[0]
            device = kwargs.get("device") or src.device
            dtype = kwargs.get("dtype") or src.dtype
            out = src.dequantize(device, bool(kwargs.get("non_blocking", False)))
            return out if dtype == out.dtype else out.to(dtype)
        if func in (aten.detach.default, aten.alias.default):
            return args[0]
        if func is aten.record_stream.default:
            if args[0].codes.is_cuda:  # host storage: nothing for the caching allocator to track
                args[0].codes.record_stream(args[1])
                args[0].scale.record_stream(args[1])
            return None
        if func is aten.is_pinned.default:
            return args[0].codes.is_pinned()
        unwrap = lambda t: t.dequantize() if isinstance(t, PackedActivation) else t  # noqa: E731
        return func(*tree_map(unwrap, args), **tree_map(unwrap, kwargs))


SPLIT_CHUNK_BYTES = 1 << 28  # chunks of the captured pool
_SPLIT_ARENA = None


def pack_split(value, batch_dim: int = 0):
    """``value`` (a captured batch of hidden states, any device) as a list of per-sample host
    :class:`PackedActivation`, quantized where ``value`` is; ``None`` when it does not apply.
    With ``AR_POOL_DIR`` the batches share files there (see :class:`PackedArena`)."""
    if pool_compression() is None or not torch.is_tensor(value) or not packable(value) or value.dim() <= batch_dim:
        return None
    global _SPLIT_ARENA
    pieces = torch.split(value, 1, dim=batch_dim)
    if not os.environ.get("AR_POOL_DIR"):
        return [PackedActivation.from_tensor(piece, device="cpu") for piece in pieces]
    out = []
    for piece in pieces:
        if _SPLIT_ARENA is None or not _SPLIT_ARENA.fits(piece) or _SPLIT_ARENA.group != pool_group():
            # how many batches will come is not known here: chunks of a fixed size, shared by the batches
            _SPLIT_ARENA = PackedArena(piece, 1 << 62, pin=False, remaining_bytes=1 << 62)
            _SPLIT_ARENA.CHUNK_BYTES = SPLIT_CHUNK_BYTES
        out.append(_SPLIT_ARENA.take(piece.shape).pack_(piece))
    return out


class PackedArena:
    """Host storage for one int8 pool, carved out of 1 GiB chunks (like the bf16 arena).

    The chunks are page-locked (``pin``) host memory. With ``AR_POOL_DIR=<directory>`` every chunk is a file
    there, mapped ``MAP_SHARED`` and unlinked at once: the page cache keeps what the machine has room for and
    the kernel writes the pages to the drive (a pass over the pool goes through :class:`PoolFileIO`). The pools are rewritten in place every block."""

    CHUNK_BYTES = 1 << 30

    def __init__(self, like: torch.Tensor, n_slots: int, pin: bool = True, remaining_bytes: int | None = None):
        """``remaining_bytes``: the bytes of all the slots still to come when their shapes differ (calibration
        rows of different lengths, see :meth:`bytes_for`); ``None`` when all have the shape of ``like``."""
        self.pin = pin
        self.shape, self.dtype, self.group = tuple(like.shape), like.dtype, pool_group()
        self.remaining = n_slots
        self.remaining_bytes = remaining_bytes
        self.slot_bytes = self.bytes_for(self.shape)  # one sample of the shape of ``like``
        self.chunk, self.used = None, 0  # used: bytes of the current chunk
        self.home = None

    def bytes_for(self, shape) -> int:
        """Bytes one sample of ``shape`` takes (codes and scales, each aligned)."""
        return _slot_bytes(shape, self.group)

    def fits(self, t: torch.Tensor) -> bool:
        if t.dtype != self.dtype or self.remaining <= 0:
            return False
        return self.remaining_bytes is not None or tuple(t.shape) == self.shape

    def take(self, shape=None) -> PackedActivation:
        shape = self.shape if shape is None else tuple(shape)
        need = self.bytes_for(shape)
        if self.chunk is None or self.used + need > self.chunk.numel():
            # a 1 GiB chunk, or what the remaining slots need when that is less (whole slots per chunk;
            # with shapes that differ, a chunk's tail that the next slot does not fit stays unused)
            rest = self.remaining_bytes if self.remaining_bytes is not None else need * self.remaining
            self.chunk, self.used = PLACEMENT.chunk(max(need, min(self.CHUNK_BYTES, rest)), self.pin), 0
            self.home = PLACEMENT.home
        start = self.used
        out = _slot(self.chunk[start : start + need], shape, self.group, self.dtype)
        out.home = self.home
        if isinstance(self.home, PoolFile):
            out.store = (self.home, start, need)
        self.used += need
        self.remaining -= 1
        if self.remaining_bytes is not None:
            self.remaining_bytes -= need
        return out


def _slot_bytes(shape, group: int) -> int:
    numel = 1
    for d in shape:
        numel *= d
    return -(-numel // _ALIGN) * _ALIGN + -(-(numel // group * 2) // _ALIGN) * _ALIGN


def _slot(flat: torch.Tensor, shape, group: int, dtype: torch.dtype) -> PackedActivation:
    """The bytes of one slot (codes, then scales at the next multiple of ``_ALIGN``) as a :class:`PackedActivation`."""
    numel = 1
    for d in shape:
        numel *= d
    s0 = -(-numel // _ALIGN) * _ALIGN
    codes = flat[:numel].view(torch.int8).view(shape)
    scale = flat[s0 : s0 + numel // group * 2].view(torch.bfloat16).view(*shape[:-1], shape[-1] // group)
    return PackedActivation(codes, scale, dtype)


class PoolFileIO:
    """The file traffic of one pass over a pool in files, on threads.

    A copy between the device and a mapped file holds up the caller: page faults, reads from the drive, and writes
    that wait until the kernel has written older pages. Here threads move whole slots between the files and a few
    page-locked buffers, and the caller only starts the device copies, which are asynchronous. Slots in RAM pass
    through untouched. ``chunks``: the batches of slot indices in the order of the pass."""

    AHEAD, WRITES = 4, 6  # batches read ahead, and batches on their way to the files

    def __init__(self, pool: list, chunks: list) -> None:
        self.pool, self.chunks = pool, chunks
        self.nbytes = max(sum(_slot_bytes(pool[i].shape, pool[i].group) for i in idx) for idx in chunks)
        self.threads = ThreadPoolExecutor(self.AHEAD + self.WRITES, thread_name_prefix="pool-io")
        self.read_buffers = [None] * (self.AHEAD + 2)
        self.write_buffers = [None] * self.WRITES
        self.used_until = [None] * len(self.read_buffers)  # the event after which a read buffer is free
        self.writes = [None] * self.WRITES
        self.reads, self.submitted, self.written = {}, 0, 0

    @staticmethod
    def applies(pool: list) -> bool:
        """Pools whose slots are, or whose outputs may go, in files."""
        return bool(os.environ.get("AR_POOL_DIR") and pool) and all(isinstance(t, PackedActivation) for t in pool)

    def _buffer(self, buffers: list, k: int) -> torch.Tensor:
        if buffers[k] is None:
            buffers[k] = torch.empty(self.nbytes, dtype=torch.uint8, pin_memory=True)
        return buffers[k]

    def _slots(self, buffer: torch.Tensor, slots: list) -> list:
        """``(slot of the pool, its bytes in the buffer)``"""
        out, at = [], 0
        for slot in slots:
            out.append((slot, buffer[at : at + slot.store[2]]))
            at += slot.store[2]
        return out

    @staticmethod
    def _run(parts: list, write: bool, event=None) -> None:
        if event is not None:
            event.synchronize()
        for slot, host in parts:
            file, offset, _ = slot.store
            (file.write if write else file.read)(host, offset)

    def read(self, c: int) -> list:
        """Batch ``c`` (asked for in order) in page-locked memory; :meth:`release` it once it is on the device."""
        while self.submitted < min(len(self.chunks), c + self.AHEAD):
            k = self.submitted
            b = k % len(self.read_buffers)
            if self.used_until[b] is not None:
                self.used_until[b].synchronize()
            slots = [self.pool[i] for i in self.chunks[k] if self.pool[i].store]
            parts = self._slots(self._buffer(self.read_buffers, b), slots) if slots else []
            self.reads[k] = (self.threads.submit(self._run, parts, False), parts)
            self.submitted += 1
        future, parts = self.reads.pop(c)
        future.result()
        staged = {id(slot): _slot(host, slot.shape, slot.group, slot.dtype) for slot, host in parts}
        return [staged.get(id(self.pool[i]), self.pool[i]) for i in self.chunks[c]]

    def release(self, c: int, event) -> None:
        self.used_until[c % len(self.read_buffers)] = event

    def write(self, pieces: list, slots: list, stream) -> None:
        """Quantize the device tensors ``pieces`` on ``stream`` (the current one) and send them to ``slots``."""
        b = self.written % self.WRITES
        if self.writes[b] is not None:
            self.writes[b].result()
        self.written += 1
        parts = self._slots(self._buffer(self.write_buffers, b), slots)
        for piece, (slot, host) in zip(pieces, parts):
            _slot(host, slot.shape, slot.group, slot.dtype).pack_(piece, non_blocking=True)
        event = torch.cuda.Event()
        event.record(stream)
        self.writes[b] = self.threads.submit(self._run, parts, True, event)

    def close(self) -> None:
        """Wait for the writes; the first error of one is raised here."""
        self.threads.shutdown(wait=True)
        for future in self.writes:
            if future is not None:
                future.result()

