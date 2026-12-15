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
instead (mapped ``MAP_SHARED``, unlinked at once): the page cache keeps what the machine has room for, and the
kernel writes the rest back to the drive each time a block rewrites the pools in place. Where the pools go is the
user's choice; nothing here reads the free memory.

A :class:`PackedActivation` looks like the bf16 tensor it stands for (shape, dtype, device):
``dst.copy_(packed)`` and ``packed.to(device)`` dequantize (on the destination device),
``packed.copy_(src)`` quantizes, ``record_stream`` reaches the storage, and any other op runs on
the dequantized values (a copy). The values change by the rounding: on Qwen3.5-4B hidden states
the relative error is 0.6-1.2 % (bf16 itself: 0.2-0.4 %).
"""

from __future__ import annotations

import os
import uuid
import weakref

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


class _Placement:
    """Where this process's new int8 pool chunks go: host RAM, or files in AR_POOL_DIR when it is set; and how much
    went where."""

    def __init__(self):
        self.ram_bytes = 0
        self.file_bytes = 0

    def chunk(self, nbytes: int, pin: bool) -> torch.Tensor:
        directory = os.environ.get("AR_POOL_DIR")
        if not directory:
            self.ram_bytes += nbytes
            return torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin)
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"pool-int8-{os.getpid()}-{uuid.uuid4().hex}.bin")
        chunk = torch.from_file(path, shared=True, size=nbytes, dtype=torch.uint8)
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


def pack_split(value, batch_dim: int = 0):
    """``value`` (a captured batch of hidden states, any device) as a list of per-sample host
    :class:`PackedActivation`, quantized where ``value`` is; ``None`` when it does not apply.
    With ``AR_POOL_DIR`` the batch takes one chunk, a file there (see :class:`PackedArena`)."""
    if pool_compression() is None or not torch.is_tensor(value) or not packable(value) or value.dim() <= batch_dim:
        return None
    pieces = torch.split(value, 1, dim=batch_dim)
    if not os.environ.get("AR_POOL_DIR"):
        return [PackedActivation.from_tensor(piece, device="cpu") for piece in pieces]
    arena = PackedArena(pieces[0], len(pieces), pin=False)
    return [arena.take().pack_(piece) for piece in pieces]


class PackedArena:
    """Host storage for one int8 pool, carved out of 1 GiB chunks (like the bf16 arena).

    The chunks are page-locked (``pin``) host memory. With ``AR_POOL_DIR=<directory>`` every chunk is a file
    there, mapped ``MAP_SHARED`` and unlinked at once: the page cache keeps what the machine has room for and
    the kernel writes the pages to the drive (the copies to and from these pages are synchronous, so they
    overlap less with the compute). The pools are rewritten in place every block."""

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

    def bytes_for(self, shape) -> int:
        """Bytes one sample of ``shape`` takes (codes and scales, each aligned)."""
        numel = 1
        for d in shape:
            numel *= d
        return -(-numel // _ALIGN) * _ALIGN + -(-(numel // self.group * 2) // _ALIGN) * _ALIGN

    def fits(self, t: torch.Tensor) -> bool:
        if t.dtype != self.dtype or self.remaining <= 0:
            return False
        return self.remaining_bytes is not None or tuple(t.shape) == self.shape

    def take(self, shape=None) -> PackedActivation:
        shape = self.shape if shape is None else tuple(shape)
        numel = 1
        for d in shape:
            numel *= d
        code_bytes = -(-numel // _ALIGN) * _ALIGN
        need = self.bytes_for(shape)
        if self.chunk is None or self.used + need > self.chunk.numel():
            # a 1 GiB chunk, or what the remaining slots need when that is less (whole slots per chunk;
            # with shapes that differ, a chunk's tail that the next slot does not fit stays unused)
            rest = self.remaining_bytes if self.remaining_bytes is not None else need * self.remaining
            self.chunk, self.used = PLACEMENT.chunk(max(need, min(self.CHUNK_BYTES, rest)), self.pin), 0
        start = self.used
        codes = self.chunk[start : start + numel].view(torch.int8).view(shape)
        s0 = start + code_bytes
        g = self.group
        scale = self.chunk[s0 : s0 + numel // g * 2].view(torch.bfloat16).view(*shape[:-1], shape[-1] // g)
        self.used += need
        self.remaining -= 1
        if self.remaining_bytes is not None:
            self.remaining_bytes -= need
        return PackedActivation(codes, scale, self.dtype)
