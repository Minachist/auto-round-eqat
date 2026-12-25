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
"""Qwen4-MoE's PLE n-gram embedding, looked up row by row from memory-mapped files.

Qwen4-MoE keeps a large n-gram table in the PLE of one decoder layer (Qwen4-35B-A3B: 128 shards of [1,250,028, 128]
bf16, 38.15 GiB). A forward pass only needs the rows its token n-grams name, so :class:`NGramLookup` gathers them from
memory-mapped files instead of materialising the table:

* ``AR_QWEN4_NGRAM_TABLE=<dir>``: a flat copy, ``<dir>/ngram_table.bf16.bin`` ([rows, dim] bf16, the shards one after
  the other), e.g. on a fast drive (write it with ``python -m auto_round.modeling.qwen4_moe_ngram build <model> <dir>``);
* otherwise the shard tensors inside the model's own safetensors files, read in place.

The values are the checkpoint's bytes either way. The indices are sorted and split over ``AR_QWEN4_NGRAM_THREADS``
threads (default 32) reading MADV_RANDOM mappings, so many reads are in flight.
"""

from __future__ import annotations

import concurrent.futures
import glob
import hashlib
import json
import mmap
import os
import re
import struct
import tempfile

import numpy as np
import torch
from torch import nn

from auto_round.logger import logger

TABLE_NAME = "ngram_table.bf16.bin"
SHARD_RE = re.compile(r"(.+\.ngram_embedding)\.shard_(\d+)\.weight$")


def _safetensors_index(model_dir: str) -> dict[str, str]:
    """{tensor name: file} of a checkpoint directory."""
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx) as f:
            return {k: os.path.join(model_dir, v) for k, v in json.load(f)["weight_map"].items()}
    out = {}
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        for k in _header(path)[0]:
            if k != "__metadata__":
                out[k] = path
    return out


def _header(path: str) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def ngram_shards(model_dir: str) -> list[tuple[str, str]]:
    """[(file, tensor name)] of the n-gram table's shards, in shard order (empty when the model has none)."""
    found = {}
    for key, path in _safetensors_index(model_dir).items():
        m = SHARD_RE.match(key)
        if m:
            found[int(m.group(2))] = (path, key)
    if found and sorted(found) != list(range(len(found))):
        raise ValueError(f"{model_dir}: n-gram shards {sorted(found)[:4]}... are not 0..{len(found) - 1}")
    return [found[i] for i in range(len(found))]


def _shard_view(path: str, key: str) -> np.ndarray:
    """A read-only uint16 [rows, dim] view of one bf16 tensor inside a safetensors file (no copy)."""
    header, base = _header(path)
    info = header[key]
    if info["dtype"] != "BF16" or len(info["shape"]) != 2:
        raise ValueError(f"{path}:{key}: {info['dtype']} {info['shape']}, want a 2-D BF16 tensor")
    start, stop = info["data_offsets"]
    rows, dim = info["shape"]
    if stop - start != rows * dim * 2:
        raise ValueError(f"{path}:{key}: {stop - start} bytes for {info['shape']}")
    arr = np.memmap(path, dtype=np.uint16, mode="r", offset=base + start, shape=(rows, dim))
    if hasattr(arr, "_mmap") and arr._mmap is not None:
        arr._mmap.madvise(mmap.MADV_RANDOM)
    return arr


def _table_view(table_dir: str, dim: int) -> np.ndarray:
    """The flat copy as a read-only uint16 [rows, dim] array (MADV_RANDOM)."""
    path = os.path.join(table_dir, TABLE_NAME)
    size = os.path.getsize(path)
    if size % (dim * 2):
        raise ValueError(f"{path}: {size} bytes is not a whole number of rows of {dim}")
    fd = os.open(path, os.O_RDONLY)
    try:
        mm = mmap.mmap(fd, size, prot=mmap.PROT_READ)
    finally:
        os.close(fd)
    mm.madvise(mmap.MADV_RANDOM)
    return np.frombuffer(mm, dtype=np.uint16).reshape(size // (dim * 2), dim)


class NGramLookup(nn.Module):
    """Drop-in for the PLE's ``ngram_embedding`` (an ``nn.Embedding`` over the concatenated shards).

    The lookup runs on the host: ``weight`` is a 1-row CPU placeholder (the model reads its device), the rows come back
    as a CPU bf16 tensor. ``sinks`` ([T, ...] tensors or None) receive copies of the next results, one each, and
    :meth:`feed` replaces the next results by rows a cache keeps.

    ``keep_in``: a directory for a temporary file that keeps what was looked up (2 * dim bytes per index). Stage 1 looks
    the same calibration samples up in every pass, each time with a page read of its own per index; in the file a
    sample's rows are one piece. The file has no name and is gone with the process.
    """

    def __init__(self, model_dir: str, table_dir: str | None = None, threads: int | None = None, keep_in: str = ""):
        super().__init__()
        self.model_dir, self.table_dir = model_dir, table_dir
        shards = ngram_shards(model_dir)
        if not shards:
            raise ValueError(f"{model_dir}: no n-gram embedding shards")
        self._shards = shards
        shapes = [_header(p)[0][k]["shape"] for p, k in shards]
        self.dim = int(shapes[0][1])
        self.rows = int(sum(s[0] for s in shapes))
        self._bounds = np.concatenate([[0], np.cumsum([s[0] for s in shapes])]).astype(np.int64)
        self.threads = int(threads or os.environ.get("AR_QWEN4_NGRAM_THREADS", "32"))
        self.register_buffer("weight", torch.zeros(1, self.dim, dtype=torch.bfloat16), persistent=False)
        self.sinks = []
        self._feed, self._fed = None, 0
        self._segments = None
        self._pool = None
        self.keep_in = keep_in
        self._kept_file, self._kept, self._kept_bytes, self._keeps_more = None, {}, 0, True

    def __getstate__(self):  # deepcopy / pickle: the mappings, the pool and the file are reopened by whoever reads
        state = self.__dict__.copy()
        state.update(_segments=None, _pool=None, _kept_file=None, _kept={}, _kept_bytes=0)
        return state

    def _open(self):
        if self._segments is None:
            if self.table_dir:
                table = _table_view(self.table_dir, self.dim)
                if table.shape[0] != self.rows:
                    raise ValueError(f"{self.table_dir}: {table.shape[0]} rows, the model has {self.rows}")
                self._segments = [table]
                self._bounds = np.array([0, self.rows], dtype=np.int64)
            else:
                self._segments = [_shard_view(p, k) for p, k in self._shards]
            self._pool = concurrent.futures.ThreadPoolExecutor(self.threads)
        return self._segments

    def feed(self, rows: list | None) -> None:
        """The next lookups are those of ``rows``, in this order, over and over (a backward recomputes them): each entry
        holds a row's result, or None to look it up the first time and keep it. ``None`` ends it."""
        self._feed, self._fed = None if rows is None else list(rows), 0

    @torch.no_grad()
    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        shape = tuple(ngram_ids.shape)
        if self._feed is not None:
            k = self._fed % len(self._feed)
            self._fed += 1
            if self._feed[k] is None:
                feed, self._feed = self._feed, None
                try:
                    feed[k] = self.forward(ngram_ids)
                finally:
                    self._feed = feed
            return self._feed[k].reshape(*shape, self.dim)
        idx = ngram_ids.reshape(-1).to("cpu", torch.int64).numpy()
        if self.keep_in:  # each sample of a batch by itself: the next pass batches it with others
            parts = [self._kept_or_gathered(i) for i in np.split(idx, shape[0] if len(shape) > 2 else 1)]
            out = np.concatenate(parts) if len(parts) > 1 else parts[0]
        else:
            out = self._gather(idx)
        t = torch.from_numpy(out).view(torch.bfloat16)
        sink = self.sinks.pop(0) if self.sinks else None
        if sink is not None:
            sink.copy_(t.view(sink.shape))
        return t.reshape(*shape, self.dim)

    def _gather(self, idx: np.ndarray) -> np.ndarray:
        """The rows ``idx`` [n] of the table as uint16 [n, dim]."""
        segs = self._open()
        if idx.size and (idx.min() < 0 or idx.max() >= self.rows):
            raise IndexError(f"n-gram index out of range [{idx.min()}, {idx.max()}] (rows {self.rows})")
        order = np.argsort(idx, kind="stable")
        out = np.empty((idx.size, self.dim), dtype=np.uint16)
        bounds = self._bounds

        def gather(part):
            if len(segs) == 1:
                out[part] = segs[0][idx[part]]
                return
            ii = idx[part]
            seg = np.searchsorted(bounds, ii, side="right") - 1
            for s in np.unique(seg):
                m = seg == s
                out[part[m]] = segs[s][ii[m] - bounds[s]]

        list(self._pool.map(gather, np.array_split(order, self.threads)))
        return out

    def _kept_or_gathered(self, idx: np.ndarray) -> np.ndarray:
        """:meth:`_gather` that writes a new lookup to the temporary file and reads a known one from it."""
        key = hashlib.blake2b(idx.tobytes(), digest_size=16).digest()
        at = self._kept.get(key)
        if at is not None:
            out = np.empty((idx.size, self.dim), dtype=np.uint16)
            self._transfer(os.preadv, out, at)
            return out
        out = self._gather(idx)
        if self._keeps_more:
            try:
                if self._kept_file is None:
                    self._kept_file = tempfile.TemporaryFile(dir=self.keep_in, buffering=0)
                self._transfer(os.pwritev, out, self._kept_bytes)
                self._kept[key], self._kept_bytes = self._kept_bytes, self._kept_bytes + out.nbytes
            except OSError as error:  # no space left, a read-only directory
                self._keeps_more = False
                logger.warning(
                    "Qwen4-MoE: %s: %s. The PLE n-gram rows that are not in the temporary file yet are read from the "
                    "table in every pass, which takes much longer",
                    self.keep_in,
                    error,
                )
        return out

    def _transfer(self, call, rows: np.ndarray, at: int, piece: int = 1 << 19) -> None:
        """``os.preadv`` or ``os.pwritev`` between ``rows`` and the temporary file from byte ``at`` on, in pieces on the
        threads."""
        self._open()  # the threads
        view, file = memoryview(rows).cast("B"), self._kept_file.fileno()

        def move(start):
            stop = min(start + piece, len(view))
            while start < stop:
                moved = call(file, [view[start:stop]], at + start)
                if not moved:
                    raise OSError(f"the temporary file ends at byte {at + start}")
                start += moved

        list(self._pool.map(move, range(0, len(view), piece)))

    def extra_repr(self) -> str:
        return f"{self.rows}, {self.dim}, from={self.table_dir or self.model_dir}"


def table_dir_from_env() -> str | None:
    return os.environ.get("AR_QWEN4_NGRAM_TABLE") or None


def install(model: nn.Module, model_dir: str, keep: bool = False) -> int:
    """Replace every PLE ``ngram_embedding`` of model with an :class:`NGramLookup`; returns how many were replaced.

    ``keep``: what was looked up is kept in a temporary file next to the flat copy of the table."""
    table, replaced = table_dir_from_env(), 0
    for name, module in list(model.named_modules()):
        if name.endswith("ple_embedding") and getattr(module, "ngram_embedding", None) is not None:
            module.ngram_embedding = NGramLookup(model_dir, table, keep_in=(table or "") if keep else "")
            replaced += 1
    return replaced


def build(model_dir: str, out_dir: str) -> str:
    """Write the flat copy of model_dir's n-gram table to out_dir/ngram_table.bf16.bin (and check sampled rows)."""
    shards = ngram_shards(model_dir)
    if not shards:
        raise ValueError(f"{model_dir}: no n-gram embedding shards")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, TABLE_NAME)
    if os.path.exists(path):
        raise FileExistsError(path)
    tmp = path + ".partial"
    with open(tmp, "wb") as f:
        f.writelines(np.ascontiguousarray(_shard_view(p, k)).tobytes() for p, k in shards)
    os.replace(tmp, path)
    a, b = NGramLookup(model_dir), NGramLookup(model_dir, out_dir)
    rng = np.random.default_rng(0)
    probe = torch.from_numpy(rng.integers(0, a.rows, size=4096))
    if not torch.equal(a(probe), b(probe)):
        raise RuntimeError(f"{path}: rows differ from the checkpoint's")
    return path


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 4 or sys.argv[1] != "build":
        raise SystemExit("python -m auto_round.modeling.qwen4_moe_ngram build <model dir> <out dir>")
    print(build(sys.argv[2], sys.argv[3]))
