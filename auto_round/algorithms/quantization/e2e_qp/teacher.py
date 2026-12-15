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
"""The teacher side of the dense E2E-QP trainer: the BF16 teacher online on the GPU, streamed from /dev/shm, or its last
hidden states in an int8 cache on disk (TeacherCache), and the norm fusion both sides use.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import torch


class StreamedStates:
    """h[i] / batch(indices): last hidden states from a StreamingTeacher (one pass per batch).

    calib is the [N, L] tensor. With lens (chat rows, right-padded) a pass is cut at the longest real length of its
    rows: the model is causal, so the states of a row before its padding are the row's own (the caller reads only those).
    """

    def __init__(self, teacher, calib: torch.Tensor, lens=None):
        self.teacher, self.calib, self.lens = teacher, calib, lens

    def __getitem__(self, i: int) -> torch.Tensor:
        x = self.calib[i : i + 1]
        if self.lens is not None:
            x = x[:, : int(self.lens[i])]
        return self.teacher(x)[0]

    def batch(self, indices) -> torch.Tensor:
        if not len(indices):
            return []
        x = self.calib[list(indices)]
        if self.lens is not None:
            x = x[:, : max(int(self.lens[i]) for i in indices)]
        return self.teacher(x)

    def __len__(self) -> int:
        return self.calib.shape[0]


class TeacherCache:
    """The teacher's last hidden states of every row of a calibration file, int8 with a bf16 scale per 32 values (the
    format of the int8 calibration pools, auto_round.algorithms.packed_pool), in files under directory.

    Filled once (the rows a run needs and the cache lacks are computed first, by the teacher the run names, which is
    then released), and shared by every stage-2 run on the same calibration file and model: the states depend on neither
    stage 1 nor the bit width. Rows are files mapped MAP_SHARED (page cache). The dequantized states differ from the bf16
    ones by the int8 rounding (Qwen3.5-4B: KL(p_bf16 || p_int8) 2e-4 nats per token through the BF16 head).
    """

    FORMAT = "int8g32"
    #: what a run trains with the cache: its rows split by length over the ranks (dense trainer)
    supports_balanced_split = True

    def __init__(self, directory, calib_path, seqlen, hidden, model, create, barrier, rows_in_use, device="cuda:0"):
        GROUP = 32  # the cache format is fixed (int8g32), whatever AR_POOL_GROUP says

        self.device = device
        rows = int(np.load(calib_path, mmap_mode="r").shape[0])
        self.meta = {
            "format": self.FORMAT,
            "calib": os.path.abspath(calib_path),
            "calib_bytes": os.path.getsize(calib_path),
            "rows": rows,
            "seqlen": int(seqlen),
            "hidden": int(hidden),
            "model": os.path.abspath(model),
        }
        sizes = {"codes": rows * seqlen * hidden, "scale": rows * seqlen * (hidden // GROUP) * 2, "done": rows}
        meta_path = os.path.join(directory, "meta.json")
        if create:
            os.makedirs(directory, exist_ok=True)
            if not os.path.exists(meta_path):
                for name, size in sizes.items():
                    with open(os.path.join(directory, f"{name}.bin"), "wb") as f:
                        f.truncate(size)  # sparse until the rows are written
                with open(meta_path + ".tmp", "w") as f:
                    json.dump(self.meta, f, indent=1)
                os.replace(meta_path + ".tmp", meta_path)
        barrier()
        with open(meta_path) as fh:
            old = json.load(fh)
        if old != self.meta:
            raise SystemExit(f"[e2e] teacher cache {directory} holds {old}, this run needs {self.meta}")
        path = lambda name: os.path.join(directory, f"{name}.bin")  # noqa: E731
        # the files of a cache are made at their full size before its first row: a missing or short one is damage, and
        # mapping it (MAP_SHARED) would create or extend it with zeros read back as states
        for name, size in sizes.items():
            got = os.path.getsize(path(name)) if os.path.isfile(path(name)) else None
            if got != size:
                raise SystemExit(
                    f"[e2e] teacher cache {directory}: {name}.bin is {got if got is not None else 'missing'}, "
                    f"want {size} bytes (a damaged cache: give a new --teacher-cache)"
                )
        if int(np.fromfile(path("done"), np.uint8).max(initial=0)) > 1:
            raise SystemExit(f"[e2e] teacher cache {directory}: done.bin holds values other than 0 and 1 (damaged)")
        self.codes = torch.from_file(path("codes"), shared=True, size=sizes["codes"], dtype=torch.int8).view(
            rows, seqlen, hidden
        )
        self.scale = torch.from_file(path("scale"), shared=True, size=sizes["scale"] // 2, dtype=torch.bfloat16).view(
            rows, seqlen, hidden // GROUP
        )
        self.done = torch.from_file(path("done"), shared=True, size=rows, dtype=torch.uint8)
        self.n = int(rows_in_use)

    def _row(self, i):
        from auto_round.algorithms.packed_pool import PackedActivation

        return PackedActivation(self.codes[i], self.scale[i], torch.bfloat16)

    def missing(self) -> list[int]:
        return [i for i, d in enumerate(self.done[: self.n].tolist()) if not d]

    def put(self, i: int, h: torch.Tensor) -> None:
        from auto_round.algorithms.packed_pool import PackedActivation

        # quantized on h's device, copied into the mapped file. A chat row's states may stop at its real length (or at
        # the longest one of its pass); the positions after them are never read
        n = h.shape[0]
        PackedActivation(self.codes[i][:n], self.scale[i][:n], torch.bfloat16).pack_(h)
        self.done[i] = 1

    def __getitem__(self, i: int) -> torch.Tensor:
        return self._row(i).dequantize(self.device)

    def batch(self, indices) -> list:
        return [self[i] for i in indices]

    def __len__(self) -> int:
        return self.n


def fill_teacher_cache(cache, teacher, rows, rank, world, batch):
    """Compute this rank's share of rows with teacher and store them in cache."""
    mine = rows[rank::world]
    t0, shown = time.time(), 0
    for k in range(0, len(mine), batch):
        idx = mine[k : k + batch]
        states = teacher.batch(idx) if hasattr(teacher, "batch") else [teacher[i] for i in idx]
        for i, h in zip(idx, states):
            cache.put(i, h)
        done = k + len(idx)
        if rank == 0 and (done - shown >= max(1, len(mine) // 20) or done == len(mine)):
            shown = done
            rate = (time.time() - t0) / done
            print(
                f"[e2e] teacher cache: {done}/{len(mine)} rows of rank 0 ({rate:.2f} s/row, "
                f"{rate * (len(mine) - done) / 60:.0f} min left)",
                flush=True,
            )


class OnlineTeacher:
    """h[i]: the teacher's last hidden states of calib[i], recomputed on the GPU each time."""

    def __init__(self, adapter, ref: torch.nn.Module, calib: torch.Tensor, device):
        self.lm, self.calib, self.device = adapter.text(ref), calib, device

    @torch.no_grad()
    def __getitem__(self, i: int) -> torch.Tensor:
        # a row of the [N, L] tensor or, for chat rows, a 1-D tensor of the conversation's real length
        return self.lm(input_ids=self.calib[i].view(1, -1).to(self.device), use_cache=False).last_hidden_state[0]

    def __len__(self) -> int:
        return len(self.calib)


def fuse_norms(*modules):
    """Block-AP's fused RMSNorm kernels (block_ap.norm_kernels) on modules; returns a restore callable (.count)."""
    try:
        from auto_round.algorithms.quantization.block_ap.norm_kernels import fuse_rmsnorms
    except ImportError:  # the eager norms run
        restores = []
    else:
        restores = [fuse_rmsnorms(m) for m in modules if m is not None]

    def restore():
        for r in restores:
            r()

    restore.count = sum(r.count for r in restores)
    return restore


@torch.no_grad()
def teacher_hidden(adapter, model_path: str, calib: torch.Tensor, device, online: bool = False, fuse: bool = False):
    """The BF16 reference on the GPU and its last hidden states: an OnlineTeacher, or all of them on the host."""
    ref = adapter.load_model(model_path, device=device)
    ref.restore_norms = fuse_norms(ref) if fuse else fuse_norms()
    lm = adapter.text(ref)
    if online:
        out = OnlineTeacher(adapter, ref, calib, device)
    else:
        out = torch.empty(calib.shape[0], calib.shape[1], ref.config.text_config.hidden_size, dtype=torch.bfloat16)
        for i in range(calib.shape[0]):
            out[i] = lm(input_ids=calib[i : i + 1].to(device), use_cache=False).last_hidden_state[0].cpu()
    # the teacher states rebuild the reference logits exactly
    probe = calib[0].view(1, -1).to(device)
    want = ref(input_ids=probe, use_cache=False).logits[0, :64].float()
    # lm_head over the whole row as the forward does: a 64-row GEMM can round 1 bf16 ulp differently (0.0625 at logits
    # ~30 on Qwen3.5-0.8B), which says nothing about the states
    got = ref.lm_head(out[0].to(device))[:64].float()
    assert torch.allclose(got, want, atol=1e-2, rtol=0), float((got - want).abs().max())
    return ref, out
