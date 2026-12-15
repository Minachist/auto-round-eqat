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
"""int8 calibration pools (AR_POOL_COMPRESS=int8): PackedActivation and PackedArena."""

import pytest
import torch

from auto_round.algorithms import packed_pool as P

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _hidden(t=512, h=2560, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, t, h, generator=g) * 0.1
    x[0, 0, 7] = 300.0  # an attention-sink outlier
    x[0, :, 11] *= 40.0  # an outlier channel
    return x.to(torch.bfloat16)


def test_roundtrip_error_and_size():
    x = _hidden()
    p = P.PackedActivation.from_tensor(x)
    assert p.shape == x.shape and p.dtype == torch.bfloat16 and p.device.type == "cpu"
    y = p.dequantize()
    rel = float((y.float() - x.float()).norm() / x.float().norm())
    assert rel < 0.02
    # per group: the error is at most half a step of absmax / 126.5 (plus the bf16 rounding of the result)
    g = x.float().view(-1, p.group)
    err = (y.float().view(-1, p.group) - g).abs().amax(-1)
    step = g.abs().amax(-1) / 126.5
    assert bool((err <= step * 0.51 + g.abs().amax(-1) * 2**-8).all())
    assert p.packed_nbytes < x.numel() * x.element_size() * 0.54
    zero = P.PackedActivation.from_tensor(torch.zeros(1, 4, 64, dtype=torch.bfloat16).repeat(1, 256, 1))
    assert bool((zero.dequantize() == 0).all())


def test_copies_between_devices_and_streams():
    x = _hidden(seed=1)
    want = P.PackedActivation.from_tensor(x).dequantize()
    arena = P.PackedArena(x, 3)
    slots = [arena.take() for _ in range(3)]
    assert all(s.codes.is_pinned() and s.is_pinned() for s in slots)
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        xg = x.cuda()
        slots[0].copy_(xg, non_blocking=True)  # quantized on the GPU, copied to pinned memory
    side.synchronize()
    assert torch.equal(slots[0].dequantize(), want)
    buf = torch.empty((2,) + tuple(x.shape[1:]), dtype=torch.bfloat16, device="cuda")
    with torch.cuda.stream(side):
        buf[0:1].copy_(slots[0], non_blocking=True)  # dequantized on the GPU
        buf[1:2].copy_(slots[0].to("cuda", non_blocking=True))
        ev = torch.cuda.Event()
        ev.record(side)
    torch.cuda.current_stream().wait_event(ev)
    slots[0].record_stream(torch.cuda.current_stream())
    assert torch.equal(buf[0:1].cpu(), want) and torch.equal(buf[1:2].cpu(), want)
    slots[1].copy_(slots[0])
    assert torch.equal(slots[1].dequantize(), want)
    cat = torch.cat([slots[0], slots[1]], dim=0)  # any other op: on the dequantized values
    assert not isinstance(cat, P.PackedActivation) and torch.equal(cat[1:2], want)


def test_env_switch(monkeypatch):
    monkeypatch.delenv("AR_POOL_COMPRESS", raising=False)
    assert P.pool_compression() is None
    monkeypatch.setenv("AR_POOL_COMPRESS", "int8")
    assert P.pool_compression() == "int8"
    monkeypatch.setenv("AR_POOL_COMPRESS", "fp4")
    with pytest.raises(ValueError):
        P.pool_compression()
    assert P.packable(_hidden()) and not P.packable(torch.zeros(1, 10, 30, dtype=torch.bfloat16))


def test_file_backed_arena(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_POOL_DIR", str(tmp_path))  # every chunk is a file
    monkeypatch.setattr(P, "PLACEMENT", P._Placement())
    x = _hidden(seed=3)
    arena = P.PackedArena(x, 2)
    slot = arena.take()
    assert not slot.codes.is_pinned() and not list(tmp_path.glob("pool-*"))  # mapped, then unlinked
    slot.copy_(x.cuda())
    assert torch.equal(slot.dequantize(), P.PackedActivation.from_tensor(x).dequantize())


def test_pool_dir_puts_every_chunk_in_files(tmp_path, monkeypatch):
    """With AR_POOL_DIR every chunk is a file (no free-memory reading); without it, RAM. Values are the same."""
    placement = P._Placement()
    monkeypatch.setattr(P, "PLACEMENT", placement)
    x = _hidden(seed=5)
    probe = P.PackedArena(x, 1)
    monkeypatch.setattr(P.PackedArena, "CHUNK_BYTES", 2 * probe.slot_bytes)  # two slots per chunk
    monkeypatch.delenv("AR_POOL_DIR", raising=False)
    assert P.PackedArena(x, 2).take().codes.is_pinned() and placement.file_bytes == 0
    monkeypatch.setenv("AR_POOL_DIR", str(tmp_path))
    arena = P.PackedArena(x, 4)
    slots = [arena.take() for _ in range(4)]
    assert not any(s.codes.is_pinned() for s in slots) and placement.file_bytes == 4 * probe.slot_bytes
    assert not list(tmp_path.glob("pool-*"))  # mapped, then unlinked
    want = P.PackedActivation.from_tensor(x).dequantize()
    for s in slots:
        s.copy_(x.cuda())
        assert torch.equal(s.dequantize(), want)
    # the captured pool (pack_split) takes its chunk the same way
    monkeypatch.setenv("AR_POOL_COMPRESS", "int8")
    batch = torch.cat([x, _hidden(seed=6)]).cuda()
    files = placement.file_bytes
    got = P.pack_split(batch)
    assert placement.file_bytes == files + 2 * probe.slot_bytes
    assert torch.equal(got[1].dequantize(), P.PackedActivation.from_tensor(batch[1:2]).dequantize().cpu())
    assert "in files" in placement.summary()


def test_group_setting(monkeypatch):
    x = _hidden(seed=4)
    errs = {}
    for g in (32, 16):
        monkeypatch.setenv("AR_POOL_GROUP", str(g))
        p = P.PackedArena(x, 1).take()
        p.copy_(x)
        assert p.group == g and p.scale.shape[-1] == x.shape[-1] // g
        errs[g] = float((p.dequantize().float() - x.float()).norm())
    assert errs[16] < errs[32]


def test_arena_rows_of_different_lengths(monkeypatch):
    """Dynamic calibration rows: one arena carves every shape out of shared chunks (not a chunk per row)."""
    from auto_round.algorithms import block_runner as BRN

    monkeypatch.delenv("AR_POOL_DIR", raising=False)
    lengths = [7, 33, 2, 64, 15, 1, 40]
    pieces = [torch.randn(1, n, 64, dtype=torch.bfloat16) for n in lengths]
    for cls, kw in ((P.PackedArena, {"pin": False}), (BRN._PinnedArena, {})):
        arena = cls(pieces[0], len(pieces), **kw)
        sizes = [arena.bytes_for(p.shape) for p in pieces]
        arena.remaining_bytes = sum(sizes)
        monkeypatch.setattr(cls, "CHUNK_BYTES", 3 * max(sizes))
        chunks, outs = set(), []
        for p in pieces:
            assert arena.fits(p)
            dst = arena.take(p.shape)
            outs.append(dst)
            chunks.add(arena.chunk.data_ptr())
            dst.copy_(p)
        assert arena.remaining == 0 and arena.remaining_bytes == 0
        assert len(chunks) <= 4  # 7 rows in chunks of 3 max-size rows, not 7 chunks
        for p, o in zip(pieces, outs):
            got = o.dequantize() if isinstance(o, P.PackedActivation) else o
            assert got.shape == p.shape
            tol = 0.02 if isinstance(o, P.PackedActivation) else 0
            assert (got.float() - p.float()).abs().max() <= tol * p.float().abs().max() + 1e-6
