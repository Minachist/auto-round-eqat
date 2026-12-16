# Copyright (c) 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
"""Unit tests for ``auto_round.parallel.distributed``."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from auto_round.parallel.distributed import (
    NOOP_GRADIENT_SYNC,
    GradientSynchronizer,
    ShardedIndexSampler,
    _all_reduce_model_grads,
    _move_block_to_device,
    _noop_sync,
    calib_batch_owner,
    is_distributed,
    loss_scale_for_shard,
    make_index_sampler,
    make_rank_index_sampler,
    setup_ddp_if_needed_,
    split_global_batch,
)


class TestIsDistributed:
    """is_distributed is evaluated on every call (no cache to clear)."""

    def test_not_initialized(self):
        with patch("torch.distributed.is_initialized", return_value=False):
            assert is_distributed() is False

    def test_initialized_single_world(self):
        with patch("torch.distributed.is_initialized", return_value=True), patch(
            "torch.distributed.get_world_size", return_value=1
        ):
            assert is_distributed() is False

    def test_initialized_multi_world(self):
        with patch("torch.distributed.is_initialized", return_value=True), patch(
            "torch.distributed.get_world_size", return_value=4
        ):
            assert is_distributed() is True

    def test_follows_process_group_lifetime(self):
        with patch("torch.distributed.is_initialized", return_value=True), patch(
            "torch.distributed.get_world_size", return_value=2
        ):
            assert is_distributed() is True
        with patch("torch.distributed.is_initialized", return_value=False):
            assert is_distributed() is False


class TestNoopSync:
    """Test _noop_sync."""

    def test_noop_sync_does_nothing(self):
        # Should not raise
        _noop_sync()

    def test_returns_none(self):
        assert _noop_sync() is None


class TestMoveBlockToDevice:
    """Test _move_block_to_device."""

    def test_moves_to_cpu(self):
        block = nn.Linear(4, 4)
        if torch.cuda.is_available():
            block = block.to("cuda")
        _move_block_to_device(block, "cpu")
        assert next(block.parameters()).device.type == "cpu"

    def test_moves_to_cuda(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        block = nn.Linear(4, 4)
        _move_block_to_device(block, 0)
        assert next(block.parameters()).device.type == "cuda"

    def test_moves_to_device(self):
        layer = nn.Linear(4, 4)
        _move_block_to_device(layer, "cpu")
        # Should be on cpu
        assert next(layer.parameters()).device == torch.device("cpu")


class TestAllReduceModelGrads:
    """Test _all_reduce_model_grads."""

    def test_no_grad_is_noop(self):
        model = nn.Linear(4, 4)
        # No gradients set - should not raise
        _all_reduce_model_grads(model)

    def test_no_grads_does_nothing(self):
        layer = nn.Linear(4, 4)
        # No grads set, should not raise
        _all_reduce_model_grads(layer)

    def test_no_distributed_raises(self):
        """Without distributed initialized, all_reduce is a no-op."""
        model = nn.Linear(4, 4)
        model.weight.grad = torch.randn_like(model.weight)
        _all_reduce_model_grads(model)

    def test_raises_when_dist_not_initialized(self):
        layer = nn.Linear(4, 4)
        layer.weight.grad = torch.randn_like(layer.weight)
        with patch("torch.cuda.is_available", return_value=False):
            _all_reduce_model_grads(layer)

    def test_with_cuda_grad_no_distributed(self):
        """Grad is CUDA but distributed not initialized - should not raise."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        model = nn.Linear(4, 4).to("cuda")
        model.weight.grad = torch.randn_like(model.weight)
        _all_reduce_model_grads(model)


class TestSetupDdpIfNeeded:
    """setup_ddp_if_needed_ does not wrap the block; it returns a gradient synchronizer."""

    def test_non_distributed_returns_block_noop(self):
        model = nn.Linear(4, 4)
        with patch("auto_round.parallel.distributed.is_distributed", return_value=False):
            block, sync_fn = setup_ddp_if_needed_(SimpleNamespace(), model, [0])
        assert block is model
        assert sync_fn is NOOP_GRADIENT_SYNC

    def test_non_distributed_respects_device_list(self):
        model = nn.Linear(4, 4)
        with patch("auto_round.parallel.distributed.is_distributed", return_value=False):
            block, sync_fn = setup_ddp_if_needed_(SimpleNamespace(), model, [0, 1])
        assert block is model
        assert sync_fn is NOOP_GRADIENT_SYNC

    def test_distributed_does_not_wrap_block(self):
        model = nn.Linear(4, 4)
        with patch("auto_round.parallel.distributed.is_distributed", return_value=True), patch(
            "torch.cuda.is_available", return_value=False
        ):
            block, sync_fn = setup_ddp_if_needed_(None, model, [])
        assert block is model
        assert isinstance(sync_fn, GradientSynchronizer)


class TestNoopGradientSync:
    def test_all_methods_are_noops(self):
        NOOP_GRADIENT_SYNC()
        NOOP_GRADIENT_SYNC.start()
        NOOP_GRADIENT_SYNC.wait()


class TestWorkPartitioning:
    @pytest.mark.parametrize("global_bs,world", [(8, 2), (7, 2), (5, 3), (1, 1), (2, 3)])
    def test_split_global_batch_sums_and_balances(self, global_bs, world):
        parts = split_global_batch(global_bs, world)
        assert len(parts) == world
        assert sum(parts) == global_bs
        assert max(parts) - min(parts) <= 1

    def test_calib_batch_owner_round_robin(self):
        assert [calib_batch_owner(i, 3) for i in range(7)] == [0, 1, 2, 0, 1, 2, 0]

    def test_loss_scale_sum_is_one(self):
        assert loss_scale_for_shard(3, 8, "sum") == 1.0

    def test_loss_scale_mean_is_share(self):
        assert loss_scale_for_shard(3, 8, "mean") == 3 / 8
        parts = split_global_batch(7, 3)
        assert sum(loss_scale_for_shard(p, 7, "mean") for p in parts) == pytest.approx(1.0)


class TestShardedIndexSampler:
    def test_epoch_covers_shard_without_replacement(self):
        sampler = ShardedIndexSampler(12, 4, seed=1, rank=0)
        seen = [i for _ in range(3) for i in sampler.next_batch()]
        assert sorted(seen) == list(range(12))

    def test_reproducible_per_seed_and_rank(self):
        a = ShardedIndexSampler(16, 4, seed=7, rank=1)
        b = ShardedIndexSampler(16, 4, seed=7, rank=1)
        assert [a.next_batch() for _ in range(6)] == [b.next_batch() for _ in range(6)]

    def test_independent_of_global_random(self):
        import random

        a = ShardedIndexSampler(16, 4, seed=7, rank=0)
        random.random()
        b = ShardedIndexSampler(16, 4, seed=7, rank=0)
        assert a.next_batch() == b.next_batch()

    def test_rejects_batch_larger_than_shard(self):
        with pytest.raises(ValueError):
            ShardedIndexSampler(2, 3, seed=0, rank=0)

    def test_make_index_sampler_non_distributed_is_upstream(self):
        from auto_round.compressors.utils import IndexSampler

        with patch("auto_round.parallel.distributed.is_distributed", return_value=False):
            sampler, local_bs = make_rank_index_sampler(10, 4)
            plain = make_index_sampler(10, 4)
        assert isinstance(sampler, IndexSampler)
        assert local_bs == 4
        assert isinstance(plain, IndexSampler)

    def test_make_index_sampler_under_data_parallel_draws_local_share(self):
        with (
            patch("auto_round.parallel.distributed.is_distributed", return_value=True),
            patch("auto_round.parallel.distributed.get_world_size", return_value=3),
            patch("auto_round.parallel.distributed.get_rank", return_value=2),
        ):
            sampler = make_index_sampler(12, 8)
        assert isinstance(sampler, ShardedIndexSampler)
        assert sampler.batch_size == 2  # 8 over 3 ranks -> 3, 3, 2

    def test_tensor_parallel_is_not_data_parallel(self):
        from auto_round.parallel.distributed import dp_world_size, is_data_parallel
        from auto_round.utils.device_manager import device_manager

        before = device_manager.is_tensor_parallel
        try:
            device_manager.set_tensor_parallel(True)
            with (
                patch("auto_round.parallel.distributed.is_distributed", return_value=True),
                patch("auto_round.parallel.distributed.get_world_size", return_value=2),
            ):
                assert is_data_parallel() is False
                assert dp_world_size() == 1
        finally:
            device_manager.set_tensor_parallel(before)


def test_comm_device_accepts_index_and_name():
    from auto_round.parallel.distributed import _as_comm_device

    assert _as_comm_device(torch.device("cpu")) == torch.device("cpu")
    assert _as_comm_device("cuda:1") == torch.device("cuda", 1)
    if torch.cuda.is_available():
        assert _as_comm_device(0) == torch.device("cuda", 0)
        assert _as_comm_device("0") == torch.device("cuda", 0)


def _export_barrier_worker(rank, init_file, use_export_group):
    import datetime
    import time

    import torch.distributed as dist

    from auto_round.parallel import distributed as D

    # the default group with a 2 s timeout stands for NCCL's 10 minutes
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2, timeout=datetime.timedelta(seconds=2)
    )
    D._make_export_group()
    try:
        if rank == 0:
            time.sleep(4)  # rank 0 writes the export
        if use_export_group:
            D.export_barrier()
        else:
            D.barrier()
    finally:
        dist.destroy_process_group()


def test_export_barrier_outlasts_the_default_group_timeout(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_export_barrier_worker, args=(str(tmp_path / "rdzv"), True), nprocs=2, join=True)


def _tp_export_wait_worker(rank, init_file):
    import datetime
    import time

    import torch.distributed as dist

    from auto_round.parallel.tp.runtime import synchronized_export

    # the default group with a 2 s timeout stands for NCCL's 10 minutes; native TP's group has no export group
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2, timeout=datetime.timedelta(seconds=2)
    )
    try:
        with synchronized_export():
            if rank == 0:
                time.sleep(4)  # rank 0 writes the gathered checkpoint
    finally:
        dist.destroy_process_group()


def test_tp_export_wait_outlasts_the_default_group_timeout(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_tp_export_wait_worker, args=(str(tmp_path / "rdzv"),), nprocs=2, join=True)


def _export_group_lifetime_worker(rank, tmp_dir):
    import datetime

    import torch.distributed as dist

    from auto_round.parallel import distributed as D

    def init(n):
        dist.init_process_group(
            "gloo",
            init_method=f"file://{tmp_dir}/rdzv{n}",
            rank=rank,
            world_size=2,
            timeout=datetime.timedelta(seconds=30),
        )

    init(0)
    first = D.ensure_export_group()
    assert first is not None and D.ensure_export_group() is first  # made once per default group
    D.export_barrier()
    dist.destroy_process_group()
    init(1)
    assert D._live_export_group() is None  # the old one went with the destroyed default group
    second = D.ensure_export_group()
    assert second is not None and second is not first
    D.export_barrier()
    dist.destroy_process_group()


def test_export_group_is_made_once_per_default_group(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_export_group_lifetime_worker, args=(str(tmp_path),), nprocs=2, join=True)
