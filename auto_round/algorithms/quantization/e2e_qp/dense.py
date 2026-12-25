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
"""The dense E2E-QP trainer (EfficientQAT stage 2): the integers of every quantized linear stay fixed, the per-group
scales train through the whole model to match the BF16 teacher's next-token distribution (full-vocabulary KL).

``auto_round refine <checkpoint> --teacher_model <BF16> --dataset <rows.npy> --output_dir <dir>`` (e2e_qp.cli) and
``refine_and_save`` (e2e_qp.refine) call train_scales with an E2EQPConfig. It writes the checkpoint and a small
result next to it, and leaves the evaluation to ``auto_round eval --kld_dataset``. How much memory a run takes is the
user's choice (the teacher, the student's construction, the checkpointed layers); a run that does not fit fails with
the out-of-memory error.
"""

from __future__ import annotations

import dataclasses
import glob
import json
import math
import os
import random
import shutil
import time

import numpy as np
import torch

from auto_round.algorithms.quantization.e2e_qp.teacher import (
    StreamedStates,
    TeacherCache,
    fill_teacher_cache,
    fuse_norms,
    teacher_hidden,
)

CT_SUFFIXES = (".weight_packed", ".weight_scale", ".weight_zero_point", ".weight_shape", ".weight_g_idx")
ADAM_EPS_DEFAULT = 1e-8  # AdamW eps when --adam-eps is not given (e2e_qp.policy records the source)
# the lr when none is given: E2EQPConfig makes it "auto" for the log scale, so in practice the abs scale's 1e-5
LR_DEFAULT = {"log": 2e-3, "abs": 1e-5}
#: the run's result, written into the refined checkpoint (train_scales)
RESULT_NAME = "e2e_qp_result.json"


@dataclasses.dataclass
class DistContext:
    device: str = "cuda:0"
    world: int = 1
    rank: int = 0


def init_ddp() -> DistContext:
    """torchrun: one process per GPU."""
    if int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        return DistContext()
    import torch.distributed as dist

    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    return DistContext(f"cuda:{local}", dist.get_world_size(), dist.get_rank())


def all_reduce_sum(ctx: DistContext, values):
    if ctx.world == 1:
        return values
    import torch.distributed as dist

    t = torch.tensor(values, dtype=torch.float64, device=ctx.device)
    dist.all_reduce(t)
    return t.tolist()


def set_module(model, name: str, module):
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, child, module)


def load_lens(calib: str, spec: str | None = "auto"):
    """The real lengths of a calibration file: a path, 'auto' (<calib>_len.npy if present) or 'none'."""
    if spec in (None, "none"):
        return None
    path = (calib[:-4] + "_len.npy" if calib.endswith(".npy") else calib + "_len.npy") if spec == "auto" else spec
    if not os.path.exists(path):
        if spec == "auto":
            return None
        raise SystemExit(f"{path}: no such lengths file")
    return np.load(path).astype(np.int64)


def build_student_fast(adapter, model_path: str, ckpt: str, mode: str):
    """The BF16 model with its quantized linears replaced by E2EQuantLinear (integers packed at their bit width)."""
    from auto_round.algorithms.quantization.block_ap.e2e import replace_ct_linears

    model = adapter.load_model(model_path)
    wrappers, info = replace_ct_linears(model, ckpt, mode)
    return model, wrappers, info


def sequence_kl_fast(
    ctx: DistContext, adapter, student, ids, h_t, chunk: int, grad: bool, start: int = 0
) -> torch.Tensor:
    """Mean KL(teacher || student) over the positions that predict a next token (from position start on), with
    ChunkedKL: fp32 logits, and the forward already yields the hidden-state gradient."""
    from auto_round.algorithms.quantization.block_ap.e2e import ChunkedKL

    h_s = adapter.text(student)(input_ids=ids.view(1, -1).to(ctx.device), use_cache=False).last_hidden_state[0]
    n = h_s.shape[0] - 1
    h_t = h_t.to(ctx.device, non_blocking=True)
    weight = student.lm_head.weight
    if not grad:
        with torch.no_grad():
            return ChunkedKL.apply(h_s[start:n], h_t[start:n], weight, chunk)
    return ChunkedKL.apply(h_s[start:n], h_t[start:n], weight, chunk)


def balanced_shares(rows, costs, world: int) -> list:
    """One step's rows split over world ranks: longest first, each to the rank with the least work so far (ties: the
    earlier row, the lower rank). Deterministic, so every rank computes the same split."""
    loads, parts = [0] * world, [[] for _ in range(world)]
    for j in sorted(range(len(rows)), key=lambda j: (-costs[j], j)):
        r = min(range(world), key=lambda r: (loads[r], r))
        loads[r] += costs[j]
        parts[r].append(rows[j])
    return parts


def ckpt_packed_names(ckpt: str) -> list:
    """The pack-quantized linears of a checkpoint the student trains (visual and MTP are dropped), from the index or
    the safetensors headers: no tensor is read."""
    idx = os.path.join(ckpt, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx) as fh:
            keys = list(json.load(fh)["weight_map"])
    else:
        from safetensors import safe_open

        keys = []
        for p in sorted(glob.glob(os.path.join(ckpt, "*.safetensors"))):
            with safe_open(p, framework="pt") as f:
                keys += list(f.keys())
    names = sorted(k[: -len(".weight_packed")] for k in keys if k.endswith(".weight_packed"))
    return [n for n in names if not (n.startswith("mtp.") or ".visual." in f".{n}.")]


def resolve_policy(args, ckpt: str) -> dict:
    """The lr of every bit width of the checkpoint, the AdamW eps and the kept step, each with its source
    (e2e_qp.policy). Raises ValueError for a width without an lr."""
    from auto_round.algorithms.quantization.block_ap.e2e import ct_layer_args
    from auto_round.algorithms.quantization.e2e_qp.policy import (
        describe_plan,
        parse_lr_bits,
        resolve_eps,
        resolve_lr,
        resolve_select,
    )

    with open(os.path.join(ckpt, "config.json")) as fh:
        qcfg = json.load(fh)["quantization_config"]
    formats = sorted(set(ct_layer_args(qcfg, ckpt_packed_names(ckpt)).values()))
    plan = resolve_lr(
        formats, lr=args.lr, lr_bits=parse_lr_bits(args.lr_bits), default_lr=LR_DEFAULT[args.mode], mode=args.mode
    )
    if args.lr is None:
        args.lr = LR_DEFAULT[args.mode]  # the result shows the lr the run took
    eps, eps_source = resolve_eps(args.adam_eps, ADAM_EPS_DEFAULT)
    select, select_source = resolve_select(args.select)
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


def train_scales(cfg, ckpt: str, output_dir: str | None = None, adapter=None) -> dict | None:
    """Train the scales of ckpt (a pack-quantized compressed-tensors checkpoint) as cfg (an E2EQPConfig) says and write
    the checkpoint with the trained scales to output_dir (rank 0). With cfg.cache_only, fill the teacher cache and stop.
    Returns the run's result (rank 0; None on the other ranks and with cache_only)."""
    from auto_round.algorithms.quantization.block_ap.quantizer import held_out_indices
    from auto_round.algorithms.quantization.e2e_qp.adapters import resolve_adapter
    from auto_round.algorithms.quantization.e2e_qp.config import resolve_defaults

    args = cfg = resolve_defaults(cfg, "dense")
    if args.val_from_rows or args.teacher_chunk_gib:
        raise SystemExit("--val_from_rows / --teacher_chunk_gib: Qwen4-MoE only")
    # requests that cannot finish, refused before anything is loaded (not after training)
    if args.cache_only and not args.teacher_cache:
        raise SystemExit("--cache_only needs --teacher_cache DIR")
    if not args.cache_only and not output_dir:
        raise SystemExit("the trained checkpoint needs an output directory")
    if args.val_samples < 1:
        raise SystemExit(f"--val_samples {args.val_samples}: the held-out KL needs at least one row")
    adapter = adapter or resolve_adapter(args.teacher_model)
    ctx = init_ddp()
    world, rank = ctx.world, ctx.rank
    if args.teacher_cache and args.teacher == "ram":
        args.teacher = "online"  # the cache takes the place of the states in RAM (rows it lacks: the online teacher)
    if world > 1 and args.teacher == "ram":
        raise SystemExit("data parallel E2E needs the fast path and --teacher online or stream, or --teacher_cache")
    if output_dir:
        output_dir = os.path.abspath(output_dir)
        if os.path.exists(output_dir):
            raise SystemExit(f"{output_dir} exists")
    # what the run trains with, before anything is loaded: a bit width without an lr stops here
    try:
        policy = resolve_policy(args, ckpt)
    except ValueError as e:
        raise SystemExit(f"[e2e] {e}") from None
    args.adam_eps, args.select = policy["adam_eps"]["value"], policy["select"]["value"]
    if rank == 0:
        print(
            f"[e2e] lr {policy['lr_line']}; AdamW eps {args.adam_eps:g} ({policy['adam_eps']['source']}); "
            f"kept step {args.select} ({policy['select']['source']})",
            flush=True,
        )
    torch.manual_seed(args.seed)

    def kl_fn(student, ids, h_t, chunk, grad, start=0):
        return sequence_kl_fast(ctx, adapter, student, ids, h_t, chunk, grad, start)

    fuse = args.fused_norm
    restore_teacher = fuse_norms()

    calib = torch.tensor(np.load(args.dataset).astype(np.int64))[: args.nsamples]
    if calib.shape[0] < args.nsamples:
        raise SystemExit(f"{args.dataset} has only {calib.shape[0]} sequences")
    lens = load_lens(args.dataset, args.calib_lens)
    calib_pad = calib  # the [N, L] rows: the shape of the teacher cache, and what the stream teacher cuts per pass
    if lens is not None:
        if args.teacher == "ram" and not args.teacher_cache:
            raise SystemExit("rows with their lengths (_len.npy) need --teacher online or stream, or --teacher_cache")
        lens = [int(x) for x in lens[: calib.shape[0]]]
        calib = [calib[i, : lens[i]] for i in range(calib.shape[0])]  # every sequence at its real length
        n_tok = sum(int(x.numel()) for x in calib)
        print(
            f"[e2e] calibration: {len(calib)} conversations, {n_tok} tokens (mean {n_tok / len(calib):.0f})", flush=True
        )
    starts = None  # per row: the first position in the KL (--loss_positions response)
    if args.loss_positions == "response":
        if lens is None:
            raise SystemExit("--loss_positions response needs rows with their real lengths (_len.npy)")
        meta_path = args.calib_meta if args.calib_meta != "auto" else os.path.splitext(args.dataset)[0] + "_meta.json"
        with open(meta_path) as fh:
            meta = json.load(fh)[: len(calib)]
        if len(meta) < len(calib) or any(int(m["len"]) != int(calib[i].numel()) for i, m in enumerate(meta)):
            raise SystemExit(f"{meta_path} does not match the rows (count or len)")
        starts = [int(m["prompt_len"]) - 1 for m in meta]
        if any(not 0 <= s < int(calib[i].numel()) - 1 for i, s in enumerate(starts)):
            raise SystemExit(f"{meta_path}: a row without a response position")
        n_pred = sum(int(x.numel()) - 1 for x in calib)
        n_resp = n_pred - sum(starts)
        print(
            f"[e2e] KL on the response positions only: {n_resp}/{n_pred} predicted positions "
            f"({1 - n_resp / n_pred:.2%} of them are the prompt's and left out)",
            flush=True,
        )

    def first_pos(i: int) -> int:
        return 0 if starts is None else starts[i]

    val_idx = held_out_indices(len(calib), args.val_samples)
    train_idx = [i for i in range(len(calib)) if i not in set(val_idx)]
    t0 = time.time()
    streamer = None
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    def barrier():
        if world > 1:
            import torch.distributed as dist

            dist.barrier()

    cache, missing = None, []
    if args.teacher_cache:
        from transformers import AutoConfig

        hidden = AutoConfig.from_pretrained(args.teacher_model).get_text_config().hidden_size
        cache = TeacherCache(
            args.teacher_cache,
            args.dataset,
            calib_pad.shape[1],
            hidden,
            args.teacher_model,
            create=rank == 0,
            barrier=barrier,
            rows_in_use=calib_pad.shape[0],
            device=ctx.device,
        )
        missing = cache.missing()
        print(
            f"[e2e] teacher cache {args.teacher_cache}: {len(calib) - len(missing)}/{len(calib)} rows present",
            flush=True,
        )
    if cache is not None and not missing:
        ref, h_teacher = None, cache
    elif args.teacher == "stream":
        # the BF16 teacher once in /dev/shm (page-locked, shared by the local ranks), streamed layer by layer
        import atexit

        from auto_round.algorithms.quantization.block_ap.e2e import StreamingTeacher

        # one name per torchrun launch (every rank of it sees the same MASTER_PORT)
        shm = f"/dev/shm/e2e-qp-teacher-{os.getuid()}-{os.environ.get('MASTER_PORT', os.getpid())}"
        if local_rank == 0:
            atexit.register(lambda: [os.path.exists(p) and os.unlink(p) for p in (shm, shm + ".json")])
        streamer = StreamingTeacher(args.teacher_model, ctx.device, shm, create=local_rank == 0, barrier=barrier)
        if fuse:
            restore_teacher = fuse_norms(streamer.lm, *streamer.slots.values())
        ref, h_teacher = None, StreamedStates(streamer, calib_pad, lens)
    else:
        ref, h_teacher = teacher_hidden(
            adapter, args.teacher_model, calib, ctx.device, online=args.teacher == "online", fuse=fuse
        )
        restore_teacher = ref.restore_norms
    if cache is not None and missing:
        fill_teacher_cache(cache, h_teacher, missing, rank, world, args.cache_batch)
        torch.cuda.synchronize()
        barrier()
        print(f"[e2e] teacher cache filled in {time.time() - t0:.0f} s", flush=True)
        # release the teacher: its weights (GPU, and /dev/shm for stream) are not needed any more
        if streamer is not None:
            import gc

            restore_teacher()
            streamer.lm, streamer.slots = None, {}
            h_teacher = None
            gc.collect()
            streamer.close()
            streamer = None
            barrier()
            if local_rank == 0:
                for p in (shm, shm + ".json"):
                    if os.path.exists(p):
                        os.unlink(p)
        ref, h_teacher = None, cache
        restore_teacher = fuse_norms()
        import gc

        gc.collect()
        torch.cuda.empty_cache()
    if cache is not None:
        barrier()
    if args.cache_only:
        print(f"[e2e] teacher cache ready ({len(cache) if cache is not None else 0} rows)", flush=True)
        if world > 1:
            import torch.distributed as dist

            dist.barrier()
            dist.destroy_process_group()
        return None
    if args.teacher == "ram" and cache is None:
        ref.to("cpu")
        torch.cuda.empty_cache()
        print(f"[e2e] teacher states {tuple(h_teacher.shape)} in {time.time() - t0:.0f} s", flush=True)
    else:
        kind = "cache" if cache is not None else args.teacher
        print(
            f"[e2e] teacher {kind} for {len(h_teacher)} samples, cuda {torch.cuda.memory_allocated() / 2**30:.1f} GiB",
            flush=True,
        )
    t_teacher = time.time() - t0

    # --embed_on_host: the embedding is read onto the host and looked up there; it never takes GPU memory, unless the
    # head shares it (tied), where the head keeps it on the GPU and the lookup still runs on a host copy
    host_embed = adapter.embed_name if args.embed_on_host and not adapter.tied(ckpt) else None
    if args.student_from_ct:
        from auto_round.algorithms.quantization.block_ap.e2e import build_student_from_ct

        student, wrappers, info = build_student_from_ct(
            ckpt, args.mode, ctx.device, host_params=(host_embed,) if host_embed else ()
        )
    else:
        student, wrappers, info = build_student_fast(adapter, args.teacher_model, ckpt, args.mode)
    if args.embed_on_host:
        from auto_round.algorithms.quantization.block_ap.e2e import _HostEmbedding

        lm_s = adapter.text(student)
        lm_s.embed_tokens = _HostEmbedding(lm_s.embed_tokens.weight.detach().to("cpu"), ctx.device)
    student.to(ctx.device)
    restore_student = fuse_norms(student) if fuse else fuse_norms()
    if args.embed_on_host:
        torch.cuda.empty_cache()
    student.config.use_cache = False
    for p in student.parameters():
        p.requires_grad_(False)
    thetas = [w.theta for w in wrappers.values()]
    for p in thetas:
        p.requires_grad_(True)
    for w in wrappers.values():
        w.grad_share = args.grad_share
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = adapter.text(student).layers

    def set_ckpt(n):
        for i, layer in enumerate(layers):
            layer.gradient_checkpointing = i < n  # the first n layers recompute in the backward

    n_ckpt = len(layers) if args.ckpt_layers == "all" else max(0, min(len(layers), int(args.ckpt_layers)))
    set_ckpt(n_ckpt)
    info["ckpt_layers"] = n_ckpt
    info["fused_norms"] = {"student": restore_student.count, "teacher": restore_teacher.count}
    print(
        f"[e2e] student {info}, {sum(p.numel() for p in thetas) / 1e6:.1f}M scales, "
        f"cuda {torch.cuda.memory_allocated() / 2**30:.1f} GiB",
        flush=True,
    )

    steps_per_epoch = max(1, len(train_idx) // args.accum)
    total_steps = args.epochs * steps_per_epoch
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    from auto_round.algorithms.quantization.e2e_qp.policy import lr_groups

    plan = policy["lr_plan"]
    unplanned = sorted({int(w.bits) for w in wrappers.values()} - set(plan))
    if unplanned:  # the plan came from the checkpoint's packed linears; the student cannot have others
        raise SystemExit(f"[e2e] no lr planned for W{unplanned}")
    groups = lr_groups((w.theta, plan[int(w.bits)].lr) for w in wrappers.values())
    by_lr = dict(groups)
    info["lr_plan"] = {
        f"W{b}": {**c.as_dict(), "linears": sum(int(w.bits) == b for w in wrappers.values())}
        for b, c in sorted(plan.items())
    }
    opt = torch.optim.AdamW(
        [{"params": ps, "lr": lr, "base_lr": lr} for lr, ps in groups],
        lr=min(by_lr),
        weight_decay=0.0,
        eps=args.adam_eps,
    )
    # the exact lr as the key (formatted with .0e, 2.1e-4 and 2.2e-4 would be one key)
    info["lr_groups"] = {repr(float(lr)): sum(p.numel() for p in ps) for lr, ps in sorted(by_lr.items())}
    if rank == 0 and len(by_lr) > 1:
        print(f"[e2e] scale lr groups (lr: scales) {info['lr_groups']}", flush=True)

    def print_sqrt_v(step: int):
        # bias-corrected sqrt(v) of a sample of the scales, to compare with the AdamW eps
        beta2 = opt.param_groups[0]["betas"][1]
        xs = torch.cat([opt.state[p]["exp_avg_sq"].flatten()[::97].float() for p in thetas if p in opt.state])
        xs = (xs / (1 - beta2**step)).sqrt()
        qs = torch.quantile(xs[:4_000_000], torch.tensor([0.1, 0.5, 0.9], device=xs.device))
        print(
            f"[e2e] step {step} sqrt(v) p10/p50/p90 = "
            + " / ".join(f"{float(q):.2e}" for q in qs)
            + f" (eps {args.adam_eps:.0e})",
            flush=True,
        )

    def held_out_kl() -> float:
        student.eval()
        with torch.no_grad():
            mine_val = val_idx[rank::world]
            states = h_teacher.batch(mine_val) if hasattr(h_teacher, "batch") else [h_teacher[i] for i in mine_val]
            vals = [
                float(kl_fn(student, calib[i], h, args.kl_chunk, grad=False, start=first_pos(i)))
                for i, h in zip(mine_val, states)
            ]
        student.train()
        total, count = all_reduce_sum(ctx, [sum(vals), float(len(vals))])
        return total / count

    evals = [(0, held_out_kl())]
    best_value, best_step = evals[0][1], 0
    best_state = [p.detach().clone() for p in thetas] if args.select == "best" else None
    print(f"[e2e] step 0 held-out KL {evals[0][1]:.5f}", flush=True)
    rng = random.Random(args.seed)
    student.train()
    step, t_train, losses = 0, time.time(), []
    grad_dump = os.environ.get("E2E_DUMP_GRAD")  # tests: write the first step's reduced gradient there and stop
    rank_timing = os.environ.get("E2E_RANK_TIMING") == "1"  # tests: per-rank time in the rows and in the all-reduce
    rank_times = [[0.0] * world for _ in range(3)]
    scale_dump = os.environ.get(
        "E2E_DUMP_SCALES"
    )  # tests: the trained scales at the start (<path>.init) and the last step
    if scale_dump and rank == 0:
        torch.save(torch.cat([p.detach().reshape(-1) for p in thetas]).cpu(), scale_dump + ".init")
    order = []
    while step < total_steps:
        if len(order) < args.accum:
            order = train_idx[:]
            rng.shuffle(order)
        batch, order = order[: args.accum], order[args.accum :]
        split = os.environ.get("E2E_SPLIT", "auto")  # tests: "rotate" forces the even split by count
        if world > 1 and lens is not None and isinstance(h_teacher, TeacherCache) and split != "rotate":
            # chat rows at their real lengths with the teacher states from the cache: split the step's rows so that the
            # ranks get about the same number of tokens (the same split on every rank). With the even split by count, a rank
            # that drew short rows waited in the all-reduce for the others for about a quarter of each step (27B W3, 2048
            # rows). The rows of the step and their weights are unchanged. The streamed / online teachers keep the even
            # split: they run the rank's rows as one batch padded to its longest row.
            mine = balanced_shares(batch, [int(calib[i].numel()) for i in batch], world)[rank]
        elif world > 1:  # this rank's share of the step (the remainder rotates over the ranks)
            from auto_round.algorithms.quantization.block_ap.e2e import rotating_shares

            shares = rotating_shares(len(batch), world, step)
            start = sum(shares[:rank])
            mine = batch[start : start + shares[rank]]
        else:
            mine = batch
        if rank_timing:
            torch.cuda.synchronize()
            t_step = time.time()
        loss_sum = torch.zeros((), dtype=torch.float32, device=ctx.device)
        states = h_teacher.batch(mine) if hasattr(h_teacher, "batch") else None
        for j, i in enumerate(mine):
            h_t = states[j] if states is not None else h_teacher[i]
            loss = kl_fn(student, calib[i], h_t, args.kl_chunk, grad=True, start=first_pos(i)) / len(batch)
            loss.backward()
            loss_sum += loss.detach()
        if rank_timing:
            torch.cuda.synchronize()
            t_rows = time.time()
        if world > 1:
            import torch.distributed as dist

            grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in thetas]
            flat = torch.cat([g.reshape(-1) for g in grads] + [loss_sum.reshape(1)])
            dist.all_reduce(flat)
            if rank_timing:
                torch.cuda.synchronize()
                t_red = time.time()
                rank_times[0][rank] += t_rows - t_step  # this rank's rows (forward + backward)
                rank_times[1][rank] += t_red - t_rows  # the all-reduce, including the wait for the slowest rank
                rank_times[2][rank] += sum(int(calib[i].numel()) for i in mine)
            offset = 0
            for p, g in zip(thetas, grads):
                p.grad = flat[offset : offset + g.numel()].view_as(p)
                offset += g.numel()
            loss_sum = flat[-1].clone()
            del grads, flat  # the grads are views of the reduced buffer now; nothing else may hold either
        loss_sum = float(loss_sum)
        if grad_dump and step == 0:  # tests: the reduced gradient of the first step, before clipping
            if rank == 0:
                torch.save(
                    torch.cat(
                        [(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in thetas]
                    ).cpu(),
                    grad_dump,
                )
                print(f"[e2e] gradient of step 1 written to {grad_dump}", flush=True)
            if world > 1:
                import torch.distributed as dist

                dist.barrier()
                dist.destroy_process_group()
            return 0
        if args.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(thetas, args.clip_grad)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if scale_dump and step == total_steps and rank == 0:
            torch.save(torch.cat([p.detach().reshape(-1) for p in thetas]).cpu(), scale_dump)
        if step in (1, steps_per_epoch) and rank == 0:
            print_sqrt_v(step)
        f = 1 / args.min_lr_factor + (1 - 1 / args.min_lr_factor) * (1 + math.cos(math.pi * step / total_steps)) / 2
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f
        losses.append(loss_sum)
        if rank == 0 and args.log_every and step % args.log_every == 0:
            recent = losses[-args.log_every :]
            print(
                f"[e2e] step {step}/{total_steps} train KL {sum(recent) / len(recent):.5f} "
                f"({(time.time() - t_train) / step:.2f} s/step)",
                flush=True,
            )
        if rank_timing and world > 1 and args.log_every and step % args.log_every == 0:
            import torch.distributed as dist

            tt = torch.tensor(rank_times, dtype=torch.float64, device=ctx.device)
            dist.all_reduce(tt)
            if rank == 0:
                rows_s, wait_s, toks = (tt[k].tolist() for k in range(3))
                print(
                    f"[e2e] rank timing over {step} steps: rows s "
                    + " / ".join(f"{v:.1f}" for v in rows_s)
                    + ", all-reduce s "
                    + " / ".join(f"{v:.1f}" for v in wait_s)
                    + ", tokens "
                    + " / ".join(f"{v:.0f}" for v in toks),
                    flush=True,
                )
        if step % steps_per_epoch == 0 or step == total_steps or (args.val_every and step % args.val_every == 0):
            value = held_out_kl()
            evals.append((step, value))
            if args.select == "best" and value < best_value:
                best_value, best_step = value, step
                best_state = [p.detach().clone() for p in thetas]
            recent = losses[-steps_per_epoch:]
            print(
                f"[e2e] step {step}/{total_steps} train KL {sum(recent) / len(recent):.5f} "
                f"held-out KL {value:.5f} ({time.time() - t_train:.0f} s, "
                f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)",
                flush=True,
            )
    t_train = time.time() - t_train
    if args.select == "best":
        with torch.no_grad():
            for p, v in zip(thetas, best_state):
                p.copy_(v)
    else:
        best_step, best_value = evals[-1]  # the last step is always measured
    print(f"[e2e] kept step {best_step} (held-out KL {best_value:.5f}, select {args.select})", flush=True)

    # how far the kept scales moved from stage 1
    with torch.no_grad():
        change = torch.cat(
            [(w.export_scale().float().cpu() / w.scale_init.cpu() - 1).abs().flatten() for w in wrappers.values()]
        )
        sample = change[torch.randperm(change.numel())[: 2**22]]
        moved = {
            "median_abs_rel": float(sample.median()),
            "p99_abs_rel": float(sample.quantile(0.99)),
            "max_abs_rel": float(change.max()),
        }
    print(f"[e2e] scale change {moved}", flush=True)
    new_scales = {name: w.export_scale().cpu() for name, w in wrappers.items()}
    student.gradient_checkpointing_disable()
    student.eval()
    restore_student()  # the KLD runs the eager modules, as for every other checkpoint
    restore_teacher()
    thetas = best_state = opt = None  # (not del: the closures above refer to them)
    torch.cuda.empty_cache()

    if world > 1:
        import torch.distributed as dist

        dist.barrier()
        dist.destroy_process_group()
        if rank != 0:
            del wrappers
            print(f"[e2e] rank {rank} done", flush=True)
            return None
    # what the run decided and saw, next to the checkpoint (E2E_QP_RESULT): the lr and eps with their sources, the steps,
    # the kept step, the held-out KL after each epoch, the ranks, where the rows and the teacher came from
    result = {
        "parent": os.path.abspath(ckpt),
        "teacher_model": os.path.abspath(args.teacher_model),
        "dataset": os.path.abspath(args.dataset),
        "nsamples": args.nsamples,
        "val_samples": args.val_samples,
        "loss_positions": args.loss_positions,
        "teacher": args.teacher,
        "teacher_cache": args.teacher_cache and os.path.abspath(args.teacher_cache),
        "policy": policy_record(policy),
        "steps": total_steps,
        "steps_per_epoch": steps_per_epoch,
        "kept_step": best_step,
        "held_out_kl": evals,
        "scale_change": moved,
        "world_size": world,
        "ckpt_layers": n_ckpt,
        "seconds": {"teacher": round(t_teacher, 1), "train": round(t_train, 1)},
    }
    save_ct(ckpt, output_dir, new_scales, result=result)
    if streamer is not None:  # the streamer, its model and its slots refer to each other, and a prefetch may still be
        # in flight: released as after filling the cache
        import gc

        torch.cuda.synchronize()
        streamer.lm, streamer.slots = None, {}
        h_teacher = None
        gc.collect()
        streamer.close()
        streamer = None
    del wrappers
    torch.cuda.empty_cache()
    return result


def save_ct(src: str, dst: str, scales: dict, result: dict | None = None) -> None:
    """Copy a compressed-tensors checkpoint, replacing weight_scale by the trained scales.

    The copy is filled in a directory of its own next to dst, checked (every tensor of the source is there with its
    shape and dtype, the trained scales are the ones written), given the run's result (RESULT_NAME) and only then
    renamed to dst. A run cut short leaves a hidden .<name>.partial-* directory and no dst.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    from auto_round.algorithms.quantization.e2e_qp.record import partial_dir, publish, write_json_atomic

    part = partial_dir(dst)
    os.makedirs(part)
    for path in glob.glob(os.path.join(src, "*")):
        # the parent's own result describes the parent, not this checkpoint
        if os.path.isfile(path) and not path.endswith(".safetensors") and os.path.basename(path) != RESULT_NAME:
            shutil.copy2(path, part)
    replaced = set()
    for path in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
        with safe_open(path, framework="pt") as f:
            meta = f.metadata()
            out = {}
            for key in f.keys():
                name = key[: -len(".weight_scale")] if key.endswith(".weight_scale") else None
                if name in scales:
                    replaced.add(name)
                out[key] = scales[name].to(f.get_tensor(key).dtype) if name in scales else f.get_tensor(key)
        save_file(out, os.path.join(part, os.path.basename(path)), metadata=meta)
        del out
    # a name that misses the checkpoint's keys would leave stage 1's scale in place without a word
    if replaced != set(scales):
        raise SystemExit(
            f"[e2e] save_ct: {len(set(scales) - replaced)} of {len(scales)} trained scales have no weight_scale in "
            f"{src} (e.g. {sorted(set(scales) - replaced)[:3]}); the attempt stays in {part}"
        )
    checked = 0
    for path in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
        with safe_open(path, framework="pt") as a, safe_open(
            os.path.join(part, os.path.basename(path)), framework="pt"
        ) as b:
            if set(a.keys()) != set(b.keys()):
                raise SystemExit(
                    f"[e2e] save_ct: {os.path.basename(path)} lost or gained tensors; the attempt stays in {part}"
                )
            for key in a.keys():
                sa, sb = a.get_slice(key), b.get_slice(key)
                if sa.get_shape() != sb.get_shape() or sa.get_dtype() != sb.get_dtype():
                    raise SystemExit(f"[e2e] save_ct: {key} changed shape or dtype; the attempt stays in {part}")
                name = key[: -len(".weight_scale")] if key.endswith(".weight_scale") else None
                if name in scales:
                    t = b.get_tensor(key)
                    if not torch.equal(t, scales[name].to(t.dtype)):
                        raise SystemExit(f"[e2e] save_ct: {key} is not the trained scale; the attempt stays in {part}")
                    checked += 1
    if result is not None:
        write_json_atomic(os.path.join(part, RESULT_NAME), {**result, "replaced_scales": len(replaced)})
    publish(part, dst)
    print(
        f"[e2e] wrote {dst}: {len(replaced)} weight_scale tensors replaced, {checked} read back and equal", flush=True
    )
