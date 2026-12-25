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
"""``auto_round refine``: EfficientQAT's stage 2 (E2E-QP) on a quantized checkpoint.

    auto_round refine <checkpoint> --teacher_model <BF16 model> --dataset <rows.npy> --output_dir <dir> [...]
    torchrun --nproc-per-node=3 -m auto_round refine ...      (several GPUs; set NCCL_P2P_LEVEL etc. as for quantize)

The input is a pack-quantized compressed-tensors checkpoint (e.g. ``auto_round quantize --alg_configs block_ap
--format llm_compressor``); the output is a copy of it with the trained scales, written to --output_dir exactly.
"""

from __future__ import annotations

import argparse
import dataclasses

from auto_round.algorithms.quantization.e2e_qp.config import LOSS_POSITIONS, SCALE_MODES, TEACHERS, E2EQPConfig


def _lr(text: str):
    if text.strip().lower() == "auto":
        return "auto"
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"a number or 'auto', got {text!r}") from None


def _ckpt_layers(text: str):
    if text == "all":
        return "all"
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'all' or a number, got {text!r}") from None


def build_refine_parser(*, prog: str = "auto_round refine") -> argparse.ArgumentParser:
    d = E2EQPConfig(teacher_model="", dataset="")
    p = argparse.ArgumentParser(
        prog=prog, description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument(
        "model", nargs="?", default=None, help="The quantized checkpoint (or the directory quantize wrote it in)."
    )
    p.add_argument("--model", "--model_name", dest="model_name", default=None, help="Same as the positional model.")
    p.add_argument("--teacher_model", required=True, help="The BF16 model the checkpoint was quantized from.")
    p.add_argument(
        "--dataset",
        required=True,
        help="Token ids, one sample per row: a .npy [N, L] (<file>_len.npy: the real lengths of padded rows) "
        "or, for Qwen4-MoE, a .npz (input_ids, lengths, prompt_lens, heldout).",
    )
    p.add_argument("--output_dir", default=None, help="Where the refined checkpoint is written (must not exist).")
    g = p.add_argument_group("Training")
    g.add_argument("--nsamples", type=int, default=d.nsamples, help="Rows used, the held-out ones included.")
    g.add_argument(
        "--val_samples",
        type=int,
        default=None,
        help="Rows held out; their KL is measured each epoch (default: dense 16, Qwen4-MoE 30).",
    )
    g.add_argument(
        "--val_from_rows",
        action="store_true",
        help="Hold out the rows the .npz marks heldout (Qwen4-MoE) instead of --val_samples random ones.",
    )
    g.add_argument(
        "--epochs", type=int, default=None, help="Passes over the training rows (default: dense 4, Qwen4-MoE 1)."
    )
    g.add_argument("--max_steps", type=int, default=d.max_steps, help="Stop after this many updates.")
    g.add_argument("--accum", type=int, default=None, help="Rows per optimizer update (default: dense 8, Qwen4-MoE 9).")
    g.add_argument(
        "--lr",
        type=_lr,
        default=None,
        help="AdamW lr of the scales: a number or 'auto' (the measured lr of each bit width; the default with "
        "--mode log). Default with --mode abs: 1e-5.",
    )
    g.add_argument("--lr_bits", default=d.lr_bits, help="BITS:LR[,...]: the lr of these bit widths.")
    g.add_argument("--mode", choices=SCALE_MODES, default=d.mode, help="Train the log of the scale or the scale.")
    g.add_argument(
        "--min_lr_factor", type=float, default=d.min_lr_factor, help="The cosine schedule ends at lr / this."
    )
    g.add_argument(
        "--grad_share",
        type=float,
        default=d.grad_share,
        help="Compute the scale gradients of the linears from this share of the tokens, drawn in proportion to their "
        "part in it (e.g. 0.25; the routed experts of a MoE take all of theirs).",
    )
    g.add_argument("--clip_grad", type=float, default=d.clip_grad, help="Max gradient norm (<= 0: off).")
    g.add_argument("--adam_eps", type=float, default=d.adam_eps, help="AdamW eps (default 1e-8).")
    g.add_argument(
        "--select",
        choices=["last", "best"],
        default=d.select,
        help="Kept scales: the last update's (default) or the lowest held-out KL's.",
    )
    g.add_argument(
        "--val_every",
        type=int,
        default=None,
        help="Also measure the held-out KL every N updates (default: dense 0 = per epoch, Qwen4-MoE 24).",
    )
    g.add_argument(
        "--loss_positions",
        choices=LOSS_POSITIONS,
        default=None,
        help="Positions in the KL: all, or the response only (prompt lengths: <file>_meta.json or the .npz) "
        "(default: dense all, Qwen4-MoE response).",
    )
    g.add_argument("--calib_lens", default=d.calib_lens, help="'auto' (<file>_len.npy), 'none' or a path.")
    g.add_argument("--calib_meta", default=d.calib_meta, help="'auto' (<file>_meta.json) or a path.")
    g.add_argument("--seed", type=int, default=d.seed, help="Order of the rows.")
    g.add_argument(
        "--log_every",
        type=int,
        default=None,
        help="Print the train KL every N updates (default: dense 100, Qwen4-MoE 10).",
    )
    m = p.add_argument_group("Memory (chosen by the user; a run that does not fit fails with out of memory)")
    m.add_argument(
        "--teacher",
        choices=TEACHERS,
        default=d.teacher,
        help="ram: the teacher's states on the host (one GPU); online: the BF16 model on each GPU; stream: "
        "its layers streamed from page-locked host memory.",
    )
    m.add_argument(
        "--teacher_cache",
        default=d.teacher_cache,
        help="Directory of an int8 cache of the teacher's states (filled first when rows are missing).",
    )
    m.add_argument("--cache_batch", type=int, default=d.cache_batch, help="Rows per teacher pass while filling it.")
    m.add_argument("--cache_only", action="store_true", help="Fill the teacher cache and stop.")
    m.add_argument(
        "--teacher_chunk_gib",
        type=float,
        default=d.teacher_chunk_gib,
        help="Qwen4-MoE: fill the teacher cache in chunks of rows whose hidden states fit this many GiB per "
        "rank (0: all rows at once).",
    )
    m.add_argument("--student_from_ct", action="store_true", help="Build the student from the checkpoint alone.")
    m.add_argument("--embed_on_host", action="store_true", help="Look the student's embeddings up on the host.")
    m.add_argument(
        "--ckpt_layers",
        type=_ckpt_layers,
        default=d.ckpt_layers,
        help="Decoder layers (from the first) that recompute activations in the backward: 'all' or N.",
    )
    m.add_argument(
        "--micro_tokens",
        type=int,
        default=d.micro_tokens,
        help="Qwen4-MoE and Mistral 5: join the rows of an update into forwards of up to this many tokens "
        "(0: one row each).",
    )
    m.add_argument(
        "--stash_on_host",
        action="store_true",
        help="Qwen4-MoE and Mistral 5: keep the layers' inputs for the backward in host memory instead of on the GPU.",
    )
    m.add_argument("--kl_chunk", type=int, default=d.kl_chunk, help="Positions per chunk of the KL.")
    m.add_argument(
        "--fused_norm",
        action=argparse.BooleanOptionalAction,
        default=d.fused_norm,
        help="Run the RMSNorms with Block-AP's fused kernels (block_ap.norm_kernels).",
    )
    return p


def run_refine(argv=None) -> dict | None:
    args = build_refine_parser().parse_args(argv)
    model = args.model or args.model_name
    if model is None:
        raise SystemExit("auto_round refine: give the quantized checkpoint")
    if not args.cache_only and not args.output_dir:
        raise SystemExit("auto_round refine: give --output_dir (or --cache_only)")
    fields = {f.name for f in dataclasses.fields(E2EQPConfig)}
    config = E2EQPConfig(**{k: v for k, v in vars(args).items() if k in fields})
    from auto_round.algorithms.quantization.e2e_qp.refine import refine_and_save

    return refine_and_save(model, config, args.output_dir)
