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
"""``auto_round rotate``: rotate the residual stream of a BF16 model once, before Block-AP and E2E-QP.

    auto_round rotate <BF16 model> --dataset <rows.npy> --output_dir <dir>
    auto_round quantize <dir> --alg_configs block_ap ...      auto_round refine ... --teacher_model <dir>

The output is a BF16 model with the same outputs. Dense Qwen3.5-architecture models (model_type qwen3_5) only.
"""

from __future__ import annotations

import argparse
import os


def _keep(text: str):
    if text == "auto":
        return "auto"
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"'auto' or a number of at least 1, got {text!r}")
    return value


def build_rotate_parser(*, prog: str = "auto_round rotate") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog, description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("model", nargs="?", default=None, help="The BF16 model (a local directory).")
    p.add_argument("--model", "--model_name", dest="model_name", default=None, help="Same as the positional model.")
    p.add_argument("--output_dir", required=True, help="Where the rotated BF16 model is written (must not exist).")
    p.add_argument(
        "--dataset",
        required=True,
        help="Token ids of calibration rows, as for quantize (.npy). 16 rows of 512 tokens show which coordinates of the "
        "residual stream hold the most energy.",
    )
    p.add_argument(
        "--keep",
        type=_keep,
        default=1,
        help="How many of the strongest coordinates stay out of the rotation. 'auto': the count with the least error of "
        "a few layers with rounded weights, for --bits, --asym and --group_size.",
    )
    p.add_argument("--bits", type=int, default=4, help="--keep auto: the bit width.")
    p.add_argument("--asym", action="store_true", help="--keep auto: asymmetric quantization.")
    p.add_argument("--group_size", type=int, default=128, help="--keep auto: the group size (-1: one group per row).")
    p.add_argument("--steps", type=int, default=150, help="Steps of the descent of the rotation.")
    p.add_argument("--seed", type=int, default=0, help="Random signs of the matrix the descent starts from.")
    p.add_argument("--device", default="cuda", help="Where the matrices are multiplied.")
    p.add_argument(
        "--low_gpu_mem_usage",
        action="store_true",
        help="Send the weights to the GPU one by one in every step instead of holding them there (bf16).",
    )
    return p


def run_rotate(argv=None) -> str:
    args = build_rotate_parser().parse_args(argv)
    model = args.model or args.model_name
    if not model or not os.path.isfile(os.path.join(model, "config.json")):
        raise SystemExit(f"auto_round rotate needs a local model directory, got {model}")
    if os.path.exists(args.output_dir):
        raise SystemExit(f"--output_dir {args.output_dir} exists")
    import torch
    from transformers import AutoConfig

    from auto_round.algorithms.quantization.e2e_qp.adapters import Qwen35DenseAdapter, resolve_adapter
    from auto_round.algorithms.transforms.residual_rotation import keep as K
    from auto_round.algorithms.transforms.residual_rotation import rotation as X
    from auto_round.eval.kld import load_sequences

    if not isinstance(resolve_adapter(model), Qwen35DenseAdapter):
        raise NotImplementedError("auto_round rotate: dense Qwen3.5-architecture models only")
    if X.rotation_id(model):
        raise SystemExit(f"{model} is rotated already")
    config = AutoConfig.from_pretrained(model)
    config = getattr(config, "text_config", config)
    config._attn_implementation = "sdpa"
    repeats, per_repeat, length, probed = 4, 4, 512, 8
    rows = [s["ids"][:length] for s in load_sequences(args.dataset) if len(s["ids"]) >= length]
    if len(rows) < repeats * per_repeat:
        raise SystemExit(f"{args.dataset}: {len(rows)} rows of at least {length} tokens, {repeats * per_repeat} needed")
    rows = rows[:: len(rows) // (repeats * per_repeat)][: repeats * per_repeat]

    tensors = X.load_tensors(model)
    layers = K.Layers(tensors, X.decoder_prefix(tensors), config, rows, torch.device(args.device))
    n = config.num_hidden_layers
    probe = sorted({int((i + 0.5) * n / probed) for i in range(probed)}) if args.keep == "auto" else ()
    share, saved = K.residual_energy(layers, probe)
    order = share.argsort(descending=True).tolist()
    print("[rotate] strongest coordinates: " + ", ".join(f"{i} ({float(share[i]):.1%})" for i in order[:8]), flush=True)
    count = args.keep
    if count == "auto":
        count = K.search_keep(layers, share, saved, args.bits, not args.asym, args.group_size, repeats=repeats)
    keep = sorted(order[:count])
    print(f"[rotate] not rotated: {keep}", flush=True)
    del layers, saved
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rotation = X.ResidualRotation(tensors, keep, args.device)
    R = rotation.full(rotation.learn(args.steps, args.seed, args.low_gpu_mem_usage, lambda s: print(s, flush=True)))
    X.write_model(rotation.apply(R), model, args.output_dir, R, keep)
    print(f"[rotate] {args.output_dir}: give it to quantize as the model and to refine as --teacher_model", flush=True)
    return args.output_dir
