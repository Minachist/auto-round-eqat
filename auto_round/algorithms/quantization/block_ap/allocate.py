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
"""``auto_round allocate``: the bit width of every linear of a dense model, chosen from short uniform runs of Block-AP.

    auto_round allocate <BF16 model> --bits 4 --dataset rows.npy --output layers.json --runs_dir out/short \\
        -- <the arguments of quantize for the full run>
    auto_round allocate out/w3 out/w4 out/w5 --ref_model <BF16 model> --dataset rows.npy --bits 4 --output layers.json
    torchrun --nproc_per_node=3 -m auto_round allocate ...      (several GPUs)

It needs one uniform run of ``auto_round quantize --alg_configs block_ap`` per bit width. The first form makes them,
with fewer rows and passes than the full run; the second form takes them as given. They only tell how large the error of
a linear is after the training (on Qwen3.5-4B 0.2 to 1.1 times its rounding error), and short runs are enough for that.
The result has the stored size of the uniform run of ``--bits`` and goes to ``quantize --layer_config``, for the full
run.

For a small error ``dW`` of the weights the KL divergence of the model's next-token distributions grows by

    ``1/2 E_y <G, dW>^2``,  ``G = d(-sum_t log p(y_t)) / dW`` for labels ``y`` drawn from the model itself,

so one backward pass per row gives the damage of every linear at every width. Linears that vLLM fuses into one take one
width and are scored together; the damages of the units are added up as if they were independent, and the best total at
the given size is found exactly.

That sum is too optimistic: in full runs of Qwen3.5-4B about half of the savings expected on the widened units were
there, and about 80% of the damage expected on the narrowed ones. Swaps with a small expected gain are therefore as
likely to do harm, and ``--moved`` keeps only the best ones: a cost per moved weight is raised until about that share
of the weights leaves the uniform width.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
from functools import reduce

import numpy as np
import torch

#: Projections that vLLM fuses into one, by their names inside a module: they need the same width.
_FUSED = (
    ("q_proj", "k_proj", "v_proj"),
    ("gate_proj", "up_proj"),
    ("in_proj_qkv", "in_proj_z"),
    ("in_proj_a", "in_proj_b"),
)


def fused_units(names: list[str]) -> list[list[int]]:
    """The indices of ``names`` in groups that take one width."""
    index = {name: i for i, name in enumerate(names)}
    units, seen = [], set()
    for name in names:
        if name in seen:
            continue
        parent, _, leaf = name.rpartition(".")
        group = next((g for g in _FUSED if leaf in g), (leaf,))
        members = [m for m in (f"{parent}.{x}" if parent else x for x in group) if m in index]
        seen.update(members)
        units.append([index[m] for m in members])
    return units


def stored_bits(shape, bits: int, group_size: int, sym: bool) -> int:
    """Bits of a linear in the checkpoint: the integers, a bf16 scale per group, and the zero points."""
    rows, columns = shape
    return rows * (columns * bits + math.ceil(columns / group_size) * (16 if sym else 16 + bits))


def cheapest(cost: np.ndarray, size: np.ndarray, budget: int) -> np.ndarray:
    """The option of every unit with the least total ``cost`` [units, options] whose total ``size`` (integers) is within
    ``budget``. Exact: dynamic programming over the size."""
    low = size.min(1)
    extra, room = size - low[:, None], budget - int(low.sum())
    if room < 0:
        raise ValueError("the size is below the smallest widths")
    step = reduce(math.gcd, (int(x) for x in extra.ravel() if x), 0) or 1
    extra, room = extra // step, room // step
    room = min(room, int(extra.max(1).sum()))
    best = np.zeros(room + 1)
    pick = np.zeros((len(cost), room + 1), np.int8)
    for u, costs in enumerate(cost):
        new = np.full(room + 1, np.inf)
        for o, c in enumerate(costs):
            e = int(extra[u, o])
            if e > room:
                continue
            total = best[: room + 1 - e] + c
            better = total < new[e:]
            new[e:][better] = total[better]
            pick[u, e:][better] = o
        best = new
    left, choice = int(np.argmin(best)), np.zeros(len(cost), int)
    for u in reversed(range(len(cost))):
        choice[u] = pick[u, left]
        left -= int(extra[u, choice[u]])
    return choice


def choose(damage: np.ndarray, size: np.ndarray, weights: np.ndarray, base: int, moved: float) -> np.ndarray:
    """The option of every unit: the least ``damage`` [units, options] at the size of option ``base`` for all of them,
    with about the share ``moved`` of the ``weights`` [units] at another option (or all swaps that pay, if fewer)."""
    share = weights / weights.sum()
    gain = (damage - damage[:, [base]]) / damage[:, base].sum()
    away = np.arange(damage.shape[1]) != base
    budget = int(size[:, base].sum())

    def solve(cost):
        return cheapest(gain + cost * away * share[:, None], size, budget)

    def distance(choice):
        return abs(share[choice != base].sum() - moved)

    best = solve(0.0)
    if share[best != base].sum() <= moved:
        return best
    low, high = 0.0, 8.0
    for _ in range(24):
        cost = (low + high) / 2
        choice = solve(cost)
        if distance(choice) < distance(best):
            best = choice
        if share[choice != base].sum() > moved:
            low = cost
        else:
            high = cost
    return best


class _Checkpoint:
    """The quantized linears of a uniform pack-quantized checkpoint, kept as integers and scales in host memory."""

    def __init__(self, path: str):
        import glob

        from safetensors import safe_open

        from auto_round.eval.kld import _layer_args, _unpacked, resolve_checkpoint

        self.path = resolve_checkpoint(path)
        with open(os.path.join(self.path, "config.json")) as f:
            config = json.load(f)["quantization_config"]
        files = {}
        for file in sorted(glob.glob(os.path.join(self.path, "*.safetensors"))):
            handle = safe_open(file, framework="pt")
            files.update(dict.fromkeys(handle.keys(), handle))
        names = sorted(k.removesuffix(".weight_packed") for k in files if k.endswith(".weight_packed"))
        formats = _layer_args(config, names)
        self.names = [n for n in names if ".layers." in n]
        found = {formats[n] for n in self.names}
        if len(found) != 1:
            raise ValueError(f"{self.path}: not a uniform checkpoint (formats {sorted(found)})")
        (self.format,) = found
        self.linears = {}
        for name in self.names:
            q, scale = _unpacked(lambda key: files[key].get_tensor(key), name, *self.format, "cpu")
            if q.abs().max() < 128:
                q = q.to(torch.int8)
            self.linears[name] = (q.pin_memory(), scale.pin_memory()) if torch.cuda.is_available() else (q, scale)

    def weight(self, name: str, device) -> torch.Tensor:
        """The quantized weight in bf16, as the model runs it."""
        q, scale = (t.to(device, non_blocking=True) for t in self.linears[name])
        scale = scale.repeat_interleave(self.format[1], dim=1)[:, : q.shape[1]]
        return (q.float() * scale).to(torch.bfloat16)


def _head_gradient(head, hidden: torch.Tensor, generator, chunk: int = 256) -> torch.Tensor:
    """``d(-sum_t log p(y_t)) / d hidden`` [tokens, hidden] for labels drawn from the model's own distributions."""
    from auto_round.eval.kld import project

    grads = []
    for part in hidden.split(chunk):
        prob = project(part, head.weight, head.bias).softmax(-1)
        label = torch.multinomial(prob, 1, generator=generator)
        grads.append((prob.scatter_add_(1, label, -torch.ones_like(prob[:, :1]))).to(head.weight.dtype) @ head.weight)
    return torch.cat(grads)


def row_scores(model, checkpoints: list, seqs: list[dict], seed: int = 1, log=None) -> tuple[np.ndarray, np.ndarray]:
    """``<G, dW>`` of every row, checkpoint and linear [rows, checkpoints, linears], and the measured positions of the
    rows. ``seqs`` are :func:`auto_round.eval.kld.load_sequences`' rows, with their ``index`` in the file."""
    from auto_round.eval.kld import decoder

    text, head, names = decoder(model), model.get_output_embeddings(), checkpoints[0].names
    device = text.embed_tokens.weight.device
    for param in model.parameters():
        param.requires_grad_(False)
    scores = np.zeros((len(seqs), len(checkpoints), len(names)))
    sums = torch.zeros(len(checkpoints), len(names), dtype=torch.float64, device=device)

    def watch(i, name):
        def hook(module, args, out):
            x = args[0].detach()

            def add(grad):
                g = grad.reshape(-1, grad.shape[-1]).float().T @ x.reshape(-1, x.shape[-1]).float()
                for k, checkpoint in enumerate(checkpoints):
                    error = checkpoint.weight(name, g.device).float() - module.weight.float()
                    sums[k, i] += (g * error).sum().double()

            out.register_hook(add)

        return hook

    handles = [model.get_submodule(name).register_forward_hook(watch(i, name)) for i, name in enumerate(names)]
    start = time.time()
    try:
        for r, seq in enumerate(seqs):
            ids, first = seq["ids"].to(device), int(seq["score_from"])
            if len(ids) - 1 <= first:
                continue
            sums.zero_()
            generator = torch.Generator(device=device).manual_seed(seed * 1_000_003 + seq["index"])
            inputs = text.embed_tokens(ids[None]).detach().requires_grad_(True)
            with torch.enable_grad():
                hidden = text(inputs_embeds=inputs, use_cache=False).last_hidden_state
            grad = torch.zeros_like(hidden)
            grad[0, first : len(ids) - 1] = _head_gradient(head, hidden[0, first : len(ids) - 1].detach(), generator)
            hidden.backward(grad)
            del hidden, grad, inputs
            scores[r] = sums.cpu().numpy()
            if log and r + 1 in (1, len(seqs)):
                log(f"[allocate] {r + 1} of {len(seqs)} rows, {time.time() - start:.0f} s")
    finally:
        for handle in handles:
            handle.remove()
    return scores, np.array([max(0, len(s["ids"]) - 1 - int(s["score_from"])) for s in seqs])


def quantize_command(model: str, arguments: list[str], *extra: str) -> list[str]:
    """The arguments of ``auto_round`` for a Block-AP run: the user's, then ``extra`` (the last of two counts)."""
    return ["quantize", model, "--alg_configs", "block_ap", "--format", "llm_compressor", *arguments, *extra]


def short_runs(args, arguments: list[str], widths: list[int]) -> list[str]:
    """Make the uniform runs ``<runs_dir>/w<bits>`` and return their directories. A run with the same arguments that is
    there already is taken as it is. Every rank of ``torchrun`` starts its rank of the runs."""
    rank, commands = int(os.environ.get("RANK", "0")), {}
    for bits in widths:
        output = os.path.join(args.runs_dir, f"w{bits}")
        short = ("--nsamples", str(args.run_nsamples), "--bap_epochs", str(args.run_epochs), "--bits", str(bits))
        command = quantize_command(args.models[0], arguments, *short, "--output_dir", output)
        done = None
        if os.path.exists(output + ".json"):
            with open(output + ".json") as f:
                done = json.load(f)
        if os.path.exists(output) and done != command:
            raise SystemExit(
                f"auto_round allocate: {output} is unfinished or from other arguments; delete it or change --runs_dir"
            )
        commands[output] = None if done == command and os.path.exists(output) else command
    os.makedirs(args.runs_dir, exist_ok=True)
    for i, (output, command) in enumerate(commands.items()):
        if command is None:
            continue
        env = dict(os.environ)
        if int(env.get("WORLD_SIZE", "1")) > 1:  # the run has a rendezvous of its own, next to torchrun's
            env.update(MASTER_PORT=str(int(env["MASTER_PORT"]) + 1 + i), TORCHELASTIC_USE_AGENT_STORE="False")
        if rank == 0:
            print(f"[allocate] auto_round {shlex.join(command)}", flush=True)
        code = subprocess.run([sys.executable, "-m", "auto_round", *command], env=env, check=False).returncode
        if code != 0:
            raise SystemExit(f"auto_round allocate: the run for {output} failed (exit code {code})")
        if rank == 0:
            with open(output + ".json", "w") as f:
                json.dump(command, f)
    return list(commands)


def _measure(args, checkpoints: list) -> dict | None:
    """The scores of ``--nsamples`` rows, shared by the ranks (on rank 0, None on the others)."""
    from auto_round.eval.kld import load_model, load_sequences, parse_device_map

    seqs = load_sequences(args.dataset, args.nsamples)
    if len(seqs) < args.nsamples:
        raise SystemExit(f"auto_round allocate: --nsamples {args.nsamples}, but {args.dataset} has {len(seqs)} rows")
    seqs = [{**s, "index": i} for i, s in enumerate(seqs)]
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    device = os.environ["LOCAL_RANK"] if world > 1 else parse_device_map(args.device_map)
    model = load_model(args.ref_model, device)
    log = (lambda text: print(text, flush=True)) if rank == 0 else None
    scores, tokens = row_scores(model, checkpoints, seqs[rank::world], args.seed, log)
    if world > 1:
        import torch.distributed as dist

        parts = [None] * world
        dist.init_process_group("gloo")
        dist.all_gather_object(parts, (scores, tokens))
        dist.destroy_process_group()
        scores, tokens = (np.concatenate(p) for p in zip(*parts))
    return {"scores": scores, "tokens": tokens} if rank == 0 else None


def _source(args, checkpoints: list) -> str:
    """What a file of scores was measured from; it is used again only when this is the same."""
    return json.dumps(
        {
            "checkpoints": [c.path if isinstance(c, _Checkpoint) else c for c in checkpoints],
            "ref_model": args.ref_model,
            "dataset": os.path.abspath(args.dataset),
            "nsamples": args.nsamples,
            "seed": args.seed,
        }
    )


def allocate(
    names: list[str], shapes: list, formats: list[tuple], scores: np.ndarray, bits: int, moved: float, log=print
):
    """The layer config ``{name: {"bits", "group_size", "sym"}}`` from the scores of :func:`row_scores`, ``formats``
    being the checkpoints' ``(bits, group_size, sym)``."""
    base = [f[0] for f in formats].index(bits)
    units = fused_units(names)
    damage = np.stack([(scores[:, :, u].sum(2) ** 2).sum(0) for u in units])
    size = np.array([[sum(stored_bits(shapes[i], *f) for i in u) for f in formats] for u in units], dtype=np.int64)
    weights = np.array([sum(shapes[i][0] * shapes[i][1] for i in u) for u in units], dtype=np.int64)
    choice = choose(damage, size, weights, base, moved)
    rows = np.arange(len(units))
    left = weights[choice != base].sum() / weights.sum()
    log(
        f"[allocate] {len(names)} linears in {len(units)} units: {left:.1%} of the weights leave W{bits}, size "
        f"{size[rows, choice].sum() / size[:, base].sum():.4f} and expected damage "
        f"{damage[rows, choice].sum() / damage[:, base].sum():.3f} of the uniform W{bits}"
    )
    kinds = [names[u[0]].rpartition(".")[2] for u in units]
    for o, (width, group_size, _sym) in enumerate(formats):
        if o != base:
            count = {k: sum(kinds[i] == k and choice[i] == o for i in rows) for k in sorted(set(kinds))}
            listed = ", ".join(f"{n} {k}" for k, n in count.items() if n) or "none"
            log(f"[allocate]   W{width} g{group_size}, {weights[choice == o].sum() / weights.sum():.1%}: {listed}")
    chosen = {names[i]: formats[o] for u, o in zip(units, choice) for i in u}
    return {n: {"bits": chosen[n][0], "group_size": chosen[n][1], "sym": chosen[n][2]} for n in names}


def build_allocate_parser(*, prog: str = "auto_round allocate") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog, description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument(
        "models",
        nargs="+",
        help="The BF16 model, with --runs_dir; or uniform Block-AP checkpoints that are there already, a width each "
        "(or the directories quantize wrote them in), with --ref_model.",
    )
    p.add_argument("--ref_model", default=None, help="The BF16 model the given checkpoints were quantized from.")
    p.add_argument(
        "--dataset",
        required=True,
        help="Token ids that no training run sees, one sample per row (as for eval --kld_dataset; with prompt lengths "
        "only the responses count).",
    )
    p.add_argument("--nsamples", type=int, default=512, help="Rows to score (the first ones).")
    p.add_argument("--bits", type=int, required=True, help="The result has the size of a uniform run of this width.")
    p.add_argument("--moved", type=float, default=0.1, help="About this share of the weights gets another width.")
    p.add_argument("--output", required=True, help="The .json to write, for quantize --layer_config.")
    p.add_argument("--scores", default=None, help="A .npz to keep the scores in; a later run reads them from it.")
    p.add_argument("--device_map", default="0", help="The device (torchrun: every rank takes its own GPU).")
    p.add_argument("--seed", type=int, default=1, help="Seed of the drawn labels.")
    g = p.add_argument_group(
        "Uniform runs",
        "Made here from the BF16 model. After a '--' follow the arguments of quantize for the full run; the rows, the "
        "passes and the width are replaced.",
    )
    g.add_argument("--runs_dir", default=None, help="Where the runs are written, to w<bits>. Finished ones are kept.")
    g.add_argument(
        "--widths", default=None, help="Bit widths to choose from, as 3,4,5 (default: --bits and its neighbors)."
    )
    g.add_argument("--run_nsamples", type=int, default=512, help="Rows of a run.")
    g.add_argument("--run_epochs", type=int, default=2, help="Passes of a run over its rows.")
    return p


def run_allocate(argv=None) -> dict | None:
    """``auto_round allocate``; the layer config (also written to ``--output``) on rank 0, None on the others."""
    from auto_round.algorithms.quantization.e2e_qp.adapters import resolve_adapter
    from auto_round.eval.kld import resolve_checkpoint

    parser = build_allocate_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    split = argv.index("--") if "--" in argv else len(argv)
    args, arguments = parser.parse_args(argv[:split]), argv[split + 1 :]
    if not 0 < args.moved <= 1:
        parser.error("give 0 < --moved <= 1")
    if args.runs_dir:
        taken = {"--bits", "--output_dir", "--layer_config"} & {a.split("=")[0] for a in arguments}
        if len(args.models) != 1 or args.ref_model or taken:
            parser.error(
                "--runs_dir takes one BF16 model, no --ref_model, and none of --bits, --output_dir and "
                "--layer_config after the '--'"
            )
        widths = [args.bits - 1, args.bits, args.bits + 1]
        if args.widths:
            widths = sorted({int(b) for b in args.widths.split(",")})
        if args.bits not in widths or len(widths) < 2:
            parser.error(f"--widths must hold --bits {args.bits} and another width")
        args.ref_model = args.models[0]
        resolve_adapter(args.ref_model)  # dense models only
        paths = short_runs(args, arguments, widths)
    else:
        if len(args.models) < 2 or not args.ref_model or arguments or args.widths:
            parser.error("give the BF16 model and --runs_dir, or at least two checkpoints and --ref_model")
        resolve_adapter(args.ref_model)
        paths = args.models
    paths = [os.path.abspath(resolve_checkpoint(c)) for c in paths]
    data = None
    if args.scores and os.path.exists(args.scores):
        with np.load(args.scores) as f:
            data = {k: f[k] for k in f.files}
        if str(data["source"]) != _source(args, paths):
            raise SystemExit(f"auto_round allocate: {args.scores} holds the scores of other inputs")
    else:
        checkpoints = [_Checkpoint(c) for c in paths]
        widths = [c.format[0] for c in checkpoints]
        if len(set(widths)) != len(widths) or args.bits not in widths:
            parser.error(f"the checkpoints must have different widths, one of them --bits {args.bits} (found {widths})")
        if any(c.names != checkpoints[0].names for c in checkpoints):
            raise SystemExit("auto_round allocate: the checkpoints do not quantize the same linears")
        data = _measure(args, checkpoints)
        if data is not None:
            data["names"] = np.array(checkpoints[0].names)
            data["shapes"] = np.array([checkpoints[0].linears[n][0].shape for n in checkpoints[0].names])
            data["formats"] = np.array([c.format for c in checkpoints], dtype=np.int64)
            if args.scores:
                with open(args.scores, "wb") as f:
                    np.savez(f, source=_source(args, checkpoints), **data)
    if data is None or int(os.environ.get("RANK", "0")) != 0:
        return None
    formats = [(int(b), int(g), bool(s)) for b, g, s in data["formats"]]
    if args.bits not in [f[0] for f in formats]:
        parser.error(f"no checkpoint of --bits {args.bits}")
    names, shapes = [str(n) for n in data["names"]], [(int(r), int(c)) for r, c in data["shapes"]]
    config = allocate(names, shapes, formats, data["scores"], args.bits, args.moved)
    with open(args.output, "w") as f:
        json.dump(config, f, indent=1)
    print(f"[allocate] wrote {args.output}. The full run:", flush=True)
    full = quantize_command(
        args.ref_model, arguments or ["..."], "--bits", str(args.bits), "--layer_config", args.output
    )
    print(f"[allocate] auto_round {shlex.join(full)} --output_dir ...", flush=True)
    return config
