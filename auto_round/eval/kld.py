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
"""Full-vocabulary KL divergence of a quantized checkpoint to its reference model, on files of token ids.

    auto_round eval <quantized checkpoint> --ref_model <BF16 model> --kld_dataset val=eval-val.npy test=eval-test.npy
        [--kld_cache DIR] [--kld_output result.json]

The reference and the candidate are never in memory together. The reference runs first and keeps, at the measured
positions, the hidden state its output head reads (bf16, as the forward pass produced it); then the checkpoint is
written over the model and the candidate runs. KL(P_ref || P_candidate) at each position comes from the two heads'
fp32 logits (the bf16 head matmul with an fp32 output) and fp32 log-softmaxes over the whole vocabulary, in chunks of
256 positions. With ``--kld_cache DIR`` the reference states are kept in DIR/<label>/ and a later run on the same
reference and data reads them instead of running the reference again; without it they stay in host memory.

A dataset is a .npy of token ids [N, L], one sequence per row, or a .npz with ``input_ids`` [N, L] and ``lengths``
(optionally ``prompt_lens``, ``ids``, ``groups``). With prompt lengths (the .npz's, or ``<file>_meta.json`` next to a
.npy: [{len, prompt_len, id, group}] per row) only each row's response is measured, the positions whose next token is a
response token (prompt_len - 1 .. len - 2); otherwise every real position that predicts a next token (``<file>_len.npy``
holds the real lengths of padded .npy rows).

Dense models load through transformers (``--device_map``: a device, or a JSON module -> device map, inline or a file);
the candidate is the same model with each pack-quantized linear dequantized ((q - zero point) * scale in fp32, then
bf16) and every other tensor of the checkpoint copied. Qwen4-MoE runs through its own streamed reference and
expert-parallel student under torchrun (auto_round.algorithms.quantization.e2e_qp.qwen4_moe).

Reported per dataset: the token mean (over measured positions), the row mean, the mean over groups of the row means
(group_equal_mean, with groups), per-group figures, top-1 agreement and both models' NLL, quantiles of the per-token KL,
and a per-row list (id, group, positions, kl).
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re

import numpy as np
import torch
import torch.nn.functional as F

STATES_FORMAT = "bf16-scored-states"


class KLDAccumulator:
    """Per-row KL (and, from per-token values, top-1 agreement and NLL); summary() gives the dataset's figures."""

    def __init__(self):
        self.rows: list[dict] = []
        self.per_token: list[np.ndarray] = []
        self.n_nonfinite = 0
        self.n_negative = 0
        self.min_kl = math.inf

    def add_sequence(self, seq_id, group, kl, top1_match=None, nll_q=None, nll_p=None) -> None:
        """One row from its per-token KL (and optionally per-token top-1 matches and NLLs)."""
        kl64 = kl.to(torch.float64)
        finite = torch.isfinite(kl64)
        n_bad = int((~finite).sum().item())
        self.n_nonfinite += n_bad
        self.n_negative += int(((kl64 < 0) & finite).sum().item())
        if finite.any():
            self.min_kl = min(self.min_kl, float(kl64[finite].min().item()))
        n = int(kl64.numel()) - n_bad
        total = float(kl64[finite].sum().item())
        row = {
            "id": str(seq_id),
            "group": str(group),
            "positions": n,
            "kl": total / n if n else float("nan"),
            "sum_kl": total,
            "n_nonfinite": n_bad,
        }
        if top1_match is not None:
            row["top1"] = int(top1_match.sum().item())
            row["sum_nll_q"] = float(nll_q.to(torch.float64).sum().item())
            row["sum_nll_p"] = float(nll_p.to(torch.float64).sum().item())
        self.rows.append(row)
        self.per_token.append(kl64.to(torch.float32).cpu().numpy().astype(np.float16))

    def add_row(self, seq_id, group, positions: int, kl: float) -> None:
        """One row from its mean KL over ``positions`` measured positions (a scorer that reduces rows itself)."""
        self.rows.append({"id": str(seq_id), "group": str(group), "positions": int(positions), "kl": float(kl)})

    def summary(self) -> dict:
        rows = self.rows
        if not rows:
            return {"n_rows": 0}
        n_tok = sum(r["positions"] for r in rows)
        total = sum(r["sum_kl"] if "sum_kl" in r else r["kl"] * r["positions"] for r in rows)
        out = {
            "n_rows": len(rows),
            "n_tokens": n_tok,
            "token_mean": total / n_tok if n_tok else float("nan"),
            "row_mean": float(np.mean([r["kl"] for r in rows])),
        }
        groups = sorted({r["group"] for r in rows})
        by_group = {}
        for g in groups:
            rs = [r for r in rows if r["group"] == g]
            pos = sum(r["positions"] for r in rs)
            d = {
                "rows": len(rs),
                "positions": pos,
                "row_mean": float(np.mean([r["kl"] for r in rs])),
                "token_mean": (
                    sum(r["sum_kl"] if "sum_kl" in r else r["kl"] * r["positions"] for r in rs) / pos
                    if pos
                    else float("nan")
                ),
            }
            if all("top1" in r for r in rs):
                d["top1_agreement"] = sum(r["top1"] for r in rs) / pos if pos else float("nan")
            by_group[g] = d
        out["group_equal_mean"] = float(np.mean([v["row_mean"] for v in by_group.values()]))
        out["by_group"] = by_group
        if all("top1" in r for r in rows) and n_tok:
            out["top1_agreement"] = sum(r["top1"] for r in rows) / n_tok
            out["nll_candidate"] = sum(r["sum_nll_q"] for r in rows) / n_tok
            out["nll_reference"] = sum(r["sum_nll_p"] for r in rows) / n_tok
            out["ppl_candidate"] = math.exp(out["nll_candidate"]) if np.isfinite(out["nll_candidate"]) else None
            out["ppl_reference"] = math.exp(out["nll_reference"]) if np.isfinite(out["nll_reference"]) else None
        if self.per_token:
            out.update(
                {
                    "n_nonfinite": self.n_nonfinite,
                    "n_negative_kl": self.n_negative,
                    "min_kl": None if self.min_kl is math.inf else self.min_kl,
                }
            )
            token_kl = np.concatenate([p.astype(np.float64) for p in self.per_token])
            if token_kl.size:
                out["median_kld"] = float(np.median(token_kl))
                out["p90_kld"] = float(np.percentile(token_kl, 90))
                out["p99_kld"] = float(np.percentile(token_kl, 99))
                out["max_kld"] = float(np.max(token_kl))
        out["per_row"] = rows
        return out


def parse_datasets(specs) -> dict[str, str]:
    """["LABEL=PATH" | "PATH", ...] -> {label: path} (a bare path is labelled by its file name)."""
    out = {}
    for spec in specs:
        label, sep, path = spec.partition("=")
        if not sep:
            label, path = os.path.splitext(os.path.basename(spec))[0], spec
        if label in out:
            raise ValueError(f"--kld_dataset: the label {label!r} is given twice")
        out[label] = path
    return out


def dataset_files(path: str) -> list[str]:
    """The files a dataset is read from (the token ids and the side files that exist)."""
    if path.endswith(".npz"):
        return [path]
    stem = path.removesuffix(".npy")
    return [path] + [p for p in (stem + "_meta.json", stem + "_len.npy") if os.path.exists(p)]


def load_sequences(path: str, limit: int | None = None) -> list[dict]:
    """The sequences of a token-id file: ids (real length), seq_id, domain, score_from (see the module doc)."""
    seqs = []
    if path.endswith(".npz"):
        z = np.load(path, allow_pickle=False)
        ids, lens = z["input_ids"], z["lengths"].astype(np.int64)
        prompt = z["prompt_lens"].astype(np.int64) if "prompt_lens" in z.files else None
        names = [str(x) for x in z["ids"]] if "ids" in z.files else [str(i) for i in range(ids.shape[0])]
        groups = [str(x) for x in z["groups"]] if "groups" in z.files else ["all"] * ids.shape[0]
        for i in range(ids.shape[0]):
            n = int(lens[i])
            seqs.append(
                {
                    "ids": torch.tensor(ids[i, :n].astype(np.int64)),
                    "seq_id": names[i],
                    "domain": groups[i],
                    "score_from": int(prompt[i]) - 1 if prompt is not None else 0,
                }
            )
        return seqs[:limit] if limit else seqs
    ids = np.load(path)
    stem = path.removesuffix(".npy")
    meta_path, lens_path = stem + "_meta.json", stem + "_len.npy"
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        for i, m in enumerate(meta):
            n, p = int(m["len"]), int(m["prompt_len"])
            seqs.append(
                {
                    "ids": torch.tensor(ids[i, :n].astype(np.int64)),
                    "seq_id": m.get("id", str(i)),
                    "domain": m.get("group", "all"),
                    "score_from": p - 1,
                }
            )
    else:
        lens = np.load(lens_path).astype(np.int64) if os.path.exists(lens_path) else None
        for i in range(ids.shape[0]):
            n = int(lens[i]) if lens is not None else ids.shape[1]
            seqs.append(
                {"ids": torch.tensor(ids[i, :n].astype(np.int64)), "seq_id": str(i), "domain": "all", "score_from": 0}
            )
    return seqs[:limit] if limit else seqs


def parse_device_map(device_map):
    """--device_map: a device ("0", "cuda:1", "cpu"), a JSON object of module -> device, or a .json file holding one."""
    if isinstance(device_map, str):
        text = device_map.strip()
        if text.startswith("{"):
            return json.loads(text)
        if text.endswith(".json") and os.path.isfile(text):
            with open(text) as f:
                return json.load(f)
    return device_map


def load_model(path: str, device_map):
    """The model in bf16 without its vision tower (the class its config names)."""
    import transformers
    from transformers import AutoConfig

    cls = getattr(transformers, AutoConfig.from_pretrained(path).architectures[0])
    # use_kernels=False: loaded on the GPUs (device_map), the model would otherwise run kernels fetched from the Hub
    # in place of its own RMSNorms, gated norm and SiLU
    if isinstance(device_map, str) and (device_map.isdigit() or device_map.startswith(("cuda", "cpu", "xpu"))):
        model = cls.from_pretrained(path, dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
        if hasattr(getattr(model, "model", None), "visual"):
            del model.model.visual
        model = model.to(f"cuda:{device_map}" if device_map.isdigit() else device_map)
    else:
        model = cls.from_pretrained(
            path, dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map=device_map, use_kernels=False
        )
        if hasattr(getattr(model, "model", None), "visual"):
            del model.model.visual
    model.eval()
    return model


def decoder(model):
    """The text decoder (embedding, layers, final norm) whose last hidden state the head reads."""
    inner = model.model
    return getattr(inner, "language_model", None) or inner


def _layer_args(qcfg: dict, names) -> dict:
    """{name: (bits, group_size, sym)} from the config groups (exact name, then re: pattern, then the class)."""
    exact, patterns, by_class = {}, [], None
    for group in qcfg["config_groups"].values():
        w = group["weights"]
        a = (int(w["num_bits"]), int(w["group_size"]), bool(w["symmetric"]))
        for t in group.get("targets") or []:
            if t.startswith("re:"):
                patterns.append((re.compile(t[3:]), a))
            elif "." in t:
                exact[t] = a
            else:
                by_class = a
    out = {}
    for name in names:
        hit = exact.get(name) or next((a for p, a in patterns if p.match(name)), None) or by_class
        if hit is None:
            raise ValueError(f"{name}: no config group targets it")
        out[name] = hit
    return out


def _unpacked(get, name: str, bits: int, group_size: int, sym: bool, device) -> tuple[torch.Tensor, torch.Tensor]:
    """(the integers less their zero points [out, in] int16, the scales [out, groups] fp32) of a pack-quantized linear,
    ``get`` reading a tensor of the checkpoint by its key."""
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

    shape = torch.Size(get(name + ".weight_shape").tolist())
    scale = get(name + ".weight_scale").to(device, torch.float32)
    q = unpack_from_int32(get(name + ".weight_packed").to(device), bits, shape).to(torch.int16)
    if not sym:
        zp = unpack_from_int32(
            get(name + ".weight_zero_point").to(device), bits, (shape[0], scale.shape[-1]), packed_dim=0
        )
        q = q - zp.to(torch.int16).repeat_interleave(group_size, dim=1)[:, : shape[1]]
    return q, scale


@torch.no_grad()
def apply_checkpoint(model, ckpt: str) -> dict:
    """Write a pack-quantized compressed-tensors checkpoint over model in place. Every quantized linear of the
    checkpoint must land on a parameter of the model (one left out would score the reference's weight)."""
    from safetensors import safe_open

    with open(os.path.join(ckpt, "config.json")) as f:
        qcfg = json.load(f)["quantization_config"]
    files = sorted(glob.glob(os.path.join(ckpt, "*.safetensors")))
    where = {}
    for path in files:
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                where[key] = path
    names = sorted(k[: -len(".weight_packed")] for k in where if k.endswith(".weight_packed"))
    layer_args = _layer_args(qcfg, names)
    head = getattr(model, "lm_head", None)
    tied = head is not None and head.weight is model.get_input_embeddings().weight
    if tied and any(k.startswith("lm_head.weight") for k in where):
        # a model that ties the head to the embedding, a checkpoint with a head of its own (auto_round rotate)
        head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=False)
    params = dict(model.named_parameters())
    missing = [n for n in names if n + ".weight" not in params]
    if missing:
        raise ValueError(f"{ckpt}: {len(missing)} quantized linears have no parameter in the model, e.g. {missing[:3]}")
    handles = {p: safe_open(p, framework="pt") for p in files}

    def get(key):
        return handles[where[key]].get_tensor(key)

    consumed, n_q, n_copy, skipped = set(), 0, 0, []
    for name in names:
        bits, gs, sym = layer_args[name]
        target = params[name + ".weight"]
        if target.device.type == "meta":
            raise ValueError(f"{name}: the model holds it on the meta device (offloaded); place it on a device")
        dev = target.device
        q, scale = _unpacked(get, name, bits, gs, sym, dev)
        w = q.to(torch.float32) * scale.repeat_interleave(gs, dim=1)[:, : q.shape[1]]
        if w.shape != target.shape:
            raise ValueError(f"{name}: dequantized {tuple(w.shape)} vs model {tuple(target.shape)}")
        target.copy_(w.to(target.dtype))
        consumed.update(name + s for s in (".weight_packed", ".weight_scale", ".weight_zero_point", ".weight_shape"))
        n_q += 1
    for key in where:
        if key in consumed:
            continue
        if key in params:
            params[key].copy_(get(key).to(params[key].device, params[key].dtype))
            n_copy += 1
        else:
            skipped.append(key)
    handles.clear()
    if n_q == 0:
        raise ValueError(f"{ckpt}: no pack-quantized linear")
    return {"quantized_linears": n_q, "copied_tensors": n_copy, "skipped_keys": len(skipped)}


def project(h: torch.Tensor, weight: torch.Tensor, bias=None, logits_dtype: str = "fp32") -> torch.Tensor:
    """The head's logits in fp32: the matmul in the head's dtype with an fp32 output ("fp32"); "bf16" rounds the
    logits to the head's dtype first, as a plain forward in that dtype does."""
    h = h.to(weight.device, weight.dtype)
    if logits_dtype == "bf16":
        return F.linear(h, weight, bias).float()
    if h.is_cuda:
        out = torch.mm(h, weight.t(), out_dtype=torch.float32)
    else:
        out = F.linear(h.float(), weight.float())
    return out if bias is None else out + bias.float()


@torch.no_grad()
def reference_states(model, seqs: list[dict]) -> list[torch.Tensor]:
    """For each sequence, the hidden states the head reads at its measured positions (bf16, on the host)."""
    dec = decoder(model)
    dev = dec.embed_tokens.weight.device
    out = []
    for seq in seqs:
        ids = seq["ids"].view(1, -1).to(dev)
        h = dec(input_ids=ids, use_cache=False).last_hidden_state[0]
        out.append(h[int(seq["score_from"]) : ids.shape[1] - 1].to("cpu"))
        del h
    return out


@torch.no_grad()
def score(
    model, ref_head, states: list[torch.Tensor], seqs: list[dict], chunk: int = 256, logits_dtype: str = "fp32"
) -> KLDAccumulator:
    """KL(reference || model) at the measured positions, the reference's logits from its kept states and its head."""
    acc = KLDAccumulator()
    dec = decoder(model)
    dev = dec.embed_tokens.weight.device
    w_p, b_p = ref_head
    w_q, b_q = model.lm_head.weight, model.lm_head.bias
    for seq, h_p in zip(seqs, states):
        ids = seq["ids"].view(1, -1).to(dev)
        h_q = dec(input_ids=ids, use_cache=False).last_hidden_state[0]
        start, stop = int(seq["score_from"]), ids.shape[1] - 1
        if h_p.shape[0] != stop - start:
            raise ValueError(f"{seq['seq_id']}: {h_p.shape[0]} reference states for {stop - start} positions")
        targets = ids[0, start + 1 : stop + 1]
        kls, matches, nll_q, nll_p = [], [], [], []
        for a in range(start, stop, chunk):
            b = min(stop, a + chunk)
            lp = project(h_p[a - start : b - start], w_p, b_p, logits_dtype).log_softmax(-1)
            lq = project(h_q[a:b], w_q, b_q, logits_dtype).log_softmax(-1).to(lp.device)
            kls.append((lp.exp() * (lp - lq)).sum(-1).double())
            matches.append(lp.argmax(-1) == lq.argmax(-1))
            tgt = targets[a - start : b - start].view(-1, 1).to(lp.device)
            nll_q.append(-lq.gather(-1, tgt).squeeze(-1).double())
            nll_p.append(-lp.gather(-1, tgt).squeeze(-1).double())
            del lp, lq
        acc.add_sequence(
            seq["seq_id"], seq["domain"], torch.cat(kls), torch.cat(matches), torch.cat(nll_q), torch.cat(nll_p)
        )
        del h_q
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return acc


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def states_meta(ref_model: str, path: str, seqs: list[dict], hidden: int) -> dict:
    """What a kept set of reference states was made from; a cache is used only when this matches exactly."""
    return {
        "format": STATES_FORMAT,
        "ref_model": os.path.abspath(ref_model),
        "ref_config_sha256": file_sha256(os.path.join(ref_model, "config.json")),
        "dataset": os.path.abspath(path),
        "dataset_sha256": {os.path.basename(p): file_sha256(p) for p in dataset_files(path)},
        "rows": len(seqs),
        "positions": [int(s["ids"].numel()) - 1 - int(s["score_from"]) for s in seqs],
        "hidden": int(hidden),
        "dtype": "bfloat16",
    }


def read_states(directory: str, meta: dict) -> list[torch.Tensor] | None:
    """The states kept in directory (None when it does not exist); a directory made from anything else is refused."""
    meta_path = os.path.join(directory, "meta.json")
    if not os.path.exists(meta_path):
        if os.path.exists(directory) and os.listdir(directory):
            raise ValueError(f"{directory}: not empty and has no meta.json (not reference states of this evaluator)")
        return None
    with open(meta_path) as f:
        old = json.load(f)
    if old != meta:
        diff = sorted(k for k in set(old) | set(meta) if old.get(k) != meta.get(k))
        raise ValueError(
            f"{directory} holds reference states of something else (differs in {diff}); " "give another --kld_cache"
        )
    total = sum(meta["positions"])
    path = os.path.join(directory, "hidden.bin")
    if not os.path.isfile(path) or os.path.getsize(path) != total * meta["hidden"] * 2:
        raise ValueError(f"{path}: missing or of the wrong size (want {total * meta['hidden'] * 2} bytes)")
    flat = torch.from_file(path, shared=False, size=total * meta["hidden"], dtype=torch.bfloat16)
    flat = flat.view(total, meta["hidden"])
    offsets = np.concatenate([[0], np.cumsum(meta["positions"])])
    return [flat[int(offsets[i]) : int(offsets[i + 1])] for i in range(len(meta["positions"]))]


def write_states(directory: str, meta: dict, states: list[torch.Tensor]) -> None:
    """Keep states in directory (filled next to it, then renamed; an existing directory is never written into)."""
    parent = os.path.dirname(os.path.abspath(directory))
    os.makedirs(parent, exist_ok=True)
    tmp = os.path.join(parent, f".{os.path.basename(directory)}.partial-{os.getpid()}")
    os.makedirs(tmp)
    with open(os.path.join(tmp, "hidden.bin"), "wb") as f:
        f.writelines(s.contiguous().view(torch.int16).numpy().tobytes() for s in states)
    with open(os.path.join(tmp, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    if os.path.exists(directory):
        os.rmdir(directory)  # only an empty one (read_states refused a non-empty one)
    os.replace(tmp, directory)


def resolve_checkpoint(path: str) -> str:
    """path, or its only subdirectory with a config.json (quantize_and_save writes into <output_dir>/<model>-w*g*)."""
    if os.path.isfile(os.path.join(path, "config.json")):
        return path
    subs = sorted(d for d in glob.glob(os.path.join(path, "*")) if os.path.isfile(os.path.join(d, "config.json")))
    if len(subs) != 1:
        raise FileNotFoundError(f"{path}: no config.json, and {len(subs)} subdirectories have one (need exactly 1)")
    return subs[0]


def model_type(path: str) -> str:
    with open(os.path.join(path, "config.json")) as f:
        return json.load(f).get("model_type", "")


def evaluate_kld(
    model: str,
    ref_model: str,
    datasets: dict[str, str],
    device_map="0",
    limit: int | None = None,
    cache_dir: str | None = None,
    chunk: int = 256,
    logits_dtype: str = "fp32",
    micro_tokens: int = 0,
) -> dict:
    """{label: summary} of a quantized checkpoint against its reference model (see the module doc).
    ``micro_tokens``: Qwen4-MoE and Mistral 5: rows joined into forwards of up to this many tokens (0: one row each)."""
    ckpt = resolve_checkpoint(model)
    if model_type(ref_model) == "qwen4_moe":
        from auto_round.algorithms.quantization.e2e_qp.qwen4_moe import evaluate_kld_qwen4

        return evaluate_kld_qwen4(
            ckpt, ref_model, datasets, limit=limit, cache_dir=cache_dir, chunk=chunk, micro_tokens=micro_tokens
        )
    if model_type(ref_model) == "mistral_large5":
        from auto_round.algorithms.quantization.e2e_qp.mistral_large5 import evaluate_kld_ml5

        return evaluate_kld_ml5(
            ckpt, ref_model, datasets, limit=limit, cache_dir=cache_dir, chunk=chunk, micro_tokens=micro_tokens
        )
    seqs = {label: load_sequences(path, limit) for label, path in datasets.items()}
    ref = load_model(ref_model, parse_device_map(device_map))
    hidden = int(ref.lm_head.weight.shape[1])
    states, cached = {}, {}
    for label, path in datasets.items():
        directory = os.path.join(cache_dir, label) if cache_dir else None
        meta = states_meta(ref_model, path, seqs[label], hidden) if directory else None
        states[label] = read_states(directory, meta) if directory else None
        cached[label] = states[label] is not None
        if states[label] is None:
            states[label] = reference_states(ref, seqs[label])
            if directory:
                write_states(directory, meta, states[label])
    head = (
        ref.lm_head.weight.detach().clone(),
        None if ref.lm_head.bias is None else ref.lm_head.bias.detach().clone(),
    )
    applied = apply_checkpoint(ref, ckpt)
    results = {
        "checkpoint": os.path.abspath(ckpt),
        "ref_model": os.path.abspath(ref_model),
        "applied": applied,
        "logits_dtype": logits_dtype,
        "chunk": chunk,
    }
    for label, path in datasets.items():
        summary = score(ref, head, states[label], seqs[label], chunk, logits_dtype).summary()
        results[label] = {
            "dataset": os.path.abspath(path),
            "reference_states": "cache" if cached[label] else "computed",
            **summary,
        }
    return results


def run_kld_eval(args) -> dict:
    """``auto_round eval --ref_model ... --kld_dataset ...``."""
    if not args.ref_model:
        raise SystemExit("--kld_dataset needs --ref_model (the model the checkpoint was quantized from)")
    limit = int(args.limit) if args.limit else None
    datasets = parse_datasets(args.kld_dataset)
    results = evaluate_kld(
        args.model,
        args.ref_model,
        datasets,
        args.device_map,
        limit,
        cache_dir=getattr(args, "kld_cache", None),
        micro_tokens=getattr(args, "kld_micro_tokens", 0),
    )
    if int(os.environ.get("RANK", "0")) != 0:
        return results
    print(f"KLD of {results['checkpoint']} to {results['ref_model']}")
    print(f"{'dataset':<16}{'rows':>6}{'tokens':>10}{'token mean':>12}{'row mean':>11}{'group eq':>11}{'top-1':>8}")
    for label in datasets:
        r = results[label]
        print(
            f"{label:<16}{r['n_rows']:>6}{r['n_tokens']:>10}{r['token_mean']:>12.6f}{r['row_mean']:>11.6f}"
            f"{r['group_equal_mean']:>11.6f}{r.get('top1_agreement', float('nan')):>8.4f}"
        )
    if args.kld_output:
        os.makedirs(os.path.dirname(os.path.abspath(args.kld_output)), exist_ok=True)
        tmp = f"{args.kld_output}.tmp-{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=1)
        os.replace(tmp, args.kld_output)
        print(f"written to {args.kld_output}")
    return results
