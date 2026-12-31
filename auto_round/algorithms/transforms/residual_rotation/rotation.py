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
"""The residual stream of a dense Qwen3.5 model in other coordinates, folded into the weights: the function stays the same.

Row vectors, x' = x R with R [d, d] orthogonal. What reads the stream behind a norm with the gains g becomes W diag(g) R,
what writes to it R^T W, the embedding E R, and the head H diag(g) R (a head of its own, also where the model ties it to the
embedding). A norm keeps one gain for the coordinates that rotate and the original one for those that do not (``keep``).

R minimizes the sum of the 4th powers of the rotated weights of the quantized linears (OptRot, arXiv 2512.24124), which
rounding costs less when the weights of a group are of similar size. No data is read for that. The paper's second rotation
(value to output) does not exist here: the attention has a gate per element between them.

The MTP layer rotates too. It shares the embedding and the head, reads the hidden state behind the model's final norm, and
its own stream starts at ``mtp.fc``. That is close, not exact: the head holds the gains of the model's final norm, and those
of ``mtp.norm`` differ by a few percent; ``pre_fc_norm_hidden`` divides by the rms of a slightly scaled state. Drafts are
checked by the model, so only the acceptance can change."""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re
import shutil
import time
from collections.abc import Callable, Iterator

import torch

from auto_round.algorithms.transforms.residual_rotation.keep import split_gain

READ_INPUT = [f"linear_attn.{n}" for n in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")] + [
    f"self_attn.{n}" for n in ("q_proj", "k_proj", "v_proj")
]
READ_POST = ["mlp.gate_proj", "mlp.up_proj"]
WRITE = ["linear_attn.out_proj", "self_attn.o_proj", "mlp.down_proj"]
UNQUANTIZED = ("in_proj_a.weight", "in_proj_b.weight")
CONFIG_KEY = "residual_rotation"
SHARD_BYTES = 4 * 10**9


def rotation_id(path: str) -> str | None:
    """The id of the rotation a model directory (BF16 or quantized) was written with; None for the original coordinates."""
    with open(os.path.join(path, "config.json")) as f:
        return (json.load(f).get(CONFIG_KEY) or {}).get("id")


def check_same_coordinates(ckpt: str, teacher: str) -> None:
    """Refuse a teacher whose residual stream has other coordinates than the checkpoint's."""
    a, b = rotation_id(ckpt), rotation_id(teacher)
    if a != b:
        raise ValueError(
            f"{ckpt} was quantized from a model with the residual rotation {a}, --teacher_model {teacher} has {b}: "
            "give the BF16 model that auto_round rotate wrote and the checkpoint was quantized from"
        )


def load_tensors(path: str) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    out = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with safe_open(f, "pt") as h:
            out.update({k: h.get_tensor(k) for k in h.keys()})
    if not out:
        raise FileNotFoundError(f"{path}: no .safetensors file")
    return out


def decoder_prefix(tensors: dict) -> str:
    """What the names of the text decoder's tensors start with."""
    name = "model.language_model.embed_tokens.weight"
    return "model.language_model." if name in tensors else "model."


def hadamard(n: int, device) -> torch.Tensor:
    """An orthogonal [n, n] with entries of similar size and random signs: Sylvester's matrix for the power of two in n,
    times the DCT for the odd rest."""
    two = n & -n
    H = torch.ones(1, 1, device=device)
    while H.shape[0] < two:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    m = n // two
    if m > 1:
        k = torch.arange(m, device=device).float()
        C = torch.cos(math.pi * (k[None] + 0.5) * k[:, None] / m)
        C[0] /= 2**0.5
        H = torch.kron(H, C * 2**0.5)
    return H / n**0.5 * (torch.randint(0, 2, (n,), device=device) * 2 - 1).float()[:, None]


def nearest_orthogonal(X: torch.Tensor, iterations: int = 12) -> torch.Tensor:
    """The orthogonal matrix next to a nearly orthogonal one (Newton-Schulz)."""
    eye = torch.eye(len(X), device=X.device)
    for _ in range(iterations):
        Y = X.T @ X
        X = 1.5 * X - 0.5 * X @ Y
        if (Y - eye).abs().max() < 2e-6:
            break
    return X


class ResidualRotation:
    """The tensors of a dense Qwen3.5 model and the coordinates ``keep`` of its residual stream that will not rotate."""

    def __init__(self, tensors: dict[str, torch.Tensor], keep: list[int], device="cuda"):
        self.T, self.device = tensors, torch.device(device)
        self.prefix = P = decoder_prefix(tensors)
        self.d = tensors[P + "norm.weight"].numel()
        layer = re.compile(re.escape(P) + r"layers\.(\d+)\.")
        layers = 1 + max(int(m[1]) for m in map(layer.match, tensors) if m)
        self.readers, self.writers = {}, []
        for i in range(layers):
            p = f"{P}layers.{i}."
            for names, norm in ((READ_INPUT, "input_layernorm"), (READ_POST, "post_attention_layernorm")):
                self.readers.update(
                    {f"{p}{n}.weight": f"{p}{norm}.weight" for n in names if f"{p}{n}.weight" in tensors}
                )
            self.writers += [f"{p}{n}.weight" for n in WRITE if f"{p}{n}.weight" in tensors]
        known = set(self.readers) | set(self.writers)
        other = [k for k in tensors if k.startswith(P + "layers.") and tensors[k].ndim == 2 and k not in known]
        other += [k for k in tensors if k.startswith(P + "layers.") and k.endswith("_proj.bias")]
        other += [k for k in tensors if "deepstack" in k]
        if other:
            raise NotImplementedError(f"residual rotation: no rule for {other[:4]}")
        self.keep = torch.tensor(sorted(keep), dtype=torch.long, device=self.device)
        mask = torch.ones(self.d, dtype=torch.bool, device=self.device)
        mask[self.keep] = False
        self.rest = mask.nonzero()[:, 0]
        self.stay, self.fold = {}, {}
        for n in set(self.readers.values()) | {P + "norm.weight"}:
            self._split(n)
        self.final_gain = 1 + tensors[P + "norm.weight"].to(self.device).float()

    def _split(self, name: str) -> None:
        g = 1 + self.T[name].to(self.device).float()
        stay, self.fold[name] = split_gain(g, self.rest, self.T[name].dtype)
        # the kept coordinates hold their weights to the bit
        weight = self.T[name].to(self.device).clone()
        weight[self.rest] = (stay[self.rest] - 1).to(weight.dtype)
        self.stay[name] = weight

    def _weight(self, name: str) -> torch.Tensor:
        return self.T[name].to(self.device).float()

    def matrices(self) -> Iterator[torch.Tensor]:
        """What the rotation multiplies from the right in the quantized linears: rows x rotated coordinates."""
        for k, n in self.readers.items():
            if not k.endswith(UNQUANTIZED):
                yield (self._weight(k) * self.fold[n])[:, self.rest]
        for k in self.writers:
            yield self._weight(k).T[:, self.rest]

    def learn(self, steps: int = 150, seed: int = 0, low_gpu_mem: bool = False, log: Callable = print) -> torch.Tensor:
        """The rotation of the coordinates that rotate: descent along the orthogonal matrices, from a random Hadamard one.

        The matrices stay on the GPU in bf16, or with ``low_gpu_mem`` go there one at a time in every step."""
        torch.manual_seed(seed)
        precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high")
        try:
            held = None if low_gpu_mem else [m.to(torch.bfloat16).contiguous() for m in self.matrices()]
            source = self.matrices if held is None else lambda: held
            n = len(self.rest)
            gauss = sum(3 * float((m.float().square().mean(1) ** 2).sum(dtype=torch.float64)) * n for m in source())
            eye = torch.eye(n, device=self.device)

            def loss_and_grad(R):
                loss, G = 0.0, torch.zeros_like(R)
                for m in source():
                    m = m.float()
                    y = m @ R
                    y3 = y * y * y
                    loss += float((y3 * y).sum(dtype=torch.float64))
                    G += 4 * (m.T @ y3)
                return loss / gauss, G

            R = nearest_orthogonal(hadamard(n, self.device))
            kept, last, eta, M, t0 = R, None, 0.05, torch.zeros_like(R), time.time()
            for step in range(steps):
                loss, G = loss_and_grad(R)
                if last is not None and not loss <= last * 1.0005:  # too long a step: back, and half of it
                    R, eta, M = kept, eta / 2, torch.zeros_like(M)
                    loss, G = loss_and_grad(R)
                S = R.T @ G
                S = (S - S.T) / 2
                M = 0.9 * M + 0.1 * S / S.norm().clamp(min=1e-30) * n**0.5
                kept, last = R, loss
                R = nearest_orthogonal(R @ (eye - eta * M))
                eta *= 1.05
                if step % 25 == 0 or step == steps - 1:
                    log(
                        f"[rotate] step {step + 1}/{steps}: 4th powers {loss:.4f} of Gaussian rows', {time.time() - t0:.0f} s"
                    )
            u, _, vh = torch.linalg.svd(R.double().cpu())  # the steps ran in reduced precision
            return (u @ vh).float().to(self.device)
        finally:
            torch.set_float32_matmul_precision(precision)

    def full(self, Q: torch.Tensor) -> torch.Tensor:
        """``Q`` [rotated, rotated] as a matrix of all coordinates: the kept ones map to themselves."""
        R = torch.eye(self.d, device=self.device)
        R[self.rest[:, None], self.rest[None]] = Q.to(self.device)
        return R

    def _mtp(self, R: torch.Tensor) -> dict[str, torch.Tensor]:
        mtp = {k: v for k, v in self.T.items() if k.startswith("mtp.")}
        if not mtp:
            return {}
        layers = {k.split(".")[2] for k in mtp if k.startswith("mtp.layers.")}
        if "mtp.fc.weight" not in mtp or layers != {"0"}:
            raise NotImplementedError(
                f"residual rotation: MTP layers {sorted(layers)}, only one behind mtp.fc is known"
            )
        norms = [k for k, v in mtp.items() if v.ndim == 1 and v.numel() == self.d]
        for n in norms:
            self._split(n)
        out = {n: self.stay[n] for n in norms}
        head = self.fold[self.prefix + "norm.weight"]
        fc = self._weight("mtp.fc.weight")
        embedding = fc[:, : self.d] * self.fold["mtp.pre_fc_norm_embedding.weight"]
        state = fc[:, self.d :] * (self.fold["mtp.pre_fc_norm_hidden.weight"] * head)
        out["mtp.fc.weight"] = R.T @ torch.cat([embedding @ R, state @ R], 1)
        for names, norm in ((READ_INPUT, "input_layernorm"), (READ_POST, "post_attention_layernorm")):
            for k in (f"mtp.layers.0.{n}.weight" for n in names):
                if k in mtp:
                    out[k] = (self._weight(k) * self.fold[f"mtp.layers.0.{norm}.weight"]) @ R
        for k in (f"mtp.layers.0.{n}.weight" for n in WRITE):
            if k in mtp:
                out[k] = R.T @ self._weight(k)
        other = [k for k in mtp if k not in out and not k.endswith(("q_norm.weight", "k_norm.weight"))]
        if other:
            raise NotImplementedError(f"residual rotation: no rule for {other[:4]}")
        return out

    @torch.no_grad()
    def apply(self, R: torch.Tensor) -> dict[str, torch.Tensor]:
        """The model in the coordinates of ``R``, written over the tensors this object was made from."""
        T, P = self.T, self.prefix

        def put(name, value, like=None):
            T[name] = value.to((T[name] if like is None else like).dtype).cpu().contiguous()

        def rows(W, gain):
            return torch.cat([((c.to(self.device).float() * gain) @ R).to(W.dtype).cpu() for c in W.split(32768)])

        mtp = self._mtp(R)
        embed = T[P + "embed_tokens.weight"]
        T["lm_head.weight"] = rows(T.get("lm_head.weight", embed), self.fold[P + "norm.weight"])
        T[P + "embed_tokens.weight"] = rows(embed, 1.0)
        for k, n in self.readers.items():
            put(k, (self._weight(k) * self.fold[n]) @ R)
        for k in self.writers:
            put(k, R.T @ self._weight(k))
        for n in set(self.readers.values()) | {P + "norm.weight"}:
            put(n, self.stay[n])
        for k, v in mtp.items():
            put(k, v)
        merger = "model.visual.merger.linear_fc2."
        if merger + "weight" in T:  # the vision tower writes into the stream
            put(merger + "weight", R.T @ self._weight(merger + "weight"))
            put(merger + "bias", self._weight(merger + "bias") @ R)
        return T


def write_model(
    tensors: dict[str, torch.Tensor], source: str, output_dir: str, R: torch.Tensor, keep: list[int]
) -> None:
    """``tensors`` (emptied on the way) with the other files of ``source`` in ``output_dir``; its config names the rotation."""
    from safetensors.torch import save_file

    partial = f"{output_dir}.partial-{os.getpid()}"
    os.makedirs(partial)
    for path in glob.glob(os.path.join(source, "*")):
        if os.path.isfile(path) and not path.endswith((".safetensors", ".safetensors.index.json")):
            shutil.copy2(path, partial)
    with open(os.path.join(partial, "config.json")) as f:
        config = json.load(f)
    config["tie_word_embeddings"] = False
    if "text_config" in config:
        config["text_config"]["tie_word_embeddings"] = False
    R = R.cpu().contiguous()
    ident = hashlib.sha256(R.numpy().tobytes()).hexdigest()[:16]
    config[CONFIG_KEY] = {"id": ident, "keep": [int(k) for k in keep]}
    with open(os.path.join(partial, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    torch.save({"R": R, "keep": [int(k) for k in keep]}, os.path.join(partial, "residual_rotation.pt"))

    def size(t):
        return t.numel() * t.element_size()

    shards, used, total = [[]], 0, sum(map(size, tensors.values()))
    for k in sorted(tensors):
        if used and used + size(tensors[k]) > SHARD_BYTES:
            shards.append([])
            used = 0
        shards[-1].append(k)
        used += size(tensors[k])
    where = {}
    for i, names in enumerate(shards):
        name = "model.safetensors" if len(shards) == 1 else f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file({k: tensors.pop(k) for k in names}, os.path.join(partial, name), metadata={"format": "pt"})
        where.update(dict.fromkeys(names, name))
    if len(shards) > 1:
        with open(os.path.join(partial, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": total}, "weight_map": where}, f, indent=2)
    os.replace(partial, output_dir)
