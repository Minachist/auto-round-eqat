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
"""Which coordinates of the residual stream the rotation leaves alone.

A few coordinates carry much of the energy that the readers of the residual stream see (one of them about half, on a 9B),
and the model holds them down with small gains in its RMSNorms. Rotated, that energy spreads over every coordinate. The
rounding then costs more, and the training of Block-AP can fail: on Qwen3.5-9B at W4 the KL after stage 1 was 38 times
that of the model that was not rotated. With the strongest coordinate left alone it was 0.82 times.

``residual_energy`` orders the coordinates by their energy. ``search_keep`` tries several counts without training."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch

NORMS = ("input_layernorm", "post_attention_layernorm")
WRITERS = ("out_proj", "o_proj", "down_proj")
UNQUANTIZED = ("in_proj_a", "in_proj_b")
COUNTS = (0, 1, 2, 3, 4, 6, 8)


def round_weight(W: torch.Tensor, bits: int, sym: bool, group_size: int) -> torch.Tensor:
    """The fp32 ``W`` [out, in] quantized and back, with the scales Block-AP starts from under ``--bap_scale_init search``."""
    from auto_round.algorithms.quantization.block_ap import kernels
    from auto_round.algorithms.quantization.block_ap.scale_search import search_scale

    out, width = W.shape
    gs = group_size if group_size > 0 else width
    g = W.view(out, -1, gs)
    lo, hi = kernels.grid_range(bits, sym)
    if sym:
        mn, mx, z = -g.amin(-1).clamp(max=0), g.amax(-1).clamp(min=0), None
        s = ((2 * (mx < mn).int() - 1) * torch.maximum(mx, mn)) / 2 ** (bits - 1)
        s = torch.where(s == 0, 1e-9, s)
    else:
        mn, mx = g.amin(-1), g.amax(-1)
        s = ((mx - mn) / (2**bits - 1)).clamp(min=1e-9)
        z = (-(mn / s)).round().clamp(0, hi)
    s = search_scale(W, s, z, lo, hi, gs, 0.3 if bits <= 2 else 0.45)
    shift = 0 if z is None else z.unsqueeze(-1)
    q = ((g / s.unsqueeze(-1)).round() + shift).clamp(lo, hi) - shift
    return (q * s.unsqueeze(-1)).view(out, width)


def split_gain(g: torch.Tensor, rest: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """The gains ``g`` [d] of a norm as (what stays in the norm, what is folded into the weights that read it).

    The kept coordinates keep theirs. The rotated ones (``rest``) need one common gain: their median, as ``dtype`` holds it
    (the weight of the norm is the gain less 1)."""
    stay = g.clone()
    stay[rest] = 1 + (g[rest].median() - 1).to(dtype).to(g.dtype)
    return stay, g / stay


class Layers:
    """The decoder layers one by one, on ``device``, over calibration rows."""

    def __init__(self, tensors: dict, prefix: str, config, rows: list[torch.Tensor], device):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as M

        self.M, self.T, self.prefix, self.config, self.device = M, tensors, prefix, config, device
        self.rope = M.Qwen3_5TextRotaryEmbedding(config=config).to(device)
        embed = tensors[prefix + "embed_tokens.weight"]
        self.hidden = [embed[r.long()][None].to(device) for r in rows]

    def load(self, i: int):
        with torch.device("meta"):
            layer = self.M.Qwen3_5DecoderLayer(self.config, i)
        pre = f"{self.prefix}layers.{i}."
        state = {k[len(pre) :]: v.to(self.device) for k, v in self.T.items() if k.startswith(pre)}
        layer.load_state_dict(state, strict=True, assign=True)
        return layer.eval()

    def run(self, layer, hidden: list[torch.Tensor]) -> list[torch.Tensor]:
        out = []
        for h in hidden:
            pos = torch.arange(h.shape[1], device=self.device).view(1, 1, -1).expand(3, 1, -1)
            out.append(layer(h, position_embeddings=self.rope(h, pos), attention_mask=None))
        return out


@torch.no_grad()
def residual_energy(layers: Layers, save: Sequence[int] = ()) -> tuple[torch.Tensor, dict[int, list[torch.Tensor]]]:
    """The mean share [d] of every coordinate in the energy behind the layers' RMSNorms, before their gains, and the inputs
    of the layers ``save`` (on the host)."""
    n, d = layers.config.num_hidden_layers, layers.config.hidden_size
    eps = layers.config.rms_norm_eps
    share, saved, hidden = torch.zeros(d, device=layers.device), {}, layers.hidden
    for i in range(n):
        layer = layers.load(i)
        if i in save:
            saved[i] = [h.cpu() for h in hidden]
        seen = {k: torch.zeros(d, device=layers.device) for k in NORMS}

        def note(module, args, name):
            x = args[0].float()
            seen[name] += (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).square().sum((0, 1))

        hooks = [
            getattr(layer, k).register_forward_pre_hook(
                lambda m, a, k=k: note(m, a, k)
            )  # note returns None: input kept
            for k in NORMS
        ]
        hidden = layers.run(layer, hidden)
        for h in hooks:
            h.remove()
        share += sum(e / e.sum() for e in seen.values()) / (len(NORMS) * n)
    return share, saved


@torch.no_grad()
def search_keep(
    layers: Layers,
    share: torch.Tensor,
    saved: dict[int, list[torch.Tensor]],
    bits: int,
    sym: bool,
    group_size: int,
    counts: Sequence[int] = COUNTS,
    repeats: int = 4,
    log: Callable = print,
) -> int:
    """How many of the strongest coordinates to keep, by the squared error of the outputs of the layers in ``saved`` with
    rounded weights, over that error in the original coordinates.

    Every repeat has its own random orthogonal matrix and its own rows. The smallest count wins whose difference to the best
    one, paired over the repeats, is within one standard error. 0 is measured to show what is at stake but never taken. The
    error orders 0 against the others; among 1 to 8 it differed by a few percent where the KL after training did not."""
    dev, d = layers.device, layers.config.hidden_size
    order = share.argsort(descending=True)
    rests = {}
    for k in counts:
        mask = torch.ones(d, dtype=torch.bool, device=dev)
        mask[order[:k]] = False
        rests[k] = mask.nonzero()[:, 0]

    def rounded(name, w, fold, R):
        """``w`` rounded in the coordinates of ``R`` and mapped back, in pieces along the side the groups do not run along."""
        writer, out = name.endswith(WRITERS), torch.empty_like(w)
        for c in range(0, w.shape[1 if writer else 0], 2048):
            z = (w[:, c : c + 2048] if writer else w[c : c + 2048]).float()
            if R is None:
                z = round_weight(z.contiguous(), bits, sym, group_size)
            elif writer:
                z = R @ round_weight((R.T @ z).contiguous(), bits, sym, group_size)
            else:
                z = round_weight(((z * fold) @ R).contiguous(), bits, sym, group_size) @ R.T / fold
            if writer:
                out[:, c : c + 2048] = z
            else:
                out[c : c + 2048] = z
        return out

    ratio = torch.zeros(repeats, len(counts), len(saved), dtype=torch.float64)
    for j, i in enumerate(sorted(saved)):
        layer = layers.load(i)
        hidden = [h.to(dev) for h in saved[i]]
        ref = [x.float() for x in layers.run(layer, hidden)]
        linears = {
            k: m for k, m in layer.named_modules() if isinstance(m, torch.nn.Linear) and not k.endswith(UNQUANTIZED)
        }
        weights = {k: m.weight.data for k, m in linears.items()}
        gains = {
            k: 1 + (layer.post_attention_layernorm if "mlp" in k else layer.input_layernorm).weight.data.float()
            for k in linears
        }

        def errors(folds, R, which):
            for k, m in linears.items():
                m.weight.data = rounded(k, weights[k], None if folds is None else folds[k], R)
            e = []
            for r in which:
                got = layers.run(layer, hidden[r::repeats])
                e.append(sum(float((a - b).square().sum(dtype=torch.float64)) for a, b in zip(got, ref[r::repeats])))
            for k, m in linears.items():
                m.weight.data = weights[k]
            return e

        base = errors(None, None, range(repeats))
        for c, k in enumerate(counts):
            folds = {n: split_gain(g, rests[k], g.dtype)[1] for n, g in gains.items()}
            for r in range(repeats):  # one matrix per (count, repeat), the same in every layer
                gen = torch.Generator(dev).manual_seed(1000 * r + k)
                q = torch.linalg.qr(torch.randn(d - k, d - k, generator=gen, device=dev))[0]
                R = torch.eye(d, device=dev)
                R[rests[k][:, None], rests[k][None]] = q
                ratio[r, c, j] = math.log(errors(folds, R, [r])[0] / base[r])
    per_repeat = ratio.mean(2)
    mean = per_repeat.mean(0)
    allowed = [c for c, k in enumerate(counts) if k > 0]
    best = min(allowed, key=lambda c: float(mean[c]))
    diff = per_repeat - per_repeat[:, best : best + 1]
    se = diff.std(0) / repeats**0.5 if repeats > 1 else torch.zeros(len(counts))
    taken = min(c for c in allowed if float(diff[:, c].mean()) <= float(se[c]))
    log(f"[rotate] error of {len(saved)} layers with rounded weights over that in the original coordinates:")
    for c, k in enumerate(counts):
        lo, hi = (math.exp(float(f(per_repeat[:, c]))) for f in (torch.min, torch.max))
        log(
            f"[rotate]   keep {k}: {math.exp(float(mean[c])):.3f} ({lo:.3f} to {hi:.3f})" + (" <- taken" * (c == taken))
        )
    if mean[taken] >= 0:
        log("[rotate] no gain expected in this format: the original coordinates round at least as well")
    return counts[taken]
