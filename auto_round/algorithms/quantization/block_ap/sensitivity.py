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
"""How much the final KL reacts to an error of each token, and a cheap prediction of it.

Block-AP minimizes the squared error of a block's output, every token counting the same. What the quantized model is
judged by, the KL divergence of its next-token distributions, does not: for a small error ``d_t`` of the hidden states at
a block's output,

    ``KL ~ 1/2 E_y (sum_t g_t . d_t)^2``,  ``g_t = d(-log p(y)) / d h_t`` for labels ``y`` drawn from the model itself,

so the squared error of token ``t`` counts ``E |g_t|^2``. It is spread very unevenly (on Qwen3.5-0.8B a fifth of the
tokens hold 70 to 80% of it: the first tokens of a row, which all others look back on, and the ones after which the model
is unsure), and measuring it takes a backward pass through the whole model for every calibration row.

It can be read off the hidden state, though: a linear function of the block's normalized output, fitted on a few dozen
measured rows, explains most of the variance of ``log E |g_t|^2``. :func:`measure` fits one such probe per block

    python -m auto_round.algorithms.quantization.block_ap.sensitivity <BF16 model> --dataset rows.npy --output probes.npz

and Block-AP (``--bap_token_probes probes.npz``) reads the sensitivity of every calibration token off the reference
outputs it has anyway. :data:`POWER` tempers it: weights in full proportion take too much from the other tokens.

The first half of the blocks gets no probe, and their tokens all count the same (``--first_block``). The blocks behind
them still even out a part of their errors, whatever token those sit on. On Qwen3.5-4B weights in the first blocks did
harm, and weights in the second half alone lowered the KL by 5%.
"""

from __future__ import annotations

import argparse
import re
import time

import numpy as np
import torch

#: A token counts its predicted sensitivity to this power.
POWER = 0.5
#: Ridge of the fit, in units of the mean of the features' second moments.
_RIDGE = 1e-3
#: Range of the predicted logarithm (1 is the block's mean sensitivity).
_LOG_RANGE = (-9.0, 6.0)


def features(hidden: torch.Tensor) -> torch.Tensor:
    """The normalized hidden states [tokens, hidden] and a constant, fp32."""
    x = hidden.reshape(-1, hidden.shape[-1]).float()
    x = x / x.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
    return torch.cat([x, x.new_ones(x.shape[0], 1)], dim=1)


class TokenProbes:
    """The probes of a model: ``importance(block name, reference output)`` -> the tokens' weights (any scale)."""

    def __init__(self, path: str):
        with np.load(path) as f:
            self.probes = torch.from_numpy(f["probes"].astype(np.float32))  # [layers, hidden + 1]

    def layer(self, block_name: str) -> int:
        found = re.findall(r"\.(\d+)(?=\.|$)", block_name)
        if not found or not int(found[-1]) < len(self.probes):
            raise ValueError(f"no token probe for block {block_name!r} (the file holds {len(self.probes)} layers)")
        return int(found[-1])

    def weighs(self, layer: int) -> bool:
        """Whether the tokens of this block count differently (a probe of zeros: all the same)."""
        return bool(self.probes[layer].any())

    @torch.no_grad()
    def importance(self, layer: int, reference: torch.Tensor) -> torch.Tensor:
        """[tokens of ``reference``, flattened], fp32."""
        probe = self.probes[layer].to(reference.device)
        if reference.shape[-1] + 1 != probe.numel():
            raise ValueError(f"the token probes are for hidden size {probe.numel() - 1}, not {reference.shape[-1]}")
        return (features(reference) @ probe).clamp(*_LOG_RANGE).mul(POWER).exp()


class _Fit:
    """Ridge regression of the log sensitivities of one block."""

    def __init__(self, size: int, device):
        self.xx = torch.zeros(size, size, dtype=torch.float64, device=device)
        self.xt = torch.zeros(size, dtype=torch.float64, device=device)

    def add(self, x: torch.Tensor, target: torch.Tensor) -> None:
        x = x.double()
        self.xx += x.T @ x
        self.xt += x.T @ target.double()

    def solve(self) -> torch.Tensor:
        xx = self.xx.clone()
        xx.diagonal().add_(_RIDGE * xx.diagonal().mean())
        return torch.linalg.solve(xx, self.xt)


def _label_gradient(tail, hidden: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """``d sum_t -log p_t(y_t) / d hidden`` for the last layer's output [1, tokens, hidden], ``tail`` the final norm and
    the head, and labels drawn from the model's own next-token distributions."""
    grads = []
    for part in hidden.detach().split(chunk, dim=1):
        part = part.requires_grad_(True)
        with torch.enable_grad():
            logp = tail(part)[0].float().log_softmax(-1)
            with torch.no_grad():
                label = torch.multinomial(logp.exp(), 1)
            (grad,) = torch.autograd.grad(-logp.gather(1, label).sum(), part)
        grads.append(grad)
    return torch.cat(grads, dim=1)


def _row_sensitivities(text, tail, ids: torch.Tensor, first: int = 0):
    """For one row, layer by layer from the last to ``first``: ``(index, output, E |g|^2 / hidden [tokens])``.

    The layers' inputs are kept from a forward pass; every layer then runs again with a graph of its own, so that one
    layer's activations are all the memory it takes (and a layer that is offloaded is loaded when its turn comes)."""
    calls, hooks = [], []

    def keep(_module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        calls.append((hidden.detach(), args[1:], {k: v for k, v in kwargs.items() if k != "hidden_states"}))

    try:
        for layer in text.layers[first:]:
            hooks.append(layer.register_forward_pre_hook(keep, with_kwargs=True))
        last = []
        hooks.append(text.layers[-1].register_forward_hook(lambda _m, _a, out: last.append(_hidden(out).detach())))
        with torch.no_grad():
            text(input_ids=ids.view(1, -1).to(text.embed_tokens.weight.device), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    grad = _label_gradient(tail, last[0])
    for index in reversed(range(first, len(text.layers))):
        hidden, args, kwargs = calls.pop()
        hidden = hidden.requires_grad_(True)
        with torch.enable_grad():
            out = _hidden(text.layers[index](hidden, *args, **kwargs))
        grad = grad.to(out.device, out.dtype)
        yield index, out.detach(), grad.float().square().mean(-1)[0]
        out.backward(grad)
        grad = hidden.grad


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


def measure(model, rows: list, held_out: int = 8, first: int = 0, log=print) -> np.ndarray:
    """The probes [layers, hidden + 1] of ``model`` (a causal language model in bf16) from ``rows``, 1-D tensors of
    token ids; zeros for the layers before ``first``. The last ``held_out`` rows only tell how well the probes predict."""
    from auto_round.algorithms.quantization.e2e_qp.teacher import fuse_norms
    from auto_round.eval.kld import decoder

    text, head = decoder(model), model.get_output_embeddings()
    for param in model.parameters():
        param.requires_grad_(False)
    restore = fuse_norms(model)
    fits, totals, held = {}, {}, []
    start = time.time()
    try:
        for r, ids in enumerate(rows):
            fitting = r < len(rows) - held_out
            for i, out, square in _row_sensitivities(text, lambda h: head(text.norm(h)), ids, first):
                if fitting:
                    seen = totals.setdefault(i, [0.0, 0])
                    seen[0] += float(square.sum())
                    seen[1] += square.numel()
                x = features(out)
                if i not in fits:
                    fits[i] = _Fit(x.shape[1], x.device)
                # in units of the block's mean so far; the constant of the fit takes up what that misses
                target = (square / (totals[i][0] / totals[i][1]) + 1e-3).log().to(x.device)
                if fitting:
                    fits[i].add(x, target)
                else:
                    held.append((i, x.cpu(), target.cpu()))
            if r in (0, len(rows) - 1):
                log(f"[sensitivity] {r + 1} of {len(rows)} rows, {time.time() - start:.0f} s")
    finally:
        restore()
    size = fits[len(text.layers) - 1].xt.numel()
    probes = torch.stack(
        [fits[i].solve().float().cpu() if i >= first else torch.zeros(size) for i in range(len(text.layers))]
    )
    if held:
        scores = []
        for i in range(first, len(text.layers)):
            x = torch.cat([h[1] for h in held if h[0] == i])
            t = torch.cat([h[2] for h in held if h[0] == i])
            scores.append(1 - float((x @ probes[i] - t).square().mean() / t.var()))
        log(
            f"[sensitivity] variance of the log sensitivity explained on held-out rows, blocks {first} on: "
            + " ".join(f"{s:.2f}" for s in scores)
        )
    return probes.numpy()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m auto_round.algorithms.quantization.block_ap.sensitivity",
        description="Fit, per decoder layer, a linear predictor of how much the final KL reacts to a token's error.",
    )
    parser.add_argument("model", help="The BF16 model.")
    parser.add_argument("--dataset", required=True, help=".npy of token ids [N, L] (<file>_len.npy: real lengths).")
    parser.add_argument("--nsamples", type=int, default=64, help="Rows to measure, 8 of them only to check the fit.")
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument(
        "--first_block",
        type=int,
        default=None,
        help="The first block whose tokens are weighed (default: half of the blocks; 0: all of them). The tokens of "
        "the blocks before it count the same.",
    )
    parser.add_argument("--output", required=True, help="The .npz to write, for --bap_token_probes.")
    parser.add_argument("--device_map", default="0", help="A device, 'auto', or a JSON module -> device map.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    from auto_round.calibration.token_rows import load_lens
    from auto_round.eval.kld import decoder, load_model, parse_device_map

    torch.manual_seed(args.seed)
    ids = np.load(args.dataset, mmap_mode="r")
    if args.nsamples > len(ids) or args.nsamples < 16:
        parser.error(f"--nsamples must be between 16 and the {len(ids)} rows of {args.dataset}")
    lens = load_lens(args.dataset)
    lengths = [ids.shape[1] if lens is None else int(lens[i]) for i in range(args.nsamples)]
    rows = [torch.tensor(ids[i, : min(n, args.seqlen)].astype(np.int64)) for i, n in enumerate(lengths)]
    model = load_model(args.model, parse_device_map(args.device_map))
    layers = len(decoder(model).layers)
    first = layers // 2 if args.first_block is None else args.first_block
    if not 0 <= first < layers:
        parser.error(f"--first_block must be between 0 and {layers - 1}")
    probes = measure(model, rows, first=first, log=lambda text: print(text, flush=True))
    with open(args.output, "wb") as f:
        np.savez(f, probes=probes)
    print(f"[sensitivity] wrote {args.output}: {layers} blocks, weights from block {first} on", flush=True)


if __name__ == "__main__":
    main()
