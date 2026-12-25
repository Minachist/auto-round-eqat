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
"""Several rows in one forward of a Qwen4-MoE decoder layer (Block-AP's ``--bap_micro_tokens``).

The rows are joined along the tokens. In a Qwen4-MoE layer only the PLE (n-grams and a convolution) and the mixer
(gated delta net, or attention with its indexer) relate tokens to each other: they run row by row, each with the
kwargs its row was captured with. The hyper connections and the MoE run on all rows at once.

The attention is sparse: its indexer lets a query see the ``indexer_budget`` best earlier tokens, in groups, and its own
unfinished group. In a row without padding that is every earlier token for the first ``indexer_budget`` queries, i.e.
plain causal attention: they take PyTorch's causal attention (FlashAttention, half the products of a dense mask), a row
no longer than that does without the indexer, and only the queries past it use the mask.
"""

from __future__ import annotations

import contextlib
import functools
import sys

import torch


def _joined_forward(layer, hidden_states: torch.Tensor, row_lengths: list[int], row_kwargs: list[dict], row_tokens=None):
    """``Qwen4MoeTextDecoderLayer.forward`` on rows of ``row_lengths`` tokens joined in ``hidden_states`` [1, L, H].
    ``row_tokens`` (``block_ap.token_pack.RowTokens``): the output of these tokens alone, [1, tokens, H]."""
    from auto_round.algorithms.quantization.block_ap.stream_kernels import inject

    if not len(row_lengths) == len(row_kwargs) > 0 or hidden_states.shape[:2] != (1, sum(row_lengths)):
        raise ValueError(f"{list(hidden_states.shape)} does not hold {len(row_kwargs)} rows of {row_lengths} tokens")
    if any(kw.get("cache") is not None for kw in row_kwargs):
        raise NotImplementedError("joined rows run without a cache")

    def per_row(x, fn):
        rows = zip(x.split(row_lengths, dim=1), row_lengths, row_kwargs)
        return torch.cat([fn(j, row, n, kw) for j, (row, n, kw) in enumerate(rows)], dim=1)

    def ple(_, row, n, kw):
        return layer.ple(row, kw["ple_input_ids"][:, :n], None, conv_mask=kw.get("conv_mask"))

    def mixer(j, row, n, kw):
        with contextlib.nullcontext() if row_tokens is None else row_tokens.mixer(j):
            if layer.layer_type == "linear_attention":
                return layer.linear_attn(row, attention_mask=kw.get("conv_mask"))
            # positions start at 0 in every row; a shared entry may be longer than this row
            position_embeddings = tuple(p[:, :n] for p in kw["position_embeddings"])
            with _DensePart(layer.self_attn, n if kw.get("unpadded") else 0) as part:
                mask = None if part.whole else kw.get("attention_mask")
                return layer.self_attn(row, position_embeddings, attention_mask=mask)[0]

    if layer.ple is not None:
        hidden_states = hidden_states + per_row(hidden_states, ple)
    x, hyper_input, weights = layer.attn_hyper_connection(hidden_states)
    y = per_row(x, mixer)
    if row_tokens is not None:  # from here on every token is on its own
        y, hyper_input, weights = row_tokens.take(y, hyper_input, weights)
    x, hyper_input, weights = layer.mlp_hyper_connection(inject(hyper_input, y, weights))
    return inject(hyper_input, layer.mlp(x), weights)


class _DensePart:
    """While an attention layer runs on a row of ``tokens`` tokens without padding (0: a row that may have some):
    ``reach``, how many of its first queries see every earlier token, and ``whole``, whether those are all of them."""

    current = None

    def __init__(self, attention, tokens: int):
        indexer = getattr(attention, "indexer", None)
        reach = indexer.token_budget + indexer.compress_ratio - 1 if tokens and indexer is not None else 0
        self.whole = 0 < tokens <= reach
        self.reach = 0 if self.whole or attention.config._attn_implementation != "sdpa" else reach

    def __enter__(self):
        type(self).current = self
        return self

    def __exit__(self, *_):
        type(self).current = None


class _MaskedRest:
    """The mask of the queries from ``first`` on; the ones before see every earlier token."""

    def __init__(self, first: int, mask: torch.Tensor):
        self.first, self.mask = first, mask


def _patch_attention(module) -> None:
    """Teach transformers' Qwen4-MoE attention :class:`_DensePart`: its indexer, the mask made from the indexer's choice
    and the attention function. Everything else runs as it did."""
    if getattr(module, "_dense_part", False):
        return
    choose, build, functions = (
        module.Qwen4MoeTextQSAIndexer.forward,
        module.build_attention_mask_from_topk,
        module.ALL_ATTENTION_FUNCTIONS,
    )

    @functools.wraps(choose)
    def indexer(self, hidden_states, position_embeddings, attention_mask, *args, **kwargs):
        if attention_mask is None:
            return None
        return choose(self, hidden_states, position_embeddings, attention_mask, *args, **kwargs)

    @functools.wraps(build)
    def mask_from_topk(config, topk_indices, query_states, kv_length):
        part = _DensePart.current
        if topk_indices is None:
            return None
        if part is None or not part.reach:
            return build(config, topk_indices=topk_indices, query_states=query_states, kv_length=kv_length)
        rest = dict(topk_indices=topk_indices[..., part.reach :, :], query_states=query_states[:, :, part.reach :])
        return _MaskedRest(part.reach, build(config, kv_length=kv_length, **rest))

    def attention(function, layer, query, key, value, mask, **kwargs):
        if not isinstance(mask, _MaskedRest):
            return function(layer, query, key, value, mask, **kwargs)
        n = mask.first
        dense = function(layer, query[:, :, :n], key[:, :, :n], value[:, :, :n], None, **kwargs)[0]
        rest = function(layer, query[:, :, n:], key, value, mask.mask, **kwargs)[0]
        return torch.cat([dense, rest], dim=1), None

    class Functions:
        def get_interface(self, *args, **kwargs):
            return functools.partial(attention, functions.get_interface(*args, **kwargs))

        def __getattr__(self, name):
            return getattr(functions, name)

    module.Qwen4MoeTextQSAIndexer.forward = indexer
    module.build_attention_mask_from_topk = mask_from_topk
    module.ALL_ATTENTION_FUNCTIONS = Functions()
    module._dense_part = True


def prepare_row_kwargs(kwargs: dict, tokens: int) -> dict:
    """``kwargs`` of one row, with whether it is free of padding: its compression mask counts 0, 1 .. ``tokens``. The
    answer is kept on the mask, which is looked at once (a host sync when it is on the GPU)."""
    mask = kwargs.get("attention_mask")
    if not torch.is_tensor(mask):
        return kwargs
    known = getattr(mask, "_unpadded", None)
    if known is None:
        full = tuple(mask.shape) == (1, tokens + 1)
        known = full and torch.equal(mask[0], torch.arange(tokens + 1, dtype=mask.dtype, device=mask.device))
        mask._unpadded = known
    return {**kwargs, "unpadded": known}


def enable_row_lengths(block) -> bool:
    """Teach the class of ``block`` the kwargs ``row_lengths`` and ``row_kwargs``; whether it can take joined rows.

    The calibration leaves the forward it captured the inputs through on the first block, as an attribute of the
    instance. The original forward would swallow ``row_lengths`` and run the joined rows as one, so that attribute is
    dropped; a block with any other forward of its own does not take joined rows.
    """
    cls = type(block)
    if cls.__name__ != "Qwen4MoeTextDecoderLayer":
        return getattr(cls, "supports_row_lengths", False)
    _patch_class(cls)
    own = block.__dict__.get("forward")
    if own is not None:
        if getattr(own, "__func__", None) not in (cls.forward, cls.forward.__wrapped__):
            return False
        del block.forward
    return True


def _patch_class(cls) -> None:
    if getattr(cls, "supports_row_lengths", False):
        return
    plain = cls.forward

    @functools.wraps(plain)
    def forward(self, hidden_states, *args, row_lengths=None, row_kwargs=None, row_tokens=None, **kwargs):
        if row_lengths is None:
            return plain(self, hidden_states, *args, **kwargs)
        return _joined_forward(self, hidden_states, row_lengths, row_kwargs, row_tokens)

    cls.forward = forward
    cls.supports_row_lengths = cls.needs_row_kwargs = cls.supports_row_tokens = True
    cls.prepare_row_kwargs = staticmethod(prepare_row_kwargs)
    _patch_attention(sys.modules[cls.__module__])
