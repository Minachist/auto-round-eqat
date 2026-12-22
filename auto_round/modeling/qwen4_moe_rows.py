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
"""

from __future__ import annotations

import functools

import torch


def _joined_forward(layer, hidden_states: torch.Tensor, row_lengths: list[int], row_kwargs: list[dict]):
    """``Qwen4MoeTextDecoderLayer.forward`` on rows of ``row_lengths`` tokens joined in ``hidden_states`` [1, L, H]."""
    if not len(row_lengths) == len(row_kwargs) > 0 or hidden_states.shape[:2] != (1, sum(row_lengths)):
        raise ValueError(f"{list(hidden_states.shape)} does not hold {len(row_kwargs)} rows of {row_lengths} tokens")
    if any(kw.get("cache") is not None for kw in row_kwargs):
        raise NotImplementedError("joined rows run without a cache")

    def per_row(x, fn):
        rows = zip(x.split(row_lengths, dim=1), row_lengths, row_kwargs)
        return torch.cat([fn(row, n, kw) for row, n, kw in rows], dim=1)

    def ple(row, n, kw):
        return layer.ple(row, kw["ple_input_ids"][:, :n], None, conv_mask=kw.get("conv_mask"))

    def mixer(row, n, kw):
        if layer.layer_type == "linear_attention":
            return layer.linear_attn(row, attention_mask=kw.get("conv_mask"))
        # positions start at 0 in every row; a shared entry may be longer than this row
        position_embeddings = tuple(p[:, :n] for p in kw["position_embeddings"])
        return layer.self_attn(row, position_embeddings, attention_mask=kw.get("attention_mask"))[0]

    if layer.ple is not None:
        hidden_states = hidden_states + per_row(hidden_states, ple)
    for connection, fn in (
        (layer.attn_hyper_connection, lambda x: per_row(x, mixer)),
        (layer.mlp_hyper_connection, layer.mlp),
    ):
        x, hyper_input, weights = connection(hidden_states)
        hidden_states = hyper_input + (fn(x).unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)
    return hidden_states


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
    def forward(self, hidden_states, *args, row_lengths=None, row_kwargs=None, **kwargs):
        if row_lengths is None:
            return plain(self, hidden_states, *args, **kwargs)
        return _joined_forward(self, hidden_states, row_lengths, row_kwargs)

    cls.forward = forward
    cls.supports_row_lengths = cls.needs_row_kwargs = True
