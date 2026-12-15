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
"""Model adapters of the E2E-QP trainers: where a model keeps its text decoder, embedding and head, how its BF16
weights are loaded, and which models a trainer refuses.

One adapter per architecture that has been run end to end; nothing speculative. A model no adapter matches is refused
before anything is loaded (NotImplementedError).
"""

from __future__ import annotations

import json
import os

MOE_KEYS = ("num_experts", "num_local_experts", "n_routed_experts")


def _config(path_or_cfg) -> dict:
    if isinstance(path_or_cfg, dict):
        return path_or_cfg
    with open(os.path.join(path_or_cfg, "config.json")) as f:
        return json.load(f)


class Qwen35DenseAdapter:
    """Qwen3.5 / Qwen3.8 dense (model_type qwen3_5: hybrid linear / full attention, vision tower and MTP left out of the
    student and the teacher)."""

    name = "qwen3_5"
    embed_name = "model.language_model.embed_tokens.weight"

    @staticmethod
    def matches(cfg: dict) -> bool:
        text = cfg.get("text_config") or cfg
        return cfg.get("model_type") == "qwen3_5" and not any(text.get(k) or cfg.get(k) for k in MOE_KEYS)

    @staticmethod
    def load_model(path: str, *, device: str | None = None, dtype: str = "bfloat16"):
        """The BF16 model without its vision tower (transformers does not load the MTP weights of this architecture)."""
        import torch
        import transformers
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(path)
        cls = getattr(transformers, cfg.architectures[0])
        # use_kernels=False: by default from_pretrained marks the model for the Hub's kernels, and every change of
        # train()/eval() then swaps the RMSNorms, the gated norm and SiLU for kernels fetched from the Hub, dropping
        # the forwards fuse_norms gave them (the student and the teacher would no longer run the code here)
        model = cls.from_pretrained(path, dtype=getattr(torch, dtype), low_cpu_mem_usage=True, use_kernels=False)
        model.eval()
        if hasattr(model.model, "visual"):
            del model.model.visual
        if device:
            model = model.to(device)
        return model

    @staticmethod
    def text(model):
        """The text decoder (embedding, layers, final norm)."""
        return model.model.language_model

    @staticmethod
    def tied(ckpt: str) -> bool:
        cfg = _config(ckpt)
        return bool(cfg.get("tie_word_embeddings") or (cfg.get("text_config") or {}).get("tie_word_embeddings"))


ADAPTERS = (Qwen35DenseAdapter,)


def resolve_adapter(model_dir_or_cfg):
    """The adapter of a model directory (or its config dict); NotImplementedError when no adapter matches."""
    cfg = _config(model_dir_or_cfg)
    for a in ADAPTERS:
        if a.matches(cfg):
            return a()
    raise NotImplementedError(
        f"model_type {cfg.get('model_type')!r}: no E2E-QP dense adapter (known: "
        f"{[a.name for a in ADAPTERS]}; mixtures of experts have their own trainer)"
    )
