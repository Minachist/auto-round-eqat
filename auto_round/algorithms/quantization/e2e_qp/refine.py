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
"""``refine_and_save``: EfficientQAT's stage 2 (E2E-QP) on a quantized checkpoint, the Python side of ``auto_round refine``."""

from __future__ import annotations

import glob
import os

from auto_round.algorithms.quantization.e2e_qp.config import E2EQPConfig


def resolve_checkpoint(path: str) -> str:
    """The directory holding the checkpoint's config.json: path itself, or its only subdirectory that has one
    (``quantize_and_save`` writes into ``<output_dir>/<model>-w<bits>g<group>``)."""
    if os.path.isfile(os.path.join(path, "config.json")):
        return path
    subs = sorted(d for d in glob.glob(os.path.join(path, "*")) if os.path.isfile(os.path.join(d, "config.json")))
    if len(subs) != 1:
        raise FileNotFoundError(f"{path}: no config.json, and {len(subs)} subdirectories have one (need exactly 1)")
    return subs[0]


def refine_and_save(model: str, config: E2EQPConfig, output_dir: str | None = None) -> dict | None:
    """Train the scales of the pack-quantized compressed-tensors checkpoint ``model`` against ``config.teacher_model``
    and write the result to ``output_dir`` (exactly there; it must not exist). The integers, every other tensor and the
    config stay the parent's. Run it under torchrun for several GPUs (the ranks share each update's rows).

    Returns the run's result (also written to ``<output_dir>/e2e_qp_result.json``) on rank 0, None elsewhere and with
    ``config.cache_only``.
    """
    import json

    from auto_round.algorithms.quantization.e2e_qp.config import resolve_defaults

    ckpt = resolve_checkpoint(model)
    with open(os.path.join(ckpt, "config.json")) as f:
        model_type = json.load(f).get("model_type", "")
    if model_type == "qwen4_moe":
        from auto_round.algorithms.quantization.e2e_qp.qwen4_moe import train_scales_qwen4

        return train_scales_qwen4(resolve_defaults(config, "qwen4_moe"), ckpt, output_dir)
    if model_type == "mistral_large5":
        from auto_round.algorithms.quantization.e2e_qp.mistral_large5 import train_scales_ml5

        return train_scales_ml5(resolve_defaults(config, "mistral_large5"), ckpt, output_dir)
    from auto_round.algorithms.quantization.e2e_qp.dense import train_scales
    from auto_round.algorithms.transforms.residual_rotation.rotation import check_same_coordinates

    check_same_coordinates(ckpt, config.teacher_model)

    return train_scales(resolve_defaults(config, "dense"), ckpt, output_dir)
