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
"""Start Block-AP from another quantization of the same model (a compressed-tensors checkpoint)."""

from __future__ import annotations

import json
import os

import torch


class CompressedTensorsInit:
    """Integers, scales and zero points of a pack-quantized compressed-tensors checkpoint.

    ``get(name)`` returns ``(q_minus_zp, scale, zero_point)`` for the linear ``name``
    (``q_minus_zp`` int16 ``[out, in]``, ``scale`` float ``[out, groups]``, ``zero_point``
    integer-valued float ``[out, groups]`` or ``None`` when symmetric), or ``None`` when the
    checkpoint does not quantize that layer. The dequantized weight is
    ``q_minus_zp * scale`` per group.
    """

    def __init__(self, path: str) -> None:
        self.path = path
        with open(os.path.join(path, "config.json")) as fh:
            config = json.load(fh)["quantization_config"]
        groups = list(config["config_groups"].values())
        if len(groups) != 1:
            raise NotImplementedError("Block-AP init_from supports one config group")
        weights = groups[0]["weights"]
        self.bits = int(weights["num_bits"])
        self.group_size = int(weights["group_size"])
        self.symmetric = bool(weights["symmetric"])
        index = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as fh:
                self.weight_map = json.load(fh)["weight_map"]
        else:
            self.weight_map = None
        self._handles = {}

    def _tensor(self, key: str) -> torch.Tensor | None:
        from safetensors import safe_open

        filename = self.weight_map.get(key) if self.weight_map is not None else "model.safetensors"
        if filename is None:
            return None
        handle = self._handles.get(filename)
        if handle is None:
            handle = self._handles[filename] = safe_open(os.path.join(self.path, filename), framework="pt")
        return handle.get_tensor(key) if key in handle.keys() else None

    def get(self, name: str):
        from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

        packed = self._tensor(f"{name}.weight_packed")
        if packed is None:
            return None
        shape = torch.Size(self._tensor(f"{name}.weight_shape").tolist())
        scale = self._tensor(f"{name}.weight_scale").float()
        q = unpack_from_int32(packed, self.bits, shape).to(torch.int16)
        zero_point = None
        if not self.symmetric:
            zp = unpack_from_int32(
                self._tensor(f"{name}.weight_zero_point"), self.bits, (shape[0], scale.shape[-1]), packed_dim=0
            ).to(torch.int16)
            q = q - zp.repeat_interleave(self.group_size, dim=1)
            # compressed-tensors stores signed integers; AutoRound's asym zero point is unsigned
            zero_point = (zp + 2 ** (self.bits - 1)).float()
        return q, scale, zero_point


class ShardTensors:
    """The tensors in a directory of safetensors shards that has no index yet (a run that was stopped)."""

    def __init__(self, path: str) -> None:
        from safetensors import safe_open

        self.path = path
        self._where = {}
        for name in sorted(os.listdir(path)):
            if name.endswith(".safetensors"):
                handle = safe_open(os.path.join(path, name), framework="pt")
                self._where.update({key: handle for key in handle.keys()})
        if not self._where:
            raise ValueError(f"Block-AP tuned_blocks: no safetensors shard in {path}")

    def __contains__(self, key: str) -> bool:
        return key in self._where

    def __getitem__(self, key: str) -> torch.Tensor:
        return self._where[key].get_tensor(key)

    def has_linear(self, name: str) -> bool:
        return all(f"{name}.{part}" in self for part in ("weight_packed", "weight_shape", "weight_scale"))

    def linear(self, name: str, bits: int, sym: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Integers ``[out, in]`` and scales ``[out, groups]`` of a symmetric pack-quantized linear."""
        from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

        if not sym or f"{name}.weight_zero_point" in self:
            raise NotImplementedError("Block-AP tuned_blocks supports symmetric quantization only")
        shape = torch.Size(self[f"{name}.weight_shape"].tolist())
        packed = self[f"{name}.weight_packed"]
        return unpack_from_int32(packed, bits, shape), self[f"{name}.weight_scale"].float()
