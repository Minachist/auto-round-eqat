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
"""Finish a compressed-tensors checkpoint so vLLM can serve it as shipped.

Works on the files AutoRound has already written, so it runs the same whether
it is called at the end of ``quantize_and_save(..., ct_finalize={...})`` or
afterwards on an existing export::

    python -m auto_round.export.formats.compressed_tensors.finalize \\
        --src <export dir> --out <finished dir> --source <original model> --config finalize.json

``--out`` is built from hardlinks; every file this module changes is replaced
with ``os.replace`` so the ``--src`` files are never modified.

Steps, each optional (keys of the config dict):

``prune_empty``   drop zero-element tensors (placeholders left by modules that were
                  swapped out while quantizing, e.g. a disk-backed n-gram table).
``rtn``           RTN-quantize tensors AutoRound cannot export itself, e.g.
                  ``{"embed_tokens": {"bits": 8, "group_size": 128}, "lm_head": {...}}``.
                  Keys match the end of the module name; ``mtp.*`` is never touched.
``mtp``           quantize the MTP Linears from the original checkpoint
                  (``{"bits": 5, "group_size": 128, "sym": true}``); transformers never
                  instantiates them, so AutoRound exports them in BF16.
``splice``        copy tensors missing from the export out of the original checkpoint,
                  by name prefix (``["model.language_model.layers.1.ple.ple_embedding.ngram_embedding."]``).
                  ``{tag: [prefixes]}`` names the shards ``model-extra-<tag>-*``. A part that needs more than a copy is
                  ``{tag: {"prefixes": [...], "drop": [regex], "quantize": {regex: {"bits": 4, "group_size": 32}}}}``:
                  ``drop`` leaves tensors out, ``quantize`` RTN-quantizes the weights whose module name matches (the
                  first rule that matches counts; MXFP4 and FP8 originals are converted to BF16 first). With
                  ``"full_range": true`` in a rule the scales are signed and fp16, like those AutoRound trains.
                  ``splice_link_from`` (or ``--splice-link-from``): a finished export whose shard of the
                  same name holds the same tensors is hardlinked instead (checked byte for byte).
``rename``        rename tensors to the names the serving engine loads: ``{regex: replacement}``, applied in order
                  with ``re.sub`` to every tensor name, the index, and the module names in quantization_config
                  (``{"(\\.mlp\\.experts\\.\\d+)\\.up_proj\\.": "\\1.w1."}``). The data are copied as they are.
``check_source``  stop when a module of the original is neither in the export nor declared, e.g. a vision tower nobody
                  copied. ``true``, or ``{"exported": [regex], "dropped": [regex]}``: tensors that the export
                  holds under other names, and tensors left out on purpose (``drop`` of a splice part counts too).
``copy_files``    byte-copy these files from the original (``save_pretrained`` rewrites
                  generation_config.json and drops ``processor_class``).
``copy_dirs``     copy these directories from the original (e.g. a second tokenizer).
``remove_stray``  remove these files from the export when the original has none (tokenizer files the export
                  wrote that would win over the original's own).
``restore_config`` put back the keys of the original config.json (top level, text_config, vision_config) that
                  the export dropped; quantization_config and the exported keys stay. Runs last.
``config_groups`` rebuild ``quantization_config`` from the tensors actually written:
                  one group per (bits, group_size, symmetric), routed experts as a
                  layer-index regex, embed/lm_head as ``re:`` targets, everything else
                  by name; packed layers leave ``ignore``; ``layer_types`` restored;
                  ``quantization_config.json`` kept in sync.
``engine_config`` write the quantization into another config file too, for an engine that does not read config.json:
                  ``{"file": "params.json", "key": "quantization", "modules": {regex: replacement}}``. The targets
                  are patterns made from the tensors written; ``modules`` gives the engine's module names where they
                  differ from the tensor names. ``ignore`` adds patterns, ``remove`` drops top-level keys of the file.
"""

from __future__ import annotations

import argparse
import collections
import copy
import glob
import json
import os
import re
import shutil
import struct
import tempfile
from typing import Optional

import torch

from auto_round.logger import logger

INDEX_NAME = "model.safetensors.index.json"

DEFAULT_COPY_FILES = (
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "LICENSE",
    "tokenizer_config.json",
)

DEFAULT_MTP_PATTERN = r"^mtp\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"

# Routed experts of the text model.  Every per-expert Linear is listed in the
# checkpoint; vLLM resolves the fused MoE scheme from expert 0's projections, so
# a regex over the layer index covers them.  ``re:`` targets are matched with
# re.match against both the checkpoint name (model.language_model.layers.N...)
# and vLLM's runtime prefixes (model.layers.N / language_model.model.layers.N);
# the (model|language_model) head keeps mtp.* out.  The second form is Mistral 5's
# (model.layers.N, experts renamed to w1 / w2).
_EXPERT_RE = re.compile(
    r"^model\.(?:language_model\.layers\.(\d+)\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)"
    r"|layers\.(\d+)\.mlp\.experts\.\d+\.(?:w1|w2))$"
)
_EXPERTS_ALL_TARGET = r"re:(model|language_model)\..*\.mlp\.experts\..*"
_SPECIAL_TARGETS = (("embed_tokens", "re:.*embed_tokens"), ("lm_head", "re:.*lm_head"))

# embed has ~1.3e9 elements; quantize() allocates several input-sized temporaries.
_RTN_ROWS = 32768


# ---------------------------------------------------------------------------
# small file helpers
# ---------------------------------------------------------------------------


def _read_header(path: str) -> dict:
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    return header


def _load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _write_json(path: str, data: dict) -> None:
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=os.path.dirname(path))
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def _save_shard(tensors: dict, path: str) -> None:
    from safetensors.torch import save_file

    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=os.path.dirname(path))
    os.close(fd)
    try:
        save_file(tensors, tmp, metadata={"format": "pt"})
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _load_shard(path: str, skip: set = frozenset()) -> dict:
    from safetensors import safe_open

    out = {}
    with safe_open(path, framework="pt") as f:
        for name in f.keys():
            if name not in skip:
                out[name] = f.get_tensor(name)
    return out


class _Checkpoint:
    """The export directory: index plus lazily read shard headers."""

    def __init__(self, model_dir: str):
        self.dir = model_dir
        self.index_path = os.path.join(model_dir, INDEX_NAME)
        if os.path.exists(self.index_path):
            self.index = _load_json(self.index_path)
        else:
            single = os.path.join(model_dir, "model.safetensors")
            self.index = {"metadata": {}, "weight_map": {k: "model.safetensors" for k in _read_header(single)}}
        self.weight_map: dict = self.index["weight_map"]

    def headers(self) -> dict:
        out = {}
        for shard in sorted(set(self.weight_map.values())):
            for name, entry in _read_header(os.path.join(self.dir, shard)).items():
                if self.weight_map.get(name) == shard:
                    out[name] = entry
        return out

    def save_index(self) -> None:
        referenced = set(self.weight_map.values())
        self.index.setdefault("metadata", {})["total_size"] = sum(
            os.path.getsize(os.path.join(self.dir, f)) for f in referenced
        )
        _write_json(self.index_path, self.index)

    def drop_unreferenced_shards(self) -> None:
        referenced = set(self.weight_map.values())
        for path in glob.glob(os.path.join(self.dir, "*.safetensors")):
            if os.path.basename(path) not in referenced:
                logger.info(f"ct_finalize: removing unreferenced {os.path.basename(path)}")
                os.remove(path)


class _Source:
    """The original (BF16) checkpoint."""

    def __init__(self, source_dir: str):
        self.dir = source_dir
        # transformers' index, else the one of Mistral's own format
        for name in (INDEX_NAME, "consolidated.safetensors.index.json"):
            index_path = os.path.join(source_dir, name)
            if os.path.exists(index_path):
                self.weight_map = _load_json(index_path)["weight_map"]
                break
        else:
            self.weight_map = {
                k: "model.safetensors" for k in _read_header(os.path.join(source_dir, "model.safetensors"))
            }

    def get(self, names: list[str]) -> dict:
        from safetensors import safe_open

        by_shard = collections.defaultdict(list)
        for name in names:
            by_shard[self.weight_map[name]].append(name)
        out = {}
        for shard, shard_names in by_shard.items():
            with safe_open(os.path.join(self.dir, shard), framework="pt") as f:
                for name in shard_names:
                    out[name] = f.get_tensor(name)
        return out


# ---------------------------------------------------------------------------
# quantization primitives (compressed_tensors' own, so the layout always matches)
# ---------------------------------------------------------------------------


def _rtn_group_sym(weight: torch.Tensor, bits: int, group_size: int, device) -> dict:
    """Symmetric group RTN of an [out, in] tensor into the pack-quantized triple."""
    from compressed_tensors.compressors.pack_quantized import pack_to_int32  # pylint: disable=E0401
    from compressed_tensors.quantization import (  # pylint: disable=E0401
        QuantizationArgs,
        QuantizationStrategy,
        QuantizationType,
    )
    from compressed_tensors.quantization.lifecycle.forward import quantize  # pylint: disable=E0401
    from compressed_tensors.quantization.utils.helpers import calculate_qparams  # pylint: disable=E0401

    args = QuantizationArgs(
        num_bits=bits,
        symmetric=True,
        group_size=group_size,
        strategy=QuantizationStrategy.GROUP,
        type=QuantizationType.INT,
    )
    rows, cols = weight.shape
    if cols % group_size:
        raise ValueError(f"in_features {cols} is not divisible by group_size {group_size}")
    packed, scales = [], []
    for start in range(0, rows, _RTN_ROWS):
        block = weight[start : start + _RTN_ROWS].to(device, torch.float32)
        grouped = block.reshape(block.shape[0], cols // group_size, group_size)
        scale, zp = calculate_qparams(grouped.amin(-1), grouped.amax(-1), args)
        q = quantize(x=block, scale=scale, zero_point=zp, args=args, dtype=torch.int8)
        packed.append(pack_to_int32(q, bits).cpu())
        scales.append(scale.to(torch.bfloat16).cpu())
        del block, grouped, q
    return {
        "weight_packed": torch.cat(packed, 0).contiguous(),
        "weight_scale": torch.cat(scales, 0).contiguous(),
        "weight_shape": torch.tensor([rows, cols], dtype=torch.int64),
    }


def _quantize_linear(weight: torch.Tensor, bits: int, group_size: int, sym: bool) -> dict:
    """Quantize + pack one Linear with compressed_tensors' compress_module."""
    from compressed_tensors.compressors import compress_module  # pylint: disable=E0401
    from compressed_tensors.quantization import (  # pylint: disable=E0401
        QuantizationArgs,
        QuantizationScheme,
        QuantizationStrategy,
        initialize_module_for_quantization,
    )
    from compressed_tensors.quantization.utils import calculate_qparams  # pylint: disable=E0401

    out_f, in_f = weight.shape
    lin = torch.nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        lin.weight.copy_(weight)
    args = QuantizationArgs(
        num_bits=bits,
        type="int",
        symmetric=sym,
        strategy=QuantizationStrategy.GROUP if group_size > 0 else QuantizationStrategy.CHANNEL,
        group_size=group_size if group_size > 0 else None,
        observer="memoryless_minmax",
    )
    initialize_module_for_quantization(
        lin, QuantizationScheme(targets=["Linear"], weights=args), force_zero_point=not sym
    )
    x = weight.to(torch.float32)
    if group_size > 0:
        x = x.reshape(out_f, in_f // group_size, group_size)
        mn, mx = x.amin(-1), x.amax(-1)
    else:
        mn, mx = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    scale, zp = calculate_qparams(mn, mx, args)
    with torch.no_grad():
        lin.weight_scale.copy_(scale.to(lin.weight_scale.dtype).reshape(lin.weight_scale.shape))
        if hasattr(lin, "weight_zero_point"):
            lin.weight_zero_point.copy_(zp.to(lin.weight_zero_point.dtype).reshape(lin.weight_zero_point.shape))
    compress_module(lin)
    return {n: p.detach().clone() for n, p in list(lin.named_parameters()) + list(lin.named_buffers())}


def _quantize_full_range(weight: torch.Tensor, bits: int, group_size: int) -> dict:
    """Symmetric group RTN with AutoRound's signed scale: the larger side of a group maps to -2^(bits-1)."""
    from compressed_tensors.compressors.pack_quantized import pack_to_int32  # pylint: disable=E0401

    rows, cols = weight.shape
    if group_size <= 0:
        group_size = cols
    if cols % group_size:
        raise ValueError(f"in_features {cols} is not divisible by group_size {group_size}")
    half = 2 ** (bits - 1)
    x = weight.to(torch.float32).reshape(rows, cols // group_size, group_size)
    low, high = -x.amin(-1).clamp(max=0), x.amax(-1).clamp(min=0)
    scale = torch.where(high < low, low, -high) / half
    scale = torch.where(scale < 0, scale.clamp(-1e4, -1e-4), scale.clamp(1e-4, 1e4)).to(torch.float16)
    q = torch.round(x / scale.float().unsqueeze(-1)).clamp(-half, half - 1).to(torch.int8).reshape(rows, cols)
    return {
        "weight_packed": pack_to_int32(q, bits).cpu().contiguous(),
        "weight_scale": scale.cpu().contiguous(),
        "weight_shape": torch.tensor([rows, cols], dtype=torch.int64),
    }


# ---------------------------------------------------------------------------
# weights of the original that are quantized already
# ---------------------------------------------------------------------------


def _read_mxfp4(source: _Source, stem: str, weight: torch.Tensor):
    """Two E2M1 values per byte, one E8M0 scale (a byte too) for 32 values."""
    name = f"{stem}.weight_scale"
    if weight.dtype != torch.uint8 or name not in source.weight_map:
        return None
    scale = source.get([name])[name]
    if scale.dtype != torch.uint8 or scale.shape[-1] * 16 != weight.shape[-1]:
        return None
    from auto_round.modeling.mistral_large5 import dequantize_mxfp4_e8m0

    return dequantize_mxfp4_e8m0(weight, scale), {name}


def _read_fp8(source: _Source, stem: str, weight: torch.Tensor):
    """FP8 with a scale per tensor, channel or block."""
    names = [n for n in (f"{stem}.weight_scale_inv", f"{stem}.weight_scale") if n in source.weight_map]
    if weight.dtype != torch.float8_e4m3fn or not names:
        return None
    from auto_round.utils.missing_tensors import _dequant_fp8_linear_weight

    scale, block = source.get(names[:1])[names[0]], None
    if scale.dim() >= 2 and scale.shape != weight.shape:
        block = [weight.shape[-2] // scale.shape[-2], weight.shape[-1] // scale.shape[-1]]
        block = block if max(block) > 1 else None
    return _dequant_fp8_linear_weight(weight, scale, block).to(torch.bfloat16), set(names)


# (source, module name, stored weight) -> (float weight, the other tensors it used), or None when it is another format
_SOURCE_FORMATS = (_read_mxfp4, _read_fp8)


def _read_weight(source: _Source, stem: str) -> tuple[torch.Tensor, set]:
    weight = source.get([f"{stem}.weight"])[f"{stem}.weight"]
    if weight.dtype in (torch.bfloat16, torch.float16, torch.float32):
        return weight, set()
    for read in _SOURCE_FORMATS:
        got = read(source, stem, weight)
        if got is not None:
            return got
    raise ValueError(f"ct_finalize splice: cannot read {stem}.weight ({weight.dtype}); add a reader to _SOURCE_FORMATS")


# ---------------------------------------------------------------------------
# steps
# ---------------------------------------------------------------------------


def _prune_empty(ckpt: _Checkpoint) -> None:
    empties = collections.defaultdict(set)
    for shard in sorted(set(ckpt.weight_map.values())):
        for name, entry in _read_header(os.path.join(ckpt.dir, shard)).items():
            numel = 1
            for dim in entry["shape"]:
                numel *= dim
            if numel == 0:
                empties[shard].add(name)
    for shard, names in empties.items():
        # The index only narrows which shards a loader opens; vLLM yields every
        # tensor in an opened shard, so the placeholder has to leave the file.
        path = os.path.join(ckpt.dir, shard)
        _save_shard(_load_shard(path, skip=names), path)
        for name in names:
            ckpt.weight_map.pop(name, None)
    if empties:
        logger.info(f"ct_finalize: removed {sum(len(v) for v in empties.values())} zero-element tensors")


def _rtn(ckpt: _Checkpoint, spec: dict, device) -> None:
    targets = {}
    for name in ckpt.weight_map:
        if not name.endswith(".weight") or name.startswith("mtp."):
            continue
        module = name[: -len(".weight")]
        for suffix, cfg in spec.items():
            if module == suffix or module.endswith("." + suffix):
                targets[name] = (int(cfg.get("bits", 8)), int(cfg.get("group_size", 128)))
    missing = [s for s in spec if not any(n[: -len(".weight")].split(".")[-1] == s for n in targets)]
    if missing:
        already = [s for s in missing if any(k.endswith(s + ".weight_packed") for k in ckpt.weight_map)]
        if len(already) != len(missing):
            raise ValueError(f"ct_finalize rtn: no BF16 weight found for {sorted(set(missing) - set(already))}")
        logger.info(f"ct_finalize rtn: {already} already quantized")
    owner = {n: ckpt.weight_map[n] for n in targets}
    for shard in sorted(set(owner.values())):
        path = os.path.join(ckpt.dir, shard)
        tensors = _load_shard(path)
        for name in [n for n in targets if owner[n] == shard]:
            bits, gs = targets[name]
            logger.info(f"ct_finalize rtn: {name} {tuple(tensors[name].shape)} -> INT{bits} g{gs}")
            parts = _rtn_group_sym(tensors.pop(name), bits, gs, device)
            stem = name[: -len(".weight")]
            del ckpt.weight_map[name]
            for suffix, value in parts.items():
                tensors[f"{stem}.{suffix}"] = value
                ckpt.weight_map[f"{stem}.{suffix}"] = shard
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        _save_shard(tensors, path)
        del tensors


def _mtp(ckpt: _Checkpoint, source: _Source, spec: dict) -> None:
    bits, gs, sym = int(spec["bits"]), int(spec.get("group_size", 128)), bool(spec.get("sym", True))
    pattern = re.compile(spec.get("pattern", DEFAULT_MTP_PATTERN))
    names = sorted(n for n in source.weight_map if n.startswith("mtp."))
    if not names:
        raise ValueError("ct_finalize mtp: the source checkpoint has no mtp.* tensors")
    tensors = source.get(names)
    shard, linears = {}, []
    for name, value in tensors.items():
        stem = name[: -len(".weight")] if name.endswith(".weight") else None
        if stem is not None and pattern.match(stem):
            for suffix, q in _quantize_linear(value, bits, gs, sym).items():
                shard[f"{stem}.{suffix}"] = q
            linears.append(stem)
        else:
            shard[name] = value
    logger.info(f"ct_finalize mtp: {len(linears)} Linears -> INT{bits} g{gs} sym={sym}")
    _save_shard(shard, os.path.join(ckpt.dir, "model-mtp.safetensors"))
    for stem in linears:  # the BF16 copies AutoRound exported would shadow the packed ones
        ckpt.weight_map.pop(f"{stem}.weight", None)
    for name in shard:
        ckpt.weight_map[name] = "model-mtp.safetensors"
    ckpt.drop_unreferenced_shards()


def _remove_tensors(ckpt: _Checkpoint, names: set) -> None:
    """Take *names* out of the shards too: a loader reads every tensor of a shard it opens."""
    for shard in sorted({ckpt.weight_map[name] for name in names}):
        path = os.path.join(ckpt.dir, shard)
        rest = _load_shard(path, skip=names)
        if rest:
            _save_shard(rest, path)
        else:
            os.remove(path)
    for name in names:
        del ckpt.weight_map[name]


def _splice_part(ckpt: _Checkpoint, source: _Source, tag: str, part: dict, device, link_from: str | None) -> None:
    """Copy one part of the original, leave out ``drop`` and quantize the modules that ``quantize`` names."""
    unknown = set(part) - {"prefixes", "drop", "quantize"}
    if unknown or not part.get("prefixes"):
        raise ValueError(f"ct_finalize splice {tag}: needs prefixes, unknown keys {sorted(unknown)}")
    prefixes = tuple(part["prefixes"])
    unused = [p for p in prefixes if not any(n.startswith(p) for n in source.weight_map)]
    if unused:
        raise ValueError(f"ct_finalize splice {tag}: the original has no tensor {unused}")
    names = {n for n in source.weight_map if n.startswith(prefixes)}
    leave = {n for n in names if any(re.search(p, n) for p in part.get("drop") or [])}

    rules = [(re.compile(p), rule) for p, rule in (part.get("quantize") or {}).items()]
    for pattern, rule in rules:
        if "bits" not in rule or set(rule) - {"bits", "group_size", "sym", "full_range"}:
            raise ValueError(f"ct_finalize splice {tag}: {pattern.pattern} needs bits; got {rule}")
        if rule.get("full_range") and not rule.get("sym", True):
            raise ValueError(f"ct_finalize splice {tag}: full_range is symmetric")
    scheme = {}
    for name in sorted(names - leave):
        stem = name.removesuffix(".weight")
        rule = next((r for p, r in rules if p.search(stem)), None) if stem != name else None
        if rule is not None:
            scheme[stem] = rule
    idle = [p.pattern for p, r in rules if not any(r is got for got in scheme.values())]
    if idle:
        raise ValueError(f"ct_finalize splice {tag}: no weight is quantized by {idle}")

    _remove_tensors(ckpt, {n for n in leave if n in ckpt.weight_map})
    by_shard = collections.defaultdict(list)
    for stem in scheme:
        by_shard[source.weight_map[f"{stem}.weight"]].append(stem)
    written, raw = {}, set()
    for number, shard in enumerate(sorted(by_shard), 1):
        filename = f"model-extra-{tag}-int-{number:05d}-of-{len(by_shard):05d}.safetensors"
        out = {}
        for stem in by_shard[shard]:
            rule = scheme[stem]
            bits, gs = int(rule["bits"]), int(rule.get("group_size", 128))
            weight, used = _read_weight(source, stem)
            leave |= {f"{stem}.weight", *used}
            if f"{stem}.weight_packed" in ckpt.weight_map:
                continue
            raw |= {f"{stem}.weight", *used}
            if rule.get("full_range"):
                packed = _quantize_full_range(weight.to(device), bits, gs)
            else:
                packed = _quantize_linear(weight, bits, gs, bool(rule.get("sym", True)))
            out.update({f"{stem}.{suffix}": q for suffix, q in packed.items()})
        if out:
            _save_shard(out, os.path.join(ckpt.dir, filename))
            written.update(dict.fromkeys(out, filename))
    # copies the export made itself would shadow the packed tensors (the names can be the same: weight_scale)
    _remove_tensors(ckpt, {n for n in raw if n in ckpt.weight_map})
    ckpt.weight_map.update(written)
    kinds = collections.Counter(f"INT{r['bits']} g{r.get('group_size', 128)}" for r in scheme.values())
    logger.info(f"ct_finalize splice {tag}: quantized {dict(kinds)}")
    _splice_one(ckpt, source, list(prefixes), f"model-extra-{tag}", link_from, leave)


def _splice(ckpt: _Checkpoint, source: _Source, spec, link_from: str | None = None, device="cpu") -> None:
    """*spec*: list of name prefixes, or {tag: [prefixes] or a part} to name the shards model-extra-<tag>-*."""
    if isinstance(spec, dict):
        for tag, part in spec.items():
            if isinstance(part, dict):
                _splice_part(ckpt, source, tag, part, device, link_from)
            else:
                _splice_one(ckpt, source, list(part), f"model-extra-{tag}", link_from)
    else:
        _splice_one(ckpt, source, list(spec), "model-extra", link_from)


def _same_shard(path: str, source: _Source, names: list[str]) -> bool:
    """True if the shard at *path* holds exactly *names* with the original's bytes (checked tensor by tensor)."""
    from safetensors import safe_open

    header = _read_header(path)
    if sorted(header) != sorted(names):
        return False
    with safe_open(path, framework="pt") as f:
        for name in names:
            want = source.get([name])[name]
            have = f.get_tensor(name)
            if have.dtype != want.dtype or have.shape != want.shape or not torch.equal(have, want):
                return False
            del want, have
    return True


def _splice_one(
    ckpt: _Checkpoint,
    source: _Source,
    prefixes: list[str],
    stem: str,
    link_from: str | None = None,
    leave: set = frozenset(),
) -> None:
    wanted = sorted(
        n for n in source.weight_map if n.startswith(tuple(prefixes)) and n not in ckpt.weight_map and n not in leave
    )
    if not wanted:
        logger.info(f"ct_finalize splice {stem}: nothing missing")
        return
    by_source_shard = collections.defaultdict(list)
    for name in wanted:
        by_source_shard[source.weight_map[name]].append(name)
    # one output shard per source shard; the tensors are copied as they are
    sources = sorted(by_source_shard)
    linked = 0
    for number, src_shard in enumerate(sources, 1):
        filename = f"{stem}-{number:05d}-of-{len(sources):05d}.safetensors"
        dst = os.path.join(ckpt.dir, filename)
        other = os.path.join(link_from, filename) if link_from else None
        if other and os.path.isfile(other) and _same_shard(other, source, by_source_shard[src_shard]):
            # the same tensors are already on this filesystem (an earlier finished export): share the file
            fd, tmp = tempfile.mkstemp(prefix=filename + ".", suffix=".tmp", dir=ckpt.dir)
            os.close(fd)
            os.unlink(tmp)
            os.link(other, tmp)
            os.replace(tmp, dst)
            linked += 1
        else:
            _save_shard(source.get(by_source_shard[src_shard]), dst)
        for name in by_source_shard[src_shard]:
            ckpt.weight_map[name] = filename
    logger.info(
        f"ct_finalize splice {stem}: {len(wanted)} tensors in {len(sources)} shards"
        + (f" ({linked} hardlinked from {link_from})" if link_from else "")
    )


def _rename(ckpt: _Checkpoint, spec: dict) -> None:
    """Rename tensors by ``{regex: replacement}``. Only the shard headers and the index change."""
    rules = [(re.compile(pattern), repl) for pattern, repl in spec.items()]
    # a loader can skip a name it does not know without an error, so a rule that does nothing is refused
    unused = [p.pattern for p, _ in rules if not any(p.search(name) for name in ckpt.weight_map)]
    if unused:
        raise ValueError(f"ct_finalize rename: no tensor matches {unused}")

    def new_name(name: str) -> str:
        for pattern, repl in rules:
            name = pattern.sub(repl, name)
        return name

    weight_map = {new_name(name): shard for name, shard in ckpt.weight_map.items()}
    if len(weight_map) != len(ckpt.weight_map):
        raise ValueError("ct_finalize rename: two tensors would get the same name")
    renamed = len(weight_map.keys() - ckpt.weight_map.keys())
    for shard in sorted(set(ckpt.weight_map.values())):
        path = os.path.join(ckpt.dir, shard)
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(size))
        new = {(k if k == "__metadata__" else new_name(k)): v for k, v in header.items()}
        if len(new) != len(header):
            raise ValueError(f"ct_finalize rename: two tensors of {shard} would get the same name")
        if new.keys() == header.keys():
            continue
        raw = json.dumps(new, separators=(",", ":"), ensure_ascii=False).encode()
        raw += b" " * (-len(raw) % 8)
        fd, tmp = tempfile.mkstemp(prefix=shard + ".", suffix=".tmp", dir=ckpt.dir)
        try:
            with os.fdopen(fd, "wb") as out, open(path, "rb") as f:
                out.write(struct.pack("<Q", len(raw)) + raw)
                f.seek(8 + size)
                shutil.copyfileobj(f, out, 16 << 20)
            os.replace(tmp, path)  # never write through a hardlink shared with --src
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    # ckpt.weight_map is the dict of ckpt.index
    ckpt.weight_map.clear()
    ckpt.weight_map.update(weight_map)

    def new_module(name: str) -> str:
        return name if name.startswith("re:") else new_name(name + ".weight").removesuffix(".weight")

    for filename in ("config.json", "quantization_config.json"):
        path = os.path.join(ckpt.dir, filename)
        if not os.path.exists(path):
            continue
        config = _load_json(path)
        quant = config.get("quantization_config", {}) if filename == "config.json" else config
        for group in (quant.get("config_groups") or {}).values():
            group["targets"] = [new_module(t) for t in group.get("targets") or []]
        if quant.get("ignore"):
            quant["ignore"] = [new_module(x) for x in quant["ignore"]]
        _write_json(path, config)
    logger.info(f"ct_finalize: renamed {renamed} tensors")


def _check_source(ckpt: _Checkpoint, source: _Source, spec, splice) -> None:
    """Every tensor of the original is in the export (as it is, or packed) or declared."""
    spec = {} if spec is True else spec
    unknown = set(spec) - {"exported", "dropped"}
    if unknown:
        raise ValueError(f"ct_finalize check_source: unknown keys {sorted(unknown)}")
    declared = [*(spec.get("exported") or []), *(spec.get("dropped") or [])]
    if isinstance(splice, dict):
        declared += [x for part in splice.values() if isinstance(part, dict) for x in part.get("drop") or []]
    packed = {n.removesuffix(".weight_packed") for n in ckpt.weight_map if n.endswith(".weight_packed")}
    lost = sorted(
        n
        for n in source.weight_map
        if n not in ckpt.weight_map
        and n.rpartition(".")[0] not in packed
        and not any(re.search(p, n) for p in declared)
    )
    if lost:
        kinds = collections.Counter(re.sub(r"(?<=\.)\d+(?=\.)", "*", n) for n in lost)
        shown = ", ".join(f"{k} (x{v})" for k, v in sorted(kinds.items())[:20])
        more = f" and {len(kinds) - 20} more names" if len(kinds) > 20 else ""
        raise ValueError(
            f"ct_finalize check_source: {len(lost)} tensors of the original are not in the export: {shown}{more}. "
            "Add them to splice, or declare them in check_source."
        )


def _copy_dirs(model_dir: str, source_dir: str, names) -> None:
    """Copy these directories of the original into the checkpoint (kept when the checkpoint has one already)."""
    for name in names:
        src, dst = os.path.join(source_dir, name), os.path.join(model_dir, name)
        if os.path.isdir(src) and not os.path.exists(dst):
            shutil.copytree(src, dst)
            logger.info(f"ct_finalize: copied {name}/")


def _remove_stray(model_dir: str, source_dir: str, names) -> None:
    """Remove these files from the checkpoint when the original has none (e.g. tokenizer files the export wrote that
    would win over the original's own tokenizer)."""
    removed = []
    for name in names:
        path = os.path.join(model_dir, name)
        if os.path.isfile(path) and not os.path.exists(os.path.join(source_dir, name)):
            os.remove(path)
            removed.append(name)
    if removed:
        logger.info(f"ct_finalize: removed {removed}")


def _restore_config(model_dir: str, source_dir: str) -> None:
    """Put back the keys of the original config.json (top level, text_config, vision_config) that the export dropped
    (e.g. MTP settings a serving engine reads); quantization_config and the exported keys stay as written."""
    if not os.path.exists(os.path.join(source_dir, "config.json")):
        return
    base = _load_json(os.path.join(source_dir, "config.json"))
    path = os.path.join(model_dir, "config.json")
    config = _load_json(path)
    added = []
    for scope in (None, "text_config", "vision_config"):
        a = base if scope is None else base.get(scope)
        if not isinstance(a, dict) or not a:
            continue
        b = config if scope is None else config.setdefault(scope, {})
        for k, v in a.items():
            if k not in b and k != "quantization_config":
                b[k] = v
                added.append(f"{scope or 'top'}.{k}")
    if added:
        _write_json(path, config)
        logger.info(f"ct_finalize: restored config keys {added}")


def _copy_files(model_dir: str, source_dir: str, files) -> None:
    for name in files:
        src = os.path.join(source_dir, name)
        if not os.path.isfile(src):
            continue
        dst = os.path.join(model_dir, name)
        fd, tmp = tempfile.mkstemp(prefix=name + ".", suffix=".tmp", dir=model_dir)
        os.close(fd)
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)  # never write through a hardlink shared with --src


def _observe_schemes(ckpt: _Checkpoint) -> dict:
    """(bits, group_size, symmetric) of every packed layer, read from the tensors."""
    from safetensors import safe_open

    headers = ckpt.headers()
    bases = sorted(n[: -len(".weight_packed")] for n in headers if n.endswith(".weight_packed"))
    shapes = {}
    for shard in sorted({ckpt.weight_map[b + ".weight_shape"] for b in bases}):
        with safe_open(os.path.join(ckpt.dir, shard), framework="np") as f:
            for b in bases:
                if ckpt.weight_map[b + ".weight_shape"] == shard:
                    shapes[b] = [int(v) for v in f.get_tensor(b + ".weight_shape")]
    observed = {}
    for b in bases:
        in_features = shapes[b][1]
        bits = round(32 * headers[b + ".weight_packed"]["shape"][1] / in_features)
        groups = headers[b + ".weight_scale"]["shape"][1]
        group_size = -1 if groups == 1 else in_features // groups
        observed[b] = (bits, group_size, (b + ".weight_zero_point") not in headers)
    return observed


def _build_targets(observed: dict) -> dict:
    by_scheme = collections.defaultdict(list)
    expert_layers = collections.defaultdict(set)
    for name, scheme in observed.items():
        m = _EXPERT_RE.match(name)
        if m:
            expert_layers[scheme].add(int(m.group(1) or m.group(2)))
            continue
        target = name
        if not name.startswith("mtp."):
            for suffix, regex in _SPECIAL_TARGETS:
                if name == suffix or name.endswith("." + suffix):
                    target = regex
        by_scheme[scheme].append(target)
    if sum(len(v) for v in expert_layers.values()) != len(
        set().union(*expert_layers.values()) if expert_layers else ()
    ):
        raise ValueError(f"routed experts of one layer carry different schemes: {dict(expert_layers)}")
    for scheme, layers in expert_layers.items():
        if len(expert_layers) == 1:
            by_scheme[scheme].append(_EXPERTS_ALL_TARGET)
        else:
            # longest numbers first so "1" cannot shadow "16" in the alternation
            alt = "|".join(str(x) for x in sorted(layers, key=lambda v: (-len(str(v)), v)))
            by_scheme[scheme].append(rf"re:(model|language_model)\..*layers\.({alt})\.mlp\.experts\.")
    return {s: sorted(set(t), key=lambda x: (not x.startswith("re:"), x)) for s, t in by_scheme.items()}


def _scheme_key(group: dict) -> tuple:
    w = group["weights"]
    return (int(w["num_bits"]), int(w.get("group_size") or -1), bool(w["symmetric"]))


def _rebuild_config(ckpt: _Checkpoint, source_dir: str | None) -> None:
    config_path = os.path.join(ckpt.dir, "config.json")
    config = _load_json(config_path)
    quant = config["quantization_config"]
    groups = quant["config_groups"]
    observed = _observe_schemes(ckpt)
    targets = _build_targets(observed)

    by_scheme = {}
    for group_name, group in groups.items():
        key = _scheme_key(group)
        if key in targets and key not in by_scheme:
            by_scheme[key] = group_name
    proto = next(iter(groups.values()))
    new_groups = {name: groups[name] for name in groups if name in by_scheme.values()}
    for key in sorted(targets, key=lambda k: (-k[0], k[1], not k[2])):
        if key in by_scheme:
            continue
        # clone an existing group so observer / scale_dtype defaults match what vLLM expects
        group = copy.deepcopy(proto)
        bits, gs, sym = key
        group["weights"].update(
            num_bits=bits, group_size=gs if gs > 0 else None, symmetric=sym, strategy="group" if gs > 0 else "channel"
        )
        index = 0
        while f"group_{index}" in groups or f"group_{index}" in new_groups:
            index += 1
        name = f"group_{index}"
        new_groups[name] = group
        by_scheme[key] = name
    for key, name in by_scheme.items():
        new_groups[name]["targets"] = targets[key]
    quant["config_groups"] = new_groups

    # packed layers must not stay in `ignore` (embed/lm_head were listed there as BF16)
    special_packed = {
        s for s, _ in _SPECIAL_TARGETS for o in observed if not o.startswith("mtp.") and (o == s or o.endswith("." + s))
    }
    quant["ignore"] = [
        x
        for x in quant.get("ignore", [])
        if x not in observed
        and not (not x.startswith("mtp.") and any(x == s or x.endswith("." + s) for s in special_packed))
    ]

    if source_dir is not None and os.path.exists(os.path.join(source_dir, "config.json")):
        base = _load_json(os.path.join(source_dir, "config.json"))
        for scope, base_scope in ((config, base), (config.get("text_config"), base.get("text_config"))):
            if isinstance(scope, dict) and isinstance(base_scope, dict) and "layer_types" in base_scope:
                if len(scope.get("layer_types", [])) == len(base_scope["layer_types"]):
                    scope["layer_types"] = list(base_scope["layer_types"])

    _write_json(config_path, config)
    qc_path = os.path.join(ckpt.dir, "quantization_config.json")
    if os.path.exists(qc_path):
        _write_json(qc_path, quant)
    for key in sorted(targets):
        logger.info(
            f"ct_finalize config: {by_scheme[key]} INT{key[0]} g{key[1]} sym={key[2]}: {len(targets[key])} targets"
        )


def _module_patterns(schemes: dict) -> dict:
    """Patterns for ``{module name: scheme}`` (None: not quantized): ``{scheme: ["re:..."]}``.

    Names that differ in their numbers share a pattern. Where their schemes differ, the first number (the layer) is
    listed. An engine can put the model inside a wrapper, so any parent is accepted in front."""
    number = re.compile(r"(?<=\.)\d+(?=\.|$)")
    kinds = collections.defaultdict(dict)
    for name, scheme in schemes.items():
        first = number.search(name)
        layer = int(first[0]) if first else None
        if kinds[number.sub("#", name)].setdefault(layer, scheme) != scheme:
            raise ValueError(f"ct_finalize engine_config: {name} and its siblings in layer {layer} differ in scheme")
    patterns = collections.defaultdict(list)
    for kind, layers in sorted(kinds.items()):
        head, *rest = kind.split("#")
        tail = "".join(r"\d+" + re.escape(x) for x in rest[1:])
        by_scheme = collections.defaultdict(list)
        for layer, scheme in layers.items():
            by_scheme[scheme].append(layer)
        for scheme, members in by_scheme.items():
            text = re.escape(head)
            if rest:
                text += r"\d+" if len(by_scheme) == 1 else "(?:" + "|".join(map(str, sorted(members))) + ")"
                text += re.escape(rest[0]) + tail
            patterns[scheme].append(rf"re:(?:.*\.)?{text}$")
    # `(?:.*\.)?` can reach into another module's name: each kind must still resolve to its own scheme
    compiled = [(re.compile(x[3:]), scheme) for scheme, group in patterns.items() for x in group]
    seen = set()
    for name, scheme in schemes.items():
        first = number.search(name)
        key = (number.sub("#", name), first[0] if first else None)
        if key in seen:
            continue
        seen.add(key)
        if {got for pattern, got in compiled if pattern.match(name)} != {scheme}:
            raise ValueError(f"ct_finalize engine_config: {name} matches the patterns of more than one scheme")
    return dict(patterns)


def _engine_config(ckpt: _Checkpoint, spec: dict) -> None:
    """Write the quantization into the engine's own config file, with patterns over its module names."""
    unknown = set(spec) - {"file", "key", "modules", "ignore", "remove"}
    if unknown or not spec.get("file") or not spec.get("key"):
        raise ValueError(f"ct_finalize engine_config: needs file and key, unknown keys {sorted(unknown)}")
    path = os.path.join(ckpt.dir, spec["file"])
    if not os.path.isfile(path):
        raise ValueError(f"ct_finalize engine_config: no {spec['file']} in the checkpoint (copy_files can bring it)")

    schemes = dict(_observe_schemes(ckpt))
    for name, entry in ckpt.headers().items():
        if name.endswith(".weight") and len(entry["shape"]) == 2:
            schemes[name.removesuffix(".weight")] = None
    rules = [(re.compile(pattern), repl) for pattern, repl in (spec.get("modules") or {}).items()]
    idle = [p.pattern for p, _ in rules if not any(p.search(name) for name in schemes)]
    if idle:
        raise ValueError(f"ct_finalize engine_config: no module matches {idle}")
    named = {}
    for name, scheme in schemes.items():
        for pattern, repl in rules:
            name = pattern.sub(repl, name)
        if name in named:
            raise ValueError(f"ct_finalize engine_config: two modules would get the name {name}")
        named[name] = scheme
    patterns = _module_patterns(named)

    quant = copy.deepcopy(_load_json(os.path.join(ckpt.dir, "config.json"))["quantization_config"])
    groups = {name: group for name, group in quant["config_groups"].items() if _scheme_key(group) in patterns}
    if {_scheme_key(group) for group in groups.values()} != patterns.keys() - {None}:
        raise ValueError("ct_finalize engine_config: config.json does not describe the packed tensors (config_groups)")
    for group in groups.values():
        group["targets"] = patterns[_scheme_key(group)]
    quant["config_groups"] = groups
    quant["ignore"] = [*patterns.get(None, []), *(spec.get("ignore") or [])]
    config = _load_json(path)
    for key in spec.get("remove") or []:
        config.pop(key, None)
    config[spec["key"]] = quant
    _write_json(path, config)
    logger.info(f"ct_finalize: wrote the quantization to {spec['file']}")


# ---------------------------------------------------------------------------
# entry points
# ---------------------------------------------------------------------------


def finalize_checkpoint(model_dir: str, source_dir: str | None = None, device=None, **cfg) -> None:
    """Apply the configured steps to *model_dir* in place (see module docstring)."""
    unknown = set(cfg) - {
        "prune_empty",
        "rtn",
        "mtp",
        "splice",
        "splice_link_from",
        "rename",
        "check_source",
        "copy_files",
        "copy_dirs",
        "remove_stray",
        "restore_config",
        "config_groups",
        "engine_config",
        "source",
    }
    if unknown:
        raise ValueError(f"ct_finalize: unknown keys {sorted(unknown)}")
    source_dir = cfg.pop("source", None) or source_dir
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    needs_source = (
        cfg.get("mtp")
        or cfg.get("splice")
        or cfg.get("check_source")
        or cfg.get("copy_files")
        or cfg.get("copy_dirs")
        or cfg.get("remove_stray")
        or cfg.get("restore_config")
    )
    if needs_source and not (source_dir and os.path.isdir(source_dir)):
        raise ValueError(f"ct_finalize: the original checkpoint is needed but not found: {source_dir!r}")
    source = _Source(source_dir) if any(cfg.get(k) for k in ("mtp", "splice", "check_source")) else None
    ckpt = _Checkpoint(model_dir)

    if cfg.get("prune_empty"):
        _prune_empty(ckpt)
    if cfg.get("rtn"):
        _rtn(ckpt, cfg["rtn"], device)
    if cfg.get("mtp"):
        _mtp(ckpt, source, cfg["mtp"])
    if cfg.get("splice"):
        _splice(ckpt, source, cfg["splice"], cfg.get("splice_link_from"), device)
    if cfg.get("check_source"):  # before rename: by the names of the original
        _check_source(ckpt, source, cfg["check_source"], cfg.get("splice"))
    if cfg.get("rename"):
        _rename(ckpt, cfg["rename"])
    ckpt.save_index()
    if cfg.get("copy_files"):
        files = DEFAULT_COPY_FILES if cfg["copy_files"] is True else cfg["copy_files"]
        _copy_files(model_dir, source_dir, files)
    if cfg.get("copy_dirs"):
        _copy_dirs(model_dir, source_dir, cfg["copy_dirs"])
    if cfg.get("remove_stray"):
        _remove_stray(model_dir, source_dir, cfg["remove_stray"])
    if cfg.get("config_groups", True):
        _rebuild_config(ckpt, source_dir)
    if cfg.get("restore_config"):
        _restore_config(model_dir, source_dir)
    if cfg.get("engine_config"):
        _engine_config(ckpt, cfg["engine_config"])
    logger.info(f"ct_finalize: done ({model_dir})")


def _link_tree(src: str, out: str) -> None:
    os.makedirs(out, exist_ok=False)
    for name in os.listdir(src):
        path = os.path.join(src, name)
        if os.path.isfile(path):
            try:
                os.link(path, os.path.join(out, name))
            except OSError:
                shutil.copy2(path, os.path.join(out, name))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, help="compressed-tensors export written by AutoRound")
    ap.add_argument("--out", help="write the result here (hardlinks; --src is left untouched). Omit to edit --src.")
    ap.add_argument("--source", help="original model directory")
    ap.add_argument("--config", required=True, help="JSON file or inline JSON with the steps")
    ap.add_argument("--device", default=None)
    ap.add_argument(
        "--splice-link-from",
        default=None,
        help="a finished export on the same filesystem: splice shards whose tensors equal the original's "
        "are hardlinked from it instead of written again (checked byte for byte)",
    )
    args = ap.parse_args(argv)
    cfg = json.loads(args.config) if args.config.lstrip().startswith("{") else _load_json(args.config)
    if args.splice_link_from:
        cfg["splice_link_from"] = args.splice_link_from
    target = args.src
    if args.out:
        _link_tree(args.src, args.out)
        target = args.out
    finalize_checkpoint(target, source_dir=args.source, device=args.device, **cfg)


if __name__ == "__main__":
    main()
