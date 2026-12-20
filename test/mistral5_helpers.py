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
"""A tiny Mistral 5 (`mistral_large5`) checkpoint in Mistral's own format, and a quantized export of it."""

import base64
import json

import numpy as np
import torch
from safetensors.torch import save_file

PATTERN = "M-*EMEM"  # GDP + dense, DSA + MoE, GDP + MoE, GDP alone
TOPK = 8


def tiny_config(**overrides):
    from auto_round.modeling.mistral_large5 import MistralLarge5Config

    kwargs = dict(
        vocab_size=266,
        hidden_size=256,
        intermediate_size=256,
        num_attention_heads=8,
        head_dim=32,
        hybrid_layer_pattern=PATTERN,
        linear_num_key_heads=8,
        linear_num_value_heads=8,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        index_topk=TOPK,
        index_n_heads=2,
        index_head_dim=16,
        n_routed_experts=6,
        num_experts_per_tok=2,
        moe_intermediate_size=256,
        moe_latent_size=128,
    )
    return MistralLarge5Config(**{**kwargs, **overrides})


def tekken(path):
    """256 byte tokens after 10 special ones."""
    vocab = [{"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode()} for i in range(256)]
    special = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "<pad>"]
    data = {
        "config": {"default_num_special_tokens": 10, "default_vocab_size": 266, "pattern": r"[\s\S]", "version": "t"},
        "special_tokens": [{"rank": i, "token_str": s} for i, s in enumerate(special)],
        "vocab": vocab,
    }
    path.write_text(json.dumps(data))


def _other_parts(config, gen):
    """The tensors of the vision encoder and of the MTP head, which the text model does not have."""

    def bf16(*shape):
        return (torch.randn(shape, generator=gen) * 0.1).bfloat16()

    h, inter, latent = config.hidden_size, config.moe_intermediate_size, config.moe_latent_size
    out = {
        "vision_encoder.patch_conv.weight": bf16(32, 3, 2, 2),
        "vision_encoder.transformer.layers.0.attention.wq.weight": bf16(32, 32),
        "patch_merger.merging_layer.weight": bf16(32, 128),
        "pre_mm_projector_norm.weight": bf16(32),
        "vision_language_adapter.w_in.weight": bf16(h, 32),
        "mtp_linear.weight": bf16(h, 2 * h),
        "mtp_linear.qscale_weight": torch.ones(h, 2 * h // 32),
        "mtp_norm.weight": bf16(h),
        "mtp_layers.0.gate.weight": bf16(2, h),
        "mtp_layers.0.attention.wo.weight": bf16(h, h),
        "mtp_layers.0.attention.wo.qscale_weight": torch.ones(h, h // 32),
        "mtp_layers.0.attention.indexer.wk.weight": bf16(16, h),
        "mtp_layers.0.shared_experts.w1.weight": bf16(inter, h),
    }
    for e in range(2):
        for proj, rows, cols in (("w1", inter, latent), ("w2", latent, inter)):
            stem = f"mtp_layers.0.experts.{e}.{proj}"
            out[f"{stem}.weight"] = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=gen)
            out[f"{stem}.weight_scale"] = torch.randint(118, 122, (rows, cols // 32), dtype=torch.uint8, generator=gen)
    return out


def write_source(directory, config, seed=0):
    """The published layout: consolidated-*.safetensors, routed experts in MXFP4. Returns the tensors by file name."""
    from auto_round.modeling.mistral_large5 import MistralLarge5ForCausalLM, MistralLarge5KeyMapper

    directory.mkdir()
    gen = torch.Generator().manual_seed(seed)
    with torch.device("meta"):
        model = MistralLarge5ForCausalLM(config)
    mapper = MistralLarge5KeyMapper(config.hybrid_layer_pattern)
    out = {}
    for name, p in model.named_parameters():
        wk, sk = mapper.resolve(name)
        assert wk not in out, f"{wk} twice"
        if sk is not None:
            rows, cols = p.shape
            out[wk] = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=gen)
            out[sk] = torch.randint(118, 122, (rows, cols // 32), dtype=torch.uint8, generator=gen)
        elif p.ndim == 2:
            out[wk] = (torch.randn(p.shape, generator=gen) * 0.1).bfloat16()
        elif "norm" in name and name.endswith("weight"):
            out[wk] = (1 + 0.1 * torch.randn(p.shape, generator=gen)).bfloat16()
        elif name.endswith("router_biases"):
            out[wk] = 0.1 * torch.randn(p.shape, generator=gen)  # fp32, as published
        else:
            out[wk] = (0.1 * torch.randn(p.shape, generator=gen)).bfloat16()
    out.update(_other_parts(config, gen))
    names = sorted(out)
    weight_map = {}
    for i in range(2):
        shard = f"consolidated-0000{i + 1}-of-00002.safetensors"
        part = {k: out[k] for k in names[i::2]}
        save_file(part, str(directory / shard))
        weight_map.update(dict.fromkeys(part, shard))
    (directory / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    config.save_pretrained(directory)
    tekken(directory / "tekken.json")
    (directory / "params.json").write_text(json.dumps({"dim": config.hidden_size, "converted": {"x": True}}))
    return out


def write_export(directory, source, config, seed=1):
    """What stage 1 writes before ct_finalize: experts W3 g64, other linears W8 g128, the parameters' own names."""
    from auto_round.algorithms.quantization.e2e_qp.mistral_large5 import ML5Weights
    from auto_round.export.formats.compressed_tensors.finalize import _quantize_linear
    from auto_round.modeling.mistral_large5 import MistralLarge5ForCausalLM

    directory.mkdir()
    reader = ML5Weights(str(source), config)
    with torch.device("meta"):
        model = MistralLarge5ForCausalLM(config)
    keep = ("gate", "routed_expert_down_proj", "routed_expert_up_proj", "w_decay", "w_beta", "lm_head")
    linears = {
        n
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear) and n.split(".")[-1] not in keep and ".indexer." not in n
    }
    out, targets = {}, {3: [], 8: []}
    for name, _ in model.named_parameters():
        value = reader.get_model_tensor(name, dtype=torch.float32 if name.endswith("router_biases") else torch.bfloat16)
        module = name.removesuffix(".weight")
        if module in linears:
            bits, gs = (3, 64) if ".mlp.experts." in name else (8, 128)
            targets[bits].append(module)
            out.update({f"{module}.{k}": v.contiguous() for k, v in _quantize_linear(value, bits, gs, True).items()})
        else:
            out[name] = value.clone().contiguous()
    save_file(out, str(directory / "model.safetensors"))
    index = {"metadata": {}, "weight_map": dict.fromkeys(out, "model.safetensors")}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index))
    cfg = json.loads((source / "config.json").read_text())
    cfg["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
            f"group_{i}": {
                "targets": targets[bits],
                "weights": {
                    "num_bits": bits,
                    "group_size": gs,
                    "symmetric": True,
                    "strategy": "group",
                    "type": "int",
                },
            }
            for i, (bits, gs) in enumerate(((8, 128), (3, 64)))
        },
        "ignore": ["lm_head", "model.layers.0.self_attn.w_decay", "model.layers.1.mlp.gate"],
    }
    (directory / "config.json").write_text(json.dumps(cfg))


def write_rows(path, lengths, prompt=2, heldout=0, vocab=266, seed=2, distinct=None):
    """``distinct``: the rows repeat after this many."""
    rng = np.random.default_rng(seed)
    n = len(lengths)
    ids = rng.integers(10, vocab, size=(n, max(lengths)), dtype=np.int32)
    np.savez(
        path,
        input_ids=ids[np.arange(n) % (distinct or n)],
        lengths=np.array(lengths, np.int32),
        prompt_lens=np.full(n, prompt, np.int32),
        heldout=np.arange(n) >= n - heldout,
        dynamic=np.array(1),
    )
    return str(path)
