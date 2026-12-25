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
"""Standalone PyTorch / Transformers-compatible Mistral 5 (NemoChonk / MistralLarge5) text model.

Matches Mistral's reference implementation (`mistral/Mistral5-NemoChonk-Preview`):
- 3-stream Wide Residual (`WideResidualConnection` / `WideResidualReadout`)
- Hybrid decoder blocks parsed from `hybrid_layer_pattern` (`M` GDP linear attention,
  `*` DSA sparse MQA attention with lightning indexer, `-` dense clamped-ReLU2 FFN,
  `E` shortcut latent MoE with 512 routed experts + shared expert)
- On-the-fly MXFP4 (E2M1 + UE8M0 gs=32) dequantization for disk-stream loading
- Auto-compatible with Block-AP's `expert_parallel` (`experts` has `num_experts`,
  `act_fn`, numbered children with `up_proj` / `down_proj`, and `forward(x, idx, weights)`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

_HYBRID_MIXER_SYMBOLS = {"M": "linear_attention", "*": "full_attention"}
_HYBRID_FFN_SYMBOLS = {"-": "dense", "E": "moe"}

# E2M1 values by 4-bit code, sign in high bit (OCP MXFP4).
_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
_MXFP4_BLOCK_SIZE = 32
_E2M1_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def dequantize_mxfp4_e8m0(
    weight: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Dequantize packed MXFP4 weights `[..., K // 2]` (low nibble = even) with E8M0 scales `[..., K // 32]`."""
    raw = weight.view(torch.uint8)
    dev = raw.device
    lut = _E2M1_LUT_CACHE.get(dev)
    if lut is None:
        lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=dev)
        _E2M1_LUT_CACHE[dev] = lut
    values = torch.stack((lut[(raw & 0xF).int()], lut[(raw >> 4).int()]), dim=-1).view(*scale.shape, _MXFP4_BLOCK_SIZE)
    if hasattr(torch, "float8_e8m0fnu"):
        scale_f32 = scale.view(torch.float8_e8m0fnu).float()
    else:
        e = scale.to(torch.int32)
        scale_f32 = torch.where(e == 0, torch.zeros_like(e, dtype=torch.float32), (e << 23).view(torch.float32))
    values = values * scale_f32.unsqueeze(-1)
    return values.view(*raw.shape[:-1], -1).to(out_dtype)


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str], list[int], list[int | None]]:
    """Split `hybrid_layer_pattern` into paired blocks `(mixers, ffns, mixer_sublayers, ffn_sublayers)`."""
    mixers: list[str] = []
    ffns: list[str] = []
    mixer_sublayers: list[int] = []
    ffn_sublayers: list[int | None] = []
    for idx, ch in enumerate(pattern):
        if ch in _HYBRID_MIXER_SYMBOLS:
            mixers.append(_HYBRID_MIXER_SYMBOLS[ch])
            ffns.append("none")
            mixer_sublayers.append(idx)
            ffn_sublayers.append(None)
        elif ch in _HYBRID_FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _HYBRID_FFN_SYMBOLS[ch]
            ffn_sublayers[-1] = idx
        else:
            raise ValueError(f"Unexpected {ch!r} at index {idx} in hybrid_layer_pattern={pattern!r}")
    return mixers, ffns, mixer_sublayers, ffn_sublayers


class MistralLarge5Config(PretrainedConfig):
    model_type = "mistral_large5"

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 3072,
        intermediate_size: int = 12288,
        num_hidden_layers: int = 40,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 1,
        head_dim: int = 256,
        rms_norm_eps: float = 1e-5,
        max_position_embeddings: int = 1048576,
        tie_word_embeddings: bool = False,
        hybrid_layer_pattern: str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        # Wide residual
        num_residual_streams: int = 3,
        wide_residual_max_forget: float = 0.1,
        residual_in_fp32: bool = False,
        # Activation
        activation_tanh_clamp_scale: float = 16.0,
        unemb_logits_in_fp32: bool = True,
        # GDP linear attention
        linear_num_key_heads: int = 24,
        linear_num_value_heads: int = 24,
        linear_key_head_dim: int = 128,
        linear_value_head_dim: int = 64,
        linear_conv_kernel_dim: int = 4,
        linear_num_householder: int = 3,
        linear_decay_lower_bound: float | None = None,
        # DSA sparse MQA + indexer
        index_topk: int | None = 2048,
        index_n_heads: int = 4,
        index_head_dim: int = 128,
        indexer_norm_eps: float = 1e-6,
        dsa_fp8_indexer: bool = True,
        index_topk_pattern: list[str] | None = None,
        # Shortcut latent MoE
        n_routed_experts: int = 512,
        num_experts_per_tok: int = 10,
        moe_intermediate_size: int = 4096,
        moe_latent_size: int = 768,
        n_shared_experts: int = 1,
        routed_scaling_factor: float = 3.16,
        use_load_balancing_bias: bool = True,
        router_bias_space: str = "score",
        scoring_func: str = "sigmoid",
        norm_topk_prob: bool = True,
        # Derived patterns (optional override)
        layer_types: list[str] | None = None,
        ffn_layer_types: list[str] | None = None,
        **kwargs,
    ):
        mixers, ffns, _, _ = parse_hybrid_layer_pattern(hybrid_layer_pattern)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = len(mixers)
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.hybrid_layer_pattern = hybrid_layer_pattern
        self.layer_types = layer_types if layer_types is not None else mixers
        self.ffn_layer_types = ffn_layer_types if ffn_layer_types is not None else ffns
        self.num_residual_streams = num_residual_streams
        self.wide_residual_max_forget = float(wide_residual_max_forget)
        self.residual_in_fp32 = bool(residual_in_fp32)
        self.activation_tanh_clamp_scale = float(activation_tanh_clamp_scale)
        self.unemb_logits_in_fp32 = bool(unemb_logits_in_fp32)
        self.linear_num_key_heads = linear_num_key_heads
        self.linear_num_value_heads = linear_num_value_heads
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = linear_value_head_dim
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.linear_num_householder = linear_num_householder
        self.linear_decay_lower_bound = linear_decay_lower_bound
        self.index_topk = index_topk
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.indexer_norm_eps = float(indexer_norm_eps)
        self.dsa_fp8_indexer = bool(dsa_fp8_indexer)
        if index_topk_pattern is None:
            index_topk_pattern = [
                "F" if m == "full_attention" and index_topk is not None else "D" for m in self.layer_types
            ]
        self.index_topk_pattern = index_topk_pattern
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.n_shared_experts = n_shared_experts
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.use_load_balancing_bias = bool(use_load_balancing_bias)
        self.router_bias_space = router_bias_space
        self.scoring_func = scoring_func
        self.norm_topk_prob = bool(norm_topk_prob)
        kwargs.setdefault("architectures", ["MistralLarge5ForCausalLM"])
        kwargs.setdefault("dtype", "bfloat16")
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    @classmethod
    def from_mistral_params(cls, params_path: str | Path) -> MistralLarge5Config:
        """Build a `MistralLarge5Config` directly from Mistral's `params.json`."""
        with open(params_path) as f:
            p = json.load(f)
        pattern = p["hybrid_layer_pattern"]
        mixers, ffns, _, _ = parse_hybrid_layer_pattern(pattern)
        gdp = p["gdp"]
        decay = gdp.get("decay") or {"activation": "softplus", "lower_bound": gdp.get("decay_lower_bound")}
        wr = p["residual"]["wide_residual"]
        moe = p["moe"]
        dsa = p.get("dsa") or {}
        index_topk = int(dsa["topk"]) if dsa.get("topk") else None
        index_topk_pattern = None
        if index_topk is not None and dsa.get("sharing"):
            sub_sharing = [s.strip() for s in dsa["sharing"].split(",")]
            block_sharing = [m for m, ch in zip(sub_sharing, pattern, strict=True) if ch in "M*"]
            index_topk_pattern = [{"full": "F", "shared": "S", "off": "D"}[m] for m in block_sharing]
        renorm = moe.get("renorm_strategy", "NORMALIZED_SIGMOID")
        return cls(
            vocab_size=int(p["vocab_size"]),
            hidden_size=int(p["dim"]),
            intermediate_size=int(p["hidden_dim"]),
            num_hidden_layers=len(mixers),
            num_attention_heads=int(p["n_heads"]),
            num_key_value_heads=int(p["n_kv_heads"]),
            head_dim=int(p["head_dim"]),
            rms_norm_eps=float(p["norm_eps"]),
            max_position_embeddings=int(p["max_position_embeddings"]),
            tie_word_embeddings=bool(p.get("tied_embeddings", False)),
            hybrid_layer_pattern=pattern,
            layer_types=mixers,
            ffn_layer_types=ffns,
            num_residual_streams=int(wr["num_residuals"]),
            wide_residual_max_forget=float(wr["retention"]["max_forget"]),
            activation_tanh_clamp_scale=float(p.get("squared_relu_tanh_clamp_scale", 16.0)),
            unemb_logits_in_fp32=bool(p.get("unemb_logits_in_fp32", True)),
            linear_num_key_heads=int(gdp["n_qk_heads"]),
            linear_num_value_heads=int(gdp["n_v_heads"]),
            linear_key_head_dim=int(gdp["qk_head_dim"]),
            linear_value_head_dim=int(gdp["v_head_dim"]),
            linear_conv_kernel_dim=int(gdp["conv_kernel_size"]),
            linear_num_householder=int(gdp["num_householder"]),
            linear_decay_lower_bound=decay.get("lower_bound"),
            index_topk=index_topk,
            index_n_heads=int(dsa.get("n_heads", 4)),
            index_head_dim=int(dsa.get("head_dim", 128)),
            indexer_norm_eps=float(dsa.get("norm_eps", 1e-6)),
            dsa_fp8_indexer=bool(dsa.get("fp8_indexer", True)),
            index_topk_pattern=index_topk_pattern,
            n_routed_experts=int(moe["num_experts"]),
            num_experts_per_tok=int(moe["num_experts_per_tok"]),
            moe_intermediate_size=int(moe["expert_hidden_dim"]),
            moe_latent_size=int(moe["expert_latent_dim"]),
            n_shared_experts=int(moe.get("num_shared_experts", 1)),
            routed_scaling_factor=float(moe.get("routed_scale", 1.0)),
            use_load_balancing_bias=bool(moe.get("use_load_balancing_bias", True)),
            router_bias_space=str(moe.get("router_bias_space", "score")),
            scoring_func="sigmoid" if renorm == "NORMALIZED_SIGMOID" else "softmax",
            norm_topk_prob=renorm in ("NORMALIZED_SIGMOID", "WEIGHTS"),
        )


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """`relu((scale * tanh(x.float() / scale)).to(x.dtype)).square()`, matching Mistral vLLM."""
    if x.is_cuda:
        from auto_round.algorithms.quantization.block_ap import kernels

        fused = kernels.clamped_relu2(x, clamp_scale)
        if fused is not None:
            return fused
    clamped = (clamp_scale * torch.tanh(x.float() / clamp_scale)).to(x.dtype)
    return torch.relu(clamped).square()


class MistralLarge5RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        out = x * torch.rsqrt(var + self.variance_epsilon)
        return (out * self.weight.float()).to(self.weight.dtype)


class MistralLarge5RMSNormGated(nn.Module):
    """Per-head RMSNormGated matching vLLM `RMSNormGated(norm_before_gate=False, activation='silu')`."""

    def __init__(self, hidden_size: int, group_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.group_size = group_size
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float() * F.silu(gate.float())
        g = xf.unflatten(-1, (-1, self.group_size))
        var = g.pow(2).mean(dim=-1, keepdim=True)
        normed = (g * torch.rsqrt(var + self.variance_epsilon)).flatten(-2)
        return (normed * self.weight.float()).to(orig_dtype)


class WideResidualReadout(nn.Module):
    def __init__(self, num_residuals: int) -> None:
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = nn.Parameter(torch.zeros(num_residuals))

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        residuals = streams.unflatten(-1, (self.num_residuals, -1))
        factors = torch.sigmoid(self.read_logit.float()).to(residuals.dtype)
        return torch.matmul(factors, residuals)


class WideResidualConnection(WideResidualReadout):
    def __init__(self, num_residuals: int, max_forget: float) -> None:
        super().__init__(num_residuals)
        self.max_forget = float(max_forget)
        self.write_logit = nn.Parameter(torch.zeros(num_residuals))
        self.retention_logit = nn.Parameter(torch.zeros(num_residuals))

    def write(self, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        residuals = streams.unflatten(-1, (self.num_residuals, -1))
        shape = (1,) * (residuals.ndim - 2) + (self.num_residuals, 1)
        write = (2.0 * torch.sigmoid(self.write_logit.float())).to(residuals.dtype).view(shape)
        retention = (
            (1.0 - self.max_forget * torch.sigmoid(-self.retention_logit.float())).to(residuals.dtype).view(shape)
        )
        return torch.addcmul(residuals * retention, update.to(residuals.dtype).unsqueeze(-2), write).flatten(-2)


def _causal_depthwise_conv1d_silu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """`x`: [B, L, C], `weight`: [C, K]. Left-padded causal depthwise conv1d + SiLU."""
    k = weight.shape[-1]
    xt = x.transpose(1, 2)  # [B, C, L]
    if k > 1:
        xt = F.pad(xt, (k - 1, 0))
    y = F.conv1d(xt, weight.unsqueeze(1), bias=None, groups=weight.shape[0])
    return F.silu(y.transpose(1, 2))


def _gdp_recurrent_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor
) -> torch.Tensor:
    """Exact pure-PyTorch reference for Gated Delta Rule with L2-normalized q/k (CPU/fallback).

    Inputs: q, k [B, T, H, Dk], v [B, T, H, Dv], g [B, T, H] (log decay), beta [B, T, H].
    """
    orig_dtype = q.dtype
    qf = F.normalize(q.float(), p=2, dim=-1, eps=1e-6) * (q.shape[-1] ** -0.5)
    kf = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
    vf = v.float()
    gf = g.float().exp()
    bf = beta.float()
    B, T, H, Dk = qf.shape
    Dv = vf.shape[-1]
    state = torch.zeros(B, H, Dk, Dv, dtype=torch.float32, device=q.device)
    outs = []
    for t in range(T):
        state = state * gf[:, t, :, None, None]
        kt = kf[:, t]  # [B, H, Dk]
        vt = vf[:, t]  # [B, H, Dv]
        bt = bf[:, t, :, None]  # [B, H, 1]
        v_pred = torch.einsum("bhkd,bhk->bhd", state, kt)
        delta = (vt - v_pred) * bt
        state = state + torch.einsum("bhk,bhd->bhkd", kt, delta)
        qt = qf[:, t]
        outs.append(torch.einsum("bhkd,bhk->bhd", state, qt))
    return torch.stack(outs, dim=1).to(orig_dtype)


class MistralLarge5GDPAttention(nn.Module):
    """Gated DeltaProduct linear-attention mixer (num_householder=3)."""

    def __init__(self, config: MistralLarge5Config) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.num_householder = config.linear_num_householder
        self.decay_lower_bound = config.linear_decay_lower_bound

        self.q_dim = self.num_k_heads * self.head_k_dim
        self.k_dim = self.num_k_heads * self.num_householder * self.head_k_dim
        self.v_dim = self.num_v_heads * self.num_householder * self.head_v_dim
        self.output_dim = self.num_v_heads * self.head_v_dim

        self.wq = nn.Linear(self.hidden_size, self.q_dim, bias=False)
        self.wk = nn.Linear(self.hidden_size, self.k_dim, bias=False)
        self.wv = nn.Linear(self.hidden_size, self.v_dim, bias=False)
        self.wo_gate = nn.Linear(self.hidden_size, self.output_dim, bias=False)
        self.o_proj = nn.Linear(self.output_dim, self.hidden_size, bias=False)
        self.w_decay = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.w_beta = nn.Linear(self.hidden_size, self.num_v_heads * self.num_householder, bias=False)

        self.q_conv1d = nn.Parameter(torch.empty(self.q_dim, self.conv_kernel_size))
        self.k_conv1d = nn.Parameter(torch.empty(self.k_dim, self.conv_kernel_size))
        self.v_conv1d = nn.Parameter(torch.empty(self.v_dim, self.conv_kernel_size))
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads))
        self.dt_bias = nn.Parameter(torch.empty(self.num_v_heads))
        self.o_norm = MistralLarge5RMSNormGated(self.output_dim, group_size=self.head_v_dim, eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, L, _ = hidden_states.shape
        q = _causal_depthwise_conv1d_silu(self.wq(hidden_states), self.q_conv1d)
        k = _causal_depthwise_conv1d_silu(self.wk(hidden_states), self.k_conv1d)
        v = _causal_depthwise_conv1d_silu(self.wv(hidden_states), self.v_conv1d)
        gate = self.wo_gate(hidden_states)

        decay = self.w_decay(hidden_states)
        beta_logits = self.w_beta(hidden_states).view(B, L, self.num_v_heads, self.num_householder)

        g = -self.A_log.float().exp() * F.softplus(decay.float() + self.dt_bias.float())
        if self.decay_lower_bound is not None:
            g = g.clamp_min(self.decay_lower_bound)
        beta = torch.sigmoid(beta_logits.float())

        H = self.num_householder
        q = q.view(B, L, self.num_k_heads, self.head_k_dim)
        k = k.view(B, L, self.num_k_heads, H, self.head_k_dim)
        v = v.view(B, L, self.num_v_heads, H, self.head_v_dim)

        # Expand each token into H consecutive Householder steps:
        # step 0 applies decay g, steps 0..H-1 apply k/v/beta, step H-1 reads with q.
        exp_q = q.new_zeros(B, L, H, self.num_k_heads, self.head_k_dim)
        exp_q[:, :, -1] = q
        exp_q = exp_q.reshape(B, L * H, self.num_k_heads, self.head_k_dim)
        exp_k = k.transpose(2, 3).reshape(B, L * H, self.num_k_heads, self.head_k_dim)
        exp_v = v.transpose(2, 3).reshape(B, L * H, self.num_v_heads, self.head_v_dim)
        exp_g = g.new_zeros(B, L, H, self.num_v_heads)
        exp_g[:, :, 0] = g
        exp_g = exp_g.reshape(B, L * H, self.num_v_heads)
        exp_beta = beta.transpose(2, 3).reshape(B, L * H, self.num_v_heads)

        if hidden_states.is_cuda:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule

            out, _ = chunk_gated_delta_rule(
                q=exp_q,
                k=exp_k,
                v=exp_v,
                g=exp_g,
                beta=exp_beta,
                use_qk_l2norm_in_kernel=True,
                output_final_state=False,
            )
        else:
            out = _gdp_recurrent_reference(exp_q, exp_k, exp_v, exp_g, exp_beta)

        out = out.view(B, L, H, self.num_v_heads, self.head_v_dim)[:, :, -1]
        out = out.reshape(B, L, self.output_dim)
        return self.o_proj(self.o_norm(out, gate))


class MistralLarge5Indexer(nn.Module):
    """DSA lightning indexer (NoPE, 4 heads x 128, LayerNorm on Q input and K)."""

    def __init__(self, config: MistralLarge5Config) -> None:
        super().__init__()
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.topk = config.index_topk
        self.weights_scale = (self.head_dim**-0.5) * (self.n_heads**-0.5)
        eps = config.indexer_norm_eps

        self.q_input_norm = nn.LayerNorm(config.hidden_size, eps=eps)
        self.wq_b = nn.Linear(config.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=eps)

    @torch.no_grad()
    def select_topk(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """Return causal top-k key indices `[B, L - topk, topk]` for tokens at `t >= topk`, else None."""
        B, L, _ = hidden_states.shape
        if self.topk is None or L <= self.topk:
            return None
        q_in = self.q_input_norm(hidden_states)
        q = self.wq_b(q_in).view(B, L, self.n_heads, self.head_dim).float()
        k = self.k_norm(self.wk(hidden_states)).float()  # [B, L, D]
        w = self.weights_proj(hidden_states).float() * self.weights_scale  # [B, L, H]

        # Score only query positions t in [topk, L) against causal keys j <= t, chunked to cap VRAM.
        q_tail = q[:, self.topk :]  # [B, L_tail, H, D]
        w_tail = w[:, self.topk :]  # [B, L_tail, H]
        L_tail = q_tail.shape[1]
        chunk = 256
        out_idx = torch.empty((B, L_tail, self.topk), dtype=torch.int64, device=hidden_states.device)
        k_pos = torch.arange(L, device=hidden_states.device)
        for s in range(0, L_tail, chunk):
            e = min(L_tail, s + chunk)
            # [B, c, H, L]
            dots = torch.einsum("bchd,bld->bchl", q_tail[:, s:e], k)
            scores = (F.relu(dots) * w_tail[:, s:e, :, None]).sum(dim=2)  # [B, c, L]
            q_pos = torch.arange(self.topk + s, self.topk + e, device=hidden_states.device)
            causal_mask = k_pos[None, :] > q_pos[:, None]
            scores.masked_fill_(causal_mask[None, :, :], float("-inf"))
            out_idx[:, s:e] = torch.topk(scores, k=self.topk, dim=-1).indices
        return out_idx


class MistralLarge5SparseMQAAttention(nn.Module):
    """NoPE Sparse MQA (DSA) attention: 16 Q heads, 1 KV head, head_dim=256."""

    def __init__(self, config: MistralLarge5Config, has_indexer: bool = True) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.topk = config.index_topk

        self.wq = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.indexer = MistralLarge5Indexer(config) if has_indexer else None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, L, _ = hidden_states.shape
        q = self.wq(hidden_states).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)  # [B, Hq, L, D]
        k = self.wk(hidden_states).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)  # [B, Hkv, L, D]
        v = self.wv(hidden_states).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)

        topk_idx = self.indexer.select_topk(hidden_states) if self.indexer is not None else None
        k_exp = k.expand(B, self.num_heads, L, self.head_dim)
        v_exp = v.expand(B, self.num_heads, L, self.head_dim)

        if topk_idx is None:
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=self.scaling)
        else:
            # First `topk` positions are purely causal dense; tail positions attend only to `topk_idx`.
            head_len = self.topk
            out_head = F.scaled_dot_product_attention(
                q[:, :, :head_len],
                k_exp[:, :, :head_len],
                v_exp[:, :, :head_len],
                is_causal=True,
                scale=self.scaling,
            )
            # Tail: construct boolean mask for chunks of queries to keep VRAM tiny while preserving exact autograd.
            L_tail = L - head_len
            chunk = 256
            out_chunks = [out_head]
            for s in range(0, L_tail, chunk):
                e = min(L_tail, s + chunk)
                mask = torch.zeros((B, 1, e - s, L), dtype=torch.bool, device=hidden_states.device)
                mask.scatter_(-1, topk_idx[:, s:e].unsqueeze(1), True)
                out_c = F.scaled_dot_product_attention(
                    q[:, :, head_len + s : head_len + e],
                    k_exp,
                    v_exp,
                    attn_mask=mask,
                    scale=self.scaling,
                )
                out_chunks.append(out_c)
            attn_out = torch.cat(out_chunks, dim=2)

        attn_out = attn_out.transpose(1, 2).reshape(B, L, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class MistralLarge5ClampedReLU2MLP(nn.Module):
    """Non-gated clamped squared-ReLU MLP (used for dense FFN and shared experts)."""

    def __init__(self, hidden_size: int, intermediate_size: int, clamp_scale: float) -> None:
        super().__init__()
        self.clamp_scale = float(clamp_scale)
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(clamped_relu2(self.w1(x), self.clamp_scale))


class MistralLarge5SingleExpert(nn.Module):
    """One routed expert (`up_proj` = w1 [inter, latent], `down_proj` = w2 [latent, inter]).

    Named `up_proj` / `down_proj` so Block-AP's `expert_parallel` recognises it automatically.
    """

    def __init__(self, latent_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(latent_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, latent_size, bias=False)


class MistralLarge5RoutedExperts(nn.Module):
    """Unfused routed experts container compatible with Block-AP's `expert_parallel.py`."""

    def __init__(self, config: MistralLarge5Config) -> None:
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.clamp_scale = config.activation_tanh_clamp_scale
        self.act_fn = lambda x: clamped_relu2(x, self.clamp_scale)
        for i in range(self.num_experts):
            self.add_module(str(i), MistralLarge5SingleExpert(config.moe_latent_size, config.moe_intermediate_size))

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        if getattr(self, "_bap_ep", None) is not None:  # Block-AP expert parallel (torchrun)
            from auto_round.algorithms.quantization.block_ap.expert_parallel import ep_experts_forward

            return ep_experts_forward(self, hidden_states, top_k_index, top_k_weights)
        orig_shape = hidden_states.shape
        hs = hidden_states.reshape(-1, orig_shape[-1])
        idx = top_k_index.reshape(-1, top_k_index.shape[-1])
        wts = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        num_tokens, top_k = idx.shape

        eid = idx.reshape(-1).to(torch.int64)
        eid_sorted, perm = torch.sort(eid, stable=True)
        ids, counts = torch.unique_consecutive(eid_sorted, return_counts=True)
        tok = torch.div(perm, top_k, rounding_mode="floor")
        xs = hs.index_select(0, tok)

        outs = []
        start = 0
        for e, c in zip(ids.tolist(), counts.tolist()):
            expert = getattr(self, str(e))
            mid = self.act_fn(expert.up_proj(xs[start : start + c]))
            outs.append(expert.down_proj(mid).to(hs.dtype))
            start += c
        ys_sorted = torch.cat(outs, dim=0)
        ys = torch.empty_like(ys_sorted)
        ys.index_copy_(0, perm, ys_sorted)
        ys = ys.view(num_tokens, top_k, orig_shape[-1])
        out = (ys.float() * wts.float().unsqueeze(-1)).sum(dim=1).to(hs.dtype)
        return out.view(orig_shape)


class MistralLarge5LatentMoE(nn.Module):
    """Shortcut latent MoE: routed branch reads shortcut (pre-mixer) streams, shared reads post-mixer."""

    def __init__(self, config: MistralLarge5Config) -> None:
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.routed_scaling_factor
        self.router_bias_space = config.router_bias_space
        self.scoring_func = config.scoring_func
        self.norm_topk_prob = config.norm_topk_prob

        self.shortcut_wide_residual = WideResidualReadout(config.num_residual_streams)
        self.shortcut_norm = MistralLarge5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.gate = nn.Linear(config.hidden_size, config.n_routed_experts, bias=False)
        self.router_biases: nn.Parameter | None = (
            nn.Parameter(torch.zeros(config.n_routed_experts, dtype=torch.float32))
            if config.use_load_balancing_bias
            else None
        )
        self.routed_expert_down_proj = nn.Linear(config.hidden_size, config.moe_latent_size, bias=False)
        self.routed_expert_norm = MistralLarge5RMSNorm(config.moe_latent_size, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = nn.Linear(config.moe_latent_size, config.hidden_size, bias=False)
        self.experts = MistralLarge5RoutedExperts(config)
        self.shared_experts = MistralLarge5ClampedReLU2MLP(
            config.hidden_size,
            config.moe_intermediate_size * config.n_shared_experts,
            config.activation_tanh_clamp_scale,
        )

    def _route(self, router_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = F.linear(router_input.float(), self.gate.weight.float())
        if self.scoring_func == "sigmoid":
            scores = torch.sigmoid(logits)
        else:
            scores = torch.softmax(logits, dim=-1)
        if self.router_biases is not None:
            bias = self.router_biases.float()
            keys = logits + bias if self.router_bias_space == "logit" else scores + bias
        else:
            keys = scores
        topk_ids = torch.topk(keys, k=self.top_k, dim=-1).indices
        topk_weights = scores.gather(-1, topk_ids)
        if self.norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_ids, topk_weights

    def forward(self, ffn_input: torch.Tensor, shortcut_input: torch.Tensor) -> torch.Tensor:
        topk_ids, topk_weights = self._route(shortcut_input)
        routed_in = self.routed_expert_down_proj(shortcut_input)
        routed_out = self.experts(routed_in, topk_ids, topk_weights)
        routed_out = self.routed_expert_up_proj(self.routed_expert_norm(routed_out))
        shared_out = self.shared_experts(ffn_input)
        return routed_out + shared_out


class MistralLarge5DecoderLayer(nn.Module):
    """One wide-residual decoder block: mixer (`M` or `*`) + optional FFN (`-` or `E`).

    `row_lengths`: the input is one row that holds several, end to end along the tokens. Only the mixer relates
    tokens to each other, so it runs per row and the rest runs on all of them together. `row_tokens`
    (`block_ap.token_pack.RowTokens`): the output of these tokens of the joined rows alone.
    """

    supports_row_lengths = supports_row_tokens = True

    def __init__(self, config: MistralLarge5Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.mixer_type = config.layer_types[layer_idx]
        self.ffn_type = config.ffn_layer_types[layer_idx]
        self.has_indexer = config.index_topk_pattern[layer_idx] == "F"

        self.input_layernorm = MistralLarge5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_wide_residual = WideResidualConnection(
            config.num_residual_streams, config.wide_residual_max_forget
        )

        if self.mixer_type == "linear_attention":
            self.self_attn: nn.Module = MistralLarge5GDPAttention(config)
        else:
            self.self_attn = MistralLarge5SparseMQAAttention(config, has_indexer=self.has_indexer)

        self.post_attention_layernorm: MistralLarge5RMSNorm | None = None
        self.ffn_wide_residual: WideResidualConnection | None = None
        self.mlp: nn.Module | None = None
        if self.ffn_type != "none":
            self.post_attention_layernorm = MistralLarge5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.ffn_wide_residual = WideResidualConnection(
                config.num_residual_streams, config.wide_residual_max_forget
            )
            if self.ffn_type == "moe":
                self.mlp = MistralLarge5LatentMoE(config)
            else:
                self.mlp = MistralLarge5ClampedReLU2MLP(
                    config.hidden_size, config.intermediate_size, config.activation_tanh_clamp_scale
                )

    def forward(
        self, hidden_states: torch.Tensor, row_lengths: list[int] | None = None, row_tokens=None, **kwargs
    ) -> torch.Tensor:
        # hidden_states is `residual_streams`: [B, L, num_streams * hidden_size]
        streams = hidden_states
        mixer_in = self.input_layernorm(self.attention_wide_residual.read(streams))

        shortcut_in: torch.Tensor | None = None
        if isinstance(self.mlp, MistralLarge5LatentMoE):
            shortcut_in = self.mlp.shortcut_norm(self.mlp.shortcut_wide_residual.read(streams))

        if row_tokens is not None:
            mixed = []
            for j, row in enumerate(mixer_in.split(row_lengths, dim=1)):
                with row_tokens.mixer(j):
                    mixed.append(self.self_attn(row))
            mixer_out, streams = row_tokens.take(torch.cat(mixed, dim=1), streams)
            if shortcut_in is not None:
                (shortcut_in,) = row_tokens.take(shortcut_in)
        elif row_lengths is None or len(row_lengths) == 1:
            mixer_out = self.self_attn(mixer_in)
        else:
            mixer_out = torch.cat([self.self_attn(row) for row in mixer_in.split(row_lengths, dim=1)], dim=1)
        streams = self.attention_wide_residual.write(streams, mixer_out)

        if self.mlp is not None:
            assert self.ffn_wide_residual is not None and self.post_attention_layernorm is not None
            ffn_in = self.post_attention_layernorm(self.ffn_wide_residual.read(streams))
            if isinstance(self.mlp, MistralLarge5LatentMoE):
                assert shortcut_in is not None
                ffn_out = self.mlp(ffn_in, shortcut_in)
            else:
                ffn_out = self.mlp(ffn_in)
            streams = self.ffn_wide_residual.write(streams, ffn_out)

        return streams


class MistralLarge5PreTrainedModel(PreTrainedModel):
    config_class = MistralLarge5Config
    base_model_prefix = "model"
    _no_split_modules = ["MistralLarge5DecoderLayer"]


class MistralLarge5Model(MistralLarge5PreTrainedModel):
    def __init__(self, config: MistralLarge5Config) -> None:
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([MistralLarge5DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.wide_residual_readout = WideResidualReadout(config.num_residual_streams)
        self.norm = MistralLarge5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor | None = None, inputs_embeds: torch.Tensor | None = None, **kwargs):
        if inputs_embeds is None:
            assert input_ids is not None
            x = self.embed_tokens(input_ids)
        else:
            x = inputs_embeds
        if self.config.residual_in_fp32:
            x = x.float()
        streams = x.repeat(1, 1, self.config.num_residual_streams)
        for layer in self.layers:
            streams = layer(streams)
        return self.norm(self.wide_residual_readout.read(streams))


class MistralLarge5ForCausalLM(MistralLarge5PreTrainedModel):
    def __init__(self, config: MistralLarge5Config) -> None:
        super().__init__(config)
        self.model = MistralLarge5Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids: torch.Tensor | None = None, inputs_embeds: torch.Tensor | None = None, **kwargs):
        hidden_states = self.model(input_ids=input_ids, inputs_embeds=inputs_embeds, **kwargs)
        if self.config.unemb_logits_in_fp32:
            logits = F.linear(hidden_states.float(), self.lm_head.weight.float())
        else:
            logits = self.lm_head(hidden_states)
        return CausalLMOutputWithPast(logits=logits)


# ---------------------------------------------------------------------------
# Checkpoint key mapping (HF model-side <-> Mistral consolidated safetensors)
# ---------------------------------------------------------------------------

_LAYER_KEY_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_EXPERT_KEY_RE = re.compile(r"^mlp\.experts\.(\d+)\.(up_proj|down_proj)\.weight$")


# A finished checkpoint carries the names vLLM loads (ct_finalize ``rename``); the parameters here are called
# up_proj / down_proj (what Block-AP looks for) and {q,k,v}_conv1d.
_SERVING_EXPERT_RE = re.compile(r"^(model\.layers\.\d+\.mlp\.experts\.\d+)\.(w1|w2)(?=\.|$)")
_SERVING_CONV_RE = re.compile(r"^(model\.layers\.\d+\.self_attn\.[qkv]_conv1d)\.weight$")


def parameter_name(key: str) -> str:
    """The name in `MistralLarge5ForCausalLM` of a checkpoint tensor (or module) under either spelling."""
    key = _SERVING_EXPERT_RE.sub(lambda m: f"{m[1]}.{'up_proj' if m[2] == 'w1' else 'down_proj'}", key)
    return _SERVING_CONV_RE.sub(r"\1", key)


class MistralLarge5KeyMapper:
    """Bijective map between `MistralLarge5ForCausalLM` parameter names and Mistral consolidated keys."""

    def __init__(self, hybrid_layer_pattern: str) -> None:
        mixers, ffns, mixer_sub, ffn_sub = parse_hybrid_layer_pattern(hybrid_layer_pattern)
        self.mixers = mixers
        self.ffns = ffns
        self.mixer_sub = mixer_sub
        self.ffn_sub = ffn_sub

    def resolve(self, model_key: str) -> tuple[str, str | None] | None:
        """Return `(weight_key, mxfp4_scale_key_or_None)` in Mistral consolidated checkpoint, or None."""
        if model_key == "model.embed_tokens.weight":
            return ("tok_embeddings.weight", None)
        if model_key == "model.norm.weight":
            return ("norm.weight", None)
        if model_key == "model.wide_residual_readout.read_logit":
            return ("wide_residual_readout.read_logit", None)
        if model_key == "lm_head.weight":
            return ("output.weight", None)

        m = _LAYER_KEY_RE.match(model_key)
        if m is None:
            return None
        b = int(m.group(1))
        rest = m.group(2)
        if b >= len(self.mixer_sub):
            return None
        msub = self.mixer_sub[b]
        fsub = self.ffn_sub[b]

        # Mixer branch
        if rest == "input_layernorm.weight":
            return (f"layers.{msub}.attention_norm.weight", None)
        if rest == "attention_wide_residual.read_logit":
            return (f"layers.{msub}.attention_connection.reader.read_logit", None)
        if rest == "attention_wide_residual.write_logit":
            return (f"layers.{msub}.attention_connection.writer.write_logit", None)
        if rest == "attention_wide_residual.retention_logit":
            return (f"layers.{msub}.attention_connection.writer.discount.retention_logit", None)
        if rest == "self_attn.A_log":
            return (f"layers.{msub}.attention.decay.A_log", None)
        if rest == "self_attn.dt_bias":
            return (f"layers.{msub}.attention.decay.dt_bias", None)
        if rest == "self_attn.o_proj.weight":
            return (f"layers.{msub}.attention.wo.weight", None)
        if rest in ("self_attn.q_conv1d", "self_attn.k_conv1d", "self_attn.v_conv1d"):
            return (f"layers.{msub}.attention." + rest[len("self_attn.") :] + ".weight", None)
        if rest.startswith("self_attn."):
            return (f"layers.{msub}.attention." + rest[len("self_attn.") :], None)

        # FFN branch: dense FFNs live at fsub; shortcut MoEs live at msub in Mistral consolidated ckpt.
        if fsub is None:
            return None
        tgt_sub = fsub if self.ffns[b] == "dense" else msub
        if rest == "post_attention_layernorm.weight":
            return (f"layers.{tgt_sub}.ffn_norm.weight", None)
        if rest == "ffn_wide_residual.read_logit":
            return (f"layers.{tgt_sub}.ffn_connection.reader.read_logit", None)
        if rest == "ffn_wide_residual.write_logit":
            return (f"layers.{tgt_sub}.ffn_connection.writer.write_logit", None)
        if rest == "ffn_wide_residual.retention_logit":
            return (f"layers.{tgt_sub}.ffn_connection.writer.discount.retention_logit", None)

        if self.ffns[b] == "dense":
            if rest in ("mlp.w1.weight", "mlp.w2.weight"):
                return (f"layers.{fsub}.ffn.ffn." + rest[len("mlp.") :], None)
            return None

        # MoE branch (stored under mixer sublayer index `msub`)
        if rest == "mlp.shortcut_wide_residual.read_logit":
            return (f"layers.{msub}.shortcut_moe_reader.read_logit", None)
        if rest == "mlp.shortcut_norm.weight":
            return (f"layers.{msub}.shortcut_moe_pre_norm.weight", None)
        em = _EXPERT_KEY_RE.match(rest)
        if em is not None:
            e = int(em.group(1))
            wname = "w1" if em.group(2) == "up_proj" else "w2"
            return (
                f"layers.{msub}.experts.{e}.{wname}.weight",
                f"layers.{msub}.experts.{e}.{wname}.weight_scale",
            )
        if rest.startswith("mlp."):
            return (f"layers.{msub}." + rest[len("mlp.") :], None)
        return None


def register_mistral_large5() -> None:
    """Register `mistral_large5` with HuggingFace AutoConfig and AutoModelForCausalLM (idempotent)."""
    try:
        AutoConfig.register("mistral_large5", MistralLarge5Config, exist_ok=True)
        AutoModelForCausalLM.register(MistralLarge5Config, MistralLarge5ForCausalLM, exist_ok=True)
    except TypeError:
        # Older transformers without exist_ok
        try:
            AutoConfig.register("mistral_large5", MistralLarge5Config)
        except ValueError:
            pass
        try:
            AutoModelForCausalLM.register(MistralLarge5Config, MistralLarge5ForCausalLM)
        except ValueError:
            pass


class TekkenTokenizer:
    """Minimal tiktoken-backed tokenizer for Mistral Tekken v15 (`tekken.json`).

    Provides the interface AutoRound's calibration / export pipeline needs
    (`encode`, `decode`, `__call__`, `save_pretrained`, `bos/eos/pad_token_id`).
    """

    def __init__(self, tekken_path: str | Path) -> None:
        import base64
        import shutil

        import tiktoken

        self.tekken_path = Path(tekken_path)
        self._shutil = shutil
        with open(self.tekken_path) as f:
            data = json.load(f)
        cfg = data["config"]
        self.num_special = int(cfg["default_num_special_tokens"])
        self.vocab_size = int(cfg["default_vocab_size"])
        self.pattern = cfg["pattern"]

        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        for st in data.get("special_tokens", []):
            r = int(st["rank"])
            s = st["token_str"]
            self.special_to_id[s] = r
            self.id_to_special[r] = s

        n_inner = self.vocab_size - self.num_special
        mergeable_ranks: dict[bytes, int] = {}
        for entry in data["vocab"][:n_inner]:
            r = int(entry["rank"])
            b = base64.b64decode(entry["token_bytes"])
            mergeable_ranks[b] = r
        self._enc = tiktoken.Encoding(
            name=f"tekken_{cfg.get('version', 'v15')}",
            pat_str=self.pattern,
            mergeable_ranks=mergeable_ranks,
            special_tokens={},
        )
        self.unk_token_id = self.special_to_id.get("<unk>", 0)
        self.bos_token_id = self.special_to_id.get("<s>", 1)
        self.eos_token_id = self.special_to_id.get("</s>", 2)
        self.pad_token_id = self.special_to_id.get("<pad>", 11)
        self.bos_token = "<s>"
        self.eos_token = "</s>"
        self.pad_token = "<pad>"
        self.model_max_length = 1048576
        self.padding_side = "right"

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, **kwargs) -> TekkenTokenizer:
        p = Path(model_dir)
        tp = p if p.is_file() else p / "tekken.json"
        if not tp.exists():
            raise FileNotFoundError(f"tekken.json not found in {model_dir}")
        return cls(tp)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [r + self.num_special for r in self._enc.encode(text, allowed_special=set())]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        return ids

    def decode(self, ids: list[int] | torch.Tensor, skip_special_tokens: bool = False) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        parts: list[str] = []
        buf: list[int] = []
        for tid in ids:
            tid = int(tid)
            if tid < self.num_special:
                if buf:
                    parts.append(self._enc.decode(buf))
                    buf.clear()
                if not skip_special_tokens:
                    parts.append(self.id_to_special.get(tid, f"<SPECIAL_{tid}>"))
            else:
                buf.append(tid - self.num_special)
        if buf:
            parts.append(self._enc.decode(buf))
        return "".join(parts)

    def __call__(
        self,
        text: str | list[str],
        return_tensors: str | None = None,
        add_special_tokens: bool = True,
        truncation: bool = False,
        max_length: int | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        encoded = [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]
        if truncation and max_length is not None:
            encoded = [seq[:max_length] for seq in encoded]
        if return_tensors == "pt":
            max_l = max((len(s) for s in encoded), default=0)
            ids_t = torch.full((len(encoded), max_l), self.pad_token_id, dtype=torch.long)
            mask_t = torch.zeros((len(encoded), max_l), dtype=torch.long)
            for i, s in enumerate(encoded):
                ids_t[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                mask_t[i, : len(s)] = 1
            return {"input_ids": ids_t, "attention_mask": mask_t}
        if single:
            return {"input_ids": encoded[0], "attention_mask": [1] * len(encoded[0])}
        return {"input_ids": encoded, "attention_mask": [[1] * len(s) for s in encoded]}

    def save_pretrained(self, save_directory: str | Path, **kwargs) -> tuple[str]:
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / "tekken.json"
        if not dst.exists() or dst.resolve() != self.tekken_path.resolve():
            self._shutil.copy2(self.tekken_path, dst)
        return (str(dst),)
