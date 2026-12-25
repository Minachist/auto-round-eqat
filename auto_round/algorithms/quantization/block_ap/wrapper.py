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
"""Linear wrapper that trains the weight, the scale and the zero point (Block-AP)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from auto_round.algorithms.quantization.block_ap import kernels
from auto_round.data_type.utils import round_ste

#: EfficientQAT clamps the learned scale into this range (its ``CLIPMIN`` and 1e4).
SCALE_MIN, SCALE_MAX = 1e-4, 1e4


def _clamp_ste(x: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """Clamp in the forward pass, identity gradient (EfficientQAT's ``clamp_ste``)."""
    return (x.clamp(low, high) - x).detach() + x


def _signed_clamp_ste(x: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """Clamp the magnitude of a signed scale into [low, high], identity gradient."""
    clamped = torch.where(x < 0, x.clamp(-high, -low), x.clamp(low, high))
    return (clamped - x).detach() + x


class WrapperLinearBlockAP(torch.nn.Module):
    """Fake-quantize a linear layer with trainable weight, scale and zero point.

    Asymmetric integer quantization follows EfficientQAT's ``UniformAffineQuantizer``:
    per-group ``scale`` and ``zero_point`` start from the group's min/max,
    ``q = clamp(round(w / s) + round(z), 0, 2^b - 1)`` and ``w_q = (q - round(z)) * s``,
    with straight-through rounding and clamping of ``s`` and ``z``. Symmetric
    quantization (not in EfficientQAT) uses AutoRound's ``int_sym`` grid,
    ``q = clamp(round(w / s), -2^(b-1), 2^(b-1) - 1)`` and ``w_q = q * s``, starting from
    AutoRound's RTN scale, and trains only ``s``.

    The weight is trained as an fp32 master copy; the original layer is untouched
    until :meth:`unwrapper` writes the quantized weight and the ``scale`` / ``zp``
    attributes the exporters read, in the same layout as ``WrapperLinear``.

    ``param_mode="abs"`` trains the weight and the scale themselves (EfficientQAT).
    ``param_mode="relative"`` trains ``u = w / s0`` (``s0`` = the group's initial scale
    magnitude, fixed) and ``log |s|``, so optimizer steps are in grid units and relative
    scale changes at every bit width. Both describe the same fake-quantized weight.
    """

    def __init__(
        self,
        orig_layer: torch.nn.Module,
        enable_minmax_tuning: bool = True,
        enable_norm_bias_tuning: bool = False,
        enable_torch_compile: bool = False,
        device: str | torch.device = "cpu",
        param_mode: str = "abs",
        init_source=None,
        scale_init: float | str = 1.0,
        fused_qdq: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        if param_mode not in ("abs", "relative"):
            raise ValueError(f"unknown param_mode {param_mode!r}")
        self.param_mode = param_mode
        if not isinstance(orig_layer, torch.nn.Linear):
            raise NotImplementedError(f"Block-AP only wraps torch.nn.Linear, got {type(orig_layer).__name__}")
        data_type = str(getattr(orig_layer, "data_type", "int"))
        if not data_type.startswith("int") or "dq" in data_type:
            raise NotImplementedError(f"Block-AP supports plain integer weights only, got data_type={data_type!r}")
        if getattr(orig_layer, "act_bits", 16) < 16:
            raise NotImplementedError("Block-AP does not quantize activations (act_bits must be 16)")

        self.orig_layer = orig_layer
        self.output_device = device
        self.device = orig_layer.tuning_device if hasattr(orig_layer, "tuning_device") else device
        self.bits = int(orig_layer.bits)
        self.sym = bool(getattr(orig_layer, "sym", False))
        self.scale_dtype = getattr(orig_layer, "scale_dtype", torch.float16) or torch.float16
        self.qmax = 2**self.bits - 1
        self.half_range = 2 ** (self.bits - 1)

        weight = getattr(orig_layer, "get_weight", lambda: orig_layer.weight)()
        out_features, in_features = weight.shape
        group_size = orig_layer.group_size
        if not isinstance(group_size, int) or group_size <= 0 or group_size >= in_features:
            group_size = in_features
        if in_features % group_size != 0:
            raise NotImplementedError(
                f"Block-AP needs in_features ({in_features}) divisible by group_size ({group_size})"
            )
        self.group_size = group_size
        self.out_features, self.in_features = out_features, in_features

        master = weight.detach().to(self.device, torch.float32).clone()
        groups = master.view(out_features, in_features // group_size, group_size)
        with torch.no_grad():
            if self.sym:
                # AutoRound's int_sym RTN scale: the larger-magnitude side maps to -2^(b-1)
                wmin = groups.amin(-1).clamp(max=0)
                wmax = groups.amax(-1).clamp(min=0)
                wmin_abs = -wmin
                max_v = (2 * (wmax < wmin_abs).int() - 1) * torch.maximum(wmax, wmin_abs)
                scale = max_v / self.half_range
                scale = torch.where(scale < 0, scale.clamp(max=-SCALE_MIN), scale.clamp(min=SCALE_MIN))
                zero_point = None
            else:
                xmin, xmax = groups.amin(-1), groups.amax(-1)
                scale = ((xmax - xmin) / self.qmax).clamp(SCALE_MIN, SCALE_MAX)
                zero_point = (-(xmin / scale)).clamp(-1e4, 1e4).round()
                if scale_init not in (1.0, "search"):  # shrink the clipping window about 0, same zero point
                    scale = (scale * float(scale_init)).clamp(SCALE_MIN, SCALE_MAX)

        if init_source is not None:
            master, scale, zero_point = self._init_from(init_source, orig_layer)
            groups = master.view(out_features, in_features // group_size, group_size)
        # |min/max scale| per group: the grid step "relative" mode and weight_trust measure in
        self.register_buffer("s0", scale.abs().contiguous(), persistent=False)
        if scale_init == "search" and init_source is None:
            scale = self._search_scale(master, scale, zero_point)
        if param_mode == "abs":
            self.weight = torch.nn.Parameter(master)
            self.scale = torch.nn.Parameter(scale.contiguous())
            self.params = {"weight": self.weight, "scale": self.scale}
        else:
            self.register_buffer("scale_sign", torch.sign(scale).contiguous(), persistent=False)
            unit = (groups / self.s0.unsqueeze(-1)).reshape(out_features, in_features)
            self.u = torch.nn.Parameter(unit.contiguous())
            self.log_scale = torch.nn.Parameter(scale.abs().log().contiguous())
            self.params = {"u": self.u, "log_scale": self.log_scale}
        if zero_point is not None:
            self.zero_point = torch.nn.Parameter(zero_point.contiguous())
            self.params["zero_point"] = self.zero_point
        else:
            self.zero_point = None
        # fused path (kernels.py): the fake-quantized weight is built once per optimizer step and the
        # micro batches accumulate the fp32 gradient of that weight (see enable_cache)
        self.fused = bool(fused_qdq) and kernels.fused_available(self.device)
        self._cached = False
        self._wq = None  # cached fake-quantized weight (compute dtype)
        self._gbuf = None  # fp32 dL/d(wq) of the current step; becomes the weight's .grad
        self._accum_fresh = True  # the next micro batch overwrites _gbuf instead of adding to it
        self._grad_ready_hook = None  # called once the step's weight gradient is final (data parallel)
        self._pending_bwd = 0  # graph uses of the cached weight whose backward has not run yet
        self._released = None  # (shape, dtype, device) of the original weight after release_orig_weight()
        self._pair = None  # an expert's gate_proj: gate and up as one matrix (expert_parallel._joined)
        self._tokens = None  # (the tokens of the next forward that are not padding, its shape) (token_pack.TokenPack)

    @torch.no_grad()
    def _search_scale(self, master, scale, zero_point):
        """The scale of each group, as a multiple of the min/max scale, that rounds its weights with the least squared
        error: at few bits, a narrower window with some weights clipped."""
        from auto_round.algorithms.quantization.block_ap.scale_search import search_scale

        low, high = kernels.grid_range(self.bits, self.sym)
        zero = None if zero_point is None else zero_point.round().clamp(0, self.qmax)
        # W2's best windows are the narrowest: 0.35 to 0.6 of the min/max one
        found = search_scale(master, scale, zero, low, high, self.group_size, 0.3 if self.bits <= 2 else 0.45)
        return torch.where(found < 0, found.clamp(max=-SCALE_MIN), found.clamp(min=SCALE_MIN))

    @torch.no_grad()
    def _init_from(self, init_source, orig_layer):
        """Dequantized weight, scale and zero point of ``orig_layer`` in ``init_source``."""
        name = getattr(orig_layer, "global_name", None)
        found = init_source.get(name) if name is not None else None
        if found is None:
            raise ValueError(f"Block-AP init_from: {name!r} is not quantized in {init_source.path}")
        if self.sym or found[2] is None:
            raise NotImplementedError("Block-AP init_from supports asymmetric quantization only")
        if init_source.bits != self.bits or init_source.group_size != self.group_size:
            raise ValueError(
                f"Block-AP init_from: {name} is W{init_source.bits} g{init_source.group_size} in the checkpoint, "
                f"W{self.bits} g{self.group_size} here"
            )
        q_minus_zp, scale, zero_point = (t.to(self.device) for t in found)
        scale = scale.float().clamp(SCALE_MIN, SCALE_MAX)
        groups = q_minus_zp.view(self.out_features, -1, self.group_size).float() * scale.unsqueeze(-1)
        return groups.reshape(self.out_features, self.in_features), scale, zero_point.float()

    def release_orig_weight(self) -> None:
        """Free the original layer's weight while training (the fp32 master holds its values); :meth:`unwrapper`
        allocates it again for the quantized weight. Expert parallel uses this for the experts a rank owns."""
        w = self.orig_layer.weight
        if self._released is not None or w.device.type == "meta":
            return
        self._released = (tuple(w.shape), w.dtype, w.device)
        w.data = torch.empty(0, dtype=w.dtype, device=w.device)

    @torch.no_grad()
    def grid_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(integers minus the zero point [out, in], signed scale [out, groups])`` of the forward, fp32."""
        scale, zero_point = self._train_scale_zero()
        q = self._quantize(self.master_weight(), scale, zero_point)[1].view(self.out_features, -1, self.group_size)
        if zero_point is not None:
            q = q - zero_point.unsqueeze(-1)
        return q.reshape(self.out_features, self.in_features).contiguous(), scale.contiguous().clone()

    @torch.no_grad()
    def set_quantized(self, q: torch.Tensor, scale: torch.Tensor) -> None:
        """Hold exactly these integers (minus the zero point, which stays) and signed scales, as if training had ended
        there."""
        if q.shape != (self.out_features, self.in_features) or scale.shape != self.s0.shape:
            raise ValueError(
                f"stored weight {tuple(q.shape)} with scales {tuple(scale.shape)}; this layer is "
                f"{(self.out_features, self.in_features)} with {tuple(self.s0.shape)}"
            )
        q, scale = q.to(self.device, torch.float32), scale.to(self.device, torch.float32)
        signed = q.view(self.out_features, -1, self.group_size) * torch.sign(scale).unsqueeze(-1)
        self.s0.copy_(scale.abs())
        if self.param_mode == "abs":
            self.scale.copy_(scale)
            self.weight.copy_((signed * self.s0.unsqueeze(-1)).reshape_as(self.weight))
        else:
            self.scale_sign.copy_(torch.sign(scale))
            self.log_scale.copy_(scale.abs().log())
            self.u.copy_(signed.reshape_as(self.u))

    # ------------------------------------------------------------------ parameters
    def weight_param(self) -> torch.nn.Parameter:
        """The trained tensor that carries the weight (``weight`` or ``u``)."""
        return self.weight if self.param_mode == "abs" else self.u

    def scale_param(self) -> torch.nn.Parameter:
        """The trained tensor that carries the scale (``scale`` or ``log_scale``)."""
        return self.scale if self.param_mode == "abs" else self.log_scale

    def trust_halfwidth(self, steps: float) -> torch.Tensor | float:
        """Half-width of the trust box around the initial :meth:`weight_param`, ``steps`` grid steps."""
        if self.param_mode == "relative":
            return float(steps)
        return (steps * self.s0).unsqueeze(-1).expand(-1, -1, self.group_size).reshape(self.out_features, -1)

    def master_weight(self) -> torch.Tensor:
        """The fp32 ``[out, in]`` weight before fake quantization (differentiable)."""
        if self.param_mode == "abs":
            return self.weight
        groups = self.u.view(self.out_features, -1, self.group_size) * self.s0.unsqueeze(-1)
        return groups.reshape(self.out_features, self.in_features)

    def current_scale(self) -> torch.Tensor:
        """The signed per-group scale (differentiable, not clamped)."""
        if self.param_mode == "abs":
            return self.scale
        scale = self.log_scale.exp()
        return scale * self.scale_sign if self.sym else scale

    # ------------------------------------------------------------------ fake quant
    def _quantize(self, weight: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor | None):
        """Return ``(qdq_weight, q)`` for an fp32 ``[out, in]`` weight."""
        groups = weight.view(self.out_features, -1, self.group_size)
        s = scale.unsqueeze(-1)
        if zero_point is None:
            q = kernels.clamp_inclusive(round_ste(groups / s), -self.half_range, self.half_range - 1)
            qdq = q * s
        else:
            z = zero_point.unsqueeze(-1)
            q = kernels.clamp_inclusive(round_ste(groups / s) + z, 0, self.qmax)
            qdq = (q - z) * s
        return qdq.reshape(self.out_features, self.in_features), q

    def _train_scale_zero(self):
        if self.sym:
            return _signed_clamp_ste(self.current_scale(), SCALE_MIN, SCALE_MAX), None
        scale = _clamp_ste(self.current_scale(), SCALE_MIN, SCALE_MAX)
        zero_point = _clamp_ste(round_ste(self.zero_point), 0, self.qmax)
        return scale, zero_point

    def qdq_weight(self) -> torch.Tensor:
        """The fake-quantized weight seen by the forward pass (differentiable)."""
        scale, zero_point = self._train_scale_zero()
        return self._quantize(self.master_weight(), scale, zero_point)[0]

    # ------------------------------------------------------------------ cached (fused) path
    def enable_cache(self, dtype: torch.dtype = torch.bfloat16) -> None:
        """Switch to the fused path: forward with a cached fake-quantized weight in ``dtype``.

        Call :meth:`refresh` after every change of the trained tensors (optimizer step, state
        swap) and :meth:`backward_qdq` once per optimizer step, after the micro batches.
        """
        if not self.fused:
            raise RuntimeError("the fused fake quantization needs CUDA and Triton")
        w = self.weight_param()
        self._wq = torch.empty(w.shape, dtype=dtype, device=w.device)
        self._gbuf = torch.empty(w.shape, dtype=torch.float32, device=w.device)
        self._cached = True
        self._accum_fresh = True
        self.refresh()

    def disable_cache(self) -> None:
        self._cached = False
        self._wq = self._gbuf = self._pair = None
        self._grad_ready_hook = None

    def _kernel_args(self, scale, zero_point):
        rel = self.param_mode == "relative"
        return (
            self.weight_param().detach(),
            scale.detach().contiguous(),
            None if zero_point is None else zero_point.detach().contiguous(),
            self.s0 if rel else None,
            self.bits,
            self.sym,
            self.group_size,
        )

    @torch.no_grad()
    def refresh(self) -> None:
        """Rebuild the cached fake-quantized weight from the trained tensors."""
        scale, zero_point = self._train_scale_zero()
        kernels.qdq_forward(*self._kernel_args(scale, zero_point), out=self._wq)

    def begin_step(self) -> None:
        """The next micro batch starts the gradient of a new optimizer step."""
        self._accum_fresh = True
        self._pending_bwd = 0

    def backward_qdq(self) -> None:
        """Push the step's accumulated dL/d(wq) through the fake quantization into the trained
        tensors' ``.grad`` (the weight's ``.grad`` is the accumulation buffer itself)."""
        if self._accum_fresh:  # no micro batch reached this layer: no gradient, as in autograd
            return
        with torch.enable_grad():
            scale, zero_point = self._train_scale_zero()
        sq = torch.empty_like(self.s0)
        gp, ds, dz = kernels.qdq_backward(
            self._gbuf, *self._kernel_args(scale, zero_point), grad_out=self._gbuf, sq_out=sq
        )
        outs = [(scale, ds)]
        if zero_point is not None:
            outs.append((zero_point, dz))
        outs = [(o, g) for o, g in outs if o.requires_grad]
        if outs:
            torch.autograd.backward([o for o, _ in outs], [g for _, g in outs])
        w = self.weight_param()
        if w.requires_grad:
            w.bap_grad_sq = sq.sum() if w.grad is None else None  # for the gradient norm, without another read
            w.grad = gp if w.grad is None else w.grad.add_(gp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        if self._cached:
            if torch.is_grad_enabled():
                self._pending_bwd += 1
            out = kernels.CachedQLinear.apply(x, self.weight_param(), self)
            bias = self.orig_layer.bias
            if bias is not None:
                out = out + bias.to(device=out.device, dtype=out.dtype)
            return out.to(self.output_device)
        weight = self.qdq_weight().to(x.dtype)
        bias = self.orig_layer.bias
        if bias is not None:
            bias = bias.to(device=x.device, dtype=x.dtype)
        return F.linear(x, weight, bias).to(self.output_device)  # pylint: disable=not-callable

    # ------------------------------------------------------------------ export
    @torch.no_grad()
    def final_scale_zero(self) -> tuple[torch.Tensor, torch.Tensor | int]:
        """Scale in ``scale_dtype`` and integer zero point exactly as they are exported."""
        if self.sym:
            scale = self.current_scale().detach()
            scale = torch.where(scale < 0, scale.clamp(-SCALE_MAX, -SCALE_MIN), scale.clamp(SCALE_MIN, SCALE_MAX))
            return scale.to(self.scale_dtype), self.half_range
        scale = self.current_scale().detach().clamp(SCALE_MIN, SCALE_MAX).to(self.scale_dtype)
        zero_point = self.zero_point.detach().round().clamp(0, self.qmax).to(self.scale_dtype)
        return scale, zero_point

    @torch.no_grad()
    def unwrapper(self, best_params=None) -> torch.nn.Module:
        """Write the quantized weight, ``scale`` and ``zp`` onto the original layer and return it.

        Block-AP keeps the last step's parameters, so ``best_params`` is ignored.
        The weight is quantized with the scale already rounded to ``scale_dtype``, so the
        exporters recover exactly the integers used here.
        """
        scale, zero_point = self.final_scale_zero()
        zp_tensor = None if isinstance(zero_point, int) else zero_point.float()
        qdq, _ = self._quantize(self.master_weight().detach().float(), scale.float(), zp_tensor)
        layer = self.orig_layer
        if self._released is not None:
            shape, dtype, device = self._released
            layer.weight.data = torch.empty(shape, dtype=dtype, device=device)
            self._released = None
        if layer.weight.device.type == "meta":
            layer.to(self.device)
        layer.weight.data.copy_(qdq.to(device=layer.weight.device, dtype=layer.weight.dtype))
        layer.weight.grad = None
        layer.weight.requires_grad_(False)
        layer.scale = scale.reshape(self.out_features, -1).to("cpu")
        layer.zp = zero_point if isinstance(zero_point, int) else zero_point.reshape(self.out_features, -1).to("cpu")
        return layer

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, bits={self.bits}, "
            f"group_size={self.group_size}, sym={self.sym}, param_mode={self.param_mode}"
        )
