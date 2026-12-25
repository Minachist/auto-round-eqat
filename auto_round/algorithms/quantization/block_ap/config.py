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
"""Block-AP (EfficientQAT) algorithm config."""

from __future__ import annotations

import math

from auto_round.algorithms.quantization.sign_round.config import SignRoundConfig
from auto_round.algorithms.registry import register_algorithm

#: Which full-precision (not quantized) parameters of a block Block-AP trains next to
#: the quantized linears. "efficientqat": every parameter whose name contains "weight"
#: (norms, conv1d, ...), as EfficientQAT does; "norms": only parameters of modules whose
#: class name contains "norm"; "none": only the quantized linears and their scale/zero.
FP_PARAM_MODES = ("efficientqat", "norms", "none")
#: How the quantized linears' weight and scale are parameterized. "abs": the fp32 weight
#: and the scale themselves (EfficientQAT), so a learning rate is an absolute step and the
#: same value is a ~5x larger relative step at 4 bits than at 2 bits; "relative": the
#: weight in units of its group's initial scale and the log of the scale, so
#: ``weight_lr`` is a step in grid units and ``quant_lr`` a relative step of the scale,
#: the same at every bit width.
PARAM_MODES = ("abs", "relative")
#: Block loss. "mse": mean squared error of the block output (EfficientQAT, AutoRound);
#: "token_rel": per token, the squared error divided by the reference output's squared
#: norm, averaged over tokens, so tokens with huge residual norms (attention sinks) do not
#: dominate. "kl_full": ``mean(|(pred - ref) A|^2)`` with a fixed C x C matrix ``A`` loaded from
#: ``loss_weights`` (e.g. ``F^(1/2)`` of the Fisher matrix of the final KL, pulled back to the residual stream and
#: computed by the user); ``A = I`` is plain MSE.
LOSS_TYPES = ("mse", "token_rel", "kl_full")
SELECT_MODES = ("last", "best")
#: EfficientQAT's learning rates expressed in the relative parameterization at 2 bits
#: (Qwen3.5-4B, g128: median scale ~1.5e-2): 2e-5 / 1.5e-2 grid steps, 1e-4 / 1.5e-2.
RELATIVE_WEIGHT_LR, RELATIVE_QUANT_LR = 1.3e-3, 6e-3
#: ``weight_lr="auto"`` ("relative" only): the weight lr of a block is ``AUTO_LR_CONSTANT / sqrt(steps)``, ``steps`` being
#: the block's optimizer updates. Measured on Qwen3.5-4B and Qwen3.8-27B with self-generated chat calibration
#: (2048 conversations, 9 rows per update, cosine to lr/20, AdamW eps 1e-15, last step kept): the best weight lr falls
#: approximately as 1/sqrt(steps) on the 4B W4 sweep. 0.084 is a compromise across
#: the measured curves with the four chat domains weighted equally (the 27B
#: prefers a lower constant, 4B W3 sym with the x1.5 scale a higher one). Doubling the rows per update to 18 (4B W4
#: asym, 224 updates) moved the best constant by x1.03 [0.99, 1.07], so the rule does not scale with the rows per
#: update; outside 9..18 rows it warns.
AUTO_LR_CONSTANT = 0.084
#: ``quant_lr="auto"``: the scale lr is this multiple of the weight lr, keyed by ``(bits, sym)``. Measured at g128:
#: W4 asym is flat from x0.75 to x1.5; W3 sym is best near x1.5 (x3 lost 1.6% on 4B and 6% on 27B, x0.75 lost 2%).
#: Uniform W2 asym g128 with the default scale initialization uses x3 (4.9% lower equal-domain KLD on 4B at 225 steps).
AUTO_SCALE_RATIO = {(4, False): 1.5, (3, True): 1.5}
AUTO_SCALE_RATIO_FALLBACK = 1.5
AUTO = "auto"


def _bits_map(conv):
    """CLI parser of "BITS:VALUE[,BITS:VALUE...]" -> {bits: conv(value)} (``--bap_weight_lr_bits``, ``--bap_epochs_bits``)."""

    def parse(text: str) -> dict:
        out = {}
        for item in text.split(","):
            if not item.strip():
                continue
            bits, sep, value = item.partition(":")
            if not sep:
                raise ValueError(f"{item!r}: expected BITS:VALUE")
            out[int(bits)] = conv(value)
        return out

    parse.__name__ = f"bits_to_{conv.__name__}"
    return parse


def _lr_arg(name, value):
    """``None``, ``"auto"`` or a number (a numeric string is accepted); returns (float or None, is_auto)."""
    if value is None:
        return None, False
    if isinstance(value, str):
        if value.strip().lower() == AUTO:
            return None, True
        try:
            return float(value), False
        except ValueError:
            raise ValueError(f"`{name}` must be a number or 'auto', got {value!r}") from None
    return float(value), False


class BlockAPConfig(SignRoundConfig):
    """Configuration for Block-AP block-wise training.

    Defaults follow the EfficientQAT paper and its reference scripts: AdamW without
    weight decay, a cosine schedule per parameter group down to ``lr / min_lr_factor``,
    gradient-norm clipping at 0.3, two epochs over the calibration set, and the
    weight learning rate 2e-5 for <=2-bit layers and 1e-5 otherwise. The micro-batch
    size is AutoRound's ``batch_size`` (EfficientQAT uses 2) and
    ``gradient_accumulate_steps`` micro batches make one optimizer step. By default the
    parameters of the last step are kept, as in EfficientQAT.

    Args:
        epochs: Passes over the training samples per block. The number of optimizer
            steps per block is ``epochs * (nsamples - val_samples) // (batch_size *
            gradient_accumulate_steps)``.
        weight_lr_by_bits: ``{bits: lr}`` for the quantized linears' weights of those bit widths (a
            mixed layer_config); other bit widths fall back to ``weight_lr`` and its defaults.
        epochs_by_bits: ``{bits: epochs}``. A block trains its linears jointly, so it takes the epochs of
            its lowest-bit quantized linear; bit widths not listed use ``epochs``.
        weight_lr: Learning rate of the quantized linears' weights (see ``param_mode``);
            in "abs" mode also of the trained fp parameters. "auto" ("relative" only; the default
            there) is ``auto_lr_constant / sqrt(steps)`` per block, ``steps`` being the block's
            optimizer updates (:data:`AUTO_LR_CONSTANT`). ``None`` in "abs" picks 2e-5 at <=2 bits, else 1e-5.
            ``weight_lr_by_bits`` and a number here override "auto".
        quant_lr: Learning rate of the per-group scale (and, in "abs" mode, the zero
            point). "auto" ("relative" only; the default there) is a multiple of the block's weight lr (that of
            its lowest-bit quantized linear) set by that linear's format (:data:`AUTO_SCALE_RATIO`), whether the
            weight lr is automatic or given. ``None`` in "abs" is 1e-4.
        auto_lr_constant: The constant of ``weight_lr="auto"``.
        zero_lr: Learning rate of the zero point alone (grid units in both modes); ``None``
            keeps the rule above. The zero point is rounded in the forward pass, so it only
            changes once it has moved 0.5: with a cosine schedule to ``lr / 20`` the most it
            can travel is about ``0.52 * steps * zero_lr``, i.e. EfficientQAT's 1e-4 never
            moves it within ~10k steps. A zero point that moves shifts the clipping window
            (its gradient comes from the clipped weights only).
        scale_init: The scale starts at ``scale_init`` x the min/max scale with the min/max zero
            point, i.e. the clipping window shrunk about 0 (1.0: EfficientQAT's min/max init).
            Asymmetric quantization only. "search": each group starts at the multiple of its min/max scale
            that rounds its weights with the least squared error (either symmetry; the zero point stays).
            Ignored with ``init_from``.
        min_lr_factor: The cosine schedules end at ``lr / min_lr_factor``.
        clip_grad: Max global gradient norm; <= 0 disables clipping.
        weight_decay: AdamW weight decay for every group.
        train_fp_params: One of :data:`FP_PARAM_MODES`.
        adam_eps: AdamW ``eps`` of every parameter group (``None``: 1e-15 in "relative", 1e-8 in "abs"). The block loss is a mean over
            millions of outputs, so gradients are tiny (4B, block 0, W2: ~1e-8 for a weight,
            ~1e-10 for a zero point or a "relative" weight); with the default 1e-8 such a
            parameter moves by ``lr * grad / eps`` (SGD-like, far below ``lr`` per step)
            instead of ``lr * m / sqrt(v)``. A value below the gradients (1e-15) makes
            the step independent of the gradient's scale.
        zero_eps: AdamW ``eps`` of the zero point when it has its own group (``zero_lr``
            set, or "relative"); ``None`` is ``adam_eps``. With 1e-8 the zero point never moves.
        param_mode: One of :data:`PARAM_MODES`.
        loss_type: One of :data:`LOSS_TYPES`.
        select: "last" keeps the last step; "best" keeps the evaluated state (including
            the initial one) with the lowest block loss on the held-out samples, or on all
            training samples when ``val_samples`` is 0.
        val_samples: Calibration samples held out of training and used only for ``select``.
            The same samples are held out in every block. With ``select="last"`` they are
            still held out and evaluated on the same schedule, only to log the held-out loss.
        eval_every: Optimizer steps between evaluations (``select="best"``, or held-out samples); ``None`` is
            once per epoch.
        ema_decay: If > 0, keep an exponential moving average of the trained parameters
            (decay ``min(ema_decay, (1 + t) / (10 + t))`` at step ``t``); the average is what
            is evaluated and kept.
        weight_trust: If > 0, after every step the weights are projected back into
            ``initial weight +- weight_trust * initial scale`` (a box in grid steps).
        init_from: Directory of a pack-quantized compressed-tensors checkpoint of the same
            model (e.g. an AutoRound result) to start from instead of RTN min/max: every
            quantized linear starts at that checkpoint's dequantized weight, scale and zero
            point (asymmetric only). With ``select="best"`` the starting point is a candidate.
        loss_weights: Path of a ``.npy`` C x C float matrix ``A`` for ``loss_type="kl_full"``.
        fused_qdq: Build each quantized linear's fake-quantized weight once per optimizer step
            with a fused Triton kernel, accumulate the micro batches' weight gradients in fp32
            and push them through the fake quantization once per step (CUDA only; the same
            values as the unfused graph, gradients up to fp32 summation order). ``False`` runs
            the reference autograd graph in every micro batch.
        expert_parallel: "auto" makes the unfused MoE experts of a block expert parallel under torchrun
            (every rank owns, wraps and trains a share of each MoE layer's experts; the rest of the block stays
            data parallel, see ``expert_parallel.py``); "off" keeps the replicated data parallel.
        train_router: Train the MoE router weights as fp parameters (``train_fp_params``). Off by default: the
            routing stays the original model's.
        adam_state_dtype: "fp32" (torch AdamW) or "bf16": the quantized weights' AdamW moments are kept in bf16
            (written back with stochastic rounding, ``optim.py``), saving 4 bytes per weight. Under expert parallel
            only the experts this rank owns get bf16 moments (the replicated linears are small and stay fp32).
            Scale, zero point and fp parameters keep fp32 moments.
        micro_tokens: Join the rows of a step (and of the collections) along the tokens, up to this many tokens per
            forward, instead of one forward per micro batch. For rows of different lengths under expert parallel,
            whose cost per forward does not depend on the length; blocks that cannot take joined rows
            (``supports_row_lengths``) keep the micro batches. The loss stays the mean over the rows.
            Set it to what fits: the longest row or more. ``None``: off.
        tuned_blocks: Directory with the shards of an interrupted run of the same settings. A block whose tensors are
            all there takes its quantized weights and trained fp parameters from them and is not trained again.
        fused_norm: Run the block's RMSNorms (the Qwen3.5 and Qwen4 families' zero-centred and gated ones,
            Mistral 5's) and the mixtures of Qwen4's hyper connections with
            fused Triton kernels in the reference collection, the tuning and the output collection
            alike (CUDA only; about 1 in 10^5 outputs differs from eager by one bf16 ulp, from the
            summation order of the mean). The trained norm weights get their gradient from the fused backward.
        skip_padding: Leave the tokens after a row's last one in the loss (right padding) out of the matrix products of
            the MLP and of the quantized linears (``token_pack.py``). A causal decoder's other tokens do not see them,
            so the loss and the gradients stay the same. ``False`` for a block whose tokens can see later ones.
        token_share: Share of the tokens in the loss that a training step uses, drawn anew every time and spread evenly
            along the rows (``token_pack.py``). The tokens of a row are alike, so 0.25 trains almost as well per step as
            1.0, and the matrix products that only the other tokens need are left out: the MLP (the experts) and the
            mixer's queries, gates and output projection run on the drawn tokens. ``loss_type="mse"``; blocks with
            expert parallel need ``micro_tokens``.
        sync_every: Under torchrun, a dense block's optimizer steps between two exchanges. 1: the ranks sum their gradients
            in every step. N > 1: every rank takes the steps on its own rows alone, and every N steps, and at the end, the
            ranks average the trained tensors. An AdamW step has about the size of the learning rate however noisy its
            gradient is, so the mean of the ranks' steps does what a step on the summed gradient does, for 1/N of the
            traffic, which otherwise takes longer than the products once ``token_share`` has cut those. Blocks with
            expert parallel exchange every step.
        solve_writers: After the training, solve the integers and scales of the linears that write to the block's output
            (the attention's output projection and the MLP's down projection) by coordinate descent on the calibration
            rows' squared error, which is a quadratic form of their weights (``writers.py``). The value is the share of
            the tokens that the form is summed over in one more forward pass (0: no solve). 0.25 was enough for an MLP
            width of 3584; at 9216 all tokens lower a block's own error by another 3 to 6%.
        token_probes: File of ``sensitivity.py``, fitted on a few rows of the same BF16 model: what the error of a token
            counts for the final KL, predicted from the reference output. The loss (and ``solve_writers``) weighs the
            tokens by its square root and draws them in proportion, in the blocks the file has a probe for (by default
            the second half). Needs ``token_share`` < 1.
        **kwargs: Forwarded to :class:`SignRoundConfig` (``nblocks``,
            ``enable_quanted_input``, ``nsamples``, ...). ``iters`` is derived from
            ``epochs`` and only used for logging and scheduling heuristics.
    """

    def __init__(
        self,
        *,
        epochs: int = 2,
        weight_lr: float | str | None = None,
        weight_lr_by_bits: dict[int, float] | None = None,
        epochs_by_bits: dict[int, int] | None = None,
        quant_lr: float | str | None = None,
        auto_lr_constant: float = AUTO_LR_CONSTANT,
        zero_lr: float | None = None,
        scale_init: float | str = 1.0,
        adam_eps: float | None = None,
        zero_eps: float | None = None,
        min_lr_factor: float = 20.0,
        clip_grad: float = 0.3,
        weight_decay: float = 0.0,
        train_fp_params: str = "efficientqat",
        param_mode: str = "abs",
        loss_type: str = "mse",
        select: str = "last",
        val_samples: int = 0,
        eval_every: int | None = None,
        ema_decay: float = 0.0,
        weight_trust: float = 0.0,
        init_from: str | None = None,
        loss_weights: str | None = None,
        fused_qdq: bool = True,
        fused_norm: bool = True,
        skip_padding: bool = True,
        token_share: float = 1.0,
        sync_every: int = 1,
        solve_writers: float = 0.0,
        token_probes: str | None = None,
        expert_parallel: str = "auto",
        train_router: bool = False,
        adam_state_dtype: str = "fp32",
        micro_tokens: int | None = None,
        tuned_blocks: str | None = None,
        **kwargs,
    ) -> None:
        if micro_tokens is not None and int(micro_tokens) <= 0:
            raise ValueError("`micro_tokens` must be >= 1")
        if not 0.0 < float(token_share) <= 1.0:
            raise ValueError("`token_share` must be in (0, 1]")
        if int(sync_every) < 1:
            raise ValueError("`sync_every` must be at least 1")
        if not 0.0 <= float(solve_writers) <= 1.0:
            raise ValueError("`solve_writers` is a share of the tokens, in [0, 1]")
        if token_probes and not float(token_share) < 1.0:
            raise ValueError("`token_probes` weighs the tokens that `token_share` < 1 draws")
        if loss_type != "mse" and (float(token_share) < 1.0 or solve_writers):
            raise ValueError("`token_share` and `solve_writers` need loss_type='mse'")
        if solve_writers and (select == "best" or ema_decay):
            raise ValueError("`solve_writers` starts from the last step: no select='best' and no `ema_decay` with it")
        if int(sync_every) > 1 and ema_decay:
            raise ValueError("`ema_decay` follows the steps that all ranks take together: it needs sync_every=1")
        if adam_state_dtype not in ("fp32", "bf16"):
            raise ValueError(f"`adam_state_dtype` must be 'fp32' or 'bf16', got {adam_state_dtype!r}")
        if expert_parallel not in ("auto", "off"):
            raise ValueError(f"`expert_parallel` must be 'auto' or 'off', got {expert_parallel!r}")
        if int(epochs) <= 0:
            raise ValueError("`epochs` must be >= 1 for Block-AP")
        if train_fp_params not in FP_PARAM_MODES:
            raise ValueError(f"`train_fp_params` must be one of {FP_PARAM_MODES}, got {train_fp_params!r}")
        if min_lr_factor <= 0:
            raise ValueError("`min_lr_factor` must be > 0")
        if param_mode not in PARAM_MODES:
            raise ValueError(f"`param_mode` must be one of {PARAM_MODES}, got {param_mode!r}")
        if loss_type not in LOSS_TYPES:
            raise ValueError(f"`loss_type` must be one of {LOSS_TYPES}, got {loss_type!r}")
        if select not in SELECT_MODES:
            raise ValueError(f"`select` must be one of {SELECT_MODES}, got {select!r}")
        if int(val_samples) < 0 or (eval_every is not None and int(eval_every) <= 0):
            raise ValueError("`val_samples` must be >= 0 and `eval_every` >= 1")
        if not 0.0 <= float(ema_decay) < 1.0:
            raise ValueError("`ema_decay` must be in [0, 1)")
        if float(weight_trust) < 0:
            raise ValueError("`weight_trust` must be >= 0")
        if zero_lr is not None and float(zero_lr) < 0:
            raise ValueError("`zero_lr` must be >= 0")
        weight_lr, weight_auto = _lr_arg("weight_lr", weight_lr)
        quant_lr, quant_auto = _lr_arg("quant_lr", quant_lr)
        if param_mode == "relative":
            # the automatic rule is the default of the relative parameterization (grid units, AdamW eps 1e-15)
            weight_auto = weight_auto or weight_lr is None
            quant_auto = quant_auto or quant_lr is None
        elif weight_auto or quant_auto:
            raise ValueError("`weight_lr`/`quant_lr` 'auto' is defined in grid units: it needs param_mode='relative'")
        if float(auto_lr_constant) <= 0:
            raise ValueError("`auto_lr_constant` must be > 0")
        if adam_eps is None:
            adam_eps = 1e-15 if param_mode == "relative" else 1e-8
        if float(adam_eps) <= 0 or (zero_eps is not None and float(zero_eps) <= 0):
            raise ValueError("`adam_eps` and `zero_eps` must be > 0")
        if scale_init != "search" and not 0.0 < float(scale_init) <= 1.0:
            raise ValueError("`scale_init` must be in (0, 1] or 'search'")
        if loss_type == "kl_full" and not loss_weights:
            raise ValueError("`loss_type='kl_full'` needs `loss_weights` (a .npy file of the C x C matrix A)")
        for name in ("lr", "minmax_lr", "enable_adam", "optimizer", "lora_rank", "enable_alg_ext"):
            if kwargs.get(name):
                raise ValueError(f"`{name}` is a SignRound option and has no effect in Block-AP")
        if epochs_by_bits and any(int(e) <= 0 for e in epochs_by_bits.values()):
            raise ValueError("`epochs_by_bits` values must be >= 1")
        kwargs.setdefault("iters", max([int(epochs)] + [int(e) for e in (epochs_by_bits or {}).values()]))
        super().__init__(**kwargs)
        self.epochs = int(epochs)
        self.weight_lr = weight_lr
        self.weight_lr_auto = bool(weight_auto)
        self.auto_lr_constant = float(auto_lr_constant)
        self.weight_lr_by_bits = {int(b): float(v) for b, v in (weight_lr_by_bits or {}).items()}
        self.epochs_by_bits = {int(b): int(v) for b, v in (epochs_by_bits or {}).items()}
        self.quant_lr = quant_lr
        self.quant_lr_auto = bool(quant_auto)
        self.zero_lr_override = None if zero_lr is None else float(zero_lr)
        self.scale_init = scale_init if scale_init == "search" else float(scale_init)
        self.adam_eps = float(adam_eps)
        self.zero_eps_override = None if zero_eps is None else float(zero_eps)
        self.min_lr_factor = float(min_lr_factor)
        self.clip_grad = float(clip_grad)
        self.weight_decay = float(weight_decay)
        self.train_fp_params = train_fp_params
        self.param_mode = param_mode
        self.loss_type = loss_type
        self.select = select
        self.val_samples = int(val_samples)
        self.eval_every = None if eval_every is None else int(eval_every)
        self.ema_decay = float(ema_decay)
        self.weight_trust = float(weight_trust)
        self.init_from = init_from
        self.loss_weights = loss_weights
        self.fused_qdq = bool(fused_qdq)
        self.fused_norm = bool(fused_norm)
        self.skip_padding = bool(skip_padding)
        self.token_share = float(token_share)
        self.sync_every = int(sync_every)
        self.solve_writers = float(solve_writers)
        self.token_probes = token_probes
        self.expert_parallel = expert_parallel
        self.train_router = bool(train_router)
        self.adam_state_dtype = adam_state_dtype
        self.micro_tokens = None if micro_tokens is None else int(micro_tokens)
        self.tuned_blocks = tuned_blocks

    @classmethod
    def register_args(cls, registry) -> None:
        """The command line of Block-AP (``auto_round --alg_configs block_ap --help``): its own fields as ``--bap_*``,
        with the constructor's defaults, and the two SignRound fields it uses (``--nblocks``,
        ``--gradient_accumulate_steps``). The SignRound learning rates and switches have no effect here."""
        add = registry.add_argument
        add("--nblocks", field="nblocks", default=1, type=int, help="Number of blocks to optimize together.")
        add(
            "--gradient_accumulate_steps",
            field="gradient_accumulate_steps",
            default=1,
            type=int,
            help="Gradient accumulation steps per update.",
        )
        add("--bap_epochs", field="epochs", default=2, type=int, help="Passes over the training samples per block.")
        add(
            "--bap_param",
            field="param_mode",
            default="abs",
            choices=list(PARAM_MODES),
            help="'relative': weights in grid units and the log of the scale, with the automatic learning rates; "
            "'abs': EfficientQAT's parameterization.",
        )
        add(
            "--bap_weight_lr",
            field="weight_lr",
            default=None,
            type=str,
            help="Learning rate of the quantized weights: a number or 'auto' (the default with --bap_param relative: "
            "auto_lr_constant / sqrt(optimizer updates of the block)).",
        )
        add(
            "--bap_quant_lr",
            field="quant_lr",
            default=None,
            type=str,
            help="Learning rate of the scales: a number or 'auto' (the default with --bap_param relative: a multiple "
            "of the weight learning rate set by the format).",
        )
        add(
            "--bap_auto_lr_constant",
            field="auto_lr_constant",
            default=AUTO_LR_CONSTANT,
            type=float,
            help="The constant of --bap_weight_lr auto.",
        )
        add(
            "--bap_weight_lr_bits",
            field="weight_lr_by_bits",
            default=None,
            type=_bits_map(float),
            help="BITS:LR[,...]: weight learning rate per bit width (a mixed --layer_config).",
        )
        add(
            "--bap_epochs_bits",
            field="epochs_by_bits",
            default=None,
            type=_bits_map(int),
            help="BITS:EPOCHS[,...]: a block takes the epochs of its lowest-bit linear.",
        )
        add("--bap_zero_lr", field="zero_lr", default=None, type=float, help="Learning rate of the zero point alone.")
        add(
            "--bap_scale_init",
            field="scale_init",
            default=1.0,
            type=lambda value: value if value == "search" else float(value),
            metavar="FACTOR|search",
            help="Start the scale at this factor of the min/max scale (asymmetric only), or 'search': per group the "
            "factor that rounds the weights with the least squared error.",
        )
        add(
            "--bap_adam_eps",
            field="adam_eps",
            default=None,
            type=float,
            help="AdamW eps (default 1e-15 with --bap_param relative, else 1e-8).",
        )
        add("--bap_zero_eps", field="zero_eps", default=None, type=float, help="AdamW eps of the zero point.")
        add(
            "--bap_min_lr_factor",
            field="min_lr_factor",
            default=20.0,
            type=float,
            help="The cosine schedules end at lr / this.",
        )
        add(
            "--bap_clip_grad", field="clip_grad", default=0.3, type=float, help="Max gradient norm (<= 0: no clipping)."
        )
        add(
            "--bap_train_fp",
            field="train_fp_params",
            default="efficientqat",
            choices=list(FP_PARAM_MODES),
            help="Full-precision parameters trained next to the quantized linears.",
        )
        add("--bap_loss", field="loss_type", default="mse", choices=list(LOSS_TYPES), help="Block loss.")
        add(
            "--bap_loss_weights",
            field="loss_weights",
            default=None,
            type=str,
            help="C x C .npy matrix for --bap_loss kl_full.",
        )
        add(
            "--bap_select",
            field="select",
            default="last",
            choices=list(SELECT_MODES),
            help="Keep the last step, or the step with the lowest held-out block loss.",
        )
        add(
            "--bap_val",
            field="val_samples",
            default=0,
            type=int,
            help="Calibration samples held out of training (the held-out loss is logged; used by --bap_select best).",
        )
        add(
            "--bap_eval_every",
            field="eval_every",
            default=None,
            type=int,
            help="Optimizer steps between held-out evaluations (default: once per epoch).",
        )
        add(
            "--bap_ema",
            field="ema_decay",
            default=0.0,
            type=float,
            help="EMA decay of the trained parameters (0: off).",
        )
        add(
            "--bap_trust",
            field="weight_trust",
            default=0.0,
            type=float,
            help="Keep each weight within this many grid steps of its start (0: off).",
        )
        add(
            "--bap_init_from",
            field="init_from",
            default=None,
            type=str,
            help="A pack-quantized compressed-tensors checkpoint of the same model to start from.",
        )
        add(
            "--bap_fused_qdq",
            field="fused_qdq",
            default=True,
            action="boolean_optional",
            help="Fused Triton fake quantization (CUDA).",
        )
        add(
            "--bap_fused_norm",
            field="fused_norm",
            default=True,
            action="boolean_optional",
            help="Fused Triton RMSNorms (CUDA).",
        )
        add(
            "--bap_skip_padding",
            field="skip_padding",
            default=True,
            action="boolean_optional",
            help="Leave right padding out of the matrix products of dense blocks (the results stay the same).",
        )
        add(
            "--bap_token_share",
            field="token_share",
            default=1.0,
            type=float,
            help="Share of the tokens a training step computes the loss on, drawn anew every step; the products that only "
            "the other tokens need are left out (e.g. 0.25). MoE blocks with expert parallel: with --bap_micro_tokens.",
        )
        add(
            "--bap_sync_every",
            field="sync_every",
            default=1,
            type=int,
            help="Under torchrun, let every rank take this many optimizer steps on its own rows before the ranks average "
            "the trained tensors, instead of summing the gradients in every step (dense blocks).",
        )
        add(
            "--bap_solve_writers",
            field="solve_writers",
            default=0.0,
            type=float,
            help="After a block's training, solve the integers and scales of its attention output and down projections on "
            "the calibration rows by coordinate descent, from this share of the tokens (e.g. 0.25; 0: no solve).",
        )
        add(
            "--bap_token_probes",
            field="token_probes",
            default=None,
            type=str,
            help="The .npz of `python -m auto_round.algorithms.quantization.block_ap.sensitivity`: the tokens weigh what "
            "their error counts for the final KL (with --bap_token_share < 1).",
        )
        add(
            "--bap_expert_parallel",
            field="expert_parallel",
            default="auto",
            choices=["auto", "off"],
            help="MoE experts under torchrun: expert parallel (auto) or replicated (off).",
        )
        add(
            "--bap_train_router",
            field="train_router",
            default=False,
            action="boolean_optional",
            help="Train the MoE router weights.",
        )
        add(
            "--bap_micro_tokens",
            field="micro_tokens",
            default=None,
            type=int,
            help="Join the rows of a step along the tokens, up to this many per forward (torchrun, expert parallel).",
        )
        add(
            "--bap_tuned_blocks",
            field="tuned_blocks",
            default=None,
            type=str,
            help="Directory with the shards of an interrupted run: blocks complete there are not trained again.",
        )
        add(
            "--bap_adam_state_dtype",
            field="adam_state_dtype",
            default="fp32",
            choices=["fp32", "bf16"],
            help="AdamW moments of the quantized weights.",
        )

    def weight_lr_for(self, bits: int | None, steps: int | None = None) -> float:
        """Learning rate of a quantized layer's weight at ``bits`` in a block of ``steps`` optimizer updates.

        ``weight_lr_by_bits``, then a given ``weight_lr``; else "auto" (``auto_lr_constant / sqrt(steps)``,
        "relative") or EfficientQAT's 2e-5 at <=2 bits, else 1e-5 ("abs").
        """
        if bits is not None and int(bits) in self.weight_lr_by_bits:
            return self.weight_lr_by_bits[int(bits)]
        if self.weight_lr is not None:
            return float(self.weight_lr)
        if self.weight_lr_auto:
            if steps is None or int(steps) <= 0:
                raise ValueError("weight_lr='auto' needs the block's number of optimizer steps")
            return self.auto_lr_constant / math.sqrt(int(steps))
        return 2e-5 if bits is not None and bits <= 2 else 1e-5

    def weight_lr_source(self, bits: int | None) -> str:
        """Where ``weight_lr_for(bits, ...)`` comes from: "by_bits", "given", "auto" or "default"."""
        if bits is not None and int(bits) in self.weight_lr_by_bits:
            return "by_bits"
        if self.weight_lr is not None:
            return "given"
        return "auto" if self.weight_lr_auto else "default"

    @staticmethod
    def auto_scale_ratio(
        bits: int | None, sym: bool | None, *, group_size: int | None = None, scale_init: float = 1.0
    ) -> tuple[float, bool]:
        """(scale lr / weight lr, measured) of ``quant_lr="auto"`` for a linear of that format."""
        key = (None if bits is None else int(bits), bool(sym))
        if key == (2, False) and sym is not None and group_size == 128 and scale_init == 1.0:
            return 3.0, True
        if key in AUTO_SCALE_RATIO:
            return AUTO_SCALE_RATIO[key], True
        return AUTO_SCALE_RATIO_FALLBACK, False

    def epochs_for(self, bits: int | None) -> int:
        """Epochs of a block whose lowest-bit quantized linear has ``bits`` (``epochs_by_bits``, else ``epochs``)."""
        if bits is not None and int(bits) in self.epochs_by_bits:
            return self.epochs_by_bits[int(bits)]
        return self.epochs

    def fp_lr_for(self, bits: int | None) -> float:
        """Learning rate of the block's trained fp parameters (an absolute step in both modes)."""
        if self.param_mode == "abs" and self.weight_lr is not None:
            return float(self.weight_lr)
        return 2e-5 if bits is not None and bits <= 2 else 1e-5

    def scale_lr(
        self,
        bits: int | None = None,
        sym: bool | None = None,
        steps: int | None = None,
        *,
        group_size: int | None = None,
    ) -> float:
        """Learning rate of the scale: a given ``quant_lr``; "auto": :meth:`auto_scale_ratio` of the format
        (``bits``, ``sym``) times the weight lr at ``bits`` and ``steps``; else 1e-4 ("abs", EfficientQAT)."""
        if self.quant_lr is not None:
            return self.quant_lr
        if self.quant_lr_auto:
            if bits is None:
                raise ValueError("quant_lr='auto' needs the format (bits, sym) of the block's lowest-bit linear")
            ratio, _ = self.auto_scale_ratio(bits, sym, group_size=group_size, scale_init=self.scale_init)
            return ratio * self.weight_lr_for(bits, steps)
        return 1e-4

    def zero_lr(self) -> float:
        """Learning rate of the zero point, which is in grid units in both modes.

        "abs" uses the scale's learning rate (EfficientQAT puts both in one group);
        "relative" keeps EfficientQAT's 1e-4. ``zero_lr`` overrides both.
        """
        if self.zero_lr_override is not None:
            return self.zero_lr_override
        return self.scale_lr() if self.param_mode == "abs" else 1e-4

    def zero_eps(self) -> float:
        """AdamW ``eps`` of the zero point when it has its own parameter group."""
        return self.adam_eps if self.zero_eps_override is None else self.zero_eps_override


register_algorithm(
    "block_ap",
    aliases=("block-ap", "blockap", "efficientqat"),
    config_factory=BlockAPConfig,
    summary="Block-AP (EfficientQAT): block-wise AdamW training of weights, scales and zero points.",
)
