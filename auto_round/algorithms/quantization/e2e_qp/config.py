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
"""E2E-QP (EfficientQAT stage 2) settings: ``auto_round refine``'s flags and ``refine_and_save``'s config."""

from __future__ import annotations

import dataclasses

TEACHERS = ("ram", "online", "stream")
SCALE_MODES = ("log", "abs")
LOSS_POSITIONS = ("all", "response")


@dataclasses.dataclass
class E2EQPConfig:
    """How the scales of a quantized checkpoint are trained end to end against its BF16 model.

    The integers of every quantized linear stay fixed; the per-group scales train through the whole model to match the
    teacher's next-token distribution (full-vocabulary KL).

    Args:
        teacher_model: The BF16 model the checkpoint was quantized from (the teacher, and the skeleton of the student
            unless ``student_from_ct``).
        dataset: A .npy of token ids [N, L], one sample per row; ``<file>_len.npy`` gives the real lengths of padded
            rows (each row is then cut to its length) and, for ``loss_positions="response"``, ``<file>_meta.json``
            ([{len, prompt_len, ...}]) where each response starts.
        nsamples: Rows used (the first ones), including the held-out ones.
        val_samples: Rows held out of training (None: dense 16, Qwen4-MoE 30); their KL is measured after every epoch
            and every ``val_every`` updates.
        val_from_rows: Hold out the rows the .npz marks ``heldout`` instead of ``val_samples`` random ones (Qwen4-MoE).
        epochs: Passes over the training rows (None: dense 4, Qwen4-MoE 1). ``max_steps`` stops earlier.
        accum: Rows per optimizer update, split over the ranks under torchrun (None: dense 8, Qwen4-MoE 9).
        lr: The AdamW lr of the scales: a number, or "auto" (the measured lr of each bit width; the default with the log
            scale). ``lr_bits`` ("BITS:LR[,...]") overrides it per bit width.
        mode: "log" trains the log of the scale's magnitude (the sign stays), "abs" the scale itself (lr default 1e-5).
        min_lr_factor: The cosine schedule ends at lr / min_lr_factor.
        clip_grad: Max gradient norm (<= 0: no clipping).
        adam_eps: AdamW eps (None: 1e-8).
        select: The kept scales: "last" (None: the default) or "best" (lowest held-out KL, step 0 included).
        val_every: Also measure the held-out KL every this many steps (0: per epoch only; None: dense 0, Qwen4-MoE 24).
        micro_tokens: Qwen4-MoE and Mistral 5: join the rows of an update end to end into forwards of up to this many
            tokens per rank (0: one row per forward). The loss stays the mean over the rows; a longer row runs alone.
        stash_on_host: Qwen4-MoE and Mistral 5: keep the inputs of the layers, which the backward recomputes from, in
            page-locked host memory instead of on the GPU (layers x tokens x 2 bytes x the residual streams' width per
            rank).
        grad_share: The share of the tokens that the scale gradient of a linear comes from, drawn in every backward in
            proportion to the size of their part in it (``kernels.sample_products``). The forward and the gradients
            that travel between the layers keep all tokens. Not for the routed experts, whose rows are few.
        kl_chunk: Positions per chunk of the full-vocabulary KL.
        teacher: Where the teacher's last hidden states come from: "ram" (computed once, kept on the host; one GPU),
            "online" (the BF16 model on each GPU), "stream" (its layers streamed from page-locked host memory).
        teacher_cache: A directory of a cache of the teacher's states (dense: int8; Qwen4-MoE: bf16 with the PLE n-gram
            rows, required): the rows it lacks are computed first, then the teacher is released; later runs on the
            same rows and model reuse it.
        teacher_chunk_gib: Qwen4-MoE: the rows go through the streamed teacher in chunks whose hidden states fit this
            many GiB per rank (0: all at once).
        cache_batch: Rows per teacher pass while filling the cache.
        cache_only: Fill the cache and stop.
        student_from_ct: Build the student from the checkpoint alone on the meta device (no BF16 copy on the host).
        embed_on_host: Look the student's token embeddings up on the host.
        fused_norm: Run the RMSNorms with Block-AP's fused kernels (block_ap.norm_kernels) in the teacher and the
            student.
        ckpt_layers: Decoder layers (from the first) that recompute their activations in the backward: "all" or a
            number (0: none).
        loss_positions: "all" positions that predict a next token, or only the "response" (from prompt_len - 1)
            (None: dense "all", Qwen4-MoE "response").
        calib_lens / calib_meta: "auto" (next to ``dataset``), "none" (lengths only) or a path.
        seed: Order of the rows.
        max_steps: Stop after this many updates.
        log_every: Print the train KL every this many updates (0: per epoch only; None: dense 100, Qwen4-MoE 10).
        stop_after_step: For checks: stop after this many updates with the full schedule, writing nothing.

    Settings left None take the default of the model's trainer (``resolve_defaults``), as AutoRound's recipes fill
    the settings a user did not give.
    """

    teacher_model: str
    dataset: str
    nsamples: int = 128
    val_samples: int | None = None
    val_from_rows: bool = False
    epochs: int | None = None
    accum: int | None = None
    lr: float | str | None = None
    lr_bits: str | None = None
    mode: str = "log"
    min_lr_factor: float = 20.0
    clip_grad: float = 1.0
    adam_eps: float | None = None
    select: str | None = None
    val_every: int | None = None
    micro_tokens: int = 0
    stash_on_host: bool = False
    grad_share: float = 1.0
    kl_chunk: int = 256
    teacher: str = "ram"
    teacher_cache: str | None = None
    cache_batch: int = 8
    cache_only: bool = False
    teacher_chunk_gib: float = 0.0
    student_from_ct: bool = False
    embed_on_host: bool = False
    fused_norm: bool = True
    ckpt_layers: int | str = "all"
    loss_positions: str | None = None
    calib_lens: str = "auto"
    calib_meta: str = "auto"
    seed: int = 42
    max_steps: int | None = None
    log_every: int | None = None
    stop_after_step: int = 0

    def __post_init__(self):
        if self.teacher not in TEACHERS:
            raise ValueError(f"teacher must be one of {TEACHERS}, got {self.teacher!r}")
        if self.mode not in SCALE_MODES:
            raise ValueError(f"mode must be one of {SCALE_MODES}, got {self.mode!r}")
        if self.loss_positions is not None and self.loss_positions not in LOSS_POSITIONS:
            raise ValueError(f"loss_positions must be one of {LOSS_POSITIONS}, got {self.loss_positions!r}")
        if self.select not in (None, "last", "best"):
            raise ValueError(f"select must be 'last' or 'best', got {self.select!r}")
        if not 0 < self.grad_share <= 1:
            raise ValueError(f"grad_share must be in (0, 1], got {self.grad_share}")
        if isinstance(self.lr, str):
            self.lr = "auto" if self.lr.strip().lower() == "auto" else float(self.lr)
        if self.lr is None and self.mode == "log":
            self.lr = "auto"  # the measured table (e2e_qp.policy); the abs scale keeps its 1e-5
        if self.ckpt_layers != "all":
            self.ckpt_layers = int(self.ckpt_layers)
            if self.ckpt_layers < 0:
                raise ValueError("ckpt_layers must be 'all' or >= 0")


#: each trainer's defaults for the settings left None
TRAINER_DEFAULTS = {
    "dense": {"val_samples": 16, "epochs": 4, "accum": 8, "loss_positions": "all", "val_every": 0, "log_every": 100},
    "qwen4_moe": {
        "val_samples": 30,
        "epochs": 1,
        "accum": 9,
        "loss_positions": "response",
        "val_every": 24,
        "log_every": 10,
    },
    "mistral_large5": {
        "val_samples": 30,
        "epochs": 1,
        "accum": 9,
        "loss_positions": "response",
        "val_every": 24,
        "log_every": 10,
    },
}


def resolve_defaults(config: E2EQPConfig, trainer: str) -> E2EQPConfig:
    """config with its None settings set to the trainer's defaults ("dense" or "qwen4_moe"); given values stay."""
    fill = {k: v for k, v in TRAINER_DEFAULTS[trainer].items() if getattr(config, k) is None}
    return dataclasses.replace(config, **fill) if fill else config
