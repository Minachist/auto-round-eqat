# EfficientQAT on AutoRound

This fork adds [EfficientQAT](https://arxiv.org/abs/2407.11062) (Chen et al., 2024) to AutoRound. EfficientQAT
quantizes a model in two stages:

1. **Block-AP** (block-wise training of all parameters). Block by block, the full-precision weights of the
   quantized linears, their per-group scales and zero points, and the block's other full-precision weights
   (norms) are trained with AdamW. The loss is the MSE between the quantized block's output and the
   full-precision block's output. Rounding uses a straight-through estimator. This runs as the AutoRound
   algorithm `block_ap`: `auto_round quantize --alg_configs block_ap`.
2. **E2E-QP** (end-to-end training of the quantization parameters). The integers of every quantized linear
   stay fixed. Only the per-group scales are trained, through the whole model. This runs as
   `auto_round refine` on the checkpoint that stage 1 wrote.

`auto_round eval --kld_dataset` measures the result: the full-vocabulary KL divergence of the quantized
checkpoint to the BF16 model, on files of token IDs.

The reference implementation is [OpenGVLab/EfficientQAT](https://github.com/OpenGVLab/EfficientQAT). This
implementation is a new one on top of AutoRound's block pipeline. The main differences:

* Stage 2 trains the scales with the KL divergence to the BF16 model (distillation), not with the
  cross-entropy to the data.
* Stage 1 can parameterize the weight in grid units and the scale by its logarithm (`--bap_param relative`).
  Then the learning rates can be set automatically from the number of optimizer updates of a block.
* Both stages run on several GPUs with `torchrun` (data parallel). MoE blocks can train their routed experts
  with expert parallelism.
* The fake quantization and the RMSNorms of the Qwen3.5 family have fused Triton kernels.
* Stage 1 can do with half to a quarter of the multiply-adds: the loss of a step from a share of the tokens, and a solve
  for the projections that write to the residual stream ([Fewer multiply-adds](#fewer-multiply-adds)).
* The residual stream can be rotated before both stages ([Rotating the residual stream](#rotating-the-residual-stream)).
* The calibration pools (block inputs and reference outputs) can be stored as int8 or in files.

## Requirements

* A CUDA GPU. Triton is needed for the fused kernels; without Triton the torch graphs run.
* Qwen4-MoE models also need `tiktoken`, `flash-linear-attention` and `causal-conv1d` (see the
  [README](../README.md#install)). Mistral 5 needs `tiktoken` and `flash-linear-attention`.
* `compressed-tensors` for `refine` and `eval --kld_dataset`. Stage 1 must write a pack-quantized
  compressed-tensors checkpoint: `--format llm_compressor` with integer weights.
* Stage 1 (`block_ap`) runs on the models that AutoRound tunes block by block. Stage 2 and the KL
  evaluation support these model types:
  * `qwen3_5` (dense Qwen3.5-style models with hybrid linear and full attention);
  * `qwen4_moe` (Qwen4-MoE models such as Qwen4-35B-A3B, under `torchrun`);
  * `mistral_large5` (the text model of Mistral 5, such as NemoChonk-Nano-95B-A7B, under `torchrun` with at
    least two GPUs).

  Other model types stop with `NotImplementedError` before a model is loaded.

## Calibration data

Both stages read token IDs from files. Give the file to `--dataset`:

* `rows.npy`: an integer array `[N, L]`, one sample per row, for example one conversation per row with the
  chat template applied. Pad short rows on the right.
* `rows_len.npy` (optional, next to `rows.npy`): the real length of each row, `[N]`. With this file the
  padding is left out of the loss (the batches carry a `loss_mask`).
* `rows_meta.json` (optional): `[{"len": ..., "prompt_len": ..., "id": ..., "group": ...}, ...]`, one entry
  per row. With prompt lengths, `refine --loss_positions response` and `eval --kld_dataset` use only the
  response positions.
* `rows.npz` (Qwen4-MoE and Mistral 5): `input_ids` `[N, L]`, `lengths` `[N]`, and optionally `prompt_lens`,
  `heldout` (for `refine --val_from_rows`), `ids` and `groups`.

[`examples/EfficientQAT/make_token_rows.py`](../examples/EfficientQAT/make_token_rows.py) writes these files
from a JSONL file of conversations (`{"messages": [...]}`) or texts (`{"text": ...}`).

Use different rows for stage 1, stage 2 and the evaluation.

## Stage 1: Block-AP

```bash
torchrun --nproc_per_node=3 -m auto_round quantize Qwen/Qwen3.5-4B \
    --text_only --alg_configs block_ap --bits 4 --group_size 128 \
    --dataset calib-s1.npy --nsamples 2048 --seqlen 2048 \
    --batch_size 3 --gradient_accumulate_steps 3 \
    --bap_param relative --bap_epochs 3 --bap_val 18 \
    --low_gpu_mem_usage --pool_int8 --disable_torch_compile \
    --tensor_parallel 1 --format llm_compressor --output_dir out/s1
```

* With `torchrun`, give `--tensor_parallel 1`. Otherwise AutoRound reads `WORLD_SIZE` as the number of
  tensor-parallel ranks.
* `--batch_size` is the number of rows per rank in one forward pass. One optimizer update uses
  `batch_size x gradient_accumulate_steps` rows, split over the ranks.
* `--text_only` quantizes a multimodal checkpoint as a language model. The vision tower stays as it is.

The Block-AP options:

| Option | Default | Meaning |
|---|---|---|
| `--bap_epochs` | 2 | Passes over the training rows per block. |
| `--bap_param` | `abs` | `abs`: the weight and the scale themselves, as in the reference implementation. `relative`: the weight in units of its group's initial scale and the logarithm of the scale. |
| `--bap_weight_lr` | `auto` with `relative` | Learning rate of the quantized weights. `auto` is `--bap_auto_lr_constant / sqrt(updates of the block)`. With `abs`: 2e-5 at 2 bits or less, else 1e-5. |
| `--bap_quant_lr` | `auto` with `relative` | Learning rate of the scales. `auto` is a multiple of the weight learning rate, set by the format. With `abs`: 1e-4. |
| `--bap_auto_lr_constant` | 0.084 | The constant of the automatic weight learning rate. |
| `--bap_weight_lr_bits`, `--bap_epochs_bits` | | `BITS:VALUE[,...]`: per bit width, for a mixed `--layer_config`. A block takes the epochs of its lowest-bit linear. |
| `--bap_zero_lr`, `--bap_zero_eps` | | Learning rate and AdamW eps of the zero points alone. |
| `--bap_scale_init` | 1.0 | Start the scale at this factor of the min/max scale (asymmetric only). `search`: start each group at the factor that rounds its weights with the least squared error, instead of letting the training shrink the min/max window step by step. |
| `--bap_adam_eps` | 1e-15 (`relative`), 1e-8 (`abs`) | AdamW eps. The block loss is a mean over many outputs, so the gradients are small. An eps of 1e-8 can damp the updates. |
| `--bap_min_lr_factor` | 20 | The cosine schedules end at lr / this value. |
| `--bap_clip_grad` | 0.3 | Maximum gradient norm (0 or less: no clipping). |
| `--bap_train_fp` | `efficientqat` | Full-precision parameters trained next to the quantized linears: `efficientqat` (every parameter whose name contains "weight"), `norms`, or `none`. |
| `--bap_loss`, `--bap_loss_weights` | `mse` | Block loss: `mse`, `token_rel` (per-token error relative to the reference norm), or `kl_full` (MSE weighted by a C x C matrix from a `.npy` file). |
| `--bap_val`, `--bap_eval_every` | 0, once per epoch | Rows held out of training, and the optimizer steps between held-out evaluations. |
| `--bap_select` | `last` | Keep the last step, or the step with the lowest held-out loss (`best`). |
| `--bap_ema`, `--bap_trust` | 0 | EMA decay of the trained parameters; keep each weight within this many grid steps of its start. |
| `--bap_init_from` | | Start from another pack-quantized compressed-tensors checkpoint of the same model. |
| `--bap_fused_qdq`, `--bap_fused_norm` | on | The fused Triton kernels. |
| `--bap_skip_padding` | on | Leave the padding after the end of a row out of the matrix products of dense blocks. The loss and the gradients stay the same. Needs the row lengths (`<rows>_len.npy`), and a model whose tokens do not see later ones. |
| `--bap_token_share` | 1.0 | Share of the tokens in the loss of a training step. See [Fewer multiply-adds](#fewer-multiply-adds). |
| `--bap_solve_writers` | 0 | Solve the projections that write to the residual stream after the training, from this share of the tokens (0: off). See [Fewer multiply-adds](#fewer-multiply-adds). |
| `--bap_token_probes` | | Weigh the tokens by what their error counts for the final KL. See [Fewer multiply-adds](#fewer-multiply-adds). |
| `--bap_sync_every` | 1 | `torchrun`, dense blocks: optimizer steps between two exchanges. See [Fewer multiply-adds](#fewer-multiply-adds). |
| `--bap_expert_parallel` | `auto` | MoE experts under `torchrun`: each rank trains a share of the experts (`auto`), or every rank trains all of them (`off`). |
| `--bap_train_router` | off | Train the MoE router weights. |
| `--bap_adam_state_dtype` | `fp32` | `bf16` keeps the AdamW moments of the quantized weights in bf16 (stochastic rounding). |

The automatic learning rates were tuned on dense Qwen3.5-architecture models (4B and 27B) with 9 to 18 rows
per update, 224 to 1,350 updates per block, and group size 128. Block-AP writes a warning when a run is outside these values.

## Stage 2: E2E-QP

```bash
torchrun --nproc_per_node=3 -m auto_round refine out/s1 \
    --teacher_model Qwen/Qwen3.5-4B --dataset calib-s2.npy --nsamples 2048 \
    --accum 8 --epochs 5 --max_steps 1020 --output_dir out/s2
```

The input is the directory that stage 1 wrote (or the checkpoint directory in it). The output is a copy of the
checkpoint with the trained scales. `--output_dir` must not exist. The run also writes
`e2e_qp_result.json`: the learning rates and their sources, the steps, and the held-out KL.

| Option | Default | Meaning |
|---|---|---|
| `--nsamples`, `--val_samples` | 128, 16 (Qwen4-MoE, Mistral 5: 30) | Rows used, and rows held out of training. |
| `--epochs`, `--max_steps` | 4 (Qwen4-MoE, Mistral 5: 1) | Passes over the training rows; stop after this many updates. |
| `--accum` | 8 (Qwen4-MoE, Mistral 5: 9) | Rows per optimizer update, split over the ranks. |
| `--lr` | `auto` | Learning rate of the scales. `auto` takes the lr of each bit width from a table. |
| `--lr_bits` | | `BITS:LR[,...]`: the lr of these bit widths. |
| `--mode` | `log` | Train the logarithm of the scale (`log`) or the scale itself (`abs`, lr 1e-5). |
| `--adam_eps`, `--clip_grad`, `--min_lr_factor` | 1e-8, 1.0, 20 | AdamW eps, maximum gradient norm, and the end of the cosine schedule. |
| `--select` | `last` | Keep the last update's scales, or those with the lowest held-out KL (`best`). |
| `--loss_positions` | `all` (Qwen4-MoE, Mistral 5: `response`) | The positions in the KL. `response` needs prompt lengths. |
| `--teacher` | `ram` | Where the teacher's hidden states come from: computed once and kept in host memory (`ram`, one GPU), the BF16 model on each GPU (`online`), or its layers streamed from host memory (`stream`). |
| `--teacher_cache` | | A directory for an int8 cache of the teacher's states. Later runs on the same rows and model use it again. |
| `--student_from_ct`, `--embed_on_host`, `--ckpt_layers` | | Build the student from the checkpoint alone; keep its embeddings in host memory; recompute the activations of the first N layers (`all` by default) in the backward pass. |

The lr table of `--lr auto` (`--mode log`) is W2 2.56e-3, W3 7.52e-4, W4 2.21e-4, W5 6.51e-5 and
W6 1.92e-5 (a factor of 3.40 per bit). The values come from lr sweeps on Qwen3.5 dense models (0.8B to 27B)
with group size 128. Other bit widths need `--lr_bits`.

## Evaluation

```bash
python -m auto_round eval out/s2 --ref_model Qwen/Qwen3.5-4B \
    --kld_dataset val=eval-val.npy test=eval-test.npy --kld_output out/eval-s2.json
```

The reference model runs first and keeps the hidden states that its head reads. Then the quantized checkpoint
replaces it, so the two models are never in memory together. `--kld_cache DIR` keeps the reference states for
later runs. For each dataset the report gives the mean KL per token and per row, quantiles, top-1 agreement and
the NLL of both models. Use `--device_map` to put a large dense model on several GPUs. Qwen4-MoE and Mistral 5
run under `torchrun` and need `--kld_cache`. There, `--kld_micro_tokens N` joins rows into forwards of up to N tokens
per GPU, which is faster on short rows.

## Bit widths per layer

`auto_round allocate` chooses the bit width of every linear of a dense model, at the stored size of a uniform one. It
needs a short uniform run of stage 1 for every width, because the training reduces the error of some linears much more
than that of others (on Qwen3.5-4B to 0.2 to 1.1 times the rounding error). It makes these runs itself:

```bash
torchrun --nproc_per_node=3 -m auto_round allocate Qwen/Qwen3.5-4B --bits 4 --dataset score.npy \
    --output layers.json --runs_dir out/short \
    -- --text_only --group_size 128 --dataset calib-s1.npy --nsamples 8192 --seqlen 2048 \
    --batch_size 3 --gradient_accumulate_steps 3 --bap_param relative --bap_epochs 2 --bap_val 18 \
    --low_gpu_mem_usage --pool_int8 --disable_torch_compile --tensor_parallel 1
```

After the `--` follow the arguments of `quantize` for the full run. The full run is then `quantize` with the same
arguments and `--bits 4 --layer_config layers.json`, and stage 2 follows as usual:

```bash
torchrun --nproc_per_node=3 -m auto_round quantize Qwen/Qwen3.5-4B --alg_configs block_ap --format llm_compressor \
    --text_only --group_size 128 --dataset calib-s1.npy --nsamples 8192 --seqlen 2048 \
    --batch_size 3 --gradient_accumulate_steps 3 --bap_param relative --bap_epochs 2 --bap_val 18 \
    --low_gpu_mem_usage --pool_int8 --disable_torch_compile --tensor_parallel 1 \
    --bits 4 --layer_config layers.json --output_dir out/s1
```

* The runs take the first 512 rows and 2 passes (`--run_nsamples`, `--run_epochs`), whatever the full run takes. They
  are written to `<runs_dir>/w<bits>`. A later call with the same arguments keeps the finished ones.
* `--bits` is the uniform width whose size the result keeps. The widths to choose from are this one and its neighbors,
  or those of `--widths`, such as `--widths 2,3,4,5`.
* Uniform runs that are there already can be given in place of the model, without `--runs_dir`:
  `auto_round allocate out/w3 out/w4 out/w5 --ref_model Qwen/Qwen3.5-4B --bits 4 --dataset score.npy --output layers.json`.
* `--dataset` takes the files of [Calibration data](#calibration-data). Use rows that no training run sees. With prompt
  lengths only the responses count.
* `--moved` (default 0.1) is about the share of the weights that gets another width. The expected gain of a swap is too
  optimistic, so swaps with a small one do as much harm as good. With all of them (0.19 of the weights), the 4B at the
  size of W3 was no better than the uniform one; with half of them (0.10) it was.
* `--scores FILE` keeps the scores. A later run with another `--moved`, or with the size of another of the checkpoints,
  reads them and takes seconds.
* Linears that vLLM fuses (query, key and value; gate and up; `in_proj_qkv` and `in_proj_z`; `in_proj_a` and
  `in_proj_b`) get the same width.
* Under `torchrun` the ranks share the rows. The model has to fit on each GPU with the activations of one row.
* Mixtures of experts are not supported.

Mean KL per token of `auto_round eval` after stage 2, on 64 / 192 chats that are not in the calibration data. Group size
128, 8192 rows and 2 passes in stage 1, 28672 rows in stage 2, one run each:

| Model and size | Uniform | Chosen widths | Short runs |
| --- | --- | --- | --- |
| 0.8B, W4 | 0.01093 / 0.01182 | 0.01019 / 0.01114 | 512 rows, 2 passes |
| 4B, W4 | 0.01010 / 0.00978 | 0.00969 / 0.00947 | 8192 rows, 2 passes |
| 4B, W3 | 0.03342 / 0.03196 | 0.03259 / 0.03134 | 8192 rows, 2 passes |

Two runs of the same settings differ by 0.3 to 0.8%. The 4B rows took the widths from full-length uniform runs. From runs
with 512 rows the expected damage at the size of W4 is about the same (0.92 of the uniform one, against 0.91). At the size
of W3 it is a little higher (0.90 against 0.89), and `--run_nsamples 2048` is the safer choice there.

The mean hides one loss: on names in the reasoning about Japanese questions, the KL of the 4B was 9 to 10% higher than
with uniform widths.

## Rotating the residual stream

`auto_round rotate` changes the coordinates of the residual stream of a BF16 model once, before both stages, and folds the
rotation into the weights ([OptRot](https://arxiv.org/abs/2512.24124)). The output is a BF16 model with the same outputs, whose
weights lose less when they are rounded. Dense Qwen3.5-architecture models only (`qwen3_5`).

```bash
python -m auto_round rotate Qwen3.5-9B --dataset calib-s1.npy --output_dir out/rotated
torchrun --nproc_per_node=3 -m auto_round quantize out/rotated --alg_configs block_ap ... --output_dir out/s1
torchrun --nproc_per_node=3 -m auto_round refine out/s1 --teacher_model out/rotated ... --output_dir out/s2
python -m auto_round eval out/s2 --ref_model Qwen3.5-9B --kld_dataset ...
```

* The rotated model is the model of `quantize` and the teacher of `refine`. `refine` stops when the teacher and the checkpoint
  have different coordinates (`residual_rotation` in their `config.json`). Token probes are measured on the rotated model.
  `eval` compares with the original one.
* The matrix is learned from the weights alone. The calibration rows only show which coordinates hold the most energy: 16
  rows of at least 512 tokens.
* The strongest coordinate stays out of the rotation, with its own gains in the RMSNorms. In Qwen3.5-9B one coordinate holds 55%
  of the energy that the layers read. Rotated with the others, it made the training of Block-AP fail (a KL of 0.70 / 0.57).
* `--keep N` leaves out the N strongest coordinates (default: 1). `--keep auto` chooses N for `--bits`, `--asym` and
  `--group_size` by the error of 8 layers with rounded weights, without training, and says when no gain is to be expected.
  It takes about a minute for the 9B. On the 2B, 8 coordinates gave the same KL after training as 1.
* The head gets the gains of the final norm, so a model that ties it to the embedding (0.8B, 2B and 4B) gets a head of its own. That
  adds 0.5, 1.0 and 1.3 GB in BF16. For the 9B and the 27B nothing is added.
* The MTP layer rotates too. This is an approximation, because it shares the head with the model but has a final norm of its own.
  The model checks every draft, so its output does not depend on it. The 9B in W4 ran in vLLM without changes, and 70.1% of the
  drafted tokens were accepted, against 71.5% without the rotation (12 prompts, 3 draft tokens, temperature 0).
* The learning holds the weights of the quantized linears on the GPU in BF16 (15 GB for the 9B). `--low_gpu_mem_usage` sends them
  there one by one in every step, which took 10 minutes for the 9B on an RTX 3090.

Measured with group size 128, one run each. The KL is the one of `auto_round eval` on 64 / 192 chats that are not in the
calibration data.

| Model | Runs | KL, original | KL, rotated | Ratio |
| --- | --- | --- | --- | --- |
| 9B W4 | stage 1 (4096 rows, 2 passes) and stage 2 (8176 rows) | 0.00958 / 0.00895 | 0.00796 / 0.00733 | 0.83 / 0.82 |
| 0.8B W4 | stage 1 (8192 rows, 2 passes) and stage 2 (28672 rows) | 0.01093 / 0.01182 | 0.00946 / 0.01024 | 0.87 / 0.87 |
| 2B W4 | stage 1 (512 rows, 2 passes) | 0.0216 / 0.0206 | 0.0176 / 0.0169 | 0.82 / 0.82 |
| 2B W3 | stage 1 (512 rows, 2 passes) | 0.0847 / 0.0807 | 0.0705 / 0.0665 | 0.83 / 0.82 |
| 2B W2 asymmetric | stage 1 (512 rows, 2 passes) | 0.457 / 0.436 | 0.410 / 0.388 | 0.90 / 0.89 |
| 0.8B W3 | stage 1 (512 rows, 2 passes) | 0.0689 / 0.0692 | 0.0637 / 0.0637 | 0.92 / 0.92 |
| 0.8B W2 asymmetric | stage 1 (512 rows, 2 passes) | 0.365 / 0.346 | 0.368 / 0.357 | 1.01 / 1.03 |

A second run of the 0.8B differs by 0.6 to 0.8%.

## Speed and interrupted runs of stage 1

* `--bap_micro_tokens N` joins the rows of a step along the tokens, up to N tokens per forward pass. The loss is
  still the mean over the rows. It applies to MoE blocks under torchrun whose decoder layer supports it
  (`supports_row_lengths`; at present Mistral 5 and Qwen4-MoE).
* `--bap_tuned_blocks DIR` takes over the finished blocks of an interrupted run of the same settings. `DIR` holds
  the shards that run wrote. A block with all its tensors there is read back and not trained. Symmetric
  quantization only.

## Fewer multiply-adds

These options of stage 1 change the result, so all of them are off by default.

Block-AP multiplies every weight with every token of the calibration rows twice to carry the BF16 and the quantized
inputs from block to block, and three times per training pass (the forward, the gradient of the inputs and the
gradient of the weights). With 2048 rows and 3 passes that makes 11 products per token, and most of them teach the
block little.

* `--bap_token_share S` takes the loss of a step from a share `S` of the tokens. They are drawn anew every step and
  spread evenly along the rows. Only the linears that later tokens look back on (query, key and value of a linear
  attention, key and value of an attention) still run on all tokens. The MLP, the gates and the output projections run
  on the drawn ones, forward and backward. Which linears are which is found out per block, by following the gradient of
  one token's output. Dense blocks only: an expert of a MoE sees few tokens as it is. On Qwen4-35B-A3B a quarter of the
  tokens raised the KL by 5% and saved 3% of the time.
* `--bap_solve_writers S` ends a block's training with a solve. The output projection of the attention and the down
  projection of the MLP add to the residual stream, so the squared error of the block is a quadratic form of their
  weights. One forward pass over the training rows gives its coefficients, summed over a share `S` of the tokens, and
  coordinate descent then moves the integers and the scales to its minimum, starting from the trained ones. Dense
  blocks only.
* `--bap_train_fp none` leaves the norms as they are. Nothing in front of a block's first linears trains then, and the
  gradient of their inputs is not computed.
* `--bap_token_probes FILE` weighs the tokens by what their error counts for the final KL, and draws them in proportion.
  This is very uneven: on Qwen3.5-0.8B a fifth of the tokens hold 70 to 80% of it. Every row keeps its part in the loss,
  so the weights move the error within a row only. Measuring what a token counts takes a backward pass through the model
  for every row, but a linear function of a block's output predicts it. This command measures 64 rows and fits one such
  function per block:

  ```bash
  python -m auto_round.algorithms.quantization.block_ap.sensitivity Qwen/Qwen3.5-4B \
      --dataset calib-s1.npy --nsamples 64 --output probes.npz
  ```

  The model has to fit on the devices of `--device_map`, together with the activations of one layer.

* `--bap_sync_every N` is for `torchrun`. Once the products are fewer, the exchange of the weight gradients in every step
  takes most of the time. With this option every rank takes `N` optimizer steps on its own rows, and then the ranks
  average their weights. Dense blocks only; blocks with expert parallelism exchange every step.

The options together, for a dense model on three GPUs (with the arguments of [Stage 1](#stage-1-block-ap)):

```bash
    --bap_token_share 0.25 --bap_solve_writers 0.25 --bap_train_fp none \
    --bap_token_probes probes.npz --bap_sync_every 8
```

Measured on Qwen3.5 with group size 128, after stage 1, one run each. The KL is the one of `auto_round eval` on 64 / 192
chats that are not in the calibration data. The usual training takes 2048 rows and 3 passes, and so do the options unless
the line says otherwise. All runs use `--bap_scale_init search`, and both runs of a line the same learning-rate constant
(0.12 for 0.8B, 0.106 for 4B).

| Model | Rows | Multiply-adds | KL, usual training | KL, these options | Time |
| --- | --- | --- | --- | --- | --- |
| 4B W3, three RTX 3090 | 2048 | 0.50 | 0.0503 / 0.0462 | 0.0478 / 0.0442 | 1557 s -> 1119 s |
| 4B W3, 2 passes | 2048 | 0.42 | 0.0503 / 0.0462 | 0.0495 / 0.0460 | 1557 s -> 935 s |
| 0.8B W3, one RTX 3090 | 1024 | 0.27 | 0.0553 / 0.0568 | 0.0538 / 0.0546 | 910 s -> 473 s |
| 0.8B W4 | 1024 | 0.27 | 0.0158 / 0.0166 | 0.0151 / 0.0156 | |
| 0.8B W2 asymmetric | 2048 | 0.53 | 0.2408 / 0.2435 | 0.2208 / 0.2226 | |

* A second run of the 4B with 3 passes gave 0.0474 / 0.0443. After stage 2 it was 0.0407 / 0.0384, against 0.0424 /
  0.0393 from the usual stage 1.
* The token probes are measured once per model, which is not counted above: 125 s for the 4B on one GPU. Without them the
  KL of the 4B is about that of the usual training (0.0503 / 0.0468).
* Fewer rows are not always enough. On the 4B, 1024 rows with the same number of updates gave a 4 to 7% higher KL
  (measured with the first 8 blocks quantized), and the 0.8B in W2 with 1024 rows did a little worse than the usual
  training (0.2483 / 0.2472).
* On the 0.8B a step takes almost as long with a quarter of the tokens as with all of them: with matrices that small, the
  attention, the fake quantization and AdamW take most of it. The time is saved by the smaller number of rows.

## Speed of stage 2 on Qwen4-MoE and Mistral 5

* `refine --micro_tokens N` joins the rows of an update into forward passes of up to N tokens per rank, and gives
  the ranks about the same number of tokens. The loss is still the mean over the rows. A longer row runs alone.
  With `--teacher_cache`, the same option joins the rows of the reference model while the cache is filled.

## Memory

AutoRound does not choose the memory placement. Set it with these options. A run that does not fit stops
with an out-of-memory error.

* Stage 1: `--low_gpu_mem_usage` keeps the block inputs in host memory. `--pool_int8` stores the
  calibration pools as int8 with one bf16 scale per 32 values (about half the host memory; the values change
  by about 1%). `--pool_dir DIR` keeps the pools in files in `DIR` instead of host memory. This writes the
  pools for every block, so use it only when host memory is too small. `--pool_ram_gb N` keeps the first
  N GiB of the pools of each process in host memory and the rest in the files. `AR_DISK_STREAM_MODEL=1` reads
  the blocks from the checkpoint one at a time.
* Stage 2: `--teacher`, `--teacher_cache`, `--student_from_ct`, `--embed_on_host` and `--ckpt_layers`.
  For Qwen4-MoE and Mistral 5, `--stash_on_host` keeps the inputs of the layers, which the backward recomputes from,
  in page-locked host memory (5.6 GiB per rank for 40 layers, 8192 tokens and a width of 9216).

## Environment variables

| Variable | Meaning |
|---|---|
| `AR_POOL_COMPRESS=int8`, `AR_POOL_DIR`, `AR_POOL_RAM_GB`, `AR_POOL_GROUP` | The same as `--pool_int8`, `--pool_dir` and `--pool_ram_gb`; `AR_POOL_GROUP` sets the values per scale of the int8 pools (8, 16, 32, 64 or 128). |
| `AR_FAST_COLLECT=0` | Disable the pipelined collection of block outputs. |
| `AR_COLLECT_BATCH` | Rows per forward pass of the collection (default: `--batch_size`). |
| `AR_BAP_DDP_MICRO` | Block-AP's data parallel: the most rows of a rank's share of a step that go through one forward and backward pass (default: the whole share). |
| `AR_BAP_COMM_DTYPE` | `fp32` (default) or `bf16` for Block-AP's gradient all-reduce. |
| `AR_DDP_DISABLE=1` | Run single-process under `torchrun`. |
| `AR_DDP_OMP_THREADS` | Intra-op threads per rank (`0` keeps the launcher's value). |
| `AR_QWEN4_NGRAM_TABLE` | Qwen4-MoE: a directory with a flat copy of the PLE n-gram table. The rows are read from it as needed. Write it with `python -m auto_round.modeling.qwen4_moe_ngram build <model> <dir>`. Stage 1 keeps the rows of its calibration samples in a temporary file there (4 KB per token), so put it on a fast drive with room for that. |
| `AR_IMMEDIATE_PACK_OUTSIDE=1` | Keep immediate packing when every quantized layer outside the blocks comes before the first block (for example Qwen4-MoE's hyper-connection layers). |
| `USE_HUB_KERNELS=0` | (transformers) Use the layers of transformers instead of kernels from the Hub. Stage 2 loads its models with `use_kernels=False` in all cases. |

## Multi-GPU runs

Start both stages with `torchrun --nproc_per_node=<GPUs>`. Each rank holds a share of the calibration rows,
and rank 0 writes the checkpoint. With MoE expert parallelism (Block-AP on MoE blocks, and `refine` on
Qwen4-MoE and Mistral 5), the rows of a step and `--bap_val` must be multiples of the number of ranks. `AR_RESUME_DIR` is
not supported with data parallel.

NCCL can sum the gradients in a different order from one run to the next, so two runs on several GPUs are not
bit-identical. Compare results with the run-to-run spread, not bit for bit.

## Qwen4-MoE

[`examples/EfficientQAT/qwen4_moe_w4g64.sh`](../examples/EfficientQAT/qwen4_moe_w4g64.sh) is a full run for
Qwen4-35B-A3B on three 24 GB GPUs:

* `AR_DISK_STREAM_MODEL=1` and `AR_QWEN4_NGRAM_TABLE` keep the host memory down.
* `--layer_config` sets a mixed allocation: routed experts W4 g64, other linears W6 or W8, and some layers
  BF16. A user's `--layer_config` entry takes precedence over the layers that the architecture leaves in full
  precision by default.
* `--ct_finalize` finishes the checkpoint after it is written: RTN of `lm_head`, the PLE n-gram shards and
  the MTP weights copied from the original model, and the tokenizer files.
* `refine` reads a `.npz` and keeps the held-out rows that it marks (`--val_from_rows`).

## Finishing a checkpoint of another model

AutoRound writes the modules that it loads. A model can have other parts (a vision or audio tower, an MTP head), other
tensor names in the serving engine, or a config file of its own. The JSON file of `--ct_finalize` describes them, so a
new model usually needs a new JSON file and no new code. Start from a file in `examples/EfficientQAT/`:

| Step | Use |
|---|---|
| `splice` | Bring a part from the original model, by name prefix. `drop` leaves tensors out, and `quantize` gives a bit width and a group size for each name pattern. |
| `check_source` | Stop if a tensor of the original is not in the output. Declare the tensors that the output has under other names (`exported`) and the ones that you leave out (`dropped`). |
| `rename` | Give the tensors the names that the engine loads. |
| `engine_config` | Write the quantization into a file other than `config.json`. `modules` gives the engine's module names where they differ from the tensor names. |

`mistral5_w3g64_ct_finalize.json` uses all four:

```json
"splice": {
  "vision": ["vision_encoder.", "patch_merger."],
  "mtp": {
    "prefixes": ["mtp_"],
    "drop": ["\\.qscale_weight$"],
    "quantize": {"\\.experts\\.\\d+\\.": {"bits": 4, "group_size": 32, "full_range": true}}
  }
}
```

`check_source` does not compare the tensors that you declare as `exported`. Keep those patterns narrow. Code is still
necessary for a model class that transformers does not have, for stage 2 of a new MoE architecture, and for an original
in a weight format other than floating point, FP8 or MXFP4 (add a reader to `_SOURCE_FORMATS` in `finalize.py`). The
module docstring of `auto_round/export/formats/compressed_tensors/finalize.py` lists all the steps.

## Mistral 5

Only the text model is trained. `--ct_finalize` adds the vision encoder (BF16) and the MTP head (RTN), and it writes
the quantization into `params.json`, the file that vLLM reads with `--config-format mistral`. `refine` keeps all of them.

Mistral publishes the model in its own format (`params.json`, `consolidated-*.safetensors`). AutoRound also needs a
`config.json` in that directory. Write it once:

```python
from auto_round.modeling.mistral_large5 import MistralLarge5Config

MistralLarge5Config.from_mistral_params("NemoChonk/params.json").save_pretrained("NemoChonk")
```

The published routed experts are in MXFP4. They are converted to BF16 when they are read, and that is the reference
for both stages and for the evaluation. Routed experts W3 g64, other linears W8 g128, on three 24 GB GPUs:

```bash
AR_DISK_STREAM_MODEL=1 AR_BAP_DDP_MICRO=1 AR_IMMEDIATE_PACK_OUTSIDE=1 USE_HUB_KERNELS=0 \
torchrun --nproc_per_node=3 -m auto_round quantize NemoChonk \
    --alg_configs block_ap --scheme W8A16 --group_size 128 \
    --layer_config "$(cat examples/EfficientQAT/mistral5_w3g64_layer_config.json)" \
    --dataset calib-s1.npz --nsamples 2592 --seqlen 4096 --batch_size 1 --gradient_accumulate_steps 9 \
    --bap_epochs 3 --bap_param relative --bap_adam_state_dtype bf16 --low_gpu_mem_usage --pool_int8 \
    --disable_torch_compile --tensor_parallel 1 --format llm_compressor --max_shard_size 1GB \
    --ct_finalize examples/EfficientQAT/mistral5_w3g64_ct_finalize.json --output_dir out/s1
```

Keep the `rename` step of that `--ct_finalize` file. It gives the routed experts and the convolutions the names that
vLLM loads (`w1` and `w2` in place of `up_proj` and `down_proj`). vLLM can skip tensors with other names without an
error, and then the output of the model is wrong. `refine` and `eval --kld_dataset` read both spellings, and `refine`
keeps the names of its input. To finish a checkpoint that was written without these steps:

```bash
python -m auto_round.export.formats.compressed_tensors.finalize --src old --out new --source NemoChonk \
    --config examples/EfficientQAT/mistral5_w3g64_ct_finalize.json
```

The file also quantizes `embed_tokens` and `lm_head`. The vLLM build must support that for this model.

## Citation

```bibtex
@article{chen2024efficientqat,
  title   = {EfficientQAT: Efficient Quantization-Aware Training for Large Language Models},
  author  = {Chen, Mengzhao and Shao, Wenqi and Xu, Peng and Wang, Jiahao and Gao, Peng and Zhang, Kaipeng and Luo, Ping},
  journal = {arXiv preprint arXiv:2407.11062},
  year    = {2024}
}
```
