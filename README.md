# AutoRound with EfficientQAT

This repository is a fork of [AutoRound](https://github.com/intel/auto-round). It adds
[EfficientQAT](https://arxiv.org/abs/2407.11062) (Block-AP and E2E-QP) to AutoRound's block pipeline. The fork
is based on AutoRound `main` at commit
[`ab20e956`](https://github.com/intel/auto-round/commit/ab20e956498ada08e9026f9633571f186903aeaf) (2026-12-15).

The fork adds:

* `auto_round quantize --alg_configs block_ap`: stage 1 (Block-AP).
* `auto_round refine`: stage 2 (E2E-QP). It trains the scales of the quantized checkpoint with the KL
  divergence to the BF16 model.
* `auto_round allocate`: the bit width of every linear of a dense model, chosen from short uniform runs of
  Block-AP that it makes itself, at the size of a uniform width.
* `auto_round rotate`: a BF16 model with its residual stream in other coordinates, in which rounding costs less, for both
  stages (dense Qwen3.5-style models).
* `auto_round eval --kld_dataset`: the KL divergence of a quantized checkpoint to the BF16 model.
* Multi-GPU runs with `torchrun` (data parallel), loss masks for padded calibration rows, and calibration pools
  in int8 or in files.
* `--ct_finalize`: finishing steps for compressed-tensors exports.

Stage 2 and the KL evaluation support `qwen3_5` (dense Qwen3.5-style models), `qwen4_moe` (Qwen4-MoE models such as Qwen4-35B-A3B) and `mistral_large5` (the text model of Mistral 5, such as NemoChonk-Nano-95B-A7B).

## Install

Python 3.11 or later and a CUDA GPU. From the repository root:

```bash
pip install -e .
pip install compressed-tensors
```

For Qwen4-MoE models (`qwen4_moe`, for example Qwen4-35B-A3B), also install these packages:

```bash
pip install tiktoken flash-linear-attention causal-conv1d
```

* `tiktoken`: the tokenizer of the model needs it. Without it, the tokenizer does not load and the run stops.
* `flash-linear-attention` and `causal-conv1d`: the kernels of the linear attention layers. Without them,
  transformers uses a slow PyTorch path.
* PyPI has no wheel of `causal-conv1d` for every PyTorch and CUDA version. If pip builds it, the CUDA
  toolkit (`nvcc`) must be installed. The build can take more than 10 minutes.

Give the model as it is published: its model type must be `qwen4_moe`.

Mistral 5 (`mistral_large5`) needs `tiktoken` and `flash-linear-attention`. Read
[its section](docs/efficientqat.md#mistral-5) first: the published directory has no `config.json`.

## Usage

Read [docs/efficientqat.md](docs/efficientqat.md). The scripts in [examples/EfficientQAT](examples/EfficientQAT)
run both stages and the evaluation.

For the other features of AutoRound, read the [AutoRound README](https://github.com/intel/auto-round#readme).

## License

Apache License 2.0, the same as AutoRound. See [LICENSE](LICENSE).

This fork is not an Intel project. Report problems with this fork here, not to AutoRound.
