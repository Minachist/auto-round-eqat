# EfficientQAT examples

Scripts for [EfficientQAT on AutoRound](../../docs/efficientqat.md): Block-AP (`auto_round quantize --alg_configs
block_ap`), E2E-QP (`auto_round refine`) and the KL evaluation (`auto_round eval --kld_dataset`).

| File | What it does |
|---|---|
| `make_token_rows.py` | Writes the token-row files the commands read (`.npy` with `_len.npy` and `_meta.json`, or `.npz`) from a JSONL file of conversations or texts. |
| `qwen3_5_dense_w4.sh` | A dense Qwen3.5-architecture model, W4 sym g128: stage 1, stage 2 and the evaluation on three GPUs. |
| `qwen4_moe_w4g64.sh` | Qwen4-35B-A3B (MoE) with a mixed allocation for one 24 GB GPU at serving time. |
| `qwen4_moe_w4g64_layer_config.json` | The allocation of `qwen4_moe_w4g64.sh`: routed experts W4 g64, other linears W6 or W8, some layers BF16. |
| `qwen4_moe_w4g64_ct_finalize.json` | The finishing steps after stage 1 writes the checkpoint (`--ct_finalize`). |
| `mistral5_w3g64_layer_config.json` | Mistral 5 ([commands](../../docs/efficientqat.md#mistral-5)): routed experts W3 g64. |
| `mistral5_w3g64_ct_finalize.json` | Mistral 5: the finishing steps. They add the vision encoder and the MTP head, use the tensor names that vLLM loads, and write the quantization into `params.json`. [How to adapt it to another model](../../docs/efficientqat.md#finishing-a-checkpoint-of-another-model). |

Make the calibration and evaluation rows from different samples. For example, with one file of conversations:

```bash
python make_token_rows.py --tokenizer Qwen/Qwen3.5-4B --input chats.jsonl --seqlen 2048 \
    --nsamples 2048 --output calib-s1.npy
python make_token_rows.py --tokenizer Qwen/Qwen3.5-4B --input chats.jsonl --seqlen 2048 \
    --skip 2048 --nsamples 2048 --output calib-s2.npy
python make_token_rows.py --tokenizer Qwen/Qwen3.5-4B --input chats.jsonl --seqlen 2048 \
    --skip 4096 --nsamples 256 --output eval.npy
MODEL=Qwen/Qwen3.5-4B bash qwen3_5_dense_w4.sh out/qwen3.5-4b-w4
```

The calibration works best with samples like the ones the quantized model will see. For a chat model, use
conversations in its chat template, for example conversations that the BF16 model itself generated.
