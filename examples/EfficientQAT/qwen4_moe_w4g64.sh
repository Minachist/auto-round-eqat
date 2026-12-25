#!/usr/bin/env bash
# EfficientQAT on Qwen4-35B-A3B (`qwen4_moe`) for one 24 GB GPU at serving time: routed experts W4 sym g64, the
# other linears W6 or W8, embeddings BF16, lm_head W8 g128 (qwen4_moe_w4g64_layer_config.json). Both stages run on
# three 24 GB GPUs with torchrun; the evaluation too.
#
#   bash qwen4_moe_w4g64.sh <output dir>
#
# Environment (defaults in brackets):
#   MODEL        the published BF16 checkpoint of Qwen4-35B-A3B (a local directory, model_type qwen4_moe) [required]
#   S1_ROWS      stage 1 rows, .npz (make_token_rows.py --npz) [calib-s1.npz]
#   S2_ROWS      stage 2 rows with held-out rows marked (make_token_rows.py --npz --heldout 192) [calib-s2.npz]
#   EVAL_ROWS    evaluation rows (.npz) [eval.npz]
#   NGRAM_TABLE  where the flat copy of the PLE n-gram table goes (about 40 GB, and 20 GB more while stage 1 runs; a
#                fast drive) [<output dir>/ngram]
#   CACHE        the teacher and reference caches [<output dir>/cache]
#   POOL_DIR     set it to keep the calibration pools in files there instead of host memory
#   GPUS         [0,1,2]
#
# Stage 1: 3501 rows, 9 per update (3 per GPU), 3 epochs = 1167 updates per block, the blocks streamed from the
# checkpoint (AR_DISK_STREAM_MODEL=1), int8 pools, then --ct_finalize (qwen4_moe_w4g64_ct_finalize.json: RTN of
# lm_head, the n-gram shards and the MTP weights copied from MODEL, the tokenizer files). The learning rates are the
# automatic ones, written out. Stage 2: 4104 rows plus 192 held out, 9 per update, 2 epochs = 912 updates. Rows are
# joined into forwards of up to 8192 tokens per GPU (--bap_micro_tokens, --micro_tokens, --kld_micro_tokens) and stage 1
# sums its gradients over the GPUs in bf16 (AR_BAP_COMM_DTYPE): both only for speed.
set -euo pipefail
OUT=${1:?usage: qwen4_moe_w4g64.sh <output dir>}
MODEL=${MODEL:?set MODEL to the BF16 checkpoint directory}
HERE=$(cd "$(dirname "$0")" && pwd)
S1_ROWS=${S1_ROWS:-calib-s1.npz}
S2_ROWS=${S2_ROWS:-calib-s2.npz}
EVAL_ROWS=${EVAL_ROWS:-eval.npz}
NGRAM_TABLE=${NGRAM_TABLE:-$OUT/ngram}
CACHE=${CACHE:-$OUT/cache}
GPUS=${GPUS:-0,1,2}
NGPU=$(awk -F, '{print NF}' <<< "$GPUS")
[ -e "$OUT/s1" ] || [ -e "$OUT/s2" ] && { echo "$OUT already has s1 or s2" >&2; exit 2; }
mkdir -p "$OUT/logs"
export USE_HUB_KERNELS=0 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export AR_QWEN4_NGRAM_TABLE=$NGRAM_TABLE
run() {
    CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node="$NGPU" --master_port=$((29500 + RANDOM % 400)) \
        -m auto_round "$@"
}

if [ ! -e "$NGRAM_TABLE/ngram_table.bf16.bin" ]; then
    echo "writing the flat n-gram table to $NGRAM_TABLE"
    python -m auto_round.modeling.qwen4_moe_ngram build "$MODEL" "$NGRAM_TABLE"
fi

echo "stage 1 (Block-AP)"
AR_DISK_STREAM_MODEL=1 AR_BAP_DDP_MICRO=1 AR_IMMEDIATE_PACK_OUTSIDE=1 AR_BAP_COMM_DTYPE=bf16 run quantize "$MODEL" \
    --text_only --alg_configs block_ap --scheme W8A16 --group_size 128 \
    --layer_config "$(cat "$HERE/qwen4_moe_w4g64_layer_config.json")" \
    --dataset "$S1_ROWS" --nsamples 3501 --seqlen 4096 --batch_size 1 --gradient_accumulate_steps 9 \
    --bap_epochs 3 --bap_param relative --bap_weight_lr 0.0024589 --bap_quant_lr 0.0036884 --bap_adam_eps 1e-15 \
    --bap_select last --no-bap_train_router --bap_micro_tokens 8192 --low_gpu_mem_usage --pool_int8 ${POOL_DIR:+--pool_dir "$POOL_DIR"} \
    --disable_torch_compile --tensor_parallel 1 --format llm_compressor --max_shard_size 1GB \
    --ct_finalize "$HERE/qwen4_moe_w4g64_ct_finalize.json" --output_dir "$OUT/s1" > "$OUT/logs/s1.log" 2>&1
S1=$(dirname "$(ls -d "$OUT"/s1/*/config.json | head -1)")

echo "stage 2 (E2E-QP) from $S1"
run refine "$S1" --teacher_model "$MODEL" --dataset "$S2_ROWS" --nsamples 4296 --val_from_rows \
    --teacher_cache "$CACHE/teacher" --micro_tokens 8192 --epochs 2 --val_every 228 --select last \
    --lr_bits 5:6e-5,4:1e-4,6:3e-5,8:1e-5 --output_dir "$OUT/s2" > "$OUT/logs/s2.log" 2>&1

for s in s1 s2; do
    ckpt=$OUT/s2
    [ "$s" = s1 ] && ckpt=$S1
    echo "evaluation of $s"
    run eval "$ckpt" --ref_model "$MODEL" --kld_dataset eval="$EVAL_ROWS" --kld_cache "$CACHE/reference" --kld_micro_tokens 8192 \
        --kld_output "$OUT/eval-$s.json" > "$OUT/logs/eval-$s.log" 2>&1
    grep -E '^(dataset|eval) ' "$OUT/logs/eval-$s.log" || true
done
