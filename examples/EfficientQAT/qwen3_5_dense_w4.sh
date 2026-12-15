#!/usr/bin/env bash
# EfficientQAT on a dense Qwen3.5-architecture model: W4 sym g128, both stages, then the KL evaluation.
#
#   bash qwen3_5_dense_w4.sh <output dir>
#
# Environment (defaults in brackets):
#   MODEL       the BF16 model [Qwen/Qwen3.5-4B]
#   S1_ROWS     stage 1 token rows (.npy, see make_token_rows.py) [calib-s1.npy]
#   S2_ROWS     stage 2 token rows, not seen by stage 1 [calib-s2.npy]
#   EVAL_ROWS   evaluation rows, seen by neither stage [eval.npy]
#   GPUS        the GPUs, comma-separated [0,1,2]; the evaluation uses the first
#   CACHE       a directory for the teacher and reference caches [<output dir>/cache]
#
# Stage 1: 2048 rows (18 held out), 9 rows per update (3 per GPU), 3 epochs = 675 updates per block, automatic
# learning rates, int8 calibration pools. Stage 2: 2048 other rows, 8 per update, 1020 updates, lr 1.5e-4, the last
# step kept. The host memory is roughly 30 GB plus 15 MB per stage-1 row with --pool_int8; drop --pool_int8 for
# exact bf16 pools if the host has room.
set -euo pipefail
OUT=${1:?usage: qwen3_5_dense_w4.sh <output dir>}
MODEL=${MODEL:-Qwen/Qwen3.5-4B}
S1_ROWS=${S1_ROWS:-calib-s1.npy}
S2_ROWS=${S2_ROWS:-calib-s2.npy}
EVAL_ROWS=${EVAL_ROWS:-eval.npy}
GPUS=${GPUS:-0,1,2}
CACHE=${CACHE:-$OUT/cache}
NGPU=$(awk -F, '{print NF}' <<< "$GPUS")
[ -e "$OUT/s1" ] || [ -e "$OUT/s2" ] && { echo "$OUT already has s1 or s2" >&2; exit 2; }
mkdir -p "$OUT/logs"
# USE_HUB_KERNELS=0: the layers of transformers, not kernels downloaded from the Hub at run time.
# If NCCL is slow between your GPUs, NCCL_P2P_LEVEL=SYS can help.
export USE_HUB_KERNELS=0 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
run() {
    CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node="$NGPU" --master_port=$((29500 + RANDOM % 400)) \
        -m auto_round "$@"
}

echo "stage 1 (Block-AP)"
run quantize "$MODEL" --text_only --alg_configs block_ap --bits 4 --group_size 128 \
    --dataset "$S1_ROWS" --nsamples 2048 --seqlen 2048 --batch_size 3 --gradient_accumulate_steps 3 \
    --bap_param relative --bap_epochs 3 --bap_select last --bap_val 18 --bap_eval_every 45 \
    --low_gpu_mem_usage --pool_int8 --disable_torch_compile --tensor_parallel 1 \
    --format llm_compressor --output_dir "$OUT/s1" > "$OUT/logs/s1.log" 2>&1

echo "stage 2 (E2E-QP)"
run refine "$OUT/s1" --teacher_model "$MODEL" --dataset "$S2_ROWS" --nsamples 2048 --accum 8 \
    --epochs 5 --max_steps 1020 --lr 1.5e-4 --select last --teacher online --teacher_cache "$CACHE/teacher" \
    --ckpt_layers 0 --output_dir "$OUT/s2" > "$OUT/logs/s2.log" 2>&1

for s in s1 s2; do
    echo "evaluation of $s"
    CUDA_VISIBLE_DEVICES=${GPUS%%,*} python -m auto_round eval "$OUT/$s" --ref_model "$MODEL" \
        --kld_dataset eval="$EVAL_ROWS" --kld_cache "$CACHE/reference" --kld_output "$OUT/eval-$s.json" \
        > "$OUT/logs/eval-$s.log" 2>&1
    grep -E '^(dataset|eval) ' "$OUT/logs/eval-$s.log" || true
done
