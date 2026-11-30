#!/bin/bash
#SBATCH -J animate-ab
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 0-03:00
#SBATCH -o slurm/logs/%x-%j.out
# A/B test a LoRA on one drawing + prompt (same seed, LoRA strength 0 vs 1, ...). Args go to
# animate.infer.ab_test; see `python -m animate.infer.ab_test --help`.
#   sbatch slurm/ab_test.sbatch --image <drawing> --prompt-file <prompt.txt> \
#       --lora wan22_debug/wan22_debug.safetensors --modes explore,final --name walk_test
# Results: $ANIMATE_ROOT/outputs/ab/<name>/ (report.md, side_by_side_*.mp4, metrics.json).
# Timing guide: explore ~1-2 min per clip, final ~6-8 min per clip (81 frames).
set -euo pipefail
source slurm/common.sh
PORT=$(free_port)
export COMFY_USER_DIR="$ANIMATE_ROOT/cache/comfy_user/ab_${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}"  # private DB per job
start_comfy "$PORT" 127.0.0.1 "$ANIMATE_ROOT/comfy_output/ab_${SLURM_JOB_ID:-local}"
trap 'kill $COMFY_PID 2>/dev/null || true' EXIT
activate animate
python -m animate.infer.ab_test --server "http://127.0.0.1:$PORT" "$@"
