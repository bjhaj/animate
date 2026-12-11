#!/bin/bash
#SBATCH -J animate-replay
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 0-04:00
#SBATCH -o slurm/logs/%x-%j.out
# Replay a ComfyUI video with our LoRA added on the low-noise branch (same workflow and seed; strength 0 =
# the original). Args go to animate.infer.replay; see `python -m animate.infer.replay --help`.
#   sbatch slurm/replay.sbatch --video <ComfyUI mp4> --lora wan22_debug/wan22_debug.safetensors --name v3
# Results: $ANIMATE_ROOT/outputs/replay/<name>/ (report.md, side_by_side_*.mp4, metrics.json).
# Timing guide: 20 steps at 640x640x81 ~6-8 min per clip; with Lightx2v on ~1-2 min.
set -euo pipefail
source slurm/common.sh
PORT=$(free_port)
export COMFY_USER_DIR="$ANIMATE_ROOT/cache/comfy_user/replay_${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}"  # private DB per job
start_comfy "$PORT" 127.0.0.1 "$ANIMATE_ROOT/comfy_output/replay_${SLURM_JOB_ID:-local}"
trap 'kill $COMFY_PID 2>/dev/null || true' EXIT
activate animate
python -m animate.infer.replay --server "http://127.0.0.1:$PORT" "$@"
