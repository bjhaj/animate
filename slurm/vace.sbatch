#!/bin/bash
#SBATCH -J animate-vace
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 0-02:00
#SBATCH -o slurm/logs/%x-%j.out
# VACE joins (Wan 2.2 Fun VACE); see src/animate/infer/vace_join.py. Needs slurm/download_vace.sh first.
#   sbatch slurm/vace.sbatch --spec configs/vace/join_test.yaml
# Results: $ANIMATE_ROOT/outputs/vace/<name>/ (compare_joinNN.mp4, transitions/, metrics.json, take.mp4).
# Timing (20 steps, A100): ~1-1.5 min per 25-49-frame job + ComfyUI start-up.
set -euo pipefail
source slurm/common.sh
PORT=$(free_port)
export COMFY_USER_DIR="$ANIMATE_ROOT/cache/comfy_user/vace_${SLURM_JOB_ID:-local}"
start_comfy "$PORT" 127.0.0.1 "$ANIMATE_ROOT/comfy_output/vace_${SLURM_JOB_ID:-local}"
trap 'kill $COMFY_PID 2>/dev/null || true' EXIT
activate animate
python -m animate.infer.vace_join --server "http://127.0.0.1:$PORT" "$@"
