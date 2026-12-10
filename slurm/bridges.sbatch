#!/bin/bash
#SBATCH -J animate-bridges
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 0-01:00
#SBATCH -o slurm/logs/%x-%j.out
# Wan in-betweens at every join of a planned take; see src/animate/infer/bridges.py.
#   sbatch slurm/bridges.sbatch --take configs/takes/beggar_pool.yaml
# Results: $ANIMATE_ROOT/outputs/takes/<name>/ (take.mp4, joins.mp4, review_joinNN.mp4, manifest.json).
# Timing (explore, A100): a 13-frame bridge takes well under a minute; 8 joins x 2 seeds ~ 10 min + start-up.
set -euo pipefail
source slurm/common.sh
PORT=$(free_port)
export COMFY_USER_DIR="$ANIMATE_ROOT/cache/comfy_user/bridges_${SLURM_JOB_ID:-local}"
start_comfy "$PORT" 127.0.0.1 "$ANIMATE_ROOT/comfy_output/bridges_${SLURM_JOB_ID:-local}"
trap 'kill $COMFY_PID 2>/dev/null || true' EXIT
activate animate
python -m animate.infer.bridges --server "http://127.0.0.1:$PORT" "$@"
