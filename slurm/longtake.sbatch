#!/bin/bash
#SBATCH -J animate-longtake
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 0-02:00
#SBATCH -o slurm/logs/%x-%j.out
# Long take (no loop): segments that continue each other; see src/animate/infer/longtake.py.
#   sbatch slurm/longtake.sbatch --shot configs/shots/longtake_A_svi.yaml [--segments 12]
# Results: $ANIMATE_ROOT/outputs/longtake/<name>/ (long_take.mp4, joins.mp4, review_segNN.mp4, manifest.json).
# Timing (explore, A100): ~1-1.5 min per candidate; 3 segments x 2 seeds ~ 10 min + ComfyUI start-up.
# Resumable: resubmit the same command (or with more --segments) and finished candidates are re-used.
set -euo pipefail
source slurm/common.sh
PORT=$(free_port)
export COMFY_USER_DIR="$ANIMATE_ROOT/cache/comfy_user/longtake_${SLURM_JOB_ID:-local}"  # private DB per job
start_comfy "$PORT" 127.0.0.1 "$ANIMATE_ROOT/comfy_output/longtake_${SLURM_JOB_ID:-local}"
trap 'kill $COMFY_PID 2>/dev/null || true' EXIT
activate animate
python -m animate.infer.longtake --server "http://127.0.0.1:$PORT" "$@"
