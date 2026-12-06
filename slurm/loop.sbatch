#!/bin/bash
#SBATCH -J animate-loop
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 0-01:00
#SBATCH -o slurm/logs/%x-%j.out
# Endless walk: N walking clips joined mid-stride (best clip order + short bridges) into one seamless cycle.
#   sbatch slurm/loop.sbatch --shot configs/shots/beggar_loop.yaml
# Results: $ANIMATE_ROOT/outputs/loops/<name>/ (cycle_order1-3.mp4, cycle_x3.mp4, walkNN/, bridge_AA_BB/, plan.json).
# Timing (explore mode, A100): ~1 min per 81-frame clip, ~15 s per 17-frame bridge -> 8 clips + ~12 bridges ~ 12 min.
# Finished clips are skipped: resubmitting with other join settings re-uses the walking clips.
set -euo pipefail
source slurm/common.sh
PORT=$(free_port)
export COMFY_USER_DIR="$ANIMATE_ROOT/cache/comfy_user/loop_${SLURM_JOB_ID:-local}"  # private DB per job
start_comfy "$PORT" 127.0.0.1 "$ANIMATE_ROOT/comfy_output/loop_${SLURM_JOB_ID:-local}"
trap 'kill $COMFY_PID 2>/dev/null || true' EXIT
activate animate
python -m animate.infer.loop --server "http://127.0.0.1:$PORT" "$@"
