#!/bin/bash
#SBATCH -J animate-sweep
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 0-04:00
#SBATCH -o slurm/logs/%x-%j.out
# Render settings sweep on one drawing + prompt (same seed for every variant). Args go to animate.infer.sweep;
# see `python -m animate.infer.sweep --help` and configs/sweeps/*.yaml.
#   sbatch slurm/sweep.sbatch --image <drawing> --prompt-file <prompt.txt> \
#       --variants configs/sweeps/style_diag.yaml --name diag_test
# Results: $ANIMATE_ROOT/outputs/sweep/<name>/ (report.md, grid_seed*.mp4, one folder per clip).
# Timing: style_diag.yaml is ~1.5 h per seed at 81 frames; for 2 seeds submit with -t 0-07:00.
# Finished clips are skipped, so resubmitting the same command after a timeout picks up where it stopped.
set -euo pipefail
source slurm/common.sh
PORT=$(free_port)
export COMFY_USER_DIR="$ANIMATE_ROOT/cache/comfy_user/sweep_${SLURM_JOB_ID:-local}"  # private DB per job
start_comfy "$PORT" 127.0.0.1 "$ANIMATE_ROOT/comfy_output/sweep_${SLURM_JOB_ID:-local}"
trap 'kill $COMFY_PID 2>/dev/null || true' EXIT
activate animate
python -m animate.infer.sweep --server "http://127.0.0.1:$PORT" "$@"
