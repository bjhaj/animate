#!/bin/bash
#SBATCH -J animate-joint
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 0-02:00
#SBATCH -o slurm/logs/%x-%j.out
# Joint generation: one long video in overlapping context windows; see src/animate/infer/joint.py.
#   sbatch slurm/joint.sbatch --spec configs/joint/beggar_joint_test.yaml [--probe]
# Results: $ANIMATE_ROOT/outputs/joint/<name>/ (probe.json, <variant>/clip.mp4, report.md, *_timeline.png).
# Timing (explore, A100, estimate): ~5 min per 20 s, ~11 min per 40 s, + ComfyUI start-up. Resumable.
set -euo pipefail
source slurm/common.sh
PORT=$(free_port)
export COMFY_USER_DIR="$ANIMATE_ROOT/cache/comfy_user/joint_${SLURM_JOB_ID:-local}"
start_comfy "$PORT" 127.0.0.1 "$ANIMATE_ROOT/comfy_output/joint_${SLURM_JOB_ID:-local}"
trap 'kill $COMFY_PID 2>/dev/null || true' EXIT
activate animate
python -m animate.infer.joint --server "http://127.0.0.1:$PORT" "$@"
