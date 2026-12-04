#!/bin/bash
#SBATCH -J animate-ckpt
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 0-01:00
#SBATCH -o slurm/logs/%x-%j.out
# CPU job: side-by-sides (base | each checkpoint) + motion ratio per checkpoint for a val_renders batch.
#   sbatch slurm/ckpt_compare.sbatch val_lo_r32
#   sbatch --dependency=afterok:<infer array job id> slurm/ckpt_compare.sbatch val_lo_r32   # run when renders finish
# Results: $ANIMATE_ROOT/outputs/<batch>/{report.md, metrics.json, side_by_side/*.mp4}
set -euo pipefail
source slurm/common.sh
activate animate
python -m animate.train.ckpt_compare --batch "${1:?batch name}" "${@:2}"
