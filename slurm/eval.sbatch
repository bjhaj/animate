#!/bin/bash
#SBATCH -J animate-eval
#SBATCH -p general
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-04:00
#SBATCH -o slurm/logs/%x-%j.out
# Score a finished batch, make side-by-sides and the blind-ranking page.
#   sbatch slurm/eval.sbatch <batch-name> <eval-name>
set -euo pipefail
source slurm/common.sh
BATCH="${1:?batch name under outputs/}"; NAME="${2:?eval name}"
activate animate
BD="$ANIMATE_ROOT/outputs/$BATCH"
python -m animate.evaluation.run_eval --batch-dir "$BD" --name "$NAME" --report
python -m animate.evaluation.compare --batch-dir "$BD"
python -m animate.evaluation.blind_rank make --batch-dir "$BD" --out "blind_$NAME"
python -m animate.infer.pick_sheet --batch-dir "$BD"
