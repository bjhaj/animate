#!/bin/bash
#SBATCH -J animate-train
#SBATCH -p general
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 2-00:00
#SBATCH -o slurm/logs/%x-%j.out
# LoRA training (dataset -> cache -> train -> convert).
#   sbatch slurm/train.sbatch configs/train_debug.yaml            # S5 gate, fits a short slot (-t 0-04:00)
#   sbatch -G a100:2 slurm/train.sbatch configs/train_main.yaml train.num_processes=2
# Extra args are config overrides. The run resumes nothing: if it dies, lower save_every_n_steps
# and rerun with --steps train,convert via `python -m animate.train.train` manually.
set -euo pipefail
source slurm/common.sh
CONFIG="${1:?config}"; shift || true
activate animate
python -m animate.train.train --config "$CONFIG" --set "$@"
