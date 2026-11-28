#!/bin/bash
#SBATCH -J animate-train
#SBATCH -p public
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
# Fail fast if the GPU isn't visible, instead of an obscure dtype error deep in training.
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; assert torch.cuda.is_available(), 'torch sees no GPU'; print('torch', torch.__version__, 'GPU', torch.cuda.get_device_name(0))"
# An accelerate config written on a CPU node (old setup_env.sh) forces CPU training; move it aside.
ACC_CFG="$HF_HOME/accelerate/default_config.yaml"
if [[ -f "$ACC_CFG" ]] && grep -q "use_cpu: true" "$ACC_CFG"; then
  mv "$ACC_CFG" "$ACC_CFG.cpu-bak"; echo "moved CPU-only accelerate config aside: $ACC_CFG.cpu-bak"
fi
python -m animate.train.train --config "$CONFIG" --set "$@"
