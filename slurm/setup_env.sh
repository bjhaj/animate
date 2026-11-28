#!/bin/bash
#SBATCH -J animate-setup
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 0-02:00
#SBATCH -o slurm/logs/%x-%j.out
# One-time install: two conda envs (animate: our code + musubi-tuner; comfyui: ComfyUI), ComfyUI
# model paths, and the scratch layout. Re-runnable.
#   sbatch slurm/setup_env.sh          (or run it inside an interactive session)
# Pin versions: set MUSUBI_REF / COMFY_REF to a commit; after a good install, see slurm/versions.lock.
set -euo pipefail
source slurm/common.sh

MUSUBI_REF="${MUSUBI_REF:-main}"
COMFY_REF="${COMFY_REF:-master}"
TORCH_INDEX="https://download.pytorch.org/whl/cu124"
# ComfyUI tracks recent PyTorch: torch 2.6 crashed current ComfyUI at import (comfy_kitchen custom ops,
# Nov 18 2026). Its env gets a newer torch than the training env.
COMFY_TORCH="${COMFY_TORCH:-torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1}"
COMFY_TORCH_INDEX="${COMFY_TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"

load_mamba || exit 1
mkdir -p "$ANIMATE_TOOLS"
mkdir -p "$ANIMATE_ROOT"/{data/raw,models/{diffusion_models,text_encoders,clip_vision,vae,loras,musubi},runs,outputs,comfy_input}

echo "== env: animate"
if env_exists animate; then
  echo "env animate exists; to rebuild from scratch: rm -rf $CONDA_ENVS_DIRS/animate"
else
  "$MAMBA" env create -y -p "$CONDA_ENVS_DIRS/animate" -f "$REPO/environment.yml"
fi
activate animate
pip install -e "$REPO[gpu,dev]"

echo "== musubi-tuner @ $MUSUBI_REF"
if [[ ! -d "$MUSUBI_DIR/.git" ]]; then
  git clone https://github.com/kohya-ss/musubi-tuner.git "$MUSUBI_DIR"
fi
git -C "$MUSUBI_DIR" fetch --all --tags -q
git -C "$MUSUBI_DIR" checkout -q "$MUSUBI_REF"
git -C "$MUSUBI_DIR" pull -q --ff-only 2>/dev/null || true
pip install -e "$MUSUBI_DIR"
# No `accelerate config default` here: on a CPU node it writes use_cpu: true and training then
# silently runs on the CPU. train.py passes everything accelerate needs on the command line.

echo "== env: comfyui"
if ! env_exists comfyui; then
  "$MAMBA" create -y -p "$CONDA_ENVS_DIRS/comfyui" -c conda-forge python=3.11 pip git
fi
activate comfyui
# shellcheck disable=SC2086
pip install $COMFY_TORCH --extra-index-url "$COMFY_TORCH_INDEX"
if [[ ! -d "$COMFYUI_DIR/.git" ]]; then
  git clone https://github.com/comfyanonymous/ComfyUI.git "$COMFYUI_DIR"
fi
git -C "$COMFYUI_DIR" fetch --all --tags -q
git -C "$COMFYUI_DIR" checkout -q "$COMFY_REF"
git -C "$COMFYUI_DIR" pull -q --ff-only 2>/dev/null || true
pip install -r "$COMFYUI_DIR/requirements.txt"
# Import check: catches torch/ComfyUI incompatibilities here instead of on a GPU node.
# Warning only: setup runs on a CPU node, where ComfyUI may refuse to import for lack of a GPU.
(cd "$COMFYUI_DIR" && python -c "import torch, comfy.utils; print('ComfyUI imports ok, torch', torch.__version__)") \
  || echo "WARNING: ComfyUI import check failed (see traceback). A 'no GPU/NVIDIA driver' error is expected on CPU nodes; anything else is real."

cat > "$COMFYUI_DIR/extra_model_paths.yaml" <<EOF
animate:
    base_path: $ANIMATE_ROOT/models/
    diffusion_models: diffusion_models
    text_encoders: text_encoders
    clip_vision: clip_vision
    vae: vae
    loras: loras
EOF

{
  echo "# written by setup_env.sh on $(date -Iseconds)"
  echo "MUSUBI_REF=$(git -C "$MUSUBI_DIR" rev-parse HEAD)"
  echo "COMFY_REF=$(git -C "$COMFYUI_DIR" rev-parse HEAD)"
} > "$REPO/slurm/versions.lock"
cat "$REPO/slurm/versions.lock"
echo "== done. Next: bash slurm/download_models.sh, then sbatch slurm/check_env.sbatch"
