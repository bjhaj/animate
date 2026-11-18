#!/bin/bash
#SBATCH -J animate-download
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 0-04:00
#SBATCH -o slurm/logs/%x-%j.out
# Download Wan 2.1 I2V weights (~100 GB total) into $ANIMATE_ROOT/models.
#   ComfyUI uses the Comfy-Org repackaged files; musubi-tuner uses the original Wan-AI T5/CLIP/VAE .pth.
#   bash slurm/download_models.sh [--with-720p]
# Re-runnable: finished files are skipped. VERIFY filenames against the HF repos if a download 404s.
set -euo pipefail
source slurm/common.sh
activate animate

WITH_720P=0
[[ "${1:-}" == "--with-720p" ]] && WITH_720P=1

python - "$ANIMATE_ROOT/models" "$WITH_720P" <<'PY'
import os, shutil, sys
from huggingface_hub import hf_hub_download

models, with720 = sys.argv[1], sys.argv[2] == "1"
COMFY = "Comfy-Org/Wan_2.1_ComfyUI_repackaged"
WAN = "Wan-AI/Wan2.1-I2V-14B-480P"
files = [
    (COMFY, "split_files/diffusion_models/wan2.1_i2v_480p_14B_bf16.safetensors", "diffusion_models"),
    (COMFY, "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders"),
    (COMFY, "split_files/clip_vision/clip_vision_h.safetensors", "clip_vision"),
    (COMFY, "split_files/vae/wan_2.1_vae.safetensors", "vae"),
    (WAN, "models_t5_umt5-xxl-enc-bf16.pth", "musubi"),
    (WAN, "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth", "musubi"),
    (WAN, "Wan2.1_VAE.pth", "musubi"),
]
if with720:
    files.append((COMFY, "split_files/diffusion_models/wan2.1_i2v_720p_14B_bf16.safetensors", "diffusion_models"))
for repo, name, sub in files:
    dst = os.path.join(models, sub, os.path.basename(name))
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print("have", dst); continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print("download", repo, name, flush=True)
    p = hf_hub_download(repo, name)
    shutil.copy(p, dst + ".part"); os.replace(dst + ".part", dst)
    os.remove(os.path.realpath(p))  # don't keep a second copy in the HF cache
    print("  ->", dst, f"{os.path.getsize(dst)/1e9:.1f} GB", flush=True)
PY
du -sh "$ANIMATE_ROOT/models"/*
