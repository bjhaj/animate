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
#   bash slurm/download_models.sh [--with-720p] [--with-wan22] [--only-wan22]
#   --only-wan22: just what the Wan 2.2 zero-shot workflow needs (2 fp8 experts + text encoder + VAE, ~30 GB)
#   --wan22-train: only the Wan 2.2 I2V low-noise expert in fp16 (28.6 GB), for LoRA training with
#                  musubi (it can't train fp8_scaled). Uses the Wan 2.1 T5/VAE .pth already downloaded.
# Re-runnable: finished files are skipped. VERIFY filenames against the HF repos if a download 404s.
set -euo pipefail
source slurm/common.sh
activate animate

WITH_720P=0; WITH_WAN22=0; ONLY_WAN22=0; WAN22_TRAIN=0
for a in "$@"; do
  case "$a" in
    --with-720p) WITH_720P=1 ;;
    --with-wan22) WITH_WAN22=1 ;;
    --only-wan22) ONLY_WAN22=1; WITH_WAN22=1 ;;
    --wan22-train) WAN22_TRAIN=1 ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
  esac
done

# Sol nodes failed to reach HF's Xet storage (cas-server.xethub.hf.co) on Nov 18 2026; plain HTTPS
# works. Set HF_HUB_DISABLE_XET=0 to try Xet again.
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_ENABLE_HF_TRANSFER=0

python - "$ANIMATE_ROOT/models" "$WITH_720P" "$WITH_WAN22" "$ONLY_WAN22" "$WAN22_TRAIN" <<'PY'
import os, shutil, sys, time
from huggingface_hub import hf_hub_download

models, with720, with22, only22 = sys.argv[1], sys.argv[2] == "1", sys.argv[3] == "1", sys.argv[4] == "1"
train22 = sys.argv[5] == "1"
COMFY22 = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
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
wan22 = [
    (COMFY22, "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", "diffusion_models"),
    (COMFY22, "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", "diffusion_models"),
]
if only22:
    # Wan 2.2 A14B reuses the Wan 2.1 text encoder and VAE.
    files = [f for f in files if f[2] in ("text_encoders", "vae")] + wan22
elif with22:
    files += wan22
if train22:
    # Verified in the repo listing Nov 29 2026: 28.6 GB.
    files = [(COMFY22, "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp16.safetensors", "diffusion_models")]
for repo, name, sub in files:
    dst = os.path.join(models, sub, os.path.basename(name))
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print("have", dst); continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    # Download into a staging dir on the same filesystem, then rename: no 2nd copy, and partial
    # downloads resume on retry/rerun.
    stage = os.path.join(models, ".download_staging")
    for attempt in range(1, 6):
        try:
            print(f"download {repo} {name} (attempt {attempt})", flush=True)
            p = hf_hub_download(repo, name, local_dir=stage)
            break
        except Exception as e:  # network hiccups: back off and resume
            print(f"  failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
            if attempt == 5:
                raise
            time.sleep(30 * attempt)
    os.replace(p, dst)
    print("  ->", dst, f"{os.path.getsize(dst)/1e9:.1f} GB", flush=True)
shutil.rmtree(os.path.join(models, ".download_staging"), ignore_errors=True)
PY
du -sh "$ANIMATE_ROOT/models"/*
