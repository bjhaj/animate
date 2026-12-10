#!/bin/bash
#SBATCH -J animate-download-vace
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 0-02:00
#SBATCH -o slurm/logs/%x-%j.out
# Wan 2.2 Fun VACE (masked video in-filling, for joining clips) into $ANIMATE_ROOT/models/diffusion_models/:
# the fp8-scaled high- and low-noise experts from Comfy-Org/Wan-2.2 (17.35 GB each). Reuses our Wan VAE and UMT5.
#   bash slurm/download_vace.sh                 (login node is fine: it only downloads)
#   bash slurm/download_vace.sh --lightx2v      (+ the T2V Lightx2v 4-step LoRAs, 1.23 GB each; VACE-Fun is T2V-based)
# Re-runnable: finished files (right size) are skipped. Adds files only.
set -euo pipefail
source slurm/common.sh
activate animate
WITH_LX=0
[[ "${1:-}" == "--lightx2v" ]] && WITH_LX=1
python - "$WITH_LX" <<'EOF'
import os, sys
from pathlib import Path

from huggingface_hub import hf_hub_download

root = Path(os.environ["ANIMATE_ROOT"]) / "models"
files = [  # (repo path, local subdir, size in bytes as listed by the HF API on Dec 10 2026, approx)
    ("split_files/diffusion_models/wan2.2_fun_vace_high_noise_14B_fp8_scaled.safetensors", "diffusion_models", 17.35e9),
    ("split_files/diffusion_models/wan2.2_fun_vace_low_noise_14B_fp8_scaled.safetensors", "diffusion_models", 17.35e9),
]
if sys.argv[1] == "1":
    files += [("split_files/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors", "loras", 1.23e9),
              ("split_files/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors", "loras", 1.23e9)]
for path, sub, size in files:
    out = root / sub / Path(path).name
    if out.exists() and abs(out.stat().st_size - size) < 0.02e9:
        print("have", out); continue
    stage = root / sub / ".download"
    p = hf_hub_download("Comfy-Org/Wan-2.2", path, local_dir=stage)
    os.replace(p, out)
    got = out.stat().st_size
    print("got", out, round(got / 1e9, 2), "GB")
    assert abs(got - size) < 0.02e9, f"{out.name}: unexpected size {got}"
EOF
ls -la "$ANIMATE_ROOT/models/diffusion_models/" | grep -i vace || true
