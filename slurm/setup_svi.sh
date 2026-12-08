#!/bin/bash
#SBATCH -J animate-setup-svi
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 0-01:00
#SBATCH -o slurm/logs/%x-%j.out
# Long-take sprint, approach A (SVI 2.0 Pro): KJNodes (provides WanImageToVideoSVIPro) + the two Wan 2.2 I2V SVI Pro
# LoRAs (rank 128, 2 x 1.23 GB) into $ANIMATE_ROOT/models/loras/svi/.
#   bash slurm/setup_svi.sh          (from the repo root; fine on the login node: git, pip, downloads)
# Adds files only: existing workflows, models and LoRAs are untouched. KJNodes is pinned to its last commit no newer
# than our ComfyUI (override with KJ_REF=<commit>), and pip may not change numpy/torch in the comfyui env.
# Restart any running ComfyUI (interactive or headless) afterwards: custom nodes load at startup.
set -euo pipefail
source slurm/common.sh

echo "== KJNodes"
KJ="$COMFYUI_DIR/custom_nodes/ComfyUI-KJNodes"
COMFY_DATE=$(git -C "$COMFYUI_DIR" log -1 --format=%cI)
echo "ComfyUI $(git -C "$COMFYUI_DIR" rev-parse --short HEAD) ($COMFY_DATE)"
[[ -d "$KJ/.git" ]] || git clone -q https://github.com/kijai/ComfyUI-KJNodes.git "$KJ"
git -C "$KJ" fetch -q origin
KJ_REF="${KJ_REF:-$(git -C "$KJ" rev-list -n 1 --before="$COMFY_DATE" origin/main)}"
git -C "$KJ" checkout -q "$KJ_REF"
echo "KJNodes $(git -C "$KJ" log -1 --format='%h %cd')"
if ! grep -q "class WanImageToVideoSVIPro" "$KJ/nodes/nodes.py"; then
  echo "This KJNodes commit has no WanImageToVideoSVIPro: rerun with KJ_REF=main" >&2
  exit 1
fi
(
  activate comfyui
  pin=$(mktemp)
  pip freeze | grep -iE '^(numpy|torch|torchvision|torchaudio)==' > "$pin" || true
  pip install -q -r "$KJ/requirements.txt" -c "$pin"
  rm -f "$pin"
)

echo "== SVI 2.0 Pro LoRAs"
activate animate
python - <<'EOF'
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

SIZE = 1226934120   # both files, from the HF API (Dec 7 2026)
dst = Path(os.environ["ANIMATE_ROOT"]) / "models" / "loras" / "svi"
stage = dst / ".download"
dst.mkdir(parents=True, exist_ok=True)
for side in ("HIGH", "LOW"):
    name = f"SVI_v2_PRO_Wan2.2-I2V-A14B_{side}_lora_rank_128_fp16.safetensors"
    out = dst / name
    if out.exists() and out.stat().st_size == SIZE:
        print("have", out)
        continue
    p = hf_hub_download("Kijai/WanVideo_comfy", f"LoRAs/Stable-Video-Infinity/v2.0/{name}", local_dir=stage)
    os.replace(p, out)
    print("got", out, out.stat().st_size)
    assert out.stat().st_size == SIZE, f"{name}: unexpected size"
EOF

echo "== checks"
grep -n "((start_image.shape\[0\] - 1) // 4) + 1" "$COMFYUI_DIR/comfy_extras/nodes_wan.py" \
  && echo "ok: WanImageToVideo takes several start frames (approach B)" \
  || echo "WARNING: WanImageToVideo multi-frame mask line not found; approach B needs a look"
ls -la "$ANIMATE_ROOT/models/loras/svi/"
echo "Done. Restart ComfyUI before using the SVI workflow."
