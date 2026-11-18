#!/bin/bash
#SBATCH -J animate-check
#SBATCH -p general
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-00:30
#SBATCH -o slurm/logs/%x-%j.out
# S1 gate: GPU visible, both envs import, weights present, ComfyUI boots and sees the models.
#   sbatch slurm/check_env.sbatch && tail -f slurm/logs/animate-check-*.out
set -uo pipefail
source slurm/common.sh
fail=0
nvidia-smi || fail=1

activate animate
python - <<'PY' || fail=1
import torch, transformers, accelerate
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
assert torch.cuda.is_available()
p = torch.cuda.get_device_properties(0); print("gpu", p.name, f"{p.total_memory/2**30:.0f} GiB")
import animate; print("animate ok")
PY
python -c "import musubi_tuner; print('musubi ok')" || ls "$MUSUBI_DIR/src/musubi_tuner/wan_train_network.py" || fail=1
(cd "$REPO" && python -m pytest -q) || fail=1

echo "== weights"
for f in diffusion_models/wan2.1_i2v_480p_14B_bf16.safetensors text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors \
         clip_vision/clip_vision_h.safetensors vae/wan_2.1_vae.safetensors musubi/models_t5_umt5-xxl-enc-bf16.pth \
         musubi/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth musubi/Wan2.1_VAE.pth; do
  p="$ANIMATE_ROOT/models/$f"
  if [[ -s "$p" ]]; then printf "ok   %6s  %s\n" "$(du -h "$p" | cut -f1)" "$f"; else echo "MISSING $f"; fail=1; fi
done

echo "== ComfyUI boot + model listing"
PORT=$(free_port)
if start_comfy "$PORT" 127.0.0.1 "$ANIMATE_ROOT/comfy_output/check"; then
  curl -s "http://127.0.0.1:$PORT/object_info/UNETLoader" | python -c "import json,sys; d=json.load(sys.stdin); print('unets:', d['UNETLoader']['input']['required']['unet_name'][0])" || fail=1
  curl -s "http://127.0.0.1:$PORT/object_info/WanImageToVideo" | grep -q WanImageToVideo && echo "WanImageToVideo node ok" || { echo "WanImageToVideo node missing (ComfyUI too old?)"; fail=1; }
  kill "$COMFY_PID"
else
  fail=1
fi

[[ $fail == 0 ]] && echo "CHECK PASSED" || { echo "CHECK FAILED"; exit 1; }
