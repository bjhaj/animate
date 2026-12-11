#!/bin/bash
#SBATCH -J animate-comfy
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 0-04:00
#SBATCH -o slurm/logs/%x-%j.out
# ComfyUI UI on a GPU node, for tuning settings by hand.
#   sbatch slurm/comfy_interactive.sbatch && sleep 60 && cat slurm/logs/animate-comfy-<jobid>.out
#   Extra ComfyUI flags: COMFY_ARGS="--highvram" sbatch slurm/comfy_interactive.sbatch
# The log prints the ssh tunnel command; run it on your laptop, then open http://localhost:8188
# Load comfy/workflows/wan21_i2v_lora.api.json by dragging it onto the canvas. When happy, use
# Workflow > Export (API) and commit the file back to comfy/workflows/ (keep the node titles!).
set -euo pipefail
source slurm/common.sh
PORT=$(free_port)
# Listens on the node's internal interface so the login-node tunnel can reach it.
start_comfy "$PORT" 0.0.0.0 "$ANIMATE_ROOT/comfy_output/interactive"
NODE=$(hostname)
cat <<EOF

================ ComfyUI is up on $NODE:$PORT ================
On your laptop:
    ssh -N -L 8188:$NODE:$PORT $USER@$SOL_LOGIN_HOST
then open http://localhost:8188
Stop with: scancel $SLURM_JOB_ID
==============================================================
EOF
wait "$COMFY_PID"
