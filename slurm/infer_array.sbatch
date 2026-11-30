#!/bin/bash
#SBATCH -J animate-infer
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 0-08:00
#SBATCH -o slurm/logs/%x-%A_%a.out
# Batch inference: one headless ComfyUI per GPU, each array task runs its shard of the job list.
#   sbatch --array=0-3 slurm/infer_array.sbatch <jobs.jsonl> <batch-name> [config]
# Resumable: resubmit the same command to finish failed/timed-out jobs.
set -euo pipefail
source slurm/common.sh
JOBS="${1:?jobs.jsonl}"; BATCH="${2:?batch name}"; CONFIG="${3:-configs/infer.yaml}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"; COUNT="${SLURM_ARRAY_TASK_COUNT:-1}"

PORT=$(free_port)
export COMFY_USER_DIR="$ANIMATE_ROOT/cache/comfy_user/infer_${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}"  # private DB per job
start_comfy "$PORT" 127.0.0.1 "$ANIMATE_ROOT/comfy_output/${SLURM_JOB_ID}_${TASK}"
trap 'kill $COMFY_PID 2>/dev/null || true' EXIT

activate animate
python -m animate.infer.run_batch --config "$CONFIG" --jobs "$JOBS" --batch "$BATCH" \
  --shard "$TASK/$COUNT" --server "http://127.0.0.1:$PORT"
