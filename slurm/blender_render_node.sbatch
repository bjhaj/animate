#!/bin/bash
#SBATCH -J blender-node
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 0-04:00
#SBATCH -o slurm/logs/%x-%j.out
# The whole set on ONE GPU node, WORKERS clips at a time sharing the GPU (rendering needs little GPU; the
# cloth sim and pen lines are CPU work). Use this if the smoke test only passes on a GPU node.
#   sbatch slurm/blender_render_node.sbatch $ANIMATE_ROOT/data/blender/walks_v1 [workers=16]
# Finished clips are skipped, so re-submitting is safe. Per-clip logs: <set>/logs/<index>.log
set -euo pipefail
source slurm/common.sh
sdir="${1:?set dir}"; workers="${2:-16}"
n=$(wc -l < "$sdir/jobs.jsonl")
export BLENDER_THREADS=$(( ${SLURM_CPUS_PER_TASK:-32} / workers > 0 ? ${SLURM_CPUS_PER_TASK:-32} / workers : 1 ))
mkdir -p "$sdir/logs"
nvidia-smi -L || true
echo "$n clips, $workers at a time, $BLENDER_THREADS threads each"
seq 0 $(( n - 1 )) | xargs -P "$workers" -I{} sh -c \
  'slurm/blender_clip.sh "$1" {} > "$1/logs/{}.log" 2>&1 && echo "ok {}" || echo "FAILED {} (see $1/logs/{}.log)"' _ "$sdir"
activate animate
python -m animate.data_prep.blender_set collect --set "$sdir"
