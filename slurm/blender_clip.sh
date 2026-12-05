#!/bin/bash
# Render ONE clip of a Blender set and turn it into a training clip (mp4 + caption). Skips finished clips.
# Called by blender_render_array.sbatch (one per array task) and blender_render_node.sbatch (xargs workers).
#   slurm/blender_clip.sh <set_dir> <index>
# Run from the repo root. BLENDER_THREADS (default: SLURM_CPUS_PER_TASK or 2) = Blender's thread count.
set -euo pipefail
sdir="${1:?set dir}"; idx="${2:?index}"
source slurm/common.sh
source slurm/blender_lib.sh
activate animate >/dev/null
# Capture first (set -e catches a failure here; inside < <(...) it would look like "already done").
argv_out="$(python -m animate.data_prep.blender_set argv --set "$sdir" --index "$idx" --skip-done)"
ARGS=()
[[ -n "$argv_out" ]] && mapfile -t ARGS <<< "$argv_out"
if [[ ${#ARGS[@]} -eq 0 ]]; then
  echo "clip $idx already done"
  exit 0
fi
t0=$(date +%s)
echo "clip $idx on $(hostname): ${BLENDER_CMD[*]} ... -- ${ARGS[*]}"
# --python-exit-code 1: a Python error in ink_render.py fails the task (Blender exits 0 otherwise).
"${BLENDER_CMD[@]}" -t "${BLENDER_THREADS:-${SLURM_CPUS_PER_TASK:-2}}" --factory-startup --python-exit-code 1 \
  -P "$REPO/blender/ink_render.py" -- "${ARGS[@]}"
python -m animate.data_prep.blender_set finish --set "$sdir" --index "$idx"
echo "clip $idx done in $(( $(date +%s) - t0 )) s"
