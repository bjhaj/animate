#!/bin/bash
#SBATCH -J blender-render
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 0-02:00
#SBATCH -o slurm/logs/%x-%A_%a.out
# One clip per array task on CPU nodes. Needs a passing blender_smoke.sbatch on a CPU node first.
# Use the --array range printed by `python -m animate.data_prep.blender_set sample`, e.g.
#   sbatch --array=0-39%40 slurm/blender_render_array.sbatch $ANIMATE_ROOT/data/blender/walks_v1
# Finished clips are skipped, so re-submitting (or `collect`'s re-run line) is safe.
# Tune -c / -t from the smoke test's time per frame: a clip is 33 frames + ~45 frames of cloth preroll.
set -euo pipefail
exec slurm/blender_clip.sh "${1:?set dir}" "${SLURM_ARRAY_TASK_ID:?submit with --array}"
