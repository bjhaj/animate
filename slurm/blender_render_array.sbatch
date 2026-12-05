#!/bin/bash
#SBATCH -J blender-render
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 0-01:30
#SBATCH -o slurm/logs/%x-%A_%a.out
# One clip per array task on CPU nodes. Needs a passing blender_smoke.sbatch on a CPU node first.
# Use the --array range printed by `python -m animate.data_prep.blender_set sample`, e.g.
#   sbatch --array=0-131 slurm/blender_render_array.sbatch $ANIMATE_ROOT/data/blender/ink_v1
# Finished clips are skipped, so re-submitting (or `collect`'s re-run line) is safe.
# Measured Dec 4 (smoke job 3164774, htc, -c 8, software OpenGL): ~8.5 min startup + ~63 s/frame = ~42 min per
# clip, ~1 GB RAM for short motions; long pre-clip cloth sims hit 8 GB (5/132 OOM in ink_v2) -> 16G default,
# re-run OOMs with --mem=32G.
set -euo pipefail
exec slurm/blender_clip.sh "${1:?set dir}" "${SLURM_ARRAY_TASK_ID:?submit with --array}"
