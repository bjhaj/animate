# Sourced by the blender_* scripts (after slurm/common.sh). Defines:
#   BLENDER_DIR   $ANIMATE_TOOLS/blender (symlink made by slurm/blender_setup.sh)
#   BLENDER_CMD   array: how to start Blender headless (-b included). Saved by blender_smoke.sbatch to
#                 $ANIMATE_TOOLS/blender_launch.sh; that file also records BLENDER_MODULES.
#   BLENDER_MODULES  space-separated modules to `module load` first (e.g. "xvfb"). Env var wins over the file.
export BLENDER_DIR="${BLENDER_DIR:-$ANIMATE_TOOLS/blender}"
BLENDER_LAUNCH_FILE="$ANIMATE_TOOLS/blender_launch.sh"
_modules_env="${BLENDER_MODULES-__unset__}"
if [[ -f "$BLENDER_LAUNCH_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$BLENDER_LAUNCH_FILE"
fi
[[ "$_modules_env" != "__unset__" ]] && BLENDER_MODULES="$_modules_env"
export BLENDER_MODULES="${BLENDER_MODULES:-}"
for _m in $BLENDER_MODULES; do
  module load "$_m" || { echo "error: module load $_m failed" >&2; return 1 2>/dev/null || exit 1; }
done
if [[ ! -x "$BLENDER_DIR/blender" ]]; then
  echo "error: no Blender at $BLENDER_DIR (run: bash slurm/blender_setup.sh on the login node)" >&2
  return 1 2>/dev/null || exit 1
fi
# Software OpenGL (Mesa llvmpipe) may count every core on the node, not the job's: cap its threads.
export LP_NUM_THREADS="${LP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"
if [[ -z "${BLENDER_CMD+x}" ]]; then
  BLENDER_CMD=("$BLENDER_DIR/blender" -b)
fi
