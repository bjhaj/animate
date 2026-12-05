#!/bin/bash
#SBATCH -J blender-smoke
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 0-01:30
#SBATCH -o slurm/logs/%x-%j.out
# Which way of starting Blender can render EEVEE on this node? Tries each launcher on a tiny probe render,
# saves the first that works to $ANIMATE_TOOLS/blender_launch.sh (the render scripts read it), then renders one
# full 33-frame dataset-style clip with it (= the time per clip of the full run; same -c as the array).
#   sbatch slurm/blender_smoke.sbatch                              # CPU node: software OpenGL
#   BLENDER_MODULES="xvfb" sbatch slurm/blender_smoke.sbatch       # load modules first (names from module avail)
#   sbatch -p public -G a100:1 slurm/blender_smoke.sbatch          # GPU node: NVIDIA EGL
# Look at: the SUMMARY at the end of slurm/logs/blender-smoke-<jobid>.out, and the preview mp4 it names.
set -uo pipefail   # no -e: failing launchers are expected
source slurm/common.sh
rm -f "$ANIMATE_TOOLS/blender_launch.sh"   # re-probe from scratch
unset BLENDER_CMD
source slurm/blender_lib.sh || exit 1
B="$BLENDER_DIR"
OUT="$ANIMATE_ROOT/data/blender/_smoke/${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"

echo "=== node: $(hostname)  cpus: ${SLURM_CPUS_PER_TASK:-?}  modules: ${BLENDER_MODULES:-none}"
nvidia-smi -L 2>/dev/null || echo "no NVIDIA GPU"
echo "xvfb-run: $(command -v xvfb-run || echo none)"
echo "missing libs: $(ldd "$B/blender" 2>/dev/null | grep 'not found' | tr '\n' ' ' || true)"
"$B/blender" -b --factory-startup --version 2>&1 | head -1

# Candidate launchers, best first. Each is a shell word list (eval'd into an array).
cands=("plain|\"$B/blender\" -b")
[[ -x "$B/blender-softwaregl" ]] && cands+=("softwaregl|\"$B/blender-softwaregl\" -b")
[[ -d "$B/lib/mesa" ]] && cands+=("mesa_surfaceless|env EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LD_LIBRARY_PATH=\"$B/lib/mesa:${LD_LIBRARY_PATH:-}\" \"$B/blender\" -b")
cands+=("vulkan|\"$B/blender\" -b --gpu-backend vulkan")
if command -v xvfb-run >/dev/null; then
  cands+=("xvfb|xvfb-run -a -s \"-screen 0 1280x1024x24\" \"$B/blender\" -b")
  [[ -x "$B/blender-softwaregl" ]] && cands+=("xvfb_softwaregl|xvfb-run -a -s \"-screen 0 1280x1024x24\" \"$B/blender-softwaregl\" -b")
fi

winner=""
declare -A result
for c in "${cands[@]}"; do
  name="${c%%|*}"; words="${c#*|}"
  eval "cmd=($words)"
  echo; echo "=== probe $name: ${cmd[*]}"
  t0=$(date +%s)
  log=$(timeout 300 "${cmd[@]}" --factory-startup --python-exit-code 1 -P "$REPO/blender/gl_probe.py" -- "$OUT/probe_$name.png" 2>&1)
  rc=$?
  echo "$log" | grep -v '^$' | tail -12
  if [[ $rc -eq 0 && "$log" == *PROBE_OK* ]]; then
    result[$name]="OK in $(( $(date +%s) - t0 )) s: $(echo "$log" | grep PROBE_OK | sed 's/PROBE_OK //')"
    if [[ -z "$winner" ]]; then
      winner="$name"
      { echo "# written by blender_smoke.sbatch job ${SLURM_JOB_ID:-local} on $(hostname) $(date)"
        echo "BLENDER_MODULES=\"${BLENDER_MODULES:-}\""
        echo "BLENDER_CMD=($words)"; } > "$ANIMATE_TOOLS/blender_launch.sh"
    fi
  else
    result[$name]="FAILED (exit $rc)"
  fi
done

if [[ -n "$winner" ]]; then
  BLENDER_CMD=(); source "$ANIMATE_TOOLS/blender_launch.sh"
  # Prefer the dataset's character + coded base (folder per character); fall back to any FBX.
  fbx=""
  for c in "$ANIMATE_ROOT"/data/mixamo/*/"Old Man Idle.fbx" "$ANIMATE_ROOT"/data/mixamo/*/*.fbx \
           "$ANIMATE_ROOT"/data/mixamo/*.fbx; do
    [[ -f "$c" ]] && { fbx="$c"; break; }               # first match in THIS order (ls would sort them)
  done
  if [[ -z "$fbx" ]]; then
    echo "no FBX under $ANIMATE_ROOT/data/mixamo; skipping the ink clip test"
  else
    echo; echo "=== ink clip: 33 frames of $fbx (coded head turn, hood with face) with $winner"
    t0=$(date +%s)
    "${BLENDER_CMD[@]}" -t "${SLURM_CPUS_PER_TASK:-4}" --factory-startup --python-exit-code 1 \
      -P "$REPO/blender/ink_render.py" -- --fbx "$fbx" --out "$OUT/ink" --frames 33 --framing half --head face \
      --cloak-open 50 --coded head_turn --coded-side L --coded-amp 60 2>&1 \
      | grep -E "motion:|coded:|removed|WARN|Error|DONE" | tail -14
    secs=$(( $(date +%s) - t0 ))
    nf=$(ls "$OUT/ink/frames" 2>/dev/null | wc -l)
    activate animate >/dev/null && python -m animate.data_prep.blender_set preview "$OUT/ink" "$OUT/ink.mp4" >/dev/null 2>&1
    ink="ink clip: $nf/33 frames in $secs s = time per clip at -c ${SLURM_CPUS_PER_TASK:-?}; preview $OUT/ink.mp4"
  fi
fi

echo; echo "===== SUMMARY ($(hostname)) ====="
for c in "${cands[@]}"; do n="${c%%|*}"; printf '  %-18s %s\n' "$n" "${result[$n]:-not run}"; done
if [[ -n "$winner" ]]; then
  echo "  -> using '$winner' (saved to $ANIMATE_TOOLS/blender_launch.sh)"
  echo "  ${ink:-}"
else
  echo "  -> no launcher worked here. Paste this log; next options: BLENDER_MODULES=<xvfb/mesa module>, or a GPU node."
fi
