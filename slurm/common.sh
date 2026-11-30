# Sourced by every slurm/ script. Submit all jobs FROM THE REPO ROOT (sbatch copies scripts,
# so we locate the repo via SLURM_SUBMIT_DIR, not the script path).
#
# VERIFY on Sol: module name, partition/QOS names, GPU gres syntax. Defaults below are best guesses;
# change them here once (or export SOL_* in ~/.bashrc) and every script picks them up.

export REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
if [[ ! -f "$REPO/pyproject.toml" ]]; then
  echo "run/submit from the animate repo root (got REPO=$REPO)" >&2
  exit 1
fi
# Everything lives under /scratch/$USER/animate: code (repo/), tools, conda envs, caches, data.
# Nothing big goes to $HOME (small quota). Scratch purges files untouched for 90 days; the code is
# on GitHub and envs/tools are rebuildable with setup_env.sh.
export ANIMATE_ROOT="${ANIMATE_ROOT:-/scratch/$USER/animate}"
export ANIMATE_TOOLS="${ANIMATE_TOOLS:-$ANIMATE_ROOT/tools}"
export MUSUBI_DIR="${MUSUBI_DIR:-$ANIMATE_TOOLS/musubi-tuner}"
export COMFYUI_DIR="${COMFYUI_DIR:-$ANIMATE_TOOLS/ComfyUI}"
# conda envs + package cache on scratch; named envs (-n animate) are created here.
export CONDA_ENVS_DIRS="${CONDA_ENVS_DIRS:-$ANIMATE_ROOT/conda/envs}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$ANIMATE_ROOT/conda/pkgs}"
# Caches that otherwise default to ~/.cache.
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ANIMATE_ROOT/cache}"
export HF_HOME="${HF_HOME:-$ANIMATE_ROOT/cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$ANIMATE_ROOT/cache/torch}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$ANIMATE_ROOT/cache/pip}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$ANIMATE_ROOT/cache/triton}"
export PYTHONUNBUFFERED=1
mkdir -p "$REPO/slurm/logs" "$ANIMATE_ROOT" "$ANIMATE_TOOLS" "$CONDA_ENVS_DIRS" "$CONDA_PKGS_DIRS" \
  "$HF_HOME" "$TORCH_HOME" "$PIP_CACHE_DIR" "$TRITON_CACHE_DIR"

# --- Sol specifics ---
# Verified Nov 18 2026: `module load mamba` provides conda/mamba; partitions public (GPU, 7d; "general" is private-only since May 2026) / htc (4h, default), QOS public, gres gpu:a100.
# If jobs are rejected for the account, export SBATCH_ACCOUNT=<your grp_ account> in ~/.bashrc
# (sbatch reads it automatically).
export SOL_LOGIN_HOST="${SOL_LOGIN_HOST:-sol.asu.edu}"
# Module providing conda/mamba. Empty = try conda/mamba on PATH, then a list of likely module names.
export SOL_MAMBA_MODULE="${SOL_MAMBA_MODULE:-}"

load_mamba() {
  if command -v conda >/dev/null 2>&1 || command -v mamba >/dev/null 2>&1; then
    :
  elif command -v module >/dev/null 2>&1; then
    local m
    for m in ${SOL_MAMBA_MODULE} mamba mamba/latest miniforge/latest miniforge miniconda3 anaconda3; do
      [[ -z "$m" ]] && continue
      if module load "$m" >/dev/null 2>&1 && { command -v conda || command -v mamba; } >/dev/null 2>&1; then
        break
      fi
    done
  fi
  if ! command -v conda >/dev/null 2>&1 && ! command -v mamba >/dev/null 2>&1; then
    echo "error: no conda/mamba found. Run 'module spider mamba' (or conda/miniforge) and set SOL_MAMBA_MODULE" >&2
    return 1
  fi
  # Sol's mamba module (2.9, Nov 2026) sets CONDA_ENVS_PATH; mamba aborts if CONDA_ENVS_DIRS is
  # also set. We want ours (on scratch), so drop the module's.
  unset CONDA_ENVS_PATH
  # Prefer mamba (faster solver) but fall back to conda for env creation.
  MAMBA="$(command -v mamba || command -v conda)"
  export MAMBA
}

env_exists() {  # env_exists <env-name>
  [[ -d "$CONDA_ENVS_DIRS/$1/conda-meta" ]]
}

activate() {  # activate <env-name>; fails loudly if the env isn't really active afterwards
  load_mamba || return 1
  if ! env_exists "$1"; then
    echo "error: conda env '$1' not found in $CONDA_ENVS_DIRS (run: sbatch slurm/setup_env.sh)" >&2
    return 1
  fi
  # conda/mamba activate scripts reference unset vars, so relax `set -u` while activating.
  local had_u=0; [[ $- == *u* ]] && had_u=1; set +u
  # mamba 2.x is standalone (no conda binary); try its hook first, then conda's, then `source activate`.
  # shellcheck disable=SC1091
  { command -v mamba >/dev/null 2>&1 && eval "$(mamba shell hook --shell bash 2>/dev/null)" && mamba activate "$1"; } 2>/dev/null \
    || { command -v conda >/dev/null 2>&1 && eval "$(conda shell.bash hook)" && conda activate "$1"; } 2>/dev/null \
    || source activate "$1" 2>/dev/null
  [[ $had_u == 1 ]] && set -u
  if [[ "${CONDA_PREFIX:-}" != "$CONDA_ENVS_DIRS/$1" ]]; then
    # Last resort that always works: put the env's bin first on PATH.
    export PATH="$CONDA_ENVS_DIRS/$1/bin:$PATH" CONDA_PREFIX="$CONDA_ENVS_DIRS/$1"
  fi
  if [[ "$(command -v python)" != "$CONDA_ENVS_DIRS/$1/bin/python" ]]; then
    echo "error: activating '$1' failed (python is $(command -v python))" >&2
    return 1
  fi
  echo "env: $1 ($CONDA_PREFIX)"
}

free_port() {
  python3 - <<'PY'
import socket
s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()
PY
}

# start_comfy <port> <listen-addr> <output-dir>  -> sets COMFY_PID, waits until ready
# Startup normally takes ~2 min. It has occasionally hung silently while loading nodes (Nov 29, two
# nodes), so: wait up to COMFY_START_MIN (default 8) minutes, then dump every thread's Python stack into
# the log (python -X faulthandler + SIGABRT) and restart, up to COMFY_START_TRIES (default 3) times.
# COMFY_USER_DIR (optional): a private ComfyUI user directory (settings + its SQLite database) so headless
# jobs running at the same time don't share one database file on /scratch. The interactive UI leaves it
# unset and keeps the shared user directory (saved workflows, settings).
start_comfy() {
  local port="$1" listen="$2" outdir="$3" attempt
  local log="$REPO/slurm/logs/comfy-${SLURM_JOB_ID:-local}-${port}.log"
  local tries="${COMFY_START_TRIES:-3}" polls=$(( ${COMFY_START_MIN:-8} * 12 ))
  mkdir -p "$outdir"
  [[ -n "${COMFY_USER_DIR:-}" ]] && mkdir -p "$COMFY_USER_DIR" && echo "ComfyUI user dir: $COMFY_USER_DIR"
  for attempt in $(seq 1 "$tries"); do
    (
      activate comfyui
      cd "$COMFYUI_DIR"
      # Extra ComfyUI flags, e.g. COMFY_ARGS="--highvram" sbatch slurm/comfy_interactive.sbatch
      # shellcheck disable=SC2086
      exec python -X faulthandler main.py --listen "$listen" --port "$port" --disable-auto-launch \
        --output-directory "$outdir" --input-directory "$ANIMATE_ROOT/comfy_input" \
        ${COMFY_USER_DIR:+--user-directory "$COMFY_USER_DIR"} ${COMFY_ARGS:-}
    ) >> "$log" 2>&1 &
    COMFY_PID=$!
    export COMFY_PID
    echo "ComfyUI pid $COMFY_PID on $listen:$port, attempt $attempt/$tries (log slurm/logs/$(basename "$log"))"
    for _ in $(seq 1 "$polls"); do
      if curl -sf "http://127.0.0.1:${port}/system_stats" >/dev/null; then echo "ComfyUI ready"; return 0; fi
      if ! kill -0 "$COMFY_PID" 2>/dev/null; then echo "ComfyUI died; see log" >&2; return 1; fi
      sleep 5
    done
    echo "ComfyUI not ready after ${COMFY_START_MIN:-8} min (attempt $attempt); stack dump -> log, restarting" >&2
    echo "===== STACK DUMP: not ready after ${COMFY_START_MIN:-8} min (attempt $attempt) =====" >> "$log"
    kill -ABRT "$COMFY_PID" 2>/dev/null || true
    sleep 5
    kill -9 "$COMFY_PID" 2>/dev/null || true
    wait "$COMFY_PID" 2>/dev/null || true
  done
  echo "ComfyUI not ready after $tries attempts; see STACK DUMP in the log" >&2
  return 1
}
