# CLAUDE.md — handoff for the Sol session

Read `docs/design-doc.md` (what and why) and `docs/build-plan.md` (stories S0–S7) first.

## What this is
One ink drawing + motion prompt → video, using Wan 2.1 I2V-14B with a style LoRA trained on Baaz's
standalone ink drawings. **The goal is impressive finished pieces** (that's what the advisor cares
about). The evaluation (base vs LoRA, headline metric: style drift across the clip) backs them up.
LoRA trained by **~Nov 30, 2026**.

## Status (written on a Mac, Nov 17 2026; 37 CPU tests pass)
| Story | Code | Verified locally | Still needs Sol |
|---|---|---|---|
| S0 scaffold | done | pytest, ruff | — |
| S1 Sol bootstrap | `slurm/setup_env.sh`, `download_models.sh`, `check_env.sbatch`, `comfy_interactive.sbatch` | bash syntax only | **everything**: run them, fix what breaks |
| S2 data prep | `data_prep/clean.py`, `normalize.py`, `split.py`, `prep.py` | synthetic scans | tune `configs/prep.yaml` against the QA sheet on **real scans** |
| S3 training data | `data_prep/warp_clips.py`, `build_dataset.py` | clips, TOML, captions | eyeball sample clips from real drawings |
| S4 inference | workflow JSON, `infer/workflow.py`, `comfy_client.py`, `run_batch.py`, `jobs.py`, `chain.py` | vs mock ComfyUI server | real ComfyUI; zero-shot motion check |
| S5 training | `train/train.py`, `val_renders.py` | dry-run command lines | **musubi flags**, debug run, LoRA loads in ComfyUI |
| S6 eval | `evaluation/*` | CPU metrics; DINOv2/CLIP/RAFT wrappers smoke-tested on CPU | run on real batches |
| S7 showcase | `infer/finalize.py`, `pick_sheet.py`, `chain.py`, `configs/infer_720p.yaml` | helpers | first finished piece |

## Where things stand on Sol (Nov 18 2026)
- Repo cloned to `/scratch/bjhaj/animate/repo`; `setup_env.sh` completed (envs `animate` + `comfyui`,
  musubi-tuner, ComfyUI under `/scratch/bjhaj/animate/tools`).
- Wan 2.2 weights downloaded with `--only-wan22` (2 fp8 experts, umT5 fp8, VAE). **Wan 2.1 weights not
  downloaded yet** (needed for LoRA training/S4-S5): `sbatch slurm/download_models.sh`.
- First ComfyUI start crashed: torch 2.6 too old for current ComfyUI (`comfy_kitchen` custom_op
  `infer_schema` error). Fix committed (comfyui env → torch 2.9.1 cu126); the existing env needs the
  manual upgrade: `source slurm/common.sh && activate comfyui && pip install torch==2.9.1
  torchvision==0.24.1 torchaudio==2.9.1 --extra-index-url https://download.pytorch.org/whl/cu126`.
- **Immediate goal:** a quick Wan 2.2 zero-shot one-shot in the ComfyUI UI
  (`sbatch slurm/comfy_interactive.sbatch`, tunnel from the laptop, built-in Wan 2.2 I2V template).
- `check_env.sbatch` has not been run. Login-node lessons: HF Xet downloads fail from Sol (disabled);
  Sol's mamba module sets `CONDA_ENVS_PATH` (unset in `common.sh`); GPU partition is `public`.
- The user wants everything on `/scratch/bjhaj`, and output quality (cool finished pieces) over rigor.

## Unverified assumptions — check these first, in this order
1. ✅ **Sol scheduler names, verified Nov 18:** partitions `public` (GPU, 7 d; `general` is private-owned nodes only since May 2026) / `htc` (default, 4 h),
   QOS `public`, `-G a100:1`, and `module load mamba` provides conda/mamba (`slurm/common.sh: load_mamba`
   tries it first). The user has two accounts (`grp_pturaga…` and a `class_cse…` one limited to QOS
   `class`); if a job is rejected for the account, `export SBATCH_ACCOUNT=<full grp_ account name>`.
2. **HF filenames** in `slurm/download_models.sh` (Comfy-Org/Wan_2.1_ComfyUI_repackaged, Wan-AI/Wan2.1-I2V-14B-480P).
3. **musubi-tuner CLI** (`src/animate/train/train.py`): script paths (`src/musubi_tuner/*.py` vs repo root
   — both handled), whether `wan_cache_latents.py` needs `--i2v` in addition to `--clip`, the
   `--network_module` value (`networks.lora_wan`), `--fp8_base` vs `--fp8_scaled`, and
   `convert_lora.py --target other`. Read musubi's `docs/wan.md` at the pinned commit and adjust.
   Use `python -m animate.train.train --config configs/train_debug.yaml --dry-run` to see the exact commands.
4. **Does ComfyUI need the LoRA converted?** If ComfyUI loads musubi's raw output, set
   `comfy.convert_lora: false`. Either way S5 is only done when the debug LoRA visibly changes output.
5. **ComfyUI node names/inputs** in `comfy/workflows/wan21_i2v_lora.api.json` (`WanImageToVideo`,
   `CLIPLoader type=wan`, `ModelSamplingSD3`). `check_env.sbatch` checks WanImageToVideo exists. Load
   the JSON in the UI, run once, then **Export (API)** over it — keep the node titles, the runner
   patches by title (`src/animate/infer/workflow.py:PARAMS`).
6. **Compute-node internet**: eval downloads DINOv2/CLIP/RAFT weights on first use. If GPU nodes are
   offline, pre-fetch on the login node with `HF_HOME` set the same (see `slurm/common.sh`).

## Wan 2.2 zero-shot (quick look, no training)
`comfy/workflows/wan22_i2v.api.json` + `configs/infer_wan22.yaml`: Wan 2.2 I2V-A14B with the two fp8
experts (high-noise first `switch_frac` of steps, low-noise the rest), mirroring ComfyUI's native
template. Base model only; the runner raises if a job asks for a LoRA. Weights:
`bash slurm/download_models.sh --only-wan22` (~30 GB; reuses the 2.1 text encoder + VAE).
Unverified: the Comfy-Org/Wan_2.2_ComfyUI_Repackaged filenames and the sampler defaults.
Quickest manual alternative: ComfyUI UI → Workflow → Browse Templates → Video → Wan 2.2 I2V.

## Everything on /scratch (user requirement)
All project files live under `/scratch/$USER/animate/` (= `/scratch/bjhaj/animate`), never `$HOME`:
`repo/` (this git clone), `tools/` (ComfyUI, musubi-tuner), `conda/` (envs + pkgs via `CONDA_ENVS_DIRS`/
`CONDA_PKGS_DIRS`), `cache/` (HF, torch, pip, triton), plus `data/ models/ runs/ outputs/ comfy_*`.
`slurm/common.sh` sets all of these; always `source slurm/common.sh` before working by hand, or conda
will create envs and caches in `~`. Don't add new paths that default to `$HOME`.

## Runbook
See README "Pipeline". Always `sbatch` from the repo root (`slurm/common.sh` uses `SLURM_SUBMIT_DIR`).
No heavy compute on login nodes: tests, `jobs.py`, `val_renders.py`, `pick_sheet.py` are fine there;
prep/train/infer/eval go through `slurm/`.

## Design decisions (don't undo without reason)
- **No stills in I2V training by default** (`data.include_stills: false`): a 1-frame clip is just the
  conditioning image. Warped clips (`warp_clips.py`) are the training signal; frame 0 is the exact
  drawing; every frame resamples the original once so ink stays crisp.
- **Same full prompt for base and LoRA** (`configs/infer.yaml: prompt_template`) so comparisons are fair.
- **Trigger token lives once**, in `configs/paths.yaml: trigger`.
- `normalize.orientation: auto` → portrait drawings get 480x832 instead of being shrunk onto 16:9.
- Split is **by drawing** and stable across re-runs; hand edits to the manifest survive.
- Runner encodes MP4 itself from PNG frames (no dependency on ComfyUI video nodes); PNG frames are
  what eval and chaining read.
- Optional third-party line-art motion data goes in via `data.extra_datasets` (dirs of mp4 + .txt
  captions **without** the trigger). Only if the zero-shot check shows weak motion on ink.

## Commands
- Tests: `pytest` · Lint: `ruff check .`
- Env: `source slurm/common.sh && activate animate`
