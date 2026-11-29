# CLAUDE.md — handoff for the Sol session

Read `docs/design-doc.md` (what and why) and `docs/build-plan.md` (stories S0–S7) first.

## What this is
One ink drawing + motion prompt → video, using **Wan 2.2 I2V-A14B** with a style LoRA trained on
Baaz's standalone ink drawings, **on the low-noise expert only** (decided Nov 28; Wan 2.1 was the
original plan, see `docs/lora-strategies.md`). **The goal is impressive finished pieces** (that's
what the advisor cares about). The evaluation (Wan 2.2 base vs Wan 2.2 + LoRA, headline metric:
style drift across the clip) backs them up. LoRA trained by **~Nov 30, 2026**.

## Status by story (originally written Nov 17; see "Where things stand" for current state)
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

## Where things stand (Nov 28 2026)
**Working on Sol:**
- Envs, ComfyUI and musubi are set up under `/scratch/bjhaj/animate`.
- Weights downloaded: Wan 2.1 I2V bf16 (+ musubi .pth files), Wan 2.2 fp8 experts, Lightx2v 4-step LoRAs.
- ComfyUI UI via tunnel: `docs/comfy-on-sol.md`.
- Prep on 73 real drawings (phone photos; EXIF rotation handled).
- musubi training end to end. The Wan 2.1 debug run took 60 steps at 6.3 s/it on an A100; its LoRA
  loads in ComfyUI (480 patches, no key warnings).

**Lessons:**
- accelerate must use `configs/accelerate.yaml`: a stray `$HF_HOME/accelerate/default_config.yaml`
  with `use_cpu: true` put training on the CPU.
- The user's `HF_HOME` is `/scratch/bjhaj/hf`, set in their bashrc.

**Decision (Nov 28):** base model → **Wan 2.2**, style LoRA on the **low-noise expert only**
(timesteps 0–900). Why: Wan 2.1 turned motion prompts into camera drift, and a 60-step full-range
Wan 2.1 LoRA cut figure motion to about ¼. Evidence and details: `docs/lora-strategies.md`.

**Scope (Nov 29):** native Wan 2.2 I2V only. Low-noise-only LoRA on multi-frame synthetic clips. No
single-frame samples, no T2V training or transfer. High-noise expert untouched. Alternatives live under
Future work in the plan doc; don't spend time or GPU on them.

**Configs now default to Wan 2.2 low-noise** (`configs/train_base.yaml`: `i2v-A14B`, the fp16 low-noise
DiT, timesteps 0-900, `preserve_distribution_shape`, shift 3, no CLIP):
- `train_debug.yaml` (`wan22_debug`: 6 drawings, 17 frames, 100 steps, rank 16)
- `train_main.yaml` (`wan22_lo_r32`: 3000 steps, save every 250)
- `train_wan21_debug.yaml` only reproduces the Wan 2.1 motivating experiment.

**Next:**
1. `sbatch slurm/download_models.sh --wan22-train` (fp16 low-noise expert, 28.6 GB, filename verified).
2. `sbatch -t 0-04:00 slurm/train.sbatch configs/train_debug.yaml`, then check the LoRA loads on the low-noise
   branch in ComfyUI.
3. A/B with `slurm/ab_test.sbatch` (`animate.infer.ab_test`; usage in `docs/comfy-on-sol.md`): same seed,
   strength 0 vs 1, explore + final modes. Motion ratio ≥ 0.8 to pass.
4. Main run → checkpoint selection → eval → showcase.
5. `comfy/workflows/wan22_i2v.api.json` now has Lightx2v High/Low (bypassed when `lightx2v: false`) and
   "LoRA" on the low-noise branch, but it's hand-built and has **not been run on Sol yet**. If ComfyUI rejects it,
   re-export the official template (API format) and restore the node titles.

Other notes:
- The user drives Sol by hand and pastes output. There's no Claude session on Sol.
- Everything stays on `/scratch/bjhaj`.
- Output quality beats rigor.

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

## Wan 2.2 in ComfyUI
- For hand work, use the official template (UI → Browse Templates → Video → Wan 2.2 14B I2V). All its
  models, including the Lightx2v 4-step LoRAs, are on Sol.
- Prompts from the first zero-shot session are on the Mac in `~/applied_project/wan22_zeroshot/prompts.md`.
  Prompt wording matters a lot.
- The repo's `wan22_i2v.api.json` was hand-written and has no Lightx2v. Rebuild it from the template
  (next step 3 above).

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
