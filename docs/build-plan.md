# Plan: Build the ink-animation I2V pipeline (`animate/`)

## Context

The design doc (`Applied Project Design Doc — …md`, revised Nov 17, 2026) specifies a pipeline that takes one scanned ink drawing and a prompt and produces a video clip. It uses Wan 2.1 I2V-14B with a style LoRA trained on Baaz's standalone drawings, and runs on ASU Sol (Slurm, ComfyUI in interactive and headless modes). The headline deliverable is impressive finished pieces. The evaluation (base vs. LoRA, with style drift as the main metric) backs them up. The LoRA must be trained by about **Nov 30**. No code exists yet; the workspace holds only the doc.

## Where the code gets written: directly on Sol

The repo is created and developed at `~/animate` on Sol, not on the Mac. Before starting, copy this plan and the design doc to Sol (e.g. `scp` both into `~/animate/docs/`) so the Sol session has them.

On Sol, the split works like this:
- **Login node:** editing, `git`, `pytest`/`ruff` on small CPU tests, and `sbatch` submissions. No heavy compute (Sol policy).
- **GPU jobs** (`sbatch`, or a short `salloc` interactive session): everything that touches the models.

## One shot or stories? → Stories

Writing the code is fast. Verifying it is the bottleneck: most of it can only be proven by GPU jobs that wait in the Slurm queue. If it were written in one shot, bugs would show up together, deep in a 14B training run.

So the work is split into **8 stories, each ending at a checkpoint that can be verified.** They're written back to back, and each one is verified before moving on:
- **CPU-verifiable on the login node** (pytest + real scans): S0, S2, S3, S6, and the runner logic in S4.
- **GPU-verifiable** (a short Slurm job): S1, S4, S5, S7.

Critical path to Nov 30: **S0 → S1 → S4 (zero-shot check) → S5 (training).** S2, S3, and S6 are built while S1's downloads and queued jobs run.

## Key technical choices (made, not open)

- **Trainer: [musubi-tuner](https://github.com/kohya-ss/musubi-tuner)** (kohya). It supports Wan 2.1 I2V and Wan 2.2 LoRA, image and video datasets via a TOML config, and has a converter to ComfyUI LoRA format. `train/` wraps it, pinned to a commit. Rejected alternatives: DiffSynth-Studio, which is more research-y and has a weaker ComfyUI path, and ai-toolkit, which is good for 2.2 but adds a second toolchain.
- **Weights:** the Comfy-Org repackaged Wan 2.1 I2V files (DiT, umT5, CLIP-vision-h, VAE), which musubi-tuner also accepts. I'll check exact filenames against both projects' docs at implementation time.
- **Configs:** YAML loaded into dataclasses (one loader in `animate/common/config.py`). All paths resolve from a single `ANIMATE_ROOT` (default `/scratch/$USER/animate`), so tests can point it at a temp dir.
- **Environment:** a single conda env from `environment.yml` (via Sol's `mamba` module), used for both login-node tests and GPU jobs.

## Stories

### S0: Repo scaffold
`git init` at `~/animate`, the repo layout from the doc, `environment.yml`, `pyproject.toml` (package `animate`, pytest, ruff), the config loader, `configs/paths.yaml`, a README with a quickstart, and `.gitignore` (data, runs, outputs, weights). Optionally push to a private GitHub repo as an off-Sol backup.
**Done when:** `pytest` and `ruff check` pass on the login node.

### S1: Sol bootstrap *(Sol)*
`slurm/setup_env.sh` creates the conda env, installs ComfyUI (pinned) and musubi-tuner (pinned), and points ComfyUI's `extra_model_paths.yaml` at `/scratch/$USER/animate/models/`. `slurm/download_models.sh` downloads the weights. `slurm/check_env.sbatch` is a 5-minute GPU job that prints torch/CUDA/GPU info and verifies the weight files exist with the expected sizes. `slurm/comfy_interactive.sbatch` starts ComfyUI on a GPU node and prints the SSH tunnel command.
**Done when:** check_env passes on Sol and the ComfyUI UI opens through the tunnel.

### S2: Data prep
`data_prep/clean.py` crops to content, deskews, flattens paper to white, and levels ink to near-black. It writes two variants: grayscale (keeps wash and pressure) and binarized. `data_prep/normalize.py` pads to 16:9 and resizes to 832×480 and 1280×720 without distortion. `data_prep/manifest.py` writes a JSONL manifest (file, subject, medium, caption). Captions are filled in by hand, or later with a captioner. `data_prep/split.py` makes a seeded train/val/test split **by drawing**. A before/after contact sheet is produced for eyeballing.
**Done when:** unit tests on synthetic images pass, and the contact sheet from real sample scans looks right.

### S3: Training-data builder
`data_prep/stills.py` writes the image dataset. `data_prep/warp_clips.py` generates short clips (frame counts of 4n+1, which Wan requires) from each drawing using gentle motion: smoothly interpolated affine moves (pan, small rotate, scale, sway) and smooth flow-field "breathing" deformations. Ink stays crisp because each frame is resampled from the original, not from the previous frame. Captions add the trigger token (`baazink style, black ink drawing, …`). The builder emits the musubi-tuner dataset TOML. There is a stub hook for optional third-party line-art clips (MixamoLine240, etc.), to be built only if the S4 zero-shot check shows it's needed.
**Done when:** tests pass (frame count, sizes, no warp outside bounds) and sample clips look natural as MP4s.

### S4: ComfyUI workflow + headless batch runner *(local + Sol)*
- `comfy/workflows/wan21_i2v_lora.api.json` uses native nodes (UNETLoader → LoraLoaderModelOnly, CLIPLoader, CLIPVisionLoader/Encode, LoadImage, WanImageToVideo, KSampler, VAEDecode, video save), plus a matching UI-format JSON. I draft it, then re-export it from Sol's ComfyUI so node versions match.
- `infer/workflow.py` patches named inputs (image, prompt, seed, steps, cfg, frames, LoRA name and strength) into the API JSON by node title, not by brittle node ID.
- `infer/run_batch.py` reads a job list (JSONL: drawing, prompt, seed, overrides), POSTs to `/prompt`, polls `/history`, copies outputs to `outputs/<batch>/`, and is resumable (skips finished jobs).
- `infer/chain.py` handles long shots: it takes the last frame of a clip as the next start image, then joins the clips with ffmpeg.
- `slurm/infer_array.sbatch` is a job array; each task starts headless ComfyUI on its GPU and runs its shard of the job list.

**Done when:** runner tests pass against a mock ComfyUI HTTP server on the login node. On Sol, the **zero-shot motion check** (about 5 drawings × 3 prompts, LoRA strength 0) produces clips. The result decides whether to add motion data to S3.

### S5: LoRA training *(Sol)*
`train/train.py` takes a run config (YAML) and does the following: build the dataset TOML → cache latents → cache text-encoder outputs → `accelerate launch` musubi-tuner (rank, alpha, lr, steps, save-every-N, 480p, gradient checkpointing) → convert each checkpoint to ComfyUI format. `slurm/train.sbatch` covers 1–4 GPUs. `configs/train_debug.yaml` is a tiny run sized for a short partition. `train/val_renders.py` submits the fixed val drawing+prompt set to S4's runner for each checkpoint and builds a per-checkpoint contact sheet.
**Done when:** the debug run completes on Sol, **its LoRA loads and visibly changes output in ComfyUI** (the doc's early format check), and then the full run is submitted.

### S6: Evaluation
In `eval/`:
- **Style similarity:** DINOv2 embedding distance to the corpus, per frame.
- **Style drift:** the slope of that similarity over frame index (the headline metric).
- **Stroke statistics:** line width from a distance transform on the skeleton, ink density, and gray histogram, compared with the corpus by Wasserstein distance.
- **Motion amount:** RAFT optical flow from torchvision.
- **Prompt adherence:** CLIP text–frame score.
- **Flicker:** frame-to-frame line change.

Also: base-vs-LoRA side-by-side videos and contact sheets, a **blind-ranking page** (shuffled clips plus a hidden key file, scored afterward), and table and figure export to `report/`.
**Done when:** sanity tests on synthetic videos pass (a static clip gives motion ≈ 0; a style-shifted clip gives drift > 0), and it runs on the S4 zero-shot outputs.

### S7: Showcase pieces *(Sol)*
`infer/seed_sweep.py` renders N seeds per drawing and prompt at 720p and builds a pick-sheet. `infer/finalize.py` assembles the chosen takes: chaining, loop crossfade, frame-rate conform, and optional RIFE smoothing or upscaling for polish. `configs/final.yaml` holds the high-quality settings (more steps, 720p).
**Done when:** one finished piece is rendered end to end from a new drawing.

## Verification (overall)

- Login node: `pytest` (data prep, warps, workflow patching, runner against a mock server, metrics sanity) and `ruff`.
- GPU jobs, in order: `check_env` → zero-shot batch (S4) → debug training + LoRA-loads-in-ComfyUI (S5) → full training → val contact sheets → eval on held-out drawings (S6) → one finished piece (S7).
