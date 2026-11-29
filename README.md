# animate

One ink drawing + a motion prompt → a short animation that still looks hand-drawn.
Wan 2.1 I2V-14B with a style LoRA trained on the artist's own drawings, run on ASU Sol.

- Design doc: [docs/design-doc.md](docs/design-doc.md)
- Build plan (stories S0–S7): [docs/build-plan.md](docs/build-plan.md)
- Status, unverified assumptions, and the Sol runbook: [CLAUDE.md](CLAUDE.md)
- **ComfyUI on Sol (connect, start, view in the browser):** [docs/comfy-on-sol.md](docs/comfy-on-sol.md)
- LoRA strategies (style + motion), the Wan 2.2 decision and evidence: [docs/lora-strategies.md](docs/lora-strategies.md)
- **Current plan, Strategy A (Wan 2.2 low-noise style LoRA):** [docs/plan-strategy-a-style-lora.md](docs/plan-strategy-a-style-lora.md)

## Layout

```
configs/            YAML configs (paths, prep, train_*, infer*, eval) + prompts/
comfy/workflows/    ComfyUI API-format workflow (patched by node title)
src/animate/
  common/           config loader, image/video I/O, contact sheets
  data_prep/        scan cleanup, normalize, manifest/split, warped training clips, dataset TOML
  train/            musubi-tuner wrapper, val-render job lists
  infer/            ComfyUI client, batch runner, job lists, chaining, pick sheets, finalize
  evaluation/       metrics (style drift, strokes, motion, flicker, CLIP), side-by-sides, blind ranking
slurm/              setup, downloads, env check, prep, train, ComfyUI (interactive + batch), eval
tests/              CPU tests incl. a mock ComfyUI server
report/             tables/figures copied from eval runs
```

Data, weights, runs and outputs live under `ANIMATE_ROOT` (default `/scratch/$USER/animate`), never in git.

## Pipeline (on Sol, from the repo root)

Everything — code, tools, conda envs, caches, data — lives under `/scratch/$USER/animate/`:

```bash
mkdir -p /scratch/$USER/animate && git clone git@github.com:bjhaj/animate.git /scratch/$USER/animate/repo
cd /scratch/$USER/animate/repo
module load mamba
```

```bash
sbatch slurm/setup_env.sh                       # once: envs, musubi-tuner, ComfyUI
sbatch slurm/download_models.sh                 # once: ~100 GB of Wan weights
sbatch slurm/check_env.sbatch                   # gate: GPU, envs, weights, ComfyUI boot

# put scans in $ANIMATE_ROOT/data/raw/<subject>/*.png|jpg|tif
sbatch slurm/prep.sbatch                        # clean -> normalize -> manifest -> split -> QA sheet

# zero-shot motion check (base model only)
python -m animate.infer.jobs --split val --limit 5 --prompts configs/prompts/eval.yaml \
    --variant base --out jobs/zeroshot.jsonl
sbatch --array=0-1 slurm/infer_array.sbatch jobs/zeroshot.jsonl zeroshot

# same, on Wan 2.2 (zero-shot only): bash slurm/download_models.sh --only-wan22
python -m animate.infer.jobs --config configs/infer_wan22.yaml --split val --limit 5 \
    --prompts configs/prompts/eval.yaml --variant base --out jobs/zeroshot_wan22.jsonl
sbatch --array=0-1 slurm/infer_array.sbatch jobs/zeroshot_wan22.jsonl zeroshot_wan22 configs/infer_wan22.yaml

sbatch -t 0-04:00 slurm/train.sbatch configs/train_debug.yaml     # gate: LoRA trains + loads
sbatch slurm/train.sbatch configs/train_main.yaml

python -m animate.train.val_renders --run main_r32 --out jobs/val_main_r32.jsonl
sbatch --array=0-3 slurm/infer_array.sbatch jobs/val_main_r32.jsonl val_main_r32
python -m animate.infer.pick_sheet --batch-dir $ANIMATE_ROOT/outputs/val_main_r32

python -m animate.infer.jobs --split test --prompts configs/prompts/eval.yaml --variant base \
    --variant main_r32/main_r32-step00001500.safetensors --out jobs/eval_test.jsonl
sbatch --array=0-3 slurm/infer_array.sbatch jobs/eval_test.jsonl eval_test
sbatch slurm/eval.sbatch eval_test test_v1
```

## Dev

```bash
pip install -e ".[dev]"     # CPU-only is enough for tests
pytest && ruff check .
```
