# Applied Project Design Doc — Personalized Image-to-Video for Hand-Drawn Ink Animation

Nov 17, 2026 · @Baaz

> **Revision, Nov 17, 2026:** The project moved from keyframe inbetweening (first + last frame → video) to image-to-video (one drawing + a text prompt → video). The reason: the corpus is all standalone drawings, and I2V needs only one drawing per shot.
>
> **Revision, Nov 28, 2026:** The base model moved from Wan 2.1 I2V-14B to **Wan 2.2 I2V-A14B**, with the style LoRA trained on the **low-noise expert only**. Wan 2.1 turned complex motion prompts on ink drawings into camera drift instead of figure motion, and a 60-step Wan 2.1 LoRA trained on our synthetic clips cut figure motion to about a quarter. Details: `docs/lora-strategies.md`.

## Overview

I will build a drawing-to-animation pipeline. I draw a single pose in ink and write a short prompt for the motion. A video diffusion model, adapted on my own drawings, animates it, and the whole clip should look like I drew it.

The core claim to test: a general image-to-video model, once adapted on a small set of one artist's drawings, holds that artist's line quality across a generated clip better than the same model used as is. The base model tends to drift toward generic line art as a clip goes on.

**What matters most is the output.** The headline deliverable is polished, striking animated pieces that look like hand-drawn ink and are worth showing off. The pipeline and evaluation exist to make those pieces good and to back them up in the report.

Deliverables for CSE 593, chaired by Dr. Pavan Turaga:

1. A set of finished animated pieces made from new drawings, the showcase of the project.
2. A working pipeline on Sol, from a scanned drawing and a prompt to a finished animation clip.
3. An adapted model checkpoint (LoRA weights) trained on the drawing corpus.
4. An evaluation comparing the adapted model with the base model.
5. The applied project report and the defense presentation.

The drawings are collected. What remains is the build: data prep, training, inference, evaluation.

## Scope and non-goals

**In scope**

- Animating a single drawing from a text prompt. Longer shots chain clips, with each clip starting from the last frame of the one before.
- Black-ink line work on a light ground, matching the collected corpus.
- Adapting an existing open-weight video model. We do not pretrain one.
- Batch inference on Sol through scripts. A notebook or simple CLI is enough.

**Non-goals**

- Inbetweening between fixed keyframes, and exact control over the end pose. This was the original plan; it was dropped on Nov 17, 2026.
- Colorization, backgrounds, compositing, and sound.
- An interactive app or real-time generation.
- Training a video model from scratch, or full fine-tuning of every weight.
- Animating other artists' work. Generalization is a nice-to-have, not a requirement.

## System architecture

The system has one training path and one inference path, and both run on Sol. The only manual steps are drawing, scanning, and writing prompts.

&#91;embedded content: pipeline · training, inference, evaluation\] *(needs updating for I2V: a single drawing + prompt goes in, not a keyframe pair)*

Training runs once per experiment and outputs a small LoRA file. Inference loads the frozen base model plus that LoRA and animates any new drawing from a prompt. For a shot longer than one generation, use the last frame of each clip as the start image of the next, then join the outputs.

**Inference approach: one ComfyUI workflow, two modes.** I tune settings interactively in ComfyUI. Then the same workflow, saved as JSON, runs headless in Slurm batch jobs for larger sets.

| Mode | Used for | How it runs |
| --- | --- | --- |
| Interactive (ComfyUI UI) | Refining configs: LoRA strength, steps, CFG, frame count, prompt wording, seed | ComfyUI on a Sol GPU node, opened through an SSH tunnel. Variations are queued and run one after another |
| Batch (Slurm) | Fixed sets, e.g. a selection of \~20 drawings or the full eval set | The tuned workflow is exported in API format. A Slurm job array starts one headless ComfyUI per GPU, and a script reads a job list (drawing + prompt + seed) and submits one job per row |

The tuned workflow JSON is committed to `comfy/workflows/`, so batch runs use exactly the settings I chose interactively. One ComfyUI process runs one job at a time, so batch parallelism comes from running more GPUs, not from ComfyUI itself. Seeds are fixed in the batch runs so results can be reproduced.

## Data

The corpus is collected, and it is all **standalone drawings** (no drawn sequences). Prep has to turn it into clean, uniform frames and training clips the model can learn from.

**Prep steps**

1. Digitize: scan or export every drawing at one fixed DPI. Keep the raw files untouched in `data/raw/`.
2. Clean: crop, deskew, normalize paper tone to white, and threshold or level so ink reads as near-black. Keep a grayscale copy too, because ink wash and pressure live in the gray values.
3. Normalize size: pad to the base model's aspect ratio (16:9 for Wan) and resize without distorting the drawing.
4. Tag: write a manifest (CSV or JSONL) with file, subject, medium, and a short caption.
5. Build training examples (below), then make a fixed train / val / test split by **drawing**. A drawing and every clip made from it go in the same split, so test drawings are never seen in training.

**Training examples**

| Source | Training signal | What the model learns |
| --- | --- | --- |
| My drawings as stills | Each drawing as a one-frame clip, captioned with the trigger token | My line style |
| My drawings, synthetically warped | Short clips made by gently moving a drawing (small affine or flow-based moves), with the trigger token | My line style *while things move*. Without these, a LoRA trained only on stills learns that nothing moves, and outputs freeze |
| Line-art animation clips (optional) | Public line-art animation datasets, e.g. MixamoLine240, ATD-12K, Sakuga-42M, with a generic caption (no trigger token) | How line art moves. Added only if the zero-shot test (below) shows the base model's motion on ink is weak. Check each dataset's license first |

**Zero-shot motion check first.** Before building the motion-data pipeline, run base Wan I2V on a few of my drawings with a handful of prompts. If motion on ink line art looks fine, train on my drawings only. If it is mushy or the model ignores the prompt, add the line-art clips.

**Eval set.** Hold out a set of drawings (aim for 15–20 across subjects), each with a fixed list of 3–5 motion prompts, from simple ("slowly turns her head left") to large ("jumps and lands"). Because I2V has no single correct output, we don't need hand-drawn ground-truth sequences.

## Model

**Decision (Nov 28):** adapt **Wan 2.2 I2V-A14B** with a LoRA on its **low-noise expert only**. The same model used zero-shot is the main baseline. (The original plan was Wan 2.1 I2V-14B; see the revision note and `docs/lora-strategies.md`.)

| Option | What it is | Why it matters here | Role |
| --- | --- | --- | --- |
| [Wan 2.2 I2V-A14B](https://www.runcomfy.com/trainer/ai-toolkit/wan-2-2-i2v-14b-lora-training) | Two-expert image-to-video model: a high-noise expert (layout, motion) and a low-noise expert (detail) | Follows complex motion prompts on ink drawings; the expert split lets a style LoRA leave motion untouched | **Main model; style LoRA on the low-noise expert; zero-shot as baseline** |
| Wan 2.1 I2V-14B (Alibaba Tongyi Wanxiang) | Single-model image-to-video, Apache 2.0, 480p and 720p | Original choice. In tests it turned complex motion prompts into camera drift, and a LoRA on it damped motion. | **Dropped (Nov 28); kept as the motivating experiment** |
| Wan 2.2 TI2V-5B | Smaller text-and-image-to-video model | Much cheaper to train and run | Fallback if 14B is too slow on Sol |
| HunyuanVideo-I2V | Image-to-video on a different backbone | Same LoRA recipe, different model | Fallback if Wan training stalls |

**Related work.** [ToonCrafter](https://arxiv.org/abs/2405.17933) and [ToonComposer](https://arxiv.org/html/2508.10881v1) work on keyframe-based cartoon inbetweening. They're worth citing as the more controllable alternative this project chose not to pursue.

**Adaptation plan**

- LoRA on the attention and linear layers of the Wan 2.2 **low-noise expert only**, trained on timesteps 0–900 (Wan 2.2's official I2V split). The high-noise expert, which decides motion, stays untouched, as do the VAE and text encoder.
- Rank 16 to 32 to start. Smaller is safer with a small corpus because it overfits less.
- Prompts have a trigger token plus the motion, e.g. "baazink style, black ink drawing, she turns her head left". Style turns on through the trigger token and the LoRA, and motion comes from the rest of the prompt.
- Save a checkpoint every N steps and render a fixed set of val drawing + prompt pairs at each one. Watch both line quality and motion, so we catch overfitting and frozen motion.
- If the 14B model is too slow on available GPUs, train at 480p and infer at 720p, or move to TI2V-5B.

**Why Wan 2.2, low-noise only.** Wan 2.2 I2V-A14B splits denoising between a high-noise expert (layout and motion, timesteps 900–1000 for I2V) and a low-noise expert (fine detail, 0–900). Line quality is fine detail, so the style LoRA goes on the low-noise expert only. That costs the same as one Wan 2.1 run, and it can't damp motion, because it never touches the expert that makes motion. A separate motion LoRA (self-distillation or self-filmed line-art footage, `docs/lora-strategies.md`) would go on the high-noise expert if needed.

## Where it runs

All training and batch inference run on **Sol**, ASU's supercomputer. Code lives in one Git repo. Data and checkpoints live on Sol storage, never in Git.

**Compute**

- Training: 1 to 4 large-memory GPUs (A100 or H100 class, whichever Sol partition you can get) per LoRA run, submitted as Slurm batch jobs.
- Inference and evaluation: single-GPU Slurm jobs, one per batch of drawing + prompt pairs.
- Interactive debugging: a short interactive GPU session or a Sol Jupyter session, for small tests only.

**ComfyUI setup on Sol.** One ComfyUI install lives in the conda env, with its model folders pointed at `/scratch/$USER/animate/models/`. The interactive and batch modes both use it (see System architecture). Start from ComfyUI's native Wan 2.2 I2V workflow (with the Lightx2v 4-step LoRAs) and add a LoRA loader on the low-noise branch only. Before the first full training run, load a test LoRA checkpoint in ComfyUI to make sure its format loads.

**Storage layout on Sol**

| Path | Holds | Notes |
| --- | --- | --- |
| `~/animate/` (home) | Git repo: code, configs, Slurm scripts | Small; backed up |
| `/scratch/$USER/animate/data/` | `raw/`, `clean/`, `clips/`, manifests, eval prompt lists | Back up raw scans elsewhere too; scratch can be purged |
| `/scratch/$USER/animate/models/` | Base weights (Wan I2V; optional motion datasets) | Download once |
| `/scratch/$USER/animate/runs/<run-id>/` | LoRA checkpoints, val renders, logs | One folder per run |
| `/scratch/$USER/animate/outputs/` | Final clips and evaluation results | Copy finals off Sol |

**Environment:** one conda or mamba env (Python, PyTorch with CUDA, diffusers, accelerate, ffmpeg), pinned in `environment.yml`. Track runs with Weights & Biases or plain CSV logs.

**Repo structure**

```
animate/
  configs/          # one YAML per training or eval run
  data_prep/        # scan cleanup, normalization, manifest, warp-clip builder, optional motion-data loader
  train/            # LoRA training entry point (wraps the Wan training framework)
  comfy/workflows/  # ComfyUI workflow JSON (UI + API format), versioned
  infer/            # batch runner: submits drawing + prompt jobs to headless ComfyUI; chaining for long shots
  eval/             # metrics + side-by-side contact sheets
  slurm/            # sbatch scripts for prep, train, ComfyUI sessions, batch infer, eval
  report/           # figures and tables for the write-up
```

## Evaluation

The main test: on held-out drawings, run each method with the same prompts and seeds. Then measure how well each clip keeps my line from the first frame to the last, and whether it still moves the way the prompt asks.

**Methods compared**

1. Wan 2.2 I2V-A14B, zero-shot (LoRA strength 0)
2. Wan 2.2 I2V-A14B + my low-noise style LoRA (ours)
3. Motivating experiment, not a full comparison: Wan 2.1 I2V on the same drawings and prompts with matched framing, showing camera drift where Wan 2.2 produces figure motion

**Metrics**

| Metric | Measures | Note |
| --- | --- | --- |
| Style similarity (CLIP or DINO embedding distance to my corpus) | Does each frame look like my hand? | Per frame, averaged per clip |
| Style drift | Does the style hold or fade over the clip? | Style similarity plotted against frame index; report the slope. This is the headline metric |
| Stroke statistics | Line width, ink density, and gray-value histograms compared with my corpus | A lower-level check that doesn't depend on an embedding model |
| Motion amount (mean optical flow) | Does it actually move? | Catches the frozen-motion failure of a style LoRA |
| Prompt adherence (CLIP text–video score, plus my judgment) | Does it do the motion asked for? | Makes sure the LoRA doesn't trade motion control for style |
| Temporal flicker (frame-to-frame line change) | Is the line stable or does it boil? | Some boil is fine in ink animation, so report it, don't minimize it |
| My own blind ranking | Artist judgment | Shuffle clips from all methods; rank them without knowing which is which |

**Ablations, if time allows:** LoRA rank (16 vs 32), corpus size (half vs all), training data (stills only vs stills + warps vs + line-art motion clips), and drift across chained clips (base vs LoRA).

## Future work

The current pipeline stays within Wan 2.2 I2V-A14B: a low-noise-only LoRA on multi-frame synthetic clips, with the high-noise expert's pretrained weights preserved and no single-frame training samples. Possible next directions:

- Training a **T2V low-noise style LoRA on the original still drawings** and transferring it to the I2V
  low-noise expert.
- **Modified I2V conditioning strategies** that prevent trivial reconstruction shortcuts (so that
  single images could become useful training samples).
- **Separate high-noise LoRA training** for structural artistic style or articulated motion (e.g.
  Strategies B and C in `docs/lora-strategies.md`).
- Training on **genuinely articulated animation sequences**.

These are alternatives to investigate **only if the results of the current experiments justify
them**. No implementation time or GPU resources are allocated to them now.

## Timeline

The schedule is tight. The LoRA has to be trained by about Nov 30 to leave a week for evaluation, the final pieces, and the report.

&#91;embedded content: project timeline · 6 workstreams, 1 milestone\] *(needs updating: drawing held-out test sequences is no longer needed; add the zero-shot motion check and writing the eval prompt set)*

These are target dates, not official ones. The Thanksgiving week (Nov 26) is a good time for long training jobs, because the Sol queue may be shorter. If training slips, cut the ablations first, then trim the evaluation to the base-vs-LoRA comparison. Protect the time for the final pieces.

## Risks and open decisions

**Risks**

| Risk | Fallback |
| --- | --- |
| Very little calendar time before the end of the Fall B session | Lock the scope to the final pieces plus the base-vs-LoRA comparison; ablations go only if time allows |
| The final pieces don't look impressive enough | Choose the strongest drawings and most striking motions early, refine them interactively in ComfyUI, and start the final pieces as soon as a usable checkpoint exists rather than waiting for the last one |
| Wan 14B LoRA is too slow or memory-heavy on available Sol GPUs | Train at 480p, use gradient checkpointing, or switch to Wan 2.2 TI2V-5B or HunyuanVideo-I2V |
| Sol queue waits delay runs | Submit long jobs early and overnight; keep a small debug config that fits short partitions |
| A LoRA trained on stills freezes motion | **Seen on Wan 2.1** (60-step LoRA: figure motion cut to ~¼). Mitigated by training only Wan 2.2's low-noise expert; watch the motion-amount metric on val renders |
| Base motion on ink line art is mushy, or prompts are ignored | Add line-art animation clips to training; simplify prompts |
| Style drifts across chained clips | Keep clips shorter; consider re-anchoring with a fresh drawing mid-shot |
| The LoRA overfits a small corpus | Lower rank, fewer steps, and choose the checkpoint from val renders |

**Open decisions**

- [x] Do any drawings form sequences? **No, all standalone.** This led to the I2V pivot.
- [ ] How many drawings are in the corpus
- [ ] Whether to add third-party line-art motion data (decide after the zero-shot motion check)
- [ ] The eval drawing set and its prompt list
- [ ] Scan resolution and whether to train on binarized or grayscale ink
- [ ] Which Sol GPU partition and allocation the training runs will use
- [ ] The exact end date of the session and when the report and defense are due, confirmed with Dr. Turaga
- [ ] Whether the final pieces are short loops or one longer animated piece
