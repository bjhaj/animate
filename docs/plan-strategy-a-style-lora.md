# Plan: Strategy A, a Wan 2.2 low-noise style LoRA

This plan executes **Strategy A** from [`lora-strategies.md`](lora-strategies.md), which also covers the
motion strategies (B: self-distillation, C: self-filmed line-art footage) and the evidence behind the
Wan 2.2 decision.

Nov 28 2026. Deadline for a trained LoRA: **Nov 30 2026**.
Related docs: `docs/design-doc.md` (the project), `docs/lora-strategies.md` (evidence and the other
strategies), `docs/comfy-on-sol.md` (running ComfyUI on Sol).

**In one paragraph:** we train a style LoRA on Wan 2.2 I2V-A14B's **low-noise expert only**, using
synthetic clips made from the artist's 73 ink drawings. Wan 2.2 splits generation between a high-noise
expert that decides layout and motion and a low-noise expert that renders detail. Training only the
detail expert teaches the model the artist's strokes and hatching while leaving Wan 2.2's motion
untouched. An earlier LoRA on Wan 2.1, which has no such split, cut figure motion to about a quarter
after only 60 steps. We verify the approach with a short debug run and an A/B test, run the full
training, pick the best checkpoint by measuring both style and motion, then render the showcase pieces.

---

## 1. Goal

Turn **one ink drawing + a text motion prompt into a short video that still looks hand-drawn by the
artist**. Finished, impressive pieces matter more than research rigor (the advisor's priority). A
base-vs-LoRA comparison backs up the claim that the LoRA holds the artist's line better across the clip.

**Central hypothesis (to be validated empirically):** restricting adaptation to Wan 2.2's low-noise
expert lets the LoRA learn the artist's style while minimizing interference with the pretrained motion
generation of the high-noise expert.

**Scope (decided Nov 29):** the whole pipeline stays within **Wan 2.2 I2V-A14B**. Native I2V, low-noise
only, multi-frame synthetic clips. Getting and evaluating a usable native I2V low-noise LoRA comes
before anything else. Alternatives are listed under §11 Future work.

**Success means:**
1. Clips where the figure moves as the prompt describes (walking, wind in cloth, collapsing…), not just
   camera drift.
2. Line quality (stroke weight, hatching, grain) that matches the artist's drawings to the last frame.
3. A few showcase pieces rendered at final quality.

## 2. Background and evidence so far

### Corpus
- **73 drawings**, black ink on paper: hatched, gestural, mostly elderly or worn figures (beggars,
  wanderers, figures with canes and sacks). All standalone; there are no drawn animation sequences.
- Captured as **iPhone photos** (HEIC → JPEG), not scans. Prep (`src/animate/data_prep/`) flattens the
  paper to white, levels the ink, crops, and pads to 832×480 / 480×832 (portrait drawings get portrait canvases).
- Split by drawing: about 75% train, 10% val, 15% test (seeded and stable).
- Known imperfections, accepted to keep preprocessing light: a few spiral-binding marks or notebook edges at image
  borders; two sunlit photos excluded.

### What we tried and learned (details in `docs/lora-strategies.md`)
1. **Wan 2.2 I2V-A14B zero-shot** (ComfyUI official template, Lightx2v 4-step, 640×640, 81 frames):
   real figure motion, and the ink holds reasonably. Prompt wording matters a lot.
2. **Wan 2.1 I2V-14B zero-shot**: turned motion prompts into **camera drift**. A side-on walk prompt
   gave a ~92 px downward camera tilt with slight arm movement, and no walking. Caveat: worse framing
   (torso crop at 832×480) and a different sampler setup than the Wan 2.2 runs.
3. **A Wan 2.1 debug LoRA trained on our synthetic clips damped motion fast**. After 60 steps on 12 clips, all
   timesteps, rank 16, at strength 1.0 against 0 (same seed): figure motion fell to **about ¼** (0.05 vs 0.18
   mean residual frame difference after removing global shift) and camera drift halved (45 vs 92 px).
4. Infrastructure is proven: musubi-tuner trains on Sol A100-80GB (6.3 s/it at 17 frames, Wan 2.1), and its
   LoRA output loads in ComfyUI directly (480/480 modules matched, no key warnings).

### Why the synthetic training clips are a problem
Training clips come from `data_prep/warp_clips.py`. Each one is a single drawing moved rigidly or smoothly
**as a whole**:

| Motion | Size |
|---|---|
| pan | 2–5% of the short side |
| rotate | 1–3° |
| zoom | a few % |
| sway | 1–2.5° about a pivot |
| breathe | 0.4–1% smooth displacement |
| combo | sway + breathe |

Each frame is resampled from the original, so the lines stay crisp. These clips teach the line style but
contain **no articulated motion**. A LoRA trained on them across all timesteps learns that "ink
drawings barely move, or the camera slides". That is what result 3 showed.

## 3. Decisions (made)

| # | Decision | Rationale |
|---|---|---|
| D1 | Base model = **Wan 2.2 I2V-A14B** (not Wan 2.1) | Wan 2.2 follows motion prompts on ink drawings; Wan 2.1 didn't. One base model also makes the comparison a single model. |
| D2 | Style LoRA on the **low-noise expert only**, timesteps **0–900**, `--preserve_distribution_shape` | Wan 2.2 splits I2V denoising at t=900: the high-noise expert (900–1000) sets layout and motion, the low-noise expert (0–900) renders detail. A LoRA that only touches the low-noise expert **can't damp motion by construction**, and line quality is a detail-level property. 0–900 is musubi's documented range for Wan 2.2 I2V low-noise training. |
| D3 | Training flow shift **3** (not 5) | With musubi's shift sampling restricted to 0–900, shift 3 puts ~28% of samples in 0–600 (where strokes and hatching form) against ~16% for shift 5, which spends ~43% in 800–900. musubi notes training shift needn't match inference (Wan 2.2 I2V inference uses 5). |
| D4 | **Explore with Lightx2v 4-step, render finals at ~20 steps without it**; test the LoRA both ways | Lightx2v is a distillation LoRA on both experts: 4 steps, CFG 1. It is fast but ignores the negative prompt at CFG 1 and tends to flatten fine texture. Our LoRA is trained against the plain low-noise expert, so it runs as trained without Lightx2v. Whether it survives stacking with Lightx2v is an open empirical question. |
| D5 | **The high-noise expert keeps its pretrained weights.** Motion LoRAs (self-distillation, self-filmed line-art footage) are future work only (§11) | Keeps style and motion separable and tests the central hypothesis cleanly. |
| D6 | Wan 2.1 is dropped except as the **motivating experiment** in the report | See §2. |
| D7 | **No single-frame I2V training samples** (`include_stills: false`); multi-frame synthetic clips only | With I2V, a single frame is also the clean conditioning frame. Training on it offers a reconstruction shortcut (copy the condition) and gives no cross-frame supervision. |
| D8 | **Stay within Wan 2.2 I2V.** No T2V training and no T2V-to-I2V LoRA transfer at this stage | Keep one native pipeline; transfer is future work (§11). |

## 4. Technical setup

### Hardware and software
- ASU Sol, Slurm. GPU partition `public`, QOS `public`, `-G a100:1` (A100-SXM4-80GB). Jobs are
  submitted from the repo root (`/scratch/bjhaj/animate/repo`).
- musubi-tuner (kohya-ss, pinned commit in `slurm/versions.lock`), torch 2.6 cu124 (training env).
- ComfyUI (recent master), torch 2.9.1 cu126 (separate env).
- accelerate is launched with the repo's `configs/accelerate.yaml`. A stray user default config once
  forced CPU training.

### Weights
| Purpose | File | Status |
|---|---|---|
| Inference, both experts | `wan2.2_i2v_{high,low}_noise_14B_fp8_scaled.safetensors` (Comfy-Org repackaged) | on Sol |
| Inference speedup | `wan2.2_i2v_lightx2v_4steps_lora_v1_{high,low}_noise.safetensors` | on Sol |
| **Training DiT** | **Wan 2.2 I2V low-noise expert, fp16** (~28 GB) | **to download.** musubi doesn't support training on fp8_scaled checkpoints; it trains on fp16/bf16 with `--fp8_base`. Expected file: `split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp16.safetensors` in `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` (**filename unverified**) |
| VAE (training) | `Wan2.1_VAE.pth`. Wan 2.2 A14B uses the Wan 2.1 VAE (the 5B model uses a different VAE) | on Sol |
| Text encoder (training) | `models_t5_umt5-xxl-enc-bf16.pth` | on Sol |
| CLIP vision | **not used** by Wan 2.2 I2V | — |

### Training data
- Train-split drawings, **4 clips per drawing**, **33 frames @ 16 fps** (4n+1), 480p area bucket,
  grayscale variant. Roughly 55 drawings → ~220 clips.
- Motion mix: today `pan 1, rotate 1, zoom 1, sway 1, breathe 2, boil 0, combo 1`.
  **Proposed change (P1):** lower the camera-only motions (pan, zoom, rotate) and turn on `boil` (subtle
  line jitter with holds, which reads as hand-drawn). This matters less under D2, but the low-noise expert
  still sees temporal consistency (see risk R3).
- Captions: `baazink style, black ink drawing, {caption}, {motion description}`. Per-drawing captions
  are mostly empty, so the caption is effectively trigger + motion text.

### Training command (musubi), changes from the current repo
```
wan_cache_latents.py --dataset_config … --vae Wan2.1_VAE.pth --i2v          # no --clip for Wan 2.2
wan_cache_text_encoder_outputs.py --dataset_config … --t5 … --batch_size 16
accelerate launch --config_file configs/accelerate.yaml … wan_train_network.py \
  --task i2v-A14B --dit <low_noise_fp16> \
  --min_timestep 0 --max_timestep 900 --preserve_distribution_shape \
  --timestep_sampling shift --discrete_flow_shift 3.0 \
  --network_module networks.lora_wan --network_dim 32 --network_alpha 16 \
  --optimizer_type adamw8bit --learning_rate 1e-4 \
  --max_train_steps 3000 --save_every_n_steps 250 \
  --mixed_precision bf16 --fp8_base --gradient_checkpointing --sdpa --seed 42
```
- ~3000 steps over ~220 clips is about 14 epochs. Estimated **10–14 h** (extrapolated from the 6.3 s/it at
  17 frames; 33 frames is roughly 2× tokens).
- Open: whether `--force_v2_1_time_embedding` (musubi option, said to cut VRAM for Wan 2.2) is needed or
  advisable.

### Inference (ComfyUI)
- **Official Wan 2.2 14B I2V template**, with a `LoraLoaderModelOnly` inserted **on the low-noise branch
  only** (after the Lightx2v low-noise LoRA when it's used).
- Two render modes, kept fixed for all comparisons:
  - **Explore:** Lightx2v 4-step, CFG 1, steps split 2/2.
  - **Final:** no Lightx2v, ~20 steps, CFG ~3.5, split 10/10.
- Aspect ratio matches the drawing (480×832 portrait / 832×480 landscape; 640×640 square for
  exploration). 81 frames @ 16 fps.
- The repo's hand-written `comfy/workflows/wan22_i2v.api.json` gets rebuilt from the official template
  (Export → API, keeping node titles the batch runner patches), with the LoRA slot and Lightx2v toggles.
  The headless batch runner (`src/animate/infer/`) needs a small change: it currently refuses LoRAs
  for Wan 2.2.

## 5. Execution plan

| Step | What | Where | Est. time | Exit criterion |
|---|---|---|---|---|
| 1 | Download the fp16 low-noise expert; verify filename and size | Sol (htc job) | ~20 min | File present; size ~28 GB |
| 2 | Code and config: `train_wan22_debug.yaml`, `train_wan22_main.yaml` (task, DiT, timesteps, shift 3, no CLIP in caching); P1 motion mix; tests; dry run | Mac → git | ~1 h | Dry-run commands match §4 |
| 3 | Rebuild the Wan 2.2 workflow (template + low-noise LoRA slot + Lightx2v toggles + MP4 output) | ComfyUI UI → git | ~30 min | Loads with no missing nodes; renders a clip |
| 4 | **Debug run**: 6 drawings, 17 frames, 60–100 steps, rank 16 | Sol GPU | ~15–20 min + queue | Completes; LoRA loads on the low-noise branch with no `lora key not loaded` |
| 5 | **A/B on the debug LoRA**: 2–3 drawings × 1–2 motion prompts × strength {0, 1.0} × same seed; explore mode, plus one final-mode pair | ComfyUI or batch runner | ~1 h | Motion ratio (§6) ≥ 0.8; LoRA visibly changes line texture |
| 6 | **Main run** (3000 steps, checkpoints every 250) | Sol GPU | 10–14 h | Completes, or yields usable intermediate checkpoints |
| 7 | **Checkpoint selection**: val drawings × 3 prompts × checkpoints {1000, 1500, 2000, 2500, 3000} × strengths {0, 0.7, 1.0}, fixed seeds | batch runner (headless) | 2–4 GPU-h | Pick the checkpoint/strength with the best style metrics and motion ratio ≥ 0.8 |
| 8 | **Evaluation** on test drawings: base vs LoRA (and the Wan 2.1 motivating rerun, §7) | batch runner + `evaluation/` | ~3 GPU-h | Tables and figures for the report |
| 9 | **Showcase pieces**: pick drawings and prompts, seed sweeps, final mode, optional chaining/looping/upscale | ComfyUI + `infer/finalize.py` | ongoing | 3–5 finished pieces |

Steps 1–3 can run in parallel. If step 5 fails (motion ratio < 0.8, or no style effect), see §8 before step 6.

## 6. Measurement

All comparisons use the **same drawing, prompt, negative, seed, resolution, length and render mode**,
and change one thing at a time.

### Motion (to check we don't damp it)
- **Camera drift:** global translation between frame 0 and frame t (phase correlation).
- **Figure motion:** mean absolute frame difference that remains after removing the global
  shift. Optionally RAFT optical flow (median and 90th-percentile magnitude; spread across the frame
  means articulated motion, uniform flow means a camera move).
- **Motion ratio** = figure motion (LoRA) / figure motion (base). Target **≥ 0.8**.

### Style (to check the LoRA helps)
- **Style similarity:** DINOv2 embedding similarity of each frame to the artist's corpus.
- **Style drift (headline):** slope of style similarity against frame index. LoRA should drift less
  than base.
- **Stroke statistics:** stroke width (distance transform on the skeleton), ink density, gray histogram,
  each compared to the corpus with Wasserstein distance.
- **Prompt adherence:** CLIP text–frame score (sanity check only).
- **Human check:** a blind ranking page (shuffled base/LoRA pairs, key hidden) for the artist and possibly the advisor.

Code exists in `src/animate/evaluation/` (metrics, model wrappers, blind ranking). It has been tested on CPU
and on synthetic data, but **not yet on real outputs**.

## 7. The report's motivating experiment (Wan 2.1 vs Wan 2.2)
Make the §2 observation fair before reporting it:
- 3–5 drawings × 2–3 motion prompts, **matched framing** (480×832 portrait), 81 frames, fixed seeds.
- Wan 2.1 (official template settings) against Wan 2.2 (final mode, no Lightx2v, to avoid confounding).
- Report camera drift and figure motion per clip, plus a side-by-side figure.
- Claim if it holds: *Wan 2.1 I2V largely converts complex motion prompts on ink drawings into camera
  motion; Wan 2.2's high-noise expert produces figure motion.*

## 8. Risks and mitigations

| # | Risk | Signal | Mitigation |
|---|---|---|---|
| R1 | **Style effect too weak** with low-noise only, or I2V conditioning already preserves style so the LoRA adds little (threatens the core claim) | Step 5/7: style metrics ≈ base; no visible change | More steps / higher rank; widen to 0–950; strengthen captions; accept and reframe the claim around drift late in clips. (Stills and T2V transfer are *not* mitigations here; see D7/D8 and §11.) Check *where* base drifts: if base holds style anyway, the LoRA's value is late-clip drift and Lightx2v-induced flattening. |
| R2 | **Lightx2v + our LoRA stack badly** (style washed out or artifacts) | Explore-mode A/B differs from final-mode A/B | Render finals without Lightx2v (already the plan); explore at 20 steps if needed. |
| R3 | **Low-noise expert learns temporal stillness of detail** (cloth flutter, line boil smoothed away) | Motion ratio < 0.8 in local regions; fine motion looks "pasted" | P1 motion mix (more boil, fewer rigid moves); lower strength; earlier checkpoint. |
| R4 | **Overfitting** a small corpus (73 drawings): the LoRA reproduces specific drawings or textures | Val renders converge to training drawings; hatching appears where it shouldn't | Checkpoint selection (§5 step 7); lower rank/steps. |
| R5 | fp16 low-noise filename or repo wrong | Download fails | Find the correct file in the HF repo listing; or use Wan-AI official weights (diffusers sharded) if musubi accepts them. |
| R6 | Wan 2.2 LoRA format not loaded by ComfyUI | `lora key not loaded` | musubi `convert_lora.py`; verified in step 4 before the main run. |
| R7 | **Sol queue delays** against the Nov 30 deadline | `PD (Resources)` for hours | Submit the main run overnight; keep debug configs short; use intermediate checkpoints. |
| R8 | Phone-photo artifacts (paper texture, edges) learned as style | Paper grain or edge lines in outputs | Train on the cleaned grayscale variant (already); try the binarized variant if grain shows. |
| R9 | **Train/inference input mismatch**: training uses cleaned drawings, users may feed raw photos | Different look with raw inputs | Always run inference on prepped (cleaned, normalized) drawings; document it. |

## 9. Timeline (target)

| When | What |
|---|---|
| Nov 28 evening | Steps 1–3 (download, configs, workflow) |
| Nov 29 morning | Step 4 debug run + step 5 A/B; go/no-go |
| Nov 29 midday | Step 6 main run submitted (finishes overnight) |
| Nov 30 | Step 7 checkpoint selection; start showcase pieces |
| After Nov 30 | Step 8 evaluation, §7 motivating experiment, showcase polish, report |

## 10. Open questions (we settle these as we go)

| Question | Current answer | How we'll settle it |
|---|---|---|
| Is 0–900 the right range for a style LoRA? | Yes. It's Wan 2.2's official I2V split. | If the style is too weak, widen to 0–950. If fine motion is damped, narrow to 0–750. (Steps 5 and 7) |
| Flow shift 3 or 5 for training? | 3, so more practice where strokes form (D3) | Only revisit if the style comes out coarse or blotchy |
| Synthetic warp clips, stills, or both for the low-noise expert? | **Decided: multi-frame clips only** (D7) | — |
| Will 3000 steps overfit 55 drawings? | Possibly, which is why we save every 250 | Checkpoint selection in step 7 picks the best point, not the last |
| Train the LoRA with Lightx2v applied? | No: train on the plain expert and test stacking | If the explore-mode A/B looks bad but final mode looks good, explore at 20 steps instead |
| Is DINOv2 similarity a good stand-in for "my line"? | Partly; that's why stroke statistics and the blind ranking back it up | Check that metric rankings agree with the artist's own judgement on a few clips |
| `--force_v2_1_time_embedding`? | Not used | Only if the main run runs out of memory |
| Synthetic line boil on every training clip? | **Decided Nov 29: no.** A boil mini LoRA (`train_debug_boil.yaml`, boil 2×) on the same 6 drawings/motions as `wan22_debug` added jitter the artist didn't want, lost the fabric movement, and lowered the figure-motion ratio on all 3 seeds (0.81–0.87 vs 0.88–0.93). | `data.boil_all` stays 0 |
| Does the low-noise LoRA keep motion? | Yes so far: debug LoRA keeps 88–93% of figure motion across 3 seeds (Wan 2.1's full-range LoRA kept ~28%). Camera drift is lower with the LoRA on every seed, by varying amounts. | Track figure motion and drift across main-run checkpoints |
| Does the seed matter more than the LoRA? | Yes for motion: seed-to-seed differences are as large as the LoRA's effect | Judge LoRAs on ≥3 seeds; sweep seeds for showcase pieces |
| Cache flags for Wan 2.2 (`--i2v`, no `--clip`)? | As documented by musubi | Confirmed by the debug run (step 4) |

## 11. Future work

- Training a **T2V low-noise style LoRA on the original still drawings** and transferring it to the I2V
  low-noise expert.
- **Modified I2V conditioning strategies** that prevent trivial reconstruction shortcuts (so that
  single images could become useful training samples).
- **Separate high-noise LoRA training** for structural artistic style or articulated motion (e.g.
  Strategies B and C in `docs/lora-strategies.md`).
- Training on **genuinely articulated animation sequences**.

These are alternatives to investigate **only if the results of the current experiments justify
them**. No implementation time or GPU resources are allocated to them now.
