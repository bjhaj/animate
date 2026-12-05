# Geometry-aware ink animation with Wan 2.2
## Eight-day implementation, experimentation, and final-report plan

**Audience:** Claude Code (implementation and experiment orchestration agent)  
**Status:** Proposed execution plan; audit against the repository and actual results before implementing.  
**Time budget:** Eight total days, including final rendering, report preparation, and presentation preparation.  
**Resources:** ASU Sol HPC, Claude Code, ChatGPT, existing Wan 2.2 training and inference infrastructure. Actual GPU availability and throughput must be measured.  
**Revised Dec 3, 2026 (execution version):** reviewed against the repository and adjusted. **§0.1 is authoritative where it conflicts with the rest of this document.** Presentation: Dec 11.

## 0. Instructions to the coding agent

Read the existing repository, design documents, prior training plan, experiment logs, configurations, and generated outputs before changing anything. In particular, inspect `docs/design-doc.md`, `docs/lora-strategies.md`, `docs/plan-strategy-a-style-lora.md`, `docs/comfy-on-sol.md`, the existing training/data-preparation/inference/evaluation code, and the pinned dependency versions, where present. Treat those paths as starting points, not assertions that they still exist.

This plan is a research and implementation brief, not a demand to implement every idea. Challenge unsupported assumptions, identify incompatible options with source-code evidence, and adjust the plan to the actual compute budget. Prioritize useful experimental results and finished artistic pieces. Do not overwrite the current working model, split definitions, or baseline workflow. Do not introduce T2V training. Artist-drawn sequences are an optional, artist-decided track (§0.1, A-seq), never a dependency of the core plan. Do not report a job, test, or experiment as successful unless it actually ran and the result was inspected.

First produce a concise repository audit and a prioritized task list, then execute the authorized work. Use separate branches/worktrees or otherwise isolate parallel agents' changes; avoid simultaneous edits to shared configuration and output directories. Maintain one canonical experiment manifest. Keep the artist involved in reviewing the visual outputs, particularly where artistic judgments are required.

## 0.1 Adjustments after repository review (Dec 3) — authoritative

### Repository audit (facts, verified)

| Item | Actual state |
|---|---|
| Style adapter S | `wan22_lo_r32` (`configs/train_main.yaml`): low-noise expert only, fp16 DiT + `mixed_precision fp16` (bf16 is rejected by musubi for this DiT), timesteps 0–900, `preserve_distribution_shape`, discrete flow shift 3, rank 32 / alpha 16, LR 1e-4, 3000 steps, checkpoint every 250. Data: 55 train drawings × 4 warp clips × 33 frames = 220 clips. 10 h 13 min on 1 A100 (12.3 s/step), final avg loss 0.0085. Converted checkpoints: `$ANIMATE_ROOT/models/loras/wan22_lo_r32/` (steps 250–3000 + final). **No checkpoint has been selected yet.** |
| Inference workflows | `comfy/workflows/wan22_i2v.api.json` (explore: Lightx2v 4 steps, split 2, CFG 1) and `wan22_i2v_final.api.json` (20 steps, split 10, CFG 3.5, Wan default negative). Both: shift 5, 81 frames @16 fps, S on the low-noise branch after Lightx2v. **Expert handover is at σ≈0.833** (half the steps at shift 5), not Wan's official boundary of 0.9. |
| Prior evidence | Wan 2.1 full-range LoRA kept ~28% of figure motion (`docs/lora-strategies.md`). Debug Wan 2.2 low-noise LoRA (6 drawings, 100 steps) kept 88–93% figure motion on 3 seeds. Synthetic line-boil LoRA rejected (ratios 0.81–0.87; added jitter, lost fabric motion). Seed variance ≈ LoRA effect on motion. A post-hoc redraw filter (`src/animate/infer/redraw.py`) was tried Dec 3 and rejected: it adds artifacts and does not address form-dependent marks. |
| Tools | `animate.infer.ab_test` (same seed, strengths, motion ratio), `animate.infer.replay` (re-render a ComfyUI MP4's embedded workflow with S added), `animate.train.val_renders` + `animate.train.ckpt_compare` (checkpoint × variant side-by-sides + motion ratio). |
| Weights on Sol | Low-noise fp16 training DiT present. **High-noise fp16 training DiT not downloaded** (~28.6 GB, ~1.5 h): fetch only if the H adapter is greenlit. |
| Operating model | The artist runs every Sol command by hand and pastes output; Claude Code edits and pushes from the Mac. No agent launches or monitors jobs. Keep the number of manual steps per day small. |

### Changes to the plan

1. **Workstream A also does checkpoint selection.** The strength sweep uses S checkpoints {1500, 2000, 3000} × strengths {0, 0.5, 1.0} (0 = base) on 4–5 fixed val cases, one seed to screen, 3 seeds for finalists. Explore mode to screen; final mode for finalists.
2. **Two data pilots in parallel before any structural training (Days 1–2), the artist picks at gate B:**
   - **B-ext:** Creative Flow+ (inspect samples + license first), as in §4.
   - **B-redraw:** per-frame re-inking of Wan-generated motion clips of the artist's *train* drawings: an image model (SDXL) with ControlNet (contours + depth, hatching stripped from the guide) and a style LoRA trained on the 55 train drawings, run per held frame (on twos) at partial denoise with a fixed seed. Same domain as the artwork, no licensing questions. Risk: marks may not follow form, or flicker too much. Pilot = 8 frames × denoise {0.35, 0.5, 0.65} × {fixed, varying seed}.
3. **L before H.** Train the external/structural **low-noise** adapter first. Train **H** only if L composed with S still transports marks *and* the chosen data contains real articulated motion. H experiments must use the official 0.9 handover (H is trained on 900–1000), recorded as a workflow variant; the 0.833 baseline stays unchanged.
4. ~~**Workstream E (Blender/NPR prototype) is deferred to future work.**~~ **Reversed Dec 4: the Blender render is the chosen data source (gate B)**; hand-drawn sequences (A-seq) are out. Renderer: `blender/ink_render.py` (Mixamo X Bot + simulated cloak with a front opening + cloth hood; per-frame toon masses, form-following screen-space hatching, Freestyle pen lines; artist-approved look: line 2, hatch 0.5×, clean). Dataset: `configs/blender_set.yaml` + `animate.data_prep.blender_set` + `slurm/blender_*` (Sol CPU array). Design (Dec 4 review): 33 frames @16 fps (not 81: S already transfers from 33 to 81 frames, and 81 would triple step time); motions chosen by what they do to shading (arms/elbows 30, bending/lifting 24, turning 18, kneel/sit/stand 18, walking 18, weight 8; 116 train clips + 8 held out by motion); coded joint motions (elbow, arm raise, bend, head/body turn, weight shift) on Old Man Idle fill gaps in Mixamo; short one-shots are slowed down instead of padded with still frames; no attempt to imitate the artist's style (style comes from S); captions without the trigger. Ridges & valleys lines were tried and rejected (worm-like noise). Known limits: the mannequin has no face (≈40% of the drawings are faces/busts); hatching is laid in screen space (regions re-form per frame, strokes don't slide with the cloth). Pilot of 36 clips (2 per motion) is reviewed before the full run.
5. **Optional A-seq: artist-drawn sequences.** 2–3 short sequences (≈8–9 drawings each, on twos → 17-frame clips) of form-changing actions, registered with a fixed camera. Used (a) as gold training clips mixed in at a high repeat ratio and (b) as the reference for what correct redrawing looks like, even if not trained on. Needs a sequence mode in prep (shared crop/registration across a sequence instead of per-drawing crop-to-content).
6. **Record keeping:** one `docs/experiments.md` log (date, question, config/checkpoint/strength, job IDs, artifact paths, artist scores, decision) instead of the folder scheme in §13.

### Dated schedule (replaces §11)

| Date | Work | Gate / output |
|---|---|---|
| Dec 3–4 | A: diagnostic benchmark + checkpoint/strength sweep. Pilots B-ext (inspect) and B-redraw (8-frame grid). A-seq drawing if chosen | Diagnosis table; artist scores; pilot grids |
| Dec 5 | **Gate B:** pick data source(s). Build ~100 clips; train L (≤1500 steps, rank 16) | L training running |
| Dec 6 | Compose S + L at a few strengths; start H only per change 3 | Composition table |
| Dec 7 | D1 mixed-data adapter only if composition fails | Shortlist 1–2 configurations |
| Dec 8 | Lock configuration on val; held-out test comparisons; showcase renders | Locked config; test results |
| Dec 9–10 | Report + slides (written continuously from Dec 3); final pieces | Submission-ready |
| Dec 11 | Presentation | — |

Stop rules from §11 still apply: no new architectures after Dec 7; if Sol delays threaten Dec 8–10, fall back to S (best checkpoint) vs base and finish the report.

---

## 1. Project context and research question

### 1.1 Existing work

The project aims to animate expressive, scratchy black-ink figurative drawings, with the visual force of pen marks, hatching, heavy dark masses, and gestural contours intact. The original corpus contains 73 independent drawings; they are still images, not animation sequences. The previously documented pipeline normalizes photographs of the drawings, constructs multi-frame synthetic warp clips, and uses drawing-level train/validation/test splits.

The original plan selected Wan 2.2 I2V-A14B, using a low-noise-only style LoRA and an unadapted high-noise expert. The artist reports that the trained low-noise LoRA successfully captures the style and permits articulated movement. Preserve the trained adapter and its best-known workflow as a reproducible fallback. Audit its actual rank, training steps, data, and inference settings rather than inferring them from earlier proposed configurations.

The original plan also reported a preliminary Wan 2.1 result: training on warped clips appeared to reduce a residual-frame-difference motion proxy to roughly one quarter of baseline after 60 steps. This is historical motivation, not a controlled causal comparison or a direct measure of articulated motion. Verify the experiment logs before using numerical values in the report.

### 1.2 The remaining problem

The current animation preserves many of the original marks too literally. In the source artwork, a black scratchy passage can simultaneously communicate a fold, an underside plane, a shadow, an interior contour, texture, or expressive emphasis. When an arm extends or clothing deforms, the video model sometimes transports these marks like a fixed print on fabric instead of redrawing them to express the new form.

The desired result is not simply more movement, less flicker, or identical ink pixels across frames. It is **form-dependent mark dynamics**: changing the position, extent, thickness, density, or presence of marks when the represented geometry changes, while maintaining the artist's distinctive drawing language.

Examples to investigate: a dark mass under an arm changes as its orientation changes; compressed elbow folds loosen when an arm straightens; folds appear as the torso bends; face and beard shadows change with a head turn; a sack changes shape as its load shifts. Some marks should remain attached to the surface (e.g., actual material texture); some should not. Do not require all marks to change, or treat random jitter as successful redrawing.

### 1.3 Research question

**Can form-dependent ink-mark dynamics be learned from external animated data and combined with a personalized style adapter learned from static artwork, without sacrificing artistic fidelity or pretrained articulated motion?**

Supporting questions:

- Is the flattening failure already present in zero-shot Wan, or exacerbated by the current style adapter or inference settings?
- Do independently trained high- and low-noise adapters improve the behavior of interior marks, and can they coexist with the personalized style adapter?
- Does training on a mixture of personal artwork and external animations reduce appearance/motion entanglement compared with adapter composition?
- If public data are insufficient, does procedural, geometry-aware ink rendering provide a stronger training signal?

These are empirical hypotheses. Wan's high- and low-noise experts are separated by noise level, not by a guaranteed semantic split between motion and appearance. Likewise, external-data LoRAs are ordinary video adapters, not intrinsically disentangled structural models. Use the term “structural adapter” as shorthand for the dataset and intended effect, not proof of its internal representation.

## 2. Scope, success criteria, and priorities

### Non-negotiable constraints

- Keep the existing trained style LoRA and all prior successful outputs intact.
- Remain within Wan 2.2 I2V-A14B for the core project. T2V-to-I2V transfer is future work.
- Do not use ordinary one-frame I2V samples as a primary style-training signal: clean first-frame conditioning can create a reconstruction shortcut, and single-frame samples lack cross-frame supervision.
- Use existing public or model-generated motion as the core data; artist-drawn sequences are optional (§0.1, A-seq), never required.
- Use only data whose terms permit the intended use; document provenance, restrictions and redistribution rights. Public availability alone is not permission to train or publish assets.
- Protect the held-out test drawings from checkpoint selection, data tuning, and repeated prompt tuning.
- Reserve Days 7–8 for final evaluation, artistic production, writing and presentation; write continuously throughout the sprint.

### Priority tiers

| Tier | Work | Completion criterion |
|---|---|---|
| P0 | Archive baseline, diagnose failure, acquire/curate external data, train independent structural adapters, evaluate composition | Matched results and clear go/no-go decision |
| P1 | One targeted mixed-data experiment; refine best model | Evidence about whether mixing improves the style/dynamics trade-off |
| P2 | Parallel bounded NPR rendering prototype; train on it only if promising | Demonstrated dynamic marks in rendered data and, if feasible, a checkpoint comparison |
| P3 | Explicit geometry-conditioned redrawing, larger datasets, new conditioning architecture | Design/future work only unless P0/P1 complete unusually early |

**Minimum deliverable:** reproducible baseline plus at least one well-controlled new intervention, honest findings, and final artwork using the strongest available configuration. **Target deliverable:** high/low adapter ablation, mixed-data comparison if justified, and visible improvement on held-out examples. **Stretch:** a custom procedural-data experiment. A negative result is a legitimate finding; do not manufacture improvement to satisfy the target.

---

## 3. Workstream A — Freeze and diagnose the current system (Day 1)

### A1. Reproducibility audit

Archive the current adapter, base model identifiers/checksums, VAE, text encoder, workflow JSON, code revision, sampler/scheduler, expert split, inference precision, resolution, length, CFG, Lightx2v state, adapter strength, seed and prompts. Record the original synthetic training dataset configuration and drawing splits. Locate actual logs for training duration, throughput, peak memory, and prior experiments.

Create a baseline experiment manifest and a small output directory with reference stills, videos, and contact sheets. Preserve these without modification. Determine whether the current LoRA's problem is present across prompts and drawings or restricted to particular conditions.

### A2. Fixed diagnostic benchmark

Select 4–6 validation drawings that expose different failure modes, excluding test drawings. Choose one or two physically plausible actions per drawing, matched to its initial pose. Use fixed seeds and a stationary-camera prompt where appropriate. Capture the exact region of interest (ROI) and expected physical behavior before seeing intervention results.

| Case | Action | Desired response in ROI |
|---|---|---|
| Elbow/arm | Extend or bend the arm | Creases open/close; underside shading evolves where orientation changes |
| Torso | Bend or straighten | Compression folds form, shift or relax |
| Head | Turn or lift head | Newly visible face/beard regions are plausibly redrawn |
| Legs | Walk or shift weight | Trouser folds and shadows respond to changing knee/hip angles |
| Sack/coat | Swing or deform a load or loose garment | Contours and folds change, without printed-looking ink patches |

If useful, create a separate controlled diagnostic with fixed geometry and changing light, or rotating geometry under fixed light. This distinguishes dynamic shading from actual fabric deformation. Do not expect physically fixed cast/material marks to change under all motions.

### A3. Inference-only ablation

Compare base Wan (style strength 0) with current style strengths 0.25, 0.5, 0.75, 1.0. Start with 2–3 representative cases and one seed to screen. Expand to more cases/seeds only as warranted. Use the undistilled workflow as the primary comparison; optionally compare Lightx2v separately. Confirm actual expert switch sigma/timestep; keep the existing workflow as a reference, and compare a boundary-aligned configuration if it differs, rather than silently changing the baseline.

Use identical input, prompt, seed, resolution, frame count, sampler, CFG, and precision for each matched comparison. Record 33-frame and 81-frame results on a small subset if length dependence is suspected.

**Decision gate A:** If reducing style strength already restores form-dependent marks while keeping the artistic language, retain that configuration as a strong baseline and prioritize a small corrective experiment instead of a large retraining effort. If base Wan exhibits the same problem, prioritize external structural supervision. If only the stronger LoRA introduces the failure, consider mixed training or lower strength as a corrective strategy. These observations are evidence of association under the tested settings, not proof of the internal cause.

**Report outputs:** baseline example panels, diagnosis table, ROI crops across time, failure taxonomy, prior model/training details and actual baseline comparison.

## 4. Workstream B — External dynamic training data (Days 1–2)

### B1. Candidate sources and triage

| Source | Intended use | Notes |
|---|---|---|
| [Creative Flow+](https://www.cs.toronto.edu/creativeflow/) | Primary candidate: paired line and shading renderings of moving objects and figures | Inspect the half-resolution Mixamo rendering package, availability, resolution, actual layer formats and license terms. Earlier review identified `train_renders_mixamo_halfres.zip` (~7 GB); verify before downloading. |
| [AnimeRun](https://lisiyao21.github.io/projects/AnimeRun) | Backup: dynamic contour/occlusion behavior | Clean contours may not teach thick shadows; verify noncommercial and other terms. |
| [Anita](https://zhenglinpan.github.io/AnitaDataset_homepage/) | Backup: artist-redrawn frames | Sparse/variable keyframe timing and mixed source styles; inspect sequence continuity and per-source license. |
| [BEDLAM](https://bedlam.is.tue.mpg.de/) / [CLOTH3D](https://github.com/hbertiche/CLOTH3D) | Optional geometry/cloth source for procedural rendering | Access, licensing, preprocessing and download overhead may exceed the sprint. |

Do not download every dataset. First inspect Creative Flow+ sample videos and the archive manifest. Prioritize sources with visibly changing **interior lines and shading masses**, not only moving outer silhouettes. Use a backup if sample quality, licensing, or access prevents useful experiments. Document any reason for rejection.

### B2. Curate the signal

Start with a pilot of ~20–30 clips, then target 100–300 useful clips if the examples pass review. These are proposed scale targets, not hard requirements. Include articulated humans, bending/rotating body parts, deforming cloth, occlusion and newly revealed surfaces; favor loose garments and shading styles resembling monochrome ink. Exclude camera-only motions, trivial rigid transforms, hard cuts, overly flat-colored cartoons, and videos where interior marks behave exclusively as texture.

Where source layers allow it, composite line and shading passes over neutral white backgrounds. Prefer variable stroke styles and dense, geometry-dependent dark masses over simple clean outlines. Preserve actual motion; do not accidentally replace it with rigid augmentation. Sample contiguous clips with consistent frame rate (initially 16 fps and 33 frames where suitable); avoid padding still frames into clips or interpolating sparse keyframes in a way that creates false supervision. Record any conversion/resampling. Preserve aspect ratio and use compatible training buckets. Verify that video decoding and I2V conditioning produce the intended first frame.

### B3. Dataset manifest and separation

Record source dataset/version, license, original sequence/character/motion identifiers, layer/render style, original and processed frame rates, crop/resize, captions, file hash and split. Split by underlying sequence/character or scene where possible, not by adjacent clips or alternative render styles of the same motion. Do not leak held-out source motions through multiple style variants. Keep external held-out clips for in-domain checks, separate from the original artwork validation/test splits.

Caption subject, action and observed drawing domain accurately. Do not label generic external renders `baazink style`. If examples use specific dynamics (e.g., elbow crease opening), describe only what the clip actually shows. Keep caption conventions consistent across datasets; avoid treating captions as a guarantee of disentanglement.

**Decision gate B:** Show a contact sheet plus short videos of the curated pilot to the artist. Proceed if interior marks visibly appear/disappear or reorganize for meaningful structural reasons. If the public data mostly contain silhouettes without fold/shadow behavior, switch to a better subset or the bounded NPR prototype rather than train on low-value volume.

**Report outputs:** dataset provenance/license table, examples of line/shading composites, selection rationale, preprocessing/split protocol, actual sample counts, comparison between original warp clips and dynamic external clips.

## 5. Workstream C — Independent high/low structural adapters (Days 2–3)

### C1. Model design

Train new adapters on the **same curated external clips** with independently selected high- or low-noise Wan 2.2 I2V experts. Keep the original style adapter frozen and initially absent during external-only training. This isolates the effect of an external-data adapter; it does not guarantee the new adapter learns structure independently of visual style.

| Setting | High external adapter H | Low external adapter L |
|---|---|---|
| Task | `i2v-A14B` | `i2v-A14B` |
| Base DiT | High-noise expert | Low-noise expert |
| Timestep range | 900–1000 | 0–900 |
| Preserve distribution shape | Enabled if supported | Enabled if supported |
| Rank / alpha | 16 / 8 (initial) | 16 / 8 (initial) |
| LR | 1e-4 (initial) | 1e-4 (initial) |
| Frames | 33 (initial) | 33 (initial) |
| Resolution | Existing compatible 480p-area buckets | Same |
| Optimizer | Existing proven AdamW8bit configuration | Same |
| Training ceiling | 1,500 optimizer steps | 1,500 optimizer steps |
| Checkpoints | 100, 250, 500, 1,000, 1,500, as feasible | Same |

The prior plan used shift sampling at 3 for low noise; keep it initially to reduce variables. For the high-noise adapter, verify the documented/recommended sampling and rejection-sampling efficiency for the 900–1000 range; use an appropriate measured configuration rather than blindly reusing the low-noise shift. Record actual sampled histograms if inexpensive. All numeric settings here are experimental starting points; inspect the existing working config and explain changes.

### C2. Training and compatibility checks

- Verify the exact pinned musubi-tuner version and task-specific timestep options against source; use independent LoRA jobs, not a shared adapter across both DiTs.
- Inspect actual checkpoint tensor dtypes and match trainer/Accelerate precision requirements. Do not assume FP16 checkpoint + BF16 mixed precision is compatible. Verify supported FP8 initialization; do not substitute prequantized ComfyUI FP8-scaled weights for training weights unless the pinned trainer explicitly supports them.
- Confirm high-noise training weights are available (the original plan primarily needed low-noise weights). Check storage space, download and licensing.
- Verify Wan2.1 VAE, T5, I2V cache options and the absence of unnecessary CLIP vision caching for Wan 2.2. Version/cache fingerprints must prevent reuse of stale latent/text caches after preprocessing changes.
- Run a production-shape smoke test, including one representative bucket, peak VRAM and wall time. Confirm outputs load and route only to intended expert branches. Save resumable optimizer/trainer state at reasonable intervals; save early adapter-only weights more frequently if full-state writes are costly.
- Test early checkpoints before committing to maximum training steps; terminate or redirect jobs with obvious artifacts or no useful signal. Record failures too.

### C3. Adapter composition experiments

Use S = original personalized low-noise style LoRA, H = external high-noise LoRA, L = external low-noise LoRA. Verify both S and L can be applied simultaneously to the low expert, with independently configurable strengths. Keep their original weight files immutable. Do not assume composition is additive in behavior just because weight deltas can be added.

| ID | S | H | L | Question |
|---|---:|---:|---:|---|
| E0 | 0 | 0 | 0 | What does base Wan do? |
| E1 | selected baseline | 0 | 0 | What does existing personalization do? |
| E2 | selected baseline | 0.5 | 0 | Does high expert adaptation help? |
| E3 | selected baseline | 0 | 0.5 | Does low expert adaptation help? |
| E4 | selected baseline | 0.5 | 0.5 | Are external adapters complementary? |
| E5 | 0 | 0.5 | 0.5 | Does the external model improve dynamics without S? What style drift results? |
| E6 (optional) | reduced | best H | best L | Is S strength inhibiting redrawing? |

Initial strengths are illustrative. Screen two validation cases at 0.3–0.5 external strength, keep the best 1–2 checkpoints, then test a few strengths (e.g., 0.2, 0.5, 0.8). Add H-only and L-only without S if needed to distinguish external adapter failure from incompatibility with S. Reuse exact matching baselines. Avoid a full Cartesian product of checkpoints, strengths, prompts, and seeds. Use ordinary undistilled inference as the principal comparison; acceleration is a convenience, not the outcome criterion.

**Decision gate C (end Day 3/early Day 4):** A useful candidate must visibly improve ROI redrawing across more than one validation case without unacceptable degradation in style, action or temporal coherence. If a candidate improves motion alone, do not count it as structural success. If H or L alone helps but composition fails, consider mixed training. If none improves even the external validation domain, inspect data and training correctness before increasing steps. If external-domain behavior improves but transfer fails, document the domain gap and prioritize better matched synthetic data or modest inference adjustments.

**Report outputs:** architecture diagram, adapter training configurations, ablation table, checkpoint curves/qualitative evolution, paired video comparisons, compute costs and interpretation of H vs L without claiming strict expert disentanglement.

## 6. Workstream D — Mixed data / corrective adaptation (Days 4–5)

Only run if the initial diagnostic or adapter results justify it. The question is whether learning from both domains within one low-noise adapter produces a better trade-off than stacking adapters.

- **D1 (preferred):** fresh low-noise LoRA trained on both the original multi-frame artistic warp clips and external dynamic clips, with distinct captions/domain identifiers. Use the same clean drawing split. Start with a 50:50 effective sampling ratio; inspect actual bucket/repeat sampling rather than relying on file counts.
- **D2 (conditional):** continue from a *copy* of the existing style adapter, mixing replay of the original clips with external dynamic clips. This tests corrective adaptation without losing personalization. Verify whether the trainer can initialize from LoRA weights versus resume optimizer state; treat these as different operations. Use conservative LR/early checkpoints if warranted.
- **D3 (optional):** try a 25:75 personal:external ratio if D1 is still excessively static, or a larger personal fraction if external style dominates. Do not execute an exhaustive ratio sweep.

Hold training steps and comparable settings constant where practical; if initialized differently or trained for different budgets, report that explicitly. Compare against E1 and the best composition result. The original warp data may reinforce the very behavior we want to correct; inspect if the mixed result merely averages two domains. Distinct captions help separate associations but do not guarantee style/dynamics independence.

**Decision gate D:** Continue only if mixed training improves the trade-off on the validation artwork. If existing composition is already strong, spend the budget on robustness and final renders instead.

**Report outputs:** effective sampling proportions, initialization method, training budget, mixed-vs-separate adapter results, examples of style drift or regained dynamics, explanation of selection.

## 7. Workstream E — Bounded procedural NPR prototype (**deferred to future work, Dec 3; see §0.1**)

Non-photorealistic rendering (NPR) offers a way to generate the missing supervision without the artist hand-drawing animations. The aim is **not** to procedurally reproduce the artist's entire style. It is to generate examples in which dark masses, interior contours and creases are recomputed from animated geometry, illumination and visibility rather than permanently painted onto a surface.

### E1. Small proof of concept

In a separate branch, have a coding agent prototype headless Blender or another existing renderer with 2–3 simple scenes: a joint bending under fixed lighting; a rotating form; and a deforming cloth patch or existing rigged clothed figure. Use existing licensed meshes/animations where possible. Produce synchronized RGB/clay, depth/normal or shading passes, silhouettes/creases and final monochrome ink-like render. For a diagnostic, also render an intentionally surface-attached pattern as a negative control.

Start with simple available methods: silhouette/crease lines (e.g., Freestyle where appropriate), geometric shading/normal thresholds for bold dark regions, and directional rough hatching whose density depends on form and illumination. Recompute per-frame visibility and shading; maintain temporally coherent stroke placement within regions to avoid noise flicker. Do not pretend a simplistic threshold renderer captures the artist's expressive anatomy or all real cloth dynamics. Compare visibly meaningful changes against a fixed texture version.

### E2. Scale only after artistic review

If the prototype generates useful dynamic marks by Day 4, produce a small corpus of ~50–150 clips using parameterized actions, lighting directions, styles, and clothed meshes if available. Multiple render styles of the same motion can test style diversity; split by underlying motion/asset and not individual render variant. Record reproducible render parameters and asset licenses. CPU/GPU rendering should not preempt essential training or final production.

If useful and compute permits, train one low-noise structural adapter (or fine-tune the best external L adapter under controlled conditions) and compare with public-data training. A matched number of examples/steps is preferable to a larger uncontrolled run. If the pilot looks artificial or the necessary assets are unavailable, stop and present the prototype as exploratory future work. Do not spend the entire sprint building Blender tooling.

**Report outputs:** diagram of geometry → shading/contour → ink render; synchronized sample frames; negative control; dataset generation method and limitations; model result only if executed. If the renderer is not used for training, clearly label it as a prototype.

## 8. Stretch/future work — Explicit structure-conditioned redrawing

If ordinary LoRA adaptation cannot transfer dynamic behavior across drawing styles, the next architectural direction is to separate motion/geometry from rendering:

1. Produce an articulated motion sequence or coarse structural guide (pose, silhouette, depth, normal, shading or segmentation).
2. Use a reference- and structure-conditioned generation stage to regenerate ink marks for each new form while preserving the original drawing's identity and expressive style.
3. Add temporal consistency, and keep surface-attached texture distinct from view/light-dependent contour and shadow marks.

For a stretch prototype, first verify that a suitable **existing** video editing/control model or workflow is compatible with the available environment; no custom full ControlNet or video foundation-model training in this sprint. Geometry estimation from highly abstract drawings is a major open problem; do not treat estimated depth/normals as ground truth or assume pose alone describes folds. A more substantial future method would learn structure-to-ink translation from the artist's still images using paired or estimated structure, then apply it to public geometry sequences with temporal controls. Other future work: T2V low-noise style training and cross-loading, masked/degraded I2V conditioning, targeted artist-provided key poses, genuinely hand-redrawn clips, and larger controlled training/evaluation studies.

---

## 9. Evaluation protocol — the central contribution

### 9.1 Evaluate the right thing

The project previously measured motion magnitude and style fidelity. This phase adds a third distinct question: **are the marks being regenerated in a manner that communicates the new form?** Motion, structural redrawing, style, and coherence are separate axes. A moving arm with a painted-on black patch is a failure on redrawing; random flicker is also a failure. A visually stationary shadow under unchanged geometry is not automatically a failure.

Use validation examples for tuning; run the locked final configuration(s) on held-out test drawings once selection is complete. Aim for 4–8 test drawings with one or two actions each and two fixed seeds if feasible. Use the same prompt/seed/settings across final comparisons. If test data are smaller than planned, report the true count. Keep curated showcase seed sweeps separate from controlled test results.

### 9.2 Human rubric (primary)

Use a 0–4 rubric for each dimension; store case-specific notes and ROI evidence. Compare randomized, anonymized videos side-by-side or independently, using the artist and, if feasible, another reviewer. An artist-only assessment is valid for a personalized creative task but not an independent user study. If reviewers disagree, retain the scores rather than force consensus.

| Score | Form-dependent mark redrawing (primary) | Artistic fidelity | Articulated action | Temporal coherence |
|---|---|---|---|---|
| 0 | Wrong/missing form cues; severe flatness or incoherent marks | Style lost | Action absent/wrong | Severe instability |
| 1 | Mostly transported marks despite clear form change | Weak resemblance | Small/inappropriate action | Frequent artifacts |
| 2 | Some appropriate local changes, but inconsistent | Recognizable with important drift | Partial action | Noticeable instability |
| 3 | Most relevant marks evolve plausibly | Distinctive style largely retained | Clear intended action | Mostly coherent |
| 4 | Expressive, convincing redrawing of form and folds | Strong artistic fidelity | Convincing action | Coherent with appropriate hand-drawn variation |

Record whether the action actually creates the target geometric change. If it does not, mark the ROI-specific redrawing observation as not assessable, and record the action failure; do not let a stationary output win by avoiding difficult changes. Record overall suitability and per-case comparisons; do not collapse all four dimensions into a single score unless a weighting is defined before final test. Initial validation selection heuristic: improve redrawing on multiple cases with no major loss in the other three axes. Example threshold (adjust on validation only): >=1-point redrawing gain on at least half of assessable cases, with median style/action/coherence no more than one point below the existing adapter. Report the full distribution even if threshold is not met.

### 9.3 Supporting metrics (only if inexpensive and interpretable)

- Keep existing motion residual and global camera-shift measures for continuity, but test against negative controls: repeated frames, pan/zoom/rotation, line boil and actual articulation. Prefer affine stabilization and foreground-aware flow if reliable on scratchy line art. Guard near-zero baseline denominators.
- Existing ink density, stroke-width and histogram statistics can help describe style; DINOv2 is a semantic/appearance proxy, not a pure style metric. Exclude the artist-supplied first frame from headline generated-style results; optionally report late-clip style.
- For an ROI with reliable local flow, compare observed marks with the first-frame marks warped forward. A difference may indicate redrawing but may equally indicate artifacts, occlusion or flow errors. Use this as a diagnostic, not proof of correctness. Mask occlusions and inspect side-by-side. On procedural data only, known geometry or rendered crease/shadow masks can support more direct validation.
- Do not build a new metric system before obtaining videos. A carefully documented qualitative comparison is preferable to an unvalidated scalar claiming geometric understanding.

### 9.4 Evidence assets

For each important experiment export matched MP4s, synchronized comparison grids, temporal contact sheets and ROI crops (initial/intermediate/final pose). Include labels outside the frames, model configuration and seed. For the report, select representative successes AND failures; preserve all raw results and distinguish curated artwork from controlled evidence. Keep a small number of high-value figures rather than a huge gallery.

---

## 10. ASU Sol and coding-agent execution strategy

Use independent single-GPU jobs rather than immediately engineering multi-GPU distributed training. Parallel jobs are conditional on actual user allocation, partition/QOS, fairshare, and availability; do not assume unlimited concurrent GPUs. Verify current Sol policies and inspect scheduler status before planning throughput. Prioritize one training slot and one inference slot if available. Run CPU preprocessing/render preparation concurrently on appropriate compute nodes; no heavy work on login nodes. Use the existing tested environment and Slurm conventions, with reproducible launch scripts, memory/timeout settings, checkpoint resumes, and log capture. Avoid unnecessary downloads or duplicate caches; verify storage quotas and move long-term artifacts out of ephemeral scratch storage as permitted.

**Throughput planning:** benchmark real seconds/optimizer step at production resolution/frames and actual inference seconds/clip (both ordinary and accelerated). For illustration only, 1,500 steps at 13 s/step takes 5.4 GPU-hours before overhead; two independent runs need ~10.8 GPU-hours. Compute availability, caching, state writes, rendering and queue delays can dominate. Do not promise a schedule from theoretical GPU-hour capacity.

### Work ownership

| Work | Claude Code | Artist / researcher + ChatGPT |
|---|---|---|
| Repo/config/cache audit | Implement, verify source, test | Review technical decisions |
| External data | Download, manifest, preprocessing, contact sheets | Assess mark behavior and domain suitability |
| Training/inference | Launch authorized jobs, monitor logs when invoked, automate comparisons | Choose go/no-go and checkpoints based on evidence |
| NPR prototype | Implement isolated prototype | Review rendering rules and stop/scale |
| Evaluation/report | Generate tables, figures, evidence registry, draft factual method/results | Score aesthetic quality, interpret findings, verify claims and final writing |

Coding agents speed implementation, not the underlying scientific feedback loop. Never assume an unattended agent is monitoring jobs unless an actual external monitoring mechanism is configured. Limit concurrent engineering tasks, share stable interfaces/manifests and keep every experiment reversible.

## 11. Eight-day schedule and stop rules (schedule superseded by the dated table in §0.1; stop rules still apply)

| Day | Primary work | Parallel work / report artifact | Exit criterion |
|---|---|---|---|
| 1 | Freeze baseline, strength sweep, download/inspect external pilot | Initialize report, failure taxonomy, NPR proof-of-concept branch | Reproducible baseline; useful external examples selected |
| 2 | Cache curated external clips; smoke tests; start H/L runs | Dataset figure and methodology; measure actual throughput | At least one training run active or diagnosed blocker |
| 3 | Early checkpoints, independent and combined adapter comparisons | Complete external adapter method/results ledger; NPR sample review | Identify promising candidates or document negative result |
| 4 | Select best composition; run mixed-data training if justified | Gate NPR prototype; prepare report ablation tables | Decision on corrective training and procedural data |
| 5 | Evaluate mixed adapter or NPR-trained adapter, if applicable | Update figures and preliminary findings | Shortlist one or two final candidates |
| 6 | Lock method/checkpoint/strength using validation; start final renders and held-out evaluation | Finish methods and experimental setup; draft limitations | No major new experiments; configuration locked |
| 7 | Complete held-out comparisons and showcase renders | Write results/discussion; produce report figures, presentation/demo assets | Controlled evidence and final artwork available |
| 8 | Finish report, presentation and reproducibility archive | Final proofreading and verification of claims | Submission-ready report, finished clips and working fallback |

**Stop rules:** Day 4 is the NPR scale/no-scale gate. By end of Day 6, stop adding architectures or new training objectives. If Sol queue/compute delays threaten Days 7–8, reduce the experimental matrix to the best checkpoint plus base/current-style comparisons, prioritize a complete report and usable artistic output, and document what was deferred. Do not sacrifice final evaluation for a larger training grid. If the original adapter remains best, use it for the showcase and report why interventions did not help.

---

## 12. Final report plan and evidence mapping

### Working title

*Animating Expressive Ink Drawings with Personalized Video Diffusion: Style Preservation and Form-Dependent Mark Dynamics*

The report should tell a coherent story of the entire project, not present the eight-day sprint as if it were the only work. Start with the artistic goal, explain the successful baseline, then motivate the second-stage research question from its observed limitation. Do not claim novelty, geometric understanding, or disentanglement beyond the evidence.

| Proposed report section | Content | Evidence to collect now |
|---|---|---|
| Abstract | Artistic goal, Wan I2V personalization, observed limitation, tested intervention, actual outcome | Write last; fill in true results only |
| 1. Introduction | Why expressive still artwork is difficult to animate; goals and contributions | Original artwork examples; current animation stills |
| 2. Background / related work | Video diffusion/flow matching, image conditioning, Wan noise experts, LoRA, motion/appearance customization, NPR contours and hatching | Verified references and architecture figure |
| 3. Data | Personal corpus, preprocessing, drawing split, synthetic warp generation, limitations; external animation selection, licenses, splits | Dataset table, sample images and paired frames, manifests |
| 4. Baseline method | Prior Wan 2.1 experiments if documented, motivation for Wan 2.2, low-noise-only style adaptation, inference pipeline | Actual historical configs/logs, trained style adapter, matched comparison; caveats |
| 5. Failure analysis | Appearance persistence versus form-dependent redrawing; specific ROI examples and strength ablation | Baseline clips, contact sheets, annotations, E0/E1 and strength sweep |
| 6. Proposed methods | External H/L adapter training and composition; mixed training and NPR prototype if implemented | Model/data diagrams, run configs, training settings, dataset samples |
| 7. Experimental protocol | Validation/test separation, prompts/seeds, evaluation rubric, metrics and compute budget | Locked configs, experiment matrix, scoring guide, hardware logs |
| 8. Results | Style fidelity, articulation, redrawing and coherence; effects of H/L composition; conditional mixed/NPR results; negative results | Tables with true sample sizes and scores, matched clips and ROI panels |
| 9. Artistic showcase | 3–5 curated completed animations if feasible; artistic choices and final workflow | Final MP4s and stills; prompts/checkpoints; separate from test statistics |
| 10. Discussion, limitations & future work | What the experiments support, where style transfer or motion fails, public-data domain gap, evaluation limitations, compute/time constraints | Failure cases, evidence of trade-offs, deferred work list |
| 11. Conclusion | What was actually achieved and what remains unresolved | Short, accurate synthesis of verified findings |
| Appendices / reproducibility | Command templates, exact model and software versions, hyperparameters, data licenses, extra qualitative results | Manifests, configs, selected logs, prompts, workflow JSON, code commit IDs |

### Suggested research contributions (conditional)

1. A reproducible I2V personalization pipeline for a corpus of expressive static ink artwork, using low-noise-only LoRA adaptation.
2. A documented failure mode in which form-dependent marks behave like surface texture under animation, with controlled qualitative diagnostics.
3. An empirical investigation of transferring dynamic line/shadow behavior from external animation data via independent expert adapters and/or mixed training, with a style–motion–redrawing trade-off analysis.
4. A procedural geometry-aware rendering prototype or training-data pipeline **only if actually implemented**.

### Figure and table checklist

- Fig. 1: Original artwork and project goal.
- Fig. 2: Wan 2.2 I2V baseline architecture and adapter placement; experts specialized by noise, not guaranteed style/motion separation.
- Fig. 3: Original warp clips vs external dynamic clips (paired frames/ROI).
- Fig. 4: Baseline failure (under-arm mass or folds behaving like a surface pattern); identify actual geometry/action in the clip.
- Fig. 5: Proposed H/L adapter composition and mixed-data branch.
- Fig. 6: Matched before/after comparison with ROI crops, including a failure if applicable.
- Fig. 7: NPR pipeline example if executed; otherwise optional future-work schematic explicitly labeled proposed.
- Fig. 8: Final artistic showcase stills and links to clips if appropriate.
- Tables: datasets/licenses/splits; training configurations and compute; experimental conditions; primary rubric results by condition; qualitative failure modes and limitations.

Write captions and evidence links as figures are generated. Do not use cherry-picked showcase images as evidence of average improvement. If quantitative scores are incomplete, state sample size and present descriptive results without claims of statistical significance.

### Reference starting points (verify author/year/title, licenses and exact claims before citing)

- Wan 2.2 official code and model configs: https://github.com/Wan-Video/Wan2.2 ; https://github.com/Wan-Video/Wan2.2/blob/main/wan/configs/wan_i2v_A14B.py
- Musubi-tuner source and docs: https://github.com/kohya-ss/musubi-tuner (cite pinned revision for implementation details).
- Creative Flow+: https://www.cs.toronto.edu/creativeflow/
- AnimeRun: https://lisiyao21.github.io/projects/AnimeRun
- Anita: https://zhenglinpan.github.io/AnitaDataset_homepage/
- DeCarlo et al., *Suggestive Contours for Conveying Shape*: https://gfx.cs.princeton.edu/pubs/DeCarlo_2003_SCF/index.php
- Praun et al., *Real-Time Hatching*: https://gfx.cs.princeton.edu/pubs/Praun_2001_RH/index.php
- MotionDirector: https://arxiv.org/abs/2310.08465
- DreamVideo: https://arxiv.org/abs/2312.04433
- AnimateDiff: https://arxiv.org/abs/2307.04725
- VBench: https://vchitect.github.io/VBench-project/
- Measuring Style Similarity in Diffusion Models: https://arxiv.org/abs/2404.01292 (optional supporting metric).

These are starting points from previous research, not a claim that any paper proves our proposed approach. Distinguish literature-backed facts, project observations, engineering choices, hypotheses and measured results throughout the report.

---

## 13. Experiment record and repository deliverables

Adapt names to existing conventions instead of creating duplicate infrastructure. Suggested logical outputs:

```text
configs/                    # immutable run configs or versioned experiment variants
slurm/                      # job scripts and resource estimates
manifests/                  # corpus/external data and experiment metadata
benchmarks/                 # fixed validation and test cases, prompts, seeds, ROI notes
experiments/                # summaries, logs/pointers, selected comparisons
reports/                    # report draft, evidence registry, figures, tables
showcase/                   # selected finished videos and exact generation metadata
```

Keep large data, checkpoints and raw videos on approved storage, with pointers and checksums in the repository, not large binary commits. Archive portable configs and essential results outside ephemeral storage. For every run, record:

```yaml
experiment_id: E3-example
status: planned  # planned | running | completed | failed | deferred
hypothesis: External low-noise adaptation improves form-dependent marks
code_revision: null
dataset_manifest: null
split: validation
base_model_and_expert: null
adapter_checkpoints_and_strengths: null
training_config: null
inference_workflow: null
prompt_and_seed_ids: []
slurm_job_ids: []
gpu_type_and_walltime: null
artifact_paths: []
review_scores: null
observations: null
limitations: null
report_section: '8. Results'
```

Use the experiment registry to populate report tables automatically where feasible. Maintain a short decision log: date/day, question, observed evidence, decision, and why. If a metric or comparison was changed after seeing validation results, log it. If a job fails or an idea is deferred, include the reason and avoid silently excluding inconvenient results.

### Final handoff checklist

- [ ] Existing working baseline adapter and workflow archived.
- [ ] External dataset provenance, rights and curated clips documented.
- [ ] Independent structural adapter comparisons, or documented blockers and reduced scope.
- [ ] Mixed-data and NPR decisions justified by observed results.
- [ ] Final checkpoint/configuration locked before held-out evaluation.
- [ ] Matched test results and ROI comparisons; scores with true counts.
- [ ] 3–5 showcase pieces if feasible, or best available completed clips.
- [ ] Report and presentation figures, tables and verified references.
- [ ] Reproducible configurations, code revisions, workflow, prompts and seed manifest.
- [ ] Honest limitations, negative results and future work.

## 14. Immediate next action

(Dec 3) The audit is in §0.1. Next: build the Workstream A job list (fixed val cases × S checkpoints × strengths) for the artist to review before submitting; inspect Creative Flow+ samples/license; prepare the B-redraw pilot. Original text follows.

Begin with the existing adapter audit and a small matched inference diagnostic while another coding-agent session inspects Creative Flow+ and prepares a pilot dataset. Ask the artist to review the curated dynamic marks before scaling the dataset. Do not wait for a perfect renderer or spend the first days rewriting training infrastructure. Use the first observed results to decide whether to continue H/L composition, mixed training or geometry-aware synthetic supervision.

The success of this sprint is not measured by the number of adapters trained. It is measured by how convincingly the project demonstrates the distinction between preserving artistic marks and regenerating them to communicate changing form, and how faithfully the final animations express the original artwork.
