# Report outline (draft for iteration, Dec 10)

**Working title:** *Animating Expressive Ink Drawings with Personalized Video Diffusion*
(subtitle: *from single clips to an endless walk*)

**Story:**
1. One ink drawing + a sentence → a clip that looks like I drew every frame.
2. Adapting Wan 2.2's detail expert gets single 5 s clips there, clearly beyond the base model and a commercial
   system.
3. Making them *last* is the hard part; the report shows why and what works.

**Conventions:**
- About 12–15 pages plus an appendix; first person (the artist is the author).
- The artist's viewing is the primary evidence, with metrics in support.
- Every failed approach is reported as a finding, in one or two sentences, with details in the appendix.
- Videos: YouTube (unlisted) + a project page; every figure caption links its video.

---

## Abstract (~180 words)
Goal; approach (Wan 2.2 I2V-A14B, adapters on the low-noise expert: S from my drawings, L from procedural ink
renders); headline results (vs base and Kling; low-noise placement keeps motion; long takes: SVI and VACE, and the
~2.4-step floor between independent generations); deliverables (pipeline, adapters, pieces, page).

## 1. Introduction (~1 p)
- **1.1 Goal:** the drawings, what "looks like I drew every frame" means (marks as contour and form, not texture).
- **1.2 Why it's hard:** style drift; motion becoming camera moves; marks behaving like a print; clips last ~5 s.
- **1.3 Approach in brief.**
- **1.4 Contributions** (4–5 bullets):
  - the pipeline;
  - low-noise-only adapters (S + L);
  - single clips that hold the style, beating the base model and Kling;
  - a study of long takes (continuation vs joining; the joining floor);
  - finished pieces.
- **Fig. 1:** the drawing → frames from our clip (a teaser).

## 2. Background and related work (~1.5 p)
- **2.1** Video diffusion / flow matching (noise level, shift, CFG).
- **2.2** Wan I2V; the 2.2 two-expert split (high noise = layout and motion, low noise = detail).
- **2.3** LoRA; stacking.
- **2.4** Step distillation (Lightx2v); explore vs final mode.
- **2.5 Related work:**
  - inbetweening (ToonCrafter);
  - animating drawings (rigging / Animated Drawings);
  - personalised video (AnimateDiff);
  - NPR line and hatching rendering;
  - long video (video textures, SVI, VACE).

## 3. Problem formulation: why image-to-video (~0.5 p)
- Requirements:
  - one standalone drawing in;
  - motion described by text;
  - every frame drawn in my style, marks redrawn with form;
  - open and trainable.
- **Table 1:** the alternatives and why not:
  - keyframe inbetweening;
  - rigging / mesh warp;
  - per-frame image redraw;
  - video-to-video / motion transfer;
  - text-to-video;
  - 3D NPR.
  Each with our own evidence where we have it.

## 4. Data (~1.5 p)
- **4.1** Corpus: 73 drawings, phone photos. **Fig. 2:** grid.
- **4.2** Preparation (for training) and the inference-input rule (the original photo, not a resampled copy).
- **4.3** Split: 55 / 7 / 11, by drawing.
- **4.4** Procedural ink renders for L: Mixamo figure, cloth cloak, toon masses, hatching, Freestyle lines; 132 clips;
  known flaws. **Fig. 3:** frames showing masses and folds changing.

## 5. Method (~2 p)
- **5.1** Choosing the base model. **Table 2:** candidates (Wan 2.1, Wan 2.2, TI2V-5B, Hunyuan, Wan 2.5+/3.0 hosted-only,
  commercial).
- **5.2** Adapters on the low-noise expert only: the argument; training range and shift; the handover.
- **5.3** S: synthetic motion clips from the drawings.
- **5.4** L: structural adapter from the procedural renders.
- **5.5** Training. **Table 3:** debug / S / L runs.
- **5.6** Inference recipe: explore mode, S1000 ×0.25 + L750 ×1.0, the original photo, the prompt.
  **Fig. 4:** pipeline diagram (two experts, adapter placement).

## 6. System (~0.75 p)
- Sol (Slurm, A100s, `/scratch`); ComfyUI by hand and scripted (title-patched graphs).
- Tools: A/B and sweeps, long-take runner, VACE joiner, join editor (one line each).
- Reproducibility: configs, manifests, experiment log.

## 7. Single clips (~3 p)
- **7.1 Ours vs base Wan 2.2 vs Kling** (the headline), on **3 drawings**: the walking beggar (IMG_3429?), the beggar
  with canes, the woman with the bowl:
  - the same input image (the original photo, cropped only to the frame; resolution per drawing) and the artist's prompt
    (Kling: without the trigger);
  - base = explore mode, 81 frames, no adapters; ours = the same + S1000 ×0.25 + L750 ×1.0;
  - the same seeds for base and ours; the same number of tries per system (e.g. 2; first or best-of-2 for all);
  - Kling: version, settings, date, tries (**from the artist**);
  - the artist's assessment: Kling rigid, puppet-like, lines as stains and texture.
  - **Fig. 5:** 3 drawings × 3 systems × 2–3 time points + face and hatching crops. Video links.
  - **To make:** base + ours on Sol (one job, ~12 clips); Kling (the artist).
- **7.2 The recipe holds across seeds:** clip 24 + 8 seeds, all "keep my art style". **Fig. 6:** seed-grid stills.
- **7.3 How we got there** (diagnostic experiments, each in one paragraph):
  - Wan 2.1 → 2.2 (camera drift; 28% motion with a full-range LoRA);
  - the low-noise placement keeps motion (debug A/B; strength sweep 0.86–1.03). **Table 4:** strength × training;
  - render mode: explore vs final. **Fig. 7:** frames;
  - input preparation (sharpness 3150 vs 6800);
  - L adds cloth motion and redrawn hatching (the artist);
  - rejected: synthetic boil; per-frame redraw filter.

## 8. Long takes (~3 p)
- **8.1 The goal:** endless motion without resolution; what breaks it (resets, halts, style loss, morphing, page
  drift).
- **8.2 Continuing a clip.** **Table 5:**
  - single-frame (C): drifts to generic line art by segments 3–6;
  - multi-frame (B): darkens, gait speeds up;
  - SVI 2.0 Pro (A) and its fixes: page drift fixed by a re-crop (cause unclear); Lightx2v fix fails;
    weaker low-noise SVI drifts;
  - opening with clip 24 (A9, best);
  - dynamic anchor (A11) fails.
  - **Fig. 8:** failure strips (C, B, SVI face/page).
- **8.3 Joining separate clips.** **Table 6:**
  - cuts / dissolves / flow morph / in-betweens: jarring;
  - Wan first-last-frame bridges fail (end frames ignored, darkening);
  - **VACE**: joins at 1.6–1.8 steps vs 2.5–3.1 for cuts; the LoRAs load but barely matter.
- **8.4 Why joins morph: the ~2.4-step floor** between independent generations (72 pairs; end→start worse).
- **8.5 Finishing:** paper and ink normalization, steadying (numbers), the seamless loop, join 4 re-cut.
  **Fig. 9:** a VACE join contact sheet, raw vs normalized.

## 9. Final pieces (~1 p)
- Clip 24; the seed grid; A9 (14.5 s); the VACE take (~27 s) and loop (~24 s).
- **Fig. 10:** stills + QR / links to the project page.
- These are curated, separate from the controlled comparisons.

## 10. Limitations and future work (~1 p)
- **Limitations:**
  - the diagnostics and long takes use one drawing (the beggar); the headline comparison uses three;
  - the artist as the judge;
  - proxy metrics;
  - 5 s per generation;
  - L's renderer (one character, screen-space hatching);
  - the commercial comparison is a single system and a single run.
- **Future work:**
  - VACE extension (continue rather than join);
  - fine-tuning VACE on the clips;
  - articulated training data (artist-drawn sequences);
  - a high-noise structural adapter;
  - more drawings.

## 11. Conclusion (~0.3 p)

## Appendix
- A. Full settings (sampling, adapters, windows) and configs.
- B. Experiment log summary: job IDs → `docs/experiments.md`; media → `docs/media_catalog.md`.
- C. Prompts.
- D. Reproduction commands.

---

**Decided (Dec 10):**
- §7.3: headlines in the main text (one paragraph + key number each, ~1 p), full setups and tables in the appendix.
- §3 "Why image-to-video": its own short section.
- §8 tables: representative runs only; every run listed in the appendix.

- Order of the results sections: single clips (§7) → long takes (§8) → final pieces (§9).
- Videos in the PDF: frame strips, grids, crops, overlays and plots, each with a QR / link (YouTube unlisted;
  project page TBD). Placeholders until the comparison clips and uploads exist.
- Author: **Baaz Singh Jhaj**; chair Dr. Pavan Turaga. First person ("I").
- AI note: Claude Code was used. I did the design, direction, experiment choices and evaluation; Claude did the
  implementation (and drafting assistance).
- Self-distillation goes in Future Work, with a concrete design.
- Slides come after the report.

**Still open:** which still frames go in Figs 5 and 6; the 3 comparison drawings, their prompts and the Kling protocol.
