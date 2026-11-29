# LoRA strategies: style and motion

Last updated Nov 28 2026. This doc covers every LoRA strategy (A: style; B and C: motion), why we chose
Wan 2.2 with a low-noise style LoRA, and the evidence behind that choice.
**Strategy A's detailed execution plan: [`plan-strategy-a-style-lora.md`](plan-strategy-a-style-lora.md).**

## Decision (Nov 28): Wan 2.2, style LoRA on the low-noise expert only

The base model is **Wan 2.2 I2V-A14B**, not Wan 2.1. The style LoRA trains on the **low-noise expert
only** (timesteps 0–900, musubi's documented I2V split). The high-noise expert, which lays out
composition and motion, is never trained, so the style LoRA can't damp motion. Any later motion
LoRA (Strategy B or C below) goes on the high-noise expert. Base-vs-LoRA comparisons are
Wan 2.2 vs Wan 2.2 + LoRA.

**Scope (Nov 29):** stay within Wan 2.2 I2V. Train a low-noise-only LoRA on multi-frame synthetic clips,
with no single-frame samples (they let the model copy the clean conditioning frame and teach nothing across
frames), and keep the high-noise expert's pretrained weights. Strategies B and C, T2V transfer and
conditioning changes are **future work**, only if results justify them (see the plan's §11).

Settled since then: flow shift **3**; finals at ~20 steps without Lightx2v, with the LoRA tested both ways.
Previously open: training flow shift (3, or 5 = the official Wan 2.2 I2V value); whether the final pieces use the
Lightx2v 4-step LoRAs (if so, every LoRA test uses them too).

## Finding: Wan 2.1 doesn't animate the drawings (Nov 27–28)

Evidence so far: one drawing (`old_man_cane`), a handful of prompts, a few seeds. Motion was measured
from the rendered frames: **camera drift** = global shift by phase correlation; **figure motion** =
mean frame difference that remains after removing that shift.

1. **Wan 2.1 turns motion prompts into camera drift.** With a prompt for a side-on walk from left
   to right, base Wan 2.1 (LoRA strength 0, 832×480, 81 frames, seed 1) tilted the camera down
   about 92 px and moved the arm and cane a little. The man never walked. As prompts got more complex
   (walk, cane, step, direction), Wan 2.1 followed less of them. A rewritten prompt produced some
   figure motion, but still weak.
2. **Wan 2.2 follows the same kind of prompt.** On the same drawing with similar prompts, Wan 2.2 (Lightx2v 4-step,
   640×640) produced real figure motion: motion uneven across the frame (median 11 px, 90th
   percentile 29 px first→last), not a uniform camera slide.
3. **A LoRA on our synthetic clips damps motion, quickly.** The Wan 2.1 debug LoRA (60 steps,
   12 clips, all timesteps) at strength 1.0 against strength 0, same seed and settings:

   | | LoRA 0 | LoRA 1.0 |
   |---|---|---|
   | Camera drift by frame 80 | 92 px | 45 px |
   | Figure motion after removing drift (frame 80) | 0.18 | 0.05 (about ¼) |

   A full-range 3000-step run would very likely have frozen the figures. This is the main reason
   for training only the low-noise expert.

**Caveats:** the Wan 2.1 runs had worse framing (a portrait drawing cropped to its torso in
832×480) and no Lightx2v, so some of the gap may be the setup. For the report, rerun 3–5
drawings × the same prompts on both models with matched framing (480×832 for portrait), headless,
and report camera drift and figure motion per clip.

Artifacts (on the Mac): `~/applied_project/comfy_output/side_by_side_strength0_vs_1.mp4`,
`debug_lora_strength{0,1}.mp4`, and the frames in `animate/` (the workflow is embedded in each PNG).

---

The strategies below were written before this decision. A is now "Wan 2.2 low-noise only"; B and C
become motion LoRAs on the high-noise expert.

## The problem

Our style LoRA is trained on **synthetic clips** (`data_prep/warp_clips.py`). Each one is a single
drawing moved slightly as a whole: a pan of 2–5% of the frame, a rotation or sway of 1–3°, a 4 px
"breathe". That teaches the line style well, but it also shows the model thousands of examples in
which an ink drawing barely moves. Over a long run (3000 steps) the LoRA could learn that **ink
drawings stay still**, which works against what we want: walking, wind, collapsing figures.

What we've seen so far: the debug LoRA (60 steps) produced frames that looked almost identical.
That is unconfirmed, because it was viewed as a frame grid and there was no strength-0 baseline.
See *Confirming* below.

In I2V the drawing is frame 0, so the look is already given. The LoRA's real job is to **keep the ink
style intact while things move, and move the way hand-drawn ink would.** The synthetic clips only
teach the first half.

## Confirming the problem (A/B test)

Use the official Wan 2.1 template with the same drawing, prompt, negative and **fixed seed**, and change only
the LoRA strength (0, 0.5, 1.0). Watch the results as videos, not frame grids, and use a prompt with
obvious motion (e.g. the wanderer's diagonal walk, clip 10 in `wan22_zeroshot/prompts.md`).

| Result | Meaning |
|---|---|
| Strength 0 moves, 1.0 frozen | The LoRA suppresses motion. Confirmed. |
| Both frozen | The prompt or settings are the cause, not the LoRA. Drop "the drawing stays exactly as it is". |
| Both move about the same | The LoRA is fine; the earlier result was a frame-grid artifact. |

---

## Strategy A: style LoRA on low-noise timesteps only (baseline)

A diffusion model sets **motion and composition in the high-noise steps** and **fine detail such as
line texture in the low-noise steps**. If we train only on low-noise timesteps (musubi
`--min_timestep/--max_timestep`, values 0–1000), the LoRA learns the strokes and never sees motion,
so it can't learn to suppress it.

- **Data:** what we have now (73 drawings, synthetic clips).
- **Cost:** a config change, then the same ~12 h run.
- **Risk:** the style effect may be weaker than with full-range training. The LoRA weights still
  apply at every step during generation, so behaviour at the high-noise steps (where it wasn't
  trained) needs checking.
- **Status:** **chosen, in its Wan 2.2 form (Nov 28).** On Wan 2.2 the risk above goes away: the
  LoRA loads only on the low-noise expert, which only runs during the low-noise steps. What it needs:
  - the **fp16 low-noise expert** for training (musubi can't train on the fp8_scaled files ComfyUI
    uses);
  - `task: i2v-A14B` and the low-noise model as the DiT;
  - latents re-cached with `--i2v` and without `--clip` (Wan 2.2 has no CLIP image encoder);
  - the Wan 2.2 workflow rebuilt from the official template, with a LoRA node on the low-noise branch only.

  The Wan 2.1 `main_r32_lo` config is superseded and never ran.

## Strategy B: self-distillation from Wan 2.2 zero-shot

Use Wan 2.2 (which already moves well) to animate our own drawings, keep the clips where the motion
is good **and** the ink holds up, and train on those. The LoRA then learns our style on real,
believable motion.

**How many**
- Wan I2V motion/effect LoRAs typically use **20–60 good clips**.
- Target: **40–60 kept clips across 25–30+ different drawings**. Variety across drawings matters
  more than clips per drawing, or the LoRA learns "the umbrella man walks" instead of "ink figures
  move".
- Each 81-frame clip can be cut into **two 33-frame training clips**.
- Expect to keep about **a third** (failures: morphing, extra limbs, style washing out late in the clip,
  odd props). So **generate ~120–180**.

**Pipeline**
1. Write 4–6 generic motion prompts that fit the corpus (walking with a staff, wind in rags, a head
   turn while breathing, a slow camera push-in, …). The figures are all similar, so prompts don't
   need to be written per drawing.
2. Use **train-split drawings only**, so test drawings stay unseen for the final comparison.
3. Batch-generate headless with Wan 2.2 + Lightx2v 4-step: about 1–1.5 min per clip, so ~120 clips is
   2–3 GPU hours overnight. *Needs:* the Wan 2.2 workflow rebuilt from ComfyUI's official template
   (the hand-written `wan22_i2v.api.json` can't use the Lightx2v LoRAs yet).
4. Review on a pick sheet and mark keepers.
5. Cut keepers into 33-frame clips, caption them `baazink style, <motion>`, add them via
   `data.extra_datasets`, and train.

**Cost:** about 3 days of work, mostly vetting clips and re-running failures. **Risk:** the LoRA
also learns Wan 2.2's own artifacts and its idea of motion, and the result can't be better than the
best zero-shot clips.

## Strategy C: self-filmed footage converted to line art (motion LoRA)

We film the motions we want and run every frame through a line-art filter. The result is a figure
with real weight and timing, drawn as black lines on white. This is a machine version of
rotoscoping (reference look: a-ha's *Take On Me*, *A Scanner Darkly*). The filter's slight flicker
from frame to frame resembles hand-drawn line boil, which is a quality we want.

This trains a **separate motion LoRA**, which is stacked at inference with the style LoRA from Strategy A.

### Filming
- **Shot list:** motions the showcase pieces need, e.g. a hunched walk leaning on a stick (a broom
  handle works), a slow collapse to the knees and getting back up, shrugging a heavy bag higher on
  the back, a blanket or rags over the shoulders with a fan blowing on it, a slow head turn while
  breathing, sitting down and standing up. Optionally add effects (smoke, ink in water), filmed or
  taken from Pexels/Pixabay.
- **Setup:**
  - One person, full body in frame.
  - A **plain wall** behind, with even light and no hard shadows.
  - The phone on a stand or stack of books, held **static**.
  - 2–10 s per take, no cuts.
- **Amount:** **20–30 takes** (an afternoon). Each take can yield several 33-frame clips, which
  gives the 30–60 training clips we're targeting.
- **Rights:** our own footage, so there are no licensing questions.

### Conversion (to build: `data_prep/lineart_video.py`)
1. Trim and resize to 480p (portrait or landscape to match the figure) at 16 fps.
2. Convert each frame to line art. Candidates, to compare on one test clip first:
   - **XDoG** (OpenCV only): bold, graphic-novel outlines, fast.
   - **informative-drawings** (Chan et al., CVPR 2022): the most pen-sketch-like.
   - **Anime2Sketch**: cleaner and thinner, more manga-like.
3. Optionally smooth across frames if the flicker is too strong.
4. Cut into 33-frame clips and write a caption `.txt` next to each.

### Training
- Captions get their **own trigger**, describing the motion: `handdrawn motion, a hunched man walks
  slowly leaning on a cane`. Not `baazink style`: these aren't the artist's drawings.
- Train on the **full timestep range**, since motion is the point. It's a shorter run than the style
  LoRA, with fewer clips.
- Feed the clips in through `data.extra_datasets` (dirs of MP4 + `.txt`), which already exists.
- At inference, chain **two LoRA nodes**: style (Strategy A) + motion (this). Tune each strength
  separately.

### Cost and risks
- **Cost:** about 1–1.5 days (an afternoon of filming, about half a day for the conversion script, then
  automatic conversion and light vetting). About half the effort of Strategy B, because the content
  is controlled up front instead of filtered after generation.
- **Risks:**
  - **The look is generic line art, not the artist's hatching.** Handled by keeping it a separate
    LoRA stacked on the style LoRA.
  - **The filter struggles on busy backgrounds**, which is why we use a plain wall.
  - **The motion LoRA can pull toward a "filtered video" look** (thinner, cleaner lines). Handled
    with LoRA strength.
- **First step:** film one test clip, convert it with each filter locally, and compare before
  filming the rest.

### Other footage sources (not chosen, kept for reference)
| Source | Notes |
|---|---|
| Mixamo + Blender Freestyle | Free mocap (old-man walks, cane walks, idles) rendered as clean line art from any angle. Stiffer motion. This is how the MixamoLine240 dataset was built. |
| Pexels / Pixabay | Free to modify; best for effects (smoke, ink in water, cloth). Check the license for AI-training terms. |
| Muybridge motion studies (1880s) | Public domain, plain grid backgrounds, but only 12–24 frames per sequence. |
| Public-domain hand-drawn animation (McCay, Cohl) | Real ink-on-paper boil and timing, but cartoony motion. |
| YouTube, films, anime, Kinetics-style research sets | Avoid: copyright or non-commercial licenses. |

---

## Combining

The style LoRA and a motion LoRA can be **trained separately and stacked** in ComfyUI (two LoRA
nodes with separate strengths), so style and motion can be tuned independently. Give the motion LoRA
its own trigger (e.g. `handdrawn motion`), not `baazink style`.
