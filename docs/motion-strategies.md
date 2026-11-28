# Keeping motion: LoRA training strategies

Last updated Nov 28 2026. This doc lists the options; nothing here is decided until it has been tested.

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
- **Status:** recommended as the safe deliverable for Nov 30.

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

## Strategy C: curated motion dataset

Under discussion. See the next section of the conversation / to be filled in once the approach is
chosen.

---

## Combining

The style LoRA and a motion LoRA can be **trained separately and stacked** in ComfyUI (two LoRA
nodes with separate strengths), so style and motion can be tuned independently. Give the motion LoRA
its own trigger (e.g. `handdrawn motion`), not `baazink style`.
