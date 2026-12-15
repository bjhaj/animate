# Experiment log

One entry per experiment: question, setup, job IDs, where the outputs are, the artist's assessment, decision.
(Sprint plan §0.1 item 6.) Newest first.

## 2026-12-15 · A morph measure checked against the artist's eye

**Question.** The join scores rated the 33-generated take as good as 25 although the artist sees it morph more. Is
there a measure that agrees with the eye, so seeds can be screened without watching each one?

**Setup.** Blind pairwise rating page (claude.ai artifact, `~/applied_project/morph_rating/`): 57 VACE joins from the
17/25/33-generated runs, each as 1.5 s real + join + 1.5 s real, normalized, unlabelled, shown in random order and
side, with "left / right morphs worse / about the same" and a note. 60 pairs: 27 window, 27 seed, 2 re-cut, 4 repeats
with sides swapped. Measures scored on the same clips (`~/applied_project/adhoc_tools/score_measures_vs_ratings.py`).

**Ratings.** 25 "same", 35 decided. Repeats: no reversals; 2 of 4 identical, the other 2 went "same" -> a pick.
Window tallies (worse/worse/same): 17 vs 25: 4/1/4; 17 vs 33: 3/2/4; 25 vs 33: 3/4/2. Notes: the giveaway is the
face or pose *snapping* (moving too fast, jumping between poses), the face going liquid or re-hatched, hair texture
changing, the body shrinking: "the rapidity is what gives transitions away".

**Agreement** (32 decided pairs, repeats left out; share where the measure ranks the artist's "worse" clip higher):

| measure | agrees | p (one-sided) |
|---|---|---|
| blurred flow residual on ink, p90 over the join / real median | 72% | 0.01 |
| head speed, mean over the join / real median | 72% | 0.01 |
| blurred flow residual, mean | 69% | 0.03 |
| DINOv2 face identity vs the real ends | 66% | 0.06 |
| VACE join score (what joins and seeds were picked by) | 45% | chance |
| VACE max step | 53% | chance |

12 measures were tried on one small set: 72% is optimistic, and head speed was added after reading the notes. As a
check on the finished take (B7), the five worst-morph moments the residual finds all sit inside VACE joins (1, 2, 3,
5).

**Conclusions.** The join score used so far does not see what the artist sees; seed picks made by it were in effect
random with respect to morphing. Blurred flow residual and head speed are usable screens (`evaluation/morph.py`:
`residuals`, `head_speeds`), not judges: they agree with the eye about 3 times in 4. The joint test reports them,
normalized by the video's own median, overall and near window boundaries.

**Joint config fixed after the probe.** `closed_loop` needs `context_schedule: looped_uniform`; added an
`anchored_20s` variant with `retain_first_frame: true` (every window sees the drawing's frame).

## 2026-12-14 · Joint generation test (queued)

**Question.** The joined take reads as ~3 s clips morphing into each other: clips generated independently never agree
(pose, every hatch mark), so every join morphs, whatever the joiner. Can the walk be ONE generation instead?

**Setup.** `src/animate/infer/joint.py`, `configs/joint/beggar_joint_test.yaml`, `slurm/joint.sbatch`. The clip-24
recipe (photo, explore mode, S1000 x0.25 + L750 x1.0), with ComfyUI's context-window node on both experts: overlapping
81-frame windows (32 shared), fused at every sampling step; tiled VAE decode. Variants: 20 s straight, 20 s closed
loop (last window wraps onto the first), 40 s straight. The runner probes the server's node inputs first.

**Why the 33-generated VACE take doesn't count against this.** Artist (Dec 14): the 33-frame take is worse than 25,
"highly morphing and the faces constantly move and phase", although its scores look as good or better (largest step
1.36-1.87 vs 1.61-1.89). The current metrics don't see morphing; a flow-residual / face-stability measure is needed.

**Look for.** Same man across 20-40 s (timeline strips), no seams at window boundaries, a seamless loop, motion that
doesn't stall.

## 2026-12-10 (evening) · VACE joins of the 9 clip-24-recipe clips

**Setup.** Wan 2.2 Fun VACE A14B, fp8 (`slurm/download_vace.sh`), core ComfyUI graph `wan22_vace_join.api.json`
(20 steps split 10/10, CFG 3.5, shift 5, Lightx2v off). At each join, `context` real frames on each side are kept and a
gap of 2*replace + new frames is generated (mask 1 = generate). `src/animate/infer/vace_join.py`, specs in
`configs/vace/`. The 9 source clips and the join-search order and cuts are in `configs/takes/beggar_pool.yaml`.
Videos: `docs/media_catalog.md` §2.

**LoRA check.** S and L match the VACE low-noise model 400/400 modules (100%), as on I2V.

**Baseline (test join clip24 f65 -> seed11 f26, a 2.3-step hard cut on this measure).** All 4 variants: steps through
the gap 0.7-1.8, no stall; 33 window (8 + 17 + 8): max 1.56 / 1.82, ink 1.00-1.05, darkness 0.94-0.96, face detail 0.82-0.83;
25 window: face 0.59-0.70. Artist: "looks amazing." -> 33 window.

**LoRA ablation (33 window).** E0 / S 0.25 / L 0.5 / S+L / S 0.5 + L 0.5 / reference image: max step 1.53-1.63, face
0.78-0.83. The LoRAs act (generated frames differ by 2.3-5.9 grey levels, growing with strength) but with negligible
effect: VACE is driven by the context frames. -> E0.

**Full take (8 joins x 2 seeds).** 431 frames, 26.9 s. The seed score first summed the excess over a normal step and
kept slow-then-jumping seeds at 5 joins (worst 2.35); with the largest jump weighted most, the worst join is 1.82 (hard
cuts 2.54-3.08). Loop: closing join seed21 f59 -> clip24 f30, max 1.80, face 0.93; cycle 23.9 s.
Artist: "overall decent" but line-thickness differences and some unnatural jumps/morphing. "VACE bridges similar
frames well but distorts when the endpoints are far apart."

**Why.** Across all 72 pairs of the 9 clips, the best-matching cut is 2.88 normal steps on median and 2.45 at best (2.36
with a wider search; end -> start of the next clip: 3.28 / 2.78). Independent generations differ in pose and in every
hatch mark; VACE must morph one drawing into another.

**Post-processing (local, VACE frames only).** `--normalize`: paper replaced by the real frames' paper (blended A -> B),
ink darkness matched (gain 0.99-1.08); the VACE frames' paper had been up to 4-5 levels darker and their ink up to 5%
lighter. `--steady`: each join's sideways shift of the figure (13-24 px at joins 1, 2, 4, 7, 8) re-timed to glide over
~3 s; the worst 1-s sideways shift drops from 27 to 18 px (take). Artist on the normalized take: "pretty good"; the loop
"looks pretty good"; join 4 (seed13 -> seed22) morphs too much -> re-cut (2.79 -> 2.60 steps, 4 seeds,
`beggar_pool_loop_v2.yaml`). Longer gaps (25 / 33 generated) queued: `beggar_pool_long{,33}.yaml`.

## 2026-12-08 · Long take, round 2: SVI fixes (A2-A6h)

All SVI, 3 segments x 3 seeds, scored against clip 24. Kept segments 1 / 2 / 3:

| Run | Change | Motion (clip 24: 6.7) | Darkness (89) | Artist |
|---|---|---|---|---|
| A2 | 6 steps (official 3+3) | 4.3 / 4.6 / 4.9 | 89 / 91 / 87 | No drift, but an easel / studio appears at the left edge (segment 3, all 3 seeds: 13-60 px strip) |
| A3 | SVI 0.7 on both experts (4 steps) | 4.2 / 6.3 / 8.3 | 83 / 102 / 105 | Lots of style drift |
| C x6 | single-frame, 6 segments | 5.9 ... 8.0 | 90 ... 93 | Style drift: by segments 3-6 hatching thins, masses fade, lines turn into smooth comic outlines (ink metrics barely move: they miss the change in character) |
| A5 | A2 on the re-cropped photo (sketchbook rings removed by the artist; exact 9:16 around the drawing so the bowl isn't sliced) | 4.2 / 4.9 / 6.7 | 90 / 95 / 96 | Lines don't shift as much as they should. Measured: 0 px off-page strip in all 9 candidates; the straight staff becomes a crook-handled cane from segment 2 (all 6 candidates) |
| A6 | A5 + Lightx2v 0.5 on the high-noise expert (SVI authors' fix) | 4.2 / 5.4 / 4.7 | 90 / 97 / 98 | Doesn't walk; a lot more style drift |
| A6h | A6 + head-turn prompts for segments 2, 3 | 4.2 / 6.2 / 4.2 | 90 / 95 / 99 | Doesn't walk; a lot more style drift |

**Conclusions.** The off-page drift went away with the new input image (0 px in all six runs on it, vs. segment 3 of
both runs on the original photo). Why is unclear: the sketchbook rings and the smudge were outside ComfyUI's centre
crop of the original photo too, and the bowl wasn't cut there either (32 px margin); the two views differ by 13 px
and 2.5% scale. The SVI authors' Lightx2v fix does not transfer to this setup; Lightx2v stays at 1.0. SVI's anchor prevents
the drift that single-frame chaining (C) shows, at the cost of calmer marks.

**Next.** A7a (A5 + SVI 0.5 on the low-noise expert only) and A7b (A5 + L at 1.5), both with "cane" -> "stick" in the
prompt.

**Round 3 (A7, all on A5 + "cane" -> "stick").** Kept segments 1 / 2 / 3; no off-page strip in any.

| Run | Change vs. A5 | Motion | Darkness | Join steps | Artist |
|---|---|---|---|---|---|
| A7a | SVI 0.5 on the low-noise expert | 4.9 / 7.8 / 7.9 | 97 / 118 / 122 | 3.3 / 1.7 | |
| A7b | L at 1.5 | 4.3 / 6.1 / 5.6 | 91 / 98 / 101 | 1.9 / 1.6 | |
| A7c | head-turn prompts (segments 2, 3) | 4.3 / 6.3 / 5.4 | 90 / 95 / 98 | 1.8 / 1.1 | **Looks best** |

A7a darkens heavily (the face turns into a black mass), like A3: lowering SVI on the low-noise side trades style for
liveliness. "stick" did not remove the crook-handled cane: it appears in every SVI run on the new crop, already in
segment 1. **Decision:** A7c, extended to 12 segments (~57 s) as a length test.

**Reference.** The artist: clip 24 (`firsttoendbeggar.mp4`, plain I2V, 4 steps, S1000 x0.25 + L750 x1.0, original
photo) is "by far the best generation we've ever made". SVI takes keep the features but the lines shift less.
Next: A8 = A7c at 4 steps; A8b = A7c + L 1.5; A9 = A7c opened with clip 24 itself (SVI continues from its
re-encoded last frames).

**Round 4 (Dec 8-10).** A9 (A7c opened with clip 24) is the best long take (14.5 s): the artist is "overall very
satisfied". Remaining flaw: SVI keeps the anchor almost perfectly everywhere except the face and feet, the most
ambiguous parts of the drawing; as the pose moves away the face lightens and loses its roughness (the nose
especially). Overall ink and darkness stay flat (88 / 89 / 91), so the change is local. A8 (4 steps): not bad, but
loses the roughness of the face. A7a: rough, but massive drift. Next: A10 = A9 + S at 0.5; more clip-24-style single
clips (same recipe, new seeds) as candidates to open a take.

**Clip-24 recipe, 8 new seeds (Dec 10, `clip24style_a/b`, seeds 11-14, 21-24).** Plain I2V from the original photo, the
artist's prompt as written, explore mode (4 steps), S1000 x0.25 + L750 x1.0. The artist: "they look awesome. They
really keep my art style." Measured: ink and darkness match clip 24 closely in all 8 (style cost 0.03-0.07); motion
4.9-5.5 vs clip 24's 6.7 (clip 24 moves the most). Comparison: `~/applied_project/longtake/compare/clip24_seeds_grid.mp4`.
**Reading:** the recipe itself, not one lucky seed, keeps the style within a single 5 s generation; the style losses
seen in this project come from continuing past one generation (C: drift; SVI: the face and feet soften).

**Dec 10, joining and anchoring (all rejected by the artist):**
- *Pool take* (`compare/pool_take_*.mp4`): the 9 clips joined mid-stride by the join search. Best joins still
  2.5-3.1 normal steps. Hard cuts, 3-frame dissolve, optical-flow morph, 2 inserted flow in-betweens: "jarring".
- *Wan bridges* (`configs/takes/beggar_pool.yaml`, outputs/takes/beggar_pool_bridged): first-last-frame with 5 frames
  of the outgoing clip + 4 new + 4 of the incoming clip, 2 seeds per join. Worse than the cuts: Wan ignored the end
  frames (its version of the incoming clip's frames 3.4-5.7 steps from the real ones; 4.2-6.7-step jump into the
  incoming clip), 3-4-step jumps at latent-group boundaries, new frames darker (darkness 96-109 vs 89). The I2V
  expert is not trained to land on an end frame. Candidate for next time: VACE clip joining (masked in-filling with
  context frames from both clips).
- *A11, dynamic anchor* (each SVI segment anchored on the pool frame closest in pose): "unimpressed". After segment 2
  the SVI poses matched no pool frame well (pose distance 22-28 vs 0.6 for the first anchor), so the anchors were far
  from his actual pose and couldn't hold the face.

**Decision.** Final long take: A9 (14.5 s). Style showcase: the clip-24 seed grid.

## 2026-12-07 · Long take, round 1: SVI 2.0 Pro vs multi-frame vs single-frame continuation

**Setup.** `docs/longtake_sprint.md`. Beggar (original photo), the approved configuration (explore, S1000 x0.25 +
L750 x1.0, 81 frames), 3 segments x 2 seeds per approach, each candidate scored against clip 24
(`beggar_clip24.mp4`). Jobs 3372737-40 (one A100 each, ~5 min of rendering per approach).
Outputs: `$ANIMATE_ROOT/outputs/longtake/beggar_take_*`; side-by-sides in `~/applied_project/longtake/compare/`.

**Measured (kept segments 1 / 2 / 3; clip 24: ink 7.6%, darkness 89, motion 6.7):**

| | Darkness | Motion | Join jump, 1->2 / 2->3 (x a normal step) | Coloured (off-page) area |
|---|---|---|---|---|
| A: SVI | 87 / 87 / 87 | 2.8 / 3.5 / 4.0 | 2.5 / 1.9 | 3 / 3 / **16%** (desk revealed in seg 3, both seeds) |
| B: 5 frames | 90 / **116 / 129** | 5.9 / 12.9 / 18.3 | 2.4 / 1.5 | 4 / 9 / 11% |
| B: 9 frames | 90 / **120 / 133** | 5.9 / 12.7 / 17.6 | 3.2 / 1.6 | 4 / 12 / 14% |
| C: 1 frame | 90 / 90 / 90 | 5.9 / 7.7 / 7.8 | 1.9 / 0.9 | 4 / 2 / 1% |

SVI overlap check (verifies the trim): new frames 1-4 match the previous segment's last 4 frames (offsets -4..-1);
frame 0 is not the anchor (difference 15 vs 5 to the previous segment). Dropping frames 0-4 is correct.

**Artist's assessment.** SVI "was so close to being really great", but the beggar walks off the page (measured: his
position holds within ±10 px; the view pans off the sheet onto the desk and another page in segment 3), he walks
really slowly, and there is limited head movement. B (both 5 and 9 frames): "terrible at keeping the style quality". It becomes increasingly black and white, and the
gait speeds up. 9 frames looks worse still: lines thicker and blurred. This matches the measurements (darkness 90 ->
116-133, motion more than doubling). C: (pending).

**Interpretation.** SVI carries motion across segments, including a slow camera drift, which accumulates; plain I2V
(C) restarts from a frame each time and does not. Multi-frame conditioning (B), which the base model was not trained
for, darkens and agitates the marks with each segment.

**Decision / next.** The scoring gets an off-page term (coloured area above the reference). One time-boxed SVI
round, one change each, 3 seeds per segment: A2 = 6 steps (official 3 + 3 schedule), A3 = SVI strength 0.7. C is
the fallback.

## 2026-12-06 · Input preparation matters (loop tool v1-v3)

The scripted loop clips looked clearly worse than the same settings run by hand in ComfyUI, although every render
setting (LoRAs and strengths, steps, cfg, shift, Lightx2v, prompt, negative, size) was identical. Cause: the
starting image. v1 fitted the whole photo onto a white canvas (smaller figure, paper bands, page edge, grey);
v2 centre-cropped like ComfyUI but resized with a smoothing filter, which halved the line sharpness of the input
(Laplacian variance 3150 vs 6800 for ComfyUI's bilinear resize; frame 0 of the clips 1776 vs 2765). v3 hands
ComfyUI the original photo, so the input is identical to the hand runs. Note: the earlier sweeps (`style_diag`,
`strength_explore`) used the cleaned, smoothly resized drawing: their comparisons between variants are fair, but
their absolute quality is below what the same settings give from the original photo.

## 2026-12-05 (evening) · First hand tests of L (Blender LoRA), preliminary

**Setup.** ComfyUI by hand, explore mode (`wan22_i2v.api.json`: Lightx2v 4-step, cfg 1), beggar drawing (IMG_3429),
L = `wan22_L_ink_r16` at step 750 of 1500 (mid-training, converted early), alone and stacked after a style LoRA at
partial strength (LoRA 2 slot, low-noise branch only).

**Artist's assessment.** Early results "seem great": L captured cloth dynamics and kept the rough cross-hatching
and the boiling quality of the drawings; "huge results/benefits", more than the style LoRA alone.

**Interpretation (to confirm).** The Blender renders lay hatching in screen space and re-form it every frame (a
known limit of the renderer, docs/geometry_aware_ink_animation_sprint.md §0.1 item 4). L appears to have learned
this as marks that are redrawn per frame, i.e. the hand-drawn "redraw/boil" look the project wanted (Dec 3), while
the cloth motion carries over from the simulated cloak.

**Next.** Final L checkpoint (step 1500, ~23:00 Dec 5) → systematic sweep: L checkpoint x L strength x style
strength (from `strength_explore`), beggar, 2 seeds. Save the best hand-made clips (ComfyUI embeds the settings).

## 2026-12-05 · Render-mode diagnosis sweep (`style_diag`)

**Question.** The style LoRA looked right in explore mode but, in final mode, lost the look, the face drifted and
blurred. Is that the LoRA (amount of training), the guidance (cfg 3.5), the sampling steps, the handover point,
or the prompt?

**Setup.** One drawing (`IMG_3429`, hunched beggar with bowl and cane, portrait 480x832), 81 frames @ 16 fps,
new style-free negative prompt (configs/infer.yaml). 15 variants x 2 seeds with the original prompt, plus
6 variants x 1 seed with a "calm" prompt (minus "Shadows on his face shift as he turns his head." and "Lines
shift and boil."). Variants: configs/sweeps/style_diag.yaml.
- explore = Lightx2v 4 steps (2 high + 2 low), cfg 1; final = 20 steps (10 + 10), cfg 3.5, no Lightx2v.
- LoRAs: none; debug (100 steps, 6 drawings, rank 16); S = wan22_lo_r32 (rank 32, 55 drawings) at 250 / 500 /
  1000 / 3000 steps, and 3000 at strength 0.6.
- Final-mode setting changes on S3000: cfg 1 on the low-noise half; that + handover at step 8; 40 steps;
  handover at step 8.

**Jobs.** Sol array jobs 3213386 (6 GPUs, 30 clips) and 3213387 (2 GPUs, 6 clips); ~6 min per final clip,
~1 min per explore clip on an A100. Outputs: `$ANIMATE_ROOT/outputs/sweep/diag_beggar{,_calm}/`; side-by-side
videos with descriptions: `~/applied_project/sweep_results/compare/` (GUIDE.md lists every tile).

**Artist's assessment (per comparison video).**
1-2. Explore vs final: in final mode (S3000 and debug) the figure ripples and bounces in place instead of
   walking, and moves much less; with seed 2 (he looks down, then back) the final-mode faces distort into thinly
   hatched blobs, while explore keeps the face's shape and angles. S3000 explore and debug explore look similar;
   debug's face moves a bit more and is less locked to the pose.
3. Final mode, no LoRA vs debug vs S3000: motion is bad in all three (bouncing in place, rippling); the base
   loses the face quickly; debug and S3000 look alike.
4. Explore mode, no LoRA vs debug vs S3000 vs S1000: the best set; the beggar actually walks. The LoRAs keep the
   face exactly and keep the rough shape of the feet, but are less flexible; the base has more flexible motion
   and stronger contrast between darks and lights. The artist slightly prefers the base here.
5. Original vs calm prompt: very slight difference in final mode, none in explore; final mode still doesn't
   move forward.
6. Final-mode setting changes (cfg low 1, combo, 40 steps, handover 8): none fix the motion.
7. S checkpoints 250-3000 and strength 0.6 in final mode: motion bad in all.

**Measured motion** (figure motion after removing camera drift, relative to the no-LoRA clip of the same mode
and seed): explore: debug 0.96 / 0.93, S3000 0.93 / 0.91, S1000 0.93 / 0.93 (seeds 1 / 2). Final-mode LoRA
variants vs no-LoRA final: 0.87-0.94.

**Conclusions.**
- The bad motion and the face loss in final mode come from final mode itself: they occur without any LoRA, and
  no final-mode setting tried (low-half cfg, handover, 40 steps) or checkpoint fixes them.
- Explore mode (Lightx2v 4-step, cfg 1) gives real walking, keeps the face, and keeps the LoRA's look.
- In explore mode the LoRAs cost ~4-9% of the motion and some flexibility and contrast; on this one drawing the
  artist slightly preferred no LoRA. One drawing can't decide base vs LoRA.

**Decision.** Explore mode becomes the main render mode (comparisons, L/M evaluation, final pieces). This
reverses the plan's "undistilled inference as the principal comparison" (sprint plan §5 C3) on the evidence
above. Next: base vs LoRA strength/checkpoint in explore mode on 4-5 val drawings, scored by the artist.
