# Endless beggar: design (chained walk)

Status: **superseded later on Dec 7 2026 by `docs/longtake_sprint.md`** (a long take, no loop; SVI Pro /
multi-frame / single-frame continuation). §1 (the feel) and §3 (why not bridges) still apply.

## 1. The piece and its feel

**One line:** the beggar from drawing IMG_3429 walks forward forever and never arrives: *endless motion without
resolution*.

**What it should feel like**
- **Labored, continuous, unresolved.** He shuffles on with his cane and holds the bowl out. He leans and limps,
  glances back now and then, and turns forward again. Nothing happens: he never stops, never arrives, and never
  goes back to where he started. Each step leads straight into the next.
- **He walks, but goes nowhere.** He stays in about the same spot on the page while walking, like a treadmill
  (measured: his centre moves under 15 px per 81-frame clip on a 480 px frame). This fits the theme: the effort is
  real and the progress is none.
- **Still the artist's drawing, but alive.** Black ink on white paper, with the drawing's rough cross-hatching
  and line weight. The marks shift and re-form as he moves (the quality L brought out in the hand tests: cloth
  that moves, hatching that boils), but the figure holds together. It never melts, morphs, or thins out into a
  different, finer hand.
- **Locked-off camera.** No zoom, no pan, no drift. The page is the stage.
- **No visible seams.** The viewer can walk up at any moment; a gallery screen plays it on repeat, and there should
  be no point where it obviously restarts.

**What breaks the feel** (these are what the artist checks for):

| Breaks it | Why | Seen in |
|---|---|---|
| Returning to the drawing's standing pose | Reads as a reset, i.e. a resolution | v1 (bridges back to the drawing) |
| Halting or a restarted step at a join | He seems to stop; the motion stops flowing | v1 joins |
| Sections with thin, faded, sparse lines | No longer the artist's drawing | v2 bridges (§3) |
| Morphing, melting, face changing identity | The figure stops being the same man | short bridges, long chains (risk) |
| Camera drift or zoom | Breaks the page-as-stage look | final mode (style_diag) |

The prompt carries the feel and is **used as written, never made "steadier"**:

> baazink style, black ink drawing on white paper. A hunched old beggar shuffles slowly toward the left of the
> frame, leaning on his walking stick with each step. He holds a small bowl out steadily in front of him in his
> right hand. His head stays turned toward the left, looking ahead in the direction he walks with weary, hopeful
> eyes, with only a couple of brief, slight glances back toward the right before turning forward again. His body
> sways with his uneven, limping steps, the cane planting and lifting in rhythm. His shadow on the ground moves
> with him. Shadows on his face shift as he turns his head. Lines shift as he moves. Locked-off shot, no zoom, no
> pan. Slow, labored, melancholic motion.

## 2. The idea in one picture

```
drawing ──I2V──► segment 1 ──handoff frame──I2V──► segment 2 ──handoff──► … ──► segment N
                 (3 seeds,                         (3 seeds,
                  keep best)                        keep best)

long take = seg1[10:h1] + seg2[1:h2] + … + segN[1:]          (h = chosen handoff frame)
loop      = long take, cut once where a late frame matches an early frame (the seam)
```

Each new clip starts from a frame of the previous clip, so he keeps walking. The drawing appears only at the very
start of segment 1, and that part (before he is moving) is never shown.

## 3. Why not bridges (what we learned, v1-v3)

- **v1** joined walking clips with first-last-frame (FLF) bridges back to the drawing. He walked, stopped,
  returned to the pose, and set off again: a halting reset each time.
- **v2/v3** joined 8 walking clips mid-stride. No pair of clips matched closely enough to cut directly (the worst
  join was ~3x a normal frame-to-frame step), so all 8 joins became FLF bridges.
- **The bridges lose the style.** They used the same LoRAs and settings as the walks; the difference is FLF mode
  itself. Measured on v2 (ink = share of the frame covered by marks; darkness = how dark those marks are):

  | | start | middle | end |
  |---|---|---|---|
  | walking clips | 6% ink, darkness 81 | ~8.3%, 88 | ~8.5-9%, 89 |
  | bridges | ~7.5%, 82 | ~7.5%, 82 | ~7.5%, 83 |

  Walking clips **build up** ink as they play: the look strengthens. Bridges start from a rich late frame and
  settle back to sparser, lighter marks. The artist saw this as "very fine line" that loses the style. Our reading:
  pinned at both ends, the model fills the middle cautiously, and short bridges (17 frames) make this worse.
- **Input preparation** also mattered (v1 letterboxed the photo; v2 softened it); `docs/experiments.md`, Dec 6.
  The chained design keeps v3's fix: ComfyUI receives the original photo.

Chaining uses only plain image-to-video, the mode that gives the walks we like, so there is no FLF.

## 4. Inputs

| Input | Value | Notes |
|---|---|---|
| Drawing | `IMG_3429.jpg`, original phone photo | Sent as is; ComfyUI centre-crops and resizes to 480x832 (as in the hand tests) |
| Prompt | §1, verbatim, the same for every segment | |
| Style LoRA (S) | `wan22_lo_r32` step 1000, strength 0.25 | Low-noise expert only |
| Blender LoRA (L) | `wan22_L_ink_r16`, strength 1.0 | Step 750 (hand tests) or 1500 (final): to decide (§8) |
| Render mode | explore: Lightx2v 4 steps (2 high + 2 low), cfg 1, shift 5 | Final mode ripples in place (style_diag) |
| Clip length | 81 frames @ 16 fps (~5 s) | |
| Segments `N` | 6 (default) | ~25-30 s long take |
| Seeds per segment `K` | 3 | The best is kept (§5.3) |
| Handoff window | Last 12 frames of a segment | Where the handoff frame is chosen |

Proposed shot file (`configs/shots/beggar_chain.yaml`):

```yaml
name: beggar_chain_v1
image: /scratch/bjhaj/animate/sweep_inputs/IMG_3429.jpg
prep: comfy
mode: explore
length: 81
lora:  {name: wan22_lo_r32/wan22_lo_r32-step00001000.safetensors, strength: 0.25}
lora2: {name: wan22_L_ink_r16/wan22_L_ink_r16.safetensors, strength: 1.0}
segments: 6
seeds_per_segment: 3
first_seed: 1
handoff_window: 12
skip_start: 10          # segment 1 frames before he is moving; never shown
level_match: false      # §5.4; turn on only if the hand test shows drift
seam: {search_segments: 2, cut_factor: 0.5, crossfade: 0}
prompts: [ <the prompt in §1> ]
```

## 5. The pieces

### 5.1 Segment 1: from the drawing
I2V from the original photo, `K` seeds. Frames 0 to `skip_start` (the standing pose and the first push-off) are
never shown; in particular, frame 0 is the photo itself and visibly "pops".

### 5.2 Handoff frame
In the last `handoff_window` frames of the kept clip, choose the frame to hand on:
- **mid-stride**: the figure is moving at that frame (frame-to-frame change near the clip's typical step), not
  at a pause, so the next clip is more likely to carry the step on instead of restarting it;
- **clean**: sharp and not mid-morph (sharpness and ink stats close to the clip's own average).

The segment is trimmed at that frame; the next segment starts from it, and its own frame 0 (a duplicate) is
dropped.

### 5.3 Next segment and seed choice
I2V from the handoff frame, same prompt and settings, `K` new seeds. Each candidate gets a score:
1. **Style match:** ink coverage and darkness over the clip vs the reference (segment 1's middle, the look the
   artist approved). Penalises both fading and darkening.
2. **Continuity:** motion over its first 3 frames vs the previous segment's last 3 frames before the handoff
   (same window comparison as the old join search). Penalises a restarted step.
3. **Health:** no collapse (ink suddenly vanishing or flooding), checked frame by frame.

The best-scoring seed is kept automatically. All candidates are saved, with a pick sheet, so the artist can
override any choice and re-run only the segments after it.

### 5.4 Keeping style from drifting
Each generation starts from a generated frame, so small changes can compound. Since walking clips darken as they
play, a chain may keep getting darker; it could also fade. Measures, in order:
1. Seed choice by style match (§5.3), on by default.
2. Per-segment ink/darkness are logged in `chain.json` and plotted, so drift is visible.
3. If needed, **level matching** of the handoff frame only: paper and ink levels adjusted to the reference before
   it is handed on. This gently corrects the starting point; the generated frames themselves are never edited.

### 5.5 The seam (making it loop)
A chain is a long take. To play it on repeat it needs one seam, where the end jumps back to the start:
- Search pairs (frame in the last `search_segments` segments → frame in the first ones after `skip_start`),
  scored with the 3-frame pose + motion comparison from the old join search (`best_join`).
- Cut at the best pair directly if the jump is under `cut_factor` x a normal step.
- Otherwise there are two options: a short crossfade (`crossfade` frames; on ink, a brief double exposure, which
  may read as lines re-forming), or no loop at all, i.e. present it as a long take. **No FLF bridge.**

With 6 segments there are far more candidate pairs than between 8 separate clips, so a clean cut is more likely.

### 5.6 Assembly
Concatenate the kept segments (trimmed at handoffs, duplicates dropped), apply the seam, and encode.

## 6. Outputs

`outputs/loops/<name>/`:

| File | What |
|---|---|
| `drawing.jpg` | The input as sent to ComfyUI |
| `seg01/seed1 … seg06/seed3/` | Every candidate: `clip.mp4`, frames, `job.json` |
| `chain.json` | Per segment: kept seed, scores of all candidates, handoff frame, ink/darkness; seam choice and cost |
| `picks.mp4` | Candidates side by side per segment, kept one marked: for the artist to check or override |
| `long_take.mp4` | The full chain, no seam |
| `loop.mp4` | One cycle, seam applied |
| `loop_x3.mp4` | Three cycles back to back, to judge the seam |
| `drift.png` | Ink and darkness per segment |

**Time:** segments run in order (each needs the previous one); seeds within a segment run one after another on
the same GPU. 6 segments x 3 seeds x ~1-1.5 min ≈ 20-30 min on one A100: one 1-hour job
(`slurm/loop.sbatch`).

## 7. Before building: hand test (ComfyUI)
1. Start frame: the last frame of clip 24 (`firsttoendbeggar.mp4`), saved as `~/Downloads/beggar_chain_start.png`.
2. Run it through the I2V workflow with the settings in §4.
3. Take that clip's last frame and run once more (two generations deep).
4. The artist checks: does the line style hold against clip 24? Does he keep walking through the handoff or
   restart the step? Does the face hold?

Build the tool if style and face hold. If the step restarts, handoff choice (§5.2) and continuity scoring (§5.3)
are the fix. If the style drifts, level matching (§5.4).

## 8. Open decisions

| Decision | Options | Default |
|---|---|---|
| L checkpoint | 750 (hand tests) / 1500 (final) | Run both chains, the artist picks |
| Seed choice | Automatic / artist picks per segment | Automatic, artist can override |
| Level matching | Off / on | Off unless drift shows |
| Length | 4-8 segments (20-40 s) | 6 |
| Looping | Cut / crossfade / long take | Cut if clean, else the artist chooses |
| Resolution | 480p / 720p | 480p (LoRAs trained at 480p) |

## 9. For the report
- The design follows the artistic goal: continuous walking, never resolved, never reset.
- It is autoregressive extension (each clip conditioned on a frame of the previous one) plus a single seam found by
  pose-and-motion matching, in the spirit of video textures (Schödl et al., SIGGRAPH 2000).
- Negative result worth reporting: FLF bridges, with the same LoRAs and settings, lose the style (the table in §3).
- Limits: a single handoff frame carries no velocity, so continuity depends on picking the handoff frame and the
  seed; the chain can drift over many segments; one seam remains.
