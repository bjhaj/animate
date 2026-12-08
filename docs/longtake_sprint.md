# Endless beggar: one-day long-take sprint (Dec 7, 2026)

**Goal.** A continuous 30–90 s take of the beggar walking with cane and bowl. No loop. Transitions should be
invisible or nearly so, the bold ink style and L's folds and hatching should hold, and identity, position and tone
must not drift. A clean 30 s beats a degraded 90 s. No training. The existing pipeline (`loop.py`,
`wan22_i2v.api.json`) stays unchanged as a fallback.

The feel stays the same as in `docs/endless_beggar_design.md` §1 (labored, continuous, unresolved). That doc's
loop and seam parts are superseded by this one.

**Approved configuration, used by all approaches** (`configs/shots/longtake_base.yaml`):
- the original IMG_3429 photo, which ComfyUI crops and resizes itself
- 480x832, 81 frames @ 16 fps
- explore mode: Lightx2v 4 steps (2 high + 2 low), cfg 1, shift 5
- S step 1000 at 0.25 and L step 750 at 1.0, on the low-noise expert
- the artist's prompt, verbatim

## What was checked upstream (not assumed)

| Claim | Source, as read on Dec 7 | Consequence |
|---|---|---|
| SVI Pro adapters: `SVI_v2_PRO_Wan2.2-I2V-A14B_{HIGH,LOW}_lora_rank_128_fp16.safetensors`, 1,226,934,120 B each | HF API, `Kijai/WanVideo_comfy` `LoRAs/Stable-Video-Infinity/v2.0` | `slurm/setup_svi.sh` downloads them and checks their sizes |
| `WanImageToVideoSVIPro` (KJNodes `nodes/nodes.py`). Conditioning = [anchor latent, last `motion_latent_count` latents of `prev_samples`, zero padding]. Only latent 0 (the anchor) is masked as given. Output latent is empty (all generated). | KJNodes source, commit ec4924d | New frame 0 shows the anchor. With m = 1, frames 1–4 should repeat the previous segment's last 4 frames, so a continuing segment is used from frame 5. **Checked on every candidate** (`overlap_check`). |
| Official example: anchor = VAE-encoded input image; `prev_samples` = the previous segment's whole sampled latent; 6 steps split 3/3, cfg 1, shift 5, Lightx2v 1.0; SVI 1.0 on both experts; segments joined by `ImageBatchExtendWithOverlap` (5 frames, linear blend) | `wan22_SVI_Pro_native_example_KJ.json` | Same structure in `wan22_svi_pro.api.json`, but with our 4-step schedule (6-step is an option if motion slows). Joins are cut by default; `join: blend` is an option. |
| `WanImageToVideo` takes a batch of start frames: puts them at frames 0..n-1 and masks latents `0..(n-1)//4` | ComfyUI `comfy_extras/nodes_wan.py` (master) | n = 5 or 9 fills whole VAE latents (frame 0 alone, then groups of 4). `setup_svi.sh` greps for the line on Sol's install. |
| The frame batch is built from core `LoadImage` + `ImageBatch` nodes | ComfyUI `nodes.py` | Avoids multi-frame image files, which load differently across ComfyUI versions |
| Latents pass between segments through core `SaveLatent` / `LoadLatent` | ComfyUI `nodes.py` | Makes long runs resumable, and the latent of every candidate is kept |
| ComfyUI's input folder is shared by every job (`slurm/common.sh`) | repo | Every uploaded frame and latent gets a unique name, so parallel jobs can't swap inputs |

## The three approaches

| | A: SVI 2.0 Pro | B: multi-frame | C: single-frame (fallback) |
|---|---|---|---|
| Shot | `longtake_A_svi.yaml` | `longtake_B_multi5.yaml`, `longtake_B_multi9.yaml` | `longtake_C_single.yaml` |
| Workflow | `wan22_svi_pro.api.json` (new) | `wan22_i2v.api.json` + start-frame batch | `wan22_i2v.api.json` |
| Conditioning for segment k+1 | anchor (drawing) + last latent of segment k | last 5 or 9 frames of k | 1 frame of k, chosen in its last 12 (mid-stride) |
| New segment used from | frame 5 (anchor + 4 repeated frames dropped) | frame 5 or 9 | frame 1 |
| Extra models | KJNodes + 2.46 GB SVI Pro LoRAs | none | none |
| Appearance anchor | yes (fixed) | no | no |

Model stacks:
- **A:** high = checkpoint → Lightx2v → SVI High; low = checkpoint → Lightx2v → SVI Low → S → L.
- **B and C:** as approved.

**Common to all three** (`src/animate/infer/longtake.py`):
- **Seeds:** 2 candidates per segment (seeds `1 + 100(k-1) + j`), so successive segments use different, reproducible seeds.
- **Scoring:** each candidate is scored against a fixed reference, the approved hand clip `beggar_clip24.mp4`:
  - style: ink cover and darkness
  - position on the page
  - motion: penalised if under 60% of the reference
  - continuity at the join: the step across the cut, and the change of speed there
- **Picks:** the best candidate is kept. `picks: {segment: seed}` lets the artist override.
- **Resuming:** candidate ids carry their lineage, so a changed pick re-renders only what follows it.
- **Extending:** `--segments N` extends a finished take.
- **Saved per candidate:** frames, clip, latent (A), the inputs as sent, seeds, settings and scores (`manifest.json`).

## Run (Sol)

```bash
cd /scratch/bjhaj/animate/repo && git pull
bash slurm/setup_svi.sh                       # A only: KJNodes + SVI Pro LoRAs (adds files; changes nothing else)
# from the Mac: the approved clip as the fixed reference
#   rsync ~/Downloads/firsttoendbeggar.mp4 <sol>:/scratch/bjhaj/animate/sweep_inputs/beggar_clip24.mp4
for s in A_svi B_multi5 B_multi9 C_single; do sbatch slurm/longtake.sbatch --shot configs/shots/longtake_$s.yaml; done
```

The four jobs run in parallel on 4 A100s, about 15 min each.

Output: `outputs/longtake/beggar_take_*/`:
- `long_take.mp4`
- `joins.mp4`: every join, 1.5 s either side
- `review_segNN.mp4`: the candidates, each after the previous segment's last second
- `manifest.json`

## Choosing, then production

**The artist judges the 3-segment takes on:**
- does the walk carry on naturally at each join?
- does the cane plant and lift consistently?
- do the bowl and hands stay intact?
- do the face and proportions stay stable?
- do L's folds and shading hold?
- are the marks still bold?
- does he stay in the same place on the page?

**Then:**
- **Extend the winner:** `sbatch slurm/longtake.sbatch --shot <winner> --segments 6`. That's ~30 s. It continues from the 3 finished segments, so nothing is re-rendered. Go longer only while quality holds.
- **If A keeps returning to the standing pose:** set `anchor:` to an approved mid-stride frame, under a new `name`.
- **If A's motion slows** (SVI + Lightx2v): try `steps: 6` or `lightx2v_strength: 0.8`, one at a time.
- **Deliverables:**
  - exhibition MP4 (long_take.mp4, final encode)
  - workflow JSON + shot file + manifest (reproducible)
  - representative frames and join comparisons for the report

## Known limits
- **Ink metrics** measure line marks against the local paper. Solid black, or hatching denser than about a 31 px
  window, counts as background.
- **The reference clip** is an H.264 file, so its ink numbers are slightly softer than PNG frames. That's a
  constant offset, the same for every candidate.
- **B and C have no persistent anchor.** Drift is watched through the reference scores in `manifest.json`.
