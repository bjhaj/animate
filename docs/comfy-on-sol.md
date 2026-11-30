# ComfyUI on Sol: connect, start, view

ComfyUI runs on a Sol GPU node, and you use it in your Mac's browser through an SSH tunnel.

```
Mac browser ──localhost:8188──▶ ssh tunnel ──▶ sol.asu.edu ──▶ GPU node (sgXXX:PORT) running ComfyUI
```

Each step is marked with where it runs: **[Mac]** or **[Sol]**. The node and port change every time,
so read them from the log each session.

---

## 1. Log in to Sol  [Mac]

```bash
ssh bjhaj@sol.asu.edu
```
Approve the Duo push. Optional: run `tmux new -As animate` so the session survives if your
connection drops. To reattach later, run the same command again.

## 2. Start ComfyUI  [Sol]

```bash
cd /scratch/bjhaj/animate/repo && git pull
J=$(sbatch --parsable slurm/comfy_interactive.sbatch); echo "job $J"
```

The job gets one A100 for up to 4 hours. If `squeue` shows `PD (Resources)`, it is waiting
for a free GPU, which can take anywhere from minutes to hours.

## 3. Wait until it's ready, then get the tunnel command  [Sol]

This waits for the job to start and ComfyUI to finish loading (usually 2–5 minutes), then prints
the tunnel command:

```bash
until grep -q "ssh -N" slurm/logs/animate-comfy-$J.out 2>/dev/null; do sleep 10; done
grep "ssh -N" slurm/logs/animate-comfy-$J.out
```

It prints something like `ssh -N -L 8188:sg004:41981 bjhaj@sol.asu.edu`. If the shell no
longer has `$J`, find the newest log instead:

```bash
cat $(ls -t slurm/logs/animate-comfy-*.out | head -1)
```

## 4. Open the tunnel  [Mac, in a new terminal]

Paste the command from step 3:

```bash
ssh -N -L 8188:<node>:<port> bjhaj@sol.asu.edu
```

Approve Duo. After that the terminal shows nothing, which means the tunnel is up. Leave it open.

## 5. Open ComfyUI  [Mac]

Go to **http://localhost:8188**.

---

## Using it

### Wan 2.2 zero-shot (base model, fast)
Go to **Workflow → Browse Templates → Video → Wan 2.2 14B Image to Video**. All the models it
needs, including the Lightx2v 4-step LoRAs, are already on Sol.

### Wan 2.2 + our style LoRA (low-noise branch only)
1. Load the official **Wan 2.2 14B Image to Video** template. If it shows as one compact "Image to
   Video (Wan2.2)" box, open it with the expand icon at its top-right to see the nodes inside.
2. Find the **low-noise** chain: the diffusion model loader set to `…low_noise…`, its Lightx2v LoRA
   (if used), then its ModelSampling node.
3. Add **LoraLoaderModelOnly** right after the low-noise model (after the low-noise Lightx2v LoRA if
   present). Pick our LoRA (e.g. `wan22_debug/…`, `wan22_lo_r32/…`).
4. **Don't** add it to the high-noise chain. That expert stays untouched by design.
5. Start the prompt with **`baazink style, `**. For A/B tests use a fixed seed and change only the LoRA strength.
   Use matching framing (480×832 for portrait drawings).

### Wan 2.1 + our LoRA (old; motivating experiment only)
1. Go to **Browse Templates → Video → Wan 2.1 Image to Video**.
2. If it reports *Missing Models: wan2.1_i2v_480p_14B_fp16*, **don't download it**. Instead,
   open the **Load Diffusion Model** node and pick `wan2.1_i2v_480p_14B_bf16.safetensors`.
3. Add a **LoraLoaderModelOnly** node (double-click the canvas and search for it). Wire it as
   Load Diffusion Model → LoRA → ModelSamplingSD3.
4. Set `lora_name` to the LoRA you want, e.g. `debug/debug.safetensors` or `main_r32/...`.
   Press `R` to refresh the list.
5. Start the prompt with the trigger phrase **`baazink style, `**.

For A/B comparisons, set the sampler's `control after generate` to **fixed** and change only the
LoRA strength between runs.

### Our workflow files
`comfy/workflows/wan21_i2v_lora.api.json` (Wan 2.1 + a LoRA node) and `wan22_i2v.api.json` (Wan 2.2,
base). Drag either one onto the canvas. Both save **an MP4 you can play in the Save Video node** and
the individual frames (Save Frames), which the batch runner reads. Videos land in
`comfy_output/interactive/video/`.

### Re-running an earlier clip
Drag any ComfyUI-made MP4 onto the canvas. It restores that clip's whole workflow: prompt,
seed and settings. The prompts from the first Wan 2.2 session are listed in
`~/applied_project/wan22_zeroshot/prompts.md`.

### Uploading drawings
In a **Load Image** node, click *choose file to upload*. Uploaded images are kept on Sol in
`/scratch/bjhaj/animate/comfy_input/`.

---

## Getting results onto the Mac  [Mac]

```bash
rsync -av bjhaj@sol.asu.edu:/scratch/bjhaj/animate/comfy_output/interactive/ ~/applied_project/comfy_output/
```

Re-running it only copies new files.

## Stopping  [Sol, then Mac]

```bash
scancel $J            # or: squeue -u $USER, then scancel <jobid>
```

Then press Ctrl-C in the tunnel terminal on the Mac. `CG` in `squeue` means the job is shutting
down; give it a minute.

---

## Watching what it's doing  [Sol]

```bash
tail -f slurm/logs/comfy-$J-*.log     # live ComfyUI log: progress bars, errors, LoRA warnings
squeue -u $USER                       # PD = waiting, R = running, CG = finishing
```

To check whether a LoRA loaded, look for `N patches attached` with no `lora key not loaded`
lines.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `channel 2: open failed: connect failed: Connection refused` | ComfyUI isn't up yet. Wait for `To see the GUI go to:` in the log, then refresh the browser. You don't need to restart the tunnel. |
| Browser can't reach localhost:8188 | The tunnel isn't running, or it points at an old node/port from a previous session. Re-run step 3 and 4. |
| `bind [127.0.0.1]:8188: Address already in use` | An old tunnel is still open on the Mac. Close it, or find it with `lsof -i :8188` and `kill <pid>`. |
| Job stuck in `PD (Resources)` | No free A100. Wait. `squeue --start -j $J` gives Slurm's (pessimistic) estimate. |
| *Missing Models* popup | Templates sometimes ask for fp16 files. Pick the bf16/fp8 file we already have in the node instead of downloading. |
| `ComfyUI died; see log` | `tail -50 slurm/logs/comfy-$J-*.log` and look at the traceback. |
| `PYTORCH CUDA VERSION BELOW 13.0` warning | Ignore it. It's generic advice and the A100 runs fine on CUDA 12.6. |
| Wan 2.1 at ~16 s/step | Normal for the 14B model at 480p. Use `length 33` and about 20 steps while exploring. |

Extra ComfyUI flags can be passed at start-up, e.g. `COMFY_ARGS="--highvram" sbatch slurm/comfy_interactive.sbatch`.

## Models on Sol (`/scratch/bjhaj/animate/models/`)

| Folder | Files |
|---|---|
| diffusion_models | `wan2.1_i2v_480p_14B_bf16`, `wan2.2_i2v_high_noise_14B_fp8_scaled`, `wan2.2_i2v_low_noise_14B_fp8_scaled` |
| text_encoders | `umt5_xxl_fp8_e4m3fn_scaled` |
| clip_vision | `clip_vision_h` |
| vae | `wan_2.1_vae` |
| loras | `wan2.2_i2v_lightx2v_4steps_lora_v1_{high,low}_noise`, plus our trained LoRAs in subfolders (`debug/`, `main_r32/`) |

---

## Headless A/B test (no UI): `slurm/ab_test.sbatch`

Give it one drawing and one prompt. It renders the **same seed at each LoRA strength** (0 = base), in
explore mode (Lightx2v 4-step) and/or final mode (20 steps), and measures motion for every clip:
- **camera drift** (px): how far the whole image slides;
- **figure motion**: how much changes once that slide is removed;
- **motion ratio**: LoRA figure motion ÷ base figure motion. Target ≥ 0.8.

```bash
# [Mac] put the drawing and the prompt on Sol
rsync -av drawing.jpg prompt.txt bjhaj@sol.asu.edu:/scratch/bjhaj/animate/ab_inputs/
# [Sol]
cd /scratch/bjhaj/animate/repo && git pull
sbatch slurm/ab_test.sbatch --image ../ab_inputs/drawing.jpg --prompt-file ../ab_inputs/prompt.txt \
    --lora wan22_debug/wan22_debug.safetensors --modes explore,final --name walk_test
# [Mac] fetch the results
rsync -av bjhaj@sol.asu.edu:/scratch/bjhaj/animate/outputs/ab/walk_test/ ~/applied_project/ab/walk_test/
```

- **Output:** `report.md` (the table), `side_by_side_<mode>_seed<N>.mp4` (strengths next to each other),
  one folder per clip, and `metrics.json`.
- **Options:** `--strengths 0,0.5,1`, `--seeds 1,2`, `--size 640x640` (default: 480×832 portrait /
  832×480 landscape), `--length 49`, `--negative "…"`, and `--no-clean` (skip the training-style cleanup,
  which is on by default because the LoRA was trained on cleaned drawings).
- **Prompt:** the trigger `baazink style` is added automatically if the prompt doesn't contain it.
- **Time:** explore ~1–2 min per clip, final ~6–8 min, plus ComfyUI startup (~2 min). Rerunning the same
  command skips finished clips.


## Replay a ComfyUI video with our LoRA: `slurm/replay.sbatch`

Every MP4 that ComfyUI saves contains the exact workflow that made it. Replay reads that workflow, adds our LoRA
on the **low-noise branch only** (after the template's Lightx2v switch, so it works with Lightx2v on or off),
and renders it at each LoRA strength. **Strength 0 sends the workflow unchanged**, so it should reproduce the
original. The report says how closely it did. This is the cleanest LoRA test: the same framing, seed and
settings as a clip you already like, with only the LoRA added.

From the Mac: edit the top of `~/applied_project/ab_test/replay.sh`, then run it:
`VIDEO`, `NAME`, `LORA`, `STRENGTHS`, `SEEDS` (`orig` and/or integers), `LIGHTX2V` (`orig`, `on`, `off`, or a list),
`TRIGGER` (prepend `baazink style, `), and `LENGTH`. Results land in `~/applied_project/ab_test/results/replay_<NAME>/`.

By hand on Sol:
```bash
sbatch slurm/replay.sbatch --video ../ab_inputs/v3.mp4 --lora wan22_debug/wan22_debug.safetensors \
    --lightx2v orig,on --name v3_debug
```

- **Output:** `report.md` (the original's settings, the low-noise chain with the LoRA, motion per clip, and the
  reproduction check), `side_by_side_lx-<mode>_seed-<seed>.mp4` (original | LoRA 0 | LoRA 1 when the
  settings are unchanged), one folder per clip (including the exact `workflow.api.json` it sent), and `metrics.json`.
- **The original drawing has to be in `/scratch/bjhaj/animate/comfy_input/`** under the name the workflow uses. It
  is there if it was uploaded through the ComfyUI UI. Otherwise pass `--image`.
- **Other overrides:** `--image` (a different drawing), `--prompt-file`/`--negative-file`, and `--length`. Everything else
  stays as saved.
