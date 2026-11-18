# ComfyUI workflows

`workflows/wan21_i2v_lora.api.json` is the API-format workflow the batch runner patches.

- To edit it: start `slurm/comfy_interactive.sbatch`, open the UI through the tunnel, drag the JSON
  onto the canvas, tune, then **Workflow → Export (API)** and save it back here.
- **Keep the node titles** (`Start Image`, `Positive Prompt`, `Sampler`, `LoRA`, `Image To Video`,
  `Save Frames`, …). The runner finds nodes by title (`src/animate/infer/workflow.py`), so node IDs
  can change freely.
- The LoRA node is removed automatically for `base` jobs, so one workflow serves both variants.
- `lora_name` is relative to `$ANIMATE_ROOT/models/loras/` (wired in via `extra_model_paths.yaml`).
