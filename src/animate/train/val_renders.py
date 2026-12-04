"""Job list that renders the fixed val set for every checkpoint of a run (plus the base model).

    python -m animate.train.val_renders --run wan22_lo_r32 --steps 1000,1500,2000,2500,3000 \
        --mode explore --limit 4 --prompt-idx 0,2 --seeds 1 --out jobs/val_lo_r32.jsonl
    sbatch --array=0-1 slurm/infer_array.sbatch jobs/val_lo_r32.jsonl val_lo_r32 configs/infer_wan22.yaml
    sbatch -p htc slurm/ckpt_compare.sbatch val_lo_r32       # side-by-sides + motion ratio per checkpoint

Each sheet = one val drawing; rows = base + checkpoints in step order. Pick the checkpoint where the
line looks most like yours *before* motion freezes or images start copying training drawings.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml

from animate.common.config import load_config
from animate.common.jsonl import read_jsonl, write_jsonl
from animate.infer.jobs import make_jobs

_STEP = re.compile(r"step0*(\d+)")


def checkpoint_variants(lora_dir: Path, run_id: str, every: int = 1) -> list[dict]:
    files = sorted((lora_dir / run_id).glob("*.safetensors"))

    def step(p: Path) -> int:
        m = _STEP.search(p.stem)
        return int(m.group(1)) if m else 10**9  # final (unnumbered) save sorts last

    files.sort(key=step)
    files = files[::every] if every > 1 else files
    return [{"variant": f"step{step(f):06d}" if step(f) < 10**9 else "final",
             "lora_name": f"{run_id}/{f.name}"} for f in files]


def pick_steps(variants: list[dict], steps: list[int]) -> list[dict]:
    """Keep the checkpoints saved at these steps. The unnumbered final save is the last step, so it's dropped
    when that step is also saved under its number (else it stands in for the last step)."""
    by_variant = {v["variant"]: v for v in variants}
    out = []
    for s in steps:
        v = by_variant.get(f"step{s:06d}")
        if v is None and s == max(steps) and "final" in by_variant:
            v = {**by_variant["final"], "variant": f"step{s:06d}"}
        if v is None:
            raise SystemExit(f"no checkpoint for step {s}; have {sorted(by_variant)}")
        out.append(v)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/infer_wan22.yaml")
    ap.add_argument("--run", required=True, help="run_id (folder under models/loras)")
    ap.add_argument("--lora-dir", help="defaults to $ANIMATE_ROOT/models/loras")
    ap.add_argument("--prompts-file", default="configs/prompts/eval.yaml")
    ap.add_argument("--prompts", type=int, default=2, help="use the first N default prompts (keeps it fast)")
    ap.add_argument("--prompt-idx", help="comma list of prompt indices to use instead of --prompts, e.g. 0,2")
    ap.add_argument("--every", type=int, default=1, help="use every k-th checkpoint")
    ap.add_argument("--steps", help="comma list of checkpoint steps, e.g. 1000,1500,2000 (overrides --every)")
    ap.add_argument("--mode", help="render mode from the config's `modes` (explore, final); default: config defaults")
    ap.add_argument("--limit", type=int, help="use only the first N val drawings")
    ap.add_argument("--length", type=int, default=81, help="frames (4n+1)")
    ap.add_argument("--seeds", default="1", help="comma list, e.g. 1,2,3")
    ap.add_argument("--no-base", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    lora_dir = Path(args.lora_dir or Path(cfg["paths"]["models"]) / "loras")
    variants = ([] if args.no_base else [{"variant": "base", "lora_name": None}])
    ckpts = checkpoint_variants(lora_dir, args.run, 1 if args.steps else args.every)
    if not ckpts:
        raise SystemExit(f"no checkpoints in {lora_dir / args.run}; did the convert step run?")
    if args.steps:
        ckpts = pick_steps(ckpts, [int(x) for x in args.steps.split(",")])
    variants += ckpts
    d = cfg["defaults"]
    rows = [r for r in read_jsonl(cfg["paths"]["manifest"]) if r.get("split") == "val" and not r.get("exclude")]
    drawings = [{"id": r["id"], "image": r["normalized"][d["size"]][d["image_variant"]]} for r in rows]
    drawings = drawings[: args.limit] if args.limit else drawings
    all_prompts = (yaml.safe_load(Path(args.prompts_file).read_text()) or {}).get("default", [])
    idx = [int(i) for i in args.prompt_idx.split(",")] if args.prompt_idx else list(range(args.prompts))
    extra = {"length": args.length}
    if args.mode:
        if args.mode not in cfg.get("modes", {}):
            raise SystemExit(f"unknown mode {args.mode!r}; config has {sorted(cfg.get('modes', {}))}")
        extra.update(mode=args.mode, **cfg["modes"][args.mode])
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = []
    for i in idx:  # keep the eval.yaml prompt index in the job id, so p2 always means the same prompt
        for j in make_jobs(drawings, [all_prompts[i]], {}, seeds, variants, extra):
            j["prompt_index"] = i
            j["id"] = j["id"].replace("__p0__", f"__p{i}__", 1)
            jobs.append(j)
    write_jsonl(args.out, jobs)
    print(f"{len(jobs)} jobs ({len(drawings)} drawings x {len(idx)} prompts x {len(seeds)} seeds x "
          f"{len(variants)} variants) -> {args.out}")


if __name__ == "__main__":
    main()
