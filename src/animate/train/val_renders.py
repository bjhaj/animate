"""Job list that renders the fixed val set for every checkpoint of a run (plus the base model).

    python -m animate.train.val_renders --run main_r32 --out jobs/val_main_r32.jsonl [--prompts 2] [--every 2]
    sbatch slurm/infer_array.sbatch jobs/val_main_r32.jsonl val_main_r32
    python -m animate.infer.pick_sheet --batch-dir $ANIMATE_ROOT/outputs/val_main_r32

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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/infer.yaml")
    ap.add_argument("--run", required=True, help="run_id (folder under models/loras)")
    ap.add_argument("--lora-dir", help="defaults to $ANIMATE_ROOT/models/loras")
    ap.add_argument("--prompts-file", default="configs/prompts/eval.yaml")
    ap.add_argument("--prompts", type=int, default=2, help="use the first N default prompts (keeps it fast)")
    ap.add_argument("--every", type=int, default=1, help="use every k-th checkpoint")
    ap.add_argument("--length", type=int, default=49, help="shorter clips for speed (4n+1)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-base", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    lora_dir = Path(args.lora_dir or Path(cfg["paths"]["models"]) / "loras")
    variants = ([] if args.no_base else [{"variant": "base", "lora_name": None}])
    variants += checkpoint_variants(lora_dir, args.run, args.every)
    if len(variants) <= (0 if args.no_base else 1):
        raise SystemExit(f"no checkpoints in {lora_dir / args.run}; did the convert step run?")
    d = cfg["defaults"]
    rows = [r for r in read_jsonl(cfg["paths"]["manifest"]) if r.get("split") == "val" and not r.get("exclude")]
    drawings = [{"id": r["id"], "image": r["normalized"][d["size"]][d["image_variant"]]} for r in rows]
    prompts = (yaml.safe_load(Path(args.prompts_file).read_text()) or {}).get("default", [])[: args.prompts]
    jobs = make_jobs(drawings, prompts, {}, [args.seed], variants, {"length": args.length})
    write_jsonl(args.out, jobs)
    print(f"{len(jobs)} jobs ({len(drawings)} drawings x {len(prompts)} prompts x {len(variants)} variants) -> {args.out}")


if __name__ == "__main__":
    main()
