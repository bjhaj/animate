"""Sweep render settings on one drawing + prompt: every variant uses the same image, prompt and seed(s).

    python -m animate.infer.sweep --image drawing.jpg --prompt-file prompt.txt \
        --variants configs/sweeps/style_diag.yaml [--seeds 1] [--length 81] [--only base_final,S3000_final]

On Sol run it through slurm/sweep.sbatch (headless ComfyUI on one GPU).

A variants file is YAML:
    variants:
      - {name: base_final, mode: final}                          # no LoRA
      - {name: debug_explore, mode: explore, lora: wan22_debug/wan22_debug.safetensors}
      - {name: S3000_lowcfg1, mode: final, lora: ..., cfg_high: 3.5, cfg_low: 1.0}
Keys: name, mode (explore|final, from the config's `modes`), lora (path under models/loras; omit = no LoRA),
strength (default 1), and any render override: cfg, cfg_high, cfg_low, steps, switch_frac, shift, length.
The prompt (with the trigger) is identical for every variant, LoRA or not, so the comparison is fair.

Outputs in outputs/sweep/<name>/: one clip per (variant, seed), grid_seed<k>.mp4 (all variants, labelled),
metrics.json and report.md (settings + camera drift + figure motion + motion ratio vs the `reference` variant).
Re-running skips finished clips, so a timed-out job can simply be resubmitted.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import yaml

from animate.common.config import load_config
from animate.common.images import read_gray
from animate.common.video import read_frames, write_video
from animate.infer import run_batch
from animate.infer.ab_test import _label, clip_motion, full_prompt, parse_size, prepare_image

log = logging.getLogger("sweep")
OVERRIDES = ("cfg", "cfg_high", "cfg_low", "steps", "switch_frac", "shift", "length", "lightx2v")


def load_variants(path: str | Path, only: str | None = None) -> tuple[list[dict], str | None]:
    spec = yaml.safe_load(Path(path).read_text())
    vs = spec["variants"]
    names = [v["name"] for v in vs]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate variant names in {path}")
    for v in vs:
        unknown = set(v) - {"name", "mode", "lora", "strength", "note", *OVERRIDES}
        if unknown:
            raise ValueError(f"variant {v['name']}: unknown keys {sorted(unknown)}")
    if only:
        keep = [s.strip() for s in only.split(",")]
        missing = set(keep) - set(names)
        if missing:
            raise ValueError(f"--only: no such variants {sorted(missing)}")
        vs = [v for v in vs if v["name"] in keep]
    return vs, spec.get("reference")


def make_jobs(image: Path, prompt: str, variants: list[dict], seeds: list[int], mode_cfg: dict,
              size: tuple[int, int], length: int, negative: str | None) -> list[dict]:
    jobs = []
    for seed in seeds:
        for v in variants:
            mode = v.get("mode", "final")
            if mode not in mode_cfg:
                raise ValueError(f"variant {v['name']}: unknown mode {mode!r}; have {sorted(mode_cfg)}")
            strength = float(v.get("strength", 1.0)) if v.get("lora") else 0.0
            job = {"id": f"{v['name']}_seed{seed}", "variant": v["name"], "image": str(image), "prompt": prompt,
                   "prompt_template": "{prompt}", "seed": seed, "width": size[0], "height": size[1],
                   "length": length, "mode": mode, **mode_cfg[mode],
                   "lora_name": v.get("lora") if strength > 0 else None, "lora_strength": strength}
            job.update({k: v[k] for k in OVERRIDES if k in v})
            if negative is not None:
                job["negative"] = negative
            jobs.append(job)
    return jobs


def settings_label(job: dict) -> str:
    """Short description of what this clip ran with, e.g. 'final 20st cfg 3.5/1 sw10 | lo_r32-1000 x1'."""
    steps = int(job["steps"])
    sw = min(steps - 1, max(1, int(round(steps * float(job.get("switch_frac") or 0.5)))))
    ch, cl = job.get("cfg_high", job["cfg"]), job.get("cfg_low", job["cfg"])
    lora = "no LoRA"
    if job.get("lora_name"):
        stem = Path(job["lora_name"]).stem.replace("wan22_", "").replace("-step0000", "-").replace("-step000", "-")
        lora = f"{stem} x{job['lora_strength']:g}"
    return f"{job['mode']} {steps}st cfg {ch:g}/{cl:g} sw{sw} | {lora}"


def grid(clips: list[tuple[str, Path]], out: Path, fps: float, cols: int = 4) -> Path:
    vids = [(label, read_frames(d)) for label, d in clips]
    n = min(len(v) for _, v in vids)
    h, w = vids[0][1][0].shape[:2]
    blank = np.full((h, w, 3), 255, np.uint8)
    rows = math.ceil(len(vids) / cols)
    frames = []
    for i in range(n):
        tiles = [_label(v[i], label) for label, v in vids] + [blank] * (rows * cols - len(vids))
        frames.append(np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)]))
    return write_video(out, frames, fps=fps, crf=18)


def analyse(out_root: Path, jobs: list[dict], reference: str | None, fps: float) -> dict:
    by_seed: dict[int, list[dict]] = {}
    for j in jobs:
        d = out_root / run_batch.safe_id(j["id"])
        rec = json.loads((d / "job.json").read_text()) if (d / "job.json").exists() else {}
        if rec.get("status") != "ok":
            log.warning("%s did not finish: %s", j["id"], rec.get("error", "missing"))
            continue
        by_seed.setdefault(j["seed"], []).append({"variant": j["variant"], "settings": settings_label(j),
                                                  "dir": d, "elapsed_s": rec.get("elapsed_s"),
                                                  **clip_motion(d / "frames")})
    groups = []
    for seed, rows in sorted(by_seed.items()):
        ref = next((r for r in rows if r["variant"] == reference), None)
        for r in rows:
            r["motion_ratio"] = (round(r["figure_motion"] / ref["figure_motion"], 3)
                                 if ref and ref["figure_motion"] > 0 else None)
        g = grid([(f"{r['variant']}", r["dir"] / "frames") for r in rows], out_root / f"grid_seed{seed}.mp4", fps)
        groups.append({"seed": seed, "grid": str(g),
                       "clips": [{k: (str(v) if isinstance(v, Path) else v) for k, v in r.items()} for r in rows]})
    return {"groups": groups}


def write_report(out_root: Path, meta: dict, res: dict) -> Path:
    lines = [f"# Sweep: {meta['name']}", "", f"- image: `{meta['image']}`",
             f"- size {meta['size'][0]}x{meta['size'][1]} · {meta['length']} frames · seeds {meta['seeds']}",
             f"- prompt: {meta['prompt']}", f"- negative: {meta['negative'] or '(config default)'}",
             f"- motion ratio reference: `{meta['reference']}`", "",
             "Figure motion = mean frame change after removing camera drift; motion ratio = vs the reference.", "",
             "| seed | variant | settings | camera drift (px) | figure motion | motion ratio | time (s) |",
             "|---|---|---|---|---|---|---|"]
    for g in res["groups"]:
        for c in g["clips"]:
            ratio = c["motion_ratio"] if c["motion_ratio"] is not None else "-"
            lines.append(f"| {g['seed']} | {c['variant']} | {c['settings']} | {c['camera_drift_px']} | "
                         f"{c['figure_motion']} | {ratio} | {c['elapsed_s']} |")
    lines += ["", "Grids: " + ", ".join(f"`{Path(g['grid']).name}`" for g in res["groups"]), ""]
    p = out_root / "report.md"
    p.write_text("\n".join(lines))
    return p


def run(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    variants, reference = load_variants(args.variants, args.only)
    name = args.name or f"{time.strftime('%m%d_%H%M')}_{Path(args.image).stem}"
    batch = f"sweep/{run_batch.safe_id(name)}"
    out_root = Path(cfg["paths"]["outputs"]) / batch
    out_root.mkdir(parents=True, exist_ok=True)
    src = Path(args.image)
    size = parse_size(args.size, read_gray(src).shape[:2])
    prepared = prepare_image(src, size, not args.no_clean, out_root / "input.png")
    prompt = full_prompt(Path(args.prompt_file).read_text() if args.prompt_file else args.prompt,
                         cfg.get("trigger", ""))
    negative = Path(args.negative_file).read_text().strip() if args.negative_file else None
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = make_jobs(prepared, prompt, variants, seeds, cfg["modes"], size, args.length, negative)
    meta = {"name": name, "image": str(src), "prepared": str(prepared), "size": size, "length": args.length,
            "prompt": prompt, "negative": negative, "seeds": seeds, "reference": reference,
            "variants": variants}
    (out_root / "sweep.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    for j in jobs:
        log.info("%-28s %s", j["id"], settings_label(j))
    log.info("%d clips -> %s", len(jobs), out_root)
    if args.dry_run:
        return {"jobs": jobs}
    run_batch.run(cfg, jobs, batch, server=args.server)
    res = analyse(out_root, jobs, reference, float(cfg["defaults"]["fps"]))
    (out_root / "metrics.json").write_text(json.dumps({**meta, **res}, indent=2, ensure_ascii=False))
    print(write_report(out_root, meta, res).read_text())
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="drawing (raw photo or prepped PNG)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prompt", help="motion prompt; the trigger is added if missing")
    g.add_argument("--prompt-file", help="text file with the prompt")
    ap.add_argument("--variants", required=True, help="YAML file with the variants (configs/sweeps/*.yaml)")
    ap.add_argument("--only", default=None, help="comma list of variant names to run (default: all)")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--size", default="auto", help="WxH, or auto (480x832 portrait / 832x480 landscape)")
    ap.add_argument("--length", type=int, default=81)
    ap.add_argument("--negative-file", default=None, help="replace the config's negative prompt")
    ap.add_argument("--no-clean", action="store_true", help="skip the training-style cleanup of the drawing")
    ap.add_argument("--name", default=None, help="output folder name under outputs/sweep/")
    ap.add_argument("--config", default="configs/infer_wan22.yaml")
    ap.add_argument("--server", default=None)
    ap.add_argument("--dry-run", action="store_true", help="print the clip list and settings, render nothing")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args)


if __name__ == "__main__":
    main()
