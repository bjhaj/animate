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
strength (default 1), lora2 + strength2 (a second LoRA stacked after the first, e.g. S + L), and any render
override: cfg, cfg_high, cfg_low, steps, switch_frac, shift, length.
The prompt (with the trigger) is identical for every variant, LoRA or not, so the comparison is fair.

Outputs in outputs/sweep/<name>/: one clip per (variant, seed), grid_seed<k>.mp4 (all variants, labelled),
metrics.json and report.md (settings + camera drift + figure motion + motion ratio vs the `reference` variant).
Re-running skips finished clips, so a timed-out job can simply be resubmitted.
Several GPUs: submit slurm/sweep.sbatch as an array (--array=0-3); each task renders a balanced share (--shard
i/n), then `--report-only` (same args, login node) builds the combined grid + report.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import yaml

from animate.common.config import load_config
from animate.common.images import read_gray, read_rgb
from animate.common.video import write_video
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
        unknown = set(v) - {"name", "mode", "lora", "strength", "lora2", "strength2", "note", *OVERRIDES}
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
            strength2 = float(v.get("strength2", 1.0)) if v.get("lora2") else 0.0
            job = {"id": f"{v['name']}_seed{seed}", "variant": v["name"], "image": str(image), "prompt": prompt,
                   "prompt_template": "{prompt}", "seed": seed, "width": size[0], "height": size[1],
                   "length": length, "mode": mode, **mode_cfg[mode],
                   "lora_name": v.get("lora") if strength > 0 else None, "lora_strength": strength,
                   "lora2_name": v.get("lora2") if strength2 > 0 else None, "lora2_strength": strength2}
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
    def short(name: str, s: float) -> str:
        stem = Path(name).stem.replace("wan22_", "").replace("-step0000", "-").replace("-step000", "-")
        return f"{stem} x{s:g}"
    loras = [short(job[k], job[s]) for k, s in (("lora_name", "lora_strength"), ("lora2_name", "lora2_strength"))
             if job.get(k)]
    return f"{job['mode']} {steps}st cfg {ch:g}/{cl:g} sw{sw} | {' + '.join(loras) or 'no LoRA'}"


class _LazyGrid:
    """Grid frames built one at a time from the clips' frame files. Holding every frame of 15 clips in memory
    got the --report-only step killed on Sol's login node (Dec 5); this keeps one grid frame in memory."""

    def __init__(self, clips: list[tuple[str, Path]], cols: int):
        self.labels = [label for label, _ in clips]
        self.files = [sorted(p for p in Path(d).iterdir() if p.suffix.lower() == ".png") for _, d in clips]
        self.n = min(len(f) for f in self.files)
        self.cols = cols
        self.rows = math.ceil(len(clips) / cols)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> np.ndarray:
        if not 0 <= i < self.n:
            raise IndexError(i)
        tiles = [_label(read_rgb(f[i]), label) for label, f in zip(self.labels, self.files, strict=True)]
        blank = np.full_like(tiles[0], 255)
        tiles += [blank] * (self.rows * self.cols - len(tiles))
        return np.vstack([np.hstack(tiles[r * self.cols:(r + 1) * self.cols]) for r in range(self.rows)])


def grid(clips: list[tuple[str, Path]], out: Path, fps: float, cols: int = 4) -> Path:
    return write_video(out, _LazyGrid(clips, cols), fps=fps, crf=18)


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


def clip_cost(job: dict) -> float:
    """Relative render time: ~proportional to sampling steps x frames (explore 4 steps ~1.5 min, final 20 ~7)."""
    return float(job["steps"]) * float(job["length"])


def split_jobs(jobs: list[dict], spec: str | None) -> list[dict]:
    """This shard's clips ('i/n'). Longest-first greedy balancing, so the 40-step clips don't pile up on one
    GPU. Deterministic: every array task computes the same assignment and keeps its own part."""
    if not spec:
        return jobs
    i, n = (int(x) for x in spec.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"bad shard {spec}")
    load = [0.0] * n
    mine = set()
    for k in sorted(range(len(jobs)), key=lambda k: (-clip_cost(jobs[k]), k)):
        s = min(range(n), key=lambda s: (load[s], s))
        load[s] += clip_cost(jobs[k])
        if s == i:
            mine.add(k)
    return [j for k, j in enumerate(jobs) if k in mine]


def _write_atomic(path: Path, write) -> None:
    """Array tasks write the same shared files at the same moment; write a temp file and rename it over, so a
    reader never sees a half-written file."""
    tmp = path.with_name(f".{path.stem}.{os.getpid()}{path.suffix}")
    write(tmp)
    os.replace(tmp, path)


def run(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    variants, reference = load_variants(args.variants, args.only)
    name = args.name or f"{time.strftime('%m%d_%H%M')}_{Path(args.image).stem}"
    batch = f"sweep/{run_batch.safe_id(name)}"
    out_root = Path(cfg["paths"]["outputs"]) / batch
    out_root.mkdir(parents=True, exist_ok=True)
    src = Path(args.image)
    size = parse_size(args.size, read_gray(src).shape[:2])
    prepared = out_root / "input.png"
    if not args.report_only:
        _write_atomic(prepared, lambda p: prepare_image(src, size, not args.no_clean, p))
    prompt = full_prompt(Path(args.prompt_file).read_text() if args.prompt_file else args.prompt,
                         cfg.get("trigger", ""))
    negative = Path(args.negative_file).read_text().strip() if args.negative_file else None
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = make_jobs(prepared, prompt, variants, seeds, cfg["modes"], size, args.length, negative)
    meta = {"name": name, "image": str(src), "prepared": str(prepared), "size": size, "length": args.length,
            "prompt": prompt, "negative": negative, "seeds": seeds, "reference": reference,
            "variants": variants}
    _write_atomic(out_root / "sweep.json", lambda p: p.write_text(json.dumps(meta, indent=2, ensure_ascii=False)))
    mine = split_jobs(jobs, args.shard)
    for j in mine:
        log.info("%-28s %s", j["id"], settings_label(j))
    log.info("%d of %d clips%s -> %s", len(mine), len(jobs), f" (shard {args.shard})" if args.shard else "",
             out_root)
    if args.dry_run:
        return {"jobs": mine}
    if not args.report_only:
        run_batch.run(cfg, mine, batch, server=args.server)
        if args.shard:   # other shards may still be rendering: the combined grid + report is a separate step
            log.info("shard %s done. When every shard has finished, build the grid + report (login node is fine): "
                     "rerun the same command with --report-only and without --server/--shard", args.shard)
            return {"jobs": mine}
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
    ap.add_argument("--shard", default=None, help="i/n: render only this part (set by slurm/sweep.sbatch arrays)")
    ap.add_argument("--report-only", action="store_true",
                    help="render nothing; build the grid + report from the finished clips (after an array run)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args)


if __name__ == "__main__":
    main()
