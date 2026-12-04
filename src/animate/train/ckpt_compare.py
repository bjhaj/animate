"""Compare a run's checkpoints after `val_renders` + `infer_array`: side-by-sides and motion per checkpoint.

    python -m animate.train.ckpt_compare --batch val_lo_r32
    (on Sol: sbatch -p htc slurm/ckpt_compare.sbatch val_lo_r32)

Reads $ANIMATE_ROOT/outputs/<batch>/<job>/{job.json,frames/}. For every (drawing, prompt, seed, mode) it writes
side_by_side/<drawing>__p<i>__s<seed>[__<mode>].mp4 with columns base | step 1000 | step 1500 | ... and measures
camera drift and figure motion per clip (same metrics as the A/B test). Motion ratio = checkpoint / base, same
group. report.md has the per-checkpoint mean ratio (target >= 0.8) and every group's numbers; metrics.json has all.
Pick by eye first (does the line look like yours, are faces and hatching faithful, does it copy training drawings),
then use the ratio to rule out checkpoints that freeze motion.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from animate.common.config import load_config
from animate.infer.ab_test import clip_motion, side_by_side

log = logging.getLogger("ckpt_compare")


def _order(variant: str) -> tuple[int, str]:
    return (-1, "") if variant == "base" else (0, variant)  # base first, then stepNNNNNN in order


def _label(variant: str) -> str:
    return "base" if variant == "base" else f"step {int(variant[4:])}" if variant.startswith("step") else variant


def load_records(batch_dir: Path) -> list[dict]:
    recs = []
    for jf in sorted(batch_dir.glob("*/job.json")):
        rec = json.loads(jf.read_text())
        if rec.get("status") != "ok":
            log.warning("%s: %s", jf.parent.name, rec.get("status"))
            continue
        rec["dir"] = jf.parent
        recs.append(rec)
    return recs


def group_key(rec: dict) -> tuple:
    return (rec["drawing"], int(rec.get("prompt_index", 0)), int(rec["seed"]), rec.get("mode", ""))


def analyse(batch_dir: Path, fps: float = 16.0, videos: bool = True) -> dict:
    groups: dict[tuple, list[dict]] = {}
    for rec in load_records(batch_dir):
        groups.setdefault(group_key(rec), []).append(rec)
    out_groups, per_variant = [], {}
    (batch_dir / "side_by_side").mkdir(exist_ok=True)
    for key, recs in sorted(groups.items()):
        recs.sort(key=lambda r: _order(r["variant"]))
        rows = [{"variant": r["variant"], **clip_motion(r["dir"] / "frames")} for r in recs]
        base = next((r for r in rows if r["variant"] == "base"), None)
        for r in rows:
            r["motion_ratio"] = (round(r["figure_motion"] / base["figure_motion"], 3)
                                 if base and base["figure_motion"] > 0 else None)
            if r["variant"] != "base" and r["motion_ratio"] is not None:
                per_variant.setdefault(r["variant"], []).append(r["motion_ratio"])
        drawing, pi, seed, mode = key
        name = f"{drawing}__p{pi}__s{seed}" + (f"__{mode}" if mode else "")
        sbs = None
        if videos:
            sbs = side_by_side([(_label(r["variant"]), r["dir"] / "frames") for r in recs],
                               batch_dir / "side_by_side" / f"{name}.mp4", fps)
        out_groups.append({"drawing": drawing, "prompt_index": pi, "seed": seed, "mode": mode,
                           "prompt": recs[0].get("prompt", ""), "side_by_side": str(sbs) if sbs else None,
                           "clips": rows})
    summary = {v: {"mean_motion_ratio": round(float(np.mean(x)), 3), "min_motion_ratio": round(float(min(x)), 3),
                   "groups": len(x)} for v, x in sorted(per_variant.items(), key=lambda kv: _order(kv[0]))}
    return {"batch": batch_dir.name, "summary": summary, "groups": out_groups}


def write_report(batch_dir: Path, res: dict) -> Path:
    lines = [f"# Checkpoint comparison: {res['batch']}", "",
             "Motion ratio = checkpoint figure motion / base figure motion, same drawing, prompt, seed and mode.",
             "Target >= 0.8. Judge the line by eye in side_by_side/ first.", "",
             "| checkpoint | mean ratio | min ratio | groups |", "|---|---|---|---|"]
    for v, s in res["summary"].items():
        lines.append(f"| {_label(v)} | {s['mean_motion_ratio']} | {s['min_motion_ratio']} | {s['groups']} |")
    for g in res["groups"]:
        lines += ["", f"## {g['drawing']} · prompt {g['prompt_index']} · seed {g['seed']}"
                  + (f" · {g['mode']}" if g["mode"] else ""), "", f"_{g['prompt']}_", ""]
        if g["side_by_side"]:
            lines.append(f"Video: `{Path(g['side_by_side']).relative_to(batch_dir)}`")
            lines.append("")
        lines += ["| clip | figure motion | ratio | camera drift (px) |", "|---|---|---|---|"]
        for c in g["clips"]:
            lines.append(f"| {_label(c['variant'])} | {c['figure_motion']} | {c['motion_ratio']} | "
                         f"{c['camera_drift_px']} |")
    out = batch_dir / "report.md"
    out.write_text("\n".join(lines) + "\n")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", required=True, help="batch name under $ANIMATE_ROOT/outputs/")
    ap.add_argument("--config", default="configs/infer_wan22.yaml")
    ap.add_argument("--no-videos", action="store_true", help="metrics only, skip the side-by-side videos")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    batch_dir = Path(cfg["paths"]["outputs"]) / args.batch
    if not batch_dir.is_dir():
        raise SystemExit(f"no such batch: {batch_dir}")
    res = analyse(batch_dir, float(cfg["defaults"].get("fps", 16)), videos=not args.no_videos)
    (batch_dir / "metrics.json").write_text(json.dumps(res, indent=2, default=str))
    report = write_report(batch_dir, res)
    print(report.read_text())


if __name__ == "__main__":
    main()
