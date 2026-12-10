"""Bridge a planned take with Wan: generated in-between frames at every join of a stitch plan.

    python -m animate.infer.bridges --take configs/takes/beggar_pool.yaml [--server URL] [--dry-run]

On Sol: sbatch slurm/bridges.sbatch --take configs/takes/beggar_pool.yaml

The plan (order of clips, the frame each is entered at and left at) is the automatic one from the join search
(stitch.py / the join editor). At each join A -> B, Wan's first-last-frame generation gets A's last `context_start`
frames at the start and B's first `context_end` frames at the end, with `new_frames` to invent in between
(5 + 4 + 4 = 13 frames: whole VAE latents at both ends). Only the new frames are used, placed between the real ones:
A[..out] + new + B[in..]. Earlier bridges (Dec 6) were pinned to ONE frame at each end and invented 15-31 frames,
and lost the style; here the motion on both sides is given and only 4 frames are invented.

Per join, `seeds_per_join` candidates are scored: the steps from A's last frame into the new frames and from them
into B's first frame, against a normal frame step (1.0 = an ordinary step), plus ink and darkness against the
reference clip. The best is kept unless `picks: {join: seed}` overrides it. Resumable (finished bridges are re-used).

Take YAML: name, sources {clip: mp4}, order [clips], clips {clip: {in, out}}, prompts [prompt], lora, lora2, mode,
seeds_per_join, first_seed, context_start, context_end, new_frames, reference_clip, picks.
Outputs, outputs/takes/<name>/: frames/<clip>/, join<k>_<A>_<B>_s<seed>_<hash>/ (the bridge clip), take.mp4,
joins.mp4 (every join, 1.5 s either side, labelled), review_join<k>.mp4 (candidates), manifest.json.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import yaml

from animate.common.config import load_config
from animate.common.images import read_rgb
from animate.common.video import read_frames, write_video
from animate.infer import run_batch
from animate.infer.ab_test import full_prompt
from animate.infer.longtake import _Seq, _tile, clip_stats
from animate.infer.loop import _lora_fields, small_frames, typical_step

log = logging.getLogger("bridges")
FLF_WORKFLOW = "comfy/workflows/wan22_flf2v.api.json"
DEFAULTS = {"mode": "explore", "seeds_per_join": 2, "first_seed": 1, "context_start": 5, "context_end": 4,
            "new_frames": 4, "reference_clip": None, "picks": {}, "join_context": 24, "review_tail": 16}


def load_take(path: str | Path) -> dict:
    t = yaml.safe_load(Path(path).read_text()) or {}
    for k, v in DEFAULTS.items():
        t.setdefault(k, v)
    for key in ("name", "sources", "order", "clips", "prompts"):
        if not t.get(key):
            raise ValueError(f"take {path}: missing {key!r}")
    missing = [c for c in t["order"] if c not in t["sources"] or c not in t["clips"]]
    if missing:
        raise ValueError(f"take {path}: no source or in/out for {missing}")
    cs, ce, nf = int(t["context_start"]), int(t["context_end"]), int(t["new_frames"])
    if (cs - 1) % 4 or ce % 4 or nf % 4 or nf < 4:
        raise ValueError("context_start must be 1 + 4k, context_end and new_frames multiples of 4 (whole VAE latents)")
    t["picks"] = {int(k): int(v) for k, v in (t.get("picks") or {}).items()}
    return t


def score_bridge(new: np.ndarray, a_last: np.ndarray, b_first: np.ndarray, typ: float, st: dict, ref: dict) -> dict:
    """Steps A -> new frames -> B against a normal frame step, plus ink/darkness against the reference."""
    steps = [float(np.abs(new[0] - a_last).mean())] + \
            [float(np.abs(new[i + 1] - new[i]).mean()) for i in range(len(new) - 1)] + \
            [float(np.abs(b_first - new[-1]).mean())]
    rel = [s / max(typ, 1e-6) for s in steps]
    cont = sum(max(0.0, r - 1.0) for r in rel)               # any step bigger than normal is a visible jump
    style = abs(st["ink"] / max(ref["ink"], 1e-6) - 1) + abs(st["dark"] / max(ref["dark"], 1e-6) - 1)
    return {"steps": [round(r, 2) for r in rel], "continuity": round(cont, 3), "style": round(style, 3),
            "ink": st["ink"], "dark": st["dark"], "total": round(cont + style, 3)}


def run(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    take = load_take(args.take)
    name = run_batch.safe_id(take["name"])
    batch = f"takes/{name}"
    out_root = Path(cfg["paths"]["outputs"]) / batch
    mode_cfg = cfg["modes"][take["mode"]]
    fps = float(cfg["defaults"]["fps"])
    prompt = full_prompt(take["prompts"][0], cfg.get("trigger", ""))
    cs, ce, nf = int(take["context_start"]), int(take["context_end"]), int(take["new_frames"])
    length = cs + nf + ce
    order = take["order"]
    joins = list(zip(order[:-1], order[1:], strict=True))
    if args.dry_run:
        log.info("%s: %d clips, %d joins x %d seeds; bridges of %d frames (%d + %d new + %d)", name, len(order),
                 len(joins), take["seeds_per_join"], length, cs, nf, ce)
        return {"take": take}

    # Source clips as PNG frames (uploaded as bridge context; unique names: ComfyUI's input folder is shared).
    files: dict[str, list[Path]] = {}
    for c in order:
        d = out_root / "frames" / c
        if not (d.is_dir() and any(d.glob("*.png"))):
            d.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(read_frames(take["sources"][c])):
                cv2.imwrite(str(d / f"{name}_{c}_{i:03d}.png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        files[c] = sorted(d.glob("*.png"))
    h, w = read_rgb(files[order[0]][0]).shape[:2]
    small = {c: small_frames(files[c]) for c in order}
    typ = float(np.median([typical_step(small[c]) for c in order]))
    if take.get("reference_clip") and Path(take["reference_clip"]).exists():
        ref = clip_stats(read_frames(take["reference_clip"])[10:])
    else:
        ref = clip_stats(files[order[0]][10:])

    sig = json.dumps({k: take.get(k) for k in ("prompts", "lora", "lora2", "mode", "context_start", "context_end",
                                                 "new_frames")}, sort_keys=True)
    tag = hashlib.sha1(sig.encode()).hexdigest()[:6]
    fcfg = copy.deepcopy(cfg)
    fcfg["comfy"]["workflow"] = FLF_WORKFLOW
    all_jobs, per_join = [], []
    for k, (a, b) in enumerate(joins, 1):
        ao, bi = int(take["clips"][a]["out"]), int(take["clips"][b]["in"])
        start = [str(p) for p in files[a][ao - cs + 1:ao + 1]]
        end = [str(p) for p in files[b][bi:bi + ce]]
        if len(start) != cs or len(end) != ce:
            raise ValueError(f"join {k} {a}->{b}: not enough frames around out {ao} / in {bi}")
        seeds = [int(take["first_seed"]) + 100 * k + j for j in range(int(take["seeds_per_join"]))]
        if k in take["picks"] and take["picks"][k] not in seeds:
            seeds.append(take["picks"][k])
        jobs = [{"id": f"join{k:02d}_{a}_{b}_o{ao}_i{bi}_s{s}_{tag}", "image": start[0], "context_images": start,
                 "end_image": end[0], "end_images": end, "prompt": prompt, "prompt_template": "{prompt}", "seed": s,
                 "width": w, "height": h, "length": length, **mode_cfg, **_lora_fields(take)} for s in seeds]
        per_join.append((k, a, b, ao, bi, jobs))
        all_jobs += jobs
    log.info("%s: %d joins x %d seeds = %d bridges (%d frames each, %d new)", name, len(joins),
             take["seeds_per_join"], len(all_jobs), length, nf)
    if not args.assemble_only:
        run_batch.run(fcfg, all_jobs, batch, server=args.server)

    manifest = {"take": take, "settings": mode_cfg, "typical_step": round(typ, 3), "reference": ref, "joins": []}
    kept: dict[int, list[Path]] = {}
    for k, a, b, ao, bi, jobs in per_join:
        cands = []
        for j in jobs:
            d = out_root / j["id"]
            if not run_batch.is_done(d):
                log.warning("join %d seed %d: not rendered or failed", k, j["seed"])
                continue
            fr = sorted((d / "frames").glob("*.png"))
            new = fr[cs:cs + nf]
            sc = score_bridge(small_frames(new), small[a][ao], small[b][bi], typ, clip_stats(new, every=1), ref)
            cands.append({"seed": j["seed"], "id": j["id"], "new": new, "scores": sc})
        if not cands:
            raise SystemExit(f"join {k}: no bridge rendered")
        best = (next(c for c in cands if c["seed"] == take["picks"][k]) if k in take["picks"]
                else min(cands, key=lambda c: c["scores"]["total"]))
        kept[k] = best["new"]
        gap = float(np.abs(small[b][bi] - small[a][ao]).mean()) / typ
        manifest["joins"].append({"join": k, "from": a, "to": b, "out": ao, "in": bi, "gap_without_bridge": round(gap, 2),
                                  "kept": best["id"], "seed": best["seed"],
                                  "picked_by": "artist" if k in take["picks"] else "score",
                                  "candidates": [{"seed": c["seed"], "scores": c["scores"]} for c in cands]})
        log.info("join %d %s->%s: gap %.2f steps without a bridge; kept seed %d, steps %s", k, a, b, gap,
                 best["seed"], best["scores"]["steps"])
        # review: each candidate after A's last second, then into B's first second
        tail = files[a][max(0, ao - int(take["review_tail"]) + 1):ao + 1]
        head = files[b][bi:bi + int(take["review_tail"])]
        streams = [tail + c["new"] + head for c in cands]
        n = max(len(s) for s in streams)
        frames = []
        for i in range(n):
            row = []
            for c, s in zip(cands, streams, strict=True):
                part = "bridge" if len(tail) <= i < len(tail) + nf else ("before" if i < len(tail) else "after")
                lab = [(f"seed {c['seed']}  score {c['scores']['total']:.2f}" + ("  KEPT" if c is best else ""),
                        (180, 0, 0) if c is best else (0, 0, 0)), (part, (0, 120, 0) if part == "bridge" else (90, 90, 90))]
                row.append(_tile(read_rgb(s[min(i, len(s) - 1)]), lab))
            frames.append(np.hstack(row))
        write_video(out_root / f"review_join{k:02d}.mp4", frames, fps=fps, crf=18)

    seq, labels, marks = [], [], []
    for p, c in enumerate(order):
        if p > 0:
            marks.append(len(seq))
            seq += [("f", f) for f in kept[p]]
            labels += [f"join {p}: Wan bridge"] * len(kept[p])
        cin, cout = int(take["clips"][c]["in"]), int(take["clips"][c]["out"])
        seq += [("f", f) for f in files[c][cin:cout + 1]]
        labels += [c] * (cout - cin + 1)
    write_video(out_root / "take.mp4", _Seq(seq), fps=fps, crf=14)
    jc = int(take["join_context"])
    jent, jlab = [], []
    for m in marks:
        for i in range(max(0, m - jc), min(len(seq), m + nf + jc)):
            jent.append(seq[i])
            jlab.append(labels[i])
    write_video(out_root / "joins.mp4", _Seq(jent, jlab), fps=fps, crf=16)
    manifest.update(frames=len(seq), seconds=round(len(seq) / fps, 1))
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    log.info("take: %d frames = %.1f s -> %s", len(seq), len(seq) / fps, out_root / "take.mp4")
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--take", required=True)
    ap.add_argument("--config", default="configs/infer_wan22.yaml")
    ap.add_argument("--server", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--assemble-only", action="store_true", help="no rendering: re-score and re-assemble")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args)


if __name__ == "__main__":
    main()
