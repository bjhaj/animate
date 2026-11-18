"""Score every clip in one or more batches, then summarize by variant (base vs LoRA checkpoints).

    python -m animate.evaluation.run_eval --batch-dir $ANIMATE_ROOT/outputs/eval_test --name test_v1 [--cpu-only]

Writes outputs/eval/<name>/: per_clip.csv, summary.csv, summary.md, paired.csv, drift.png, curves.json.
With --report, also copies summary.md + drift.png into report/<name>/.

Metrics per clip (↑ higher is better / ↓ lower is better):
    style_sim      ↑ DINOv2 similarity of frames to the artist's corpus (mean over clip)
    style_slope    ↑ drift: trend of style_sim across the clip (negative = style fading). HEADLINE
    style_delta    ↑ last 20% minus first 20% of style_sim
    width_w1       ↓ line-width distribution distance to the corpus (px)
    tone_w1        ↓ ink tone distribution distance to the corpus
    width_w1_drift ↓ width_w1 at end minus at start
    colorfulness   ↓ should stay ~0 for black ink; rises if the model paints
    motion         - RAFT mean flow (% of diagonal). Near 0 = frozen output (style-LoRA failure mode)
    flicker_comp   - ink change after motion compensation (line boil). Reported, not minimized
    flicker_raw    - ink change without compensation
    clip_score     ↑ CLIP similarity of frames to the prompt
"""

from __future__ import annotations

import argparse
import csv
import logging
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from animate.common.config import load_config, parse_overrides
from animate.common.images import read_rgb
from animate.common.jsonl import read_jsonl, write_json
from animate.evaluation import metrics as M
from animate.infer.pick_sheet import load_jobs
from animate.infer.workflow import REPO_ROOT

log = logging.getLogger("eval")
HIGHER_BETTER = {"style_sim": True, "style_slope": True, "style_delta": True, "width_w1": False,
                 "tone_w1": False, "width_w1_drift": False, "colorfulness": False, "clip_score": True}
REPORT_COLS = ["style_sim", "style_slope", "style_delta", "width_w1", "tone_w1", "width_w1_drift",
               "colorfulness", "motion", "pixel_change", "flicker_comp", "flicker_raw", "clip_score"]


class Corpus:
    def __init__(self, cfg: dict, use_gpu: bool, dino=None):
        c = cfg["corpus"]
        rows = [r for r in read_jsonl(cfg["paths"]["manifest"])
                if r.get("split") in c["splits"] and not r.get("exclude")][: c["max_images"]]
        if not rows:
            raise SystemExit("corpus is empty: no drawings in the configured splits")
        self.images = [read_rgb(r["normalized"][c["size"]][c["variant"]]) for r in rows]
        thr = cfg["metrics"]["ink_threshold"]
        self.strokes = M.pool_samples([M.stroke_samples(M.to_gray(im), thr) for im in self.images])
        self.emb = dino.embed(self.images) if (use_gpu and dino is not None) else None
        log.info("corpus: %d drawings", len(self.images))


def score_clip(frames: list[np.ndarray], job: dict, corpus: Corpus, cfg: dict, models: dict) -> tuple[dict, list]:
    m = cfg["metrics"]
    thr = m["ink_threshold"]
    stride = max(1, int(m["frame_stride"]))
    sampled = frames[::stride]
    grays = [M.to_gray(f) for f in frames]
    row: dict = {}
    curve: list[float] = []
    if models.get("dino") is not None:
        from animate.evaluation.models import style_similarity
        sims = style_similarity(models["dino"].embed(sampled), corpus.emb, m["topk"])
        curve = [float(x) for x in sims]
        d = M.drift(sims)
        row.update(style_sim=d["mean"], style_slope=d["slope"], style_delta=d["delta"])
    every = max(1, int(m["stroke_every"]))
    idx = sorted(set(range(0, len(frames), every)) | {len(frames) - 1})
    sd = [M.stroke_distance(M.stroke_samples(grays[i], thr), corpus.strokes) for i in idx]
    widths = [s["width_w1"] for s in sd]
    row.update(width_w1=float(np.nanmean(widths)), tone_w1=float(np.nanmean([s["tone_w1"] for s in sd])),
               width_w1_drift=float(widths[-1] - widths[0]),
               density_ratio=float(np.nanmean([s["density_ratio"] for s in sd])))
    row["colorfulness"] = float(np.mean([M.colorfulness(f) for f in sampled]))
    row["pixel_change"] = M.pixel_change(grays)
    row["flicker_raw"] = M.flicker_raw(grays, thr)
    if models.get("raft") is not None:
        row.update(models["raft"].motion_and_flicker(frames, thr))
    if models.get("clip") is not None:
        text = job.get("resolved", {}).get("prompt_text") or job.get("prompt", "")
        row["clip_score"] = models["clip"].score(sampled[:: max(1, len(sampled) // 8)], text)
    return row, curve


def summarize(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    by_var: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_var[r["variant"]].append(r)
    cols = [c for c in REPORT_COLS if any(c in r for r in rows)]
    summary = []
    for v, rs in sorted(by_var.items(), key=lambda kv: (kv[0] != "base", kv[0])):
        s = {"variant": v, "n": len(rs)}
        for c in cols:
            vals = np.array([r[c] for r in rs if c in r and np.isfinite(r[c])], dtype=float)
            s[c] = float(vals.mean()) if len(vals) else float("nan")
            s[c + "_std"] = float(vals.std()) if len(vals) else float("nan")
        summary.append(s)
    # Paired comparison against base on the same drawing/prompt/seed.
    paired = []
    base = {(r["drawing"], r["prompt_index"], r["seed"]): r for r in by_var.get("base", [])}
    for v, rs in by_var.items():
        if v == "base" or not base:
            continue
        for c, hb in HIGHER_BETTER.items():
            diffs = [r[c] - base[k][c] for r in rs
                     if (k := (r["drawing"], r["prompt_index"], r["seed"])) in base and c in r and c in base[k]
                     and np.isfinite(r[c]) and np.isfinite(base[k][c])]
            if diffs:
                d = np.array(diffs)
                paired.append({"variant": v, "metric": c, "n_pairs": len(d), "mean_diff": float(d.mean()),
                               "win_rate": float(((d > 0) if hb else (d < 0)).mean())})
    return summary, paired


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def summary_markdown(summary: list[dict], paired: list[dict]) -> str:
    cols = [c for c in REPORT_COLS if c in summary[0]]
    arrow = {c: (" ↑" if HIGHER_BETTER.get(c) else " ↓" if c in HIGHER_BETTER else "") for c in cols}
    lines = ["| variant | n | " + " | ".join(c + arrow[c] for c in cols) + " |",
             "|---|---|" + "---|" * len(cols)]
    for s in summary:
        cells = [f"{s[c]:.4g} ± {s[c + '_std']:.2g}" if np.isfinite(s[c]) else "–" for c in cols]
        lines.append(f"| {s['variant']} | {s['n']} | " + " | ".join(cells) + " |")
    if paired:
        lines += ["", "Paired vs base (same drawing, prompt, seed). win_rate = share of pairs where the variant is better.",
                  "", "| variant | metric | pairs | mean diff | win rate |", "|---|---|---|---|---|"]
        for p in paired:
            lines.append(f"| {p['variant']} | {p['metric']} | {p['n_pairs']} | {p['mean_diff']:+.4g} | {p['win_rate']:.0%} |")
    return "\n".join(lines) + "\n"


def plot_drift(curves: dict[str, list[list[float]]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    grid = np.linspace(0, 1, 50)
    for v, cs in sorted(curves.items(), key=lambda kv: (kv[0] != "base", kv[0])):
        cs = [c for c in cs if len(c) > 1]
        if not cs:
            continue
        Y = np.stack([np.interp(grid, np.linspace(0, 1, len(c)), c) for c in cs])
        mu, sd = Y.mean(0), Y.std(0) / np.sqrt(len(Y))
        ax.plot(grid, mu, label=f"{v} (n={len(Y)})")
        ax.fill_between(grid, mu - sd, mu + sd, alpha=0.2)
    ax.set_xlabel("position in clip")
    ax.set_ylabel("style similarity to corpus (DINOv2)")
    ax.set_title("Style drift across the clip")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--batch-dir", type=Path, action="append", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--cpu-only", action="store_true", help="skip DINOv2 / CLIP / RAFT")
    ap.add_argument("--report", action="store_true", help="copy summary + plot to report/<name>/")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, parse_overrides(args.set))
    out = Path(cfg["paths"]["outputs"]) / "eval" / args.name
    out.mkdir(parents=True, exist_ok=True)

    models: dict = {}
    if not args.cpu_only:
        from animate.evaluation.models import Clip, Dino, Raft
        dev = cfg["metrics"]["device"]
        models = {"dino": Dino(cfg["metrics"]["dino_model"], dev), "clip": Clip(cfg["metrics"]["clip_model"], dev),
                  "raft": Raft(dev)}
    corpus = Corpus(cfg, not args.cpu_only, models.get("dino"))

    rows, curves = [], defaultdict(list)
    for bd in args.batch_dir:
        for job in load_jobs(bd):
            frames = [read_rgb(p) for p in sorted((job["_dir"] / "frames").glob("*.png"))]
            scores, curve = score_clip(frames, job, corpus, cfg, models)
            rows.append({"batch": bd.name, "job": job["id"], "variant": job.get("variant", "?"),
                         "drawing": job.get("drawing", ""), "prompt_index": job.get("prompt_index", 0),
                         "seed": job.get("seed", 0), **scores})
            if curve:
                curves[rows[-1]["variant"]].append(curve)
            log.info("scored %s", job["id"])
    if not rows:
        raise SystemExit("no finished clips found")
    summary, paired = summarize(rows)
    write_csv(out / "per_clip.csv", rows)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "paired.csv", paired)
    md = summary_markdown(summary, paired)
    (out / "summary.md").write_text(md)
    write_json(out / "curves.json", curves)
    if curves:
        plot_drift(curves, out / "drift.png")
    print(md)
    if args.report:
        rep = REPO_ROOT / "report" / args.name
        rep.mkdir(parents=True, exist_ok=True)
        for f in ("summary.md", "summary.csv", "paired.csv", "drift.png"):
            if (out / f).exists():
                shutil.copy(out / f, rep / f)
        log.info("copied to %s", rep)
    log.info("results in %s", out)


if __name__ == "__main__":
    main()
