"""A/B test a LoRA: one drawing + one prompt, same seed(s), different LoRA strengths.

    python -m animate.infer.ab_test --image drawing.jpg --prompt "a hunched man walks slowly ..." \
        --lora wan22_debug/wan22_debug.safetensors [--strengths 0,1] [--seeds 1] [--modes explore,final] \
        [--size auto|480x832] [--length 81] [--name walk_test] [--server http://127.0.0.1:8188]

On Sol run it through slurm/ab_test.sbatch, which starts a headless ComfyUI on a GPU.

What it does:
  1. Prepares the drawing like the training data (clean + fit to the canvas), unless --no-clean.
  2. Renders every (mode, seed, strength) with the Wan 2.2 workflow; strength 0 = LoRA bypassed.
     Everything except the LoRA strength is identical within a (mode, seed) group.
  3. Measures motion per clip: camera drift (global shift, px) and figure motion (frame change left
     after undoing the shift), and the motion ratio vs strength 0 (target >= 0.8).
  4. Writes side-by-side MP4s, metrics.json and report.md to outputs/ab/<name>/.
Re-running the same command skips clips that already finished.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from animate.common.config import load_config
from animate.common.images import read_gray, read_rgb, write_gray, write_rgb
from animate.common.video import read_frames, write_video
from animate.data_prep.clean import CleanParams, clean_scan
from animate.data_prep.normalize import fit_canvas
from animate.evaluation.metrics import camera_drift, residual_motion
from animate.infer import run_batch

log = logging.getLogger("ab_test")


def parse_size(spec: str, img_shape: tuple[int, int]) -> tuple[int, int]:
    """Return (W, H). 'auto' = 480x832 for portrait drawings, 832x480 for landscape."""
    if spec == "auto":
        h, w = img_shape
        return (480, 832) if h > w else (832, 480)
    w, h = (int(x) for x in spec.lower().split("x"))
    if w % 16 or h % 16:
        raise ValueError(f"size must be divisible by 16, got {w}x{h}")
    return w, h


def prepare_like_comfy(src: Path, size: tuple[int, int], out: Path) -> Path:
    """Approximates ComfyUI's WanImageToVideo on a photo: centre-crop to the target aspect, bilinear resize WITHOUT
    smoothing (torch interpolate, antialias off), colour kept. A smoothing resize (INTER_AREA) softened the lines a lot
    (sharpness 3150 vs 6800, Dec 6). Where possible, hand ComfyUI the original photo instead (loop.py prep: comfy)."""
    img = read_rgb(src)
    W, H = size
    h, w = img.shape[:2]
    if w / h > W / H:                       # too wide: crop the sides
        cw = int(round(h * W / H))
        img = img[:, (w - cw) // 2:(w - cw) // 2 + cw]
    else:                                   # too tall: crop top and bottom
        ch = int(round(w * H / W))
        img = img[(h - ch) // 2:(h - ch) // 2 + ch]
    import cv2
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)
    write_rgb(out, img)
    return out


def prepare_image(src: Path, size: tuple[int, int], clean: bool, out: Path) -> Path:
    img = read_gray(src)
    if clean:
        img = clean_scan(img, CleanParams()).gray
    W, H = size
    img = fit_canvas(img, (W, H), orientation="portrait" if H > W else "landscape")
    write_gray(out, img)
    return out


def full_prompt(prompt: str, trigger: str) -> str:
    """Same text for every strength. Adds the trigger if the prompt doesn't already contain it."""
    prompt = prompt.strip()
    return prompt if trigger.lower() in prompt.lower() else f"{trigger}, {prompt}"


def make_jobs(image: Path, prompt: str, lora: str, strengths: list[float], seeds: list[int],
              modes: list[str], mode_cfg: dict, size: tuple[int, int], length: int,
              negative: str | None) -> list[dict]:
    jobs = []
    for mode in modes:
        if mode not in mode_cfg:
            raise ValueError(f"unknown mode {mode!r}; have {sorted(mode_cfg)}")
        for seed in seeds:
            for s in strengths:
                job = {"id": f"{mode}_seed{seed}_s{s:g}", "image": str(image), "prompt": prompt,
                       "prompt_template": "{prompt}", "seed": seed, "width": size[0], "height": size[1],
                       "length": length, "lora_name": lora if s > 0 else None, "lora_strength": s,
                       "mode": mode, "strength": s, **mode_cfg[mode]}
                if negative is not None:
                    job["negative"] = negative
                jobs.append(job)
    return jobs


def clip_motion(frames_dir: Path) -> dict:
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255 for f in read_frames(frames_dir)]
    drift = camera_drift(grays)
    resid = residual_motion(grays)
    dx, dy = drift[-1]
    return {"frames": len(grays), "camera_drift_px": round(float(np.hypot(dx, dy)), 1),
            "camera_dx_px": round(dx, 1), "camera_dy_px": round(dy, 1),
            "figure_motion": round(float(np.nanmean(resid[1:])), 4) if len(resid) > 1 else 0.0,
            "figure_motion_last": round(resid[-1], 4)}


def _label(frame: np.ndarray, text: str) -> np.ndarray:
    f = np.ascontiguousarray(frame.copy())
    cv2.rectangle(f, (0, 0), (min(f.shape[1], 12 + 13 * len(text)), 34), (255, 255, 255), -1)
    cv2.putText(f, text, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 0, 0), 2, cv2.LINE_AA)
    return f


def side_by_side(clips: list[tuple[str, Path]], out: Path, fps: float) -> Path:
    vids = [(label, read_frames(d)) for label, d in clips]
    n = min(len(v) for _, v in vids)
    frames = [np.hstack([_label(v[i], label) for label, v in vids]) for i in range(n)]
    return write_video(out, frames, fps=fps, crf=16)


def analyse(out_root: Path, jobs: list[dict], fps: float) -> dict:
    groups: dict[tuple[str, int], list[dict]] = {}
    for j in jobs:
        d = out_root / run_batch.safe_id(j["id"])
        rec = json.loads((d / "job.json").read_text()) if (d / "job.json").exists() else {}
        if rec.get("status") != "ok":
            log.warning("%s did not finish: %s", j["id"], rec.get("error", "missing"))
            continue
        groups.setdefault((j["mode"], j["seed"]), []).append(
            {"strength": j["strength"], "dir": d, **clip_motion(d / "frames")})
    results = []
    for (mode, seed), rows in sorted(groups.items()):
        rows.sort(key=lambda r: r["strength"])
        base = next((r for r in rows if r["strength"] == 0), None)
        for r in rows:
            r["motion_ratio"] = (round(r["figure_motion"] / base["figure_motion"], 3)
                                 if base and base["figure_motion"] > 0 else None)
        sbs = side_by_side([(f"{mode} seed {seed} LoRA {r['strength']:g}", r["dir"] / "frames") for r in rows],
                           out_root / f"side_by_side_{mode}_seed{seed}.mp4", fps)
        results.append({"mode": mode, "seed": seed, "side_by_side": str(sbs),
                        "clips": [{k: (str(v) if isinstance(v, Path) else v) for k, v in r.items()} for r in rows]})
    return {"groups": results}


def write_report(out_root: Path, meta: dict, res: dict) -> Path:
    lines = [f"# A/B: {meta['name']}", "", f"- image: `{meta['image']}` (prepared: `{meta['prepared']}`)",
             f"- LoRA: `{meta['lora']}` · size {meta['size'][0]}x{meta['size'][1]} · {meta['length']} frames",
             f"- prompt: {meta['prompt']}", "",
             "Figure motion = mean frame change after removing camera drift. Motion ratio = vs strength 0 "
             "(target >= 0.8).", "",
             "| mode | seed | LoRA | camera drift (px) | figure motion | motion ratio | video |",
             "|---|---|---|---|---|---|---|"]
    for g in res["groups"]:
        for c in g["clips"]:
            lines.append(f"| {g['mode']} | {g['seed']} | {c['strength']:g} | {c['camera_drift_px']} | "
                         f"{c['figure_motion']} | {c['motion_ratio'] if c['motion_ratio'] is not None else '-'} | "
                         f"`{Path(c['dir']).name}/clip.mp4` |")
    lines += ["", "Side-by-side: " + ", ".join(f"`{Path(g['side_by_side']).name}`" for g in res["groups"]), ""]
    p = out_root / "report.md"
    p.write_text("\n".join(lines))
    return p


def run(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    name = args.name or f"{time.strftime('%m%d_%H%M')}_{Path(args.image).stem}"
    batch = f"ab/{run_batch.safe_id(name)}"
    out_root = Path(cfg["paths"]["outputs"]) / batch
    out_root.mkdir(parents=True, exist_ok=True)
    src = Path(args.image)
    size = parse_size(args.size, read_gray(src).shape[:2])
    prepared = prepare_image(src, size, not args.no_clean, out_root / "input.png")
    prompt = full_prompt(Path(args.prompt_file).read_text() if args.prompt_file else args.prompt,
                         cfg.get("trigger", ""))
    strengths = [float(x) for x in args.strengths.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    modes = [m.strip() for m in args.modes.split(",")]
    negative = (Path(args.negative_file).read_text().strip() if getattr(args, "negative_file", None)
                else args.negative)
    jobs = make_jobs(prepared, prompt, args.lora, strengths, seeds, modes, cfg["modes"], size, args.length,
                     negative)
    meta = {"name": name, "image": str(src), "prepared": str(prepared), "lora": args.lora, "size": size,
            "length": args.length, "prompt": prompt, "negative": negative, "strengths": strengths, "seeds": seeds, "modes": modes}
    (out_root / "ab.json").write_text(json.dumps(meta, indent=2))
    log.info("%d clips -> %s", len(jobs), out_root)
    run_batch.run(cfg, jobs, batch, server=args.server)
    res = analyse(out_root, jobs, float(cfg["defaults"]["fps"]))
    (out_root / "metrics.json").write_text(json.dumps({**meta, **res}, indent=2))
    report = write_report(out_root, meta, res)
    print(report.read_text())
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="drawing (raw photo or prepped PNG)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prompt", help="motion prompt; the trigger is added if missing")
    g.add_argument("--prompt-file", help="text file with the prompt (easier for long prompts)")
    ap.add_argument("--lora", required=True, help="LoRA path relative to models/loras, e.g. wan22_debug/x.safetensors")
    ap.add_argument("--strengths", default="0,1")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--modes", default="explore", help="comma list of modes from the config: explore, final")
    ap.add_argument("--size", default="auto", help="WxH, or auto (480x832 portrait / 832x480 landscape)")
    ap.add_argument("--length", type=int, default=81)
    ap.add_argument("--negative", default=None, help="override the config's negative prompt")
    ap.add_argument("--negative-file", default=None, help="text file with the negative prompt")
    ap.add_argument("--no-clean", action="store_true", help="skip the training-style cleanup of the drawing")
    ap.add_argument("--name", default=None, help="output folder name under outputs/ab/")
    ap.add_argument("--config", default="configs/infer_wan22.yaml")
    ap.add_argument("--server", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args)


if __name__ == "__main__":
    main()
