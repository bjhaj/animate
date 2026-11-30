"""Replay a ComfyUI video with our LoRA added: same workflow, same seed, only the LoRA changes.

    python -m animate.infer.replay --video Wan2.2_i2v_00003_.mp4 --lora wan22_debug/wan22_debug.safetensors \
        [--strengths 0,1] [--seeds orig,1] [--lightx2v orig|on|off|on,off] [--trigger] \
        [--image other.jpg] [--prompt-file p.txt] [--length 49] [--name walk_v3] [--server http://127.0.0.1:8188]

On Sol run it through slurm/replay.sbatch (starts a headless ComfyUI on a GPU).

ComfyUI stores the exact workflow it ran (the API "prompt") inside every MP4 it saves. This tool:
  1. reads that workflow from the MP4;
  2. finds the low-noise branch by following links (second sampler -> its ModelSampling -> the model
     feeding it) and inserts a LoraLoaderModelOnly there. In the official Wan 2.2 template that point is
     after the Lightx2v on/off switch, so the LoRA applies either way. The high-noise branch is untouched;
  3. renders each (lightx2v, seed, strength). Strength 0 sends the workflow unchanged (plus a frame saver),
     so it should reproduce the original video; the report says how closely it did;
  4. writes motion metrics, report.md and side-by-sides (original | LoRA 0 | LoRA 1 ...) to
     outputs/replay/<name>/.
Re-running the same command skips clips that already finished.

Defaults keep the original exactly: no trigger phrase is added (use --trigger to add "baazink style, " to
the prompt at every strength, which then also changes strength 0).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from animate.common.config import load_config
from animate.common.images import read_rgb, write_rgb
from animate.common.jsonl import write_json
from animate.common.video import read_video, write_video
from animate.infer import run_batch
from animate.infer.ab_test import clip_motion, side_by_side
from animate.infer.comfy_client import ComfyClient, ComfyError

log = logging.getLogger("replay")

LORA_ID = "replay_lora"
FRAMES_ID = "replay_frames"
FRAMES_TITLE = "Save Frames"


class ReplayError(ValueError):
    pass


# ---------------------------------------------------------------- reading the workflow

def extract_workflow(video: str | Path) -> dict:
    """The API-format workflow ComfyUI embedded in the MP4 (format tag 'prompt')."""
    exe = shutil.which("ffprobe")
    if not exe:
        raise RuntimeError("ffprobe not found on PATH")
    out = subprocess.run([exe, "-v", "error", "-show_entries", "format_tags", "-of", "json", str(video)],
                         check=True, capture_output=True, text=True).stdout
    tags = {k.lower(): v for k, v in json.loads(out).get("format", {}).get("tags", {}).items()}
    if "prompt" not in tags:
        raise ReplayError(f"{video} has no embedded ComfyUI workflow (no 'prompt' tag). Was it saved by ComfyUI's "
                          "Save Video node?")
    return json.loads(tags["prompt"])


def _src(v) -> str | None:
    """Node id a link input points at, or None for a literal value."""
    if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], int):
        return v[0]
    return None


def _of_class(wf: dict, cls: str) -> list[str]:
    return [k for k, n in wf.items() if n.get("class_type") == cls]


def samplers(wf: dict) -> tuple[str, str]:
    """(high-noise sampler id, low-noise sampler id). The low-noise sampler takes its latent from the other."""
    ks = _of_class(wf, "KSamplerAdvanced")
    for lo in ks:
        hi = _src(wf[lo]["inputs"].get("latent_image"))
        if hi in ks:
            return hi, lo
    raise ReplayError(f"expected two chained KSamplerAdvanced nodes (Wan 2.2 high -> low), found {len(ks)}")


def lora_insert_point(wf: dict) -> tuple[str, str]:
    """(node id, input name) whose model input gets rerouted through our LoRA: the low-noise ModelSampling
    node if there is one, else the low-noise sampler itself."""
    _, lo = samplers(wf)
    m = _src(wf[lo]["inputs"].get("model"))
    if m is None:
        raise ReplayError("low-noise sampler has no model link")
    if wf[m]["class_type"].startswith("ModelSampling"):
        if _src(wf[m]["inputs"].get("model")) is None:
            raise ReplayError(f"{m} ({wf[m]['class_type']}) has no model link")
        return m, "model"
    return lo, "model"


def resolve(wf: dict, v, depth: int = 0):
    """Follow a link through primitives and switch nodes to a literal value; None if it can't."""
    s = _src(v)
    if s is None:
        return v
    if depth > 20 or s not in wf:
        return None
    n = wf[s]
    ct, inp = n["class_type"], n["inputs"]
    if ct.startswith("Primitive") and "value" in inp:
        return resolve(wf, inp["value"], depth + 1)
    if ct == "ComfySwitchNode":
        on = resolve(wf, inp.get("switch"), depth + 1)
        if on is None:
            return None
        return resolve(wf, inp.get("on_true" if on else "on_false"), depth + 1)
    if ct == "ComfyMathExpression" and inp.get("expression", "").replace(" ", "") == "floor(a*b+1)":
        a, b = resolve(wf, inp.get("values.a"), depth + 1), resolve(wf, inp.get("values.b"), depth + 1)
        return int(np.floor(a * b + 1)) if a is not None and b is not None else None
    return None


def _model_chain(wf: dict, start) -> list[str]:
    """Names along a model chain (LoRAs, UNETs), following switches by their current value."""
    out, s, seen = [], _src(start), set()
    while s and s in wf and s not in seen:
        seen.add(s)
        n = wf[s]
        ct, inp = n["class_type"], n["inputs"]
        if ct == "LoraLoaderModelOnly":
            out.append(f"LoRA {inp.get('lora_name')} @ {inp.get('strength_model')}")
        elif ct == "UNETLoader":
            out.append(inp.get("unet_name"))
            break
        if ct == "ComfySwitchNode":
            on = resolve(wf, inp.get("switch"))
            s = _src(inp.get("on_true" if on else "on_false"))
        else:
            s = _src(inp.get("model"))
    return out


def lightx2v_switch(wf: dict) -> str | None:
    """The PrimitiveBoolean driving the template's switch nodes (Lightx2v on/off), if any."""
    ids = {_src(wf[k]["inputs"].get("switch")) for k in _of_class(wf, "ComfySwitchNode")} - {None}
    bools = [i for i in ids if wf.get(i, {}).get("class_type") == "PrimitiveBoolean"]
    return bools[0] if len(bools) == 1 else None


def i2v_node(wf: dict) -> str:
    ids = _of_class(wf, "WanImageToVideo")
    if len(ids) != 1:
        raise ReplayError(f"expected one WanImageToVideo node, found {len(ids)}")
    return ids[0]


def summary(wf: dict) -> dict:
    hi, lo = samplers(wf)
    i2v = wf[i2v_node(wf)]["inputs"]
    sw = lightx2v_switch(wf)
    img_id = _src(i2v.get("start_image"))
    pos, neg = _src(i2v.get("positive")), _src(i2v.get("negative"))
    shifts = {}
    for name, sid in (("high", hi), ("low", lo)):
        m = _src(wf[sid]["inputs"].get("model"))
        if m and wf[m]["class_type"].startswith("ModelSampling"):
            shifts[name] = resolve(wf, wf[m]["inputs"].get("shift"))
    h = wf[hi]["inputs"]
    return {
        "seed": resolve(wf, h.get("noise_seed")),
        "width": resolve(wf, i2v.get("width")), "height": resolve(wf, i2v.get("height")),
        "length": resolve(wf, i2v.get("length")),
        "steps": resolve(wf, h.get("steps")), "switch_step": resolve(wf, h.get("end_at_step")),
        "cfg": resolve(wf, h.get("cfg")), "sampler": h.get("sampler_name"), "scheduler": h.get("scheduler"),
        "shift": shifts,
        "lightx2v": resolve(wf, wf[sw]["inputs"]["value"]) if sw else None,
        "image": wf[img_id]["inputs"].get("image") if img_id and wf[img_id]["class_type"] == "LoadImage" else None,
        "positive": wf[pos]["inputs"].get("text") if pos else None,
        "negative": wf[neg]["inputs"].get("text") if neg else None,
        "high_chain": _model_chain(wf, wf[hi]["inputs"].get("model")),
        "low_chain": _model_chain(wf, wf[lo]["inputs"].get("model")),
        "fps": fps(wf),
    }


def fps(wf: dict) -> float:
    for k in _of_class(wf, "CreateVideo"):
        v = resolve(wf, wf[k]["inputs"].get("fps"))
        if v:
            return float(v)
    return 16.0


# ---------------------------------------------------------------- editing the workflow

def add_lora(wf: dict, lora: str | None, strength: float) -> dict:
    """Copy of wf with our LoRA on the low-noise branch. Strength 0 (or no LoRA) returns an unchanged copy."""
    wf = copy.deepcopy(wf)
    if not lora or strength == 0:
        return wf
    nid, key = lora_insert_point(wf)
    wf[LORA_ID] = {"class_type": "LoraLoaderModelOnly",
                   "inputs": {"lora_name": lora, "strength_model": float(strength), "model": wf[nid]["inputs"][key]},
                   "_meta": {"title": "LoRA"}}
    wf[nid]["inputs"][key] = [LORA_ID, 0]
    return wf


def set_seed(wf: dict, seed: int) -> None:
    hi, _ = samplers(wf)
    wf[hi]["inputs"]["noise_seed"] = int(seed)


def set_lightx2v(wf: dict, on: bool) -> None:
    sw = lightx2v_switch(wf)
    if sw is None:
        raise ReplayError("this workflow has no Lightx2v on/off switch (expected the official Wan 2.2 template)")
    wf[sw]["inputs"]["value"] = bool(on)


def set_text(wf: dict, which: str, text: str) -> None:
    nid = _src(wf[i2v_node(wf)]["inputs"].get(which))
    if not nid or "text" not in wf[nid]["inputs"]:
        raise ReplayError(f"can't find the {which} prompt node")
    wf[nid]["inputs"]["text"] = text


def set_image(wf: dict, name: str) -> None:
    nid = _src(wf[i2v_node(wf)]["inputs"].get("start_image"))
    if not nid or wf[nid]["class_type"] != "LoadImage":
        raise ReplayError("start image isn't a LoadImage node")
    wf[nid]["inputs"]["image"] = name


def set_length(wf: dict, n: int) -> None:
    if (n - 1) % 4:
        raise ReplayError("length must be 4n+1")
    wf[i2v_node(wf)]["inputs"]["length"] = int(n)


def add_frame_saver(wf: dict, prefix: str) -> None:
    """Save PNG frames (what our metrics read) from the decoder feeding the video output."""
    decs = _of_class(wf, "VAEDecode")
    feeding = [k for k in _of_class(wf, "CreateVideo") if _src(wf[k]["inputs"].get("images")) in decs]
    dec = _src(wf[feeding[0]]["inputs"]["images"]) if feeding else (decs[0] if len(decs) == 1 else None)
    if dec is None:
        raise ReplayError("can't tell which VAEDecode produces the video")
    wf[FRAMES_ID] = {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix, "images": [dec, 0]},
                     "_meta": {"title": FRAMES_TITLE}}


# ---------------------------------------------------------------- running

def _parse_list(spec: str, conv):
    return [x.strip() if x.strip() == "orig" else conv(x.strip()) for x in spec.split(",") if x.strip()]


def make_jobs(base: dict, args) -> list[dict]:
    lx = [x.strip() for x in args.lightx2v.split(",")]
    for x in lx:
        if x not in ("orig", "on", "off"):
            raise ReplayError(f"--lightx2v takes orig, on, off (got {x!r})")
    jobs = []
    for mode in lx:
        for seed in _parse_list(args.seeds, int):
            for s in [float(x) for x in args.strengths.split(",")]:
                jobs.append({"id": f"lx-{mode}_seed-{seed}_s{s:g}", "lightx2v": mode, "seed": seed, "strength": s})
    return jobs


def build(base: dict, job: dict, args, image_name: str | None, prompt: str | None, negative: str | None,
          prefix: str) -> dict:
    wf = add_lora(base, args.lora, job["strength"])
    if job["lightx2v"] != "orig":
        set_lightx2v(wf, job["lightx2v"] == "on")
    if job["seed"] != "orig":
        set_seed(wf, job["seed"])
    if image_name:
        set_image(wf, image_name)
    if prompt is not None:
        set_text(wf, "positive", prompt)
    if negative is not None:
        set_text(wf, "negative", negative)
    if args.length:
        set_length(wf, args.length)
    add_frame_saver(wf, prefix)
    return wf


def render(client: ComfyClient, wf: dict, out_dir: Path, rate: float, timeout: float, record: dict) -> dict:
    t0 = time.time()
    pid = client.queue(wf)
    hist = client.wait(pid, timeout=timeout)
    files = sorted(client.output_files(hist, FRAMES_ID), key=lambda f: f["filename"])
    if not files:
        raise ComfyError("workflow finished but produced no frames")
    frames_dir = out_dir / "frames"
    for i, f in enumerate(files):
        client.download(f, frames_dir / f"{i:05d}.png")
    frames = [read_rgb(frames_dir / f"{i:05d}.png") for i in range(len(files))]
    write_video(out_dir / "clip.mp4", frames, fps=rate, crf=14)
    rec = {**record, "status": "ok", "prompt_id": pid, "n_frames": len(files),
           "elapsed_s": round(time.time() - t0, 1)}
    write_json(out_dir / "job.json", rec)
    (out_dir / "workflow.api.json").write_text(json.dumps(wf, indent=1, ensure_ascii=False))
    return rec


def save_original(video: Path, out: Path) -> Path:
    d = out / "original" / "frames"
    if not (d.exists() and any(d.iterdir())):
        for i, f in enumerate(read_video(video)):
            write_rgb(d / f"{i:05d}.png", f)
    return d


def repro_diff(orig_dir: Path, clip_dir: Path) -> dict:
    """Mean absolute gray difference (0-1) between the original video and our strength-0 render."""
    a = sorted(orig_dir.iterdir())
    b = sorted(clip_dir.iterdir())
    n = min(len(a), len(b))
    diffs = []
    for pa, pb in zip(a[:n], b[:n], strict=True):
        ga = cv2.cvtColor(read_rgb(pa), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        gb = cv2.cvtColor(read_rgb(pb), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        if ga.shape != gb.shape:
            return {"comparable": False, "reason": f"size {ga.shape[::-1]} vs {gb.shape[::-1]}"}
        diffs.append(float(np.mean(np.abs(ga - gb))))
    m = float(np.mean(diffs))
    verdict = "matches" if m < 0.02 else ("close" if m < 0.06 else "differs")
    return {"comparable": True, "frames": n, "mean_abs_diff": round(m, 4),
            "first_frame_diff": round(diffs[0], 4), "last_frame_diff": round(diffs[-1], 4), "verdict": verdict}


def analyse(out_root: Path, jobs: list[dict], orig_dir: Path, rate: float) -> dict:
    groups: dict[tuple[str, str], list[dict]] = {}
    for j in jobs:
        d = out_root / run_batch.safe_id(j["id"])
        rec = json.loads((d / "job.json").read_text()) if (d / "job.json").exists() else {}
        if rec.get("status") != "ok":
            log.warning("%s did not finish: %s", j["id"], rec.get("error", "missing"))
            continue
        groups.setdefault((j["lightx2v"], str(j["seed"])), []).append(
            {"strength": j["strength"], "dir": d, **clip_motion(d / "frames")})
    original = {"dir": orig_dir.parent, **clip_motion(orig_dir)}
    results = []
    for (lx, seed), rows in sorted(groups.items()):
        rows.sort(key=lambda r: r["strength"])
        base = next((r for r in rows if r["strength"] == 0), None)
        for r in rows:
            r["motion_ratio"] = (round(r["figure_motion"] / base["figure_motion"], 3)
                                 if base and base["figure_motion"] > 0 else None)
        same_as_orig = lx == "orig" and seed == "orig"
        repro = repro_diff(orig_dir, base["dir"] / "frames") if (same_as_orig and base) else None
        cols = ([("original", orig_dir)] if same_as_orig else []) + \
               [(f"LoRA {r['strength']:g}", r["dir"] / "frames") for r in rows]
        sbs = side_by_side(cols, out_root / f"side_by_side_lx-{lx}_seed-{seed}.mp4", rate)
        results.append({"lightx2v": lx, "seed": seed, "side_by_side": str(sbs), "reproduction": repro,
                        "clips": [{k: (str(v) if isinstance(v, Path) else v) for k, v in r.items()} for r in rows]})
    return {"original": {k: (str(v) if isinstance(v, Path) else v) for k, v in original.items()}, "groups": results}


def write_report(out_root: Path, meta: dict, res: dict) -> Path:
    s = meta["source"]
    o = res["original"]
    lines = [f"# Replay: {meta['name']}", "",
             f"- source video: `{meta['video']}`",
             f"- LoRA: `{meta['lora']}` on the low-noise branch only (high-noise untouched)",
             f"- original settings: {s['width']}x{s['height']}, {s['length']} frames, seed {s['seed']}, "
             f"steps {s['steps']} (switch at {s['switch_step']}), cfg {s['cfg']}, shift {s['shift']}, "
             f"Lightx2v {s['lightx2v']}, image `{s['image']}`",
             f"- low-noise chain at strength 1: {' <- '.join(meta['low_chain_with_lora'])}",
             f"- trigger added: {meta['trigger_added']}" + (f"; image: `{meta['image_override']}`"
                                                             if meta.get("image_override") else ""), "",
             "Figure motion = mean frame change after removing camera drift. Motion ratio = vs strength 0 "
             "(target >= 0.8).", "",
             "| Lightx2v | seed | LoRA | camera drift (px) | figure motion | motion ratio |",
             "|---|---|---|---|---|---|",
             f"| original | {s['seed']} | - | {o['camera_drift_px']} | {o['figure_motion']} | - |"]
    for g in res["groups"]:
        for c in g["clips"]:
            lines.append(f"| {g['lightx2v']} | {g['seed']} | {c['strength']:g} | {c['camera_drift_px']} | "
                         f"{c['figure_motion']} | {c['motion_ratio'] if c['motion_ratio'] is not None else '-'} |")
    lines.append("")
    for g in res["groups"]:
        r = g["reproduction"]
        if r:
            lines.append("**Reproduction check** (strength 0 vs original): " +
                          (f"{r['verdict']}, mean abs diff {r['mean_abs_diff']} (first frame {r['first_frame_diff']}, "
                           f"last {r['last_frame_diff']}). Under 0.02 = same video up to compression; over 0.06 = a "
                           "different render (versions/nondeterminism), so compare LoRA 0 vs 1, not vs the original."
                           if r["comparable"] else f"not comparable ({r['reason']})"))
    lines += ["", "Side-by-side: " + ", ".join(f"`{Path(g['side_by_side']).name}`" for g in res["groups"]), ""]
    p = out_root / "report.md"
    p.write_text("\n".join(lines))
    return p


def comfy_input_dir() -> Path:
    return Path(os.environ.get("ANIMATE_ROOT", "")) / "comfy_input"


def run(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    video = Path(args.video)
    base = extract_workflow(video)
    src = summary(base)
    name = args.name or f"{time.strftime('%m%d_%H%M')}_{video.stem}"
    batch = f"replay/{run_batch.safe_id(name)}"
    out_root = Path(cfg["paths"]["outputs"]) / batch
    out_root.mkdir(parents=True, exist_ok=True)

    client = ComfyClient(args.server or cfg["comfy"]["server"])
    client.wait_ready()
    image_name = client.upload_image(args.image) if args.image else None
    if not image_name and src["image"] and os.environ.get("ANIMATE_ROOT"):
        if not (comfy_input_dir() / src["image"]).exists():
            raise ReplayError(f"the original drawing {src['image']!r} isn't in {comfy_input_dir()}; upload it there "
                              "(ComfyUI Load Image -> upload) or pass --image")

    prompt = Path(args.prompt_file).read_text().strip() if args.prompt_file else None
    trigger = cfg.get("trigger", "")
    if args.trigger:
        text = prompt if prompt is not None else (src["positive"] or "")
        if trigger.lower() not in text.lower():
            prompt = f"{trigger}, {text}"
    negative = Path(args.negative_file).read_text().strip() if args.negative_file else None

    jobs = make_jobs(base, args)
    rate = fps(base)
    probe = add_lora(base, args.lora, 1.0)
    meta = {"name": name, "video": str(video), "lora": args.lora, "source": src, "trigger_added": bool(args.trigger),
            "image_override": args.image, "low_chain_with_lora": summary(probe)["low_chain"],
            "high_chain": src["high_chain"], "jobs": jobs}
    (out_root / "replay.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    log.info("source: %s", {k: v for k, v in src.items() if k not in ("positive", "negative")})
    log.info("low-noise chain with LoRA: %s", " <- ".join(meta["low_chain_with_lora"]))
    log.info("%d clips -> %s", len(jobs), out_root)

    orig_dir = save_original(video, out_root)
    timeout = float(cfg["comfy"].get("timeout_s", 3600))
    for j in jobs:
        d = out_root / run_batch.safe_id(j["id"])
        if run_batch.is_done(d):
            log.info("skip %s (done)", j["id"])
            continue
        wf = build(base, j, args, image_name, prompt, negative, f"animate/{batch}/{run_batch.safe_id(j['id'])}/frame")
        try:
            rec = render(client, wf, d, rate, timeout, j)
            log.info("ok %s (%ss)", j["id"], rec["elapsed_s"])
        except (ComfyError, OSError) as e:
            log.error("%s failed: %s", j["id"], e)
            write_json(d / "job.json", {**j, "status": "error", "error": str(e)[:4000]})

    res = analyse(out_root, jobs, orig_dir, rate)
    (out_root / "metrics.json").write_text(json.dumps({**meta, **res}, indent=2, ensure_ascii=False))
    report = write_report(out_root, meta, res)
    print(report.read_text())
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="an MP4 saved by ComfyUI (its workflow is read from the file)")
    ap.add_argument("--lora", required=True, help="LoRA path relative to models/loras")
    ap.add_argument("--strengths", default="0,1")
    ap.add_argument("--seeds", default="orig", help="'orig' and/or integers, e.g. orig,1,2")
    ap.add_argument("--lightx2v", default="orig", help="orig (as saved), on, off, or a list like on,off")
    ap.add_argument("--trigger", action="store_true", help="prepend the trigger phrase to the prompt (all strengths)")
    ap.add_argument("--image", default=None, help="use a different drawing (uploaded); everything else stays")
    ap.add_argument("--prompt-file", default=None, help="replace the positive prompt")
    ap.add_argument("--negative-file", default=None, help="replace the negative prompt")
    ap.add_argument("--length", type=int, default=None, help="override the frame count (4n+1)")
    ap.add_argument("--name", default=None, help="output folder name under outputs/replay/")
    ap.add_argument("--config", default="configs/infer_wan22.yaml", help="only paths, server and timeout are used")
    ap.add_argument("--server", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args)


if __name__ == "__main__":
    main()
