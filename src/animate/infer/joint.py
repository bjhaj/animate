"""Joint generation: one long Wan 2.2 video denoised in overlapping context windows (no clips, no joins).

    python -m animate.infer.joint --spec configs/joint/beggar_joint_test.yaml [--server URL] [--probe] [--dry-run]

On Sol: sbatch slurm/joint.sbatch --spec configs/joint/beggar_joint_test.yaml   (add --probe to only inspect nodes)

Why: clips generated independently never agree (pose, every hatch mark), so any join between them must morph, every
~3 s. Here the whole video is ONE generation: ComfyUI's context-window node makes the sampler denoise overlapping
windows of `context_length` frames and fuse them at every step, so neighbouring windows agree before any of them is
finished. `closed_loop` lets the last window wrap onto the first: a seamless loop by construction.

The graph is the clip recipe (comfy/workflows/wan22_i2v.api.json: Lightx2v 4 steps, S + L on the low-noise expert)
with a context-window node inserted after each expert's Model Sampling node, and the decoder swapped for a tiled one
(a 40 s video is 641 frames). Node names and inputs differ between ComfyUI versions, so the runner first asks the
server (/object_info) which context-window and tiled-decode nodes it has, prints their inputs (probe.json), checks
the spec's settings against them, and only then queues anything.

Spec YAML: name, image, prompt, width, height, lora, lora2, seed, context {node inputs, shared by all variants},
decode {tiled-decoder inputs}, variants [{id, frames, seed?, context: {overrides}}].
Outputs, outputs/joint/<name>/: probe.json, <variant>/ (frames/, clip.mp4, job.json, [loop_x3.mp4]), analysis.json,
report.md, <variant>_timeline.png (a frame and a face crop every 2 s: does he stay the same man?).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from animate.common.config import load_config
from animate.common.images import read_rgb
from animate.common.jsonl import write_json
from animate.common.video import write_video
from animate.infer import run_batch

log = logging.getLogger("joint")
WORKFLOW = "comfy/workflows/wan22_i2v.api.json"
# Tried in order; the first the server has is used. (ComfyUI core: comfy_extras/nodes_context_windows.py.)
CONTEXT_NODES = ("WanContextWindowsManual", "ContextWindowsManual")
DECODE_NODES = ("VAEDecodeTiled",)
FPS = 16


# ---- server inspection ----

def node_schema(client, class_type: str) -> dict | None:
    """{input name: spec} for one node type (required + optional), or None if the server doesn't have it."""
    r = client.session.get(client._url(f"/object_info/{class_type}"), timeout=client.timeout)
    if not r.ok or class_type not in (r.json() or {}):
        return None
    inp = r.json()[class_type].get("input", {})
    return {**inp.get("required", {}), **inp.get("optional", {})}


def probe(client) -> dict:
    """Which context-window / tiled-decode nodes exist, with their inputs; also lists any other node whose name
    mentions context windows, in case the core names changed."""
    out = {"context": {}, "decode": {}, "other_context_like": []}
    for c in CONTEXT_NODES:
        s = node_schema(client, c)
        if s is not None:
            out["context"][c] = s
    for c in DECODE_NODES:
        s = node_schema(client, c)
        if s is not None:
            out["decode"][c] = s
    r = client.session.get(client._url("/object_info"), timeout=max(client.timeout, 120))
    if r.ok:
        out["other_context_like"] = sorted(k for k in r.json() if "context" in k.lower() and k not in CONTEXT_NODES)
    return out


def default_value(spec) -> object:
    """A node input's default from its /object_info spec: [type, {default}] or [[options], {...}]."""
    if not isinstance(spec, (list, tuple)) or not spec:
        return None
    kind, meta = spec[0], (spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {})
    if "default" in meta:
        return meta["default"]
    if isinstance(kind, (list, tuple)) and kind:
        return kind[0]
    return None


def node_inputs(schema: dict, wanted: dict, skip: tuple[str, ...]) -> dict:
    """Inputs for a new node: every widget input at its default, then the spec's values. Link inputs (`skip`, e.g.
    model / samples / vae) are wired by the caller. Unknown spec keys are an error, listing what the node accepts."""
    unknown = sorted(set(wanted) - set(schema))
    if unknown:
        raise SystemExit(f"spec sets {unknown}, which this node doesn't have; it accepts: {sorted(schema)}")
    out = {}
    for name, spec in schema.items():
        if name in skip:
            continue
        v = default_value(spec)
        if v is not None:
            out[name] = v
    out.update(wanted)
    return out


# ---- graph surgery ----

def _by_title(wf: dict, title: str) -> tuple[str, dict]:
    for k, n in wf.items():
        if n.get("_meta", {}).get("title") == title:
            return k, n
    raise KeyError(title)


def add_context_windows(wf: dict, class_type: str, inputs: dict) -> dict:
    """Put a context-window node between each expert's Model Sampling node and its sampler."""
    wf = json.loads(json.dumps(wf))
    nxt = max(int(k) for k in wf if k.isdigit()) + 1
    for side in ("High", "Low"):
        ms_id, _ = _by_title(wf, f"Model Sampling {side}")
        _, sampler = _by_title(wf, f"Sampler {side}")
        cid = str(nxt)
        nxt += 1
        wf[cid] = {"class_type": class_type, "inputs": {"model": [ms_id, 0], **inputs},
                   "_meta": {"title": f"Context Windows {side}"}}
        sampler["inputs"]["model"] = [cid, 0]
    return wf


def use_tiled_decode(wf: dict, class_type: str, inputs: dict) -> dict:
    wf = json.loads(json.dumps(wf))
    _, dec = _by_title(wf, "Decode")
    dec["class_type"] = class_type
    dec["inputs"] = {"samples": dec["inputs"]["samples"], "vae": dec["inputs"]["vae"], **inputs}
    return wf


def drop_video_nodes(wf: dict) -> dict:
    """The runner writes the MP4 itself from the frames (as run_batch does); skip ComfyUI's own video encode."""
    return {k: n for k, n in wf.items() if n["class_type"] not in ("CreateVideo", "SaveVideo")}


def build(template: dict, spec: dict, variant: dict, image_name: str, negative: str, ctx: tuple[str, dict],
          dec: tuple[str, dict] | None) -> dict:
    from animate.infer.workflow import build_prompt
    params = {"image": image_name, "prompt": spec["prompt"], "negative": negative,
              "seed": int(variant.get("seed", spec.get("seed", 1))), "width": int(spec["width"]),
              "height": int(spec["height"]), "length": int(variant["frames"]), "lightx2v": True, "steps": 4,
              "cfg": 1.0, "shift": 5.0, "switch_frac": 0.5, "sampler": "euler", "scheduler": "simple",
              "filename_prefix": f"animate/joint/{run_batch.safe_id(spec['name'])}/{variant['id']}/frame"}
    for key, (nk, sk) in {"lora": ("lora_name", "lora_strength"), "lora2": ("lora2_name", "lora2_strength")}.items():
        if spec.get(key):
            params[nk], params[sk] = spec[key]["name"], float(spec[key]["strength"])
    wf = drop_video_nodes(build_prompt(template, params))
    wf = add_context_windows(wf, ctx[0], ctx[1])
    if dec:
        wf = use_tiled_decode(wf, dec[0], dec[1])
    return wf


# ---- analysis (what to look at: identity wander, seams at window boundaries, the loop seam) ----

def analyse(frames_dir: Path, closed_loop: bool, stride: int | None) -> dict:
    from animate.infer.longtake import clip_stats
    from animate.infer.loop import small_frames, typical_step
    from animate.infer.vace_join import FACE, detail, figure_x
    files = sorted(frames_dir.glob("*.png"))
    small = small_frames(files)
    typ = typical_step(small)
    steps = np.abs(np.diff(small, axis=0)).mean(axis=(1, 2)) / max(typ, 1e-6)
    win = 2 * FPS                                  # 2-s windows: style and identity over time vs the first 2 s
    per = []
    for s in range(0, len(files) - win + 1, win):
        part = files[s:s + win]
        st = clip_stats(part, every=4)
        d = np.array([detail(read_rgb(p)) for p in part[::8]])
        per.append({"t": round(s / FPS, 1), "ink": st["ink"], "dark": st["dark"],
                    "face_detail": round(float(d[:, 1].mean()), 1), "figure_x": round(figure_x(read_rgb(part[0])), 1)})
    first = per[0] if per else None
    out = {"frames": len(files), "seconds": round(len(files) / FPS, 2), "typical_step": round(typ, 3),
           "max_step": round(float(steps.max()), 2), "p99_step": round(float(np.percentile(steps, 99)), 2),
           "per_2s": per, "face_crop": [FACE[0].start, FACE[0].stop, FACE[1].start, FACE[1].stop]}
    if first:
        out["drift_vs_first_2s"] = {k: round(max(abs(p[k] / max(first[k], 1e-6) - 1) for p in per), 3)
                                    for k in ("ink", "dark", "face_detail")}
    if closed_loop:
        out["loop_seam_step"] = round(float(np.abs(small[0] - small[-1]).mean()) / max(typ, 1e-6), 2)
    # morph measures that agreed with the artist's ratings (evaluation/morph.py), normalized by this video's median:
    # the VACE joins scored about 2-3x their real clips here (p90 residual, mean head speed)
    from animate.evaluation import morph
    gray = [cv2.resize(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2GRAY), morph.SIZE, interpolation=cv2.INTER_AREA)
            for f in files]
    res = morph.residuals(gray)
    res = res / max(float(np.median(res)), 1e-6)
    head = morph.head_speeds(gray)
    head = head / max(float(np.nanmedian(head)), 1e-6)
    out["morph_p90"] = round(float(np.percentile(res, 90)), 2)
    out["morph_max"] = round(float(res.max()), 2)
    out["head_speed_p99"] = round(float(np.nanpercentile(head, 99)), 2)
    out["morph_worst_seconds"] = sorted({round(float(i) / FPS, 1) for i in np.argsort(-res)[:5]})
    if stride:                                     # seams at window boundaries would show as periodic step peaks
        b = [i for i in range(stride, len(steps), stride)]
        near = sorted({j for i in b for j in range(i - 4, i + 4) if 0 <= j < len(steps)})
        far = [j for j in range(len(steps)) if j not in set(near)]
        out["steps_at_window_boundaries"] = round(float(np.mean([steps[i - 1] for i in b])), 2) if b else None
        out["steps_elsewhere"] = round(float(np.mean([s for i, s in enumerate(steps) if (i + 1) % stride])), 2)
        if near and far:                           # +-4 frames: fusion can smear a seam over a few frames
            out["morph_near_boundaries"] = round(float(res[near].mean()), 2)
            out["morph_elsewhere"] = round(float(res[far].mean()), 2)
            out["head_speed_near_boundaries"] = round(float(np.nanmean(head[near])), 2)
            out["head_speed_elsewhere"] = round(float(np.nanmean(head[far])), 2)
    return out


def timeline(frames_dir: Path, path: Path) -> None:
    """One frame and one enlarged face crop every 2 s, in a strip (does he stay the same man?)."""
    from animate.infer.vace_join import FACE
    files = sorted(frames_dir.glob("*.png"))[::2 * FPS]
    top, bottom = [], []
    for f in files:
        img = cv2.imread(str(f))
        top.append(cv2.resize(img, (120, 208), interpolation=cv2.INTER_AREA))
        bottom.append(cv2.resize(img[FACE], (120, 120), interpolation=cv2.INTER_AREA))
    if top:
        cv2.imwrite(str(path), np.vstack([np.hstack(top), np.hstack(bottom)]))


# ---- run ----

def load_spec(path: str | Path) -> dict:
    s = yaml.safe_load(Path(path).read_text()) or {}
    for k in ("name", "image", "prompt", "width", "height", "variants"):
        if not s.get(k):
            raise ValueError(f"spec {path}: missing {k!r}")
    for v in s["variants"]:
        if (int(v["frames"]) - 1) % 4:
            raise ValueError(f"variant {v['id']}: frames must be 4n+1")
    return s


def run(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    spec = load_spec(args.spec)
    name = run_batch.safe_id(spec["name"])
    out_root = Path(cfg["paths"]["outputs"]) / "joint" / name
    if args.dry_run:
        for v in spec["variants"]:
            log.info("%s: %d frames (%.1f s), context %s", v["id"], v["frames"], v["frames"] / FPS,
                     {**(spec.get("context") or {}), **(v.get("context") or {})})
        return {"variants": spec["variants"]}

    from animate.infer.comfy_client import ComfyClient
    from animate.infer.workflow import load_template
    client = ComfyClient(args.server or cfg["comfy"]["server"])
    client.wait_ready()
    out_root.mkdir(parents=True, exist_ok=True)
    info = probe(client)
    (out_root / "probe.json").write_text(json.dumps(info, indent=2, default=str))
    log.info("context-window nodes: %s", {k: sorted(v) for k, v in info["context"].items()} or "NONE")
    log.info("tiled decoders: %s", {k: sorted(v) for k, v in info["decode"].items()} or "NONE")
    if info["other_context_like"]:
        log.info("other nodes mentioning 'context': %s", info["other_context_like"])
    for c, s in info["context"].items():
        log.info("%s inputs: %s", c, json.dumps(s, default=str)[:1500])
    if not info["context"]:
        raise SystemExit("this ComfyUI has no context-window node (update ComfyUI, or see other_context_like above)")
    if args.probe:
        return {"probe": info}

    ctx_class = next(c for c in CONTEXT_NODES if c in info["context"])
    ctx_schema = info["context"][ctx_class]
    dec = None
    if info["decode"]:
        dec_class = next(c for c in DECODE_NODES if c in info["decode"])
        dec = (dec_class, node_inputs(info["decode"][dec_class], spec.get("decode") or {}, ("samples", "vae")))
    else:
        log.warning("no tiled decoder: decoding long videos in one piece may run out of memory")
    template = load_template(WORKFLOW)
    image_name = client.upload_image(spec["image"])
    results = {}
    for v in spec["variants"]:
        d = out_root / v["id"]
        ctx_in = node_inputs(ctx_schema, {**(spec.get("context") or {}), **(v.get("context") or {})}, ("model",))
        closed = bool(ctx_in.get("closed_loop", False))
        if not run_batch.is_done(d):
            wf = build(template, spec, v, image_name, cfg["defaults"]["negative"], (ctx_class, ctx_in), dec)
            (d).mkdir(parents=True, exist_ok=True)
            (d / "workflow.json").write_text(json.dumps(wf, indent=2))
            t0 = time.time()
            log.info("queue %s: %d frames, %s %s", v["id"], v["frames"], ctx_class, ctx_in)
            try:
                hist = client.wait(client.queue(wf), timeout=float(cfg["comfy"]["timeout_s"]) * 3)
            except Exception as ex:                       # record and carry on with the other variants
                log.error("variant %s failed: %s", v["id"], ex)
                write_json(d / "job.json", {"id": v["id"], "status": "error", "error": str(ex)[:3000]})
                continue
            save_id, _ = _by_title(wf, "Save Frames")
            files = sorted(client.output_files(hist, save_id), key=lambda f: f["filename"])
            for i, f in enumerate(files):
                client.download(f, d / "frames" / f"{i:05d}.png")
            frames = [read_rgb(d / "frames" / f"{i:05d}.png") for i in range(len(files))]
            write_video(d / "clip.mp4", frames, fps=FPS, crf=14)
            if closed:
                write_video(d / "loop_x3.mp4", frames * 3, fps=FPS, crf=16)
            write_json(d / "job.json", {"id": v["id"], "status": "ok", "frames": len(files), "context": ctx_in,
                                        "context_node": ctx_class, "decode": dec, "elapsed_s": round(time.time() - t0, 1)})
            log.info("ok %s: %d frames in %.0f s", v["id"], len(files), time.time() - t0)
        if run_batch.is_done(d):
            length = ctx_in.get("context_length")
            overlap = ctx_in.get("context_overlap")
            stride = int(length) - int(overlap) if isinstance(length, int) and isinstance(overlap, int) else None
            results[v["id"]] = analyse(d / "frames", closed, stride)
            timeline(d / "frames", out_root / f"{v['id']}_timeline.png")
    (out_root / "analysis.json").write_text(json.dumps(results, indent=2))
    lines = [f"# Joint generation test: {name}", "", f"Context node: `{ctx_class}`", ""]
    for vid, r in results.items():
        lines.append(f"## {vid}: {r['seconds']} s")
        lines.append(f"- largest frame step {r['max_step']} (99th pct {r['p99_step']}) normal steps")
        if "drift_vs_first_2s" in r:
            lines.append(f"- largest drift from the first 2 s: {r['drift_vs_first_2s']}")
        if "loop_seam_step" in r:
            lines.append(f"- loop seam (last -> first frame): {r['loop_seam_step']} normal steps")
        if r.get("steps_at_window_boundaries") is not None:
            lines.append(f"- mean step at window boundaries {r['steps_at_window_boundaries']} vs elsewhere "
                         f"{r['steps_elsewhere']}")
        lines.append(f"- timeline: `{vid}_timeline.png`")
        lines.append("")
    (out_root / "report.md").write_text("\n".join(lines))
    log.info("report: %s", out_root / "report.md")
    return {"results": results}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--config", default="configs/infer_wan22.yaml")
    ap.add_argument("--server", default=None)
    ap.add_argument("--probe", action="store_true", help="only report which context-window nodes the server has")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args)


if __name__ == "__main__":
    main()
