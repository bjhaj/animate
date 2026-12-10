"""Run a job list through a headless ComfyUI. Resumable and shardable.

    python -m animate.infer.run_batch --config configs/infer.yaml --jobs jobs.jsonl --batch zeroshot \
        [--shard 0/4] [--server http://127.0.0.1:8188]

Job (one JSON per line):
    {"id": "...", "image": "/path/drawing.png", "prompt": "motion text", "seed": 1,
     "variant": "base" | "<label>", "lora_name": null | "run/x.safetensors", ...any default override}

Output: outputs/<batch>/<job id>/{frames/00000.png..., clip.mp4, job.json}
job.json has status "ok" once finished; finished jobs are skipped on re-run.
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from pathlib import Path

from animate.common.config import load_config, parse_overrides
from animate.common.images import read_rgb
from animate.common.jsonl import read_jsonl, write_json
from animate.common.video import write_video
from animate.infer.comfy_client import ComfyClient, ComfyError
from animate.infer.workflow import (
    OUTPUT_TITLE,
    SAVE_LATENT_TITLE,
    build_prompt,
    load_template,
    node_by_title,
    set_end_frames,
    set_start_frames,
)

log = logging.getLogger("run_batch")
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_id(s: str) -> str:
    return _SAFE.sub("-", s).strip("-")[:180]


def resolve_job(job: dict, cfg: dict) -> dict:
    """Merge defaults + job, render the prompt text, and fill width/height from the image."""
    p = {**cfg["defaults"], **job}
    p["prompt_text"] = p["prompt_template"].format(trigger=cfg.get("trigger", ""), prompt=p["prompt"]).strip(" ,")
    if "width" not in job or "height" not in job:
        import cv2
        img = cv2.imread(str(p["image"]), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(p["image"])
        p["height"], p["width"] = int(img.shape[0]), int(img.shape[1])
    if p["width"] % 16 or p["height"] % 16:
        raise ValueError(f"{job['id']}: image {p['width']}x{p['height']} not divisible by 16; use a normalized image")
    if (int(p["length"]) - 1) % 4:
        raise ValueError(f"{job['id']}: length must be 4n+1")
    return p


def run_job(client: ComfyClient, template: dict, job: dict, cfg: dict, out_dir: Path,
            timeout: float, batch: str) -> dict:
    t0 = time.time()
    p = resolve_job(job, cfg)
    uploaded = client.upload_image(p["image"])
    end_all = [client.upload_image(f) for f in p["end_images"]] if p.get("end_images") else []
    end = end_all[0] if end_all else (client.upload_image(p["end_image"]) if p.get("end_image") else None)
    # Long takes: more start frames (plain I2V continued from several frames) and/or the previous segment's latent
    # (SVI). Uploads go to ComfyUI's input folder, shared by all jobs on /scratch: give them unique file names.
    more = [client.upload_image(f) for f in (p.get("context_images") or [])[1:]]
    prev = client.upload_image(p["prev_latent"]) if p.get("prev_latent") else None
    jid = safe_id(job["id"])
    # build_prompt ignores keys the workflow layout doesn't use, so pass everything resolved.
    wf = build_prompt(template, {
        **p,
        "image": uploaded,
        "end_image": end,
        "prev_latent": prev,
        "prompt": p["prompt_text"],
        "negative": p["negative"],
        "filename_prefix": f"animate/{safe_id(batch)}/{jid}/frame",
        "latent_prefix": f"animate/{safe_id(batch)}/{jid}/latent",
    })
    if more:
        wf = set_start_frames(wf, [uploaded, *more])
    if len(end_all) > 1:
        wf = set_end_frames(wf, end_all)
    prompt_id = client.queue(wf)
    hist = client.wait(prompt_id, timeout=timeout)
    save_id, _ = node_by_title(wf, OUTPUT_TITLE)
    files = sorted(client.output_files(hist, save_id), key=lambda f: f["filename"])
    if not files:
        raise ComfyError("workflow finished but produced no frames")
    frames_dir = out_dir / "frames"
    for i, f in enumerate(files):
        client.download(f, frames_dir / f"{i:05d}.png")
    frames = [read_rgb(frames_dir / f"{i:05d}.png") for i in range(len(files))]
    write_video(out_dir / "clip.mp4", frames, fps=float(p["fps"]), crf=14)
    if SAVE_LATENT_TITLE in {n.get("_meta", {}).get("title") for n in wf.values()}:
        lat = client.output_files(hist, node_by_title(wf, SAVE_LATENT_TITLE)[0])
        if not lat:
            raise ComfyError("workflow finished but saved no latent")
        # Unique name (batch + job): the next segment uploads it into ComfyUI's input folder, shared by all jobs.
        client.download(lat[0], out_dir / f"{safe_id(batch)}-{jid}.latent")
    record = {**job, "status": "ok", "prompt_id": prompt_id, "n_frames": len(files),
              "resolved": {k: v for k, v in p.items() if k not in ("prompt_template",)},
              "elapsed_s": round(time.time() - t0, 1)}
    write_json(out_dir / "job.json", record)
    return record


def shard(jobs: list[dict], spec: str | None) -> list[dict]:
    if not spec:
        return jobs
    i, n = (int(x) for x in spec.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"bad shard {spec}")
    return jobs[i::n]


def is_done(out_dir: Path) -> bool:
    j = out_dir / "job.json"
    if not j.exists():
        return False
    import json
    return json.loads(j.read_text()).get("status") == "ok"


def run(cfg: dict, jobs: list[dict], batch: str, server: str | None = None, shard_spec: str | None = None,
        retries: int = 1) -> dict:
    out_root = Path(cfg["paths"]["outputs"]) / batch
    template = load_template(cfg["comfy"]["workflow"])
    client = ComfyClient(server or cfg["comfy"]["server"])
    client.wait_ready()
    todo = shard(jobs, shard_spec)
    seen: set[str] = set()
    stats = {"ok": 0, "skipped": 0, "failed": 0}
    for job in todo:
        if "id" not in job:
            raise ValueError(f"job without id: {job}")
        jid = safe_id(job["id"])
        if jid in seen:
            raise ValueError(f"duplicate job id {jid}")
        seen.add(jid)
        out_dir = out_root / jid
        if is_done(out_dir):
            stats["skipped"] += 1
            continue
        for attempt in range(retries + 1):
            try:
                rec = run_job(client, template, job, cfg, out_dir, float(cfg["comfy"]["timeout_s"]), batch)
                stats["ok"] += 1
                log.info("ok %s (%ss)", jid, rec["elapsed_s"])
                break
            except (ComfyError, OSError, ValueError) as e:
                log.error("job %s attempt %d failed: %s", jid, attempt + 1, e)
                if attempt == retries:
                    write_json(out_dir / "job.json", {**job, "status": "error", "error": str(e)[:4000]})
                    stats["failed"] += 1
    log.info("batch %s shard %s: %s", batch, shard_spec or "all", stats)
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/infer.yaml")
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--batch", required=True, help="output folder name under outputs/")
    ap.add_argument("--server")
    ap.add_argument("--shard", help="i/n: run every n-th job starting at i")
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, parse_overrides(args.set))
    stats = run(cfg, read_jsonl(args.jobs), args.batch, args.server, args.shard, args.retries)
    if stats["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
