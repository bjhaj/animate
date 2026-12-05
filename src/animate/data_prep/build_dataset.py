"""Build a musubi-tuner dataset (videos + captions + dataset TOML) for one training run.

    python -m animate.data_prep.build_dataset --config configs/train_main.yaml [--force]

Outputs under runs/<run_id>/dataset/:
    videos/<id>_c<k>.mp4 + .txt    warped clips (the main training signal)
    stills/<id>.png + .txt         only if data.include_stills
    dataset.toml                   musubi-tuner dataset config
    clips.jsonl                    what was generated, with motion parameters
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
from pathlib import Path

import numpy as np

from animate.common.config import load_config, parse_overrides
from animate.common.images import read_gray, write_gray
from animate.common.jsonl import read_jsonl, write_jsonl
from animate.common.video import write_video
from animate.data_prep.warp_clips import DEFAULT_WEIGHTS, check_frames, make_clip, sample_motions

log = logging.getLogger("build_dataset")


def make_caption(template: str, **fields: str) -> str:
    text = template.format(**{k: (v or "").strip() for k, v in fields.items()})
    text = re.sub(r"\s*,(\s*,)+", ",", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" ,")


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"can't write {type(v)} to TOML")


def dataset_toml(general: dict, datasets: list[dict]) -> str:
    lines = ["[general]"] + [f"{k} = {_toml_value(v)}" for k, v in general.items()]
    for d in datasets:
        lines += ["", "[[datasets]]"] + [f"{k} = {_toml_value(v)}" for k, v in d.items()]
    return "\n".join(lines) + "\n"


def run_dir(cfg: dict) -> Path:
    return Path(cfg["paths"]["runs"]) / cfg["run_id"]


def build(cfg: dict, force: bool = False) -> Path:
    d = cfg["data"]
    out = run_dir(cfg) / "dataset"
    toml_path = out / "dataset.toml"
    if toml_path.exists() and not force:
        log.info("dataset exists: %s (use --force to rebuild)", toml_path)
        return toml_path
    if out.exists():
        shutil.rmtree(out)
    frames, fps = int(d.get("frames", 33)), float(d.get("fps", 16))
    check_frames(frames)
    weights = {**DEFAULT_WEIGHTS, **(d.get("motions") or {})}
    rng = np.random.default_rng(d.get("seed", 0))
    boil = float(d.get("boil_all", 0.0))
    boil_rng = np.random.default_rng(int(d.get("seed", 0)) + 1_000_003)  # separate stream: same motions as no-boil
    # drawings: false = no warp clips from the artist's drawings (e.g. an adapter trained only on extra_datasets).
    use_drawings = bool(d.get("drawings", True))
    rows = [r for r in read_jsonl(d["manifest"])
            if r.get("split") in d.get("splits", ["train"]) and not r.get("exclude")] if use_drawings else []
    if d.get("limit"):
        rows = rows[: int(d["limit"])]
    if use_drawings and not rows:
        raise SystemExit("no drawings selected; did you run prep (manifest + split)?")
    template = d.get("caption_template", "{trigger}, black ink drawing, {caption}, {motion}")
    vids, stills = out / "videos", out / "stills"
    records = []
    for r in rows:
        img = read_gray(r["normalized"][d.get("size", "480p")][d.get("variant", "gray")])
        if d.get("include_stills", False):
            write_gray(stills / f"{r['id']}.png", img)
            (stills / f"{r['id']}.txt").write_text(
                make_caption(template, trigger=d.get("trigger") or cfg["trigger"], caption=r.get("caption", ""), motion=""))
        for k, motion in enumerate(sample_motions(int(d.get("clips_per_drawing", 4)), weights, rng)):
            clip = make_clip(img, frames, motion, rng, float(d.get("strength", 1.0)), boil=boil, boil_rng=boil_rng)
            name = f"{r['id']}_c{k}"
            write_video(vids / f"{name}.mp4", clip.frames, fps=fps)
            cap = make_caption(template, trigger=d.get("trigger") or cfg["trigger"], caption=r.get("caption", ""),
                               motion=clip.description)
            (vids / f"{name}.txt").write_text(cap)
            records.append({"clip": name, "drawing": r["id"], "motion": motion,
                            "caption": cap, "params": clip.params})
        log.info("built %s", r["id"])
    write_jsonl(out / "clips.jsonl", records)

    cache = run_dir(cfg) / "cache"
    general = {
        "resolution": list(cfg["data"].get("resolution", [832, 480])),
        "caption_extension": ".txt",
        "batch_size": int(d.get("batch_size", 1)),
        "enable_bucket": True,
        "bucket_no_upscale": False,
    }
    datasets = [{
        "video_directory": str(vids),
        "cache_directory": str(cache / "videos"),
        "target_frames": [frames],
        "frame_extraction": "head",
        "num_repeats": int(d.get("video_repeats", 1)),
    }] if use_drawings else []
    if use_drawings and d.get("include_stills", False):
        datasets.append({"image_directory": str(stills), "cache_directory": str(cache / "stills"),
                         "num_repeats": int(d.get("stills_repeats", 1))})
    # Optional third-party line-art clips (MixamoLine240, etc.), already prepared as video dirs
    # with .txt captions and NO trigger token. Passed through verbatim to the TOML.
    for i, extra in enumerate(d.get("extra_datasets") or []):
        extra = dict(extra)
        if not Path(extra["video_directory"]).is_dir():
            raise SystemExit(f"extra dataset not found: {extra['video_directory']}")
        extra.setdefault("cache_directory", str(cache / f"extra{i}"))
        extra.setdefault("target_frames", [frames])
        extra.setdefault("frame_extraction", "head")
        datasets.append(extra)
        log.info("extra dataset %s: %d clips x %s repeats", extra["video_directory"],
                 len(list(Path(extra["video_directory"]).glob("*.mp4"))), extra.get("num_repeats", 1))
    if not datasets:
        raise SystemExit("no training data: drawings are off and there are no extra_datasets")
    toml_path.parent.mkdir(parents=True, exist_ok=True)
    toml_path.write_text(dataset_toml(general, datasets))
    log.info("%d clips from %d drawings -> %s", len(records), len(rows), toml_path)
    return toml_path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    build(load_config(args.config, parse_overrides(args.set)), args.force)


if __name__ == "__main__":
    main()
