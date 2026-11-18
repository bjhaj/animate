"""Long shots: chain I2V generations, each starting from the previous segment's last frame.

    python -m animate.infer.chain --config configs/infer_720p.yaml --shot configs/shots/example.yaml

Shot YAML:
    id: dancer_spin
    image: /scratch/.../normalized/720p/gray/dancer.png
    seed: 7
    lora_name: main_r32/best.safetensors     # omit for base model
    lora_strength: 1.0
    segments:
      - prompt: "she rises onto her toes"
      - prompt: "she spins, her skirt flaring out"
        length: 49                           # any job field can be overridden per segment

Output: outputs/shots/<id>/{seg00/, seg01/, ..., frames/, shot.mp4}
Drift accumulates across segments; keep segments few, or re-anchor with a fresh drawing.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import yaml

from animate.common.config import load_config
from animate.common.images import read_rgb, write_rgb
from animate.common.video import write_video
from animate.infer.comfy_client import ComfyClient
from animate.infer.run_batch import is_done, run_job, safe_id
from animate.infer.workflow import load_template

log = logging.getLogger("chain")


def join_segments(segments: list[list[np.ndarray]]) -> list[np.ndarray]:
    """Concatenate, dropping each later segment's first frame (it duplicates the previous last frame)."""
    out: list[np.ndarray] = []
    for i, seg in enumerate(segments):
        out.extend(seg if i == 0 else seg[1:])
    return out


def run_shot(cfg: dict, shot: dict, server: str | None = None) -> Path:
    sid = safe_id(shot["id"])
    root = Path(cfg["paths"]["outputs"]) / "shots" / sid
    client = ComfyClient(server or cfg["comfy"]["server"])
    client.wait_ready()
    template = load_template(cfg["comfy"]["workflow"])
    base = {k: v for k, v in shot.items() if k not in ("id", "segments", "image")}
    image = shot["image"]
    segs: list[list[np.ndarray]] = []
    for i, seg in enumerate(shot["segments"]):
        seg_dir = root / f"seg{i:02d}"
        job = {**base, **seg, "id": f"{sid}_seg{i:02d}", "image": image}
        if not is_done(seg_dir):
            run_job(client, template, job, cfg, seg_dir, float(cfg["comfy"]["timeout_s"]), f"shots/{sid}")
        frames = [read_rgb(p) for p in sorted((seg_dir / "frames").glob("*.png"))]
        segs.append(frames)
        image = str(write_rgb(root / f"seg{i:02d}_last.png", frames[-1]))
        log.info("segment %d: %d frames", i, len(frames))
    joined = join_segments(segs)
    for i, f in enumerate(joined):
        write_rgb(root / "frames" / f"{i:05d}.png", f)
    fps = float(shot.get("fps", cfg["defaults"]["fps"]))
    out = write_video(root / "shot.mp4", joined, fps=fps, crf=14)
    log.info("shot %s: %d frames -> %s", sid, len(joined), out)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/infer_720p.yaml")
    ap.add_argument("--shot", required=True)
    ap.add_argument("--server")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run_shot(load_config(args.config), yaml.safe_load(Path(args.shot).read_text()), args.server)


if __name__ == "__main__":
    main()
