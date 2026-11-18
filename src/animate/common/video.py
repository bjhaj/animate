"""Video I/O through the ffmpeg binary (available via conda on Sol, Homebrew locally)."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from animate.common.images import IMAGE_EXTS, read_rgb, to_u8


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found on PATH")
    return exe


def write_video(path: str | Path, frames: Sequence[np.ndarray], fps: float = 16.0, crf: int = 12) -> Path:
    """Encode frames (HxW gray or HxWx3 RGB, float [0,1] or uint8) to H.264 MP4.

    Low CRF by default: ink edges suffer badly from compression, and these files feed training.
    """
    if len(frames) == 0:
        raise ValueError("no frames")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    first = to_u8(frames[0])
    h, w = first.shape[:2]
    if h % 2 or w % 2:
        raise ValueError(f"H.264 needs even dimensions, got {w}x{h}")
    cmd = [
        _ffmpeg(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for f in frames:
            f = to_u8(f)
            if f.ndim == 2:
                f = np.repeat(f[..., None], 3, axis=2)
            if f.shape[:2] != (h, w):
                raise ValueError("all frames must have the same size")
            proc.stdin.write(np.ascontiguousarray(f).tobytes())
    finally:
        proc.stdin.close()
        ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}) writing {path}")
    return path


def probe(path: str | Path) -> dict:
    exe = shutil.which("ffprobe")
    if not exe:
        raise RuntimeError("ffprobe not found on PATH")
    out = subprocess.run(
        [exe, "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    s = json.loads(out)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return {"width": int(s["width"]), "height": int(s["height"]),
            "fps": float(num) / float(den), "frames": int(s["nb_read_frames"])}


def read_video(path: str | Path) -> list[np.ndarray]:
    """Decode a video to a list of uint8 RGB frames."""
    info = probe(path)
    w, h = info["width"], info["height"]
    raw = subprocess.run(
        [_ffmpeg(), "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True, capture_output=True,
    ).stdout
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w, 3)
    return list(arr)


def read_frames(src: str | Path) -> list[np.ndarray]:
    """Read a clip as uint8 RGB frames from either a directory of images or a video file."""
    src = Path(src)
    if src.is_dir():
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not files:
            raise FileNotFoundError(f"no frames in {src}")
        return [read_rgb(p) for p in files]
    return read_video(src)
