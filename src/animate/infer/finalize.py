"""Turn a chosen take into a finished piece.

    python -m animate.infer.finalize --src outputs/sweep/<job>/frames --out outputs/finals/dancer.mp4 \
        --on 2 --loop-crossfade 8 --upscale 1920x1080 [--gif]

--on N            "animate on Ns": keep every N-th frame and hold it N frames. Gives the stepped,
                  hand-drawn cadence of traditional animation (on 2s at 24fps = 12 drawings/sec).
--loop-crossfade  blend the last K frames into the first K so the clip loops seamlessly.
--fps             output frame rate (Wan renders at 16fps; 24 with --on 2 looks like classic 2D).
--upscale WxH     Lanczos upscale with letterbox (ink lines stay sharp).
--rife-cmd        optional external interpolator, run on the frame folder before everything else:
                  a command template with {src} and {dst} (e.g. a RIFE ncnn binary).
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from animate.common.video import read_frames, write_video


def on_ns(frames: list[np.ndarray], n: int) -> list[np.ndarray]:
    if n <= 1:
        return list(frames)
    out = []
    for i in range(0, len(frames), n):
        out.extend([frames[i]] * min(n, len(frames) - i))
    return out


def loop_crossfade(frames: list[np.ndarray], k: int) -> list[np.ndarray]:
    """Return len-k frames where the tail fades into the head; playing it on repeat has no jump."""
    if k <= 0:
        return list(frames)
    if 2 * k >= len(frames):
        raise ValueError("crossfade too long for clip")
    body = list(frames[k:-k]) if k else list(frames)
    tail = frames[-k:]
    head = frames[:k]
    blend = []
    for i in range(k):
        a = (i + 1) / (k + 1)
        blend.append(((1 - a) * tail[i].astype(np.float32) + a * head[i].astype(np.float32)).astype(np.uint8))
    return body + blend


def upscale(frames: list[np.ndarray], w: int, h: int) -> list[np.ndarray]:
    out = []
    for f in frames:
        fh, fw = f.shape[:2]
        s = min(w / fw, h / fh)
        nw, nh = int(round(fw * s)), int(round(fh * s))
        r = cv2.resize(f, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
        canvas = np.full((h, w, 3), 255, np.uint8)
        y0, x0 = (h - nh) // 2, (w - nw) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = np.clip(r, 0, 255)
        out.append(canvas)
    return out


def write_gif(path: Path, frames: list[np.ndarray], fps: float, width: int = 640) -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = write_video(Path(td) / "tmp.mp4", frames, fps=fps, crf=10)
        vf = f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-vf", vf, str(path)], check=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="frame folder or video")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--on", type=int, default=1)
    ap.add_argument("--loop-crossfade", type=int, default=0)
    ap.add_argument("--fps", type=float, default=16.0)
    ap.add_argument("--upscale")
    ap.add_argument("--rife-cmd")
    ap.add_argument("--trim", help="start:end frame range, e.g. 4:77")
    ap.add_argument("--gif", action="store_true")
    args = ap.parse_args(argv)

    src = args.src
    td = None
    if args.rife_cmd:
        td = tempfile.TemporaryDirectory()
        cmd = args.rife_cmd.format(src=shlex.quote(str(src)), dst=shlex.quote(td.name))
        subprocess.run(cmd, shell=True, check=True)
        src = td.name
    frames = read_frames(src)
    if args.trim:
        a, b = args.trim.split(":")
        frames = frames[int(a or 0): int(b) if b else None]
    frames = on_ns(frames, args.on)
    frames = loop_crossfade(frames, args.loop_crossfade)
    if args.upscale:
        w, h = (int(x) for x in args.upscale.lower().split("x"))
        frames = upscale(frames, w, h)
    write_video(args.out, frames, fps=args.fps, crf=12)
    if args.gif:
        write_gif(args.out.with_suffix(".gif"), frames, args.fps)
    print(f"{len(frames)} frames @ {args.fps}fps -> {args.out}")
    if td:
        td.cleanup()


if __name__ == "__main__":
    main()
