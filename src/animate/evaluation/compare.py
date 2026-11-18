"""Side-by-side videos: the same drawing/prompt/seed rendered by each variant, labeled, in one frame.

    python -m animate.evaluation.compare --batch-dir $ANIMATE_ROOT/outputs/eval_test [--variants base main_r32@1]

Output: <batch>/_compare/<drawing>__p<i>__s<seed>.mp4 — good material for the defense.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from animate.common.images import read_rgb
from animate.common.video import write_video
from animate.infer.pick_sheet import load_jobs


def label(frame: np.ndarray, text: str) -> np.ndarray:
    f = frame.copy()
    cv2.rectangle(f, (0, 0), (min(f.shape[1], 12 + 11 * len(text)), 30), (255, 255, 255), -1)
    cv2.putText(f, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return f


def side_by_side(clips: list[list[np.ndarray]], labels: list[str], gap: int = 8) -> list[np.ndarray]:
    n = min(len(c) for c in clips)
    h = min(c[0].shape[0] for c in clips)
    out = []
    for t in range(n):
        tiles = []
        for c, lab in zip(clips, labels, strict=True):
            f = c[t]
            if f.shape[0] != h:
                f = cv2.resize(f, (int(f.shape[1] * h / f.shape[0]), h), interpolation=cv2.INTER_AREA)
            tiles += [label(f, lab), np.full((h, gap, 3), 255, np.uint8)]
        row = np.concatenate(tiles[:-1], axis=1)
        if row.shape[1] % 2:
            row = np.concatenate([row, np.full((h, 1, 3), 255, np.uint8)], axis=1)
        if row.shape[0] % 2:
            row = np.concatenate([row, np.full((1, row.shape[1], 3), 255, np.uint8)], axis=0)
        out.append(row)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch-dir", type=Path, required=True)
    ap.add_argument("--variants", nargs="*", help="order/subset of variants (default: base first, then all)")
    ap.add_argument("--fps", type=float, default=16)
    args = ap.parse_args(argv)
    groups: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for j in load_jobs(args.batch_dir):
        groups[(j.get("drawing"), j.get("prompt_index"), j.get("seed"))][j.get("variant")] = j
    n = 0
    for (drawing, pi, seed), by_v in sorted(groups.items(), key=lambda kv: str(kv[0])):
        order = args.variants or sorted(by_v, key=lambda v: (v != "base", v))
        order = [v for v in order if v in by_v]
        if len(order) < 2:
            continue
        clips = [[read_rgb(p) for p in sorted((by_v[v]["_dir"] / "frames").glob("*.png"))] for v in order]
        out = args.batch_dir / "_compare" / f"{drawing}__p{pi}__s{seed}.mp4"
        write_video(out, side_by_side(clips, order), fps=args.fps, crf=16)
        n += 1
    print(f"{n} comparison videos in {args.batch_dir / '_compare'}")


if __name__ == "__main__":
    main()
