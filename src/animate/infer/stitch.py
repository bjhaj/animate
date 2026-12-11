"""Stitch single clips into one take from a join plan (made by hand in the join editor, ~/applied_project/longtake/joiner).

    python -m animate.infer.stitch --plan ~/Downloads/join_plan.json --sources sources.json --out take.mp4 [--morph]

Plan (JSON): {"order": [clip, ...], "clips": {clip: {"in": i, "out": j}}, "dissolve": d}. Each clip is used from its
"in" to its "out" frame; at every join the last d frames of the outgoing clip are blended with the d frames before
the incoming clip's "in" (the editor previews exactly this). "inbetween": n inserts n NEW frames between the two
(always motion-interpolated): a join that jumps ~3 normal frame steps becomes 3 ordinary steps. Sources (JSON):
{clip: path to its mp4}.
--morph: the blend follows the motion (optical flow between the two frames, warped toward each other) instead of a
plain cross-fade, so lines travel to their new positions rather than fading through a double exposure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from animate.common.video import read_frames, write_video


def sequence(plan: dict) -> list[tuple]:
    """("f", clip, i), ("b", clip_a, i, clip_b, j, alpha) (blend over existing frames) or ("m", ...) (an inserted
    in-between) entries, in playing order."""
    seq: list[tuple] = []
    d = int(plan.get("dissolve", 0))
    nb = int(plan.get("inbetween", 0))
    for k, name in enumerate(plan["order"]):
        c = plan["clips"][name]
        if k > 0 and d > 0:
            prev = plan["order"][k - 1]
            pe = plan["clips"][prev]["out"]
            for q in range(d):
                at = len(seq) - d + q
                if at >= 0:
                    seq[at] = ("b", prev, pe - d + 1 + q, name, c["in"] - d + q, (q + 1) / (d + 1))
        if k > 0 and nb > 0:              # new frames between the outgoing clip's "out" and this clip's "in"
            prev = plan["order"][k - 1]
            seq += [("m", prev, plan["clips"][prev]["out"], name, c["in"], q / (nb + 1)) for q in range(1, nb + 1)]
        seq += [("f", name, i) for i in range(c["in"], c["out"] + 1)]
    return seq


def morph(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """In-between of frames a and b at time t (0 = a, 1 = b), following the optical flow between them."""
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (a, b))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f_ab = dis.calc(ga, gb, None)          # a(x) ~ b(x + f_ab(x))
    f_ba = dis.calc(gb, ga, None)
    h, w = ga.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    t = float(t)                           # a numpy float would make float64 maps, which remap rejects
    f32 = np.float32
    wa = cv2.remap(a, (gx + t * f_ba[..., 0]).astype(f32), (gy + t * f_ba[..., 1]).astype(f32), cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REPLICATE)
    wb = cv2.remap(b, (gx + (1 - t) * f_ab[..., 0]).astype(f32), (gy + (1 - t) * f_ab[..., 1]).astype(f32),
                   cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.clip((1 - t) * wa.astype(np.float32) + t * wb.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)


def render(plan: dict, sources: dict, use_morph: bool = False) -> list[np.ndarray]:
    clips = {n: read_frames(sources[n]) for n in plan["order"]}

    def frame(name: str, i: int) -> np.ndarray:
        c = clips[name]
        return c[max(0, min(len(c) - 1, i))]

    out = []
    for e in sequence(plan):
        if e[0] == "f":
            out.append(frame(e[1], e[2]))
            continue
        a, b, t = frame(e[1], e[2]), frame(e[3], e[4]), e[5]
        out.append(morph(a, b, t) if (use_morph or e[0] == "m") else
                   np.clip((1 - t) * a.astype(np.float32) + t * b.astype(np.float32) + 0.5, 0, 255).astype(np.uint8))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--morph", action="store_true")
    ap.add_argument("--fps", type=float, default=16.0)
    args = ap.parse_args(argv)
    plan = json.loads(Path(args.plan).read_text())
    sources = json.loads(Path(args.sources).read_text())
    frames = render(plan, sources, args.morph)
    write_video(args.out, frames, fps=args.fps, crf=14)
    print(f"{args.out}: {len(frames)} frames = {len(frames) / args.fps:.1f} s")


if __name__ == "__main__":
    main()
