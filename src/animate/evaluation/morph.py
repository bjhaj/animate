"""Morph measure: how much of each frame-to-frame change is NOT explained by motion.

In real motion, frame t+1 is (roughly) frame t moved: warp t along the optical flow and it lands on t+1, so little
is left over. In a morph, marks fade out and in, dissolve, or change shape in place: no motion explains that, and
the residual after warping stays high. This is what our step-size scores miss (a slow dissolve has small steps).

Per step t -> t+1, on small greyscale frames:
    flow   = DIS optical flow from t+1 to t
    pred   = frame t warped by the flow (backward warp)
    morph  = mean |frame t+1 - pred| over ink pixels (ink in either frame); paper is ignored
    face   = the same inside a tracked head box (top of the figure's ink bounding box)
Normalized by the median morph of steps between real clip frames of the same video (1.0 = as much unexplained
change as the artist's real clips, which include their own line boil).

    python -m animate.evaluation.morph VIDEO.mp4 [--crop-top N]   (prints per-step values and a summary)

Checked against the artist's blind pairwise ratings of 57 VACE joins (Dec 15, morph_rating/, 32 decided pairs,
repeats left out; adhoc_tools/score_measures_vs_ratings.py). Share of decided pairs where the measure picks the join
the artist judged worse:
    blurred flow residual, p90 over the join / real median   72%  (p = 0.01)   `residuals`
    head speed, mean over the join / real median             72%  (p = 0.01)   `head_speeds`
    VACE join score (max step + ink + face detail)           45%  (chance)     what the joins were picked by
    DINOv2 face identity vs the real ends                    66%  (p = 0.06)
12 measures were tested on one small set, so treat 72% as optimistic; head speed was added after reading the
artist's notes ("snapping from one position to another"). The eye never reversed itself on repeated pairs.
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

SIZE = (240, 416)            # analysis size (w, h) for 480x832 portrait video


def load_gray(path: str, crop_top: int = 0, size: tuple[int, int] = SIZE) -> list[np.ndarray]:
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if crop_top:
            g = g[crop_top:]
        out.append(cv2.resize(g, size, interpolation=cv2.INTER_AREA))
    return out


def ink_mask(g: np.ndarray, depth: float = 30.0) -> np.ndarray:
    """Pixels at least `depth` grey levels darker than the local paper (max-filter + blur estimate)."""
    paper = cv2.GaussianBlur(cv2.dilate(g, np.ones((9, 9), np.uint8)), (0, 0), 3).astype(np.float32)
    return (paper - g.astype(np.float32)) > depth


def head_box(mask: np.ndarray, frac: float = 0.25) -> tuple[int, int, int, int] | None:
    """(y0, y1, x0, x1): the top `frac` of the figure's ink bounding box (the floor shadow excluded)."""
    h, w = mask.shape
    m = mask.copy()
    e = max(4, int(0.04 * min(h, w)))                 # ignore the sheet's edges (vignette, page marks)
    m[:e], m[:, :e], m[:, w - e:] = False, False, False
    body = m[: int(h * 0.82)]                         # the floor shadow excluded
    rows = np.nonzero(body.sum(axis=1) > max(3, int(0.04 * w)))[0]   # a real row of ink, not a stray mark
    if len(rows) < 10:
        return None
    y0, y1 = int(rows[0]), int(rows[-1])
    band = m[y0:y0 + max(8, int((y1 - y0) * frac))]
    cols = np.nonzero(band.sum(axis=0) > 1)[0]
    if len(cols) < 5:
        return None
    return y0, y0 + band.shape[0], int(cols[0]), int(cols[-1]) + 1


def residuals(frames: list[np.ndarray], sigma: float = 2.0) -> np.ndarray:
    """Per step t -> t+1: mean |t+1 - warp(t)| on ink after a Gaussian blur (blur ignores sub-pixel line boil)."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    h, w = frames[0].shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    blurred = [cv2.GaussianBlur(f, (0, 0), sigma) for f in frames]
    masks = [ink_mask(f) for f in frames]
    out = []
    for t in range(len(frames) - 1):
        a, b = blurred[t], blurred[t + 1]
        flow = dis.calc(b, a, None)
        pred = cv2.remap(a, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        m = masks[t] | masks[t + 1]
        out.append(float(np.abs(b.astype(np.float32) - pred.astype(np.float32))[m].mean()) if m.any() else 0.0)
    return np.array(out)


def head_speeds(frames: list[np.ndarray], frac: float = 0.3) -> np.ndarray:
    """Per step: how far the head box's centre moves, in analysis pixels (NaN where the head isn't found)."""
    c = []
    for f in frames:
        b = head_box(ink_mask(f), frac)
        c.append(((b[2] + b[3]) / 2, (b[0] + b[1]) / 2) if b else (np.nan, np.nan))
    return np.hypot(*np.diff(np.array(c), axis=0).T)


def step_measures(frames: list[np.ndarray]) -> list[dict]:
    """Per step t -> t+1: morph (unexplained change on ink), face (same in the head box), motion (flow on ink)."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    h, w = frames[0].shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    masks = [ink_mask(f) for f in frames]
    out = []
    for t in range(len(frames) - 1):
        a, b = frames[t], frames[t + 1]
        flow = dis.calc(b, a, None)                                  # for each pixel of b: where it was in a
        pred = cv2.remap(a, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        res = np.abs(b.astype(np.float32) - pred.astype(np.float32))
        m = masks[t] | masks[t + 1]
        rec = {"morph": float(res[m].mean()) if m.any() else 0.0,
               "motion": float(np.hypot(flow[..., 0], flow[..., 1])[m].mean()) if m.any() else 0.0}
        box = head_box(masks[t + 1])
        if box:
            y0, y1, x0, x1 = box
            hm = m[y0:y1, x0:x1]
            rec["face"] = float(res[y0:y1, x0:x1][hm].mean()) if hm.any() else None
        else:
            rec["face"] = None
        out.append(rec)
    return out


def normalize(steps: list[dict], real_idx: list[int]) -> list[dict]:
    """Divide morph and face by their medians over the real-frame steps (1.0 = like the real clips)."""
    base_m = float(np.median([steps[i]["morph"] for i in real_idx]))
    faces = [steps[i]["face"] for i in real_idx if steps[i]["face"] is not None]
    base_f = float(np.median(faces)) if faces else None
    out = []
    for s in steps:
        r = {"morph": s["morph"] / max(base_m, 1e-6), "motion": s["motion"]}
        r["face"] = s["face"] / max(base_f, 1e-6) if (s["face"] is not None and base_f) else None
        out.append(r)
    return out


def span_summary(norm: list[dict], idx: list[int]) -> dict:
    m = np.array([norm[i]["morph"] for i in idx])
    f = np.array([norm[i]["face"] for i in idx if norm[i]["face"] is not None])
    return {"morph_mean": round(float(m.mean()), 2), "morph_p90": round(float(np.percentile(m, 90)), 2),
            "morph_max": round(float(m.max()), 2),
            "face_mean": round(float(f.mean()), 2) if len(f) else None,
            "face_p90": round(float(np.percentile(f, 90)), 2) if len(f) else None}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--crop-top", type=int, default=0, help="rows to drop (e.g. a burned-in label band)")
    args = ap.parse_args(argv)
    steps = step_measures(load_gray(args.video, args.crop_top))
    norm = normalize(steps, list(range(len(steps))))
    print(json.dumps({"steps": len(steps), "summary": span_summary(norm, list(range(len(norm))))}, indent=2))


if __name__ == "__main__":
    main()
