"""CPU metrics (numpy/scipy/skimage). GPU ones (DINOv2, CLIP, RAFT) live in models.py.

Conventions: frames are uint8 RGB; gray is float [0,1] with 0 = ink.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from scipy import ndimage
from scipy.stats import wasserstein_distance
from skimage.morphology import skeletonize


def to_gray(frame: np.ndarray) -> np.ndarray:
    f = frame.astype(np.float32) / 255.0 if frame.dtype == np.uint8 else frame.astype(np.float32)
    if f.ndim == 3:
        f = f[..., 0] * 0.299 + f[..., 1] * 0.587 + f[..., 2] * 0.114
    return f


def ink_mask(gray: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return gray < threshold


def stroke_samples(gray: np.ndarray, threshold: float = 0.5, wash_threshold: float = 0.85,
                   max_samples: int = 20000, rng: np.random.Generator | None = None) -> dict:
    """Line widths (px, measured on the skeleton), ink tone values, and ink density for one image."""
    rng = rng or np.random.default_rng(0)
    mask = ink_mask(gray, threshold)
    density = float(mask.mean())
    if mask.sum() < 10:
        return {"widths": np.zeros(0, np.float32), "tones": np.zeros(0, np.float32), "density": density}
    dist = ndimage.distance_transform_edt(mask)
    skel = skeletonize(mask)
    widths = (2.0 * dist[skel] - 1.0).astype(np.float32)
    tones = gray[gray < wash_threshold].astype(np.float32)
    if len(widths) > max_samples:
        widths = rng.choice(widths, max_samples, replace=False)
    if len(tones) > max_samples:
        tones = rng.choice(tones, max_samples, replace=False)
    return {"widths": widths, "tones": tones, "density": density}


def pool_samples(samples: Sequence[dict]) -> dict:
    return {
        "widths": np.concatenate([s["widths"] for s in samples]) if samples else np.zeros(0),
        "tones": np.concatenate([s["tones"] for s in samples]) if samples else np.zeros(0),
        "density": float(np.mean([s["density"] for s in samples])) if samples else 0.0,
    }


def stroke_distance(sample: dict, ref: dict) -> dict:
    """Distance of one image's stroke statistics from a reference (the corpus). Lower = closer."""
    def w1(a, b):
        return float(wasserstein_distance(a, b)) if len(a) and len(b) else float("nan")
    return {
        "width_w1": w1(sample["widths"], ref["widths"]),
        "tone_w1": w1(sample["tones"], ref["tones"]),
        "density_ratio": sample["density"] / ref["density"] if ref["density"] > 0 else float("nan"),
    }


def colorfulness(frame: np.ndarray) -> float:
    """Hasler & Suesstrunk colorfulness. ~0 for black ink on white; rises if the model adds color."""
    f = frame.astype(np.float32)
    rg = f[..., 0] - f[..., 1]
    yb = 0.5 * (f[..., 0] + f[..., 1]) - f[..., 2]
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def flicker_raw(grays: Sequence[np.ndarray], threshold: float = 0.5) -> float:
    """Mean fraction of ink pixels that change between consecutive frames (motion + boil together)."""
    vals = []
    for a, b in zip(grays[:-1], grays[1:], strict=False):
        ma, mb = ink_mask(a, threshold), ink_mask(b, threshold)
        union = (ma | mb).sum()
        vals.append((ma ^ mb).sum() / union if union else 0.0)
    return float(np.mean(vals)) if vals else 0.0


def pixel_change(grays: Sequence[np.ndarray]) -> float:
    """Cheap motion proxy: mean absolute frame-to-frame difference."""
    if len(grays) < 2:
        return 0.0
    return float(np.mean([np.abs(a - b).mean() for a, b in zip(grays[:-1], grays[1:], strict=False)]))


def drift(scores: Sequence[float]) -> dict:
    """Trend of a per-frame score over the clip. slope is per unit clip length (t in [0, 1]).

    For a similarity score, negative slope = style fading. `delta` = mean of last 20% - first 20%.
    """
    s = np.asarray(scores, dtype=np.float64)
    s = s[np.isfinite(s)]
    if len(s) < 2:
        return {"slope": float("nan"), "delta": float("nan"), "mean": float(s.mean()) if len(s) else float("nan")}
    t = np.linspace(0, 1, len(s))
    slope = float(np.polyfit(t, s, 1)[0])
    k = max(1, len(s) // 5)
    return {"slope": slope, "delta": float(s[-k:].mean() - s[:k].mean()), "mean": float(s.mean())}


def camera_drift(grays: Sequence[np.ndarray], every: int = 1) -> list[tuple[float, float]]:
    """Global (dx, dy) shift of each frame relative to frame 0, by phase correlation (pixels).

    A uniform slide of the whole image (a camera move) shows up here; figure motion mostly doesn't.
    """
    g0 = np.asarray(grays[0], np.float32)
    win = cv2.createHanningWindow(g0.shape[::-1], cv2.CV_32F)
    out = []
    for g in grays[::every]:
        (dx, dy), _ = cv2.phaseCorrelate(g0, np.asarray(g, np.float32), win)
        out.append((float(dx), float(dy)))
    return out


def residual_motion(grays: Sequence[np.ndarray], every: int = 1) -> list[float]:
    """Mean |frame_t - frame_0| left after undoing the global shift: a proxy for figure motion.

    Grays are float [0,1]. Borders exposed by the shift are excluded. Line boil also counts a little.
    """
    g0 = np.asarray(grays[0], np.float32)
    h, w = g0.shape
    out = []
    for g, (dx, dy) in zip(grays[::every], camera_drift(grays, every), strict=True):
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        warped = cv2.warpAffine(np.asarray(g, np.float32), M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        m = int(np.ceil(max(abs(dx), abs(dy)))) + 8
        if 2 * m >= min(h, w):
            out.append(float("nan"))
            continue
        out.append(float(np.abs(warped - g0)[m:h - m, m:w - m].mean()))
    return out
