"""Fit a cleaned drawing onto a white model-sized canvas without distortion."""

from __future__ import annotations

import cv2
import numpy as np


def target_size(img_shape: tuple[int, int], size: tuple[int, int], orientation: str = "auto") -> tuple[int, int]:
    """Return (W, H). `size` is given landscape (e.g. 832x480). 'auto' flips it for portrait drawings."""
    w, h = size
    if orientation == "portrait" or (orientation == "auto" and img_shape[0] > img_shape[1]):
        return min(w, h), max(w, h)
    if orientation not in ("auto", "landscape", "portrait"):
        raise ValueError(f"bad orientation: {orientation}")
    return max(w, h), min(w, h)


def fit_canvas(img: np.ndarray, size: tuple[int, int], orientation: str = "auto",
               fill: float = 1.0) -> np.ndarray:
    """Scale `img` (gray float) to fit inside the target, centred on a `fill`-coloured canvas."""
    W, H = target_size(img.shape[:2], size, orientation)
    if W % 16 or H % 16:
        raise ValueError(f"Wan needs dims divisible by 16, got {W}x{H}")
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    resized = np.clip(cv2.resize(img, (nw, nh), interpolation=interp), 0, 1)
    canvas = np.full((H, W), fill, dtype=np.float32)
    x0, y0 = (W - nw) // 2, (H - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas
