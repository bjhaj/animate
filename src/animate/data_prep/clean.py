"""Scan cleanup: find the paper, deskew/crop to it, flatten lighting, level ink, despeckle, crop to content.

All functions take/return float32 gray in [0, 1] (0 = ink, 1 = paper).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class CleanParams:
    deskew: bool = True
    max_deskew_deg: float = 8.0
    paper_inset_frac: float = 0.01        # shave paper edge shadow after deskew
    background_kernel_frac: float = 0.04  # size of the max-filter that removes ink to estimate paper
    paper_percentile: float = 90.0        # this percentile of the flattened image becomes pure white
    ink_percentile: float = 0.5           # this percentile becomes pure black
    paper_clip: float = 0.93              # values above this (after levels) snap to white
    gamma: float = 1.0
    min_speck_area_frac: float = 5e-6     # ink blobs smaller than this fraction of the image are removed
    crop_margin_frac: float = 0.06
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict | None) -> CleanParams:
        d = dict(d or {})
        known = {k: d.pop(k) for k in list(d) if k in cls.__dataclass_fields__ and k != "extra"}
        return cls(**known, extra=d)


@dataclass
class CleanResult:
    gray: np.ndarray
    binary: np.ndarray
    info: dict


def _order_corners(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
                    dtype=np.float32)  # tl, tr, br, bl


def find_paper(img: np.ndarray) -> np.ndarray | None:
    """Return the 4 corners (tl,tr,br,bl, full-res coords) of a paper sheet on a darker scanner bed.

    Returns None for full-bleed scans/exports where the paper fills the frame.
    """
    h, w = img.shape
    scale = min(1.0, 800.0 / max(h, w))
    small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    u8 = cv2.GaussianBlur((small * 255).astype(np.uint8), (0, 0), 3)
    _, mask = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Close ink holes inside the paper so the sheet is one blob.
    k = max(3, int(0.03 * max(small.shape)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    area_frac = cv2.contourArea(c) / float(mask.size)
    if not (0.25 < area_frac < 0.97):
        return None
    # Bed must be clearly darker than the paper, otherwise Otsu just split ink from paper.
    inside = cv2.drawContours(np.zeros_like(mask), [c], -1, 255, -1) > 0
    if small[~inside].size == 0 or np.median(small[inside]) - np.median(small[~inside]) < 0.2:
        return None
    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect) / scale
    return _order_corners(box)


def deskew_to_paper(img: np.ndarray, corners: np.ndarray, p: CleanParams) -> tuple[np.ndarray, float]:
    tl, tr, br, bl = corners
    angle = float(np.degrees(np.arctan2(tr[1] - tl[1], tr[0] - tl[0])))
    W = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    H = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    if abs(angle) <= p.max_deskew_deg:
        dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(corners, dst)
        out = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC, borderValue=1.0)
    else:  # implausible skew: just crop the axis-aligned bounds, don't rotate the art
        x0, y0 = np.clip(corners.min(axis=0), 0, None).astype(int)
        x1, y1 = corners.max(axis=0).astype(int)
        out = img[y0:y1, x0:x1]
        angle = 0.0
    inset = int(p.paper_inset_frac * max(out.shape))
    if inset > 0 and min(out.shape) > 4 * inset:
        out = out[inset:-inset, inset:-inset]
    return np.clip(out, 0, 1), angle


def flatten_paper(img: np.ndarray, kernel_frac: float) -> np.ndarray:
    """Divide out uneven lighting / paper tone. A max-filter erases dark ink, leaving the paper."""
    h, w = img.shape
    scale = min(1.0, 1024.0 / max(h, w))
    small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    k = max(3, int(kernel_frac * max(small.shape)) | 1)
    bg = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 2.0)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(img / np.maximum(bg, 1e-3), 0.0, 1.0)


def level(img: np.ndarray, p: CleanParams) -> np.ndarray:
    white = float(np.percentile(img, p.paper_percentile))
    black = float(np.percentile(img, p.ink_percentile))
    if white - black < 1e-3:
        return np.ones_like(img)
    out = np.clip((img - black) / (white - black), 0.0, 1.0)
    out = np.clip(out / p.paper_clip, 0.0, 1.0)
    if p.gamma != 1.0:
        out = out ** p.gamma
    return out.astype(np.float32)


def binarize(img: np.ndarray) -> np.ndarray:
    u8 = (img * 255).astype(np.uint8)
    _, b = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (b > 0).astype(np.float32)


def despeckle(gray: np.ndarray, binary: np.ndarray, min_area: int) -> tuple[np.ndarray, np.ndarray, int]:
    ink = (binary < 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    small = np.where(stats[1:, cv2.CC_STAT_AREA] < min_area)[0] + 1
    if len(small):
        kill = np.isin(labels, small)
        gray = gray.copy()
        binary = binary.copy()
        # Grow the kill mask slightly so the speck's antialiased halo goes too.
        kill = cv2.dilate(kill.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        gray[kill] = 1.0
        binary[kill] = 1.0
    return gray, binary, int(len(small))


def content_bbox(binary: np.ndarray, margin_frac: float) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(binary < 0.5)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    m = int(margin_frac * max(x1 - x0, y1 - y0))
    h, w = binary.shape
    return max(0, x0 - m), max(0, y0 - m), min(w, x1 + m), min(h, y1 + m)


def clean_scan(img: np.ndarray, p: CleanParams | None = None) -> CleanResult:
    p = p or CleanParams()
    info: dict = {"input_size": [int(img.shape[1]), int(img.shape[0])]}
    if p.deskew:
        corners = find_paper(img)
        if corners is not None:
            img, angle = deskew_to_paper(img, corners, p)
            info["paper_found"] = True
            info["deskew_deg"] = round(angle, 3)
        else:
            info["paper_found"] = False
    gray = level(flatten_paper(img, p.background_kernel_frac), p)
    binary = binarize(gray)
    min_area = max(1, int(p.min_speck_area_frac * gray.size))
    gray, binary, n_specks = despeckle(gray, binary, min_area)
    info["specks_removed"] = n_specks
    box = content_bbox(binary, p.crop_margin_frac)
    if box is not None:
        x0, y0, x1, y1 = box
        gray, binary = gray[y0:y1, x0:x1], binary[y0:y1, x0:x1]
        info["crop"] = [int(x0), int(y0), int(x1), int(y1)]
    else:
        info["warning"] = "no ink found"
    info["output_size"] = [int(gray.shape[1]), int(gray.shape[0])]
    info["ink_fraction"] = round(float((binary < 0.5).mean()), 5)
    return CleanResult(gray=gray, binary=binary, info=info)
