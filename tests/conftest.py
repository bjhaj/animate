from __future__ import annotations

import cv2
import numpy as np
import pytest


def synthetic_drawing(h: int = 600, w: int = 450, seed: int = 0) -> np.ndarray:
    """Ink-ish line drawing on white: a head circle, body strokes, some gray wash. float [0,1]."""
    rng = np.random.default_rng(seed)
    img = np.ones((h, w), np.float32)
    cx, cy = w // 2, h // 3
    cv2.circle(img, (cx, cy), h // 8, 0.0, 3, cv2.LINE_AA)
    cv2.line(img, (cx, cy + h // 8), (cx, int(h * 0.7)), 0.0, 4, cv2.LINE_AA)
    cv2.line(img, (cx, int(h * 0.45)), (cx - w // 4, int(h * 0.55)), 0.05, 2, cv2.LINE_AA)
    cv2.line(img, (cx, int(h * 0.45)), (cx + w // 4, int(h * 0.38)), 0.05, 2, cv2.LINE_AA)
    cv2.line(img, (cx, int(h * 0.7)), (cx - w // 6, int(h * 0.9)), 0.0, 3, cv2.LINE_AA)
    cv2.line(img, (cx, int(h * 0.7)), (cx + w // 6, int(h * 0.9)), 0.0, 3, cv2.LINE_AA)
    cv2.ellipse(img, (cx + 40, cy + 40), (50, 25), 20, 0, 360, 0.6, -1)  # wash
    img = np.minimum(img, 1 - (rng.random((h, w)) < 2e-5) * 1.0)  # a few specks
    return img


def scanned(drawing: np.ndarray, angle: float = 3.0, seed: int = 0) -> np.ndarray:
    """Simulate a scan: drawing on slightly warm paper with a lighting gradient, rotated on a dark bed."""
    h, w = drawing.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    light = 0.82 + 0.12 * (xx / w) - 0.05 * (yy / h)
    paper = drawing * light
    H, W = int(h * 1.3), int(w * 1.3)
    bed = np.full((H, W), 0.15, np.float32)
    y0, x0 = (H - h) // 2, (W - w) // 2
    bed[y0:y0 + h, x0:x0 + w] = paper
    M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
    out = cv2.warpAffine(bed, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0.15)
    rng = np.random.default_rng(seed)
    return np.clip(out + rng.normal(0, 0.01, out.shape).astype(np.float32), 0, 1)


@pytest.fixture
def drawing() -> np.ndarray:
    return synthetic_drawing()


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMATE_ROOT", str(tmp_path / "root"))
    return tmp_path / "root"
