"""Synthetic training clips from a single drawing.

Why: for image-to-video, a 1-frame "clip" is just the conditioning image again, so stills carry
almost no training signal. Short clips with gentle, plausible motion teach the LoRA to keep *this
artist's line* while things move, without inventing motion the artist never drew.

Every frame is resampled once, directly from the original (never frame-to-frame), so ink stays
crisp. Frame 0 is the original drawing exactly, matching how I2V conditions on the first frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MOTIONS = ("pan", "rotate", "zoom", "sway", "breathe", "boil", "combo")
DEFAULT_WEIGHTS = {"pan": 1, "rotate": 1, "zoom": 1, "sway": 1, "breathe": 2, "boil": 0, "combo": 1}


@dataclass
class Clip:
    frames: list[np.ndarray]
    motion: str
    description: str
    params: dict


def check_frames(n: int) -> None:
    if n < 5 or (n - 1) % 4:
        raise ValueError(f"Wan needs 4n+1 frames (5, 9, ..., 33, 81); got {n}")


def _ease(t: np.ndarray) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(np.pi * t)


def _noise_field(shape: tuple[int, int], cells: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth random field in [-1, 1] with roughly `cells` bumps across the short side."""
    h, w = shape
    gh = max(2, int(round(cells * h / min(h, w))))
    gw = max(2, int(round(cells * w / min(h, w))))
    grid = rng.standard_normal((gh, gw)).astype(np.float32)
    f = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    m = np.abs(f).max()
    return f / m if m > 0 else f


def _affine(center: tuple[float, float], angle: float, scale: float, dx: float, dy: float) -> np.ndarray:
    M = cv2.getRotationMatrix2D(center, angle, scale)
    M[:, 2] += (dx, dy)
    return M


def _render(img: np.ndarray, M: np.ndarray | None, disp: tuple[np.ndarray, np.ndarray] | None,
            grid: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    X, Y = grid
    if M is None:
        mx, my = X.copy(), Y.copy()
    else:
        Mi = cv2.invertAffineTransform(M)
        mx = Mi[0, 0] * X + Mi[0, 1] * Y + Mi[0, 2]
        my = Mi[1, 0] * X + Mi[1, 1] * Y + Mi[1, 2]
    if disp is not None:
        mx = mx + disp[0]
        my = my + disp[1]
    out = cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
    return np.clip(out, 0.0, 1.0)


def _boil_fields(shape: tuple[int, int], n_frames: int, amp: float, hold: int,
                 rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray] | None]:
    """Per-frame line-boil displacement: a fresh small noise field every `hold` frames ("on twos/threes").
    The first hold group stays untouched so frame 0 is the exact drawing."""
    h, w = shape
    out: list[tuple[np.ndarray, np.ndarray] | None] = []
    field = None
    for i in range(n_frames):
        if i // hold == 0:
            out.append(None)
            continue
        if i % hold == 0 or field is None:
            cells = int(rng.integers(12, 20))
            field = (amp * _noise_field((h, w), cells, rng), amp * _noise_field((h, w), cells, rng))
        out.append(field)
    return out


def make_clip(img: np.ndarray, n_frames: int, motion: str, rng: np.random.Generator,
              strength: float = 1.0, boil: float = 0.0, boil_rng: np.random.Generator | None = None) -> Clip:
    """Generate one clip. `img` is float gray [0,1] on a white canvas. `strength` scales amplitudes.

    `boil` > 0 adds line boil on top of the clip's motion (amplitude ~ boil x 0.6-1.2 px). It draws from
    `boil_rng` when given, so the underlying motions stay identical to a run without boil."""
    check_frames(n_frames)
    if motion not in MOTIONS:
        raise ValueError(f"unknown motion {motion}; choose from {MOTIONS}")
    h, w = img.shape
    short = min(h, w)
    t = np.linspace(0.0, 1.0, n_frames)
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    center = (w / 2.0, h / 2.0)
    s = strength
    p: dict = {}

    def sign() -> int:
        return int(rng.choice([-1, 1]))

    Ms: list[np.ndarray | None] = [None] * n_frames
    disps: list[tuple[np.ndarray, np.ndarray] | None] = [None] * n_frames

    def add_affine(kind: str) -> str:
        e = _ease(t)
        if kind == "pan":
            ang = rng.uniform(0, 2 * np.pi)
            amp = rng.uniform(0.02, 0.05) * short * s
            p.update(pan_px=round(amp, 1), pan_dir_deg=round(np.degrees(ang), 1))
            for i in range(n_frames):
                Ms[i] = _affine(center, 0, 1, amp * e[i] * np.cos(ang), amp * e[i] * np.sin(ang))
            horiz = "right" if np.cos(ang) > 0 else "left"
            return f"the view drifts slowly to the {horiz}"
        if kind == "rotate":
            deg = sign() * rng.uniform(1.0, 3.0) * s
            p.update(rotate_deg=round(deg, 2))
            for i in range(n_frames):
                Ms[i] = _affine(center, deg * e[i], 1, 0, 0)
            return "the drawing turns slightly " + ("counterclockwise" if deg > 0 else "clockwise")
        if kind == "zoom":
            z = sign() * rng.uniform(0.03, 0.07) * s
            p.update(zoom=round(z, 3))
            for i in range(n_frames):
                Ms[i] = _affine(center, 0, 1 + z * e[i], 0, 0)
            return "slow push in" if z > 0 else "slow pull out"
        if kind == "sway":
            deg = rng.uniform(1.0, 2.5) * s
            freq = rng.uniform(0.5, 1.25)
            pivot = (w / 2.0, h * 0.92)
            p.update(sway_deg=round(deg, 2), sway_freq=round(freq, 2))
            for i in range(n_frames):
                Ms[i] = _affine(pivot, deg * np.sin(2 * np.pi * freq * t[i]), 1, 0, 0)
            return "the figure sways gently"
        raise AssertionError(kind)

    def add_breathe() -> str:
        amp = rng.uniform(0.004, 0.010) * short * s
        fx, fy = _noise_field((h, w), int(rng.integers(3, 6)), rng), _noise_field((h, w), int(rng.integers(3, 6)), rng)
        f1, f2 = rng.uniform(0.5, 1.5), rng.uniform(0.5, 1.5)
        p.update(breathe_px=round(amp, 2))
        for i in range(n_frames):
            disps[i] = (amp * fx * np.sin(2 * np.pi * f1 * t[i]), amp * fy * np.sin(2 * np.pi * f2 * t[i]))
        return "subtle breathing motion"

    if motion in ("pan", "rotate", "zoom", "sway"):
        desc = add_affine(motion)
    elif motion == "breathe":
        desc = add_breathe()
    elif motion == "boil":
        hold = int(rng.choice([2, 3]))
        amp = rng.uniform(0.6, 1.2) * s
        p.update(boil_hold=hold, boil_px=round(amp, 2))
        disps = _boil_fields((h, w), n_frames, amp, hold, rng)
        desc = "hand-drawn line boil"
    else:  # combo: one camera-ish move plus breathing
        desc = add_affine(str(rng.choice(["pan", "zoom", "sway"]))) + ", " + add_breathe()

    if boil > 0 and motion != "boil":
        br = boil_rng if boil_rng is not None else rng
        hold = int(br.choice([2, 3]))
        amp = br.uniform(0.6, 1.2) * boil
        p.update(boil_hold=hold, boil_px=round(amp, 2))
        for i, b in enumerate(_boil_fields((h, w), n_frames, amp, hold, br)):
            if b is not None:
                d = disps[i]
                disps[i] = b if d is None else (d[0] + b[0], d[1] + b[1])
        desc += ", hand-drawn line boil"

    frames = [img.copy()]
    for i in range(1, n_frames):
        frames.append(_render(img, Ms[i], disps[i], (X, Y)))
    return Clip(frames=frames, motion=motion, description=desc, params=p)


def sample_motions(k: int, weights: dict[str, float], rng: np.random.Generator) -> list[str]:
    names = [m for m in MOTIONS if weights.get(m, 0) > 0]
    if not names:
        raise ValueError("all motion weights are zero")
    w = np.array([weights[m] for m in names], dtype=float)
    w /= w.sum()
    # Without replacement while possible, so a drawing's clips differ from each other.
    if k <= len(names):
        return list(rng.choice(names, size=k, replace=False, p=w))
    return list(rng.choice(names, size=k, replace=True, p=w))
