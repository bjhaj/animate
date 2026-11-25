"""Image I/O helpers. Internally, drawings are float32 grayscale in [0, 1] (0 = ink, 1 = paper)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def list_images(folder: str | Path, recursive: bool = True) -> list[Path]:
    folder = Path(folder)
    it = folder.rglob("*") if recursive else folder.glob("*")
    return sorted(p for p in it if p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("."))


def exif_orientation(path: str | Path) -> int:
    """EXIF orientation tag (1 = upright). Phone photos often store rotation here, not in the pixels."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            return int(im.getexif().get(0x0112, 1))
    except Exception:
        return 1


def apply_orientation(img: np.ndarray, orientation: int) -> np.ndarray:
    """Rotate/flip pixels so the image displays upright (EXIF orientation 1..8)."""
    ops = {
        2: lambda a: a[:, ::-1],
        3: lambda a: a[::-1, ::-1],
        4: lambda a: a[::-1],
        5: lambda a: np.swapaxes(a, 0, 1),
        6: lambda a: np.rot90(a, -1),
        7: lambda a: np.rot90(a, 1)[::-1],
        8: lambda a: np.rot90(a, 1),
    }
    return np.ascontiguousarray(ops[orientation](img)) if orientation in ops else img


def read_gray(path: str | Path) -> np.ndarray:
    """Read any image (8/16-bit, gray/RGB/RGBA) as float32 gray in [0, 1]. Alpha composites on white.
    Honors EXIF orientation (IMREAD_UNCHANGED ignores it)."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"could not read image: {path}")
    img = apply_orientation(img, exif_orientation(path))
    maxval = 65535.0 if img.dtype == np.uint16 else 255.0
    img = img.astype(np.float32) / maxval
    if img.ndim == 3:
        if img.shape[2] == 4:
            alpha = img[..., 3:4]
            img = img[..., :3] * alpha + (1.0 - alpha)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return np.clip(img, 0.0, 1.0)


def read_rgb(path: str | Path) -> np.ndarray:
    """Read as uint8 RGB."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_u8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def write_gray(path: str | Path, img: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), to_u8(img)):
        raise OSError(f"could not write image: {path}")
    return path


def write_rgb(path: str | Path, img: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(to_u8(img), cv2.COLOR_RGB2BGR)):
        raise OSError(f"could not write image: {path}")
    return path
