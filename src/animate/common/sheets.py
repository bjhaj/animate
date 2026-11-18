"""Contact sheets: labeled thumbnail grids used for prep QA, val renders, and seed picking."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from animate.common.images import to_u8


def _to_pil(img: np.ndarray) -> Image.Image:
    img = to_u8(img)
    if img.ndim == 2:
        return Image.fromarray(img, "L").convert("RGB")
    return Image.fromarray(img, "RGB")


def contact_sheet(
    cells: Sequence[tuple[np.ndarray | None, str]],
    cols: int,
    thumb_w: int = 320,
    label_h: int = 22,
    pad: int = 6,
    row_labels: Sequence[str] | None = None,
    row_label_w: int = 0,
) -> Image.Image:
    """Grid of (image, label) cells, filled row-major. None images render as empty grey cells."""
    if not cells:
        raise ValueError("no cells")
    imgs = [c[0] for c in cells if c[0] is not None]
    aspect = (imgs[0].shape[0] / imgs[0].shape[1]) if imgs else 9 / 16
    thumb_h = int(round(thumb_w * aspect))
    rows = (len(cells) + cols - 1) // cols
    if row_labels and not row_label_w:
        row_label_w = 160
    W = row_label_w + cols * (thumb_w + pad) + pad
    H = rows * (thumb_h + label_h + pad) + pad
    sheet = Image.new("RGB", (W, H), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for i, (img, label) in enumerate(cells):
        r, c = divmod(i, cols)
        x = row_label_w + pad + c * (thumb_w + pad)
        y = pad + r * (thumb_h + label_h + pad)
        if img is None:
            draw.rectangle([x, y, x + thumb_w, y + thumb_h], fill=(200, 200, 200))
        else:
            # Letterbox: keep each image's own aspect ratio inside the cell.
            pil = _to_pil(img)
            s = min(thumb_w / pil.width, thumb_h / pil.height)
            tw, th = max(1, int(pil.width * s)), max(1, int(pil.height * s))
            draw.rectangle([x, y, x + thumb_w - 1, y + thumb_h - 1], fill=(225, 225, 225))
            sheet.paste(pil.resize((tw, th), Image.LANCZOS), (x + (thumb_w - tw) // 2, y + (thumb_h - th) // 2))
        draw.text((x + 2, y + thumb_h + 4), label[:60], fill=(20, 20, 20), font=font)
    if row_labels:
        for r, lab in enumerate(row_labels):
            y = pad + r * (thumb_h + label_h + pad) + thumb_h // 2
            draw.text((pad, y), lab[:28], fill=(20, 20, 20), font=font)
    return sheet


def save_sheet(path: str | Path, sheet: Image.Image) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path
