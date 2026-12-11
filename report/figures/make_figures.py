"""Make the report's still figures from the videos on the Mac (see docs/media_catalog.md for the sources).

    python report/figures/make_figures.py

Writes JPEGs next to this file. Every source path is listed in SRC; missing sources are skipped with a warning.
"""

import glob
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
AP = Path.home() / "applied_project"
SRC = {
    "photo": AP / "sweep_inputs/IMG_3429.jpg",
    "clip24": Path.home() / "Downloads/firsttoendbeggar.mp4",
    "seeds": sorted(glob.glob(str(AP / "longtake/beggar_clip24style_*/seg01_*/clip.mp4")),
                    key=lambda p: int(Path(p).parent.name.split("_")[1])),
    "manifest": AP / "manifest.jsonl",
    "drawings": AP / "drawings_jpg",
    "blender": AP / "blender_tests/ink_v2/train",
    "C": AP / "longtake/beggar_take_C_single/long_take.mp4",
    "B": AP / "longtake/beggar_take_B_multi5/long_take.mp4",
    "A": AP / "longtake/beggar_take_A_svi/long_take.mp4",
    "A9": AP / "longtake/beggar_take_A9_clip24_open/long_take.mp4",
    "vace": AP / "sol_mirror/outputs/vace/vace_pool_take",
    "piece_title": AP / "final results/beggar_walk_poem.mp4",
    "piece_walk": AP / "final results/beggar_walk_25frame_B7_TITLED.mp4",   # 3 s title card, then the walk
    "piece_wide": AP / "final results/fullscreen_16x9/beggar_walk_the_beggar_16x9.mp4",
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def frames(path, idx=None):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    return out if idx is None else [out[min(i, len(out) - 1)] for i in idx]


def fit(img, w, h, bg=255):
    """Scale into a w x h box on white, keeping the aspect ratio."""
    s = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), bg, np.uint8)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def label(img, text, scale=0.5, band=22):
    out = np.full((img.shape[0] + band, img.shape[1], 3), 255, np.uint8)
    out[band:] = img
    cv2.putText(out, text, (4, band - 6), FONT, scale, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def row_label(img, text, width=150):
    side = np.full((img.shape[0], width, 3), 255, np.uint8)
    for k, line in enumerate(text.split("\n")):
        cv2.putText(side, line, (6, img.shape[0] // 2 - 10 + 22 * k), FONT, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return np.hstack([side, img])


def pad(img, p=6):
    return cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def save(name, img):
    cv2.imwrite(str(HERE / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote", name, img.shape[1], "x", img.shape[0])


def comfy_view(path, w=480, h=832):
    """The photo as the model sees it: centre-crop to w:h, bilinear resize."""
    img = cv2.imread(str(path))
    ih, iw = img.shape[:2]
    if iw / ih > w / h:
        cw = int(round(ih * w / h))
        img = img[:, (iw - cw) // 2:(iw - cw) // 2 + cw]
    else:
        ch = int(round(iw * h / w))
        img = img[(ih - ch) // 2:(ih - ch) // 2 + ch]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)


TW, TH = 240, 416

# 1. teaser: the drawing, then clip 24 at 1, 2, 3, 4.5 s
if SRC["photo"].exists() and SRC["clip24"].exists():
    tiles = [label(fit(comfy_view(SRC["photo"]), TW, TH), "the drawing")]
    for t, f in zip((1, 2, 3, 4.5), frames(SRC["clip24"], [16, 32, 48, 72]), strict=True):
        tiles.append(label(fit(f, TW, TH), f"{t:g} s"))
    save("teaser.jpg", pad(np.hstack([pad(x, 3) for x in tiles])))

# 2. seed grid: clip 24 + 8 seeds at 2.5 s
if SRC["clip24"].exists() and SRC["seeds"]:
    srcs = [("clip 24", SRC["clip24"])] + [(f"seed {Path(p).parent.name.split('_')[1]}", p) for p in SRC["seeds"]]
    tiles = [label(fit(frames(p, [40])[0], 200, 347), name) for name, p in srcs]
    rows = [np.hstack([pad(x, 3) for x in tiles[r * 3:(r + 1) * 3]]) for r in range(3)]
    save("seed_grid.jpg", pad(np.vstack(rows)))

# 3. corpus grid: 12 training drawings
if SRC["manifest"].exists():
    rows_ = [json.loads(line) for line in open(SRC["manifest"])]
    names = [Path(r["raw"]).name for r in rows_ if r["split"] == "train"]
    picks = [SRC["drawings"] / n for n in names if (SRC["drawings"] / n).exists()][:: max(1, len(names) // 12)][:12]
    tiles = []
    for p in picks:
        img = cv2.imread(str(p))
        if img is not None:
            tiles.append(pad(fit(img, 180, 240), 3))
    if len(tiles) >= 6:
        n = len(tiles) // 2
        save("corpus_grid.jpg", pad(np.vstack([np.hstack(tiles[:n]), np.hstack(tiles[n:2 * n])])))

# 4. Blender ink renders: 3 clips x 4 frames
bl = [("raises both arms", "ink_v2_0014.mp4"), ("bends forward", "ink_v2_0033.mp4"),
      ("walks with a staff", "ink_v2_0112.mp4")]
rows = []
for name, f in bl:
    p = SRC["blender"] / f
    if p.exists():
        fs = frames(p)
        idx = [0, len(fs) // 3, 2 * len(fs) // 3, len(fs) - 1]
        rows.append(row_label(np.hstack([pad(fit(fs[i], 180, 312), 3) for i in idx]), name.replace(" ", "\n", 1)))
if rows:
    save("blender_frames.jpg", pad(np.vstack(rows)))

# 5. long-take failures: 4 frames across the take per method, + SVI face crops
rows = []
for key, name, idx in (("C", "single frame\n(6 segments)", [40, 190, 340, 455]),
                       ("B", "multi-frame\n(5 frames)", [40, 115, 190, 228]),
                       ("A", "SVI, 4 steps", [40, 115, 190, 228])):
    if SRC[key].exists():
        rows.append(row_label(np.hstack([pad(fit(f, 160, 277), 3) for f in frames(SRC[key], idx)]), name))
if SRC["A9"].exists():
    crops = [cv2.resize(f[200:440, 20:260], (160, 160), interpolation=cv2.INTER_AREA) for f in frames(SRC["A9"], [40, 115, 190, 228])]
    crops = [cv2.copyMakeBorder(c, 58, 59, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for c in crops]
    rows.append(row_label(np.hstack([pad(c, 3) for c in crops]), "SVI (A9): face\nacross segments"))
if rows:
    w = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    save("longtake_fails.jpg", pad(np.vstack(rows)))

# 6. one VACE join (join 1: clip24 -> seed11), raw and normalized
v = SRC["vace"]
jid = "j01_clip24-seed11_w8-8-1_BEST_s1"
if (v / jid / "frames").exists() and (v / "normalized" / jid).exists():
    gen = sorted((v / jid / "frames").glob("*.png"))[8:25]
    norm = sorted((v / "normalized" / jid).glob("*.png"))
    a = sorted((v / "frames/clip24").glob("*.png"))[55:58]
    b = sorted((v / "frames/seed11").glob("*.png"))[34:37]
    pick = list(range(0, 17, 3)) + [16]

    def strip(g):
        cells = [label(fit(cv2.imread(str(p)), 110, 190), "A", 0.4, 16) for p in a]
        cells += [label(fit(cv2.imread(str(g[i])), 110, 190), f"gen {i + 1}", 0.4, 16) for i in pick]
        cells += [label(fit(cv2.imread(str(p)), 110, 190), "B", 0.4, 16) for p in b]
        return np.hstack([pad(c, 2) for c in cells])
    save("vace_join.jpg", pad(np.vstack([row_label(strip(gen), "VACE, raw", 120),
                                         row_label(strip(norm), "normalized", 120)])))

# 7. the finished piece: title card, three moments of the walk, the 16:9 version
if all(SRC[k].exists() for k in ("piece_title", "piece_walk", "piece_wide")):
    H = 300
    tiles = [label(fit(frames(SRC["piece_title"], [32])[0], 173, H), "title")]
    for t in (4, 13, 24):                                   # seconds into the walk (after the 3 s card)
        tiles.append(label(fit(frames(SRC["piece_walk"], [int((t + 3) * 16)])[0], 173, H), f"{t} s"))
    wide = frames(SRC["piece_wide"], [int(20 * 16)])[0]
    tiles.append(label(fit(wide, 533, H), "16:9 version"))
    save("piece.jpg", pad(np.hstack([pad(x, 3) for x in tiles])))
