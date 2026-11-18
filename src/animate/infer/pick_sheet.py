"""Contact sheet of a batch: one row per job, N frames sampled across the clip.

    python -m animate.infer.pick_sheet --batch-dir /scratch/$USER/animate/outputs/sweep [--frames 6] [--group drawing]

Use it to pick seeds for showcase pieces, compare checkpoints in val renders, and eyeball drift
(the last column is where style drift shows up).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from animate.common.images import read_rgb
from animate.common.sheets import contact_sheet, save_sheet


def sample_indices(n: int, k: int) -> list[int]:
    return sorted({int(round(x)) for x in np.linspace(0, n - 1, k)})


def load_jobs(batch_dir: Path) -> list[dict]:
    jobs = []
    for jf in sorted(batch_dir.glob("*/job.json")):
        j = json.loads(jf.read_text())
        if j.get("status") == "ok":
            j["_dir"] = jf.parent
            jobs.append(j)
    return jobs


def build_sheets(batch_dir: Path, k: int = 6, group: str | None = "drawing", thumb_w: int = 220) -> list[Path]:
    jobs = load_jobs(batch_dir)
    if not jobs:
        raise SystemExit(f"no finished jobs in {batch_dir}")
    groups: dict[str, list[dict]] = defaultdict(list)
    for j in jobs:
        groups[str(j.get(group, "all")) if group else "all"].append(j)
    outs = []
    for name, js in sorted(groups.items()):
        js.sort(key=lambda j: (j.get("prompt_index", 0), str(j.get("variant")), j.get("seed", 0)))
        cells, row_labels = [], []
        for j in js:
            frames = sorted((j["_dir"] / "frames").glob("*.png"))
            idx = sample_indices(len(frames), k)
            idx += [idx[-1]] * (k - len(idx))
            for c, i in enumerate(idx):
                cells.append((read_rgb(frames[i]), f"f{i}" if c else f"p{j.get('prompt_index', '')} f{i}"))
            row_labels.append(f"{j.get('variant', '')} s{j.get('seed', '')}")
        sheet = contact_sheet(cells, cols=k, thumb_w=thumb_w, row_labels=row_labels)
        outs.append(save_sheet(batch_dir / "_sheets" / f"{name}.png", sheet))
    return outs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch-dir", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--group", default="drawing", help="job field to make one sheet per value of ('' = one sheet)")
    args = ap.parse_args(argv)
    for p in build_sheets(args.batch_dir, args.frames, args.group or None):
        print(p)


if __name__ == "__main__":
    main()
