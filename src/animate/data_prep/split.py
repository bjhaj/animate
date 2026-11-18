"""Train/val/test split by drawing. Stable: existing assignments are never changed."""

from __future__ import annotations

import random
from collections import defaultdict


def assign_splits(rows: list[dict], val: float, test: float, seed: int = 0) -> list[dict]:
    """Fill `split` for rows that lack one. Rows keep their split once assigned.

    New rows are interleaved across subjects before cutting, so each subject is spread over splits.
    """
    new = [r for r in rows if not r.get("split")]
    if not new:
        return rows
    rng = random.Random(seed)
    by_subject: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(new, key=lambda r: r["id"]):
        by_subject[r.get("subject") or ""].append(r)
    for group in by_subject.values():
        rng.shuffle(group)
    # Round-robin across subjects (largest first) so the cut points sample every subject.
    groups = sorted(by_subject.values(), key=len, reverse=True)
    order: list[dict] = []
    while any(groups):
        for g in groups:
            if g:
                order.append(g.pop())
    n = len(order)
    n_test = int(round(n * test))
    n_val = int(round(n * val))
    if n >= 3:
        n_test = max(n_test, 1 if test > 0 else 0)
        n_val = max(n_val, 1 if val > 0 else 0)
    for i, r in enumerate(order):
        r["split"] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return rows
