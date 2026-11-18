"""Data prep pipeline: raw scans -> clean -> normalized -> manifest (+ split) -> QA contact sheet.

    python -m animate.data_prep.prep --config configs/prep.yaml
    python -m animate.data_prep.prep --config configs/prep.yaml --steps manifest,split
    python -m animate.data_prep.prep --config configs/prep.yaml --captions-csv captions.csv

The manifest (JSONL) is the source of truth for drawing ids, captions, subject, medium and split.
Hand edits to caption/subject/medium/split survive re-runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

from animate.common.config import load_config, parse_overrides
from animate.common.images import list_images, read_gray, write_gray
from animate.common.jsonl import read_jsonl, write_jsonl
from animate.common.sheets import contact_sheet, save_sheet
from animate.data_prep.clean import CleanParams, clean_scan
from animate.data_prep.normalize import fit_canvas
from animate.data_prep.split import assign_splits

log = logging.getLogger("prep")
STEPS = ("clean", "normalize", "manifest", "split", "sheet")
KEEP_FIELDS = ("caption", "subject", "medium", "split", "notes", "exclude")


def drawing_id(raw_root: Path, path: Path) -> str:
    rel = path.relative_to(raw_root).with_suffix("")
    return "__".join(rel.parts).replace(" ", "_")


def run_clean(cfg: dict, force: bool = False) -> None:
    raw, out = Path(cfg["paths"]["raw"]), Path(cfg["paths"]["clean"])
    params = CleanParams.from_dict(cfg.get("clean"))
    files = list_images(raw)
    if not files:
        raise SystemExit(f"no images found under {raw}")
    for f in files:
        did = drawing_id(raw, f)
        g, b, meta = out / f"{did}_gray.png", out / f"{did}_bin.png", out / f"{did}.json"
        if g.exists() and b.exists() and not force:
            continue
        res = clean_scan(read_gray(f), params)
        write_gray(g, res.gray)
        write_gray(b, res.binary)
        meta.write_text(json.dumps({"id": did, "raw": str(f), **res.info}, indent=2))
        log.info("clean %s %s", did, res.info.get("warning", ""))


def run_normalize(cfg: dict, force: bool = False) -> None:
    clean, out = Path(cfg["paths"]["clean"]), Path(cfg["paths"]["normalized"])
    ncfg = cfg.get("normalize", {})
    variants = ncfg.get("variants", ["gray"])
    for src in sorted(clean.glob("*_gray.png")):
        did = src.name[: -len("_gray.png")]
        for variant in variants:
            img = None
            for name, size in ncfg.get("sizes", {"480p": [832, 480]}).items():
                dst = out / name / variant / f"{did}.png"
                if dst.exists() and not force:
                    continue
                if img is None:
                    img = read_gray(clean / f"{did}_{variant}.png")
                write_gray(dst, fit_canvas(img, tuple(size), ncfg.get("orientation", "auto")))


def _load_captions_csv(path: Path) -> dict[str, dict]:
    with open(path, newline="") as f:
        return {r["id"]: {k: v for k, v in r.items() if k != "id" and v != ""} for r in csv.DictReader(f)}


def run_manifest(cfg: dict, captions_csv: Path | None = None) -> list[dict]:
    paths = cfg["paths"]
    clean, norm, man = Path(paths["clean"]), Path(paths["normalized"]), Path(paths["manifest"])
    raw_root = Path(paths["raw"])
    old = {r["id"]: r for r in read_jsonl(man)} if man.exists() else {}
    extra = _load_captions_csv(captions_csv) if captions_csv else {}
    ncfg = cfg.get("normalize", {})
    rows = []
    for meta_path in sorted(clean.glob("*.json")):
        meta = json.loads(meta_path.read_text())
        did = meta["id"]
        raw_rel = Path(meta["raw"]).relative_to(raw_root) if raw_root in Path(meta["raw"]).parents else None
        row = {
            "id": did,
            "raw": meta["raw"],
            "clean_gray": str(clean / f"{did}_gray.png"),
            "clean_bin": str(clean / f"{did}_bin.png"),
            "normalized": {
                name: {v: str(norm / name / v / f"{did}.png") for v in ncfg.get("variants", ["gray"])}
                for name in ncfg.get("sizes", {"480p": None})
            },
            "subject": raw_rel.parts[0] if raw_rel is not None and len(raw_rel.parts) > 1 else "",
            "medium": cfg.get("default_medium", "ink"),
            "caption": "",
            "split": "",
        }
        prev = old.get(did, {})
        for k in KEEP_FIELDS:
            if prev.get(k) not in (None, ""):
                row[k] = prev[k]
        row.update(extra.get(did, {}))
        rows.append(row)
    write_jsonl(man, rows)
    missing = sum(1 for r in rows if not r["caption"])
    log.info("manifest: %d drawings (%d without captions) -> %s", len(rows), missing, man)
    return rows


def run_split(cfg: dict) -> list[dict]:
    man = Path(cfg["paths"]["manifest"])
    rows = read_jsonl(man)
    s = cfg.get("split", {})
    rows = assign_splits(rows, s.get("val", 0.1), s.get("test", 0.1), s.get("seed", 0))
    write_jsonl(man, rows)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["split"]] = counts.get(r["split"], 0) + 1
    log.info("split: %s", counts)
    return rows


def run_sheet(cfg: dict) -> Path:
    rows = read_jsonl(cfg["paths"]["manifest"])
    cells = []
    for r in rows:
        cells.append((read_gray(r["raw"]), f"{r['id']} raw"))
        cells.append((read_gray(r["clean_gray"]), "gray"))
        cells.append((read_gray(r["clean_bin"]), "binary"))
        first = next(iter(r["normalized"].values()))
        cells.append((read_gray(first["gray"]) if "gray" in first else None, f"normalized [{r['split']}]"))
    out = Path(cfg["paths"]["qa"]) / "prep_contact_sheet.png"
    save_sheet(out, contact_sheet(cells, cols=4, thumb_w=280))
    log.info("contact sheet -> %s", out)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", default=",".join(STEPS), help=f"comma list from {STEPS}")
    ap.add_argument("--force", action="store_true", help="redo clean/normalize even if outputs exist")
    ap.add_argument("--captions-csv", type=Path, help="CSV with id,caption[,subject,medium] to merge")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. clean.gamma=1.2")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, parse_overrides(args.set))
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    for s in steps:
        if s not in STEPS:
            raise SystemExit(f"unknown step {s}")
    if "clean" in steps:
        run_clean(cfg, args.force)
    if "normalize" in steps:
        run_normalize(cfg, args.force)
    if "manifest" in steps:
        run_manifest(cfg, args.captions_csv)
    if "split" in steps:
        run_split(cfg)
    if "sheet" in steps:
        run_sheet(cfg)


if __name__ == "__main__":
    main()
