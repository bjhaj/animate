"""Make job lists for run_batch: drawings x prompts x seeds x variants.

    # zero-shot motion check on 5 val drawings, base model only
    python -m animate.infer.jobs --split val --limit 5 --prompts configs/prompts/eval.yaml \
        --variant base --seeds 1 --out jobs/zeroshot.jsonl

    # eval: base vs LoRA on the test split
    python -m animate.infer.jobs --split test --prompts configs/prompts/eval.yaml --seeds 1 \
        --variant base --variant lora=main_r32/main_r32-step00001500.safetensors:1.0 --out jobs/eval.jsonl

    # seed sweep on new drawings (not in the manifest) for showcase pieces
    python -m animate.infer.jobs --images new/*.png --prompt "she spins and her coat flares" \
        --seeds 1-8 --variant lora=main_r32/best.safetensors --out jobs/sweep.jsonl

Variant syntax: `base`, or `[label=]<lora file relative to models/loras>[:strength]`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from animate.common.config import load_config
from animate.common.jsonl import read_jsonl, write_jsonl


def parse_variant(spec: str) -> dict:
    if spec == "base":
        return {"variant": "base", "lora_name": None}
    label, sep, rest = spec.partition("=")
    if not sep:
        label, rest = "", spec
    name, strength = rest, None
    head, colon, tail = rest.rpartition(":")
    if colon:
        try:
            strength, name = float(tail), head
        except ValueError:
            pass
    if not label:
        label = Path(name).stem + (f"@{strength:g}" if strength is not None else "")
    v = {"variant": label, "lora_name": name}
    if strength is not None:
        v["lora_strength"] = strength
    return v


def parse_seeds(specs: list[str]) -> list[int]:
    out: list[int] = []
    for s in specs:
        if "-" in s:
            a, b = s.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(s))
    return out


def load_prompts(path: str | None, inline: list[str] | None) -> tuple[list[str], dict[str, list[str]]]:
    if inline:
        return list(inline), {}
    if not path:
        raise SystemExit("give --prompts FILE or --prompt TEXT")
    data = yaml.safe_load(Path(path).read_text()) or {}
    return list(data.get("default") or []), dict(data.get("by_drawing") or {})


def make_jobs(drawings: list[dict], default_prompts: list[str], by_drawing: dict[str, list[str]],
              seeds: list[int], variants: list[dict], extra: dict | None = None) -> list[dict]:
    jobs = []
    for d in drawings:
        prompts = by_drawing.get(d["id"], default_prompts)
        for pi, prompt in enumerate(prompts):
            for seed in seeds:
                for v in variants:
                    jobs.append({
                        "id": f"{d['id']}__p{pi}__s{seed}__{v['variant']}",
                        "drawing": d["id"], "image": d["image"], "prompt_index": pi, "prompt": prompt,
                        "seed": seed, **v, **(extra or {}),
                    })
    return jobs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/infer.yaml")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--split", help="manifest split: train/val/test")
    src.add_argument("--ids", nargs="+", help="manifest ids")
    src.add_argument("--images", nargs="+", help="arbitrary normalized images (new drawings)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--prompts", help="YAML with default / by_drawing prompt lists")
    ap.add_argument("--prompt", action="append", help="inline prompt (repeatable); overrides --prompts")
    ap.add_argument("--seeds", nargs="+", default=["1"], help="e.g. 1 2 3 or 1-8")
    ap.add_argument("--variant", action="append", required=True)
    ap.add_argument("--length", type=int, help="override frame count for all jobs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    d = cfg["defaults"]
    if args.images:
        drawings = [{"id": Path(p).stem, "image": str(Path(p).resolve())} for p in args.images]
    else:
        rows = [r for r in read_jsonl(cfg["paths"]["manifest"]) if not r.get("exclude")]
        rows = [r for r in rows if (r["split"] == args.split if args.split else r["id"] in set(args.ids))]
        drawings = [{"id": r["id"], "image": r["normalized"][d["size"]][d["image_variant"]]} for r in rows]
    if args.limit:
        drawings = drawings[: args.limit]
    if not drawings:
        raise SystemExit("no drawings selected")
    default_prompts, by_drawing = load_prompts(args.prompts, args.prompt)
    extra = {"length": args.length} if args.length else None
    jobs = make_jobs(drawings, default_prompts, by_drawing, parse_seeds(args.seeds),
                     [parse_variant(v) for v in args.variant], extra)
    write_jsonl(args.out, jobs)
    print(f"{len(jobs)} jobs -> {args.out}")


if __name__ == "__main__":
    main()
