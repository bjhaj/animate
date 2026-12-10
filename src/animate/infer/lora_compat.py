"""Does a LoRA fit a model? Maps every LoRA module to the model's weights and checks the shapes (headers only, CPU).

    python -m animate.infer.lora_compat --model <model.safetensors> --lora <a.safetensors> [--lora <b> ...] [--json out]

Our LoRAs were trained on the Wan 2.2 I2V low-noise expert; Wan 2.2 Fun VACE is T2V-based. Same architecture, but
whether every module has a matching weight of the right shape must be checked, not assumed (ComfyUI only logs
"lora key not loaded" and carries on). Nothing is reshaped. Sanity check: the same LoRA against the I2V low-noise
model it was trained for should match 100%.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

LORA_SUFFIXES = (".lora_down.weight", ".lora_up.weight", ".lora_A.weight", ".lora_B.weight", ".alpha", ".diff",
                 ".diff_b", ".lora_mid.weight")
PREFIXES = ("diffusion_model.", "model.diffusion_model.", "lora_unet_", "transformer.", "")


def _shapes(path: str | Path) -> dict[str, tuple]:
    """Tensor shapes from the safetensors header (8-byte length + JSON): no tensors loaded, any dtype (fp8 too)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return {k: tuple(v["shape"]) for k, v in header.items() if k != "__metadata__"}


def _strip(key: str) -> str:
    for p in PREFIXES:
        if p and key.startswith(p):
            return key[len(p):]
    return key


def lora_modules(shapes: dict[str, tuple]) -> dict[str, dict]:
    """{module: {"down": shape, "up": shape}} for every LoRA module (prefix stripped)."""
    mods: dict[str, dict] = {}
    for k, s in shapes.items():
        for suf in LORA_SUFFIXES:
            if k.endswith(suf):
                m = _strip(k[: -len(suf)])
                role = {"lora_down": "down", "lora_A": "down", "lora_up": "up", "lora_B": "up"}.get(
                    suf.split(".")[1], suf.strip("."))
                mods.setdefault(m, {})[role] = s
                break
    return mods


def check(model_path: str | Path, lora_path: str | Path) -> dict:
    model = {_strip(k): s for k, s in _shapes(model_path).items()}
    mods = lora_modules(_shapes(lora_path))
    matched, missing, mismatched = [], [], []
    for m, parts in sorted(mods.items()):
        w = model.get(m + ".weight")
        if w is None:
            missing.append(m)
            continue
        down, up = parts.get("down"), parts.get("up")
        if down is None or up is None:
            mismatched.append((m, "incomplete LoRA module"))
            continue
        # linear: W [out, in]; LoRA up [out, r] @ down [r, in]
        if len(w) >= 2 and (up[0] != w[0] or down[-1] != w[1]):
            mismatched.append((m, f"LoRA {up[0]}x{down[-1]} vs weight {w[0]}x{w[1]}"))
        else:
            matched.append(m)
    n = len(mods)

    def pct(x: list) -> float:
        return round(100 * len(x) / n, 1) if n else 0.0

    return {"model": str(model_path), "lora": str(lora_path), "modules": n,
            "matched": len(matched), "matched_pct": pct(matched),
            "missing": len(missing), "missing_pct": pct(missing), "missing_examples": missing[:8],
            "shape_mismatch": len(mismatched), "shape_mismatch_pct": pct(mismatched),
            "mismatch_examples": mismatched[:8]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, action="append", help="model file(s); repeat to compare several")
    ap.add_argument("--lora", required=True, action="append")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    results = []
    for mp in args.model:
        for lp in args.lora:
            r = check(mp, lp)
            results.append(r)
            print(f"{Path(lp).name} on {Path(mp).name}: {r['matched']}/{r['modules']} modules match "
                  f"({r['matched_pct']}%), {r['missing']} missing, {r['shape_mismatch']} shape mismatches")
            for ex in r["missing_examples"][:3]:
                print("   missing:", ex)
            for ex in r["mismatch_examples"][:3]:
                print("   mismatch:", ex)
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
