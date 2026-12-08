"""Endless walk: N clips from one drawing, joined mid-stride (never back to the standing pose) into one cycle.

    python -m animate.infer.loop --shot configs/shots/beggar_loop.yaml [--server URL] [--dry-run] [--plan-only]

On Sol run it through slurm/loop.sbatch (headless ComfyUI on one GPU).

Why: bridging every clip back to the drawing (Dec 5, first version) made him stop and settle into the drawing's
pose once per clip. Here each clip is entered once he is already moving and left mid-stride, so the drawing's
standing pose never appears; each clip still starts from the clean drawing, so drift can't build up.

1. Render N walking clips from the drawing (same prompt and LoRAs, seeds seed..seed+N-1).
2. Score every possible join A -> B: the best (out frame i in A's last part, in frame j in B once it is moving)
   by the mean difference between A's frames i-w..i and B's frames j-1-w..j-1 (small grayscale copies). A window,
   not one frame, so the match is on pose AND direction of motion (a "video textures" transition).
3. Try every cyclic order of the clips; keep the `orders` best by (worst join, then total), so no seam stands out.
4. Joins scoring under `cut_factor` x a normal frame step are cut directly; the others get a short first-last-frame
   bridge between the two mid-stride frames (it finishes one step instead of walking back to the drawing).
5. Write one cycle per order: cycle_order1.mp4 (best), cycle_order2.mp4, ...; cycle_x<repeat>.mp4 = order 1
   repeated. You pick the order by eye.

Shot YAML:
    name: beggar_loop
    image: /scratch/.../sweep_inputs/IMG_3429.jpg
    prep: comfy                 # comfy = the original photo, ComfyUI crops + resizes it itself (default)
                                # clean = like the training data (cleaned, white paper); fit = whole photo, padded
    clips: 8                    # 2-9 (orders are searched exhaustively)
    seed: 1
    prompts: [<walk prompt>]    # cycled over the clips (one prompt = only the seed differs)
    length: 81
    lora: {name: ..., strength: 0.25}
    lora2: {name: ..., strength: 1.0}
    mode: explore
    bridge_length: 33           # 4n+1; 17 came out washed out and morphing (Dec 6), 33 looked natural by hand
    bridge_prompt: <optional; default = the walk prompt of the clip it leaves>
    in_range: [10, 30]          # where a clip may be entered (frames): after the standing start
    out_frac: 0.3               # where a clip may be left: its last 30%
    window: 2                   # frames before the cut that must also match (motion direction)
    cut_factor: 0.5             # direct cut if the join costs <= this x a normal frame step
    orders: 3                   # best orders to render
    repeat: 3

Outputs in outputs/loops/<name>/: walkNN/, bridge_AA_BB/ (clip.mp4 + frames), plan.json (join scores, chosen
orders, frame spans), cycle_order*.mp4, cycle_x<repeat>.mp4. Finished clips are skipped: re-running with other
join settings re-uses the walking clips and renders only the new bridges.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from animate.common.config import load_config
from animate.common.images import read_gray, read_rgb
from animate.common.video import write_video
from animate.infer import run_batch
from animate.infer.ab_test import full_prompt, parse_size, prepare_image

log = logging.getLogger("loop")
FLF_WORKFLOW = "comfy/workflows/wan22_flf2v.api.json"
SMALL = (120, 208)          # analysis size (w, h) for 480x832 portrait clips; landscape is swapped
MAX_CLIPS = 9               # (N-1)! orders: 40320 at 9


def load_shot(path: str | Path) -> dict:
    s = yaml.safe_load(Path(path).read_text())
    defaults = {"prep": "comfy", "clips": 8, "seed": 1, "length": 81, "bridge_length": 33, "mode": "explore",
                "repeat": 3, "in_range": [10, 30], "out_frac": 0.3, "window": 2, "cut_factor": 0.5, "orders": 3}
    for k, v in defaults.items():
        s.setdefault(k, v)
    if "clean" in s and "prep" not in yaml.safe_load(Path(path).read_text()):   # old key
        s["prep"] = "clean" if s["clean"] else "fit"
    if s["prep"] not in ("comfy", "clean", "fit"):
        raise ValueError(f"shot {path}: prep must be comfy, clean or fit, got {s['prep']!r}")
    if isinstance(s.get("prompts"), str):
        s["prompts"] = [s["prompts"]]
    for key in ("name", "image", "prompts"):
        if not s.get(key):
            raise ValueError(f"shot {path}: missing {key!r}")
    for key in ("length", "bridge_length"):
        if (int(s[key]) - 1) % 4:
            raise ValueError(f"shot {path}: {key} must be 4n+1, got {s[key]}")
    if not 2 <= int(s["clips"]) <= MAX_CLIPS:
        raise ValueError(f"clips must be 2..{MAX_CLIPS}")
    return s


def _lora_fields(shot: dict) -> dict:
    out = {"lora_name": None, "lora_strength": 0.0, "lora2_name": None, "lora2_strength": 0.0}
    for key, (n, st) in (("lora", ("lora_name", "lora_strength")), ("lora2", ("lora2_name", "lora2_strength"))):
        spec = shot.get(key)
        if spec and float(spec.get("strength", 1.0)) > 0:
            out[n], out[st] = spec["name"], float(spec.get("strength", 1.0))
    return out


def walk_jobs(shot: dict, drawing: Path, size: tuple[int, int], prompt_of, mode_cfg: dict) -> list[dict]:
    return [{"id": f"walk{k + 1:02d}", "image": str(drawing),
             "prompt": prompt_of(shot["prompts"][k % len(shot["prompts"])]), "prompt_template": "{prompt}",
             "seed": int(shot["seed"]) + k, "width": size[0], "height": size[1], "length": int(shot["length"]),
             **mode_cfg, **_lora_fields(shot)}
            for k in range(int(shot["clips"]))]


# ---- join scoring and order search (pure numpy; tested on synthetic clips) ----

def small_frames(files: list[Path]) -> np.ndarray:
    first = cv2.imread(str(files[0]), cv2.IMREAD_GRAYSCALE)
    size = SMALL if first.shape[0] >= first.shape[1] else SMALL[::-1]
    return np.stack([cv2.resize(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), size, interpolation=cv2.INTER_AREA)
                     for f in files]).astype(np.float32)


def typical_step(clip: np.ndarray) -> float:
    """Median frame-to-frame change inside a clip (frame 0 = the exact input image is left out)."""
    return float(np.median(np.abs(np.diff(clip[1:], axis=0)).mean(axis=(1, 2))))


def best_join(a: np.ndarray, b: np.ndarray, out_frac: float, in_range: tuple[int, int], w: int
              ) -> tuple[float, int, int]:
    """Best cut from clip a (after frame i) into clip b (continuing at frame j): minimises the mean difference
    between a[i-t] and b[j-1-t], t = 0..w (b's frames leading up to j should look like a's last frames)."""
    n_a, n_b = len(a), len(b)
    outs = range(max(w, int(round(n_a * (1 - out_frac)))), n_a)
    ins = range(max(w + 1, in_range[0]), min(in_range[1], n_b - 1) + 1)
    if not outs or not ins:
        raise ValueError(f"no candidate frames (clip lengths {n_a}, {n_b}; in_range {in_range}, out_frac {out_frac})")
    # d[i, j'] = mean |a[i] - b[j']| for all candidate pairs, then averaged along the window diagonals.
    ai = np.arange(min(outs) - w, n_a)
    bj = np.arange(min(ins) - 1 - w, max(ins))
    fa = a[ai].reshape(len(ai), -1)
    fb = b[bj].reshape(len(bj), -1)
    d = np.abs(fa[:, None, :] - fb[None, :, :]).mean(axis=2)
    best = (np.inf, -1, -1)
    for i in outs:
        for j in ins:
            c = float(np.mean([d[i - t - ai[0], j - 1 - t - bj[0]] for t in range(w + 1)]))
            if c < best[0]:
                best = (c, i, j)
    return best


def join_matrix(clips: list[np.ndarray], out_frac: float, in_range: tuple[int, int], w: int) -> dict:
    """{(a, b): (cost, out_frame, in_frame)} for every ordered pair of different clips."""
    return {(a, b): best_join(clips[a], clips[b], out_frac, in_range, w)
            for a in range(len(clips)) for b in range(len(clips)) if a != b}


def best_orders(joins: dict, n: int, k: int) -> list[dict]:
    """Every cyclic order (clip 0 first: rotations are the same loop), ranked by (worst join, total)."""
    scored = []
    for rest in itertools.permutations(range(1, n)):
        order = (0, *rest)
        costs = [joins[(order[p], order[(p + 1) % n])][0] for p in range(n)]
        scored.append((max(costs), sum(costs), order))
    scored.sort()
    return [{"order": list(o), "worst": round(mx, 3), "total": round(tot, 3)} for mx, tot, o in scored[:k]]


def plan_cycle(order: list[int], joins: dict, threshold: float) -> list[dict]:
    """Segments of one cycle: each clip from its in frame to its out frame, then a cut or a bridge."""
    n = len(order)
    segs = []
    for p, c in enumerate(order):
        prev, nxt = order[p - 1], order[(p + 1) % n]
        _, _, start = joins[(prev, c)]
        cost, end, nxt_in = joins[(c, nxt)]
        if end < start:
            raise ValueError(f"clip {c}: out frame {end} before in frame {start}; lower in_range or out_frac")
        segs.append({"clip": c, "start": start, "end": end, "next": nxt, "next_in": nxt_in,
                     "cost": round(cost, 3), "join": "cut" if cost <= threshold else "bridge"})
    return segs


# ---- rendering + assembly ----

def _frames(clip_dir: Path) -> list[Path]:
    files = sorted((clip_dir / "frames").glob("*.png"))
    if not files:
        raise FileNotFoundError(f"no frames in {clip_dir}/frames (did the clip fail? see its job.json)")
    return files


def _walk(k: int) -> str:
    return f"walk{k + 1:02d}"


def _bridge(a: int, b: int, length: int) -> str:
    # the length is in the name: changing bridge_length re-renders bridges instead of re-using old ones
    return f"bridge_{a + 1:02d}_{b + 1:02d}_f{length}"


class _Frames:
    """Lazy frame list for write_video (a cycle is several hundred frames; don't hold them all)."""

    def __init__(self, files: list[Path], repeat: int = 1):
        self.files, self.repeat = files, repeat

    def __len__(self) -> int:
        return len(self.files) * self.repeat

    def __getitem__(self, i: int):
        if not 0 <= i < len(self):
            raise IndexError(i)
        return read_rgb(self.files[i % len(self.files)])


def assemble(out_root: Path, segs: list[dict], bridge_length: int) -> tuple[list[Path], list[dict]]:
    seq, spans = [], []
    for s in segs:
        w = _frames(out_root / _walk(s["clip"]))[s["start"]:s["end"] + 1]
        spans.append({"part": _walk(s["clip"]), "frames": f"{s['start']}-{s['end']}", "at": len(seq)})
        seq += w
        if s["join"] == "bridge":
            name = _bridge(s["clip"], s["next"], bridge_length)
            b = _frames(out_root / name)[1:-1]   # its ends = the two cut frames
            spans.append({"part": name, "frames": f"1-{len(b)}", "at": len(seq)})
            seq += b
    return seq, spans


def run(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    shot = load_shot(args.shot)
    mode_cfg = cfg["modes"][shot["mode"]]
    batch = f"loops/{run_batch.safe_id(shot['name'])}"
    out_root = Path(cfg["paths"]["outputs"]) / batch
    out_root.mkdir(parents=True, exist_ok=True)
    src = Path(shot["image"])
    size = parse_size(shot.get("size", "auto"), read_gray(src).shape[:2])
    trigger = cfg.get("trigger", "")

    def prompt_of(p: str) -> str:
        return full_prompt(p, trigger)

    # prep comfy: hand ComfyUI the original photo, so WanImageToVideo does its own centre-crop + resize, exactly
    # as in the hand runs. Pre-resizing it here (Dec 6, v2) gave a much softer input (sharpness 3150 vs 6800) and
    # visibly weaker clips.
    drawing = out_root / ("drawing" + (src.suffix.lower() if shot["prep"] == "comfy" else ".png"))
    if not args.plan_only or not drawing.exists():
        if shot["prep"] == "comfy":
            shutil.copyfile(src, drawing)
        else:
            prepare_image(src, size, shot["prep"] == "clean", drawing)
    walks = walk_jobs(shot, drawing, size, prompt_of, mode_cfg)
    n = len(walks)
    for j in walks:
        log.info("%s seed %s: %s", j["id"], j["seed"], j["prompt"][:90])
    if args.dry_run:
        return {"walks": walks}

    # 1. Walking clips.
    if not args.plan_only:
        run_batch.run(cfg, walks, batch, server=args.server)
    # 2-3. Score joins, search orders.
    files = [_frames(out_root / _walk(k)) for k in range(n)]
    clips = [small_frames(f) for f in files]
    step = float(np.median([typical_step(c) for c in clips]))
    joins = join_matrix(clips, float(shot["out_frac"]), tuple(shot["in_range"]), int(shot["window"]))
    orders = best_orders(joins, n, int(shot["orders"]))
    threshold = float(shot["cut_factor"]) * step
    plans = [{**o, "segments": plan_cycle(o["order"], joins, threshold)} for o in orders]
    for r, p in enumerate(plans, 1):
        log.info("order %d: %s  worst join %.2f, total %.2f (normal step %.2f; cut if <= %.2f)", r,
                 " ".join(_walk(c) for c in p["order"]), p["worst"], p["total"], step, threshold)
    plan = {"shot": shot, "typical_step": round(step, 3), "cut_threshold": round(threshold, 3),
            "joins": {f"{_walk(a)}->{_walk(b)}": {"cost": round(c, 3), "out": i, "in": j}
                      for (a, b), (c, i, j) in joins.items()},
            "orders": plans}
    (out_root / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False))
    if args.plan_only:
        return plan
    # 4. Bridges between the mid-stride frames (only for joins that need one, over all kept orders).
    need = sorted({(s["clip"], s["next"]) for p in plans for s in p["segments"] if s["join"] == "bridge"})
    bjobs = []
    for a, b in need:
        _, i, j = joins[(a, b)]
        bjobs.append({"id": _bridge(a, b, int(shot["bridge_length"])), "image": str(files[a][i]), "end_image": str(files[b][j]),
                      "prompt": prompt_of(shot.get("bridge_prompt") or shot["prompts"][a % len(shot["prompts"])]),
                      "prompt_template": "{prompt}", "seed": int(shot["seed"]) + 1000 + 10 * a + b,
                      "width": size[0], "height": size[1], "length": int(shot["bridge_length"]),
                      **mode_cfg, **_lora_fields(shot)})
    if bjobs:
        bcfg = copy.deepcopy(cfg)
        bcfg["comfy"]["workflow"] = FLF_WORKFLOW
        run_batch.run(bcfg, bjobs, batch, server=args.server)
    # 5. One cycle per kept order.
    fps = float(cfg["defaults"]["fps"])
    for r, p in enumerate(plans, 1):
        seq, spans = assemble(out_root, p["segments"], int(shot["bridge_length"]))
        p.update(frames=len(seq), seconds=round(len(seq) / fps, 1), spans=spans)
        write_video(out_root / f"cycle_order{r}.mp4", _Frames(seq), fps=fps, crf=14)
        if r == 1 and int(shot["repeat"]) > 1:
            write_video(out_root / f"cycle_x{shot['repeat']}.mp4", _Frames(seq, int(shot["repeat"])), fps=fps,
                        crf=16)
        log.info("order %d: %d frames = %.1f s, %d bridges -> cycle_order%d.mp4", r, len(seq), len(seq) / fps,
                 sum(s["join"] == "bridge" for s in p["segments"]), r)
    (out_root / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False))
    return plan


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shot", required=True, help="shot YAML (see the docstring)")
    ap.add_argument("--config", default="configs/infer_wan22.yaml")
    ap.add_argument("--server", default=None)
    ap.add_argument("--dry-run", action="store_true", help="print the walking clips, render nothing")
    ap.add_argument("--plan-only", action="store_true",
                    help="walking clips already rendered: score joins and write plan.json (no GPU needed)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args)


if __name__ == "__main__":
    main()
