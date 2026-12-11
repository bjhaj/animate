"""Join clips with Wan 2.2 Fun VACE: regenerate the frames around each cut from context on both sides.

    python -m animate.infer.vace_join --spec configs/vace/join_test.yaml [--server URL] [--dry-run] [--assemble-only]

On Sol: sbatch slurm/vace.sbatch --spec configs/vace/join_test.yaml  (needs slurm/download_vace.sh first)

Takes the clips, order and cut points from a take plan (configs/takes/beggar_pool.yaml). At a join A -> B (A's last
frame `out`, B's first frame `in`), a window of `context` real frames from each side frames a gap that VACE fills:

    known  A[out-replace-context+1 .. out-replace]      (mask 0, kept)
    gap    2*replace + new frames                        (mask 1, generated; grey placeholder)
    known  B[in+replace .. in+replace+context-1]        (mask 0, kept)

so `replace` real frames on each side of the cut are regenerated, plus `new` extra frames. The joined take is
A[..out-replace] + generated gap + B[in+replace..]. Length = 2*context + 2*replace + new, which must be 4n+1.
Each job (join x window x experiment x seed) is scored: the steps from the last real A frame into the gap and from
the gap into the first real B frame, and inside the gap, against a normal frame step (1.0 = ordinary; a stall flag
if the gap barely moves); ink / darkness / edge density / face detail of the gap against the real context frames.
Every join is conditioned on the original clips only (no recursion).

Spec YAML: name, plan (take YAML), joins ("all" or [[A, B], ...] consecutive in the plan), windows
[{context, replace, new}], experiments [{id, S, L, reference, lightx2v, steps, cfg, shift}], seeds, prompt,
assemble: {window: i, experiment: id} (optional: build take.mp4 from the best seed per join),
recut: {join: {out, in, seeds}} (optional: new cut points for one join; only it re-renders),
loop: {out: i, in: j} (optional, with joins: all: a closing join from the last clip's frame i back into the first
clip's frame j, entered mid-stride; writes take_loop.mp4 (one cycle) and take_loop_x3.mp4 too).
Outputs, outputs/vace/<name>/: frames/ (sources), <job>/ (frames, clip.mp4, job.json), transitions/ (per job:
transition.mp4, _slow.mp4, contact.png), compare_join<k>.mp4 (all jobs of a join side by side), metrics.json,
take.mp4 / joins.mp4 (if assemble).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from animate.common.config import load_config
from animate.common.images import read_rgb
from animate.common.jsonl import write_json
from animate.common.video import read_frames, write_video
from animate.infer import run_batch
from animate.infer.bridges import load_take
from animate.infer.longtake import _Seq, _tile, clip_stats
from animate.infer.loop import small_frames, typical_step

log = logging.getLogger("vace_join")
WORKFLOW = "comfy/workflows/wan22_vace_join.api.json"
FACE = (slice(200, 440), slice(20, 260))   # head region at 480x832 (the beggar), for the face-detail measure
DEFAULT_EXP = {"S": 0.0, "L": 0.0, "reference": None, "lightx2v": False, "steps": 20, "cfg": 3.5, "shift": 5.0}


def load_spec(path: str | Path) -> dict:
    s = yaml.safe_load(Path(path).read_text()) or {}
    for key in ("name", "plan", "windows", "experiments"):
        if not s.get(key):
            raise ValueError(f"spec {path}: missing {key!r}")
    s.setdefault("joins", "all")
    s.setdefault("seeds", [1])
    for w in s["windows"]:
        w.setdefault("new", 1)
        n = 2 * int(w["context"]) + 2 * int(w["replace"]) + int(w["new"])
        if (n - 1) % 4:
            raise ValueError(f"window {w}: length {n} is not 4n+1")
    s["experiments"] = [{**DEFAULT_EXP, **e} for e in s["experiments"]]
    return s


def window_items(a_out: int, b_in: int, w: dict) -> tuple[list[int], int, list[int]]:
    """(A frame indices kept, number of frames to generate, B frame indices kept)."""
    c, r, n = int(w["context"]), int(w["replace"]), int(w["new"])
    a = list(range(a_out - r - c + 1, a_out - r + 1))
    b = list(range(b_in + r, b_in + r + c))
    return a, 2 * r + n, b


def detail(img: np.ndarray) -> tuple[float, float]:
    """(edge density %, face Laplacian variance) of one RGB frame."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = float((cv2.Canny(g, 60, 150) > 0).mean() * 100)
    face = float(cv2.Laplacian(g[FACE], cv2.CV_32F).var())
    return edges, face


def evaluate(gen: list[Path], ctx: list[Path], a_last: np.ndarray, b_first: np.ndarray, typ: float) -> dict:
    """Continuity (normal step = 1.0) and style of the generated gap against the real context frames."""
    g = small_frames(gen)
    steps = [float(np.abs(g[0] - a_last).mean())] + \
            [float(np.abs(g[i + 1] - g[i]).mean()) for i in range(len(g) - 1)] + \
            [float(np.abs(b_first - g[-1]).mean())]
    rel = [round(x / max(typ, 1e-6), 2) for x in steps]
    inner = rel[1:-1] or [0.0]
    st_g, st_c = clip_stats(gen, every=1), clip_stats(ctx, every=2)
    dg = np.array([detail(read_rgb(p)) for p in gen[::2]])
    dc = np.array([detail(read_rgb(p)) for p in ctx[::2]])
    stall = bool(np.median(inner) < 0.5)
    m = {"steps": rel, "into_gap": rel[0], "out_of_gap": rel[-1], "max_step": max(rel),
         "median_inner": round(float(np.median(inner)), 2), "stall": stall,
         "ink_ratio": round(st_g["ink"] / max(st_c["ink"], 1e-6), 3), "dark_ratio": round(st_g["dark"] / max(st_c["dark"], 1e-6), 3),
         "edge_ratio": round(float(dg[:, 0].mean() / max(dc[:, 0].mean(), 1e-6)), 3),
         "face_detail_ratio": round(float(dg[:, 1].mean() / max(dc[:, 1].mean(), 1e-6)), 3)}
    # The eye sees the LARGEST jump: weight it most. (Summing the excess alone favoured gaps that crawl and then jump
    # at the exit: the Dec 10 full take kept such seeds at 5 of 8 joins.)
    cont = 4.0 * max(0.0, max(rel) - 1.0) + 0.25 * sum(max(0.0, x - 1.0) for x in rel)
    style = abs(m["ink_ratio"] - 1) + abs(m["dark_ratio"] - 1) + 0.5 * abs(m["edge_ratio"] - 1) + \
        0.5 * max(0.0, 1 - m["face_detail_ratio"])
    m["score"] = round(cont + style + (5.0 if stall else 0.0), 3)
    return m


# ---- paper / ink normalization of the generated frames (optional; the raw frames are kept) ----

def paper_map(img: np.ndarray) -> np.ndarray:
    """The paper under the drawing: per channel, a max-filter removes the (dark) ink, a blur smooths what's left.
    Done at 1/4 size (fast); float RGB in 0..255."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    bg = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    bg = cv2.GaussianBlur(bg, (0, 0), 4)
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)


def ink_alpha(img: np.ndarray, paper: np.ndarray) -> np.ndarray:
    """Soft ink opacity 0..1 (how much darker than its paper each pixel is): fine hatching keeps its greys."""
    g = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
    gp = cv2.cvtColor(paper.astype(np.float32), cv2.COLOR_RGB2GRAY)
    return np.clip(1.0 - g / np.maximum(gp, 1.0), 0.0, 1.0)


def ink_darkness(alpha: np.ndarray) -> float:
    m = alpha > 0.15
    return float(alpha[m].mean()) if m.any() else 0.0


def normalize_gap(gen: list[Path], a_refs: list[Path], b_refs: list[Path], out_dir: Path) -> tuple[list[Path], dict]:
    """Re-light the generated frames of one join: their paper is replaced by the real frames' paper (A's, blending into
    B's across the gap: no flicker, no colour shift), and their ink darkness is matched to the real frames' (one gain
    per frame, capped). Only the generated frames change; their marks stay where VACE put them."""
    out_dir.mkdir(parents=True, exist_ok=True)

    def ref(paths):
        imgs = [read_rgb(p).astype(np.float32) for p in paths]
        pm = [paper_map(i) for i in imgs]
        return np.mean(pm, axis=0), float(np.mean([ink_darkness(ink_alpha(i, q)) for i, q in zip(imgs, pm, strict=True)]))

    pa, da = ref(a_refs)
    pb, db = ref(b_refs)
    out, rec = [], {"paper_before": [], "paper_after": [], "dark_before": [], "dark_after": [], "gain": []}
    n = len(gen)
    for i, gp in enumerate(gen):
        t = (i + 1) / (n + 1)
        img = read_rgb(gp).astype(np.float32)
        pg = paper_map(img)
        alpha = ink_alpha(img, pg)
        p_t = (1 - t) * pa + t * pb
        d_t = (1 - t) * da + t * db
        d_i = ink_darkness(alpha)
        gain = float(np.clip(d_t / d_i, 0.75, 1.3)) if d_i > 0 else 1.0
        a2 = np.clip(alpha * gain, 0.0, 1.0)
        res = np.clip(p_t * (1.0 - a2)[..., None] + 0.5, 0, 255).astype(np.uint8)
        dst = out_dir / f"{i:03d}.png"
        cv2.imwrite(str(dst), cv2.cvtColor(res, cv2.COLOR_RGB2BGR))
        out.append(dst)
        rec["paper_before"].append(round(float(pg.mean()), 1))
        rec["paper_after"].append(round(float(p_t.mean()), 1))
        rec["dark_before"].append(round(d_i, 3))
        rec["dark_after"].append(round(ink_darkness(a2), 3))
        rec["gain"].append(round(gain, 3))
    rec["paper_ref"] = [round(float(pa.mean()), 1), round(float(pb.mean()), 1)]
    rec["dark_ref"] = [round(da, 3), round(db, 3)]
    return out, rec


# ---- steadying: spread each join's sideways jump of the figure over a few seconds ----

def figure_x(img: np.ndarray) -> float:
    """Horizontal centre of the figure's ink (above the floor shadow)."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    bg = cv2.medianBlur(g, 31).astype(np.float32)
    xs = np.nonzero(((bg - g.astype(np.float32)) > 40)[150:700])[1]
    return float(xs.mean()) if len(xs) else float("nan")


def steady_offsets(seq: list, marks: list[int], gap_len: int, glide: int = 48, cyclic: bool = False,
                   max_shift: float = 28.0) -> np.ndarray:
    """Per-frame horizontal shift (px). Each seed puts the figure a little elsewhere on the page and VACE slides him
    across the difference within the join (~1 s): a jolt. Here that shift Delta is measured (figure x over 8 frames
    after the join vs 8 before) and re-timed: the frames get -Delta*(ramp across the gap - smoothstep over `glide`
    frames), so he moves Delta over ~3 s instead. Zero before each join and again after the glide: no build-up, and
    his natural sway is untouched."""
    n = len(seq)
    xs = np.array([figure_x(_Seq([seq[i]])[0]) for i in range(n)])
    off = np.zeros(n)
    for m in marks:
        x_a = float(np.nanmean([xs[(m - 1 - t) % n] for t in range(8)]))
        x_b = float(np.nanmean([xs[(m + gap_len + t) % n] for t in range(8)]))
        delta = x_b - x_a
        if abs(delta) < 2.0:
            continue
        progress = 0.0                     # how far through the jump each frame actually is (measured, monotonic)
        for k in range(gap_len + glide):
            i = m + k
            if i >= n and not cyclic:
                break
            if k < gap_len:
                progress = max(progress, float(np.clip((xs[i % n] - x_a) / delta, 0.0, 1.0)))
            else:
                progress = 1.0
            u = (k + 1) / (gap_len + glide)
            off[i % n] += -delta * (progress - (3 * u * u - 2 * u ** 3))
    return np.clip(off, -max_shift, max_shift)


class _Shifted:
    """Frames of a _Seq shifted sideways (paper edge replicated: the margins are blank paper)."""

    def __init__(self, base, off: np.ndarray):
        self.base, self.off = base, off

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int) -> np.ndarray:
        img = self.base[i]
        if abs(self.off[i]) < 0.25:
            return img
        m = np.float32([[1, 0, self.off[i]], [0, 1, 0]])
        return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)


def render(client, template: dict, job: dict, out_dir: Path, cfg: dict) -> None:
    """Upload the known frames, build the VACE graph, run it, save frames + clip + job.json."""
    from animate.infer.workflow import OUTPUT_TITLE, build_prompt, node_by_title, set_vace_control
    t0 = time.time()
    items = [client.upload_image(f) if f else None for f in job["frames"]]
    params = {"prompt": job["prompt"], "negative": cfg["defaults"]["negative"], "seed": job["seed"],
              "steps": job["steps"], "cfg": job["cfg"], "shift": job["shift"], "switch_frac": 0.5,
              "lightx2v": job["lightx2v"], "sampler": "euler", "scheduler": "simple",
              "lora_name": job.get("lora_name"), "lora_strength": job.get("lora_strength", 0.0),
              "lora2_name": job.get("lora2_name"), "lora2_strength": job.get("lora2_strength", 0.0),
              "reference_image": client.upload_image(job["reference"]) if job.get("reference") else None,
              "filename_prefix": f"animate/vace/{job['id']}/frame"}
    wf = set_vace_control(build_prompt(template, params), items, job["width"], job["height"])
    hist = client.wait(client.queue(wf), timeout=float(cfg["comfy"]["timeout_s"]))
    files = sorted(client.output_files(hist, node_by_title(wf, OUTPUT_TITLE)[0]), key=lambda f: f["filename"])
    if len(files) != len(job["frames"]):
        raise RuntimeError(f"{job['id']}: got {len(files)} frames, expected {len(job['frames'])}")
    for i, f in enumerate(files):
        client.download(f, out_dir / "frames" / f"{i:05d}.png")
    write_video(out_dir / "clip.mp4", [read_rgb(out_dir / "frames" / f"{i:05d}.png") for i in range(len(files))],
                fps=16, crf=14)
    write_json(out_dir / "job.json", {**{k: v for k, v in job.items() if k != "frames"}, "status": "ok",
                                       "n_frames": len(files), "elapsed_s": round(time.time() - t0, 1)})


def run(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    spec = load_spec(args.spec)
    if getattr(args, "normalize", False):
        spec["normalize"] = True
    if getattr(args, "steady", False):
        spec["steady"] = True
    if getattr(args, "picks", None):
        spec["force_picks"] = {int(k): int(v) for k, v in (x.split(":") for x in args.picks.split(","))}
    if getattr(args, "tag", None):
        spec["tag"] = run_batch.safe_id(args.tag)
    plan = load_take(spec["plan"])
    name = run_batch.safe_id(spec["name"])
    out_root = Path(cfg["paths"]["outputs"]) / "vace" / name
    order = plan["order"]
    pairs = list(zip(order[:-1], order[1:], strict=True))
    if spec["joins"] != "all":
        want = [tuple(p) for p in spec["joins"]]
        bad = [p for p in want if p not in pairs]
        if bad:
            raise ValueError(f"joins {bad} are not consecutive in the plan's order")
        pairs = [p for p in pairs if p in want]
    loras = {"S": plan.get("lora"), "L": plan.get("lora2")}
    prompt = spec.get("prompt") or plan["prompts"][0]

    # recut: {join: {out, in, seeds}}: move one join's cut points (its own job ids carry them, so nothing stale is
    # re-used; every other join's renders are), e.g. to swap a join that morphs too much for a gentler one.
    recut = {int(k): v for k, v in (spec.get("recut") or {}).items()}
    for k, rc in recut.items():
        a, b = pairs[k - 1]
        plan["clips"][a]["out"], plan["clips"][b]["in"] = int(rc["out"]), int(rc["in"])
    joinlist = [(k, a, b, int(plan["clips"][a]["out"]), int(plan["clips"][b]["in"])) for k, (a, b) in enumerate(pairs, 1)]
    loop = spec.get("loop")
    if loop:
        # closing join: the last clip back into the first, entered mid-stride (never the drawing's standing pose)
        if spec["joins"] != "all":
            raise ValueError("loop needs joins: all")
        joinlist.append((len(pairs) + 1, order[-1], order[0], int(loop["out"]), int(loop["in"])))
    # A clip between two joins must keep its context frames outside the frames the OTHER join regenerates, or VACE
    # would be conditioned on frames that don't appear in the take: out - in >= 2*replace + context - 1.
    for w in spec["windows"]:
        r_, c_ = int(w["replace"]), int(w["context"])
        for _k, a, _b, a_out, _bi in joinlist:
            b_in = next((bi for _k2, _a2, b2, _ao2, bi in joinlist if b2 == a), None)
            if b_in is not None and a_out - b_in < 2 * r_ + c_ - 1:
                raise ValueError(f"window {w}: clip {a} has frames {b_in}-{a_out} between its joins; needs at least "
                                 f"{2 * r_ + c_ - 1} so the two joins' context and regenerated frames don't overlap")
    jobs = []
    for k, a, b, a_out, b_in in joinlist:
        for wi, w in enumerate(spec["windows"]):
            ka, gap, kb = window_items(a_out, b_in, w)
            for e in spec["experiments"]:
                for seed in (recut[k].get("seeds", spec["seeds"]) if k in recut else spec["seeds"]):
                    jid = (f"j{k:02d}_{a}-{b}_w{w['context']}-{w['replace']}-{w['new']}_{e['id']}_s{seed}")
                    if k in recut:
                        jid += f"_o{a_out}i{b_in}"
                    job = {"id": run_batch.safe_id(jid), "join": k, "a": a, "b": b, "a_out": a_out, "b_in": b_in,
                           "window": wi, "w": w, "exp": e["id"], "seed": seed, "a_idx": ka, "gap": gap, "b_idx": kb,
                           "prompt": prompt, "steps": int(e["steps"]), "cfg": float(e["cfg"]),
                           "shift": float(e["shift"]), "lightx2v": bool(e["lightx2v"]), "reference": e["reference"]}
                    for key, (nk, sk) in {"S": ("lora_name", "lora_strength"), "L": ("lora2_name", "lora2_strength")}.items():
                        if float(e[key]) > 0:
                            if not loras[key]:
                                raise ValueError(f"experiment {e['id']}: {key} > 0 but the plan has no such LoRA")
                            job[nk], job[sk] = loras[key]["name"], float(e[key])
                    jobs.append(job)
    for j in jobs[:3]:
        log.info("%s: keep A%s..%s, generate %d, keep B%s..%s (length %d)", j["id"], j["a_idx"][0], j["a_idx"][-1],
                 j["gap"], j["b_idx"][0], j["b_idx"][-1], len(j["a_idx"]) + j["gap"] + len(j["b_idx"]))
    log.info("%s: %d joins%s, %d jobs", name, len(joinlist), " (loop)" if loop else "", len(jobs))
    if args.dry_run:
        return {"jobs": jobs}

    # sources as PNG frames (unique names: ComfyUI's input folder is shared)
    files: dict[str, list[Path]] = {}
    for c in {x for p in pairs for x in p}:
        d = out_root / "frames" / c
        if not (d.is_dir() and any(d.glob("*.png"))):
            d.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(read_frames(plan["sources"][c])):
                cv2.imwrite(str(d / f"{name}_{c}_{i:03d}.png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        files[c] = sorted(d.glob("*.png"))
    h, w = read_rgb(files[pairs[0][0]][0]).shape[:2]
    small = {c: small_frames(fs) for c, fs in files.items()}
    typ = float(np.median([typical_step(s) for s in small.values()]))

    if not args.assemble_only:
        from animate.infer.comfy_client import ComfyClient
        from animate.infer.workflow import load_template
        client = ComfyClient(args.server or cfg["comfy"]["server"])
        client.wait_ready()
        template = load_template(WORKFLOW)
        for j in jobs:
            d = out_root / j["id"]
            if run_batch.is_done(d):
                continue
            j2 = {**j, "width": w, "height": h,
                  "frames": [str(files[j["a"]][i]) for i in j["a_idx"]] + [None] * j["gap"] +
                            [str(files[j["b"]][i]) for i in j["b_idx"]]}
            try:
                render(client, template, j2, d, cfg)
                log.info("ok %s", j["id"])
            except Exception as ex:                            # record and carry on with the other jobs
                log.error("job %s failed: %s", j["id"], ex)
                write_json(d / "job.json", {"id": j["id"], "status": "error", "error": str(ex)[:2000]})

    results = []
    (out_root / "transitions").mkdir(parents=True, exist_ok=True)
    for j in jobs:
        d = out_root / j["id"]
        if not run_batch.is_done(d):
            continue
        fr = sorted((d / "frames").glob("*.png"))
        c = len(j["a_idx"])
        gen = fr[c:c + j["gap"]]
        ctx = [files[j["a"]][i] for i in j["a_idx"]] + [files[j["b"]][i] for i in j["b_idx"]]
        m = evaluate(gen, ctx, small[j["a"]][j["a_idx"][-1]], small[j["b"]][j["b_idx"][0]], typ)
        m["gap_without_join"] = round(float(np.abs(small[j["b"]][j["b_in"]] - small[j["a"]][j["a_out"]]).mean()) / typ, 2)
        results.append({**{k: j[k] for k in ("id", "join", "a", "b", "window", "w", "exp", "seed")}, **m})
        # transition: 1.5 s of A, the gap, 1.5 s of B (+ slow motion), and a contact sheet
        a_tail = files[j["a"]][max(0, j["a_idx"][-1] - 23):j["a_idx"][-1] + 1]
        b_head = files[j["b"]][j["b_idx"][0]:j["b_idx"][0] + 24]
        seq = [("f", p) for p in a_tail + gen + b_head]
        lab = ["A (real)"] * len(a_tail) + ["VACE (generated)"] * len(gen) + ["B (real)"] * len(b_head)
        write_video(out_root / "transitions" / f"{j['id']}.mp4", _Seq(seq, lab), fps=16, crf=16)
        write_video(out_root / "transitions" / f"{j['id']}_slow.mp4", _Seq(seq, lab), fps=8, crf=16)
        sheet = [cv2.resize(read_rgb(p), (160, 277), interpolation=cv2.INTER_AREA) for p in a_tail[-3:] + gen + b_head[:3]]
        cv2.imwrite(str(out_root / "transitions" / f"{j['id']}_contact.png"),
                    cv2.cvtColor(np.hstack(sheet), cv2.COLOR_RGB2BGR))
    (out_root / "metrics.json").write_text(json.dumps(results, indent=2))
    for r in results:
        log.info("%-44s into %.2f out %.2f max %.2f (no join: %.2f) stall %s | ink %.2f dark %.2f edges %.2f face %.2f | "
                 "score %.2f", r["id"], r["into_gap"], r["out_of_gap"], r["max_step"], r["gap_without_join"],
                 r["stall"], r["ink_ratio"], r["dark_ratio"], r["edge_ratio"], r["face_detail_ratio"], r["score"])

    # per join: every job side by side (2 rows if many), playing its transition
    for k in sorted({r["join"] for r in results}):
        rs = [r for r in results if r["join"] == k]
        streams = []
        for r in rs:
            j = next(x for x in jobs if x["id"] == r["id"])
            c = len(j["a_idx"])
            gen = sorted((out_root / j["id"] / "frames").glob("*.png"))[c:c + j["gap"]]
            a_tail = files[j["a"]][max(0, j["a_idx"][-1] - 15):j["a_idx"][-1] + 1]
            b_head = files[j["b"]][j["b_idx"][0]:j["b_idx"][0] + 16]
            lab = [(f"{r['exp']} w{j['w']['context']}/{j['w']['replace']}/{j['w']['new']} s{r['seed']}", (180, 0, 0)),
                   (f"steps {r['into_gap']:.1f} / {r['out_of_gap']:.1f}  face {r['face_detail_ratio']:.2f}", (0, 0, 0))]
            streams.append((a_tail + gen + b_head, lab, len(a_tail), len(gen)))
        n = max(len(s[0]) for s in streams)
        cols = min(4, len(streams))
        rows = -(-len(streams) // cols)
        tw, th = (320, 556) if rows == 1 else (240, 416)
        blank = np.full((th, tw, 3), 255, np.uint8)
        frames = []
        for i in range(n):
            cells = []
            for fs, lab, na, ng in streams:
                part = "A" if i < na else ("VACE" if i < na + ng else "B")
                cells.append(cv2.resize(_tile(read_rgb(fs[min(i, len(fs) - 1)]),
                                              lab + [(part, (0, 120, 0) if part == "VACE" else (90, 90, 90))]),
                                        (tw, th), interpolation=cv2.INTER_AREA))
            cells += [blank] * (rows * cols - len(cells))
            frames.append(np.vstack([np.hstack(cells[r_ * cols:(r_ + 1) * cols]) for r_ in range(rows)]))
        write_video(out_root / f"compare_join{k:02d}.mp4", frames, fps=16, crf=18)

    # optional: assemble the take from the best seed per join for one window + experiment
    asm = spec.get("assemble")
    if asm and spec["joins"] == "all":
        wi, ex = int(asm["window"]), asm["experiment"]
        best = {}
        for k in range(1, len(joinlist) + 1):
            cand = [r for r in results if r["join"] == k and r["window"] == wi and r["exp"] == ex]
            if not cand:
                raise SystemExit(f"assemble: join {k} has no finished job for window {wi} / {ex}")
            forced = (spec.get("force_picks") or {}).get(k)
            if forced is not None:
                pick = [r for r in cand if r["seed"] == forced]
                if not pick:
                    raise SystemExit(f"--picks: join {k} has no finished seed {forced}")
                best[k] = pick[0]
            else:
                best[k] = min(cand, key=lambda r: r["score"])
        wdef = spec["windows"][wi]
        r_ = int(wdef["replace"])
        gap_len = 2 * r_ + int(wdef["new"])

        def gen_of(k: int) -> list[Path]:
            j = next(x for x in jobs if x["id"] == best[k]["id"])
            cn = len(j["a_idx"])
            return sorted((out_root / j["id"] / "frames").glob("*.png"))[cn:cn + j["gap"]]

        norm_log: dict = {}

        def gap_frames(k: int, a_refs: list[Path], b_refs: list[Path], norm: bool) -> list[Path]:
            gen = gen_of(k)
            if not norm:
                return gen
            out, rec = normalize_gap(gen, a_refs, b_refs, out_root / "normalized" / best[k]["id"])
            norm_log[k] = rec
            return out

        def build(as_loop: bool, norm: bool = False) -> tuple[list, list, list]:
            spans = []
            for p, c in enumerate(order):
                cin = int(plan["clips"][c]["in"]) + (r_ if p > 0 else 0)
                cout = int(plan["clips"][c]["out"]) - (r_ if p < len(order) - 1 else 0)
                if as_loop and p == 0:
                    cin = int(loop["in"]) + r_
                if as_loop and p == len(order) - 1:
                    cout = int(loop["out"]) - r_
                spans.append((c, cin, cout))
            seq, lab, marks = [], [], []
            for p, c in enumerate(order):
                cin = int(plan["clips"][c]["in"]) + (r_ if p > 0 else 0)
                cout = int(plan["clips"][c]["out"]) - (r_ if p < len(order) - 1 else 0)
                if as_loop and p == 0:
                    cin = int(loop["in"]) + r_
                if as_loop and p == len(order) - 1:
                    cout = int(loop["out"]) - r_
                if cin > cout:
                    raise SystemExit(f"assemble: clip {c} too short for replace={r_}")
                if p > 0:
                    pc, _pin, pout = spans[p - 1]
                    gen = gap_frames(p, files[pc][pout - 2:pout + 1], files[c][cin:cin + 3], norm)
                    marks.append(len(seq))
                    seq += [("f", g) for g in gen]
                    lab += [f"join {p}: VACE"] * len(gen)
                seq += [("f", f) for f in files[c][cin:cout + 1]]
                lab += [c] * (cout - cin + 1)
            if as_loop:                          # the closing join, then the cycle starts again
                lc, _lin, lout = spans[-1]
                fc, fin, _fout = spans[0]
                gen = gap_frames(len(joinlist), files[lc][lout - 2:lout + 1], files[fc][fin:fin + 3], norm)
                marks.append(len(seq))
                seq += [("f", g) for g in gen]
                lab += [f"join {len(joinlist)} (loop): VACE"] * len(gen)
            return seq, lab, marks

        def joins_video(seq: list, lab: list, marks: list, path: Path) -> None:
            jent, jlab = [], []
            for mk in marks:
                for i in range(mk - 24, mk + gap_len + 24):
                    jent.append(seq[i % len(seq)])
                    jlab.append(lab[i % len(seq)])
            write_video(path, _Seq(jent, jlab), fps=16, crf=16)

        vdir = out_root / f"version_{spec['tag']}" if spec.get("tag") else out_root
        vdir.mkdir(parents=True, exist_ok=True)
        seq, lab, marks = build(False)
        write_video(vdir / "take.mp4", _Seq(seq), fps=16, crf=14)
        joins_video(seq, lab, marks, vdir / "joins.mp4")
        info = {"window": wdef, "experiment": ex, "frames": len(seq), "joins": {k: v["id"] for k, v in best.items()},
                "join_starts": marks, "gap_len": gap_len, "forced_picks": spec.get("force_picks") or {}}
        log.info("take: %d frames = %.1f s -> %s", len(seq), len(seq) / 16, vdir / "take.mp4")
        if loop:
            lseq, llab, lmarks = build(True)
            write_video(vdir / "take_loop.mp4", _Seq(lseq), fps=16, crf=14)
            write_video(vdir / "take_loop_x3.mp4", _Seq(lseq * 3), fps=16, crf=16)
            joins_video(lseq, llab, lmarks, vdir / "joins_loop.mp4")
            info["loop_frames"] = len(lseq)
            log.info("loop: %d frames = %.1f s per cycle -> %s", len(lseq), len(lseq) / 16, vdir / "take_loop.mp4")
        def steady(sq: list, mk: list[int], cyclic: bool, path: Path) -> None:
            off = steady_offsets(sq, mk, gap_len, cyclic=cyclic)
            write_video(path, _Shifted(_Seq(sq), off), fps=16, crf=14)
            info.setdefault("steady_max_shift_px", {})[path.name] = round(float(np.abs(off).max()), 1)

        if spec.get("normalize"):
            nseq, nlab, nmarks = build(False, norm=True)
            write_video(vdir / "take_norm.mp4", _Seq(nseq), fps=16, crf=14)
            joins_video(nseq, nlab, nmarks, vdir / "joins_norm.mp4")
            # raw | normalized, side by side, every join
            frames = []
            for mk in marks:
                for i in range(mk - 24, mk + gap_len + 24):
                    a_ = _Seq([seq[i % len(seq)]], [lab[i % len(seq)] + "  (raw)"])[0]
                    b_ = _Seq([nseq[i % len(nseq)]], [nlab[i % len(nseq)] + "  (normalized)"])[0]
                    frames.append(np.hstack([cv2.resize(a_, (360, 624)), cv2.resize(b_, (360, 624))]))
            write_video(vdir / "joins_raw_vs_norm.mp4", frames, fps=16, crf=16)
            if loop:
                lseq_n, llab_n, lmarks_n = build(True, norm=True)
                write_video(vdir / "take_loop_norm.mp4", _Seq(lseq_n), fps=16, crf=14)
                write_video(vdir / "take_loop_norm_x3.mp4", _Seq(lseq_n * 3), fps=16, crf=16)
            info["normalization"] = norm_log
            if spec.get("steady"):
                steady(nseq, nmarks, False, vdir / "take_norm_steady.mp4")
                if loop:
                    steady(lseq_n, lmarks_n, True, vdir / "take_loop_norm_steady.mp4")
                    write_video(vdir / "take_loop_norm_steady_x3.mp4",
                                _Shifted(_Seq(lseq_n * 3), np.tile(steady_offsets(lseq_n, lmarks_n, gap_len, cyclic=True), 3)),
                                fps=16, crf=16)
            log.info("normalized: take_norm.mp4, joins_raw_vs_norm.mp4%s", ", take_loop_norm.mp4" if loop else "")
        (vdir / "take.json").write_text(json.dumps(info, indent=2, default=str))
    return {"results": results}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--config", default="configs/infer_wan22.yaml")
    ap.add_argument("--server", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--assemble-only", action="store_true", help="no rendering: re-score, re-assemble")
    ap.add_argument("--picks", default=None, help='force seeds per join for the assembly, e.g. "4:1,8:1"')
    ap.add_argument("--tag", default=None, help="write the assembled videos to version_<tag>/ (keeps the default ones)")
    ap.add_argument("--steady", action="store_true",
                    help="with --normalize: also *_steady takes, each join's sideways jump of the figure spread over ~3 s")
    ap.add_argument("--normalize", action="store_true",
                    help="also write *_norm takes: VACE frames re-lit to the real frames' paper and ink darkness")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args)


if __name__ == "__main__":
    main()
