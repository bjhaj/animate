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
                for seed in spec["seeds"]:
                    jid = (f"j{k:02d}_{a}-{b}_w{w['context']}-{w['replace']}-{w['new']}_{e['id']}_s{seed}")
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
            best[k] = min(cand, key=lambda r: r["score"])
        wdef = spec["windows"][wi]
        r_ = int(wdef["replace"])
        gap_len = 2 * r_ + int(wdef["new"])

        def gen_of(k: int) -> list[Path]:
            j = next(x for x in jobs if x["id"] == best[k]["id"])
            cn = len(j["a_idx"])
            return sorted((out_root / j["id"] / "frames").glob("*.png"))[cn:cn + j["gap"]]

        def build(as_loop: bool) -> tuple[list, list, list]:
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
                    gen = gen_of(p)
                    marks.append(len(seq))
                    seq += [("f", g) for g in gen]
                    lab += [f"join {p}: VACE"] * len(gen)
                seq += [("f", f) for f in files[c][cin:cout + 1]]
                lab += [c] * (cout - cin + 1)
            if as_loop:                          # the closing join, then the cycle starts again
                gen = gen_of(len(joinlist))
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

        seq, lab, marks = build(False)
        write_video(out_root / "take.mp4", _Seq(seq), fps=16, crf=14)
        joins_video(seq, lab, marks, out_root / "joins.mp4")
        info = {"window": wdef, "experiment": ex, "frames": len(seq), "joins": {k: v["id"] for k, v in best.items()}}
        log.info("take: %d frames = %.1f s -> %s", len(seq), len(seq) / 16, out_root / "take.mp4")
        if loop:
            lseq, llab, lmarks = build(True)
            write_video(out_root / "take_loop.mp4", _Seq(lseq), fps=16, crf=14)
            write_video(out_root / "take_loop_x3.mp4", _Seq(lseq * 3), fps=16, crf=16)
            joins_video(lseq, llab, lmarks, out_root / "joins_loop.mp4")
            info["loop_frames"] = len(lseq)
            log.info("loop: %d frames = %.1f s per cycle -> %s", len(lseq), len(lseq) / 16, out_root / "take_loop.mp4")
        (out_root / "take.json").write_text(json.dumps(info, indent=2))
    return {"results": results}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--config", default="configs/infer_wan22.yaml")
    ap.add_argument("--server", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--assemble-only", action="store_true", help="no rendering: re-score, re-assemble")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args)


if __name__ == "__main__":
    main()
