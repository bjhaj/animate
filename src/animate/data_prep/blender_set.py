"""Blender ink dataset: job list -> (Slurm array renders) -> training clips.

    python -m animate.data_prep.blender_set sample  --config configs/blender_set.yaml   # writes <set>/jobs.jsonl
    python -m animate.data_prep.blender_set argv    --set <set> --index 7               # ink_render.py args, 1/line
    python -m animate.data_prep.blender_set finish  --set <set> --index 7               # frames -> mp4 + caption
    python -m animate.data_prep.blender_set preview <render_dir> <out.mp4>              # any render dir -> mp4
    python -m animate.data_prep.blender_set collect --set <set>                         # status, clips.jsonl, sheet

Set layout (<set> = $ANIMATE_ROOT/data/blender/<name>):
    jobs.jsonl              one job per clip: id, split, motion, caption, params
    renders/<id>/frames/    RGBA PNGs from Blender (transparent background) + params.json
    train/<id>.mp4 + .txt   training clips (white paper), caption without the trigger -> data.extra_datasets
    val/<id>.mp4 + .txt     held-out motions
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path

import numpy as np

from animate.common.config import load_config
from animate.common.jsonl import read_jsonl, write_json, write_jsonl

log = logging.getLogger(__name__)

# ink_render.py flags passed straight through from a job's params (cam_az / light_rel get their sign here).
PASS = ("cam_el", "light_el", "threshold", "hatch_band", "hatch_spacing", "hatch_follow", "hatch_scale",
        "hatch_step", "edge_noise", "line", "cloak_len", "cloak_open", "fill", "head", "stick", "framing", "start_frac", "rough", "boil", "ridges")
CODED_ARGS = ("coded", "coded_side", "coded_mode", "coded_amp", "coded_delay", "coded_rise", "coded_hold",
              "coded_pattern")
CLIP_S = 2.0   # 33 frames at 16 fps, as ink_render.py times it (32 * 30/16 source frames)


def _draw(spec, rng: np.random.Generator):
    if isinstance(spec, dict):
        choices = spec["choices"]
        i = int(rng.choice(len(choices), p=spec.get("p")))
        return choices[i]
    if isinstance(spec, (list, tuple)):
        return round(float(rng.uniform(spec[0], spec[1])), 3)
    return spec


def coded_action(p: dict) -> str:
    """Caption phrase for a coded motion, from its sampled parameters."""
    name, side, mode, back = p["coded"], p["coded_side"], p.get("coded_mode"), p["coded_pattern"] == "return"
    his = {"L": "his left", "R": "his right", "B": "both"}[side]
    both = side == "B"
    it = "them" if both else "it"
    if name == "elbow":
        if mode == "flex":
            act = "bends both arms further at the elbows" if both else f"bends {his} arm further at the elbow"
        else:
            act = "lowers both forearms, straightening his arms" if both else f"lowers {his} forearm, straightening the arm"
        return act + (f", then brings {it} back up" if back and mode == "extend" else f", then relaxes {it}" if back else "")
    if name == "arm_raise":
        arms = "both arms" if both else f"{his} arm"
        act = f"raises {arms} forward" if mode == "forward" else f"raises {arms} out to the side"
        return act + (f", then lowers {it} again" if back else "")
    if name == "bend":
        return "bends forward at the waist" + (" and straightens up again" if back else "")
    if name == "head_turn":
        return f"turns his head to {his}" + (", then looks back" if back else "")
    if name == "body_turn":
        return f"turns his body to {his}" + (", then turns back" if back else "")
    if name == "weight_shift":
        return f"shifts his weight to {his}" + (", then back" if back else "")
    raise ValueError(f"unknown coded motion {name}")


def _coded_params(cfg: dict, name: str, rng: np.random.Generator) -> dict:
    spec, tm = cfg["coded"][name], cfg["coded_timing"]
    p = {"coded": name, "coded_side": _draw(spec.get("sides", "L"), rng)}
    if "modes" in spec:
        mode = sorted(spec["modes"])[int(rng.integers(len(spec["modes"])))]
        p["coded_mode"], p["coded_amp"] = mode, _draw(spec["modes"][mode], rng)
    else:
        p["coded_mode"], p["coded_amp"] = "forward", _draw(spec["amp"], rng)
    delay, rise, hold = (_draw(tm[k], rng) for k in ("delay", "rise", "hold"))
    pattern = "return" if rng.random() < float(tm.get("p_return", 0.5)) else "go"
    if pattern == "return" and delay + 2 * rise + hold > CLIP_S:   # make the way back fit in the clip
        rise = max(0.4, math.floor((CLIP_S - delay - hold) / 2 * 1000) / 1000)   # round down: must fit
    p.update(coded_delay=delay, coded_rise=rise, coded_hold=hold, coded_pattern=pattern)
    return p


def make_caption(cfg: dict, motion: dict, params: dict) -> str:
    c = cfg["caption"]
    action = coded_action(params) if motion.get("coded") else motion["action"]
    # cam_az > 0 puts the camera on the figure's left, so he faces screen-left (blender/ink_render.py convention).
    view = "three-quarter view, facing " + ("left" if params["cam_az"] > 0 else "right")
    subject = c["subject"][params.get("head", "face")] if isinstance(c["subject"], dict) else c["subject"]
    parts = [c["prefix"], f"{subject} {action}", c["framing"][params["framing"]], view]
    if c.get("suffix"):
        parts.append(c["suffix"])
    return ", ".join(parts)


def fbx_name(cfg: dict, file: str) -> str:
    """Optional per-character file suffix ('Walking.fbx' -> 'Walking_x.fbx' for fbx_suffix '_x'); unset = as is."""
    return f"{Path(file).stem}{cfg.get('fbx_suffix', '')}{Path(file).suffix}"


def motion_label(m: dict) -> str:
    return f"coded:{m['coded']}" if m.get("coded") else m["file"]


def sample_jobs(cfg: dict) -> list[dict]:
    """Deterministic for a given config: `clips` per motion (Mixamo file or coded joint motion)."""
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    jobs = []
    for m in cfg["motions"]:
        split = "val" if m.get("holdout") else "train"
        for _ in range(int(m["clips"])):
            p = {k: _draw(v, rng) for k, v in cfg["params"].items()}
            p["cam_az"] = round(p.pop("cam_az_abs") * (1 if rng.random() < 0.5 else -1), 3)
            p["light_rel"] = round(p.pop("light_rel_abs") * (1 if rng.random() < 0.5 else -1), 3)
            p["loop"] = str(m.get("loop", "auto"))
            if m.get("coded"):
                p.update(_coded_params(cfg, m["coded"], rng))
            if m.get("framing"):
                p["framing"] = m["framing"]
            p.update(m.get("set") or {})                     # per-motion fixed params (e.g. a staff, open cloak)
            jobs.append({"split": split, "motion": motion_label(m), "fbx": fbx_name(cfg, m.get("file") or cfg["coded_base"]),
                         "params": p, "caption": make_caption(cfg, m, p)})
    for i, j in enumerate(jobs):
        j["index"] = i
        j["id"] = f"{cfg['name']}_{i:04d}"
        j["params"]["seed"] = i
    return jobs


def pilot_indices(jobs: list[dict], per_motion: int) -> list[int]:
    seen: dict[str, int] = {}
    out = []
    for j in jobs:
        if seen.get(j["motion"], 0) < per_motion:
            seen[j["motion"]] = seen.get(j["motion"], 0) + 1
            out.append(j["index"])
    return out


def set_dir(cfg: dict) -> Path:
    return Path(cfg["out_root"]) / cfg["name"]


def sample(cfg: dict, force: bool = False) -> Path:
    out = set_dir(cfg)
    jobs_path = out / "jobs.jsonl"
    if jobs_path.exists() and not force:
        raise SystemExit(f"{jobs_path} exists (renders may depend on it). Use a new `name`, or --force.")
    mix = Path(cfg["mixamo_dir"])
    needed = {fbx_name(cfg, m["file"]) for m in cfg["motions"] if m.get("file")}
    if any(m.get("coded") for m in cfg["motions"]):
        needed.add(fbx_name(cfg, cfg["coded_base"]))
    missing = sorted(f for f in needed if not (mix / f).is_file())
    if missing:
        raise SystemExit(f"missing FBX in {mix}: {missing}")
    listed = needed
    for f in sorted(mix.glob("*.fbx")):
        if f.name not in listed:
            log.warning("not in config (skipped): %s", f.name)
    jobs = sample_jobs(cfg)
    meta = {k: cfg[k] for k in ("name", "mixamo_dir", "frames", "fps", "res")}
    meta["qa_max_cloak_slip_m"] = cfg.get("qa_max_cloak_slip_m")   # None = no automatic rejection
    write_json(out / "set.json", meta)
    write_jsonl(jobs_path, jobs)
    n_val = sum(j["split"] == "val" for j in jobs)
    print(f"{len(jobs)} jobs ({len(jobs) - n_val} train, {n_val} val) -> {jobs_path}")
    pilot = pilot_indices(jobs, int(cfg.get("pilot_per_motion", 2)))
    print(f"pilot ({len(pilot)} clips): sbatch --array={','.join(map(str, pilot))} "
          f"slurm/blender_render_array.sbatch {out}")
    print(f"all:   sbatch --array=0-{len(jobs) - 1}%40 slurm/blender_render_array.sbatch {out}")
    return jobs_path


def _load_set(sdir: Path) -> tuple[dict, list[dict]]:
    import json
    return json.loads((sdir / "set.json").read_text()), read_jsonl(sdir / "jobs.jsonl")


def job_argv(meta: dict, job: dict, sdir: Path) -> list[str]:
    p = job["params"]
    argv = ["--fbx", str(Path(meta["mixamo_dir"]) / job["fbx"]), "--out", str(sdir / "renders" / job["id"]),
            "--frames", str(meta["frames"]), "--res", meta["res"], "--seed", str(p["seed"]), "--loop", p["loop"],
            "--cam-az", str(p["cam_az"]), "--light-rel", str(p["light_rel"])]
    for k in PASS + CODED_ARGS:
        if k in p:
            argv += ["--" + k.replace("_", "-"), str(p[k])]
    return argv


def composite(frames_dir: Path) -> list[np.ndarray]:
    """RGBA renders (transparent background) -> RGB uint8 on white paper."""
    import cv2
    out = []
    for f in sorted(frames_dir.glob("*.png")):
        im = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise ValueError(f"unreadable frame {f}")
        im = im.astype(np.float32) / 255.0
        if im.shape[2] == 4:
            a = im[..., 3:4]
            im = im[..., :3] * a + (1.0 - a)
        out.append(cv2.cvtColor((im * 255.0 + 0.5).clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
    return out


def clip_path(sdir: Path, job: dict) -> Path:
    return sdir / job["split"] / f"{job['id']}.mp4"


def rejected_path(sdir: Path, job: dict) -> Path:
    return sdir / "rejected" / f"{job['id']}.mp4"


def qa_problem(meta: dict, render_params: dict) -> str | None:
    """Why a rendered clip must not be used for training, or None. Cloak slip: the cloak's shoulder rings moved
    off the chest (slid off the shoulders, or was pushed into the body) by more than the set's limit."""
    slip = (render_params.get("qa") or {}).get("cloak_slip_max_m")
    limit = meta.get("qa_max_cloak_slip_m")
    if slip is not None and limit is not None and slip > float(limit):
        return f"cloak slipped {slip:.2f} m > {limit:.2f} m"
    return None


def finish(sdir: Path, index: int) -> Path:
    """Composite the renders into the training clip, or into rejected/ (with a .why file) if the QA check fails."""
    import json

    from animate.common.video import write_video
    meta, jobs = _load_set(sdir)
    job = jobs[index]
    rdir = sdir / "renders" / job["id"]
    frames = composite(rdir / "frames")
    if len(frames) != int(meta["frames"]):
        raise SystemExit(f"{job['id']}: {len(frames)} frames rendered, expected {meta['frames']}")
    pfile = rdir / "params.json"
    problem = qa_problem(meta, json.loads(pfile.read_text())) if pfile.is_file() else None
    out = rejected_path(sdir, job) if problem else clip_path(sdir, job)
    path = write_video(out, frames, fps=float(meta["fps"]))
    path.with_suffix(".txt").write_text(job["caption"])
    if problem:
        path.with_suffix(".why").write_text(problem + "\n")
        print(f"REJECTED {job['id']}: {problem}")
    return path


def reject(sdir: Path, indices: list[int], why: str) -> list[Path]:
    """Move finished clips out of train/ or val/ into rejected/ (with a .why), after reviewing the contact sheet.
    Rejected clips are never used for training and are skipped by re-renders."""
    _, jobs = _load_set(sdir)
    moved = []
    for i in indices:
        src, dst = clip_path(sdir, jobs[i]), rejected_path(sdir, jobs[i])
        if not src.is_file():
            print(f"  {i}: no finished clip at {src} (skipped)")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.replace(dst)
        if src.with_suffix(".txt").is_file():
            src.with_suffix(".txt").replace(dst.with_suffix(".txt"))
        dst.with_suffix(".why").write_text(why + "\n")
        moved.append(dst)
        print(f"  {i}: rejected ({why})")
    return moved


def collect(sdir: Path, sheet: bool = True) -> list[int]:
    """Report status; write clips.jsonl of finished clips and a contact sheet (middle frames). Returns missing indices."""
    meta, jobs = _load_set(sdir)
    done, missing, rejected = [], [], []
    for j in jobs:
        if clip_path(sdir, j).is_file():
            done.append(j)
        elif rejected_path(sdir, j).is_file():
            rejected.append(j)
        else:
            missing.append(j)
    write_jsonl(sdir / "clips.jsonl", [{**j, "clip": str(clip_path(sdir, j))} for j in done])
    by = {}
    for j in done:
        by.setdefault((j["split"], j["motion"]), 0)
        by[(j["split"], j["motion"])] += 1
    for (split, motion), n in sorted(by.items()):
        print(f"  {split:5s} {n:3d}  {motion}")
    if rejected:
        print(f"rejected by QA ({len(rejected)}, kept out of training; see rejected/*.why):")
        for j in rejected:
            why = rejected_path(sdir, j).with_suffix(".why")
            print(f"  {j['index']:4d} {j['motion']:28s} {why.read_text().strip() if why.is_file() else ''}")
    print(f"{len(done)}/{len(jobs)} clips done")
    if missing:
        idx = ",".join(str(j["index"]) for j in missing)
        print(f"missing: {idx}\nre-run: sbatch --array={idx} slurm/blender_render_array.sbatch {sdir}")
    if sheet and done:
        from animate.common.sheets import contact_sheet, save_sheet
        from animate.common.video import read_video
        cells = []
        for j in done:
            v = read_video(clip_path(sdir, j))
            cells.append((v[len(v) // 2], f"{j['index']} {j['split']} {Path(j['motion']).stem}"))
        print("sheet:", save_sheet(sdir / "sheet.png", contact_sheet(cells, cols=10, thumb_w=160)))
    return [j["index"] for j in missing]


def preview(render_dir: Path, out: Path, fps: float = 16.0) -> Path:
    from animate.common.video import write_video
    return write_video(out, composite(render_dir / "frames"), fps=fps)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--config", default="configs/blender_set.yaml")
    s.add_argument("--force", action="store_true")
    for name in ("argv", "finish"):
        s = sub.add_parser(name)
        s.add_argument("--set", required=True)
        s.add_argument("--index", type=int, required=True)
        if name == "argv":
            s.add_argument("--skip-done", action="store_true", help="print nothing if the clip is already finished")
    s = sub.add_parser("reject", help="move reviewed bad clips to rejected/")
    s.add_argument("--set", required=True)
    s.add_argument("--index", required=True, help="comma-separated clip indices, e.g. 7,12,98")
    s.add_argument("--why", required=True)
    s = sub.add_parser("collect")
    s.add_argument("--set", required=True)
    s.add_argument("--no-sheet", action="store_true")
    s = sub.add_parser("preview")
    s.add_argument("render_dir")
    s.add_argument("out")
    a = ap.parse_args(argv)
    if a.cmd == "sample":
        sample(load_config(a.config), force=a.force)
    elif a.cmd == "argv":
        meta, jobs = _load_set(Path(a.set))
        j = jobs[a.index]
        finished = clip_path(Path(a.set), j).is_file() or rejected_path(Path(a.set), j).is_file()
        if not (a.skip_done and finished):
            sys.stdout.write("\n".join(job_argv(meta, jobs[a.index], Path(a.set))) + "\n")
    elif a.cmd == "finish":
        print(finish(Path(a.set), a.index))
    elif a.cmd == "reject":
        reject(Path(a.set), [int(x) for x in a.index.split(",") if x.strip()], a.why)
    elif a.cmd == "collect":
        collect(Path(a.set), sheet=not a.no_sheet)
    elif a.cmd == "preview":
        print(preview(Path(a.render_dir), Path(a.out)))


if __name__ == "__main__":
    main()
