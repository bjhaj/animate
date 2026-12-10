"""Long take: the beggar keeps walking, one segment after another (Dec 7 sprint; docs/longtake_sprint.md).

    python -m animate.infer.longtake --shot configs/shots/longtake_A_svi.yaml [--server URL] [--dry-run]
        [--segments N] [--assemble-only]

On Sol: sbatch slurm/longtake.sbatch --shot <shot.yaml>  (headless ComfyUI on one GPU).

Every segment is an 81-frame Wan 2.2 clip with our settings (explore mode: Lightx2v 4 steps, cfg 1; S + L on the
low-noise expert) that continues the previous segment. Three ways to continue (`method`):
  single  plain I2V from one frame of the previous segment (our existing chaining; the fallback)
  multi   plain I2V from the previous segment's last `context_frames` frames. 5 or 9 (1 + 4k) fill whole VAE latents:
          WanImageToVideo masks latents 0..(n-1)//4 as given. No extra adapters, no persistent anchor.
  svi     SVI 2.0 Pro: KJNodes' WanImageToVideoSVIPro gets a fixed anchor latent (the drawing, or `anchor`) and the
          previous segment's last `motion_latent_count` latents; SVI Pro LoRAs on both experts
          (setup: slurm/setup_svi.sh).

Per segment, `seeds_per_segment` candidates (seeds first_seed + 100*(k-1) + 0, 1, ...) are rendered and scored
against a fixed reference (`reference_clip`, an approved clip; else the kept segment 1):
  style      ink coverage and darkness vs the reference (fading and darkening both cost)
  position   horizontal position of the figure on the page vs the reference
  freeze     motion falling under 60% of the reference's
  off_page   coloured area (desk, another sheet) beyond the reference's: the view drifting off the page
  continuity (segment 2+) the step across the join vs a normal frame step, and the change of speed there
The lowest total is kept unless `picks: {segment: seed}` overrides it. Candidate ids carry their lineage (the kept
seeds before them + a hash of the settings), so a changed pick or setting re-renders only what depends on it;
everything finished is re-used (resumable; `--segments` extends a finished take).

Joins drop the frames of the new segment that repeat the previous one (`join: blend` cross-fades them instead):
  single  new frame 0 is the handoff frame                                   -> new segment used from frame 1
  multi   new frames 0..n-1 re-create the n context frames                   -> from frame n
  svi     new frame 0 is the anchor, frames 1..4m re-create the last m latents -> from frame 1 + 4m (`svi_trim`)
          Checked on every svi candidate: `overlap_check` in manifest.json (which earlier frame each early frame
          matches).

Outputs, outputs/longtake/<name>/: segNN_<lineage>_<hash>/ (frames/, clip.mp4, job.json; .latent for svi),
inputs/ (frames as sent to ComfyUI), review_segNN.mp4 (candidates side by side, each after the last second of the
previous segment), long_take.mp4, joins.mp4 (every join, 1.5 s either side), manifest.json (settings, seeds,
scores, picks, frame spans, checks).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from animate.common.config import load_config
from animate.common.images import read_rgb
from animate.common.video import read_frames, write_video
from animate.infer import run_batch
from animate.infer.ab_test import full_prompt, prepare_like_comfy
from animate.infer.loop import _frames, _lora_fields, small_frames, typical_step

log = logging.getLogger("longtake")
WORKFLOWS = {"single": "comfy/workflows/wan22_i2v.api.json", "multi": "comfy/workflows/wan22_i2v.api.json",
             "svi": "comfy/workflows/wan22_svi_pro.api.json"}
OVERRIDES = ("steps", "switch_frac", "cfg", "shift", "lightx2v", "lightx2v_strength", "lightx2v_strength_high",
             "lightx2v_strength_low")
DEFAULTS = {"method": "single", "context_frames": 1, "segments": 3, "seeds_per_segment": 2, "first_seed": 1,
            "length": 81, "mode": "explore", "width": 480, "height": 832, "handoff_window": 1, "start_trim": 1,
            "join": "cut", "motion_latent_count": 1, "svi_strength": 1.0, "svi_trim": None, "anchor": None,
            "reference_clip": None, "picks": {}, "review_tail": 16, "join_context": 24, "first_clip": None,
            "anchor_pool": None, "anchor_skip": 10}
TILE = (320, 556)          # review tiles (w, h), even for H.264


# ---- shot ----

def load_shot(path: str | Path) -> dict:
    path = Path(path)
    s = yaml.safe_load(path.read_text()) or {}
    if s.get("extends"):
        base = load_shot_raw(path.parent / s.pop("extends"))
        s = {**base, **s}
    for k, v in DEFAULTS.items():
        s.setdefault(k, v)
    if isinstance(s.get("prompts"), str):
        s["prompts"] = [s["prompts"]]
    for key in ("name", "image", "prompts"):
        if not s.get(key):
            raise ValueError(f"shot {path}: missing {key!r}")
    if s["method"] not in WORKFLOWS:
        raise ValueError(f"shot {path}: method must be one of {sorted(WORKFLOWS)}, got {s['method']!r}")
    n = int(s["context_frames"])
    if s["method"] == "single" and n != 1:
        raise ValueError("method single uses context_frames: 1")
    if s["method"] == "multi" and (n < 5 or (n - 1) % 4):
        raise ValueError("method multi needs context_frames = 1 + 4k (5, 9, ...): whole VAE latents")
    if (int(s["length"]) - 1) % 4:
        raise ValueError("length must be 4n+1")
    if int(s["segments"]) < 1 or int(s["seeds_per_segment"]) < 1:
        raise ValueError("segments and seeds_per_segment must be >= 1")
    if s["join"] not in ("cut", "blend"):
        raise ValueError("join must be cut or blend")
    s["picks"] = {int(k): int(v) for k, v in (s.get("picks") or {}).items()}
    if s.get("anchor_pool") and s["method"] != "svi":
        raise ValueError("anchor_pool (a new anchor per segment) is only supported for method svi")
    if isinstance(s.get("anchor_pool"), str):
        s["anchor_pool"] = [s["anchor_pool"]]
    if s.get("first_clip") and s["method"] != "svi":
        raise ValueError("first_clip (open with an existing clip) is only supported for method svi")
    return s


def load_shot_raw(path: Path) -> dict:
    s = yaml.safe_load(Path(path).read_text()) or {}
    if s.get("extends"):
        s = {**load_shot_raw(Path(path).parent / s.pop("extends")), **s}
    return s


def new_start(shot: dict) -> int:
    """First frame of a continuing segment that is new (the earlier ones repeat the previous segment)."""
    if shot["method"] == "single":
        return 1
    if shot["method"] == "multi":
        return int(shot["context_frames"])
    trim = shot.get("svi_trim")
    return int(trim) if trim is not None else 1 + 4 * int(shot["motion_latent_count"])


def overlap_pairs(shot: dict, h: int) -> list[tuple[int, int]]:
    """(new frame, previous segment's frame) pairs that show the same moment (cross-faded when join: blend)."""
    if shot["method"] == "multi":
        n = int(shot["context_frames"])
        return [(i, h - n + 1 + i) for i in range(n)]
    if shot["method"] == "svi":
        m4 = new_start(shot) - 1
        return [(1 + i, h - m4 + 1 + i) for i in range(m4)]
    return []


# ---- analysis ----

def ink_stats(img: np.ndarray) -> tuple[float, float, float]:
    """(ink cover %, mean darkness of the marks, horizontal centre of the ink 0..1) of one RGB frame."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    bg = cv2.medianBlur(g, 31).astype(np.float32)
    d = bg - g.astype(np.float32)
    m = d > 40
    if m.sum() < 50:
        return 0.0, 0.0, 0.5
    return float(m.mean() * 100), float(d[m].mean()), float(np.nonzero(m)[1].mean() / g.shape[1])


def coloured_area(img: np.ndarray) -> float:
    """% of the frame that is coloured (saturation > 60): neither ink nor the warm paper. Catches the model panning
    off the sheet onto the desk or another page (seen with SVI, Dec 7: ~16% vs ~4% for the paper alone)."""
    return float((cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 1] > 60).mean() * 100)


def clip_stats(frames: list, every: int = 4) -> dict:
    """Ink/position averaged over every `every`-th frame; motion = median frame step (small grayscale);
    page = the largest coloured area in any sampled frame (off-page content)."""
    imgs = [f if isinstance(f, np.ndarray) else read_rgb(f) for f in frames]
    st = np.array([ink_stats(im) for im in imgs[::every]])
    page = max(coloured_area(im) for im in imgs[::every])
    small = np.stack([cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), _small_size(im), interpolation=cv2.INTER_AREA)
                      for im in imgs]).astype(np.float32)
    motion = float(np.median(np.abs(np.diff(small, axis=0)).mean(axis=(1, 2)))) if len(small) > 1 else 0.0
    return {"ink": round(float(st[:, 0].mean()), 3), "dark": round(float(st[:, 1].mean()), 2),
            "cx": round(float(st[:, 2].mean()), 4), "motion": round(motion, 3), "page": round(page, 2)}


def _small_size(img: np.ndarray) -> tuple[int, int]:
    return (120, 208) if img.shape[0] >= img.shape[1] else (208, 120)


def score(st: dict, ref: dict | None, cont: dict | None) -> dict:
    s = dict(st)
    if ref:
        s["style"] = round(abs(st["ink"] / max(ref["ink"], 1e-6) - 1) + abs(st["dark"] / max(ref["dark"], 1e-6) - 1), 3)
        s["position"] = round(abs(st["cx"] - ref["cx"]) / 0.1, 3)
        s["freeze"] = round(max(0.0, 0.6 - st["motion"] / max(ref["motion"], 1e-6)) * 5, 3)
        # off the page: coloured area more than 2 points above the reference's (16% -> ~5; a hard reject in practice)
        s["off_page"] = round(max(0.0, st.get("page", 0.0) - ref.get("page", 0.0) - 2.0) / 2.0, 3)
    else:                                   # segment 1 without a reference clip: prefer the most motion
        s.update(style=0.0, position=0.0, freeze=round(-st["motion"], 3), off_page=0.0)
    s["continuity"] = cont["cost"] if cont else 0.0
    s["total"] = round(s["style"] + s["position"] + s["freeze"] + s["continuity"] + s["off_page"], 3)
    return s


def continuity(prev_small: np.ndarray, h: int, new_small: np.ndarray, start: int) -> dict:
    """The step from the previous segment's frame h into the new segment's frame `start`, and the speed there,
    vs a normal frame step of the previous segment (1.0 = an ordinary step)."""
    typ = max(typical_step(prev_small), 1e-6)
    jump = float(np.abs(new_small[start] - prev_small[h]).mean()) / typ
    v_prev = float(np.abs(prev_small[h] - prev_small[h - 1]).mean()) / typ
    v_new = float(np.abs(new_small[start + 1] - new_small[start]).mean()) / typ if start + 1 < len(new_small) else v_prev
    cost = max(0.0, jump - 1.0) + abs(v_new - v_prev)
    return {"jump": round(jump, 3), "speed_before": round(v_prev, 3), "speed_after": round(v_new, 3),
            "cost": round(cost, 3)}


def overlap_check(new_small: np.ndarray, prev_small: np.ndarray, anchor_small: np.ndarray, upto: int) -> list[dict]:
    """For the first frames of an SVI segment: how close each is to the anchor, and which of the previous segment's
    last 12 frames it matches best (offset -1 = its last frame). Verifies the trim instead of assuming it."""
    tail = prev_small[-12:]
    out = []
    for i in range(min(upto, len(new_small))):
        d = np.abs(tail - new_small[i]).mean(axis=(1, 2))
        j = int(np.argmin(d))
        out.append({"frame": i, "to_anchor": round(float(np.abs(new_small[i] - anchor_small).mean()), 2),
                    "best_prev_offset": j - len(tail), "to_prev": round(float(d[j]), 2)})
    return out


def pick_handoff(small: np.ndarray, window: int, n_ctx: int) -> int:
    """Handoff frame among the last `window`: the one with the most motion into it (mid-stride, not a pause)."""
    last = len(small) - 1
    cands = list(range(max(n_ctx, 1, last - window + 1), last + 1))
    steps = [float(np.abs(small[h] - small[h - 1]).mean()) for h in cands]
    return cands[int(np.argmax(steps))]


# ---- ids, jobs ----

def _sig(shot: dict, mode_cfg: dict) -> str:
    keys = ("method", "context_frames", "motion_latent_count", "svi_strength", "svi_strength_high", "svi_strength_low",
            "svi_high", "svi_low", "anchor", "first_clip", "anchor_pool", "anchor_skip",
            "length", "width", "height", "handoff_window", "lora", "lora2", "prompts", "image")
    return json.dumps({**{k: shot.get(k) for k in keys}, **mode_cfg}, sort_keys=True, default=str)


def cand_id(k: int, lineage: list[int], seed: int, sig: str) -> str:
    tag = hashlib.sha1(f"{sig}|{lineage}".encode()).hexdigest()[:6]
    return f"seg{k:02d}_{'-'.join(str(s) for s in [*lineage, seed])}_{tag}"


def seeds_for(shot: dict, k: int) -> list[int]:
    seeds = [int(shot["first_seed"]) + 100 * (k - 1) + j for j in range(int(shot["seeds_per_segment"]))]
    if k in shot["picks"] and shot["picks"][k] not in seeds:
        seeds.append(shot["picks"][k])
    return seeds


def base_job(shot: dict, mode_cfg: dict, prompt: str) -> dict:
    job = {"prompt": prompt, "prompt_template": "{prompt}", "width": int(shot["width"]), "height": int(shot["height"]),
           "length": int(shot["length"]), **mode_cfg, **_lora_fields(shot)}
    if shot["method"] == "svi":
        # svi_strength sets both experts; svi_strength_high / svi_strength_low override one each.
        for side in ("high", "low"):
            v = shot.get(f"svi_strength_{side}")
            job[f"svi_strength_{side}"] = float(v if v is not None else shot["svi_strength"])
        job["motion_latent_count"] = int(shot["motion_latent_count"])
        for key in ("svi_high", "svi_low"):
            if shot.get(key):
                job[key] = shot[key]
    return job


# ---- assembly ----

class _Seq:
    """Lazy frame sequence: ("f", path) or ("b", path_a, path_b, alpha) entries; optional label band per entry."""

    def __init__(self, entries: list[tuple], labels: list[str] | None = None):
        self.entries, self.labels = entries, labels

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, i: int) -> np.ndarray:
        if not 0 <= i < len(self):
            raise IndexError(i)
        e = self.entries[i]
        if e[0] == "f":
            img = read_rgb(e[1])
        else:
            a, b = read_rgb(e[1]).astype(np.float32), read_rgb(e[2]).astype(np.float32)
            img = np.clip((1 - e[3]) * a + e[3] * b + 0.5, 0, 255).astype(np.uint8)
        if self.labels and self.labels[i]:
            img = img.copy()
            cv2.rectangle(img, (0, 0), (img.shape[1], 26), (255, 255, 255), -1)
            cv2.putText(img, self.labels[i], (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 0, 0), 1, cv2.LINE_AA)
        return img


def assemble(shot: dict, kept: list[dict]) -> tuple[list[tuple], list[dict], list[int]]:
    """The long take as frame entries, the span of each segment, and the index where each join lands."""
    seq: list[tuple] = []
    spans, joins = [], []
    for p, seg in enumerate(kept):
        files, start, end = seg["files"], seg["start"], seg["end"]
        if p > 0 and shot["join"] == "blend":
            pairs = overlap_pairs(shot, kept[p - 1]["end"])
            n = len(pairs)
            for q, (i, j) in enumerate(pairs):
                # the previous segment's last n entries are frames j: replace them by cross-fades into the new ones
                seq[len(seq) - n + q] = ("b", kept[p - 1]["files"][j], files[i], (q + 1) / (n + 1))
        if p > 0:
            joins.append(len(seq))
        spans.append({"segment": seg["k"], "id": seg["id"], "frames": f"{start}-{end}", "at": len(seq)})
        seq += [("f", f) for f in files[start:end + 1]]
    return seq, spans, joins


def _tile(img: np.ndarray, lines: list[tuple[str, tuple]]) -> np.ndarray:
    t = cv2.resize(img, TILE, interpolation=cv2.INTER_AREA)
    cv2.rectangle(t, (0, 0), (TILE[0], 8 + 18 * len(lines)), (255, 255, 255), -1)
    for r, (text, col) in enumerate(lines):
        cv2.putText(t, text, (5, 20 + 18 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return t


def write_review(path: Path, tail: list[Path], cands: list[dict], start: int, kept_id: str, fps: float) -> None:
    """Candidates side by side; each plays the previous segment's last frames, then the candidate from `start`."""
    streams = []
    for c in cands:
        files = list(tail) + c["files"][start:]
        lab = [(f"seed {c['seed']}  score {c['scores']['total']:.2f}", (0, 0, 0)),
               ("KEPT" if c["id"] == kept_id else "", (200, 0, 0))]
        streams.append((files, lab, len(tail)))
    n = max(len(s[0]) for s in streams)
    frames = []
    for i in range(n):
        row = []
        for files, lab, nt in streams:
            f = files[min(i, len(files) - 1)]
            extra = [("previous segment", (120, 120, 120))] if i < nt else [("new", (0, 120, 0))]
            row.append(_tile(read_rgb(f), lab + extra))
        frames.append(np.hstack(row))
    write_video(path, frames, fps=fps, crf=18)


# ---- opening with an existing clip (svi) ----

ENCODE_FRAMES = 17        # 1 + 16: the last latent (= the last 4 frames) gets 12 frames of causal lead-in


def encode_tail(files: list[Path], out: Path, server: str, name: str) -> Path:
    """VAE-encode the last frames of a clip in ComfyUI and save the latent: SVI continues from its last latent.
    (A rendered segment saves its sampled latent; an existing clip has none, so it is re-encoded with the same VAE.)"""
    from animate.infer.comfy_client import ComfyClient, ComfyError
    from animate.infer.workflow import load_template, node_by_title
    vae_name = node_by_title(load_template(WORKFLOWS["svi"]), "VAE")[1]["inputs"]["vae_name"]
    client = ComfyClient(server)
    client.wait_ready()
    wf: dict = {"1": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}, "_meta": {"title": "VAE"}}}
    src = None
    for i, f in enumerate(files):
        up = out.parent / f"{name}_firstclip_tail{i:02d}.png"       # unique: ComfyUI's input folder is shared
        if not up.exists():
            shutil.copyfile(f, up)
        lid = str(10 + 2 * i)
        wf[lid] = {"class_type": "LoadImage", "inputs": {"image": client.upload_image(up)},
                   "_meta": {"title": f"Tail {i}"}}
        if src is None:
            src = [lid, 0]
        else:
            bid = str(11 + 2 * i)
            wf[bid] = {"class_type": "ImageBatch", "inputs": {"image1": src, "image2": [lid, 0]},
                       "_meta": {"title": f"Tail Batch {i}"}}
            src = [bid, 0]
    wf["2"] = {"class_type": "VAEEncode", "inputs": {"pixels": src, "vae": ["1", 0]}, "_meta": {"title": "Encode"}}
    wf["3"] = {"class_type": "SaveLatent", "inputs": {"samples": ["2", 0],
               "filename_prefix": f"animate/longtake/{name}/firstclip"}, "_meta": {"title": "Save Latent"}}
    hist = client.wait(client.queue(wf))
    lat = client.output_files(hist, "3")
    if not lat:
        raise ComfyError("encoding the first clip saved no latent")
    return client.download(lat[0], out)


def first_clip_segment(shot: dict, out_root: Path, name: str, size: tuple[int, int], server: str | None,
                       assemble_only: bool) -> tuple[Path, list[Path]]:
    """Segment 1 = an existing clip (e.g. the best hand-made take): its frames, plus the latent of its last frames."""
    clip = Path(shot["first_clip"])
    d = out_root / f"seg01_firstclip_{hashlib.sha1(str(clip).encode()).hexdigest()[:6]}"
    fdir = d / "frames"
    if not (fdir.is_dir() and any(fdir.glob("*.png"))):
        fdir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(read_frames(clip)):
            if (f.shape[1], f.shape[0]) != size:
                f = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(fdir / f"{i:05d}.png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    files = sorted(fdir.glob("*.png"))
    lat = d / f"{name}-firstclip.latent"
    if not lat.exists():
        if assemble_only or not server:
            raise SystemExit(f"{clip}: its latent isn't encoded yet; run with a ComfyUI server")
        encode_tail(files[-ENCODE_FRAMES:], lat, server, name)
    return d, files


# ---- dynamic anchor: a new anchor per segment from a pool of approved clips (svi) ----

def load_pool(entries: list[str], size: tuple[int, int], skip: int) -> list[tuple[Path, int, np.ndarray]]:
    """(clip, frame index, small grayscale frame) for every frame (after `skip`) of every clip matching `entries`
    (paths or glob patterns; video files). Only small copies are kept; the chosen frame is re-read at full size."""
    import glob as _glob
    files: list[Path] = []
    for e in entries:
        hits = sorted(_glob.glob(str(e))) if any(ch in str(e) for ch in "*?[") else [str(e)]
        files += [Path(h) for h in hits if Path(h).is_file()]
    if not files:
        raise SystemExit(f"anchor_pool: no clips found for {entries}")
    pool = []
    for f in files:
        cap = cv2.VideoCapture(str(f))
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i >= skip:
                g = cv2.cvtColor(cv2.resize(fr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                pool.append((f, i, cv2.resize(g, _small_size(g), interpolation=cv2.INTER_AREA).astype(np.float32)))
            i += 1
    log.info("anchor pool: %d frames from %d clips", len(pool), len(files))
    return pool


def pose_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Whole frame + extra weight on the head and torso band (rows 20-65%): the face is what must match."""
    h = a.shape[0]
    band = slice(int(0.2 * h), int(0.65 * h))
    return float(0.5 * np.abs(a - b).mean() + np.abs(a[band] - b[band]).mean())


def pick_anchor(pool: list, target: np.ndarray, size: tuple[int, int], out: Path) -> dict:
    """The pool frame closest in pose to `target` (the previous segment's last frame), written to `out`."""
    d = [pose_distance(p[2], target) for p in pool]
    k = int(np.argmin(d))
    clip, idx, small = pool[k]
    if not out.exists():
        cap = cv2.VideoCapture(str(clip))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        if not ok:
            raise SystemExit(f"anchor_pool: can't read frame {idx} of {clip}")
        cv2.imwrite(str(out), cv2.resize(fr, size, interpolation=cv2.INTER_AREA))
    return {"clip": str(clip), "frame": idx, "distance": round(d[k], 2), "file": str(out), "small": small}


# ---- main ----

def run(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    shot = load_shot(args.shot)
    if getattr(args, "segments", None):
        shot["segments"] = int(args.segments)
    mode_cfg = {**cfg["modes"][shot["mode"]], **{k: shot[k] for k in OVERRIDES if shot.get(k) is not None}}
    method = shot["method"]
    name = run_batch.safe_id(shot["name"])
    batch = f"longtake/{name}"
    out_root = Path(cfg["paths"]["outputs"]) / batch
    wcfg = copy.deepcopy(cfg)
    wcfg["comfy"]["workflow"] = WORKFLOWS[method]
    size = (int(shot["width"]), int(shot["height"]))
    fps = float(cfg["defaults"]["fps"])
    # One prompt per segment, cycling (SVI's "prompt stream"); a single prompt = the same for every segment.
    seg_prompts = [full_prompt(p, cfg.get("trigger", "")) for p in shot["prompts"]]
    sig = _sig(shot, mode_cfg)

    if args.dry_run:
        log.info("%s: method %s, %d segments x %d seeds, settings %s, workflow %s", name, method, shot["segments"],
                 shot["seeds_per_segment"], mode_cfg, WORKFLOWS[method])
        return {"shot": shot, "settings": mode_cfg}

    # Inputs get unique names: ComfyUI's input folder is shared by every job on /scratch.
    (out_root / "inputs").mkdir(parents=True, exist_ok=True)
    src = Path(shot["image"])
    drawing = out_root / "inputs" / f"{name}_drawing{src.suffix.lower()}"
    if not drawing.exists():
        shutil.copyfile(src, drawing)
    anchor = drawing
    if shot.get("anchor"):
        a = Path(shot["anchor"])
        anchor = out_root / "inputs" / f"{name}_anchor{a.suffix.lower()}"
        if not anchor.exists():
            shutil.copyfile(a, anchor)
    anchor_view = prepare_like_comfy(anchor, size, out_root / "inputs" / "anchor_as_model_sees_it.png")
    anchor_small = small_frames([anchor_view])[0]
    pool = load_pool(shot["anchor_pool"], size, int(shot["anchor_skip"])) if shot.get("anchor_pool") else None

    ref, ref_note = None, "kept segment 1"
    if shot.get("reference_clip"):
        rp = Path(shot["reference_clip"])
        if rp.exists():
            rf = [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in read_frames(rp)]
            ref, ref_note = clip_stats(rf[10:]), str(rp)
        else:
            log.warning("reference_clip %s not found: using the kept segment 1 as the reference", rp)
            ref_note = f"kept segment 1 ({rp} not found)"

    if not args.assemble_only and method == "svi":
        from animate.infer.comfy_client import ComfyClient
        client = ComfyClient(args.server or cfg["comfy"]["server"])
        client.wait_ready()
        if not client.has_node("WanImageToVideoSVIPro"):
            raise SystemExit("ComfyUI has no WanImageToVideoSVIPro node: install KJNodes (bash slurm/setup_svi.sh)")

    manifest = {"shot": shot, "settings": mode_cfg, "workflow": WORKFLOWS[method], "prompts": seg_prompts,
                "reference": {"source": ref_note, **(ref or {})}, "segments": []}
    kept: list[dict] = []
    lineage: list[int] = []
    for k in range(1, int(shot["segments"]) + 1):
        if k == 1 and shot.get("first_clip"):
            d, files = first_clip_segment(shot, out_root, name, size, args.server or cfg["comfy"]["server"],
                                          args.assemble_only)
            start = int(shot["start_trim"])
            if ref is None:
                ref = clip_stats(files[max(start, 10):])
                manifest["reference"].update(ref)
            manifest["segments"].append({"segment": 1, "kept": d.name, "seed": 0, "start": start,
                                         "picked_by": "first_clip", "first_clip": str(shot["first_clip"]),
                                         "candidates": [{"id": d.name, "seed": 0,
                                                         "scores": score(clip_stats(files[start:]), ref, None)}]})
            kept.append({"id": d.name, "seed": 0, "dir": d, "files": files, "small": small_frames(files), "k": 1,
                         "start": start, "end": len(files) - 1})
            lineage.append(0)
            log.info("segment 1: the existing clip %s (%d frames)", shot["first_clip"], len(files))
            continue
        job0 = base_job(shot, mode_cfg, seg_prompts[(k - 1) % len(seg_prompts)])
        rec: dict = {"segment": k, "prompt": (k - 1) % len(seg_prompts) + 1}
        if k == 1:
            job0["image"] = str(anchor if method == "svi" else drawing)
            start = int(shot["start_trim"])
        else:
            prev = kept[-1]
            if method == "svi":
                h = len(prev["files"]) - 1             # latents continue from the very end
                lat = sorted(prev["dir"].glob("*.latent"))
                if not lat:
                    raise FileNotFoundError(f"{prev['dir']}: no saved latent to continue from")
                seg_anchor = anchor
                if pool:
                    pa = pick_anchor(pool, prev["small"][-1], size,
                                     out_root / "inputs" / f"{name}_{prev['id']}_anchor.png")
                    seg_anchor, anchor_small = Path(pa["file"]), pa["small"]
                    rec["anchor"] = {k_: v for k_, v in pa.items() if k_ != "small"}
                job0.update(image=str(seg_anchor), prev_latent=str(lat[0]))
                rec["prev_latent"] = lat[0].name
            else:
                n = int(shot["context_frames"])
                h = pick_handoff(prev["small"], int(shot["handoff_window"]), n)
                ctx = []
                for i, f in enumerate(prev["files"][h - n + 1:h + 1]):
                    dst = out_root / "inputs" / f"{name}_{prev['id']}_h{h}_c{i}.png"
                    if not dst.exists():
                        shutil.copyfile(f, dst)
                    ctx.append(str(dst))
                job0["image"] = ctx[0]
                if n > 1:
                    job0["context_images"] = ctx
                rec["context_frames"] = f"{h - n + 1}-{h} of {prev['id']}"
            prev["end"] = h
            rec["handoff_from_previous"] = h
            start = new_start(shot)
        seeds = seeds_for(shot, k)
        jobs = [{**job0, "id": cand_id(k, lineage, s, sig), "seed": s} for s in seeds]
        if not args.assemble_only:
            run_batch.run(wcfg, jobs, batch, server=args.server)
        cands = []
        for j in jobs:
            d = out_root / j["id"]
            if not run_batch.is_done(d):
                if args.assemble_only and k in shot["picks"] and shot["picks"][k] == j["seed"]:
                    raise SystemExit(f"segment {k}: picked seed {j['seed']} is not rendered yet; run without "
                                     "--assemble-only")
                log.warning("segment %d seed %d: not rendered or failed (%s)", k, j["seed"], d / "job.json")
                continue
            files = _frames(d)
            small = small_frames(files)
            cont = continuity(kept[-1]["small"], kept[-1]["end"], small, start) if k > 1 else None
            st = clip_stats(files[start:])
            c = {"id": j["id"], "seed": j["seed"], "dir": d, "files": files, "small": small,
                 "scores": score(st, ref, cont)}
            if cont:
                c["scores"]["join"] = cont
            if method == "svi" and k > 1:
                c["overlap_check"] = overlap_check(small, kept[-1]["small"], anchor_small, start + 4)
            cands.append(c)
        if not cands:
            raise SystemExit(f"segment {k}: no candidate rendered; see the job.json files in {out_root}")
        if k in shot["picks"]:
            best = next(c for c in cands if c["seed"] == shot["picks"][k])
            rec["picked_by"] = "artist"
        else:
            best = min(cands, key=lambda c: c["scores"]["total"])
            rec["picked_by"] = "score"
        best.update(k=k, start=start, end=len(best["files"]) - 1)
        if k == 1 and ref is None:
            ref = clip_stats(best["files"][max(start, 10):])
            manifest["reference"].update(ref)
            for c in cands:                      # re-score segment 1 against itself for the record
                c["scores"] = score(clip_stats(c["files"][start:]), ref, None)
        tail = kept[-1]["files"][:kept[-1]["end"] + 1][-int(shot["review_tail"]):] if kept else []
        write_review(out_root / f"review_seg{k:02d}.mp4", tail, cands, start, best["id"], fps)
        rec.update(kept=best["id"], seed=best["seed"], start=start,
                   candidates=[{"id": c["id"], "seed": c["seed"], "scores": c["scores"],
                                **({"overlap_check": c["overlap_check"]} if "overlap_check" in c else {})}
                               for c in cands])
        manifest["segments"].append(rec)
        kept.append(best)
        lineage.append(best["seed"])
        log.info("segment %d: kept seed %d (%s) | %s", k, best["seed"], rec["picked_by"],
                 "  ".join(f"seed {c['seed']}: total {c['scores']['total']:.2f} style {c['scores']['style']:.2f} "
                           f"cont {c['scores']['continuity']:.2f} pos {c['scores']['position']:.2f} "
                           f"page {c['scores']['off_page']:.2f}" for c in cands))
        (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str))

    seq, spans, joins = assemble(shot, kept)
    write_video(out_root / "long_take.mp4", _Seq(seq), fps=fps, crf=14)
    jc = int(shot["join_context"])
    jent, jlab = [], []
    for q, at in enumerate(joins):
        for i in range(max(0, at - jc), min(len(seq), at + jc)):
            jent.append(seq[i])
            jlab.append(f"join {q + 1}->{q + 2}: {'before' if i < at else 'after'}")
    if jent:
        write_video(out_root / "joins.mp4", _Seq(jent, jlab), fps=fps, crf=16)
    manifest.update(frames=len(seq), seconds=round(len(seq) / fps, 1), spans=spans, joins_at=joins)
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str))
    log.info("long take: %d segments, %d frames = %.1f s -> %s", len(kept), len(seq), len(seq) / fps,
             out_root / "long_take.mp4")
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shot", required=True)
    ap.add_argument("--config", default="configs/infer_wan22.yaml")
    ap.add_argument("--server", default=None)
    ap.add_argument("--segments", type=int, default=None, help="override the shot's segment count (extend a take)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--assemble-only", action="store_true",
                    help="no rendering: re-score and re-assemble from finished segments (e.g. after changing picks)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args)


if __name__ == "__main__":
    main()
