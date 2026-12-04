import json
from pathlib import Path

import numpy as np
import pytest

from animate.common.config import load_config
from animate.common.images import write_gray, write_rgb
from animate.common.jsonl import write_json, write_jsonl
from animate.common.video import write_video
from animate.evaluation import blind_rank, compare, run_eval
from animate.evaluation import metrics as M
from animate.train import train, val_renders


def test_train_commands(root):
    cfg = load_config("configs/train_main.yaml", {"train": {"num_processes": 2, "blocks_to_swap": 8}})
    lat, te = train.cache_commands(cfg)
    assert "wan_cache_latents.py" in lat[1] and "--i2v" in lat and "--clip" not in lat  # Wan 2.2: no CLIP
    assert "--t5" in te
    cmd = train.train_command(cfg)
    s = " ".join(cmd)
    for flag in ("--task i2v-A14B", "--min_timestep 0", "--max_timestep 900", "--preserve_distribution_shape",
                 "--discrete_flow_shift 3.0", "--network_dim 32", "--network_alpha 16", "--fp8_base",
                 "--gradient_checkpointing", "--blocks_to_swap 8", "--multi_gpu", "--num_processes 2",
                 "--save_every_n_steps 250", "--output_name wan22_lo_r32", "--mixed_precision fp16"):
        assert flag in s, flag
    assert cmd[cmd.index("--dit") + 1].endswith("wan2.2_i2v_low_noise_14B_fp16.safetensors")


def test_wan21_reference_config(root):
    cfg = load_config("configs/train_wan21_debug.yaml")
    lat, _ = train.cache_commands(cfg)
    assert "--clip" in lat and "--i2v" in lat
    s = " ".join(train.train_command(cfg))
    assert "--task i2v-14B" in s and "--max_timestep" not in s and "--mixed_precision bf16" in s


def test_train_dry_run_and_convert(root, capsys):
    train.main(["--config", "configs/train_debug.yaml", "--dry-run", "--steps", "cache,train"])
    out = capsys.readouterr().out
    assert out.count("[dry-run]") == 3
    rd = root / "runs" / "wan22_debug"
    assert (rd / "config.yaml").exists() and "accelerate launch" in (rd / "commands.sh").read_text()
    ck = rd / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    (ck / "wan22_debug-step00000050.safetensors").write_bytes(b"x")
    cfg = load_config("configs/train_debug.yaml")
    cmds = train.convert_commands(cfg)
    assert len(cmds) == 1 and cmds[0][-1] == "other"


def test_val_checkpoint_order(tmp_path):
    d = tmp_path / "loras" / "r"
    d.mkdir(parents=True)
    for n in ("r.safetensors", "r-step00000500.safetensors", "r-step00000250.safetensors"):
        (d / n).write_bytes(b"x")
    v = val_renders.checkpoint_variants(tmp_path / "loras", "r")
    assert [x["variant"] for x in v] == ["step000250", "step000500", "final"]
    assert v[0]["lora_name"] == "r/r-step00000250.safetensors"
    # --steps: numbered saves; the final save stands in for the last step only when it isn't saved by number
    assert [x["variant"] for x in val_renders.pick_steps(v, [500])] == ["step000500"]
    picked = val_renders.pick_steps(v, [250, 750])
    assert [x["variant"] for x in picked] == ["step000250", "step000750"]
    assert picked[1]["lora_name"] == "r/r.safetensors"
    with pytest.raises(SystemExit):
        val_renders.pick_steps(v, [300, 750])


def test_val_renders_jobs(root, tmp_path):
    from animate.common.images import write_gray
    from animate.common.jsonl import read_jsonl, write_jsonl

    loras = tmp_path / "loras" / "r"
    loras.mkdir(parents=True)
    for n in ("r-step00000500.safetensors", "r-step00001000.safetensors", "r.safetensors"):
        (loras / n).write_bytes(b"")
    rows = []
    for i in range(3):
        p = write_gray(tmp_path / f"v{i}.png", np.ones((832, 480), np.float32))
        rows.append({"id": f"v{i}", "split": "val", "normalized": {"480p": {"gray": str(p)}}})
    rows.append({"id": "t0", "split": "train", "normalized": {"480p": {"gray": str(p)}}})
    man = write_jsonl(tmp_path / "manifest.jsonl", rows)
    cfg_path = tmp_path / "infer.yaml"
    cfg_path.write_text(f"extends: {Path('configs/infer_wan22.yaml').resolve()}\npaths:\n  manifest: {man}\n")
    out = tmp_path / "jobs.jsonl"
    val_renders.main(["--config", str(cfg_path), "--run", "r", "--lora-dir", str(tmp_path / "loras"),
                      "--steps", "500,1000", "--mode", "explore", "--limit", "2", "--prompt-idx", "0,2",
                      "--seeds", "1,2", "--out", str(out)])
    jobs = list(read_jsonl(out))
    assert len(jobs) == 2 * 2 * 2 * 3  # drawings x prompts x seeds x (base + 2 checkpoints)
    assert {j["drawing"] for j in jobs} == {"v0", "v1"} and {j["prompt_index"] for j in jobs} == {0, 2}
    j = next(j for j in jobs if j["variant"] == "step001000" and j["prompt_index"] == 2 and j["seed"] == 2)
    assert j["id"] == "v0__p2__s2__step001000"
    assert j["lora_name"] == "r/r-step00001000.safetensors" and j["length"] == 81
    assert j["mode"] == "explore" and j["lightx2v"] is True and j["steps"] == 4 and j["cfg"] == 1.0
    assert next(j for j in jobs if j["variant"] == "base")["lora_name"] is None


def test_ckpt_compare(tmp_path):
    from animate.common.images import write_rgb
    from animate.train import ckpt_compare

    batch = tmp_path / "val_x"
    base_img = np.ones((64, 48, 3), np.float32)
    base_img[20:40, 10:30] = 0.0
    for variant, amp in (("base", 4), ("step000500", 2), ("step001000", 4)):
        d = batch / f"v0__p0__s1__{variant}"
        (d / "frames").mkdir(parents=True)
        for t in range(9):
            f = base_img.copy()
            f[20 + (t * amp) % 8: 24 + (t * amp) % 8, 32:40] = 0.0  # a moving block = figure motion
            write_rgb(d / "frames" / f"{t:05d}.png", f)
        (d / "job.json").write_text(json.dumps({"status": "ok", "drawing": "v0", "prompt_index": 0, "seed": 1,
                                                "variant": variant, "prompt": "p", "mode": "explore"}))
    res = ckpt_compare.analyse(batch, fps=8)
    g = res["groups"][0]
    assert [c["variant"] for c in g["clips"]] == ["base", "step000500", "step001000"]
    assert g["clips"][0]["motion_ratio"] == 1.0
    assert set(res["summary"]) == {"step000500", "step001000"}
    assert Path(g["side_by_side"]).exists()
    report = ckpt_compare.write_report(batch, res).read_text()
    assert "| step 1000 |" in report and "side_by_side/v0__p0__s1__explore.mp4" in report


def lines_image(width_px: int, size=(240, 320)) -> np.ndarray:
    img = np.ones(size, np.float32)
    for y in range(40, size[0] - 40, 40):
        img[y: y + width_px, 20: size[1] - 20] = 0.0  # exact width (cv2.line thickness isn't)
    return img


def test_stroke_width_estimate():
    for w in (3, 7):
        s = M.stroke_samples(lines_image(w))
        assert np.median(s["widths"]) == pytest.approx(w, abs=1.5)
    thin, thick = M.stroke_samples(lines_image(3)), M.stroke_samples(lines_image(9))
    assert M.stroke_distance(thin, thin)["width_w1"] < 0.01
    assert M.stroke_distance(thick, thin)["width_w1"] > 4


def test_flicker_drift_color():
    g = lines_image(3)
    assert M.flicker_raw([g, g, g]) == 0.0 and M.pixel_change([g, g]) == 0.0
    shifted = np.roll(g, 2, axis=0)
    assert M.flicker_raw([g, shifted]) > 0.3
    d = M.drift(np.linspace(0.9, 0.6, 20))
    assert d["slope"] == pytest.approx(-0.3, abs=1e-6) and d["delta"] < 0
    gray_rgb = np.repeat((g * 255).astype(np.uint8)[..., None], 3, axis=2)
    red = gray_rgb.copy()
    red[..., 0] = 255
    assert M.colorfulness(gray_rgb) < 1 < M.colorfulness(red)


def _fake_batch(root, tmp_path):
    """Two variants on two drawings: 'base' thickens its lines over time, 'lora' holds them."""
    rows = []
    for i in range(3):
        p = write_gray(tmp_path / f"c{i}.png", lines_image(3, (240, 320)))
        rows.append({"id": f"c{i}", "split": "train", "normalized": {"480p": {"gray": str(p)}}})
    write_jsonl(root / "data" / "manifest.jsonl", rows)
    bd = root / "outputs" / "evalb"
    for drawing in ("d0", "d1"):
        for variant in ("base", "lora"):
            jd = bd / f"{drawing}_{variant}"
            frames = []
            for t in range(9):
                w = 3 + (t if variant == "base" else 0)
                f = np.repeat((lines_image(w, (240, 320)) * 255).astype(np.uint8)[..., None], 3, axis=2)
                frames.append(f)
                write_rgb(jd / "frames" / f"{t:05d}.png", f)
            write_video(jd / "clip.mp4", frames)
            write_json(jd / "job.json", {"id": f"{drawing}_{variant}", "status": "ok", "variant": variant,
                                         "drawing": drawing, "prompt_index": 0, "seed": 1, "prompt": "p"})
    return bd


def test_run_eval_cpu(root, tmp_path, capsys):
    bd = _fake_batch(root, tmp_path)
    run_eval.main(["--batch-dir", str(bd), "--name", "t", "--cpu-only", "--set", "metrics.stroke_every=2"])
    out = root / "outputs" / "eval" / "t"
    md = (out / "summary.md").read_text()
    assert "| base |" in md and "| lora |" in md
    import csv
    paired = list(csv.DictReader(open(out / "paired.csv")))
    wd = next(p for p in paired if p["metric"] == "width_w1_drift")
    assert float(wd["win_rate"]) == 1.0  # lora holds line width; base thickens


def test_compare_and_blind_rank(root, tmp_path):
    bd = _fake_batch(root, tmp_path)
    compare.main(["--batch-dir", str(bd)])
    assert len(list((bd / "_compare").glob("*.mp4"))) == 2
    out = blind_rank.make([bd], tmp_path / "blind", seed=0)
    key = json.loads((out / "key.json").read_text())
    assert len(key) == 2 and (out / "index.html").read_text().count("<video") == 4
    # Pretend the artist always ranks lora first.
    res = {g: {L: ("1" if v == "lora" else "2") for L, v in k.items() if L != "group"} for g, k in key.items()}
    (tmp_path / "res.json").write_text(json.dumps(res))
    table = blind_rank.score(out, tmp_path / "res.json")
    assert list(table)[0] == "lora" and table["lora"]["ranked_first"] == 2


def test_accelerate_uses_repo_config():
    from animate.train import train

    assert train.ACCELERATE_CONFIG.is_file()
    assert "use_cpu: false" in train.ACCELERATE_CONFIG.read_text()


def test_timestep_range_flags(root):
    from pathlib import Path

    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "train_main.yaml")
    cmd = train.train_command(cfg)
    i = cmd.index("--max_timestep")
    assert cmd[i + 1] == "900" and "--preserve_distribution_shape" in cmd
    assert cmd[cmd.index("--min_timestep") + 1] == "0"


def test_camera_drift_vs_figure_motion():
    import cv2
    base = np.ones((240, 320), np.float32)
    cv2.rectangle(base, (40, 40), (120, 200), 0.0, 3)  # static "background" figure
    pan, arm = [], []
    for t in range(9):
        pan.append(np.roll(base, 2 * t, axis=1))  # whole image slides: camera move
        f = base.copy()
        cv2.line(f, (200, 120), (200 + 8 * t, 60), 0.0, 3)  # only an "arm" moves
        arm.append(f)
    assert abs(M.camera_drift(pan)[-1][0] - 16) < 1 and np.nanmax(M.residual_motion(pan)) < 0.01
    assert abs(M.camera_drift(arm)[-1][0]) < 1 and M.residual_motion(arm)[-1] > 0.005
