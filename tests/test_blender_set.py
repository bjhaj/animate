from pathlib import Path

import cv2
import numpy as np
import pytest

from animate.common.config import load_config
from animate.common.video import read_video
from animate.data_prep import blender_set as bs

CFG = Path(__file__).resolve().parents[1] / "configs" / "blender_set.yaml"


@pytest.fixture
def cfg(tmp_path):
    mix = tmp_path / "mixamo"
    mix.mkdir()
    c = load_config(CFG, {"out_root": str(tmp_path / "sets"), "mixamo_dir": str(mix)})
    for f in {m["file"] for m in c["motions"] if m.get("file")} | {c["coded_base"]}:
        (mix / bs.fbx_name(c, f)).write_bytes(b"fbx")
    return c


def test_sample_jobs_deterministic_and_split_by_motion(cfg):
    a, b = bs.sample_jobs(cfg), bs.sample_jobs(cfg)
    assert a == b
    assert len(a) == sum(m["clips"] for m in cfg["motions"])
    held = {m["file"] for m in cfg["motions"] if m.get("holdout")}
    assert all((j["split"] == "val") == (j["motion"] in held) for j in a)
    assert [j["index"] for j in a] == list(range(len(a)))
    sides = {j["params"]["cam_az"] > 0 for j in a}
    assert sides == {True, False}                       # both facings
    for j in a:
        p = j["params"]
        assert 25 <= abs(p["cam_az"]) <= 60 and 1.6 <= p["line"] <= 2.4 and p["rough"] == 0
        assert "baazink" not in j["caption"]
        assert j["caption"].startswith({"bare": "black ink drawing, a bald old man",
                                        "face": "black ink drawing, a hooded old man"}[p["head"]])
        assert ("facing left" in j["caption"]) == (p["cam_az"] > 0)
        if j["motion"].startswith("coded:"):
            assert j["fbx"] == bs.fbx_name(cfg, cfg["coded_base"]) and p["coded"] == j["motion"][6:]
            lo, hi = (cfg["coded"][p["coded"]].get("modes", {}).get(p["coded_mode"])
                      or cfg["coded"][p["coded"]]["amp"])
            assert lo <= p["coded_amp"] <= hi
            if p["coded_pattern"] == "return":           # the way back fits in the 2 s clip
                assert p["coded_delay"] + 2 * p["coded_rise"] + p["coded_hold"] <= bs.CLIP_S + 1e-6
        else:
            assert "coded" not in p and j["fbx"] == bs.fbx_name(cfg, j["motion"])
    coded = [j for j in a if j["motion"].startswith("coded:")]
    assert {j["params"]["coded"] for j in coded} == {m["coded"] for m in cfg["motions"] if m.get("coded")}


def test_sample_writes_set_and_argv(cfg, capsys):
    jobs_path = bs.sample(cfg)
    sdir = jobs_path.parent
    with pytest.raises(SystemExit):
        bs.sample(cfg)                                  # never overwrite a set renders depend on
    bs.main(["argv", "--set", str(sdir), "--index", "1"])
    argv = capsys.readouterr().out.split("\n")
    assert argv[argv.index("--fbx") + 1].endswith(".fbx")
    assert argv[argv.index("--out") + 1] == str(sdir / "renders" / f"{cfg['name']}_0001")
    assert "--start-frac" in argv and "--cam-az" in argv and "--loop" in argv
    jobs = bs.sample_jobs(cfg)
    c = next(j for j in jobs if j["motion"].startswith("coded:"))
    bs.main(["argv", "--set", str(sdir), "--index", str(c["index"])])
    argv = capsys.readouterr().out.split("\n")
    assert argv[argv.index("--coded") + 1] == c["params"]["coded"] and "--coded-amp" in argv
    assert argv[argv.index("--fbx") + 1].endswith(bs.fbx_name(cfg, cfg["coded_base"]))
    assert argv[argv.index("--head") + 1] in ("bare", "face")
    pilot = bs.pilot_indices(jobs, 2)
    assert len(pilot) == 2 * len(cfg["motions"]) and len(set(pilot)) == len(pilot)


def test_coded_captions():
    p = {"coded": "elbow", "coded_side": "L", "coded_mode": "extend", "coded_pattern": "return"}
    assert bs.coded_action(p) == "lowers his left forearm, straightening the arm, then brings it back up"
    p = {"coded": "arm_raise", "coded_side": "B", "coded_mode": "side", "coded_pattern": "return"}
    assert bs.coded_action(p) == "raises both arms out to the side, then lowers them again"
    p = {"coded": "head_turn", "coded_side": "R", "coded_mode": "forward", "coded_pattern": "go"}
    assert bs.coded_action(p) == "turns his head to his right"


def test_sample_rejects_missing_fbx(cfg):
    (Path(cfg["mixamo_dir"]) / bs.fbx_name(cfg, next(m["file"] for m in cfg["motions"] if m.get("file")))).unlink()
    with pytest.raises(SystemExit, match="missing FBX"):
        bs.sample(cfg)


def test_finish_composites_on_white_and_collect(cfg, capsys):
    cfg = {**cfg, "frames": 5}
    sdir = bs.sample(cfg).parent
    job = bs.sample_jobs(cfg)[0]
    fdir = sdir / "renders" / job["id"] / "frames"
    fdir.mkdir(parents=True)
    for k in range(5):
        im = np.zeros((64, 48, 4), np.uint8)            # transparent background
        im[20:40, 10:30] = (0, 0, 0, 255)               # opaque black ink
        cv2.imwrite(str(fdir / f"{k:05d}.png"), im)
    path = bs.finish(sdir, 0)
    assert path == sdir / "train" / f"{job['id']}.mp4"
    assert path.with_suffix(".txt").read_text() == job["caption"]
    v = read_video(path)
    assert len(v) == 5 and v[0][2, 2].mean() > 240 and v[0][30, 20].mean() < 30
    capsys.readouterr()
    bs.main(["argv", "--set", str(sdir), "--index", "0", "--skip-done"])
    assert capsys.readouterr().out == ""
    missing = bs.collect(sdir, sheet=True)
    assert 0 not in missing and len(missing) == len(bs.sample_jobs(cfg)) - 1
    assert job["split"] == "train"
    assert (sdir / "sheet.png").is_file() and len((sdir / "clips.jsonl").read_text().splitlines()) == 1


def test_finish_rejects_clips_whose_cloak_slipped(cfg, capsys):
    import json
    cfg = {**cfg, "frames": 5, "qa_max_cloak_slip_m": 0.10}   # automatic rejection is opt-in
    sdir = bs.sample(cfg).parent
    jobs = bs.sample_jobs(cfg)
    for idx, slip in ((0, 0.04), (1, 0.31)):
        rdir = sdir / "renders" / jobs[idx]["id"]
        (rdir / "frames").mkdir(parents=True)
        for k in range(5):
            cv2.imwrite(str(rdir / "frames" / f"{k:05d}.png"), np.zeros((64, 48, 4), np.uint8))
        (rdir / "params.json").write_text(json.dumps({"qa": {"cloak_slip_max_m": slip}}))
    assert bs.finish(sdir, 0) == bs.clip_path(sdir, jobs[0])              # within the limit: training clip
    bad = bs.finish(sdir, 1)
    assert bad == bs.rejected_path(sdir, jobs[1]) and not bs.clip_path(sdir, jobs[1]).exists()
    assert "0.31" in bad.with_suffix(".why").read_text()
    capsys.readouterr()
    bs.main(["argv", "--set", str(sdir), "--index", "1", "--skip-done"])   # rejected clips aren't re-rendered
    assert capsys.readouterr().out == ""
    missing = bs.collect(sdir, sheet=False)
    assert 0 not in missing and 1 not in missing
    assert "rejected by QA (1" in capsys.readouterr().out


def test_manual_reject_moves_clip_out_of_training(cfg, capsys):
    cfg = {**cfg, "frames": 5}
    sdir = bs.sample(cfg).parent
    job = bs.sample_jobs(cfg)[0]
    fdir = sdir / "renders" / job["id"] / "frames"
    fdir.mkdir(parents=True)
    for k in range(5):
        cv2.imwrite(str(fdir / f"{k:05d}.png"), np.zeros((64, 48, 4), np.uint8))
    assert bs.finish(sdir, 0) == bs.clip_path(sdir, job)     # no automatic rejection by default
    bs.main(["reject", "--set", str(sdir), "--index", "0", "--why", "cloak off"])
    assert not bs.clip_path(sdir, job).exists() and bs.rejected_path(sdir, job).is_file()
    assert bs.rejected_path(sdir, job).with_suffix(".why").read_text().strip() == "cloak off"
    capsys.readouterr()
    bs.main(["argv", "--set", str(sdir), "--index", "0", "--skip-done"])
    assert capsys.readouterr().out == ""
