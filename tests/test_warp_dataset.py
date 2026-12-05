import sys

import numpy as np
import pytest

from animate.common.jsonl import read_jsonl
from animate.common.video import probe, read_video
from animate.data_prep.build_dataset import dataset_toml, make_caption
from animate.data_prep.normalize import fit_canvas
from animate.data_prep.warp_clips import MOTIONS, check_frames, make_clip, sample_motions

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


@pytest.fixture
def canvas(drawing):
    return fit_canvas(drawing, (832, 480), "landscape")


@pytest.mark.parametrize("motion", MOTIONS)
def test_clip_properties(canvas, motion):
    rng = np.random.default_rng(1)
    clip = make_clip(canvas, 17, motion, rng)
    assert len(clip.frames) == 17
    assert np.array_equal(clip.frames[0], canvas)  # I2V conditions on frame 0: must be exact
    for f in clip.frames:
        assert f.shape == canvas.shape and f.dtype == np.float32
        assert f.min() >= 0 and f.max() <= 1
        # Corners stay white: no black borders pulled in from outside the canvas.
        assert min(f[0, 0], f[0, -1], f[-1, 0], f[-1, -1]) > 0.99
    diffs = [np.abs(clip.frames[i] - canvas).mean() for i in range(1, 17)]
    assert max(diffs) > 1e-4, "clip should move"
    # Gentle: ink amount is roughly preserved in every frame (no smearing / loss).
    ink0 = (canvas < 0.5).mean()
    for f in clip.frames:
        assert (f < 0.5).mean() == pytest.approx(ink0, rel=0.25)
    assert clip.description


@pytest.mark.parametrize("motion", ["pan", "breathe", "combo"])
def test_boil_on_top_keeps_underlying_motion(canvas, motion):
    plain = make_clip(canvas, 17, motion, np.random.default_rng(5))
    boiled = make_clip(canvas, 17, motion, np.random.default_rng(5), boil=2.0, boil_rng=np.random.default_rng(9))
    assert np.array_equal(boiled.frames[0], canvas)  # frame 0 stays the exact drawing
    assert {k: v for k, v in boiled.params.items() if not k.startswith("boil")} == plain.params  # same motion
    assert boiled.description == plain.description + ", hand-drawn line boil"
    assert 1.2 <= boiled.params["boil_px"] <= 2.4 and boiled.params["boil_hold"] in (2, 3)
    assert max(np.abs(b - p).mean() for b, p in zip(boiled.frames[1:], plain.frames[1:], strict=True)) > 1e-3
    ink0 = (canvas < 0.5).mean()
    assert all((f < 0.5).mean() == pytest.approx(ink0, rel=0.25) for f in boiled.frames)


def test_boil_dataset_config(root):
    from animate.common.config import load_config
    cfg = load_config("configs/train_debug_boil.yaml")
    assert cfg["run_id"] == "wan22_debug_boil" and cfg["data"]["boil_all"] == 2.0
    assert cfg["data"]["frames"] == 17 and cfg["train"]["max_train_steps"] == 100  # same as wan22_debug
    assert load_config("configs/train_debug.yaml")["data"]["boil_all"] == 0.0


def test_frame_count_rule():
    for n in (5, 9, 33, 81):
        check_frames(n)
    for n in (4, 16, 32, 80):
        with pytest.raises(ValueError):
            check_frames(n)


def test_sample_motions_distinct():
    rng = np.random.default_rng(0)
    m = sample_motions(4, {"pan": 1, "zoom": 1, "sway": 1, "breathe": 1, "rotate": 0}, rng)
    assert len(set(m)) == 4 and "rotate" not in m


def test_caption_and_toml():
    assert make_caption("{trigger}, black ink drawing, {caption}, {motion}", trigger="baazink style",
                        caption="", motion="") == "baazink style, black ink drawing"
    t = dataset_toml({"resolution": [832, 480], "enable_bucket": True},
                     [{"video_directory": '/a/"b"', "target_frames": [33]}])
    parsed = tomllib.loads(t)
    assert parsed["general"]["resolution"] == [832, 480]
    assert parsed["datasets"][0]["video_directory"] == '/a/"b"'


def test_build_dataset(root, tmp_path):
    from conftest import synthetic_drawing

    from animate.common.config import load_config
    from animate.common.images import write_gray
    from animate.common.jsonl import write_jsonl
    from animate.data_prep.build_dataset import build

    rows = []
    for i in range(3):
        p = write_gray(tmp_path / f"n{i}.png", fit_canvas(synthetic_drawing(seed=i), (832, 480), "landscape"))
        rows.append({"id": f"d{i}", "caption": "a figure" if i else "", "split": "train" if i < 2 else "val",
                     "normalized": {"480p": {"gray": str(p)}}})
    man = write_jsonl(tmp_path / "manifest.jsonl", rows)
    cfg = load_config("configs/train_debug.yaml", {"data": {"manifest": str(man), "frames": 9,
                                                            "clips_per_drawing": 2}})
    toml_path = build(cfg)
    parsed = tomllib.loads(toml_path.read_text())
    ds = parsed["datasets"][0]
    assert ds["target_frames"] == [9]
    vids = sorted((toml_path.parent / "videos").glob("*.mp4"))
    assert len(vids) == 4  # 2 train drawings x 2 clips; val excluded
    info = probe(vids[0])
    assert (info["width"], info["height"], info["frames"]) == (832, 480, 9)
    cap = vids[0].with_suffix(".txt").read_text()
    assert cap.startswith(cfg["trigger"])
    frames = read_video(vids[0])
    assert frames[0].mean() > 200  # still mostly white paper after encoding


def test_build_blender_only_and_mixed(root, tmp_path):
    """L (drawings off, Blender clips only) and M (camera-move warp clips + Blender clips x2) dataset TOMLs."""
    from conftest import synthetic_drawing

    from animate.common.config import load_config
    from animate.common.images import write_gray
    from animate.common.jsonl import write_jsonl
    from animate.data_prep.build_dataset import build

    ink = tmp_path / "blender" / "train"
    ink.mkdir(parents=True)
    for i in range(3):
        (ink / f"c{i}.mp4").write_bytes(b"x")
        (ink / f"c{i}.txt").write_text("black ink drawing, a bald old man in a long cloak walks forward")
    rows = [{"id": f"d{i}", "caption": "a figure", "split": "train",
             "normalized": {"480p": {"gray": str(write_gray(tmp_path / f"n{i}.png",
                                                            fit_canvas(synthetic_drawing(seed=i), (832, 480), "landscape")))}}}
            for i in range(2)]
    man = write_jsonl(tmp_path / "manifest.jsonl", rows)
    extra = [{"video_directory": str(ink), "num_repeats": 2}]

    cfg = load_config("configs/train_L_ink.yaml", {"data": {"manifest": str(man), "extra_datasets": extra}})
    ds = tomllib.loads(build(cfg).read_text())["datasets"]
    assert len(ds) == 1 and ds[0]["video_directory"] == str(ink)
    assert ds[0]["target_frames"] == [33] and ds[0]["frame_extraction"] == "head" and ds[0]["num_repeats"] == 2

    cfg = load_config("configs/train_M_mixed.yaml", {"data": {"manifest": str(man), "extra_datasets": extra,
                                                              "frames": 9, "clips_per_drawing": 3}})
    toml_path = build(cfg)
    ds = tomllib.loads(toml_path.read_text())["datasets"]
    assert len(ds) == 2 and ds[1]["video_directory"] == str(ink) and ds[1]["target_frames"] == [9]
    motions = [r["motion"] for r in read_jsonl(toml_path.parent / "clips.jsonl")]
    assert len(motions) == 6 and set(motions) <= {"pan", "rotate", "zoom"}   # camera moves only
