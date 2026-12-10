import json

import numpy as np
import pytest
from mock_comfy import MockComfy

from animate.common.images import write_gray
from animate.common.video import probe
from animate.infer.workflow import (
    build_prompt,
    load_template,
    set_start_frames,
    validate,
)

SVI = "comfy/workflows/wan22_svi_pro.api.json"
I2V = "comfy/workflows/wan22_i2v.api.json"


def _t(wf):
    return {n["_meta"]["title"]: (nid, n) for nid, n in wf.items()}


def test_svi_workflow_stacks_and_conditioning():
    tpl = load_template(SVI)
    params = {"image": "a.png", "prompt": "p", "negative": "n", "width": 480, "height": 832, "length": 81, "seed": 7,
              "lora_name": "s/S.safetensors", "lora_strength": 0.25, "lora2_name": "l/L.safetensors",
              "lora2_strength": 1.0, "svi_strength_high": 1.0, "svi_strength_low": 0.8, "motion_latent_count": 2,
              "prev_latent": "prev.latent", "lightx2v": True, "steps": 4, "lightx2v_strength": 0.7}
    wf = build_prompt(tpl, params)
    t = _t(wf)
    # high: UNET -> Lightx2v -> SVI -> sampling; low: UNET -> Lightx2v -> SVI -> S -> L -> sampling
    assert t["Model Sampling High"][1]["inputs"]["model"][0] == t["SVI High"][0]
    assert t["SVI High"][1]["inputs"]["model"][0] == t["Lightx2v High"][0]
    assert t["Model Sampling Low"][1]["inputs"]["model"][0] == t["LoRA 2"][0]
    assert t["LoRA 2"][1]["inputs"]["model"][0] == t["LoRA"][0]
    assert t["LoRA"][1]["inputs"]["model"][0] == t["SVI Low"][0]
    assert t["SVI Low"][1]["inputs"]["model"][0] == t["Lightx2v Low"][0]
    i2v = t["Image To Video"][1]
    assert i2v["class_type"] == "WanImageToVideoSVIPro" and "width" not in i2v["inputs"]
    assert i2v["inputs"]["motion_latent_count"] == 2 and i2v["inputs"]["prev_samples"][0] == t["Prev Latent"][0]
    assert t["Prev Latent"][1]["inputs"]["latent"] == "prev.latent"
    assert (t["Anchor Resize"][1]["inputs"]["width"], t["Anchor Resize"][1]["inputs"]["height"]) == (480, 832)
    assert t["SVI Low"][1]["inputs"]["strength_model"] == 0.8
    assert t["Lightx2v High"][1]["inputs"]["strength_model"] == 0.7
    assert t["Sampler High"][1]["inputs"]["end_at_step"] == 2
    # First segment: no previous latent -> node removed, nothing to continue from.
    wf0 = build_prompt(tpl, {**params, "prev_latent": None})
    t0 = _t(wf0)
    assert "Prev Latent" not in t0 and "prev_samples" not in t0["Image To Video"][1]["inputs"]
    assert t0["Image To Video"][1]["inputs"]["motion_latent_count"] == 0
    validate(wf0)


def test_set_start_frames_batches_context():
    wf = build_prompt(load_template(I2V), {"image": "x.png", "prompt": "p", "lora_name": None})
    wf5 = set_start_frames(wf, [f"c{i}.png" for i in range(5)])
    validate(wf5)
    t = _t(wf5)
    loads = [n for n in wf5.values() if n["class_type"] == "LoadImage"]
    batches = [n for n in wf5.values() if n["class_type"] == "ImageBatch"]
    assert len(loads) == 5 and len(batches) == 4
    assert t["Start Image"][1]["inputs"]["image"] == "c0.png" and t["Start Image 5"][1]["inputs"]["image"] == "c4.png"
    assert t["Image To Video"][1]["inputs"]["start_image"][0] == t["Start Image Batch 5"][0]
    # order: ((((c0, c1), c2), c3), c4)
    assert t["Start Image Batch 2"][1]["inputs"]["image1"][0] == t["Start Image"][0]
    assert set_start_frames(wf, ["one.png"])["9"]["inputs"]["image"] == "one.png"


def test_join_geometry():
    from animate.infer import longtake as lt
    base = {"method": "multi", "context_frames": 5, "motion_latent_count": 1, "svi_trim": None}
    assert lt.new_start(base) == 5 and lt.overlap_pairs(base, 80) == [(i, 76 + i) for i in range(5)]
    svi = {**base, "method": "svi"}
    assert lt.new_start(svi) == 5 and lt.overlap_pairs(svi, 80) == [(1, 77), (2, 78), (3, 79), (4, 80)]
    assert lt.new_start({**svi, "motion_latent_count": 2}) == 9
    assert lt.new_start({**base, "method": "single", "context_frames": 1}) == 1


def test_handoff_and_continuity_on_synthetic_walk():
    from test_infer import _gait

    from animate.infer import longtake as lt
    a = _gait(81, 0, period=64)
    # a 'pause' at frames 78-80 (no motion): the handoff should be taken before it
    a[78:] = a[77]
    h = lt.pick_handoff(a, window=8, n_ctx=1)
    assert 73 <= h <= 77
    b = _gait(13, h + 1, period=64)             # continues exactly one step after frame h
    c = lt.continuity(a, h, b, 0)
    assert c["jump"] < 1.5 and c["cost"] < 0.6
    bad = lt.continuity(a, h, _gait(13, h + 9, period=64), 0)   # jumps 8 steps ahead
    assert bad["cost"] > c["cost"] + 0.5


def _shot(tmp_path, img, **kw):
    lines = {"name": "t_take", "image": str(img), "segments": 3, "seeds_per_segment": 2, "length": 13,
             "prompts": ["he walks on"], "lora": {"name": "s/S.safetensors", "strength": 0.25},
             "lora2": {"name": "l/L.safetensors", "strength": 1.0}, "review_tail": 4, "join_context": 3, **kw}
    p = tmp_path / f"{lines['name']}.yaml"
    import yaml
    p.write_text(yaml.safe_dump(lines))
    return p


def _drawing(tmp_path):
    from conftest import synthetic_drawing
    img = tmp_path / "d.png"
    write_gray(img, synthetic_drawing(700, 500))
    return img


def _run(shot, server, **kw):
    from animate.infer import longtake as lt
    ns = dict(shot=str(shot), config="configs/infer_wan22.yaml", server=server, dry_run=False, assemble_only=False,
              segments=None)
    ns.update(kw)
    return lt.run(lt.argparse.Namespace(**ns))


@pytest.mark.parametrize("method,extra", [("single", {"handoff_window": 4}), ("multi", {"context_frames": 5}),
                                         ("svi", {"motion_latent_count": 1})])
def test_longtake_through_mock(root, tmp_path, method, extra):
    img = _drawing(tmp_path)
    shot = _shot(tmp_path, img, name=f"t_{method}", method=method, **extra)
    with MockComfy() as mc:
        man = _run(shot, mc.url)
        sent = [_t(p) for p in mc.prompts.values()]
        assert len(sent) == 6
        seeds = sorted(s["Sampler High"][1]["inputs"]["noise_seed"] for s in sent)
        assert seeds == [1, 2, 101, 102, 201, 202]
        assert all(s["LoRA"][1]["inputs"]["strength_model"] == 0.25 and s["LoRA 2"][1]["inputs"]["strength_model"] == 1.0
                   for s in sent)
        later = [s for s in sent if s["Sampler High"][1]["inputs"]["noise_seed"] > 100]
        if method == "svi":
            assert all(s["Image To Video"][1]["class_type"] == "WanImageToVideoSVIPro" for s in sent)
            assert all("Prev Latent" in s and s["Image To Video"][1]["inputs"]["motion_latent_count"] == 1
                       for s in later)
            assert all(s["SVI High"][1]["inputs"]["strength_model"] == 1.0 for s in sent)
            assert all("overlap_check" in c for seg in man["segments"][1:] for c in seg["candidates"])
        elif method == "multi":
            assert all(sum(n["class_type"] == "LoadImage" for _, n in s.values()) == 5 for s in later)
        else:
            assert all(sum(n["class_type"] == "LoadImage" for _, n in s.values()) == 1 for s in later)
        out = root / "outputs" / "longtake" / f"t_{method}"
        frames = sum(int(s["frames"].split("-")[1]) - int(s["frames"].split("-")[0]) + 1 for s in man["spans"])
        assert man["frames"] == frames and probe(out / "long_take.mp4")["frames"] == frames
        assert (out / "joins.mp4").exists() and (out / "review_seg03.mp4").exists()
        on_disk = json.loads((out / "manifest.json").read_text())
        assert [s["segment"] for s in on_disk["segments"]] == [1, 2, 3]
        assert all(c["scores"]["total"] is not None for s in on_disk["segments"] for c in s["candidates"])
        # Resumable: nothing new is rendered on a re-run.
        n_before = len(mc.prompts)
        _run(shot, mc.url)
        assert len(mc.prompts) == n_before
        # Artist override for segment 2 -> only segment 3 is re-rendered (its lineage changed).
        other = next(c["seed"] for c in man["segments"][1]["candidates"] if c["seed"] != man["segments"][1]["seed"])
        shot2 = _shot(tmp_path, img, name=f"t_{method}", method=method, picks={2: other}, **extra)
        man2 = _run(shot2, mc.url)
        new = [_t(p) for p in list(mc.prompts.values())[n_before:]]
        assert sorted(s["Sampler High"][1]["inputs"]["noise_seed"] for s in new) == [201, 202]
        assert man2["segments"][1]["seed"] == other and man2["segments"][1]["picked_by"] == "artist"


def test_longtake_needs_svi_node(root, tmp_path):
    shot = _shot(tmp_path, _drawing(tmp_path), name="t_nosvi", method="svi")
    with MockComfy(missing_nodes=("WanImageToVideoSVIPro",)) as mc, pytest.raises(SystemExit, match="KJNodes"):
        _run(shot, mc.url)


def test_longtake_shot_validation_and_extends(tmp_path):
    from animate.infer import longtake as lt
    base = tmp_path / "base.yaml"
    base.write_text("name: b\nimage: x.jpg\nprompts: [walk]\nsegments: 6\n")
    (tmp_path / "v.yaml").write_text("extends: base.yaml\nname: v\nmethod: multi\ncontext_frames: 9\n")
    s = lt.load_shot(tmp_path / "v.yaml")
    assert s["name"] == "v" and s["segments"] == 6 and s["context_frames"] == 9
    (tmp_path / "bad.yaml").write_text("extends: base.yaml\nmethod: multi\ncontext_frames: 4\n")
    with pytest.raises(ValueError, match="1 \\+ 4k"):
        lt.load_shot(tmp_path / "bad.yaml")


def test_ink_stats_reads_marks():
    from animate.infer.longtake import ink_stats
    img = np.full((832, 480, 3), 235, np.uint8)
    for x in range(100, 220, 12):                 # strokes left of centre: 10 x (3 px wide, 200 px long)
        img[300:500, x:x + 3] = 20
    ink, dark, cx = ink_stats(img)
    assert 1.2 < ink < 1.8 and dark > 150 and 0.25 < cx < 0.4
    # Limit (documented): solid black or very dense hatching wider than the 31 px background window counts as
    # background, so ink cover measures line marks, not filled areas.


def test_off_page_penalty():
    from animate.infer.longtake import clip_stats, coloured_area, score
    paper = np.full((832, 480, 3), (200, 195, 185), np.uint8)          # warm grey paper: not 'coloured'
    desk = paper.copy()
    desk[:, :120] = (110, 60, 25)                                      # a brown desk strip on the left (25%)
    assert coloured_area(paper) < 1 and 20 < coloured_area(desk) < 30
    ref = clip_stats([paper] * 8)
    ok = score(clip_stats([paper] * 8), ref, None)
    bad = score(clip_stats([paper] * 4 + [desk] * 4), ref, None)
    assert ok["off_page"] == 0 and bad["off_page"] > 5 and bad["total"] > ok["total"] + 5


def test_lightx2v_per_expert_strength():
    wf = build_prompt(load_template(SVI), {"image": "a.png", "prompt": "p", "width": 480, "height": 832,
                                           "lightx2v_strength": 0.8, "lightx2v_strength_high": 0.5})
    t = _t(wf)
    assert t["Lightx2v High"][1]["inputs"]["strength_model"] == 0.5
    assert t["Lightx2v Low"][1]["inputs"]["strength_model"] == 0.8


def test_longtake_prompt_per_segment(root, tmp_path):
    shot = _shot(tmp_path, _drawing(tmp_path), name="t_prompts", method="svi", segments=4, seeds_per_segment=1,
                 prompts=["walks on", "walks on, looks back", "walks on, looks up"])
    with MockComfy() as mc:
        man = _run(shot, mc.url)
        sent = sorted((_t(p)["Sampler High"][1]["inputs"]["noise_seed"], _t(p)["Positive Prompt"][1]["inputs"]["text"])
                      for p in mc.prompts.values())
    assert ["looks back" in p for _, p in sent] == [False, True, False, False]
    assert ["looks up" in p for _, p in sent] == [False, False, True, False]      # segment 4 cycles to prompt 1
    assert [s["prompt"] for s in man["segments"]] == [1, 2, 3, 1]


def test_svi_strength_per_expert():
    from animate.infer.longtake import base_job
    shot = {"method": "svi", "svi_strength": 1.0, "svi_strength_low": 0.5, "motion_latent_count": 1, "width": 480,
            "height": 832, "length": 81, "lora": None, "lora2": None}
    job = base_job(shot, {}, "p")
    assert job["svi_strength_high"] == 1.0 and job["svi_strength_low"] == 0.5


def test_longtake_opens_with_existing_clip(root, tmp_path):
    from animate.common.video import write_video
    frames = [np.full((832, 480, 3), 235, np.uint8) for _ in range(21)]
    for i, f in enumerate(frames):
        f[300:500, 100 + i:104 + i] = 20
    clip = tmp_path / "best.mp4"
    write_video(clip, frames, fps=16)
    shot = _shot(tmp_path, _drawing(tmp_path), name="t_open", method="svi", segments=3, seeds_per_segment=2,
                 first_clip=str(clip))
    with MockComfy() as mc:
        man = _run(shot, mc.url)
        graphs = [_t(p) for p in mc.prompts.values()]
    encodes = [g for g in graphs if "Encode" in g]
    renders = [g for g in graphs if "Sampler High" in g]
    assert len(encodes) == 1 and len(renders) == 4                      # segment 1 is the clip: 2 segments x 2 seeds
    assert sum(n["class_type"] == "LoadImage" for _, n in encodes[0].values()) == 17   # the last 17 frames
    assert all("Prev Latent" in g for g in renders)                       # every render continues from a latent
    assert man["segments"][0]["picked_by"] == "first_clip" and man["segments"][0]["seed"] == 0
    assert man["spans"][0]["frames"] == "1-20"
    with MockComfy() as mc2:                                              # resumable: nothing re-encoded or re-rendered
        _run(shot, mc2.url)
        assert len(mc2.prompts) == 0


def test_longtake_dynamic_anchor_from_pool(root, tmp_path):
    from animate.common.video import write_video
    from animate.infer.longtake import pick_anchor, pose_distance
    pool_dir = tmp_path / "pool"
    pool_dir.mkdir()
    for c in range(2):                                   # two 'approved' clips, a bar sliding at different speeds
        fr = [np.full((832, 480, 3), 235, np.uint8) for _ in range(21)]
        for i, f in enumerate(fr):
            f[300:500, 60 + (c + 1) * 5 * i:64 + (c + 1) * 5 * i] = 20
        write_video(pool_dir / f"good{c}.mp4", fr, fps=16)
    shot = _shot(tmp_path, _drawing(tmp_path), name="t_pool", method="svi", segments=3, seeds_per_segment=1,
                 anchor_pool=[str(pool_dir / "*.mp4")], anchor_skip=2)
    with MockComfy() as mc:
        man = _run(shot, mc.url)
        sent = sorted((_t(p)["Sampler High"][1]["inputs"]["noise_seed"], _t(p)["Start Image"][1]["inputs"]["image"])
                       for p in mc.prompts.values())
    assert len(sent) == 3 and [s["segment"] for s in man["segments"]] == [1, 2, 3]
    assert "anchor" not in man["segments"][0] and all("anchor" in s for s in man["segments"][1:])
    assert all(s["anchor"]["clip"].endswith(".mp4") and s["anchor"]["frame"] >= 2 for s in man["segments"][1:])
    # the closest pool frame wins
    a = np.zeros((208, 120), np.float32)
    b = a.copy()
    b[60:120, 40:44] = 200
    pool = [(tmp_path / "x.mp4", 0, b), (tmp_path / "y.mp4", 1, a)]
    out = tmp_path / "chosen.png"
    out.write_bytes(b"")                                  # already written: pick_anchor only chooses
    assert pose_distance(a, a) == 0 and pick_anchor(pool, a, (480, 832), out)["frame"] == 1


def test_set_end_frames_batches_the_end():
    from animate.infer.workflow import set_end_frames
    wf = build_prompt(load_template("comfy/workflows/wan22_flf2v.api.json"),
                      {"image": "s.png", "end_image": "e0.png", "prompt": "p", "lora_name": None})
    wf4 = set_end_frames(wf, [f"e{i}.png" for i in range(4)])
    validate(wf4)
    t = _t(wf4)
    assert t["End Image"][1]["inputs"]["image"] == "e0.png" and t["End Image 4"][1]["inputs"]["image"] == "e3.png"
    assert t["Image To Video"][1]["inputs"]["end_image"][0] == t["End Image Batch 4"][0]
    assert t["Image To Video"][1]["inputs"]["start_image"][0] == t["Start Image"][0]   # start untouched


def test_bridges_through_mock(root, tmp_path):
    import yaml

    from animate.common.video import write_video
    from animate.infer import bridges
    srcs = {}
    for c in range(3):
        fr = [np.full((832, 480, 3), 235, np.uint8) for _ in range(25)]
        for i, f in enumerate(fr):
            f[300:500, 80 + 3 * i + 7 * c:84 + 3 * i + 7 * c] = 20
        srcs[f"c{c}"] = str(tmp_path / f"c{c}.mp4")
        write_video(srcs[f"c{c}"], fr, fps=16)
    take = {"name": "t_bridged", "sources": srcs, "order": ["c0", "c1", "c2"],
            "clips": {"c0": {"in": 1, "out": 20}, "c1": {"in": 6, "out": 20}, "c2": {"in": 6, "out": 24}},
            "prompts": ["he walks on"], "seeds_per_join": 2, "lora": {"name": "s/S.safetensors", "strength": 0.25},
            "lora2": {"name": "l/L.safetensors", "strength": 1.0}, "review_tail": 4, "join_context": 3}
    p = tmp_path / "take.yaml"
    p.write_text(yaml.safe_dump(take))
    ns = bridges.argparse.Namespace(take=str(p), config="configs/infer_wan22.yaml", dry_run=False, assemble_only=False)
    with MockComfy() as mc:
        man = bridges.run(bridges.argparse.Namespace(**{**vars(ns), "server": mc.url}))
        sent = [_t(q) for q in mc.prompts.values()]
    assert len(sent) == 4                                                       # 2 joins x 2 seeds
    for s in sent:
        assert s["Image To Video"][1]["class_type"] == "WanFirstLastFrameToVideo"
        assert s["Image To Video"][1]["inputs"]["length"] == 13
        assert sum(n["class_type"] == "LoadImage" for _, n in s.values()) == 9   # 5 start + 4 end frames
        assert s["LoRA"][1]["inputs"]["strength_model"] == 0.25
    assert [j["join"] for j in man["joins"]] == [1, 2] and all(len(j["candidates"]) == 2 for j in man["joins"])
    # take = c0[1..20] + 4 new + c1[6..20] + 4 new + c2[6..24]
    assert man["frames"] == 20 + 4 + 15 + 4 + 19
    out = root / "outputs" / "takes" / "t_bridged"
    assert probe(out / "take.mp4")["frames"] == man["frames"] and (out / "review_join02.mp4").exists()
    with MockComfy() as mc2:                                                    # resumable
        bridges.run(bridges.argparse.Namespace(**{**vars(ns), "server": mc2.url}))
        assert len(mc2.prompts) == 0
