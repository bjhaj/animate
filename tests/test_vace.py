import json
import struct

from animate.infer import lora_compat


def _fake_safetensors(path, shapes, dtype="F16"):
    header, off = {}, 0
    for k, shp in shapes.items():
        n = 2
        for d in shp:
            n *= d
        header[k] = {"dtype": dtype, "shape": list(shp), "data_offsets": [off, off + n]}
        off += n
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"\0" * off)


def test_lora_compat_counts_matches_missing_and_mismatches(tmp_path):
    model = tmp_path / "model.safetensors"
    _fake_safetensors(model, {"blocks.0.self_attn.q.weight": (64, 64), "blocks.0.ffn.0.weight": (128, 64),
                              "blocks.0.cross_attn.k.weight": (64, 32)}, dtype="F8_E4M3")
    lora = tmp_path / "lora.safetensors"
    _fake_safetensors(lora, {
        "diffusion_model.blocks.0.self_attn.q.lora_down.weight": (4, 64),      # matches
        "diffusion_model.blocks.0.self_attn.q.lora_up.weight": (64, 4),
        "diffusion_model.blocks.0.ffn.0.lora_down.weight": (4, 64),            # matches (128 x 64)
        "diffusion_model.blocks.0.ffn.0.lora_up.weight": (128, 4),
        "diffusion_model.blocks.0.cross_attn.k.lora_down.weight": (4, 64),     # in 64 vs weight in 32: mismatch
        "diffusion_model.blocks.0.cross_attn.k.lora_up.weight": (64, 4),
        "diffusion_model.blocks.0.img_emb.proj.lora_down.weight": (4, 64),     # no such weight: missing
        "diffusion_model.blocks.0.img_emb.proj.lora_up.weight": (64, 4),
    })
    r = lora_compat.check(model, lora)
    assert (r["modules"], r["matched"], r["missing"], r["shape_mismatch"]) == (4, 2, 1, 1)
    assert r["matched_pct"] == 50.0 and r["missing_examples"] == ["blocks.0.img_emb.proj"]


def _titles(wf):
    return {n["_meta"]["title"]: (k, n) for k, n in wf.items()}


def test_set_vace_control_builds_video_and_masks():
    from animate.infer.workflow import GREY, build_prompt, load_template, set_vace_control, validate
    t = load_template("comfy/workflows/wan22_vace_join.api.json")
    wf = build_prompt(t, {"prompt": "p", "seed": 1, "lora_name": None, "lightx2v": False, "steps": 20})
    items = [f"a{i}.png" for i in range(8)] + [None] * 9 + [f"b{i}.png" for i in range(8)]
    wf = set_vace_control(wf, items, 480, 832)
    validate(wf)
    tt = _titles(wf)
    vace = tt["Image To Video"][1]["inputs"]
    assert vace["length"] == 25 and "reference_image" not in vace and "Reference Image" not in tt
    loads = [n for n in wf.values() if n["class_type"] == "LoadImage"]
    assert sorted(n["inputs"]["image"] for n in loads) == sorted(x for x in items if x)
    gaps = [n for n in wf.values() if n["_meta"]["title"].startswith("VACE Gap")]
    assert len(gaps) == 1 and gaps[0]["inputs"]["batch_size"] == 9 and gaps[0]["inputs"]["color"] == GREY
    keep = [n["inputs"] for n in wf.values() if n["_meta"]["title"].startswith("VACE Mask Keep")]
    gen = [n["inputs"] for n in wf.values() if n["_meta"]["title"].startswith("VACE Mask Gen")]
    assert [k["batch_size"] for k in keep] == [8, 8] and all(k["color"] == 0 for k in keep)        # known: 0
    assert [g["batch_size"] for g in gen] == [9] and gen[0]["color"] == 0xFFFFFF                    # generate: 1
    assert vace["control_masks"][0] == tt["VACE Masks"][0] and tt["VACE Masks"][1]["class_type"] == "ImageToMask"
    # samplers: 20 steps split 10 / 10; the trim node sits between the low sampler and the decoder
    assert tt["Sampler High"][1]["inputs"]["end_at_step"] == 10 and tt["Decode"][1]["inputs"]["samples"][0] == tt["Trim"][0]


def test_vace_reference_image_kept_when_given():
    from animate.infer.workflow import build_prompt, load_template
    wf = build_prompt(load_template("comfy/workflows/wan22_vace_join.api.json"),
                      {"prompt": "p", "reference_image": "ref.png", "lora_name": None})
    tt = _titles(wf)
    assert tt["Reference Image"][1]["inputs"]["image"] == "ref.png"
    assert tt["Image To Video"][1]["inputs"]["reference_image"][0] == tt["Reference Image"][0]


def test_window_arithmetic():
    from animate.infer.vace_join import window_items
    a, gap, b = window_items(65, 26, {"context": 8, "replace": 4, "new": 1})
    assert (a[0], a[-1], gap, b[0], b[-1]) == (54, 61, 9, 30, 37)
    a, gap, b = window_items(65, 26, {"context": 8, "replace": 8, "new": 1})
    assert (a[0], a[-1], gap, b[0], b[-1]) == (50, 57, 17, 34, 41)
    a, gap, b = window_items(65, 26, {"context": 16, "replace": 8, "new": 1})
    assert len(a) + gap + len(b) == 49


def test_vace_join_through_mock(root, tmp_path):
    import numpy as np
    import yaml
    from mock_comfy import MockComfy

    from animate.common.video import probe, write_video
    from animate.infer import vace_join
    srcs = {}
    for c in range(3):
        fr = [np.full((832, 480, 3), 235, np.uint8) for _ in range(41)]
        for i, f in enumerate(fr):
            f[300:500, 80 + 3 * i + 7 * c:84 + 3 * i + 7 * c] = 20
        srcs[f"c{c}"] = str(tmp_path / f"c{c}.mp4")
        write_video(srcs[f"c{c}"], fr, fps=16)
    plan = {"name": "p", "sources": srcs, "order": ["c0", "c1", "c2"],
            "clips": {"c0": {"in": 1, "out": 30}, "c1": {"in": 10, "out": 30}, "c2": {"in": 10, "out": 40}},
            "prompts": ["walks on"], "lora": {"name": "s/S.safetensors", "strength": 0.25},
            "lora2": {"name": "l/L.safetensors", "strength": 1.0}}
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(plan))
    spec = {"name": "t_vace", "plan": str(tmp_path / "plan.yaml"), "joins": "all",
            "windows": [{"context": 4, "replace": 2, "new": 1}],
            "experiments": [{"id": "E0"}, {"id": "E3", "S": 0.25, "L": 0.5}], "seeds": [1, 2],
            "assemble": {"window": 0, "experiment": "E3"}, "normalize": True}
    (tmp_path / "spec.yaml").write_text(yaml.safe_dump(spec))
    ns = vace_join.argparse.Namespace(spec=str(tmp_path / "spec.yaml"), config="configs/infer_wan22.yaml",
                                      dry_run=False, assemble_only=False)
    with MockComfy() as mc:
        out = vace_join.run(vace_join.argparse.Namespace(**{**vars(ns), "server": mc.url}))
        sent = [_titles(q) for q in mc.prompts.values()]
    assert len(sent) == 8                                            # 2 joins x 2 experiments x 2 seeds
    e3 = [s for s in sent if "LoRA 2" in s]
    assert len(e3) == 4 and all(s["LoRA 2"][1]["inputs"]["strength_model"] == 0.5 for s in e3)
    assert all(s["Image To Video"][1]["inputs"]["length"] == 13 for s in sent)       # 4 + 5 + 4
    r = out["results"]
    assert len(r) == 8 and all(len(x["steps"]) == 5 + 1 for x in r)                  # into + 4 inner + out of gap
    o = root / "outputs" / "vace" / "t_vace"
    # take: c0[1..28] + 5 + c1[12..28] + 5 + c2[12..40]
    assert probe(o / "take.mp4")["frames"] == 28 + 5 + 17 + 5 + 29
    assert (o / "compare_join02.mp4").exists() and (o / "metrics.json").exists()
    assert probe(o / "take_norm.mp4")["frames"] == probe(o / "take.mp4")["frames"] and (o / "joins_raw_vs_norm.mp4").exists()
    with MockComfy() as mc2:                                         # resumable
        vace_join.run(vace_join.argparse.Namespace(**{**vars(ns), "server": mc2.url}))
        assert len(mc2.prompts) == 0


def test_vace_loop_reuses_joins_and_closes_the_cycle(root, tmp_path):
    import numpy as np
    import yaml
    from mock_comfy import MockComfy

    from animate.common.video import probe, write_video
    from animate.infer import vace_join
    srcs = {}
    for c in range(3):
        fr = [np.full((832, 480, 3), 235, np.uint8) for _ in range(41)]
        for i, f in enumerate(fr):
            f[300:500, 80 + 3 * i + 7 * c:84 + 3 * i + 7 * c] = 20
        srcs[f"c{c}"] = str(tmp_path / f"c{c}.mp4")
        write_video(srcs[f"c{c}"], fr, fps=16)
    plan = {"name": "p", "sources": srcs, "order": ["c0", "c1", "c2"],
            "clips": {"c0": {"in": 1, "out": 30}, "c1": {"in": 10, "out": 30}, "c2": {"in": 10, "out": 40}},
            "prompts": ["walks on"]}
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(plan))
    base = {"name": "t_loop_take", "plan": str(tmp_path / "plan.yaml"), "joins": "all",
            "windows": [{"context": 4, "replace": 2, "new": 1}], "experiments": [{"id": "E0"}], "seeds": [1],
            "assemble": {"window": 0, "experiment": "E0"}}
    (tmp_path / "linear.yaml").write_text(yaml.safe_dump(base))
    (tmp_path / "loop.yaml").write_text(yaml.safe_dump({**base, "loop": {"out": 35, "in": 12}}))

    def run(spec, url):
        return vace_join.run(vace_join.argparse.Namespace(spec=str(tmp_path / spec), config="configs/infer_wan22.yaml",
                                                          dry_run=False, assemble_only=False, server=url))
    with MockComfy() as mc:
        run("linear.yaml", mc.url)
        assert len(mc.prompts) == 2                                   # the 2 joins
    with MockComfy() as mc:
        run("loop.yaml", mc.url)
        assert len(mc.prompts) == 1                                   # only the closing join renders
        g = next(iter(mc.prompts.values()))
        loads = sorted(n["inputs"]["image"] for n in g.values() if n["class_type"] == "LoadImage")
        assert len(loads) == 8                                        # 4 context frames from each side
    o = root / "outputs" / "vace" / "t_loop_take"
    # one cycle: c0[14..28] + 5 + c1[12..28] + 5 + c2[12..33] + 5 (closing join)
    assert probe(o / "take_loop.mp4")["frames"] == 15 + 5 + 17 + 5 + 22 + 5
    assert probe(o / "take_loop_x3.mp4")["frames"] == 3 * 69
    assert probe(o / "take.mp4")["frames"] == 28 + 5 + 17 + 5 + 29     # the linear take is unchanged
    assert json.loads((o / "take.json").read_text())["loop_frames"] == 69


def test_vace_window_must_fit_between_joins(tmp_path):
    import pytest
    import yaml

    from animate.infer import vace_join
    plan = {"name": "p", "sources": {"c0": "x", "c1": "y", "c2": "z"}, "order": ["c0", "c1", "c2"],
            "clips": {"c0": {"in": 1, "out": 30}, "c1": {"in": 10, "out": 30}, "c2": {"in": 10, "out": 40}},
            "prompts": ["walks on"]}
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(plan))
    spec = {"name": "t", "plan": str(tmp_path / "plan.yaml"), "joins": "all", "experiments": [{"id": "E0"}],
            "windows": [{"context": 8, "replace": 8, "new": 1}]}       # c1 spans 20 frames; needs 2*8+8-1 = 23
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match="clip c1"):
        vace_join.run(vace_join.argparse.Namespace(spec=str(tmp_path / "s.yaml"), config="configs/infer_wan22.yaml",
                                                   dry_run=True, assemble_only=False, server=None))


def test_normalize_gap_matches_paper_and_ink(tmp_path):
    import cv2
    import numpy as np

    from animate.infer.vace_join import ink_alpha, ink_darkness, normalize_gap, paper_map

    def frame(path, paper, ink):
        img = np.full((832, 480, 3), paper, np.uint8)
        for x in range(100, 300, 9):
            img[300:600, x:x + 3] = ink
        cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        return path
    refs = [frame(tmp_path / f"r{i}.png", (200, 195, 185), (30, 30, 30)) for i in range(3)]
    gen = [frame(tmp_path / f"g{i}.png", (225, 220, 200), (90, 90, 90)) for i in range(5)]   # brighter, warmer, lighter ink
    out, rec = normalize_gap(gen, refs, refs, tmp_path / "norm")
    assert len(out) == 5
    from animate.common.images import read_rgb
    ref_img, new = read_rgb(refs[0]).astype(np.float32), read_rgb(out[2]).astype(np.float32)
    pr, pn = paper_map(ref_img), paper_map(new)
    assert abs(pn.mean() - pr.mean()) < 2.0                                     # paper matched
    dr, dn, dg = (ink_darkness(ink_alpha(x, paper_map(x))) for x in (ref_img, new, read_rgb(gen[2]).astype(np.float32)))
    assert abs(dn - dr) < abs(dg - dr) and rec["gain"][2] > 1.0                 # ink darker, toward the reference


def test_steady_offsets_spread_a_jump():
    import numpy as np

    from animate.infer import vace_join
    # 40 frames figure at x=200, a 5-frame join, then the figure at x=224 (a 24 px jump in the clips)
    xs = [200.0] * 40 + list(np.linspace(200, 224, 5)) + [224.0] * 80
    seq = [("f", i) for i in range(len(xs))]
    orig_x, orig_seq = vace_join.figure_x, vace_join._Seq
    vace_join.figure_x = lambda img: img
    vace_join._Seq = type("S", (), {"__init__": lambda self, e, lab=None: setattr(self, "e", e),
                                    "__getitem__": lambda self, i: xs[self.e[i][1]], "__len__": lambda self: len(self.e)})
    try:
        off = vace_join.steady_offsets(seq, [40], 5, glide=48)
    finally:
        vace_join.figure_x, vace_join._Seq = orig_x, orig_seq
    shown = np.array(xs) + off
    assert abs(off[:40]).max() == 0 and abs(off[-20:]).max() < 1e-6          # untouched before, back to zero after
    assert np.abs(np.diff(shown)).max() < 1.5                               # the 24 px jump spread out (was 6 px/frame)
