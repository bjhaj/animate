import json

import numpy as np
import pytest
from mock_comfy import MockComfy

from animate.common.config import load_config
from animate.common.images import write_gray
from animate.common.jsonl import read_jsonl, write_jsonl
from animate.common.video import probe
from animate.infer import chain, finalize, jobs, run_batch
from animate.infer.workflow import build_prompt, load_template, node_by_title, validate

WF = "comfy/workflows/wan21_i2v_lora.api.json"


def test_template_valid_and_patch():
    t = load_template(WF)
    p = build_prompt(t, {"prompt": "hi", "seed": 7, "width": 480, "height": 832, "length": 33,
                         "lora_name": "run/x.safetensors", "lora_strength": 0.8, "image": "animate/a.png"})
    assert node_by_title(p, "Sampler")[1]["inputs"]["seed"] == 7
    assert node_by_title(p, "LoRA")[1]["inputs"]["strength_model"] == 0.8
    assert node_by_title(p, "Image To Video")[1]["inputs"]["height"] == 832
    assert node_by_title(t, "Sampler")[1]["inputs"]["seed"] == 1  # template untouched
    validate(p)


def test_bypass_lora_rewires():
    t = load_template(WF)
    p = build_prompt(t, {"lora_name": None, "lora_strength": 1.0, "prompt": "x"})
    with pytest.raises(KeyError):
        node_by_title(p, "LoRA")
    unet_id, _ = node_by_title(p, "Diffusion Model")
    assert node_by_title(p, "Model Sampling")[1]["inputs"]["model"] == [unet_id, 0]
    validate(p)


def test_ui_format_rejected(tmp_path):
    f = tmp_path / "ui.json"
    f.write_text(json.dumps({"nodes": [], "links": []}))
    with pytest.raises(ValueError, match="Export"):
        load_template(f)


def test_parse_variant_and_seeds():
    assert jobs.parse_variant("base") == {"variant": "base", "lora_name": None}
    assert jobs.parse_variant("r/x.safetensors:0.7") == {"variant": "x@0.7", "lora_name": "r/x.safetensors",
                                                          "lora_strength": 0.7}
    assert jobs.parse_variant("mine=r/x.safetensors")["variant"] == "mine"
    assert jobs.parse_seeds(["1-3", "9"]) == [1, 2, 3, 9]


def _drawings(tmp_path, n=2, size=(832, 480)):
    out = []
    for i in range(n):
        img = np.ones((size[1], size[0]), np.float32)
        img[100:110, 100 + 20 * i: 300] = 0
        out.append({"id": f"d{i}", "image": str(write_gray(tmp_path / f"d{i}.png", img))})
    return out


def test_run_batch_end_to_end_resumable(root, tmp_path):
    js = jobs.make_jobs(_drawings(tmp_path), ["walks", "waves"], {}, [1], [jobs.parse_variant("base"),
                        jobs.parse_variant("r/x.safetensors:1.0")], {"length": 9})
    assert len(js) == 8
    cfg = load_config("configs/infer.yaml")
    with MockComfy() as mc:
        stats = run_batch.run(cfg, js, "t1", server=mc.url)
        assert stats == {"ok": 8, "skipped": 0, "failed": 0}
        # base jobs have no LoRA node, LoRA jobs do; prompt template applied
        sent = list(mc.prompts.values())
        assert sum(1 for p in sent if any(n["_meta"]["title"] == "LoRA" for n in p.values())) == 4
        txt = node_by_title(sent[0], "Positive Prompt")[1]["inputs"]["text"]
        assert txt.startswith("baazink style, black ink drawing") and txt.endswith("walks")
        again = run_batch.run(cfg, js, "t1", server=mc.url)
        assert again["skipped"] == 8 and len(mc.prompts) == 8
    out = root / "outputs" / "t1" / run_batch.safe_id(js[0]["id"])
    assert len(list((out / "frames").glob("*.png"))) == 9
    assert probe(out / "clip.mp4")["frames"] == 9
    rec = json.loads((out / "job.json").read_text())
    assert rec["status"] == "ok" and rec["resolved"]["width"] == 832


def test_run_batch_records_failures_and_sharding(root, tmp_path):
    js = jobs.make_jobs(_drawings(tmp_path, 1), ["a", "b", "c"], {}, [1], [jobs.parse_variant("base")], {"length": 5})
    assert [j["prompt"] for j in run_batch.shard(js, "1/2")] == ["b"]
    cfg = load_config("configs/infer.yaml")
    with MockComfy(fail_prompts=2) as mc:
        stats = run_batch.run(cfg, js, "t2", server=mc.url, retries=1)
    assert stats["failed"] == 1 and stats["ok"] == 2
    bad = json.loads((root / "outputs" / "t2" / run_batch.safe_id(js[0]["id"]) / "job.json").read_text())
    assert bad["status"] == "error" and "boom" in bad["error"]


def test_bad_image_size_rejected(root, tmp_path):
    p = write_gray(tmp_path / "odd.png", np.ones((470, 830), np.float32))
    cfg = load_config("configs/infer.yaml")
    with pytest.raises(ValueError, match="divisible by 16"):
        run_batch.resolve_job({"id": "x", "image": str(p), "prompt": "y", "seed": 1}, cfg)


def test_chain_joins_segments(root, tmp_path):
    d = _drawings(tmp_path, 1)[0]
    shot = {"id": "shot1", "image": d["image"], "seed": 3, "length": 9,
            "segments": [{"prompt": "a"}, {"prompt": "b", "length": 5}]}
    cfg = load_config("configs/infer.yaml")
    with MockComfy() as mc:
        out = chain.run_shot(cfg, shot, mc.url)
        assert mc.uploads == 2
    assert probe(out)["frames"] == 9 + 5 - 1


def test_finalize_helpers():
    frames = [np.full((4, 4, 3), i, np.uint8) for i in range(10)]
    on2 = finalize.on_ns(frames, 2)
    assert [f[0, 0, 0] for f in on2] == [0, 0, 2, 2, 4, 4, 6, 6, 8, 8]
    loop = finalize.loop_crossfade(frames, 3)
    assert len(loop) == 7 and loop[0][0, 0, 0] == 3
    up = finalize.upscale([np.zeros((10, 20, 3), np.uint8)], 64, 64)
    assert up[0].shape == (64, 64, 3) and up[0][0, 0, 0] == 255  # letterboxed on white


def test_jobs_cli_from_manifest(root, tmp_path):
    ds = _drawings(tmp_path, 3)
    rows = [{"id": d["id"], "split": s, "normalized": {"480p": {"gray": d["image"]}}}
            for d, s in zip(ds, ["val", "val", "test"], strict=True)]
    write_jsonl(root / "data" / "manifest.jsonl", rows)
    out = tmp_path / "j.jsonl"
    jobs.main(["--split", "val", "--prompts", "configs/prompts/eval.yaml", "--seeds", "1-2",
               "--variant", "base", "--out", str(out)])
    js = read_jsonl(out)
    assert len(js) == 2 * 5 * 2 and len({j["id"] for j in js}) == len(js)


WF22 = "comfy/workflows/wan22_i2v.api.json"


def test_wan22_template_patch():
    from animate.infer.workflow import WAN22, param_map
    t = load_template(WF22)
    assert param_map(t) is WAN22
    p = build_prompt(t, {"seed": 9, "steps": 30, "switch_frac": 0.4, "cfg": 4.0, "shift": 5.0,
                         "unet": "ignored.safetensors", "lora_name": None, "width": 480, "height": 832})
    hi, lo = node_by_title(p, "Sampler High")[1]["inputs"], node_by_title(p, "Sampler Low")[1]["inputs"]
    assert hi["noise_seed"] == 9 and hi["steps"] == lo["steps"] == 30
    assert hi["end_at_step"] == lo["start_at_step"] == 12
    assert hi["cfg"] == lo["cfg"] == 4.0
    assert node_by_title(p, "Model Sampling Low")[1]["inputs"]["shift"] == 5.0
    assert lo["latent_image"][0] == node_by_title(p, "Sampler High")[0]
    # Wan 2.2: our LoRA sits on the LOW-noise branch only; lightx2v toggles both distillation LoRAs.
    p = build_prompt(t, {"lora_name": "r/x.safetensors", "lora_strength": 0.7, "lightx2v": True})
    lid, lora = node_by_title(p, "LoRA")
    assert lora["inputs"]["lora_name"] == "r/x.safetensors" and lora["inputs"]["strength_model"] == 0.7
    assert lora["inputs"]["model"][0] == node_by_title(p, "Lightx2v Low")[0]
    assert node_by_title(p, "Model Sampling Low")[1]["inputs"]["model"][0] == lid
    assert node_by_title(p, "Model Sampling High")[1]["inputs"]["model"][0] == node_by_title(p, "Lightx2v High")[0]
    p = build_prompt(t, {"lora_name": None, "lightx2v": False})
    titles = {n["_meta"]["title"] for n in p.values()}
    assert not titles & {"LoRA", "Lightx2v High", "Lightx2v Low"}
    assert node_by_title(p, "Model Sampling Low")[1]["inputs"]["model"][0] == node_by_title(p, "Diffusion Model Low")[0]
    validate(p)


def test_wan22_batch_through_mock(root, tmp_path):
    cfg = load_config("configs/infer_wan22.yaml")
    js = jobs.make_jobs(_drawings(tmp_path, 1), ["turns"], {}, [1, 2], [jobs.parse_variant("base")], {"length": 5})
    with MockComfy() as mc:
        assert run_batch.run(cfg, js, "w22", server=mc.url)["ok"] == 2
        sent = next(iter(mc.prompts.values()))
    assert node_by_title(sent, "Diffusion Model High")[1]["inputs"]["unet_name"].startswith("wan2.2_i2v_high")
    # Default = explore mode since Dec 5: Lightx2v on, 4 steps, handover after 2, cfg 1.
    hi = node_by_title(sent, "Sampler High")[1]["inputs"]
    assert hi["end_at_step"] == 2 and hi["steps"] == 4 and hi["cfg"] == 1.0
    assert node_by_title(sent, "Lightx2v Low")[1]["inputs"]["strength_model"] == 1.0


def test_ab_test_through_mock(root, tmp_path):
    from conftest import synthetic_drawing

    from animate.infer import ab_test
    img = tmp_path / "d.png"
    write_gray(img, synthetic_drawing(700, 500))
    with MockComfy() as mc:
        ns = ab_test.argparse.Namespace(
            image=str(img), prompt="a man walks slowly", prompt_file=None, lora="wan22_debug/x.safetensors",
            strengths="0,1", seeds="3", modes="explore,final", size="auto", length=9, negative=None,
            no_clean=False, name="t1", config="configs/infer_wan22.yaml", server=mc.url)
        res = ab_test.run(ns)
        sent = list(mc.prompts.values())
    assert len(sent) == 4 and len(res["groups"]) == 2
    by = {(n["Sampler High"]["inputs"]["steps"], "LoRA" in n): n
          for n in ({v["_meta"]["title"]: v for v in p.values()} for p in sent)}
    assert set(by) == {(4, False), (4, True), (20, False), (20, True)}
    assert "Lightx2v Low" in by[(4, True)] and "Lightx2v Low" not in by[(20, True)]
    assert by[(4, True)]["Positive Prompt"]["inputs"]["text"].startswith("baazink style, a man walks")
    assert by[(4, True)]["Image To Video"]["inputs"]["width"] == 480  # portrait drawing -> 480x832
    out = root / "outputs" / "ab" / "t1"
    assert (out / "report.md").exists() and (out / "side_by_side_explore_seed3.mp4").exists()
    clips = res["groups"][0]["clips"]
    assert [c["strength"] for c in clips] == [0.0, 1.0]
    # The mock only slides a circle 1 px/frame: all camera drift, no figure motion (so no ratio).
    assert 7 <= clips[0]["camera_dx_px"] <= 9 and clips[0]["figure_motion"] < 0.005
    assert clips[1]["motion_ratio"] is None


def test_cfg_high_low_override():
    t = load_template(WF22)
    p = build_prompt(t, {"cfg": 3.5, "cfg_high": 3.5, "cfg_low": 1.0, "steps": 20, "switch_frac": 0.4})
    hi, lo = node_by_title(p, "Sampler High")[1]["inputs"], node_by_title(p, "Sampler Low")[1]["inputs"]
    assert hi["cfg"] == 3.5 and lo["cfg"] == 1.0
    assert hi["end_at_step"] == lo["start_at_step"] == 8
    p = build_prompt(t, {"cfg": 3.5})                     # no per-expert keys: both follow cfg
    assert node_by_title(p, "Sampler Low")[1]["inputs"]["cfg"] == 3.5


def test_two_loras_stack_on_low_noise_branch():
    for wf_path in (WF22, "comfy/workflows/wan22_i2v_final.api.json"):
        t = load_template(wf_path)
        # Both: Lightx2v Low -> LoRA -> LoRA 2 -> Model Sampling Low; the high-noise branch untouched.
        p = build_prompt(t, {"lora_name": "s/S.safetensors", "lora_strength": 0.5,
                             "lora2_name": "l/L.safetensors", "lora2_strength": 1.0, "lightx2v": True})
        l1, n1 = node_by_title(p, "LoRA")
        l2, n2 = node_by_title(p, "LoRA 2")
        assert n1["inputs"]["model"][0] == node_by_title(p, "Lightx2v Low")[0]
        assert n2["inputs"]["model"][0] == l1 and n2["inputs"]["lora_name"] == "l/L.safetensors"
        assert node_by_title(p, "Model Sampling Low")[1]["inputs"]["model"][0] == l2
        assert node_by_title(p, "Model Sampling High")[1]["inputs"]["model"][0] == node_by_title(p, "Lightx2v High")[0]
        # Only the second: LoRA removed, LoRA 2 fed straight from Lightx2v Low.
        p = build_prompt(t, {"lora_name": None, "lora2_name": "l/L.safetensors", "lightx2v": True})
        assert "LoRA" not in {n["_meta"]["title"] for n in p.values()}
        assert node_by_title(p, "LoRA 2")[1]["inputs"]["model"][0] == node_by_title(p, "Lightx2v Low")[0]
        # Neither: both removed, the chain is intact.
        p = build_prompt(t, {"lora_name": None, "lora2_name": None, "lightx2v": True})
        assert not {"LoRA", "LoRA 2"} & {n["_meta"]["title"] for n in p.values()}
        assert node_by_title(p, "Model Sampling Low")[1]["inputs"]["model"][0] == node_by_title(p, "Lightx2v Low")[0]
        validate(p)
    with pytest.raises(ValueError):   # Wan 2.1 workflow has no second slot
        build_prompt(load_template(WF), {"lora_name": "a.safetensors", "lora2_name": "b.safetensors"})


def test_sweep_second_lora():
    from animate.infer import sweep
    cfg = load_config("configs/infer_wan22.yaml")
    vs = [{"name": "SL", "mode": "explore", "lora": "wan22_lo_r32/wan22_lo_r32.safetensors", "strength": 0.5,
           "lora2": "wan22_L_ink_r16/wan22_L_ink_r16-step00000500.safetensors", "strength2": 1.0},
          {"name": "L", "mode": "explore", "lora2": "wan22_L_ink_r16/x.safetensors"}]
    js = sweep.make_jobs(__import__("pathlib").Path("x.png"), "p", vs, [1], cfg["modes"], (480, 832), 81, None)
    assert js[0]["lora2_strength"] == 1.0 and js[1]["lora_name"] is None and js[1]["lora2_name"]
    assert sweep.settings_label(js[0]).endswith("| lo_r32 x0.5 + L_ink_r16-0500 x1")


def test_sweep_variants_file_and_jobs():
    from animate.infer import sweep
    vs, ref = sweep.load_variants("configs/sweeps/style_diag.yaml")
    assert ref == "base_final" and len(vs) == 15
    cfg = load_config("configs/infer_wan22.yaml")
    js = sweep.make_jobs(__import__("pathlib").Path("x.png"), "baazink style, a man turns", vs, [1, 2],
                         cfg["modes"], (480, 832), 81, None)
    assert len(js) == 30 and len({j["id"] for j in js}) == 30
    by = {j["id"]: j for j in js}
    assert by["base_final_seed1"]["lora_name"] is None and by["base_final_seed1"]["steps"] == 20
    assert by["S3000_explore_seed1"]["lightx2v"] is True and by["S3000_explore_seed1"]["steps"] == 4
    assert by["S3000_lowcfg1_seed1"]["cfg_low"] == 1.0 and by["S3000_40steps_seed2"]["steps"] == 40
    assert by["S3000_x0.6_seed1"]["lora_strength"] == 0.6
    assert {j["prompt"] for j in js} == {"baazink style, a man turns"}   # same prompt for every variant
    assert sweep.settings_label(by["S3000_lowcfg1_seed1"]) == "final 20st cfg 3.5/1 sw10 | lo_r32 x1"
    assert sweep.settings_label(by["S1000_final_seed1"]).endswith("lo_r32-1000 x1")
    assert sweep.settings_label(by["S3000_switch8_seed1"]).startswith("final 20st cfg 3.5/3.5 sw8")
    with pytest.raises(ValueError):
        sweep.load_variants("configs/sweeps/style_diag.yaml", only="nope")
    # Array mode: shares cover every clip exactly once and are balanced by render cost.
    parts = [sweep.split_jobs(js, f"{i}/4") for i in range(4)]
    ids = [j["id"] for p in parts for j in p]
    assert sorted(ids) == sorted(j["id"] for j in js)
    loads = [sum(sweep.clip_cost(j) for j in p) for p in parts]
    assert max(loads) - min(loads) <= max(sweep.clip_cost(j) for j in js)
    assert parts == [sweep.split_jobs(js, f"{i}/4") for i in range(4)]   # deterministic across tasks


def test_sweep_through_mock(root, tmp_path):
    from conftest import synthetic_drawing

    from animate.infer import sweep
    img = tmp_path / "d.png"
    write_gray(img, synthetic_drawing(700, 500))
    vfile = tmp_path / "v.yaml"
    vfile.write_text("reference: base\nvariants:\n  - {name: base, mode: final}\n"
                     "  - {name: lo, mode: final, lora: r/x.safetensors, cfg_high: 3.5, cfg_low: 1.0}\n"
                     "  - {name: ex, mode: explore, lora: r/x.safetensors}\n")
    common = dict(image=str(img), prompt="a man walks", prompt_file=None, variants=str(vfile), only=None,
                  seeds="3", size="auto", length=9, negative_file=None, no_clean=False, name="s1",
                  config="configs/infer_wan22.yaml", dry_run=False)
    out = root / "outputs" / "sweep" / "s1"
    # Array mode: two shards render their parts (no grid yet), then --report-only combines them.
    with MockComfy() as mc:
        for i in range(2):
            sweep.run(sweep.argparse.Namespace(**common, server=mc.url, shard=f"{i}/2", report_only=False))
        sent = [{v["_meta"]["title"]: v for v in p.values()} for p in mc.prompts.values()]
    assert len(sent) == 3 and not (out / "report.md").exists()
    lows = sorted((n["Sampler Low"]["inputs"]["cfg"], "LoRA" in n) for n in sent)
    assert lows == [(1.0, True), (1.0, True), (3.5, False)]   # explore cfg 1; lo cfg_low 1; base 3.5
    res = sweep.run(sweep.argparse.Namespace(**common, server=None, shard=None, report_only=True))
    assert (out / "report.md").exists() and (out / "grid_seed3.mp4").exists()
    assert [c["variant"] for c in res["groups"][0]["clips"]] == ["base", "lo", "ex"]
    assert not list(out.glob(".input*"))   # atomic writes leave no temp files


def test_first_last_frame_workflow(root, tmp_path):
    from conftest import synthetic_drawing
    t = load_template("comfy/workflows/wan22_flf2v.api.json")
    p = build_prompt(t, {"image": "a.png", "end_image": "b.png", "lora_name": "s/S.safetensors",
                         "lora2_name": "l/L.safetensors", "lightx2v": True, "length": 33})
    i2v = node_by_title(p, "Image To Video")[1]
    assert i2v["class_type"] == "WanFirstLastFrameToVideo" and i2v["inputs"]["length"] == 33
    assert i2v["inputs"]["start_image"][0] == node_by_title(p, "Start Image")[0]
    assert i2v["inputs"]["end_image"][0] == node_by_title(p, "End Image")[0]
    assert node_by_title(p, "End Image")[1]["inputs"]["image"] == "b.png"
    validate(p)
    with pytest.raises(ValueError):          # the bridge workflow needs an end image
        build_prompt(t, {"image": "a.png"})
    with pytest.raises(ValueError):          # the plain I2V workflow can't take one
        build_prompt(load_template(WF22), {"image": "a.png", "end_image": "b.png"})
    # Through the runner: both images are uploaded and patched in.
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    write_gray(a, synthetic_drawing(832, 480))
    write_gray(b, synthetic_drawing(832, 480))
    cfg = load_config("configs/infer_wan22.yaml")
    cfg["comfy"]["workflow"] = "comfy/workflows/wan22_flf2v.api.json"
    job = {"id": "bridge", "image": str(a), "end_image": str(b), "prompt": "he walks on", "length": 9,
           "width": 480, "height": 832}
    with MockComfy() as mc:
        assert run_batch.run(cfg, [job], "flf", server=mc.url)["ok"] == 1
        sent = next(iter(mc.prompts.values()))
    s_img = node_by_title(sent, "Start Image")[1]["inputs"]["image"]
    e_img = node_by_title(sent, "End Image")[1]["inputs"]["image"]
    assert s_img and e_img and s_img != e_img


def _gait(n, phase, period=12, size=(208, 120)):
    """Synthetic 'walk': a dot going round a circle (a repeating cycle), starting at a given phase."""
    import cv2
    import numpy as np
    h, w = size
    out = []
    for t in range(n):
        a = 2 * np.pi * (t + phase) / period
        img = np.zeros((h, w), np.float32)
        cv2.circle(img, (int(w / 2 + 30 * np.cos(a)), int(h / 2 + 30 * np.sin(a))), 8, 255, -1)
        out.append(img)
    return np.stack(out)


def test_loop_join_matches_gait_phase():
    from animate.infer import loop
    a, b = _gait(81, 0), _gait(81, 5)
    cost, i, j = loop.best_join(a, b, out_frac=0.3, in_range=(10, 30), w=2)
    assert cost < 1e-6                                    # an exact phase match exists
    assert (i - (j - 1 + 5)) % 12 == 0                    # b's frame before the cut = a's out frame, in phase
    assert i >= 57 and 10 <= j <= 30
    step = loop.typical_step(a)
    assert step > 0


def test_loop_order_search_and_plan():
    from animate.infer import loop
    # 3 clips: joins 0->1, 1->2, 2->0 are cheap; the reverse direction is expensive.
    cheap = {(0, 1): (1.0, 70, 12), (1, 2): (2.0, 72, 15), (2, 0): (1.5, 75, 20)}
    joins = {(a, b): cheap.get((a, b), (9.0, 70, 12)) for a in range(3) for b in range(3) if a != b}
    best = loop.best_orders(joins, 3, 2)
    assert best[0]["order"] == [0, 1, 2] and best[0]["worst"] == 2.0 and best[1]["worst"] == 9.0
    segs = loop.plan_cycle([0, 1, 2], joins, threshold=1.6)
    assert [(s["clip"], s["start"], s["end"], s["join"]) for s in segs] == [
        (0, 20, 70, "cut"), (1, 12, 72, "bridge"), (2, 15, 75, "cut")]


def test_loop_through_mock(root, tmp_path):
    from conftest import synthetic_drawing

    from animate.infer import loop
    img = tmp_path / "d.png"
    write_gray(img, synthetic_drawing(700, 500))
    shot = tmp_path / "shot.yaml"
    shot.write_text("name: t_loop\nimage: " + str(img) + "\nclips: 3\nseed: 5\nlength: 13\nbridge_length: 5\n"
                    "in_range: [3, 5]\nout_frac: 0.3\ncut_factor: 0\norders: 2\n"
                    "prompts: [he shuffles forward]\n"
                    "lora: {name: s/S.safetensors, strength: 0.25}\nlora2: {name: l/L.safetensors, strength: 1.0}\n"
                    "repeat: 2\n")
    ns = dict(shot=str(shot), config="configs/infer_wan22.yaml", dry_run=False, plan_only=False)
    with MockComfy() as mc:
        plan = loop.run(loop.argparse.Namespace(**ns, server=mc.url))
        sent = [{v["_meta"]["title"]: v for v in p.values()} for p in mc.prompts.values()]
    walks = [s for s in sent if s["Image To Video"]["class_type"] == "WanImageToVideo"]
    bridges = [s for s in sent if s["Image To Video"]["class_type"] == "WanFirstLastFrameToVideo"]
    assert len(walks) == 3 and {w["Sampler High"]["inputs"]["noise_seed"] for w in walks} == {5, 6, 7}
    assert all(s["LoRA"]["inputs"]["strength_model"] == 0.25 and s["LoRA 2"]["inputs"]["strength_model"] == 1.0
               for s in sent)
    # cut_factor 0: every join of the 2 kept orders is bridged (orders of 3 clips: 0-1-2 and 0-2-1 -> 6 joins).
    assert len(bridges) == 6 and all(b["Image To Video"]["inputs"]["length"] == 5 for b in bridges)
    o1 = plan["orders"][0]
    expect = sum(s["end"] - s["start"] + 1 for s in o1["segments"]) + 3 * (5 - 2)
    assert o1["frames"] == expect
    assert all(3 <= s["start"] and s["end"] >= 9 for s in o1["segments"])   # standing start never used
    out = root / "outputs" / "loops" / "t_loop"
    assert (out / "cycle_order1.mp4").exists() and (out / "cycle_order2.mp4").exists()
    assert probe(out / "cycle_x2.mp4")["frames"] == 2 * o1["frames"]
    assert (out / "plan.json").exists()
    # --plan-only re-scores from the rendered clips without a server.
    again = loop.run(loop.argparse.Namespace(**{**ns, "plan_only": True}, server=None))
    assert again["orders"][0]["order"] == o1["order"]



def test_prepare_like_comfy_crops_and_keeps_colour(tmp_path):
    import cv2
    import numpy as np

    from animate.common.images import read_rgb
    from animate.infer.ab_test import prepare_like_comfy
    img = np.full((400, 300, 3), (200, 180, 160), np.uint8)       # 3:4 photo, warm paper
    cv2.rectangle(img, (0, 0), (29, 399), (0, 0, 0), -1)           # dark page edge on the left
    cv2.imwrite(str(tmp_path / "p.jpg"), img[..., ::-1])
    out = read_rgb(prepare_like_comfy(tmp_path / "p.jpg", (480, 832), tmp_path / "o.png"))
    assert out.shape == (832, 480, 3)
    assert out[:, :5].mean() > 150                                 # the side strip was cropped away, no padding
    assert abs(int(out[400, 240, 0]) - int(out[400, 240, 2])) > 20  # colour kept
