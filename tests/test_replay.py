"""Replay: read a ComfyUI MP4's workflow, add our LoRA on the low-noise branch, render through a mock server.

The fixture is the real workflow embedded in the official Wan 2.2 14B I2V template run (zero-shot video 3).
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from mock_comfy import MockComfy

from animate.common.video import write_video
from animate.infer import replay as R

FIXTURE = Path(__file__).parent / "data" / "wan22_template_prompt.json"


@pytest.fixture
def wf():
    return json.loads(FIXTURE.read_text())


def test_reads_template_settings(wf):
    s = R.summary(wf)
    assert R.samplers(wf) == ("129:86", "129:85")
    assert (s["width"], s["height"], s["length"], s["fps"]) == (640, 640, 81, 16.0)
    assert (s["steps"], s["switch_step"], s["cfg"], s["lightx2v"]) == (20, 10, 3.5, False)
    assert s["shift"] == {"high": pytest.approx(5.0), "low": pytest.approx(5.0)}
    assert s["seed"] == 509083036267132 and s["image"] == "old_man_cane (1).jpg"
    assert s["low_chain"] == ["wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"]  # Lightx2v off -> plain model


def test_lora_goes_on_low_noise_branch_only(wf):
    out = R.add_lora(wf, "wan22_debug/x.safetensors", 1.0)
    assert R.lora_insert_point(wf) == ("129:103", "model")
    assert out["129:103"]["inputs"]["model"] == [R.LORA_ID, 0]
    assert out[R.LORA_ID]["inputs"]["model"] == ["129:117", 0]  # after the Lightx2v switch
    assert out["129:104"] == wf["129:104"]  # high-noise ModelSampling untouched
    assert R.summary(out)["low_chain"][0] == "LoRA wan22_debug/x.safetensors @ 1.0"
    assert "LoRA" not in " ".join(R.summary(out)["high_chain"])
    R.set_lightx2v(out, True)  # LoRA sits after the switch, so it stacks on Lightx2v when that's on
    assert R.summary(out)["low_chain"][:2] == ["LoRA wan22_debug/x.safetensors @ 1.0",
                                               "LoRA wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors @ 1.0000000000000002"]
    assert (R.summary(out)["steps"], R.summary(out)["cfg"]) == (4, 1.0)


def test_strength_zero_is_unchanged(wf):
    assert R.add_lora(wf, "wan22_debug/x.safetensors", 0) == wf
    assert R.add_lora(wf, None, 1.0) == wf


def test_overrides_and_frame_saver(wf):
    w = R.add_lora(wf, None, 0)
    R.set_seed(w, 7)
    R.set_length(w, 9)
    R.set_text(w, "positive", "hello")
    R.add_frame_saver(w, "animate/x/frame")
    s = R.summary(w)
    assert (s["seed"], s["length"], s["positive"]) == (7, 9, "hello")
    assert w[R.FRAMES_ID]["inputs"]["images"] == ["129:87", 0]
    with pytest.raises(R.ReplayError):
        R.set_length(w, 10)


def test_unrecognised_workflow_fails_cleanly():
    with pytest.raises(R.ReplayError):
        R.lora_insert_point({"1": {"class_type": "KSampler", "inputs": {}}})


def _mp4_with_workflow(path: Path, wf: dict, n: int = 9) -> Path:
    frames = []
    for t in range(n):
        img = np.full((640, 640, 3), 255, np.uint8)
        import cv2
        cv2.circle(img, (320 + t, 320), 30, (0, 0, 0), 2)
        frames.append(img)
    raw = path.with_suffix(".raw.mp4")
    write_video(raw, frames, fps=16)
    subprocess.run([shutil.which("ffmpeg"), "-y", "-loglevel", "error", "-i", str(raw), "-c", "copy",
                    "-movflags", "use_metadata_tags", "-metadata", f"prompt={json.dumps(wf)}", str(path)], check=True)
    return path


def test_extract_from_mp4(wf, tmp_path):
    assert R.extract_workflow(_mp4_with_workflow(tmp_path / "v.mp4", wf)) == wf


def test_replay_through_mock(wf, root, tmp_path):
    video = _mp4_with_workflow(tmp_path / "Wan2.2_i2v_00003_.mp4", wf)
    with MockComfy() as mc:
        ns = argparse.Namespace(video=str(video), lora="wan22_debug/x.safetensors", strengths="0,1",
                                seeds="orig", lightx2v="orig,on", trigger=False, image=None, prompt_file=None,
                                negative_file=None, length=9, name="r1", config="configs/infer_wan22.yaml",
                                server=mc.url)
        with pytest.raises(R.ReplayError, match="isn't in"):  # original drawing missing from comfy_input
            R.run(ns)
        (root / "comfy_input").mkdir(exist_ok=True)
        (root / "comfy_input" / "old_man_cane (1).jpg").write_bytes(b"x")
        res = R.run(ns)
        sent = list(mc.prompts.values())
    assert len(sent) == 4
    with_lora = [p for p in sent if R.LORA_ID in p]
    assert len(with_lora) == 2 and all(p["129:103"]["inputs"]["model"] == [R.LORA_ID, 0] for p in with_lora)
    assert {p["129:131"]["inputs"]["value"] for p in sent} == {False, True}
    assert all(p["129:86"]["inputs"]["noise_seed"] == 509083036267132 for p in sent)
    out = root / "outputs" / "replay" / "r1"
    assert (out / "report.md").exists() and (out / "side_by_side_lx-orig_seed-orig.mp4").exists()
    orig_group = next(g for g in res["groups"] if g["lightx2v"] == "orig")
    assert orig_group["reproduction"]["verdict"] == "matches"  # mock draws the same circle as our fake original
    assert "Reproduction check" in (out / "report.md").read_text()
