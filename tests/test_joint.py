import argparse

import pytest

from animate.infer import joint
from animate.infer.workflow import load_template

# A schema shaped like ComfyUI's /object_info for a context-window node (values are illustrative).
CTX_SCHEMA = {
    "model": ["MODEL"],
    "context_length": ["INT", {"default": 81, "min": 1}],
    "context_overlap": ["INT", {"default": 30, "min": 0}],
    "context_schedule": [["static_standard", "uniform_standard", "uniform_looped"], {}],
    "closed_loop": ["BOOLEAN", {"default": False}],
    "fuse_method": [["pyramid", "flat"], {"default": "pyramid"}],
}
DEC_SCHEMA = {"samples": ["LATENT"], "vae": ["VAE"], "tile_size": ["INT", {"default": 512}],
              "temporal_size": ["INT", {"default": 64}], "temporal_overlap": ["INT", {"default": 8}]}


def _titles(wf):
    return {n["_meta"]["title"]: (k, n) for k, n in wf.items()}


def test_default_value_reads_defaults_and_first_options():
    assert joint.default_value(["INT", {"default": 81}]) == 81
    assert joint.default_value([["static_standard", "uniform_looped"], {}]) == "static_standard"
    assert joint.default_value(["MODEL"]) is None


def test_node_inputs_fills_defaults_applies_spec_and_rejects_unknown_keys():
    got = joint.node_inputs(CTX_SCHEMA, {"context_overlap": 32, "closed_loop": True}, ("model",))
    assert got == {"context_length": 81, "context_overlap": 32, "context_schedule": "static_standard",
                   "closed_loop": True, "fuse_method": "pyramid"}
    with pytest.raises(SystemExit, match="accepts"):
        joint.node_inputs(CTX_SCHEMA, {"window": 81}, ("model",))


def test_build_inserts_context_windows_on_both_experts_and_tiles_the_decoder():
    template = load_template(joint.WORKFLOW)
    spec = {"name": "t", "prompt": "p", "width": 480, "height": 832, "seed": 3,
            "lora": {"name": "s.safetensors", "strength": 0.25}, "lora2": {"name": "l.safetensors", "strength": 1.0}}
    ctx = ("WanContextWindowsManual", joint.node_inputs(CTX_SCHEMA, {}, ("model",)))
    dec = ("VAEDecodeTiled", joint.node_inputs(DEC_SCHEMA, {}, ("samples", "vae")))
    wf = joint.build(template, spec, {"id": "v", "frames": 321}, "img.png", "neg", ctx, dec)
    t = _titles(wf)
    for side in ("High", "Low"):
        cid, cnode = t[f"Context Windows {side}"]
        assert cnode["class_type"] == "WanContextWindowsManual"
        assert cnode["inputs"]["model"] == [t[f"Model Sampling {side}"][0], 0]
        assert t[f"Sampler {side}"][1]["inputs"]["model"] == [cid, 0]
    assert t["Image To Video"][1]["inputs"]["length"] == 321
    assert t["Decode"][1]["class_type"] == "VAEDecodeTiled"
    assert t["Decode"][1]["inputs"]["temporal_size"] == 64
    assert t["LoRA"][1]["inputs"]["strength_model"] == 0.25 and t["LoRA 2"][1]["inputs"]["strength_model"] == 1.0
    assert not any(n["class_type"] in ("CreateVideo", "SaveVideo") for n in wf.values())
    # every link points at a node that exists
    for n in wf.values():
        for v in n["inputs"].values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                assert v[0] in wf


def test_spec_loads_and_dry_run_lists_variants(tmp_path):
    spec = joint.load_spec("configs/joint/beggar_joint_test.yaml")
    assert [v["frames"] for v in spec["variants"]] == [321, 321, 321, 641]
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nimage: a\nprompt: p\nwidth: 480\nheight: 832\nvariants: [{id: v, frames: 100}]\n")
    with pytest.raises(ValueError, match="4n\\+1"):
        joint.load_spec(bad)
    args = argparse.Namespace(spec="configs/joint/beggar_joint_test.yaml", config="configs/infer_wan22.yaml",
                              server=None, probe=False, dry_run=True)
    assert len(joint.run(args)["variants"]) == 4
