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
