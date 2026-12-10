"""Patch a ComfyUI API-format workflow by node *title*, so re-exports from the UI don't break us.

Keep the node titles when editing a workflow in ComfyUI (right-click node > Title).
Two layouts are supported, detected from the titles:
  - Wan 2.1 I2V: one model + one KSampler ("Sampler"), optional "LoRA" node.
  - Wan 2.2 I2V-A14B: high-noise + low-noise experts, two KSamplerAdvanced
    ("Sampler High" / "Sampler Low") that split the steps at `switch_frac`. Optional "Lightx2v High" /
    "Lightx2v Low" (4-step distillation LoRAs; `lightx2v: false` bypasses both) and "LoRA" (our style
    LoRA, on the LOW-noise branch only).
  - Wan 2.2 + SVI 2.0 Pro (wan22_svi_pro.api.json, detected by "SVI High"): as Wan 2.2, but the conditioning is
    KJNodes' WanImageToVideoSVIPro ("Image To Video"): a fixed anchor latent (the "Start Image", resized by
    "Anchor Resize" and encoded) + the last latents of the previous segment ("Prev Latent", optional). The sampled
    latent is saved ("Save Latent") so the next segment can continue from it.
Several start frames (plain I2V continued from the previous segment's last frames): `set_start_frames`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

Target = tuple[str, str]  # (node title, input name)

_COMMON: dict[str, list[Target]] = {
    "image": [("Start Image", "image")],
    "prompt": [("Positive Prompt", "text")],
    "negative": [("Negative Prompt", "text")],
    "width": [("Image To Video", "width")],
    "height": [("Image To Video", "height")],
    "length": [("Image To Video", "length")],
    "text_encoder": [("Text Encoder", "clip_name")],
    "vae": [("VAE", "vae_name")],
    "filename_prefix": [("Save Frames", "filename_prefix")],
}

WAN21: dict[str, list[Target]] = {
    **_COMMON,
    "seed": [("Sampler", "seed")],
    "steps": [("Sampler", "steps")],
    "cfg": [("Sampler", "cfg")],
    "sampler": [("Sampler", "sampler_name")],
    "scheduler": [("Sampler", "scheduler")],
    "shift": [("Model Sampling", "shift")],
    "unet": [("Diffusion Model", "unet_name")],
    "clip_vision": [("CLIP Vision", "clip_name")],
    "lora_name": [("LoRA", "lora_name")],
    "lora_strength": [("LoRA", "strength_model")],
}

WAN22: dict[str, list[Target]] = {
    **_COMMON,
    "seed": [("Sampler High", "noise_seed")],
    "steps": [("Sampler High", "steps"), ("Sampler Low", "steps")],
    "cfg": [("Sampler High", "cfg"), ("Sampler Low", "cfg")],
    "sampler": [("Sampler High", "sampler_name"), ("Sampler Low", "sampler_name")],
    "scheduler": [("Sampler High", "scheduler"), ("Sampler Low", "scheduler")],
    "shift": [("Model Sampling High", "shift"), ("Model Sampling Low", "shift")],
    "unet_high": [("Diffusion Model High", "unet_name")],
    "unet_low": [("Diffusion Model Low", "unet_name")],
    "lora_name": [("LoRA", "lora_name")],
    "lora_strength": [("LoRA", "strength_model")],
    # Second LoRA, stacked after the first on the low-noise branch (e.g. style S + Blender L, Dec 5).
    "lora2_name": [("LoRA 2", "lora_name")],
    "lora2_strength": [("LoRA 2", "strength_model")],
    # First-last-frame workflow (wan22_flf2v.api.json): the clip is made to end on this image (bridges, loops).
    "end_image": [("End Image", "image")],
    "lightx2v_high": [("Lightx2v High", "lora_name")],
    "lightx2v_low": [("Lightx2v Low", "lora_name")],
    # < 1 weakens the 4-step distillation (SVI + Lightx2v can slow the motion down; pair with more steps).
    "lightx2v_strength": [("Lightx2v High", "strength_model"), ("Lightx2v Low", "strength_model")],
}

# SVI 2.0 Pro: no width/height on the conditioning node; the anchor image is resized to the clip size instead.
WAN22_SVI: dict[str, list[Target]] = {
    **WAN22,
    "width": [("Anchor Resize", "width")],
    "height": [("Anchor Resize", "height")],
    "prev_latent": [("Prev Latent", "latent")],
    "motion_latent_count": [("Image To Video", "motion_latent_count")],
    "svi_strength_high": [("SVI High", "strength_model")],
    "svi_strength_low": [("SVI Low", "strength_model")],
    "svi_high": [("SVI High", "lora_name")],
    "svi_low": [("SVI Low", "lora_name")],
    "latent_prefix": [("Save Latent", "filename_prefix")],
}

# Wan 2.2 Fun VACE (wan22_vace_join.api.json; "Image To Video" is WanVaceToVideo): masked video in-filling to join
# clips. No start image: the conditioning is a control video + masks (set_vace_control), plus an optional reference.
WAN22_VACE: dict[str, list[Target]] = {
    **{k: v for k, v in WAN22.items() if k not in ("image", "end_image")},
    "reference_image": [("Reference Image", "image")],
    "vace_strength": [("Image To Video", "strength")],
}

LORA_TITLE = "LoRA"
LORA2_TITLE = "LoRA 2"
END_IMAGE_TITLE = "End Image"
PREV_LATENT_TITLE = "Prev Latent"
REFERENCE_TITLE = "Reference Image"
SAVE_LATENT_TITLE = "Save Latent"
LIGHTX2V_TITLES = ("Lightx2v High", "Lightx2v Low")
OUTPUT_TITLE = "Save Frames"
OPTIONAL_TITLES = {LORA_TITLE, LORA2_TITLE, END_IMAGE_TITLE, PREV_LATENT_TITLE, REFERENCE_TITLE, *LIGHTX2V_TITLES}
# Back-compat alias: the Wan 2.1 map.
PARAMS = WAN21


def resolve_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def _titles(wf: dict) -> set[str]:
    return {n.get("_meta", {}).get("title") for n in wf.values()}


def param_map(wf: dict) -> dict[str, list[Target]]:
    if any(n.get("_meta", {}).get("title") == "Image To Video" and n.get("class_type") == "WanVaceToVideo"
           for n in wf.values()):
        return WAN22_VACE
    t = _titles(wf)
    if "SVI High" in t:
        return WAN22_SVI
    return WAN22 if "Sampler High" in t else WAN21


def load_template(path: str | Path) -> dict:
    wf = json.loads(resolve_path(path).read_text())
    if "nodes" in wf and "links" in wf:
        raise ValueError(f"{path} is a UI-format workflow; export it with 'Export (API)' instead")
    validate(wf)
    return wf


def _is_link(v) -> bool:
    return isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], int)


def validate(wf: dict) -> None:
    titles: dict[str, str] = {}
    for nid, node in wf.items():
        title = node.get("_meta", {}).get("title")
        if title in titles:
            raise ValueError(f"duplicate node title {title!r} ({titles[title]}, {nid})")
        titles[title] = nid
        for k, v in node.get("inputs", {}).items():
            if _is_link(v) and v[0] not in wf:
                raise ValueError(f"node {nid} input {k} links to missing node {v[0]}")
    for param, targets in param_map(wf).items():
        for title, _ in targets:
            if title not in titles and title not in OPTIONAL_TITLES:
                raise ValueError(f"workflow has no node titled {title!r} (needed for {param})")


def node_by_title(wf: dict, title: str) -> tuple[str, dict]:
    for nid, node in wf.items():
        if node.get("_meta", {}).get("title") == title:
            return nid, node
    raise KeyError(f"no node titled {title!r}")


def bypass_lora(wf: dict) -> dict:
    """Remove the LoRA node and wire its model input straight through (zero-shot baseline)."""
    return bypass_node(wf, LORA_TITLE)


def bypass_node(wf: dict, title: str) -> dict:
    """Remove a model-in/model-out node (e.g. a LoRA loader) and rewire its consumers to its input."""
    try:
        lid, lnode = node_by_title(wf, title)
    except KeyError:
        return wf
    src = lnode["inputs"]["model"]
    del wf[lid]
    for node in wf.values():
        for k, v in node.get("inputs", {}).items():
            if _is_link(v) and v[0] == lid:
                node["inputs"][k] = list(src)
    return wf


def build_prompt(template: dict, params: dict) -> dict:
    """Return a patched copy. Unknown params are ignored; `lora_name: None` bypasses the LoRA node."""
    wf = copy.deepcopy(template)
    pmap = param_map(wf)
    has_lora_node = LORA_TITLE in _titles(wf)
    if params.get("lora_name") and not has_lora_node:
        raise ValueError("this workflow has no LoRA node; LoRA isn't supported for it yet")
    if params.get("end_image") and END_IMAGE_TITLE not in _titles(wf):
        raise ValueError("job has an end_image but the workflow has no 'End Image' node; use wan22_flf2v.api.json")
    if END_IMAGE_TITLE in _titles(wf) and not params.get("end_image"):
        raise ValueError("this first-last-frame workflow needs an end_image")
    if params.get("lora2_name") and LORA2_TITLE not in _titles(wf):
        raise ValueError("this workflow has no 'LoRA 2' node; a second LoRA isn't supported for it")
    if not params.get("lora2_name"):
        wf = bypass_node(wf, LORA2_TITLE)
    if not params.get("lora_name"):
        wf = bypass_lora(wf)
    svi = pmap is WAN22_SVI
    if pmap is WAN22_VACE and not params.get("reference_image"):
        try:
            rid, _ = node_by_title(wf, REFERENCE_TITLE)
            del wf[rid]
        except KeyError:
            pass
        node_by_title(wf, "Image To Video")[1]["inputs"].pop("reference_image", None)
    if svi and not params.get("prev_latent"):
        # First segment: nothing to continue from, only the anchor (the official example's "Initial" step).
        try:
            pid, _ = node_by_title(wf, PREV_LATENT_TITLE)
            del wf[pid]
        except KeyError:
            pass
        node_by_title(wf, "Image To Video")[1]["inputs"].pop("prev_samples", None)
    if "lightx2v" in params and not params["lightx2v"]:
        for t in LIGHTX2V_TITLES:
            wf = bypass_node(wf, t)
    for param, value in params.items():
        if param not in pmap or value is None:
            continue
        for title, key in pmap[param]:
            if title not in _titles(wf):  # bypassed optional node
                continue
            node_by_title(wf, title)[1]["inputs"][key] = value
    if svi and not params.get("prev_latent"):
        node_by_title(wf, "Image To Video")[1]["inputs"]["motion_latent_count"] = 0
    if pmap in (WAN22, WAN22_SVI, WAN22_VACE):
        # Per-expert guidance (after `cfg`, which sets both): e.g. cfg_high 3.5 keeps prompt-following for the
        # motion while cfg_low 1.0 lets the low-noise style LoRA render without being pushed (Dec 5 tests).
        for key, title in (("cfg_high", "Sampler High"), ("cfg_low", "Sampler Low")):
            if params.get(key) is not None:
                node_by_title(wf, title)[1]["inputs"]["cfg"] = float(params[key])
        # Per-expert Lightx2v strength (after `lightx2v_strength`, which sets both). SVI's authors: 0.5 on the
        # high-noise expert, 1.0 on the low-noise one, against slow motion and the reference pose reappearing.
        for key, title in (("lightx2v_strength_high", "Lightx2v High"), ("lightx2v_strength_low", "Lightx2v Low")):
            if params.get(key) is not None and title in _titles(wf):
                node_by_title(wf, title)[1]["inputs"]["strength_model"] = float(params[key])
        # High-noise expert does the first part of the schedule, low-noise finishes it.
        steps = int(node_by_title(wf, "Sampler High")[1]["inputs"]["steps"])
        frac = float(params.get("switch_frac") or 0.5)
        switch = min(steps - 1, max(1, int(round(steps * frac))))
        node_by_title(wf, "Sampler High")[1]["inputs"]["end_at_step"] = switch
        node_by_title(wf, "Sampler Low")[1]["inputs"]["start_at_step"] = switch
    return wf


def set_start_frames(wf: dict, images: list[str]) -> dict:
    """Condition plain Wan I2V on several consecutive frames instead of one (continuing a previous segment).

    "Start Image" loads the first; one LoadImage + ImageBatch pair per further frame builds the batch that goes to
    "Image To Video".start_image. WanImageToVideo places them at frames 0..n-1 and marks latents 0..(n-1)//4 as
    given, so n = 1 + 4k (5, 9) fills whole latents (Wan's VAE: frame 0 alone, then 4 frames per latent).
    """
    return _set_frames(wf, images, "Start Image", "start_image")


def set_end_frames(wf: dict, images: list[str]) -> dict:
    """First-last-frame generation ending on several consecutive frames (a bridge INTO a clip's motion).
    WanFirstLastFrameToVideo puts them at the last n frames; n = 4k keeps whole latents (frames 1-4, 5-8, ...)."""
    return _set_frames(wf, images, "End Image", "end_image")


def _set_frames(wf: dict, images: list[str], title: str, input_name: str) -> dict:
    wf = copy.deepcopy(wf)
    sid, snode = node_by_title(wf, title)
    snode["inputs"]["image"] = images[0]
    if len(images) == 1:
        return wf
    nxt = max(int(k) for k in wf if k.isdigit()) + 1
    src = [sid, 0]
    for k, name in enumerate(images[1:], 2):
        lid, bid = str(nxt), str(nxt + 1)
        nxt += 2
        wf[lid] = {"class_type": "LoadImage", "inputs": {"image": name}, "_meta": {"title": f"{title} {k}"}}
        wf[bid] = {"class_type": "ImageBatch", "inputs": {"image1": src, "image2": [lid, 0]},
                   "_meta": {"title": f"{title} Batch {k}"}}
        src = [bid, 0]
    node_by_title(wf, "Image To Video")[1]["inputs"][input_name] = src
    return wf


GREY = 0x7F7F7F   # VACE's placeholder for frames to generate (0.5 after /255: becomes 0 when the node subtracts 0.5)


def set_vace_control(wf: dict, items: list[str | None], width: int, height: int) -> dict:
    """VACE conditioning from a per-frame list: an uploaded image name = a known frame (mask 0, kept), None = a frame
    to generate (grey placeholder, mask 1). Builds, from core nodes only, the control video (LoadImage per known
    frame, EmptyImage runs for the gaps, joined with ImageBatch) and the masks (black / white EmptyImage runs ->
    ImageBatch -> ImageToMask), and wires both into "Image To Video" (WanVaceToVideo)."""
    wf = copy.deepcopy(wf)
    vid, vnode = node_by_title(wf, "Image To Video")
    nxt = max(int(k) for k in wf if k.isdigit()) + 1

    def add(cls: str, title: str, **inputs) -> list:
        nonlocal nxt
        nid = str(nxt)
        nxt += 1
        wf[nid] = {"class_type": cls, "inputs": inputs, "_meta": {"title": title}}
        return [nid, 0]

    def chain(parts: list[list], title: str) -> list:
        out = parts[0]
        for k, p in enumerate(parts[1:], 2):
            out = add("ImageBatch", f"{title} Batch {k}", image1=out, image2=p)
        return out

    video, masks = [], []
    i = 0
    while i < len(items):
        j = i
        while j < len(items) and (items[j] is None) == (items[i] is None):
            j += 1
        if items[i] is None:
            video.append(add("EmptyImage", f"VACE Gap {i}", width=width, height=height, batch_size=j - i, color=GREY))
            masks.append(add("EmptyImage", f"VACE Mask Gen {i}", width=width, height=height, batch_size=j - i,
                             color=0xFFFFFF))
        else:
            video += [add("LoadImage", f"VACE Frame {k}", image=items[k]) for k in range(i, j)]
            masks.append(add("EmptyImage", f"VACE Mask Keep {i}", width=width, height=height, batch_size=j - i,
                             color=0))
        i = j
    vnode["inputs"]["control_video"] = chain(video, "VACE Video")
    vnode["inputs"]["control_masks"] = add("ImageToMask", "VACE Masks", image=chain(masks, "VACE Mask"), channel="red")
    vnode["inputs"].update(width=width, height=height, length=len(items))
    return wf
