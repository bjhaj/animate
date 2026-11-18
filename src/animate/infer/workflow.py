"""Patch a ComfyUI API-format workflow by node *title*, so re-exports from the UI don't break us.

Keep these node titles when editing the workflow in ComfyUI (right-click node > Title).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

# param -> (node title, input name)
PARAMS: dict[str, tuple[str, str]] = {
    "image": ("Start Image", "image"),
    "prompt": ("Positive Prompt", "text"),
    "negative": ("Negative Prompt", "text"),
    "seed": ("Sampler", "seed"),
    "steps": ("Sampler", "steps"),
    "cfg": ("Sampler", "cfg"),
    "sampler": ("Sampler", "sampler_name"),
    "scheduler": ("Sampler", "scheduler"),
    "shift": ("Model Sampling", "shift"),
    "width": ("Image To Video", "width"),
    "height": ("Image To Video", "height"),
    "length": ("Image To Video", "length"),
    "unet": ("Diffusion Model", "unet_name"),
    "text_encoder": ("Text Encoder", "clip_name"),
    "clip_vision": ("CLIP Vision", "clip_name"),
    "vae": ("VAE", "vae_name"),
    "lora_name": ("LoRA", "lora_name"),
    "lora_strength": ("LoRA", "strength_model"),
    "filename_prefix": ("Save Frames", "filename_prefix"),
}
LORA_TITLE = "LoRA"
OUTPUT_TITLE = "Save Frames"


def resolve_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def load_template(path: str | Path) -> dict:
    wf = json.loads(resolve_path(path).read_text())
    if "nodes" in wf and "links" in wf:
        raise ValueError(f"{path} is a UI-format workflow; export it with 'Export (API)' instead")
    validate(wf)
    return wf


def _is_link(v) -> bool:
    return isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], int)


def validate(wf: dict) -> None:
    titles = {}
    for nid, node in wf.items():
        title = node.get("_meta", {}).get("title")
        if title in titles:
            raise ValueError(f"duplicate node title {title!r} ({titles[title]}, {nid})")
        titles[title] = nid
        for k, v in node.get("inputs", {}).items():
            if _is_link(v) and v[0] not in wf:
                raise ValueError(f"node {nid} input {k} links to missing node {v[0]}")
    for param, (title, _) in PARAMS.items():
        if title not in titles and title != LORA_TITLE:
            raise ValueError(f"workflow has no node titled {title!r} (needed for {param})")


def node_by_title(wf: dict, title: str) -> tuple[str, dict]:
    for nid, node in wf.items():
        if node.get("_meta", {}).get("title") == title:
            return nid, node
    raise KeyError(f"no node titled {title!r}")


def bypass_lora(wf: dict) -> dict:
    """Remove the LoRA node and wire its model input straight through (zero-shot baseline)."""
    try:
        lid, lnode = node_by_title(wf, LORA_TITLE)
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
    """Return a patched copy. `lora_name: None` (or missing) bypasses the LoRA node."""
    wf = copy.deepcopy(template)
    if not params.get("lora_name"):
        wf = bypass_lora(wf)
    for param, value in params.items():
        if param not in PARAMS or value is None:
            continue
        title, key = PARAMS[param]
        if title == LORA_TITLE and not params.get("lora_name"):
            continue
        _, node = node_by_title(wf, title)
        node["inputs"][key] = value
    return wf
