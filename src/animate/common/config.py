"""YAML config loading with ${VAR} expansion and a single ANIMATE_ROOT for all data paths."""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

DEFAULT_ROOT = "/scratch/{user}/animate"
# Matches only innermost ${VAR} / ${VAR:-default}; expansion loops so defaults can nest.
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^${}]*))?\}")


def animate_root() -> Path:
    """Root for data, models, runs, outputs. Override with ANIMATE_ROOT (tests use a temp dir)."""
    env = os.environ.get("ANIMATE_ROOT")
    if env:
        return Path(env)
    return Path(DEFAULT_ROOT.format(user=os.environ.get("USER", "user")))


def _expand(value: Any, extra: dict[str, str]) -> Any:
    if isinstance(value, str):
        def sub(m: re.Match) -> str:
            name, default = m.group(1), m.group(2)
            if name in extra:
                return extra[name]
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            raise KeyError(f"config references ${{{name}}} but it is not set")
        for _ in range(10):
            new = _VAR.sub(sub, value)
            if new == value:
                break
            value = new
        return value
    if isinstance(value, dict):
        return {k: _expand(v, extra) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, extra) for v in value]
    return value


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    """Load a YAML config.

    - `extends: other.yaml` (relative to this file) is merged underneath.
    - `${VAR}` / `${VAR:-default}` expand from the environment; ANIMATE_ROOT is always defined.
    """
    path = Path(path)
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    parent = raw.pop("extends", None)
    if parent:
        base = load_config(path.parent / parent)
        raw = deep_merge(base, raw)
    if overrides:
        raw = deep_merge(raw, overrides)
    return _expand(raw, {"ANIMATE_ROOT": str(animate_root())})


def parse_overrides(pairs: list[str] | None) -> dict:
    """Turn ["train.network_dim=16", "run_id=foo"] into a nested dict (values parsed as YAML)."""
    out: dict = {}
    for pair in pairs or []:
        key, _, val = pair.partition("=")
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return out
