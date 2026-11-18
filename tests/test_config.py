import pytest

from animate.common.config import load_config, parse_overrides


def test_expand_and_extends(tmp_path, root, monkeypatch):
    (tmp_path / "base.yaml").write_text("a: 1\npaths:\n  runs: ${ANIMATE_ROOT}/runs\n  x: ${NOPE:-fallback}\n")
    (tmp_path / "child.yaml").write_text("extends: base.yaml\na: 2\nb: ${HOME_X}\n")
    monkeypatch.setenv("HOME_X", "hx")
    cfg = load_config(tmp_path / "child.yaml", parse_overrides(["paths.x=over", "c.d=3"]))
    assert cfg["a"] == 2 and cfg["b"] == "hx" and cfg["c"]["d"] == 3
    assert cfg["paths"]["runs"] == f"{root}/runs"
    assert cfg["paths"]["x"] == "over"


def test_missing_var_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("DEFINITELY_UNSET", raising=False)
    (tmp_path / "c.yaml").write_text("a: ${DEFINITELY_UNSET}\n")
    with pytest.raises(KeyError):
        load_config(tmp_path / "c.yaml")


def test_repo_configs_load(root):
    from pathlib import Path
    for p in sorted(Path(__file__).parents[1].joinpath("configs").glob("*.yaml")):
        cfg = load_config(p)
        assert isinstance(cfg, dict), p
