"""The host's base theme (WOOF_HEX_THEME_BASE) lies under every map theme the render door writes, and is the renderer's
theme where the door writes none: WOOF's curved wind arrows reach maps the doors draw inside themselves."""
import json
from pathlib import Path

from woof.hex import render_door as rd


def test_unset_every_map_is_drawn_as_before(tmp_path, monkeypatch):
    monkeypatch.delenv(rd.THEME_BASE_ENV, raising=False)
    monkeypatch.delenv("RUSTWX_THEME", raising=False)
    monkeypatch.setenv("WOOF_HEX_THEME_LEVELS", json.dumps({"apcp": [0.1, 1, 5]}))
    theme = json.loads(Path(rd.source_credit_theme(tmp_path, "GFS", 1200, 900, credit="")).read_text())
    assert "extends" not in theme
    assert "RUSTWX_THEME" not in rd.renderer_environment(tmp_path)


def test_the_base_is_extended_by_each_map_theme_and_named_where_none_is_written(tmp_path, monkeypatch):
    base = tmp_path / "wind.json"
    base.write_text(json.dumps({"wind": {"arrows": "curved-quivers"}}))
    monkeypatch.setenv(rd.THEME_BASE_ENV, str(base))
    monkeypatch.delenv("RUSTWX_THEME", raising=False)
    monkeypatch.setenv("WOOF_HEX_THEME_LEVELS", json.dumps({"apcp": [0.1, 1, 5]}))
    theme = json.loads(Path(rd.source_credit_theme(tmp_path, "GFS", 1200, 900, credit="")).read_text())
    assert theme["extends"] == str(base.resolve()) and theme["colormaps"]["levels"] == {"apcp": [0.1, 1, 5]}
    assert rd.renderer_environment(tmp_path)["RUSTWX_THEME"] == str(base.resolve())
    monkeypatch.setenv("RUSTWX_THEME", "/host/own.json")
    assert rd.renderer_environment(tmp_path)["RUSTWX_THEME"] == "/host/own.json", "a host's own theme is kept"


def test_a_base_naming_no_file_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv(rd.THEME_BASE_ENV, str(tmp_path / "missing.json"))
    monkeypatch.delenv("RUSTWX_THEME", raising=False)
    assert rd.host_base_theme() is None
    assert "RUSTWX_THEME" not in rd.renderer_environment(tmp_path)
