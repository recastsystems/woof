"""A recipe or roster ensemble prepares with the geography root its config saved (woof.ensemble.recipe_door).

Breakage held shut: `woof go CONFIG --roster storm-scale-8` on a config written by `woof domain --geog-root DIR`
refused every member for missing geography indexes under the default root (3.0.14's recipe door read only
--geog-root and the default; the plain door reads the config's [static] geog_root).
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from woof.ensemble import recipe_door


def test_the_config_saved_root_is_used_without_the_flag(tmp_path, monkeypatch):
    monkeypatch.delenv("GPUWM_WPS_GEOG", raising=False)
    staged = tmp_path / "WPS_GEOG"
    staged.mkdir()
    raw = {"static": {"geog_root": str(staged)}}
    config = tmp_path / "case.toml"
    assert recipe_door.recipe_geog_root(SimpleNamespace(geog_root=None), raw, config) == staged.resolve()


def test_the_flag_wins_and_a_config_without_one_takes_the_default(tmp_path, monkeypatch):
    from woof.geog_assets import default_geog_root
    flag = tmp_path / "flag"
    raw = {"static": {"geog_root": str(tmp_path / "saved")}}
    config = tmp_path / "case.toml"
    assert recipe_door.recipe_geog_root(SimpleNamespace(geog_root=str(flag)), raw, config) == flag.resolve()
    assert recipe_door.recipe_geog_root(SimpleNamespace(), {}, config) == default_geog_root()
