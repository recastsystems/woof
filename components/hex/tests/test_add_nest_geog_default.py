"""0.7.6 walk: add-nest without --geog started prep with no --geog-root (exit 64 in 5 s)."""

from __future__ import annotations

import inspect
import sys
import types

from woof.hex import add_nest_door


def test_the_nest_takes_gpuwm_default_geography_when_no_geog_is_given(tmp_path, monkeypatch):
    staged = tmp_path / "WPS_GEOG"
    staged.mkdir()
    fake = types.ModuleType("woof.rustwx_static")
    fake.default_geog_root = lambda: staged
    monkeypatch.setitem(sys.modules, "woof.rustwx_static", fake)
    import woof
    monkeypatch.setattr(woof, "rustwx_static", fake, raising=False)
    assert add_nest_door.nest_geog(None) == str(staged)
    assert add_nest_door.nest_geog(tmp_path / "mine") == str(tmp_path / "mine")
    fake.default_geog_root = lambda: None
    assert add_nest_door.nest_geog(None) is None


def test_prep_and_the_domain_read_the_resolved_root():
    source = inspect.getsource(add_nest_door.add_nest)
    assert "geog = nest_geog(arguments.geog)" in source
    assert '["--geog-root", geog]' in source and "geog=geog" in source
    assert "arguments.geog" not in source.replace("nest_geog(arguments.geog)", "")


def test_a_prep_that_ends_early_names_its_last_line(tmp_path):
    log = tmp_path / "prep.log"
    log.write_text("starting\ninvalid or missing run arguments: --geog-root\n\n")
    assert add_nest_door._last_line(log) == "invalid or missing run arguments: --geog-root"
    assert add_nest_door._last_line(tmp_path / "none.log") == ""
