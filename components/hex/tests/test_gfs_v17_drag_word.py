"""The opt-in GFS v17 drag on the WOOF-ArWen route (woof.hex.arwen_gfs_drag): its words, and what they refuse."""
import pytest

from woof.hex import arwen_gfs_drag as gd
from woof.hex.errors import ConfigurationRefusal


def test_off_is_the_default_and_spelling_it_off_changes_nothing():
    assert gd.request_from({}).enabled is False
    assert gd.request_from({"gfs_v17_drag": False}) == gd.request_from({})


def test_on_needs_the_engine_orographic_drag_off():
    with pytest.raises(ConfigurationRefusal) as caught:
        gd.request_from({"gfs_v17_drag": True})
    assert "config_gwdo_scheme=off" in str(caught.value.declaration)
    ok = gd.request_from({"gfs_v17_drag": "true", "config_gwdo_scheme": "off"})
    assert ok.enabled and ok.precision == "single"
    assert gd.request_from({"gfs_v17_drag": True, "config_gwdo_scheme": "off",
                            "gfs_v17_drag_precision": "double"}).precision == "double"


def test_it_refuses_the_non_stationary_drag_twice_and_a_stray_precision():
    with pytest.raises(ConfigurationRefusal):
        gd.request_from({"gfs_v17_drag": True, "config_gwdo_scheme": "off", "config_ngw_scheme": True})
    with pytest.raises(ConfigurationRefusal):
        gd.request_from({"gfs_v17_drag_precision": "double"})
    with pytest.raises(ConfigurationRefusal):
        gd.request_from({"gfs_v17_drag": True, "config_gwdo_scheme": "off", "gfs_v17_drag_precision": "half"})


def test_the_suite_row_records_the_words():
    from woof.hex.physics_suites import resolve_physics
    try:
        base = resolve_physics("tempo_edmf", {"config_gwdo_scheme": "off"}, mesh="x1.163842")
    except Exception:
        pytest.skip("the installed engine cannot resolve tempo_edmf here")
    on = resolve_physics("tempo_edmf", {"config_gwdo_scheme": "off", "gfs_v17_drag": True,
                                        "gfs_v17_drag_precision": "double"}, mesh="x1.163842")
    off = resolve_physics("tempo_edmf", {"config_gwdo_scheme": "off", "gfs_v17_drag": False}, mesh="x1.163842")
    assert dict(on.engine_physics)["gwd_opt"] == 0
    assert on.overrides["gfs_v17_drag"] is True and on.overrides["gfs_v17_drag_precision"] == "double"
    assert dict(off.overrides) == dict(base.overrides)
