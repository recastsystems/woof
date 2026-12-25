"""Ready-made suites with Noah-MP and full radiation, and one with NOAA's RRFS v2 schemes.

Noah-MP came in three suites, all with WSM6 and all named "expert only"; no suite used TEMPO. A user who wanted either
wrote the settings by hand.
"""
import pytest

from woof.physics_compat import single_domain_runtime_switches
from woof.physics_menu import profile_route_blocker
from woof.physics_registry import TEMPLATE_ID_ALIASES, physics_registry

NEW = {
    "thompson-mp8-ysu-mm5-noahmp-rte-rrtmgp-v1": dict(mp_physics=8, bl_pbl_physics=1, sf_sfclay_physics=91,
                                                      sf_surface_physics=4),
    "thompson-mp8-mynn-mynn-noahmp-rte-rrtmgp-v1": dict(mp_physics=8, bl_pbl_physics=5, sf_sfclay_physics=5,
                                                        sf_surface_physics=4),
    "tempo-mynn-mynn-ruc-rte-rrtmgp-v1": dict(mp_physics=900, bl_pbl_physics=5, sf_sfclay_physics=5,
                                              sf_surface_physics=3, num_soil_layers=9),
}


@pytest.mark.parametrize("name", NEW)
def test_the_suite_runs_these_schemes_by_day_and_night(name):
    switches = single_domain_runtime_switches(name)
    assert {key: switches[key] for key in NEW[name]} == NEW[name]
    assert (switches["ra_lw_physics"], switches["ra_sw_physics"], switches["cu_physics"]) == (4, 4, 0)


@pytest.mark.parametrize("name", NEW)
@pytest.mark.parametrize("source", ["gfs", "hrrr", "rrfs", "era5"])
def test_every_door_offers_it(name, source):
    assert profile_route_blocker(name, source, domains=1) is None
    assert profile_route_blocker(name, source, domains=2) is None


def test_the_noahmp_names_are_plain_and_the_old_ones_still_open():
    old = [name for name in TEMPLATE_ID_ALIASES if name.endswith("-expert-only-v1")]
    assert len(old) == 3
    templates = physics_registry()["templates"]
    for name in old:
        assert TEMPLATE_ID_ALIASES[name] == name.replace("-expert-only", "") in templates
    for name, row in templates.items():
        assert "expert" not in " ".join([name, row["label"], *row.get("warnings", ())]).lower(), name


def test_the_catalog_has_an_rrfs_v2_preset():
    from woof.physics_catalog import presets
    row, = (row for row in presets() if row["id"] == "rrfs-v2-style")
    assert row["suite"] == "tempo-mynn-mynn-ruc-rte-rrtmgp-v1" and row["dx_km"] == 3.0
