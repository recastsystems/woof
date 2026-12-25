"""A domain tree's physics by the spacing of each grid.

The breakage: adding a 500 m nest under a 12-3-1 km ladder moved every grid,
the 12 km one included, from the HRRR suite to the sub-km suite and dropped
HRRR's snow, leaf-area and irrigation settings (which cut a 4.5 F warm bias to
3.4 F), and a ladder's 12 km grid ran with no cumulus at all.
"""

from __future__ import annotations

import tomllib

import pytest

from woof.cli import main as cli_main
from woof.hrrr_route_inputs import ROUTE_DEFAULT_PHYSICS_PROFILE as HRRR_SUITE

SUB_KM_SUITE = "thompson-mp8-mynn-mynn-ruc-rte-rrtmgp-v1"
LAND = ("ruc_irrigation", "ruc_snow", "rdlai2d", "usemonalb")


def _ladder(tmp_path, source, ladder):
    out = tmp_path / f"{source}-{ladder}.toml"
    rc = cli_main(["domain", "--point=37.6,-87.5", "--card", "48gb",
                   "--ladder", ladder, "--source", source,
                   "--cycle", "2025-05-16T18", "--hours", "3", "--out", str(out)])
    assert rc == 0
    text = out.read_text(encoding="utf-8")
    return text, tomllib.loads(text)


def _physics(doc, grids):
    shared = {k: v for k, v in doc["shared"].items() if k not in ("eta_levels",)}
    domains = [{k: v for k, v in d.items()
                if k in ("cu_physics", "cudt_minutes", "radt")}
               for d in doc["domain"][:grids]]
    return shared, domains


@pytest.mark.parametrize("source", ["gfs", "hrrr"])
def test_a_500_m_nest_leaves_the_coarser_grids_as_they_were(tmp_path, source):
    text_1km, one = _ladder(tmp_path, source, "12-3-1")
    text_500, half = _ladder(tmp_path, source, "12-3-1-0.5")
    assert f"# PHYSICS: {HRRR_SUITE}" in text_500
    shared_1km, domains_1km = _physics(one, 3)
    shared_500, domains_500 = _physics(half, 3)
    assert shared_500 == shared_1km
    assert domains_500 == domains_1km
    assert {key: shared_500[key] for key in LAND} == {
        "ruc_irrigation": "wrf_45", "ruc_snow": "wrf_45", "rdlai2d": True, "usemonalb": True}


def test_the_sub_km_row_gives_way_to_a_storm_scale_suite_of_its_own_schemes():
    from woof.physics_menu import default_profile_for, spacing_default_rows

    assert default_profile_for("gfs", 500.0, 4) == HRRR_SUITE
    assert default_profile_for("gfs", 750.0, 1) == HRRR_SUITE
    row = spacing_default_rows("gfs", 4)[0]
    assert row["profile_id"] == SUB_KM_SUITE and not row["admitted"]
    assert "already Thompson, MYNN and RUC" in row["why_not"]


def test_every_ruc_suite_takes_hrrrs_land_settings():
    from woof.physics_source_defaults import suite_physics_defaults

    hrrr = {key: suite_physics_defaults(HRRR_SUITE)[key] for key in LAND}
    for suite in (SUB_KM_SUITE, "tempo-mynn-mynn-ruc-rte-rrtmgp-v1",
                  "wsm6-mynn-mynn-ruc-rte-rrtmgp-v1"):
        assert {key: suite_physics_defaults(suite).get(key) for key in LAND} == hrrr, suite
    assert not set(LAND) & set(suite_physics_defaults(
        "morrison-mp10-ysu-mm5-noah-kf-rte-rrtmgp-v1"))


def test_a_ladders_coarse_grids_run_the_suites_cumulus(tmp_path):
    _text, doc = _ladder(tmp_path, "gfs", "12-3")
    assert [d["cu_physics"] for d in doc["domain"]] == [3, 0]
    assert doc["domain"][0]["cudt_minutes"] == 0.0
    from woof.experiment import load_experiment
    path = tmp_path / "gfs-12-3.toml"
    exp = load_experiment(path)
    assert [int(dc.run.cu_physics) for dc in exp.domains] == [3, 0]


def test_the_physics_check_describes_the_cumulus_a_trees_coarse_root_runs():
    """The check read a 9 km root with a 3 km nest as running no cumulus where the file runs Grell-Freitas."""
    from woof import physics_catalog as pc

    verdict = pc.check({"source": "hrrr", "dx_km": 9.0, "finest_dx_km": 3.0, "domains": 2})
    assert verdict["resolved"]["cumulus"] != "off"
    assert verdict["named_suite"] == verdict["default_suite"]
    assert verdict["cost"]["relative"] == 1.0
    one = pc.check({"source": "hrrr", "dx_km": 3.0})
    assert one["resolved"]["cumulus"] == "off"
