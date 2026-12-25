"""A real-data file whose schemes name a shipped suite runs that suite's own switches it leaves out.

THE BREAKAGE: ``woof domain`` writes the HRRR suite's switches beside its
schemes (swint_opt 1, aer_opt 3, mosaic_lu and mosaic_soil 1, rdlai2d and
usemonalb true, ...), but a hand-written file with the same schemes that left
them out ran WRF's defaults (no aerosol, one land type per cell, the table's
albedo and leaf area) and still loaded as the suite.  Iowa, ECMWF 28 Jul 2026
06Z at 3 km: 2 m temperature 2.2 C warm and dew point 1.8 C dry at 20Z against
55 stations; with the suite's switches, 1.3 C and 1.0 C.
"""
import pytest

from woof.experiment import load_experiment
from woof.written_settings import fill_omitted_suite_switches

HRRR_SCHEMES = """mp_physics = 28
moist = true
moist_cq = true
bl_pbl_physics = 5
bl_mynn_version = "gsd_41"
sf_sfclay_physics = 5
sf_surface_physics = 3
num_soil_layers = 9
ra_lw_physics = 4
ra_sw_physics = 4
ra_physics = 0
ra_rrtmg_variant = "rrtmg_legacy"
"""
FILE = """
[experiment]
name = "hand"
start_time = 2026-07-28T06:00:00
run_seconds = 21600.0
restart_interval_s = 0.0
[projection]
map_proj = "lambert"
ref_lat = 41.6
ref_lon = -91.8
truelat1 = 31.6
truelat2 = 51.6
stand_lon = -91.8
[shared]
nz = 49
ztop = 20000.0
p_top = 5000.0
{shared}
[[domain]]
grid_id = 1
parent_id = 0
i_parent_start = 1
j_parent_start = 1
parent_grid_ratio = 1
parent_time_step_ratio = 1
nx = 80
ny = 64
time_step = 12
dx = 3000.0
radt = 15.0
cu_physics = 0
specified = true
nested = false
history_interval_s = 3600.0

[fetch]
source = "ecmwf-open-data"
cycle = "2026-07-28T06"
hours = 6
out = "data/forecast"
cadence = 3
"""
SUITE = {"swint_opt": 1, "aer_opt": 3, "mosaic_lu": 1, "mosaic_soil": 1,
         "rdlai2d": True, "usemonalb": True}


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    # A test before this one may have fixed the process's numerics by building a kernel.
    from woof import numerics, wrf_exact
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setattr(wrf_exact, "ENABLED", False)


def _run(tmp_path, shared=HRRR_SCHEMES):
    path = tmp_path / "hand.toml"
    path.write_text(FILE.format(shared=shared), encoding="utf-8")
    return load_experiment(path).root.run


def test_a_file_with_the_hrrr_suites_schemes_runs_its_switches(tmp_path, capsys):
    run = _run(tmp_path)
    assert {key: getattr(run, key) for key in SUITE} == SUITE
    assert (run.v_mom_adv_order, run.v_sca_adv_order) == (5, 5)
    assert "thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1" in capsys.readouterr().err


def test_a_written_switch_keeps_its_value(tmp_path):
    run = _run(tmp_path, HRRR_SCHEMES + "aer_opt = 0\nmosaic_lu = 0\nv_mom_adv_order = 3\n")
    assert (run.aer_opt, run.mosaic_lu, run.v_mom_adv_order, run.v_sca_adv_order) == (0, 0, 3, 5)
    assert (run.swint_opt, run.mosaic_soil, run.rdlai2d) == (1, 1, True)


def test_the_outermost_grids_transport_does_not_reach_a_nest(tmp_path):
    path = tmp_path / "nested.toml"
    nest = """
[[domain]]
grid_id = 2
parent_id = 1
i_parent_start = 20
j_parent_start = 16
parent_grid_ratio = 3
parent_time_step_ratio = 3
nx = 90
ny = 90
radt = 15.0
cu_physics = 0
specified = false
nested = true
history_interval_s = 3600.0
"""
    path.write_text(FILE.format(shared=HRRR_SCHEMES).replace("\n[fetch]", nest + "\n[fetch]"), encoding="utf-8")
    outer, inner = (domain.run for domain in load_experiment(path).domains)
    assert (outer.v_mom_adv_order, outer.v_sca_adv_order, inner.v_mom_adv_order, inner.v_sca_adv_order) == (5, 5, 3, 3)
    assert outer.aer_opt == inner.aer_opt == 3


def test_another_land_surface_is_not_the_suite(tmp_path):
    run = _run(tmp_path, HRRR_SCHEMES.replace("sf_surface_physics = 3",
                                              "sf_surface_physics = 2").replace(
        "num_soil_layers = 9", "num_soil_layers = 4"))
    assert (run.aer_opt, run.swint_opt, run.mosaic_lu) == (0, 0, 0)


@pytest.mark.parametrize("env", (("GPUWM_WRF_EXACT", "1"), ("GPUWM_NUMERICS", "strict")))
def test_strict_and_wrf_exact_keep_the_file_as_written(tmp_path, monkeypatch, env):
    import tomllib
    monkeypatch.setenv(*env)
    raw = tomllib.loads(FILE.format(shared=HRRR_SCHEMES))
    assert fill_omitted_suite_switches(raw, where="hand.toml") == {}
    assert not set(SUITE) & set(raw["shared"])


def test_a_file_that_sets_its_physics_mode_is_left_alone():
    import tomllib
    raw = tomllib.loads(FILE.format(shared=HRRR_SCHEMES))
    raw["experiment"]["physics_mode"] = "fast"
    assert fill_omitted_suite_switches(raw, where="hand.toml") == {}


def test_a_translated_namelist_keeps_wrfs_value_for_the_switches_it_omits():
    """An omitted aer_opt or swint_opt in a WRF namelist is WRF's 0; the
    import writes it, so a fast load does not fill HRRR's 3 and 1."""
    import re
    import tomllib
    from pathlib import Path
    from woof.experiment import build_experiment
    from woof.namelist_import import import_parsed_namelists, parse_namelist_text

    fixture = Path(__file__).parent / "fixtures/source_requests"
    text = (fixture / "hrrr_wrf.nl.c18c").read_text()
    text = re.sub(r"(?m)^ *(aer_opt|swint_opt|mosaic_lu|mosaic_soil) *=.*\n", "", text)
    wps = parse_namelist_text((fixture / "hrrr_namelist.wps.c18").read_text())
    toml_text, _ = import_parsed_namelists(
        wps, parse_namelist_text(text),
        wps_path="in-memory/namelist.wps", input_path="in-memory/hrrr_wrf.nl")
    shared = tomllib.loads(toml_text)["shared"]
    assert (shared["aer_opt"], shared["swint_opt"]) == (0, 0)
    raw = tomllib.loads(toml_text)
    assert fill_omitted_suite_switches(raw, where="translated") == {}
    run = build_experiment(raw, source="translated").root.run
    assert (run.aer_opt, run.swint_opt, run.mosaic_lu, run.mosaic_soil) == (0, 0, 0, 0)
