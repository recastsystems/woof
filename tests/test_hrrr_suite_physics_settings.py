"""The HRRR suite runs what HRRR runs with it, from every start.

The breakage: the package had HRRR's between-call sunshine, terrain drag, aerosol
dimming, lakes, partial sea ice and blended land types, and a file ``woof
domain`` wrote for the HRRR suite left every one of them off.
"""
import tomllib
from datetime import datetime

import pytest

from woof import domain_wizard as wizard
from woof import physics_catalog as catalog
from woof.hrrr_route_inputs import ROUTE_DEFAULT_PHYSICS_PROFILE as HRRR_SUITE

COARSE_SUITE = "thompson-mp28-mynn-gsd41-mynn-ruc-grell-freitas-rrtmg-legacy-v1"
#: Every grid's, against hrrr_wrf.nl.
EVERY_GRID = {"swint_opt": 1, "gwd_opt": 3, "aer_opt": 3, "sf_lake_physics": 1,
              "fractional_seaice": 1, "seaice_threshold": 271.4, "mosaic_lu": 1, "mosaic_soil": 1}


def _authored(profile, source, grids=((64, 64),), ratios=()):
    text = wizard.render_config(
        name="hrrr suite physics", start_time=datetime(2026, 12, 19, 12), hours=2,
        projection=wizard._projection_entries(44.0, -85.0, "auto"),
        dims=list(grids), ratios=ratios, root_dx_m=3000.0,
        fetch_hints=wizard._candidate_fetch_hints(source), case_data=None, profile=profile)
    return text, wizard.experiment_from_text(text, source="suite.toml")


@pytest.mark.parametrize("profile", [HRRR_SUITE, COARSE_SUITE])
@pytest.mark.parametrize("source", ["hrrr", "gfs", "ecmwf-open-data"])
def test_every_grid_of_the_suite_runs_them_from_every_start(profile, source):
    _, exp = _authored(profile, source, grids=((64, 64), (63, 63)), ratios=(3,))
    for domain in exp.domains:
        assert {key: getattr(domain.run, key) for key in EVERY_GRID} == EVERY_GRID, domain.grid_id


@pytest.mark.parametrize("value", [0, 1])
def test_a_file_is_the_suite_with_or_without_blended_land_types(value):
    from woof.physics_compat import identify_single_domain_profile
    from woof.prepared_single_domain_forecast import named_profile_config_conflicts

    text, _ = _authored(HRRR_SUITE, "gfs")
    for key in ("mosaic_lu", "mosaic_soil"):
        assert text.count(f"{key} = 1\n") == 1 and f"{key} = 0" not in text
        text = text.replace(f"{key} = 1\n", f"{key} = {value}\n")
    run = wizard.experiment_from_text(text, source="suite.toml").domains[0].run
    assert identify_single_domain_profile(run) == HRRR_SUITE
    assert not named_profile_config_conflicts(text, source="gfs", profile=HRRR_SUITE)


def test_another_suite_keeps_its_own():
    _, exp = _authored(wizard.DEFAULT_PHYSICS_PROFILE, "gfs")
    assert exp.domains[0].run.swint_opt == 0


@pytest.mark.parametrize("choices, dropped", [
    ({"radiation": "wrf-rrtm-dudhia"}, {"swint_opt", "aer_opt"}),
    ({"radiation": "new-goddard"}, {"swint_opt", "aer_opt"}),
    ({"radiation": "rte-rrtmgp"}, {"aer_opt"}), ({"microphysics": "thompson-mp8"}, {"aer_opt"}),
    ({"pbl": "keps"}, {"gwd_opt"})])
def test_a_scheme_that_cannot_read_one_drops_it_instead_of_refusing_the_mix(tmp_path, choices, dropped):
    from woof.experiment import load_experiment

    text, _ = _authored(HRRR_SUITE, "gfs")
    path = tmp_path / "mix.toml"
    path.write_text(catalog.apply_to_experiment(
        text, {"suite": HRRR_SUITE, "source": "gfs", "choices": choices}), encoding="utf-8")
    run = load_experiment(path).domains[0].run
    assert {key for key in EVERY_GRID if not getattr(run, key)} == dropped
    # The fork's cloud wrapper lives on legacy RRTMG alone; every mix keeps a shortwave.
    assert run.rrtmg_cloud_optics_form == ("wrf_461" if "radiation" in choices else "noaa_wrf39")
    assert run.alb_sol == 1


@pytest.mark.parametrize("source", ["gfs", "hrrr"])
def test_another_suite_named_on_the_file_runs_its_own_settings(tmp_path, source):
    """It kept HRRR's under the other suite's name: half of each."""
    from woof.experiment import load_experiment
    from woof.physics_source_defaults import suite_physics_defaults

    other = "thompson-mp8-mynn-mynn-ruc-rte-rrtmgp-v1"
    text, _ = _authored(HRRR_SUITE, source)
    _, written = _authored(other, source)
    path = tmp_path / "mix.toml"
    path.write_text(catalog.apply_to_experiment(text, {"suite": other, "source": source}), encoding="utf-8")
    run = load_experiment(path).domains[0].run
    for key in suite_physics_defaults(HRRR_SUITE):
        assert getattr(run, key) == getattr(written.domains[0].run, key), key


def test_a_stated_value_is_kept():
    text, _ = _authored(HRRR_SUITE, "gfs")
    assert text.count("swint_opt = 1\n") == 1
    assert tomllib.loads(text)["shared"]["swint_opt"] == 1
    edited = text.replace("swint_opt = 1\n", "swint_opt = 0\n")
    assert wizard.experiment_from_text(edited, source="suite.toml").domains[0].run.swint_opt == 0


def _authored_at(profile, root_dx_m, grids, ratios):
    text = wizard.render_config(
        name="coarse suite closure", start_time=datetime(2026, 12, 19, 12), hours=2,
        projection=wizard._projection_entries(14.6, 121.0, "auto"),
        dims=list(grids), ratios=ratios, root_dx_m=root_dx_m,
        fetch_hints=wizard._candidate_fetch_hints("gfs"), case_data=None, profile=profile)
    return text, wizard.experiment_from_text(text, source="suite.toml")


def test_the_coarse_suite_runs_grell_freitas_on_closure_10():
    """The 16-member mean rained in a 2 to 4 cell hatch on 60 s and adaptive steps (Manila, 12 km); closure 10 did not."""
    from woof.physics_source_defaults import suite_physics_defaults, suite_setting_is_read

    text, exp = _authored_at(COARSE_SUITE, 12000.0, ((64, 64), (64, 64)), (4,))
    pairs = [(d.run.cu_physics, d.run.clos_choice) for d in exp.domains]
    assert pairs == [(3, 10), (0, 0)], pairs  # a 3 km nest resolves convection
    _, exp = _authored_at(COARSE_SUITE, 12000.0, ((64, 64), (63, 63)), (3,))
    assert all(closure == (10 if cu == 3 else 0) for cu, closure in
               ((d.run.cu_physics, d.run.clos_choice) for d in exp.domains))
    assert "clos_choice" not in suite_physics_defaults(HRRR_SUITE)
    edited = text.replace("clos_choice = 10\n", "clos_choice = 0\n")
    assert edited != text
    assert wizard.experiment_from_text(edited, source="suite.toml").domains[0].run.clos_choice == 0
    assert suite_setting_is_read("clos_choice", {"cu_physics": 3})
    assert not suite_setting_is_read("clos_choice", {"cu_physics": 1})


def test_the_closure_is_not_written_where_no_grid_convects():
    """Named on a 3 km grid the suite's cumulus is retired, and a closure beside no Grell scheme was refused."""
    text, exp = _authored_at(COARSE_SUITE, 3000.0, ((64, 64), (63, 63)), (3,))
    assert "clos_choice" not in text
    assert {(d.run.cu_physics, d.run.clos_choice) for d in exp.domains} == {(0, 0)}


@pytest.mark.parametrize("source", ["hrrr", "gfs", "ecmwf-open-data"])
def test_the_suite_runs_hrrrs_sun_angle_albedo_and_cloud_radii_from_every_start(source):
    """hrrr_wrf.nl sets alb_sol = 1, and HRRR's RRTMG wrapper sizes MYNN's subgrid cloud
    at 5.4 um over land and 9.6 um over water (WRF 4.6.1's: 7.5 and 10.5).  An HRRR start
    took alb_sol from its recipe alone; a GFS or ECMWF start of the same suite ran neither."""
    _, exp = _authored(HRRR_SUITE, source)
    run = exp.domains[0].run
    assert (run.alb_sol, run.rrtmg_cloud_optics_form) == (1, "noaa_wrf39")
