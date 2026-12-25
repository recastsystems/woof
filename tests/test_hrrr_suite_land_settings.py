"""The HRRR suite runs HRRR's land settings from every start.

The breakage: ``woof domain`` wrote HRRR's monthly leaf area and albedo, its
irrigation and its snow scheme for an HRRR start alone.  The same suite from GFS
or ECMWF ran the land-use table's leaf area (4.6 on the Gulf Coast in December
against HRRR's 1.4), and WRF 4.6.1's snow scheme, which holds the ground under
melting snow at 0 C and averages that into the whole cell on every step: 8 %
snow cover took nearly all the heat out of a thawing cell's skin, and more of it
the shorter the step.  The 2 m form stays the file's own: it was better at night
in one case and worse in another.
"""

from __future__ import annotations

import tomllib
from datetime import datetime

import pytest

from woof import domain_wizard as wizard
from woof.hrrr_route_inputs import ROUTE_DEFAULT_PHYSICS_PROFILE as HRRR_SUITE
from woof.physics_source_defaults import (recipe_physics_defaults,
                                           suite_physics_defaults,
                                           suite_snow_note)

OTHER_RUC_SUITE = "thompson-mp8-mynn-mynn-ruc-rte-rrtmgp-v1"
HRRR_PHYSICS = {"swint_opt", "gwd_opt", "aer_opt", "sf_lake_physics",
                "fractional_seaice", "seaice_threshold", "mosaic_lu", "mosaic_soil",
                "alb_sol", "rrtmg_cloud_optics_form"}
EVERY_START = ["gfs", "era5", "ecmwf-open-data", "aifs", "gdas", "rrfs", "hrrr"]


def _authored(profile, source):
    text = wizard.render_config(
        name="hrrr suite land", start_time=datetime(2026, 12, 19, 12), hours=2,
        projection=wizard._projection_entries(60.8, 11.0, "auto"),
        dims=[(64, 64)], ratios=(), root_dx_m=3000.0,
        fetch_hints=wizard._candidate_fetch_hints(source), case_data=None,
        profile=profile)
    return text, tomllib.loads(text)["shared"]


def _run(text):
    return wizard.experiment_from_text(text, source="suite.toml").domains[0].run


def test_the_suites_land_settings_are_the_ones_an_hrrr_start_gets():
    settings, recipe = suite_physics_defaults(HRRR_SUITE), recipe_physics_defaults("hrrr")
    assert set(settings) - HRRR_PHYSICS == {"rdlai2d", "usemonalb", "ruc_irrigation", "ruc_snow"}
    assert {key: recipe[key] for key in settings if key in recipe} == {
        key: value for key, value in settings.items() if key in recipe}
    assert suite_physics_defaults(None) == {}
    assert suite_physics_defaults(OTHER_RUC_SUITE) == {
        "rdlai2d": True, "usemonalb": True, "ruc_irrigation": "wrf_45", "ruc_snow": "wrf_45"}


@pytest.mark.parametrize("source", EVERY_START)
def test_the_hrrr_suite_is_written_with_them_from_every_start(source):
    text, shared = _authored(HRRR_SUITE, source)
    run = _run(text)
    for key, value in suite_physics_defaults(HRRR_SUITE).items():
        assert shared[key] == value and getattr(run, key) == value, key


@pytest.mark.parametrize("source, changed", [
    ("gfs", True), ("ecmwf-open-data", True), ("hrrr", False)])
def test_the_file_says_so_where_the_suite_and_not_the_source_chose_it(source, changed):
    text, _ = _authored(HRRR_SUITE, source)
    header = " ".join(line.lstrip("# ") for line in text.split("[experiment]")[0].splitlines())
    assert ('HRRR\'s scheme (ruc_snow = "wrf_45")' in header) is changed
    assert ('ruc_snow = "wrf_461" in the file brings back' in header) is changed
    assert text.count("[shared]") == 1 and text.count("[[domain]]") == 1


def test_the_note_is_silent_where_nothing_changed():
    run = {"ruc_snow": "wrf_45", "sf_surface_physics": 3}
    assert suite_snow_note(HRRR_SUITE, "gfs", **run)
    assert not suite_snow_note(HRRR_SUITE, "hrrr", **run)
    assert suite_snow_note(OTHER_RUC_SUITE, "gfs", **run)
    assert not suite_snow_note(HRRR_SUITE, "gfs", **{**run, "ruc_snow": "wrf_461"})
    assert not suite_snow_note(HRRR_SUITE, "gfs", **{**run, "sf_surface_physics": 2})


def test_every_ruc_suite_takes_them():
    """The sub-km suite ran the land-use table's leaf area and WRF 4.6.1's snow."""
    text, shared = _authored(OTHER_RUC_SUITE, "gfs")
    run = _run(text)
    assert shared["sf_surface_physics"] == 3 and run.ruc_snow == "wrf_45"
    assert (run.ruc_irrigation, run.rdlai2d, run.usemonalb) == ("wrf_45", True, True)


def test_a_stated_leaf_area_is_kept():
    text, _ = _authored(HRRR_SUITE, "gfs")
    assert text.count("rdlai2d = true\n") == 1
    run = _run(text.replace("rdlai2d = true\n", "rdlai2d = false\n"))
    assert run.rdlai2d is False and run.usemonalb is True


def test_a_stated_scheme_is_kept():
    text, _ = _authored(HRRR_SUITE, "gfs")
    assert text.count('ruc_snow = "wrf_45"\n') == 1
    text = text.replace('ruc_snow = "wrf_45"\n', 'ruc_snow = "wrf_461"\n')
    assert _run(text).ruc_snow == "wrf_461"


def test_the_suite_named_on_another_land_models_file_brings_them(tmp_path):
    from woof import physics_catalog as catalog
    from woof.experiment import load_experiment

    text, shared = _authored(wizard.DEFAULT_PHYSICS_PROFILE, "gfs")
    assert shared["sf_surface_physics"] != 3
    path = tmp_path / "mix.toml"
    for request, expected in (
            ({"suite": HRRR_SUITE, "source": "gfs"}, suite_physics_defaults(HRRR_SUITE)),
            ({"suite": HRRR_SUITE, "source": "gfs", "settings": {"ruc_snow": "wrf_461", "rdlai2d": False}},
             {"ruc_snow": "wrf_461", "rdlai2d": False, "usemonalb": True}),
            ({"suite": OTHER_RUC_SUITE, "source": "gfs"},
             {"rdlai2d": True, "ruc_irrigation": "wrf_45", "ruc_snow": "wrf_45"})):
        path.write_text(catalog.apply_to_experiment(text, request), encoding="utf-8")
        run = load_experiment(path).domains[0].run
        assert {key: getattr(run, key) for key in expected} == expected, request


def test_a_downscaled_child_gets_them_unless_its_parent_is_on_ruc():
    from woof.downscale import _child_suite_config

    def child(land):
        merged, _, _ = _child_suite_config(
            {"sf_surface_physics": land, "ruc_snow": "wrf_461", "ruc_qvg_cold_start": "wrf", "rdlai2d": False},
            child_dx_m=1000.0, requested=HRRR_SUITE)
        return merged["sf_surface_physics"], merged["ruc_snow"], merged["rdlai2d"]

    assert child(2) == (3, "wrf_45", True)
    assert child(3) == (3, "wrf_461", False)


# Its transport and filter (hrrr_wrf.nl: v_mom_adv_order, v_sca_adv_order 5 and
# diff_6th_factor 0.12).  The breakage: the suite ran them from an HRRR start
# alone (the orders) or not at all (the filter, 0.08).
HRRR_TRANSPORT = (5, 5, 0.12)


def _transport(run):
    return run.v_mom_adv_order, run.v_sca_adv_order, run.diff_6th_factor


@pytest.mark.parametrize("source", EVERY_START)
def test_the_hrrr_suite_has_hrrrs_transport_from_every_start(source):
    text, shared = _authored(HRRR_SUITE, source)
    assert _transport(_run(text)) == HRRR_TRANSPORT
    assert "v_sca_adv_order" not in shared
    kept = text.replace("v_sca_adv_order = 5\n", "v_sca_adv_order = 3\n").replace(
        "diff_6th_factor = 0.12\n", "diff_6th_factor = 0.08\n")
    assert _transport(_run(kept)) == (5, 3, 0.08)


def test_other_suites_keep_their_transport():
    for profile, factor in ((OTHER_RUC_SUITE, 0.08),):
        text, _ = _authored(profile, "gfs")
        assert _transport(_run(text)) == (3, 3, factor), profile


def test_the_rap_suite_runs_raps_transport_and_filter():
    """rap_wrf.nl (NCO rap.v5.1.25) runs v_mom_adv_order = v_sca_adv_order = 5
    on its outermost grid and diff_6th_factor = 0.12, as HRRR does."""
    coarse = "thompson-mp28-mynn-gsd41-mynn-ruc-grell-freitas-rrtmg-legacy-v1"
    text, _ = _authored(coarse, "gfs")
    assert _transport(_run(text)) == HRRR_TRANSPORT


def test_its_nests_keep_third_order_and_never_filter_harder_than_the_root():
    text = wizard.render_config(
        name="hrrr suite nest", start_time=datetime(2026, 12, 19, 12), hours=2,
        projection=wizard._projection_entries(40.0, -90.0, "auto"),
        dims=[(100, 100), (99, 99)], ratios=(3,), root_dx_m=3000.0,
        fetch_hints=wizard._candidate_fetch_hints("gfs"), case_data=None, profile=HRRR_SUITE)
    root, nest = wizard.experiment_from_text(text, source="suite.toml").domains
    assert _transport(root.run) == HRRR_TRANSPORT
    assert _transport(nest.run) == (3, 3, 0.1)


def test_the_suite_put_on_another_suites_file_brings_the_transport(tmp_path):
    from woof import physics_catalog as catalog
    from woof.downscale import _child_suite_config
    from woof.experiment import load_experiment

    text, _ = _authored(wizard.DEFAULT_PHYSICS_PROFILE, "gfs")
    path = tmp_path / "mix.toml"
    path.write_text(catalog.apply_to_experiment(text, {"suite": HRRR_SUITE, "source": "gfs"}),
                    encoding="utf-8")
    assert _transport(load_experiment(path).domains[0].run) == HRRR_TRANSPORT
    merged, _, _ = _child_suite_config(
        {"sf_surface_physics": 2, "v_mom_adv_order": 3, "v_sca_adv_order": 3, "diff_6th_factor": 0.12},
        child_dx_m=1000.0, requested=HRRR_SUITE)
    assert (merged["v_mom_adv_order"], merged["v_sca_adv_order"], merged["diff_6th_factor"]) == HRRR_TRANSPORT


def test_a_file_of_the_suite_is_still_named_after_it():
    from woof.physics_compat import identify_single_domain_profile

    text, _ = _authored(HRRR_SUITE, "gfs")
    assert identify_single_domain_profile(_run(text)) == HRRR_SUITE
