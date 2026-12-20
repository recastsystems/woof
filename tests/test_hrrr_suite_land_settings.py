"""The HRRR suite runs HRRR's snow scheme from every start.

The breakage: ``woof domain`` wrote ``ruc_snow = "wrf_45"`` for an HRRR start
alone.  The same suite from IFS or GFS ran WRF 4.6.1's scheme, which holds the
ground under melting snow at 0 C and averages that into the whole cell on every
step: 8 % snow cover took nearly all the heat out of a thawing cell's skin, and
more of it the shorter the step.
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

OTHER_RUC_SUITE = "thompson-mp8-mynn-mynn-ruc-rte-rrtmgp-implemented-unverified-v1"
EVERY_START = ["gfs", "era5", "ecmwf-open-data", "aifs", "gdas", "rrfs", "hrrr"]


def _authored(profile, source):
    text = wizard.render_config(
        name="hrrr suite snow", start_time=datetime(2026, 12, 19, 12), hours=2,
        projection=wizard._projection_entries(60.8, 11.0, "auto"),
        dims=[(64, 64)], ratios=(), root_dx_m=3000.0,
        fetch_hints=wizard._candidate_fetch_hints(source), case_data=None,
        profile=profile)
    return text, tomllib.loads(text)["shared"]


def _run(text):
    return wizard.experiment_from_text(text, source="suite.toml").domains[0].run


def test_the_suites_setting_is_the_one_an_hrrr_start_gets():
    settings, recipe = suite_physics_defaults(HRRR_SUITE), recipe_physics_defaults("hrrr")
    assert settings == {"ruc_snow": "wrf_45"}
    assert recipe["ruc_snow"] == settings["ruc_snow"]
    assert suite_physics_defaults(None) == suite_physics_defaults(OTHER_RUC_SUITE) == {}


@pytest.mark.parametrize("source", EVERY_START)
def test_the_hrrr_suite_is_written_with_it_from_every_start(source):
    text, shared = _authored(HRRR_SUITE, source)
    assert shared["ruc_snow"] == "wrf_45" and _run(text).ruc_snow == "wrf_45"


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
    assert not suite_snow_note(OTHER_RUC_SUITE, "gfs", **run)
    assert not suite_snow_note(HRRR_SUITE, "gfs", **{**run, "ruc_snow": "wrf_461"})
    assert not suite_snow_note(HRRR_SUITE, "gfs", **{**run, "sf_surface_physics": 2})


def test_another_ruc_suite_keeps_wrf_461():
    text, shared = _authored(OTHER_RUC_SUITE, "gfs")
    assert shared["sf_surface_physics"] == 3 and "ruc_snow" not in shared
    assert _run(text).ruc_snow == "wrf_461"


def test_a_stated_scheme_is_kept():
    text, _ = _authored(HRRR_SUITE, "gfs")
    assert text.count('ruc_snow = "wrf_45"\n') == 1
    text = text.replace('ruc_snow = "wrf_45"\n', 'ruc_snow = "wrf_461"\n')
    assert _run(text).ruc_snow == "wrf_461"


def test_the_suite_named_on_another_land_models_file_brings_it(tmp_path):
    from woof import physics_catalog as catalog
    from woof.experiment import load_experiment

    text, shared = _authored(wizard.DEFAULT_PHYSICS_PROFILE, "gfs")
    assert shared["sf_surface_physics"] != 3
    path = tmp_path / "mix.toml"
    for request, expected in (
            ({"suite": HRRR_SUITE, "source": "gfs"}, "wrf_45"),
            ({"suite": HRRR_SUITE, "source": "gfs", "settings": {"ruc_snow": "wrf_461"}}, "wrf_461"),
            ({"suite": OTHER_RUC_SUITE, "source": "gfs"}, "wrf_461")):
        path.write_text(catalog.apply_to_experiment(text, request), encoding="utf-8")
        assert load_experiment(path).domains[0].run.ruc_snow == expected, request


def test_a_downscaled_child_gets_it_unless_its_parent_is_on_ruc():
    from woof.downscale import _child_suite_config

    def child(land):
        merged, _, _ = _child_suite_config(
            {"sf_surface_physics": land, "ruc_snow": "wrf_461", "ruc_qvg_cold_start": "wrf"},
            child_dx_m=1000.0, requested=HRRR_SUITE)
        return merged["sf_surface_physics"], merged["ruc_snow"]

    assert child(2) == (3, "wrf_45")
    assert child(3) == (3, "wrf_461")
