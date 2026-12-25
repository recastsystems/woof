"""WRF's own example namelists import, with the levels real.exe would build.

The files are WRF v4.8.0's test/em_real namelists, unchanged
(tests/fixtures/wrf480_namelists).  A user's first try with WOOF-ArWen is one of
these: seven of the eight em_real cases that need no chemistry, fire or
global grid used to stop, on WRF picking its own levels, on columns of nests
that do not run, or on one switch that differs between grids.
"""
import tomllib
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_wrf_eta_bridge
from woof.experiment import build_experiment
from woof.namelist_import import (import_parsed_namelists, namelist_refusals,
                                   parse_namelist)

FIXTURES = Path(__file__).parent / "fixtures" / "wrf480_namelists"
EXAMPLES = ("namelist.input", "namelist.input.diags", "namelist.input.jan00",
            "namelist.input.jun01", "namelist.input.ndown_1",
            "namelist.input.ndown_2", "namelist.input.ndown_3")
#: These also ask for WRF's monotonic moisture transport (moist_adv_opt = 2).
MONOTONIC = ("namelist.input.4km", "namelist.input.IEVA.4km",
             "namelist.input.pbl-les")


def wps_for(inp):
    """The namelist.wps that belongs to a namelist.input's own grids."""
    domains = inp["domains"]
    geogrid = {key: list(domains.get(key, [1])) for key in (
        "parent_id", "parent_grid_ratio", "i_parent_start", "j_parent_start",
        "e_we", "e_sn")}
    geogrid["parent_id"][0] = 1
    return {
        "share": {"wrf_core": ["ARW"], "max_dom": list(domains["max_dom"])},
        "geogrid": {**geogrid, "dx": [domains["dx"][0]], "dy": [domains["dy"][0]],
                    "map_proj": ["lambert"], "ref_lat": [40.0], "ref_lon": [-98.0],
                    "truelat1": [30.0], "truelat2": [60.0], "stand_lon": [-98.0],
                    "geog_data_path": ["geog"]}}


def translate(inp, **options):
    text, report = import_parsed_namelists(
        wps_for(inp), inp, wps_path="namelist.wps",
        input_path="namelist.input", **options)
    return tomllib.loads(text), report


@requires_wrf_eta_bridge
@pytest.mark.parametrize("name", EXAMPLES)
def test_a_wrf_example_imports_with_its_levels(name):
    inp = parse_namelist(FIXTURES / name)
    document, report = translate(inp)
    experiment = build_experiment(document, source=name)
    count = inp["domains"]["e_vert"][0]
    eta = document["shared"]["eta_levels"]
    assert len(eta) == count == experiment.root.run.nz + 1
    assert eta[0] == 1.0 and eta[-1] == 0.0 and all(np.diff(eta) < 0)
    row = next(row for row in report.namelist_defaults if row.key == "eta_levels")
    assert "real.exe" in row.reason
    assert not [w for w in report.warnings if "cannot run until" in w]
    assert len(experiment.domains) == inp["domains"]["max_dom"][0]


@requires_wrf_eta_bridge
@pytest.mark.parametrize("name", MONOTONIC)
def test_the_high_resolution_examples_stop_on_nothing_but_moisture_transport(name):
    inp = parse_namelist(FIXTURES / name)
    refusals = namelist_refusals(wps_for(inp), deepcopy(inp))
    assert all("moist_adv_opt" in str(error) for error in refusals)
    inp["dynamics"].update(moist_adv_opt=[1], scalar_adv_opt=[1])
    document, _ = translate(inp)
    assert len(document["shared"]["eta_levels"]) == inp["domains"]["e_vert"][0]


@requires_wrf_eta_bridge
def test_the_level_controls_reach_the_generator():
    """The levels are the met_em door's own, for the same controls."""
    from woof.ingest.eta import generate_wrf_eta
    inp = parse_namelist(FIXTURES / "namelist.input")
    document, report = translate(deepcopy(inp))
    wanted, _ = generate_wrf_eta(48, domains={
        "dzbot": [30.0], "dzstretch_s": [1.11], "dzstretch_u": [1.10]},
        p_top=5000.0, base_temp=290.0)
    np.testing.assert_array_equal(
        np.array(document["shared"]["eta_levels"], np.float32), wanted)
    assert {row.key for row in report.fixed} >= {"dzbot", "dzstretch_s", "dzstretch_u"}
    # WRF's marker for its own levels, -1, means the same as no list.
    inp["domains"]["eta_levels"] = [-1.0]
    marked, _ = translate(inp)
    assert marked["shared"]["eta_levels"] == document["shared"]["eta_levels"]


@requires_wrf_eta_bridge
def test_an_impossible_level_count_is_refused_in_wrfs_words():
    inp = parse_namelist(FIXTURES / "namelist.input")
    inp["domains"]["e_vert"] = [12, 12]
    with pytest.raises(ValueError, match="e_vert = 12.*not enough eta levels") as error:
        translate(inp)
    assert str(error.value).count("e_vert = ") == 1


def test_without_the_native_library_the_import_says_what_is_missing(monkeypatch):
    def absent(*_args, **_kwargs):
        raise FileNotFoundError("no libgpuwm_preprocess_cpu.so")
    monkeypatch.setattr("woof.ingest.eta.generate_wrf_eta", absent)
    asks = parse_namelist(FIXTURES / "namelist.input")
    with pytest.raises(ValueError, match="fetch-bridges"):
        translate(asks)
    silent = parse_namelist(FIXTURES / "namelist.input.jan00")
    document, report = translate(silent)
    assert "eta_levels" not in document["shared"]
    assert any("cannot run until" in w for w in report.warnings)
    assert report.format().splitlines()[-1].startswith("WARNING: ")


def test_columns_of_nests_that_do_not_run_are_ignored():
    """wrf.exe reads the first max_dom entries of a per-domain key."""
    from woof.namelist_contract import _base_pair
    wps, inp = _base_pair()
    options = dict(wps_path="namelist.wps", input_path="namelist.input")
    running = inp["domains"]["max_dom"][0]
    spare = {"domains": {"e_vert": 77, "parent_time_step_ratio": 4},
             "physics": {"cu_rad_feedback": True, "mp_physics": 3,
                         "sf_surface_physics": 1},
             "dynamics": {"moist_adv_opt": 4, "km_opt": 9},
             "time_control": {"fine_input_stream": 7}}
    wide, narrow = deepcopy(inp), deepcopy(inp)
    for section, keys in spare.items():
        for key, value in keys.items():
            default = {"cu_rad_feedback": False, "fine_input_stream": 0}.get(key, 1)
            used = (list(inp[section].get(key, [default])) * running)[:running]
            narrow[section][key] = used
            wide[section][key] = used + [value, value]
    assert (import_parsed_namelists(deepcopy(wps), wide, **options)[0]
            == import_parsed_namelists(deepcopy(wps), narrow, **options)[0])


@requires_wrf_eta_bridge
def test_cumulus_cloud_feeds_radiation_on_the_grids_that_ask():
    """A parent's cu_rad_feedback may differ from its storm-scale nest's."""
    inp = parse_namelist(FIXTURES / "namelist.input.ndown_2")
    for column, expected in (([True, False], [True, False]),
                             ([False, True], [False, True]),
                             ([True], [True, False]),   # Registry default .false.
                             ([True, True], [True, True])):
        case = deepcopy(inp)
        case["physics"]["cu_rad_feedback"] = column
        case["physics"]["cu_physics"] = [1, 1]
        document, _ = translate(case)
        experiment = build_experiment(document, source="feedback")
        assert [d.run.cu_rad_feedback for d in experiment.domains] == expected


@pytest.mark.parametrize("scheme,companions,layers", [
    (4, {}, 4), (3, {}, 9), (2, {}, 4)])
def test_an_omitted_soil_layer_count_is_the_land_schemes(scheme, companions, layers):
    from woof.namelist_contract import _base_pair
    wps, inp = _base_pair()
    inp["physics"].pop("num_soil_layers", None)
    inp["physics"].update(sf_surface_physics=[scheme], **companions)
    text, report = import_parsed_namelists(
        wps, inp, wps_path="namelist.wps", input_path="namelist.input")
    run = build_experiment(tomllib.loads(text), source="soil").root.run
    from woof.config import soil_layer_count
    assert soil_layer_count(run) == layers
    row = next(row for row in report.namelist_defaults if row.key == "num_soil_layers")
    assert row.value == layers and "land scheme" in row.reason
