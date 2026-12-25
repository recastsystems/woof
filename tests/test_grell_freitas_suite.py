"""The suite for 4 km and coarser: the HRRR suite with Grell-Freitas cumulus and nothing else changed."""
import dataclasses

import pytest

from woof.physics_compat import SINGLE_DOMAIN_PHYSICS_PROFILES, single_domain_runtime_switches
from woof.physics_registry import physics_registry
from woof.physics_source_defaults import suite_physics_defaults

COARSE = "thompson-mp28-mynn-gsd41-mynn-ruc-grell-freitas-rrtmg-legacy-v1"
HRRR = "thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1"


def test_the_suite_is_the_hrrr_suite_with_cumulus():
    coarse, hrrr = (single_domain_runtime_switches(p) for p in (COARSE, HRRR))
    assert (coarse["cu_physics"], hrrr["cu_physics"]) == (3, 0)
    moved = {k for k in set(coarse) | set(hrrr) if coarse.get(k) != hrrr.get(k)}
    # rap_wrf.nl (NCO rap.v5.1.25) states 0.12, as hrrr_wrf.nl does.
    assert coarse["diff_6th_factor"] == hrrr["diff_6th_factor"] == 0.12
    # RAP's own cadence and damping, from the same file.
    assert (coarse["radt"], coarse["w_damping"], coarse["epssm"]) == (20.0, 1, 0.1)
    assert moved <= {"cu_physics", "cudt_minutes", "clos_choice", "ishallow",
                     "radt", "w_damping", "epssm"}, moved


def test_both_grids_of_a_tree_get_the_same_land_and_radiation_settings():
    coarse = suite_physics_defaults(COARSE)
    assert coarse.pop("clos_choice") == 10
    assert coarse == suite_physics_defaults(HRRR) != {}


def test_it_is_offered_wherever_the_hrrr_suite_is_but_on_the_one_template_benchmark():
    assert COARSE in SINGLE_DOMAIN_PHYSICS_PROFILES
    routes = physics_registry()["runner_routes"]
    offered = {name: {source for source, ids in route.get("source_template_ids", {}).items() if COARSE in ids}
               for name, route in routes.items()}
    assert any(offered.values()), offered


@pytest.mark.parametrize("source", ("gfs", "hrrr"))
def test_a_nest_of_the_suite_on_steep_ground_runs(tmp_path, capsys, source):
    """THE BREAKAGE: RAP's epssm 0.1 stood in the file as if the user had chosen it, and 0.1 was not measured stable on
    a slope of 0.50 or more, so a nest of this suite on such ground was refused before its first step; the suite's
    earlier 0.5 ran there."""
    from woof.acoustic_adaptation import SlopeReading, adapt_experiment_acoustics
    from woof.cli import main
    from woof.experiment import load_experiment

    out = tmp_path / "steep.toml"
    assert main(["domain", "--point=46.9,-121.8", "--card", "24gb", "--ladder", "12-3-1", "--source", source,
                 "--cycle", "2026-07-29T18", "--hours", "6", "--physics-profile", COARSE, "--out", str(out)]) == 0
    capsys.readouterr()
    tree = load_experiment(out)
    assert [d.run.epssm for d in tree.domains] == [0.1, 0.1, 0.1]
    gentle, steep = (SlopeReading(label="d03", slope=s, face=("x", 1, 1)) for s in (0.2, 0.55))
    assert adapt_experiment_acoustics(tree, {3: gentle})[0].domains[2].run.epssm == 0.1
    raised, (row,) = adapt_experiment_acoustics(tree, {3: steep})
    assert raised.domains[2].run.epssm > 0.1 and row.configured_epssm == 0.1


def test_the_file_written_under_the_suites_name_keeps_that(tmp_path, capsys):
    from woof.cli import main
    from woof.prepared_single_domain_forecast import _render_materialized_experiment

    out = tmp_path / "one.toml"
    assert main(["domain", "--point=46.9,-121.8", "--card", "24gb", "--ladder", "12", "--source", "gfs",
                 "--cycle", "2026-07-29T18", "--hours", "6", "--physics-profile", COARSE, "--out", str(out)]) == 0
    capsys.readouterr()
    _text, tree, receipt = _render_materialized_experiment(out.read_text(encoding="utf-8"), source="gfs", profile=COARSE)
    assert tree.root.run.epssm == 0.1 and tree.auto_epssm == (1,)
    assert receipt["profile_validation"]["profile"] == COARSE
    stated = out.read_text(encoding="utf-8").replace('epssm = "auto"', "epssm = 0.1")
    assert _render_materialized_experiment(stated, source="gfs", profile=COARSE)[1].auto_epssm == ()      # a number the user wrote stays one


def test_the_wrf_namelist_of_such_a_tree_leaves_it_to_the_model_too(tmp_path, capsys):
    """The HRRR route reads the namelist back: a listed 0.1 would come home as the user's choice."""
    from woof.cli import main
    from woof.experiment import load_experiment
    from woof.hrrr_route_inputs import render_namelist_input, route_input_paths, verify_round_trip

    out = tmp_path / "tree.toml"
    assert main(["domain", "--point=46.9,-121.8", "--card", "24gb", "--ladder", "12-3-1", "--source", "hrrr",
                 "--cycle", "2026-07-29T18", "--hours", "6", "--physics-profile", COARSE, "--out", str(out)]) == 0
    capsys.readouterr()
    tree, paths = load_experiment(out), route_input_paths(out)
    assert "epssm" not in paths["namelist_input"].read_text(encoding="utf-8")
    verify_round_trip(tree, paths["wps_namelist"], paths["namelist_input"])
    chosen = dataclasses.replace(tree, auto_epssm=(2, 3))          # d01's stated, the tail left to the model
    assert " epssm                               = 0.1,\n" in render_namelist_input(chosen)


def test_a_file_that_names_no_physics_leaves_the_suites_off_centring_to_the_model():
    from woof.written_settings import fill_omitted_physics

    raw = {"projection": {}, "shared": {}, "domain": [{"grid_id": 1, "parent_id": 0, "dx": 12000.0, "nx": 100, "ny": 100}]}
    filled = fill_omitted_physics(raw, source="gfs", where="x.toml", say=False)
    assert filled["cu_physics"] == 3 and raw["shared"]["epssm"] == "auto"


def test_a_suite_with_its_own_off_centring_is_written_as_it_was():
    from woof.config import suite_epssm

    assert suite_epssm(0.5) == 0.5 and suite_epssm(0.1) == "auto"
