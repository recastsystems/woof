"""Row 729 of the 20 Dec 2026 list: a 3 km region stepped every 18 s where the forecast command, the zoom globe and
NOAA's setup use 20 s (11 % more steps an hour), on a cut whose shortest edge holds 20 s. The region now runs the
global door's step for its suite where the cut's own measured limit holds it."""
from __future__ import annotations

from woof.hex import regional_door
from woof.hex.physics_default import region_step

LIMIT = 22.676   # the 3 km cut about Oklahoma City, 21 Dec 2026: shortest edge 2,443.520 m


def test_a_3km_region_runs_20_s_where_its_limit_holds_it():
    for suite in ("hrrrv5", "convection_permitting"):
        step = region_step({"suite": suite}, 18.0, 3000.0, LIMIT)
        assert (step["dt_seconds"], step["dt_arg"]) == (20.0, "20"), suite
        assert step["margin"] > 1.1


def test_a_cut_with_less_room_keeps_its_row_step():
    # convection_permitting's 20 s asks 10 % of room under the limit; hrrrv5's deck step only that it is under it
    assert region_step({"suite": "convection_permitting"}, 18.0, 3000.0, 21.0)["dt_arg"] == "row"
    assert region_step({"suite": "hrrrv5"}, 18.0, 3000.0, 21.0)["dt_arg"] == "20"
    for suite in ("hrrrv5", "convection_permitting"):
        assert region_step({"suite": suite}, 18.0, 3000.0, 19.6)["dt_arg"] == "row"
    assert region_step({"suite": "hrrrv5"}, 18.0, 3000.0, None)["dt_arg"] == "row"
    assert region_step({"namelist": "n.atmosphere"}, 18.0, 3000.0, LIMIT)["dt_arg"] == "row"
    # a 1 km region keeps its row's step (the longer step is NOAA's 3 km one, scaled)
    assert region_step({"suite": "convection_permitting"}, 6.0, 1000.0, 7.0)["dt_arg"] == "row"


def test_the_regional_door_passes_the_step_from_the_cut_s_admission():
    value = {"fine_dx_m": 3000.0, "forecast_args": ["--physics-suite=hrrrv5"]}
    generated = {"parent": {"dt_seconds": 18.0, "admission": {"timestep_choice": {"courant_limit_seconds": 30.0}}},
                 "cull": {"admission": {"timestep_choice": {"courant_limit_seconds": LIMIT}}}}
    assert regional_door.regional_step(value, generated)["dt_arg"] == "20"
    generated["cull"]["admission"]["timestep_choice"]["courant_limit_seconds"] = 19.0
    assert regional_door.regional_step(value, generated)["dt_arg"] == "row"


def test_a_plan_on_the_floor_geometry_says_the_longer_step_its_cut_may_take():
    from woof.hex.mesh_ask import row_step_run

    run = row_step_run("convection_permitting", 18.0, 3000.0, 21.99)
    assert run["dt_seconds"] == 18.0
    assert "or 20 s where the built cut's limit is 22 s or more" in run["source"]
    assert row_step_run("convection_permitting", 18.0, 3000.0, LIMIT)["dt_seconds"] == 20.0
