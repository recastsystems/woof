"""The 4D-Var window runs at a step its mesh admits, and at a shorter one when a window is unstable.

THE BREAKAGE THIS PREVENTS (21 Dec 2026): the recipes ask 25 s. A 3 km mesh whose smallest edge is 2370.9 m has a limit
of 22.0 s in the engine, whose own forecasts there run 18 or 20 s. The window ran 25 s all the same, blew up 325 s in,
in its first forward pass, and the whole analysis was lost.
"""
import json
from pathlib import Path

import netCDF4
import numpy as np
import pytest
import yaml

from woof_rda.configs import CONFIGS_DIR
from woof_rda.engines import window_steps

RECIPES = sorted(p for p in CONFIGS_DIR.glob("4dvar_*.yaml"))
#: Smallest edge of the 3 km mesh at 31.3 N 80.5 W, 500 km radius, 12 km background (metres).
GEORGIA_EDGE_M = 2370.890


def _mesh(path: Path, smallest_m: float, others=(3000.0, 3400.0, 9000.0, 12000.0)) -> Path:
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("nEdges", 1 + len(others))
        v = ds.createVariable("dcEdge", "f8", ("nEdges",))
        v[:] = [smallest_m, *others]
    return path


def _model(recipe: Path) -> dict:
    return yaml.safe_load(recipe.read_text(encoding="utf-8"))["model"]


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda p: p.stem)
def test_a_mesh_whose_limit_is_below_the_recipe_step_does_not_get_the_recipe_step(tmp_path, recipe):
    model = _model(recipe)
    plan = window_steps.plan_window_steps(model, _mesh(tmp_path / "init.nc", GEORGIA_EDGE_M))
    assert plan.limit_s == pytest.approx(22.0, abs=0.01)
    assert float(model["dt_s"]) > plan.limit_s
    assert plan.steps[0] <= plan.limit_s
    assert plan.steps[0] == 20.0
    # and the forecast from the analysis, on the same mesh
    assert window_steps.forecast_step(model, plan.limit_s) == 20


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda p: p.stem)
def test_a_mesh_that_admits_the_recipe_step_keeps_it(tmp_path, recipe):
    plan = window_steps.plan_window_steps(_model(recipe), _mesh(tmp_path / "init.nc", 3160.0))
    assert plan.steps[0] == 25.0


@pytest.mark.parametrize("edge_m", [150.0, 395.0, 790.0, 1185.0, 1580.0, 2370.0, 2700.0, 3950.0])
def test_every_step_offered_fits_the_mesh_and_the_observation_times(tmp_path, edge_m):
    model = _model(RECIPES[0])
    plan = window_steps.plan_window_steps(model, _mesh(tmp_path / "init.nc", edge_m))
    assert len(plan.steps) >= 2 and list(plan.steps) == sorted(set(plan.steps), reverse=True)
    for step in plan.steps:
        assert step <= plan.limit_s and step <= float(model["dt_s"])
        n = round(900.0 / step)
        slots = window_steps.regional_slot_steps([0, 5, 10, 15], step, n)
        assert [s * step for s in slots] == pytest.approx([0.0, 300.0, 600.0, 900.0], abs=1e-6)
    fc = window_steps.forecast_step(model, plan.limit_s)
    assert fc <= min(plan.limit_s, float(model["free_forecast_dt_s"]))
    assert float(model["free_forecast_radiation_seconds"]) % fc == 0


def test_a_mesh_on_the_unit_sphere_is_measured_in_metres(tmp_path):
    path = tmp_path / "grid.nc"
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("nEdges", 2)
        ds.sphere_radius = 1.0
        ds.createVariable("dcEdge", "f8", ("nEdges",))[:] = np.array([GEORGIA_EDGE_M, 3000.0]) / 6371229.0
    assert window_steps.mesh_step_limit(path) == pytest.approx(22.0, abs=0.01)


def test_an_unstable_window_is_run_again_at_the_next_step(capsys):
    ran = []

    def run(step):
        ran.append(step)
        if step > 15.0:
            raise window_steps.WindowUnstableError("v8.4.1 CUDA validation flag refused the outer step before publish")
        return {"dt_s": step}

    out, unstable = window_steps.run_stepping_down((20.0, 15.0, 12.0), run)
    assert out == {"dt_s": 15.0} and ran == [20.0, 15.0] and unstable == [20.0]
    lines = [s for s in capsys.readouterr().out.splitlines() if s]
    assert len(lines) == 1 and "20 s" in lines[0] and "15 s" in lines[0]


def test_other_errors_and_the_last_step_are_not_swallowed():
    with pytest.raises(KeyError):
        window_steps.run_stepping_down((20.0, 15.0), lambda step: {}["x"])
    ran = []

    def run(step):
        ran.append(step)
        raise window_steps.WindowUnstableError("blew up")

    with pytest.raises(window_steps.WindowUnstableError, match="15 s"):
        window_steps.run_stepping_down((20.0, 15.0), run)
    assert ran == [20.0, 15.0]


def test_the_global_driver_does_not_start_at_a_default_the_mesh_does_not_admit(tmp_path, capsys):
    from woof_rda.errors import RefusedInputError
    assert window_steps.global_step(None, _mesh(tmp_path / "x1.nc", 12000.0, others=(15000.0,))) == 90.0
    fine = _mesh(tmp_path / "fine.nc", 2700.0)
    with pytest.raises(RefusedInputError, match="--dt-s 25"):
        window_steps.global_step(None, fine)
    assert window_steps.global_step(30.0, fine) == 30.0 and "admits" in capsys.readouterr().out


def test_more_levels_than_the_backward_run_holds_are_refused(tmp_path):
    import netCDF4
    import pytest

    from woof_rda.errors import RefusedInputError

    for levels, refused in ((64, False), (65, True)):
        with netCDF4.Dataset(tmp_path / f"{levels}.nc", "w") as ds:
            ds.createDimension("nVertLevels", levels)
        if refused:
            with pytest.raises(RefusedInputError, match="at most 64 levels"):
                window_steps.refuse_too_many_levels(tmp_path / f"{levels}.nc")
        else:
            window_steps.refuse_too_many_levels(tmp_path / f"{levels}.nc")
