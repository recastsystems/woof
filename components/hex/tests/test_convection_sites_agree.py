"""Every place that decides a run's convection decides it from the same inputs, and so decides the same.

THE BREAKAGE THIS PREVENTS: hex decides convection in five places (the door's row-alone answer, the physics resolver's
plan, the mesh bind, the driver, and the old-engine refusal) through woof.hex.convection_admission.  Since 2026-12-15 the
decision reads the microphysics and whether the run is limited-area besides the spacing; a place that dropped either
would answer P3 at 3 km with Grell-Freitas while the run turned it off, or the other way round.
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.hex import convection_admission as ca

SRC = Path(__file__).resolve().parents[1] / ".." / ".." / "woof" / "hex"
DECIDERS = {"convection_decision", "convection_for_spacing", "_auto_convection", "default_convection_scheme"}


def _calls():
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
                if name in DECIDERS:
                    yield path.relative_to(SRC).as_posix(), node.lineno, name, {k.arg for k in node.keywords}


#: Calls inside the rule itself that read a spacing alone on purpose: the coarse cells' band on a variable mesh.
_SPACING_ONLY = {("convection_admission.py", "convection_for_spacing")}


def test_every_place_that_decides_passes_the_microphysics_and_the_domain():
    seen = set()
    for path, line, name, keywords in _calls():
        if path == "convection_admission.py" and name in ("convection_decision", "default_convection_scheme"):
            continue  # the rule's own definitions and dispatch
        seen.add(path)
        if (path, name) in _SPACING_ONLY and not keywords:
            continue
        assert {"microphysics", "limited_area"} <= keywords, f"{path}:{line} {name} decides without them"
    assert {"forecast_door.py", "physics_suites.py", "drivers/mpas_mesh_binding.py",
            "drivers/run_cuda_v841_forecast.py"} <= seen


@pytest.mark.parametrize("mp", ["mp_p3", "mp_thompson", None])
@pytest.mark.parametrize("limited_area", [True, False])
@pytest.mark.parametrize("dx, coarsest", [(3_000.0, None), (3_500.0, None), (3_000.0, 7_726.0), (12_000.0, None),
                                          (2_500.0, None), (30_000.0, None)])
def test_the_door_the_resolver_and_the_rule_decide_the_same(mp, limited_area, dx, coarsest):
    from woof.hex import forecast_door, physics_suites

    rule = ca.convection_decision(nominal_dx_m=dx, coarsest_dx_m=coarsest, microphysics=mp,
                                  limited_area=limited_area)["scheme"]
    door = forecast_door.admit_timestep("x", 30.0, nominal_dx_m=dx, coarsest_dx_m=coarsest, convection="auto",
                                        radiation_seconds=1800.0, microphysics=mp,
                                        limited_area=limited_area)["convection"]["scheme"]
    options = physics_suites.load_table()["options"]
    plan = physics_suites._auto_convection(dx, options, microphysics=mp, limited_area=limited_area,
                                           coarsest_dx_m=coarsest)
    assert door == rule
    assert plan == options["config_convection_scheme"][rule]["carried"]["convection"]


def test_the_door_hands_the_bind_the_runs_own_microphysics_and_domain():
    from woof.hex import forecast_door

    request = SimpleNamespace(lbc_dir=Path("lbc"), physics_resolution={"selectors": {"config_microp_scheme": "mp_p3"}})
    assert forecast_door._limited_area(request) is True
    assert forecast_door._physics_microphysics(request.physics_resolution) == "mp_p3"
    assert forecast_door._limited_area(SimpleNamespace(lbc_dir=None)) is False
    assert forecast_door._physics_microphysics(None) is None
    source = (SRC / "forecast_door.py").read_text(encoding="utf-8")
    assert ('microphysics=_physics_microphysics(getattr(request, "physics_resolution", None)),\n'
            "            limited_area=_limited_area(request),") in source


def test_the_driver_refuses_a_bind_decided_for_another_run():
    bound = ca.convection_decision(nominal_dx_m=3_000.0, microphysics="mp_p3", limited_area=True)
    ca.require_same_inputs(bound, microphysics=50, limited_area=True)
    with pytest.raises(ca.ConvectionAdmissionError, match="One decision, one source"):
        ca.require_same_inputs(bound, microphysics="mp_thompson", limited_area=True)
    with pytest.raises(ca.ConvectionAdmissionError, match="global mesh"):
        ca.require_same_inputs(bound, microphysics=50, limited_area=False)
    source = (SRC / "drivers" / "run_cuda_v841_forecast.py").read_text(encoding="utf-8")
    assert "_convection.require_same_inputs(" in source and "run_limited_area = bool(lbc_paths)" in source
