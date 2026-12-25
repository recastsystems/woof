"""A limited-area mesh finer than 4 km runs no convection scheme by default: P3 and ISHMAEL since 2026-12-15, every
microphysics since 2026-12-21 (row 17 of the 20 Dec 2026 list: six radar cases at 3 km).

THE BREAKAGE THIS PREVENTS: on hex's WOOF-ArWen regional route the 3 km ruling turned Grell-Freitas on from 3 km, and with
P3 it made false banded streaks of 15 to 30 dBZ where the radar was clear and a weak stratiform shield (Oklahoma, 6 May
2024: FSS 20 dBZ 0.56 with Grell-Freitas, 0.69 without, HRRR 0.76).  HRRR and RRFS run no convection scheme at 3 km.
Global meshes and zoom globes keep the ruling; a run that asks for convection gets it.
"""
from __future__ import annotations

import numpy as np
import pytest

from woof.hex import convection_admission as ca

P3_AND_ISHMAEL = (50, 51, 52, 53, 55)


@pytest.mark.parametrize("mp", [*P3_AND_ISHMAEL, "mp_p3", 6, 8, None])
@pytest.mark.parametrize("dx", [3_000.0, 3_500.0, 3_999.0])
def test_a_limited_area_mesh_under_4_km_runs_no_convection_with_any_microphysics(mp, dx):
    decision = ca.convection_decision(nominal_dx_m=dx, microphysics=mp, limited_area=True)
    assert decision["scheme"] == ca.SCHEME_OFF and decision["constructor_scheme"] is None
    assert decision["source"] == "resolution" and decision["gf_ishallow"] == 0
    assert decision["explicit_ice_rule"]["applied"] is True
    assert "a limited-area mesh whose finest spacing" in decision["note"] and "--convection gf" in decision["note"]
    assert decision["microphysics"] == (50 if mp == "mp_p3" else mp) and decision["limited_area"] is True
    assert ca.convection_for_spacing(dx, microphysics=mp, limited_area=True) == ca.SCHEME_OFF


@pytest.mark.parametrize("mp, limited_area, dx", [
    (8, False, 3_000.0),           # Thompson on a global mesh
    (6, True, 4_000.0),            # WSM6, the ArWen default's
    (50, False, 3_000.0),          # a global mesh keeps the ruling
    (50, True, 4_000.0),           # 4 km and coarser keep the ruling
    (55, True, 12_000.0),
])
def test_everything_else_keeps_the_3_km_ruling(mp, limited_area, dx):
    decision = ca.convection_decision(nominal_dx_m=dx, microphysics=mp, limited_area=limited_area)
    assert decision["scheme"] == ca.SCHEME_GRELL_FREITAS
    assert decision["explicit_ice_rule"]["applied"] is False
    assert decision["scheme"] == ca.convection_decision(nominal_dx_m=dx)["scheme"]


def test_the_bands_either_side_are_unchanged():
    for mp in (None, 8, 50):
        for limited_area in (False, True):
            assert ca.convection_for_spacing(2_999.0, microphysics=mp, limited_area=limited_area) == ca.SCHEME_OFF
            assert ca.convection_for_spacing(25_000.0, microphysics=mp, limited_area=limited_area) == ca.SCHEME_NTIEDTKE


@pytest.mark.parametrize("request_, scheme", [("gf", ca.SCHEME_GRELL_FREITAS), ("ntiedtke", ca.SCHEME_NTIEDTKE),
                                              ("off", ca.SCHEME_OFF)])
def test_a_run_that_asks_for_convection_gets_it(request_, scheme):
    decision = ca.convection_decision(nominal_dx_m=3_000.0, microphysics=50, limited_area=True, requested=request_)
    assert decision["scheme"] == scheme and decision["source"] == "explicit"
    assert decision["ruled_scheme"] == ca.SCHEME_OFF


def _graded(finest, coarsest, n=4096):
    spacing = np.linspace(finest, coarsest, n)
    return spacing


def test_the_regional_doors_graded_mesh_runs_no_convection_in_any_cell():
    """SHIELD's mesh: a 3 km core graded to 7,726 m; the finest cell decides for the whole mesh, rim included."""
    spacing = _graded(3_000.0, 7_726.0)
    p3 = ca.convection_decision(nominal_dx_m=3_000.0, cell_spacing_m=spacing, microphysics="mp_p3", limited_area=True)
    assert p3["scheme"] == ca.SCHEME_OFF and p3["explicit_ice_rule"]["applied"] is True
    assert "rim cells (up to 7726 m) run without convection too" in p3["variable_resolution"]["status"]
    thompson = ca.convection_decision(nominal_dx_m=3_000.0, cell_spacing_m=spacing, microphysics="mp_thompson",
                                      limited_area=True)
    assert thompson["scheme"] == ca.SCHEME_OFF and thompson["explicit_ice_rule"]["applied"] is True
    # A zoom globe (not limited-area) keeps Grell-Freitas in every cell with P3 too.
    zoom = ca.convection_decision(nominal_dx_m=3_000.0, cell_spacing_m=_graded(3_000.0, 60_000.0),
                                  microphysics=50, limited_area=False)
    assert zoom["scheme"] == ca.SCHEME_GRELL_FREITAS
    # And the row-only reading (preflight, before the grid is read) says the same as the grid's.
    row = ca.convection_decision(nominal_dx_m=3_000.0, coarsest_dx_m=7_726.0, microphysics=50, limited_area=True)
    assert row["scheme"] == p3["scheme"]


def test_the_rule_pins_its_numbers_and_its_authority():
    assert ca.EXPLICIT_ICE_MICROPHYSICS == frozenset(P3_AND_ISHMAEL)
    assert ca.EXPLICIT_ICE_CONVECTION_OFF_BELOW_M == 4_000.0
    assert ca.CONVECTION_OFF_BELOW_M == 3_000.0
    from woof.hex.convective_ice import P3_FAMILY
    assert P3_FAMILY == ca.EXPLICIT_ICE_MICROPHYSICS
    record = ca.convection_decision(nominal_dx_m=3_000.0, microphysics=50, limited_area=True)["explicit_ice_rule"]
    assert record["ruling"].startswith("2026-12-21") and "2026-12-15" in record["ruling"] and "0.56" in record["measurement"]


def test_an_old_engine_does_not_refuse_what_the_door_turns_off(monkeypatch):
    """P3 at 3 to 4 km on a limited-area mesh runs convection off, so an engine that cannot number fed ice is fine."""
    from woof.hex import convective_ice
    monkeypatch.setattr(convective_ice, "engine_numbers_fed_ice", lambda: False)
    assert convective_ice.refusal(50, "auto", nominal_dx_m=3_000.0, limited_area=True, installed="3.0.14") is None
    assert convective_ice.refusal(50, "auto", nominal_dx_m=3_000.0, limited_area=False, installed="3.0.14")
    assert convective_ice.refusal(50, "gf", nominal_dx_m=3_000.0, limited_area=True, installed="3.0.14")
