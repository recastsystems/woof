"""The step a run takes when nobody names one: the longest that MPAS's 6 s per km allows and the hour holds.

THE COST THIS HOLDS OFF (20 Dec 2026): the default was the largest whole second dividing the 1800 s radiation interval,
so a 250 m run took half as many steps again as the rule asks for, 400 m and 120 km a fifth more, 750 m and 3.75 km an
eighth more.
"""
from __future__ import annotations

import argparse

import numpy as np
import pytest

from woof.hex import forecast_door as door, global_door, mesh_point, mpas_defaults
from woof.hex.mpasphys.driver_v842 import Alarm
from woof.hex.mpasphys.framework_calendar_v842 import PhysicsClock


@pytest.mark.parametrize("spacing_m, seconds, before", [
    (250.0, 1.5, 1.0), (400.0, 2.34375, 2.0), (750.0, 4.5, 4.0), (937.5, 5.625, 5.0), (3750.0, 22.5, 20.0),
    (120_000.0, 720.0, 600.0), (40_000.0, 240.0, 225.0),
    (3_000.0, 18.0, 18.0), (15_000.0, 90.0, 90.0), (30_000.0, 180.0, 180.0), (60_000.0, 360.0, 360.0)])
def test_the_default_step_is_the_longest_the_hour_holds(spacing_m, seconds, before):
    chosen = mpas_defaults.default_dt_seconds(spacing_m)
    assert chosen["dt_seconds"] == seconds >= before
    assert seconds <= 6.0 * spacing_m / 1000.0
    assert 3600.0 / seconds == round(3600.0 / seconds)


@pytest.mark.parametrize("spacing_m", [100.0, 200.0, 250.0, 333.0, 400.0, 750.0, 937.5, 1800.0, 3750.0, 14_000.0])
def test_mpas_clock_lands_on_every_hour_with_the_default_step(spacing_m):
    """MPAS's clock reads the step as binary32: a step that is not exact there (2.4 s, 3.6 s) misses the hour."""
    step = mpas_defaults.default_dt_seconds(spacing_m)["dt_seconds"]
    assert float(np.float32(step)) == step
    clock = PhysicsClock(start="2026-12-20_12:00:00", stop="2026-12-20_13:00:00", dt=step)
    for _ in range(round(3600.0 / step)):
        clock.advance()
    assert clock.elapsed == 3600
    assert clock.current_time.stamp() == "2026-12-20_13:00:00"


def test_radiation_off_the_step_keeps_its_phase():
    """At 720 s the half-hourly radiation alarm rings at 0, 36, 60, 96, 120 minutes: never late by a whole step, and
    back on the hour each hour."""
    from fractions import Fraction
    alarm, rings = Alarm(Fraction(1800), Fraction(0)), []
    for step in range(0, 11):
        now = Fraction(720 * step)
        if alarm.ringing(now):
            alarm.reset(now)
            rings.append(int(now) // 60)
    assert rings == [0, 36, 60, 96, 120]


def _arguments(*extra):
    parser = argparse.ArgumentParser()
    door.add_forecast_arguments(parser)
    return parser.parse_args(["--mesh", "m", "--grid", "g.nc", "--static", "s.nc", "--init", "i.nc", "--init-source",
                              "GFS", "--out", "out", *extra])


@pytest.mark.parametrize("spacing_m, every, seconds", [
    (15_000.0, "5", 75.0), (120_000.0, "30", 600.0), (3_750.0, "5", 20.0), (60_000.0, "60", 360.0),
    (60_000.0, "15", 300.0)])
def test_a_default_step_moves_onto_the_history_times(spacing_m, every, seconds, capsys):
    arguments = _arguments("--hours", "6", "--history-every-minutes", every)
    own = mpas_defaults.default_dt_seconds(spacing_m)
    chosen = door._output_step(arguments, own, None)
    assert chosen["dt_seconds"] == seconds
    steps, _ = door._schedule(6.0, float(every), chosen["dt_seconds"], "m")
    assert steps * chosen["dt_seconds"] == 6 * 3600.0
    said = capsys.readouterr().err
    assert ("default step" in said) is (seconds != own["dt_seconds"])


def test_a_named_step_and_a_very_short_history_are_left_as_they_were():
    explicit = mpas_defaults.resolve_dt("90", nominal_dx_m=15_000.0, row_dt_seconds=None)
    assert mpas_defaults.fit_output(explicit, 300.0)["dt_seconds"] == 90.0
    # A one-minute history at 60 km would need six times the steps: the schedule refuses it, as before.
    own = mpas_defaults.default_dt_seconds(60_000.0)
    assert mpas_defaults.fit_output(own, 60.0)["dt_seconds"] == 360.0
    with pytest.raises(door.ForecastDoorRefusal, match="history-every-minutes"):
        door._schedule(6.0, 1.0, 360.0, "m")


def test_a_registered_row_step_moves_the_same_way():
    """`woof hex regional` runs its row's step (--dt row): 22.5 s at 3.75 km is not in a 5-minute history."""
    row = mpas_defaults.resolve_dt("row", nominal_dx_m=3_750.0, row_dt_seconds=22.5)
    assert mpas_defaults.fit_output(row, 300.0)["dt_seconds"] == 20.0


def test_the_output_interval_holds_every_time_the_run_stands_on():
    assert mpas_defaults.output_interval_seconds() == 3600.0
    assert mpas_defaults.output_interval_seconds(180, 0, 24) == 3600.0
    assert mpas_defaults.output_interval_seconds(60, 30, 1.5) == 1800.0
    assert mpas_defaults.output_interval_seconds(7.5, None, 6, 900.0) == 450.0


def test_a_generated_region_takes_the_same_step():
    assert mesh_point.choose_timestep(220.0, fine_dx_m=250.0)["dt_seconds"] == 1.5
    short_edge = mesh_point.choose_timestep(300.0, fine_dx_m=750.0)["dt_seconds"]
    assert short_edge < 4.5 and 3600.0 / short_edge == round(3600.0 / short_edge)
    # an edge of 0.13 of the spacing: MPAS's divergence damping alone takes 4.5 times the shortest wave out, at any step
    with pytest.raises(mesh_point.PointPlanRefusal, match="smallest edge is degenerate"):
        mesh_point.choose_timestep(100.0, fine_dx_m=750.0)


def test_the_global_door_plans_the_step_the_forecast_door_takes():
    planned = global_door.forecast_door_step(
        ["--physics-suite", "mesoscale_reference"], nominal_dx_m=120_000.0, output_seconds=1800.0)
    assert planned["dt_seconds"] == 600.0
    planned = global_door.forecast_door_step(["--physics-suite", "mesoscale_reference"], nominal_dx_m=120_000.0)
    assert planned["dt_seconds"] == 720.0


def test_a_derivative_window_still_starts_on_a_radiation_call():
    from woof.hex.ad.rows import default_dt
    assert default_dt(120_000.0, 1800.0) == 600.0
    assert default_dt(120_000.0, 3600.0) == 720.0
