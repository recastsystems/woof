"""Hourly rain totals are hourly at any step.

``prec_acc_dt``, ``prec_acc_dt1``, the operational fork's ``reset_interval1``
and ``acc_phy_tend`` restarted only on a step that begins exactly on a mark
(WRF's MOD(curr_secs2, interval) == 0).  At a 54 s step that happens every
three hours, so the third frame's "hourly" rain was three hours of rain.
"""
from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import output_diagnostics as output

MM_PER_HOUR = 4.0


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    from woof import numerics, wrf_exact

    if wrf_exact.ENABLED:
        pytest.skip("GPUWM_WRF_EXACT=1 keeps WRF's MOD test")
    monkeypatch.setattr(numerics, "_mode", "fast")


def _restarts(dt, interval, steps):
    """The steps on which the fork's host test restarts."""
    return [n for n in range(steps) if output.boundary_due(float(n * dt), interval, float(dt))]


@pytest.mark.parametrize("dt", [Fraction(54), Fraction(60), Fraction(7), Fraction(100, 3), Fraction(45, 2)])
def test_a_fixed_step_restarts_once_per_interval(dt):
    steps = int(10 * 3600 / dt)
    marks = [-(-hour * 3600 // dt) for hour in range(11)]
    assert _restarts(dt, 3600.0, steps) == [n for n in marks if n < steps]


def test_strict_and_adaptive_runs_ask_wrfs_question(monkeypatch):
    from woof import numerics

    assert output.interval_step(SimpleNamespace(use_adaptive_time_step=False, dt=54.0)) == 54.0
    assert output.interval_step(SimpleNamespace(use_adaptive_time_step=True, dt=54.0)) == 0.0
    monkeypatch.setattr(numerics, "strict_promised", lambda: True)
    assert output.interval_step(SimpleNamespace(use_adaptive_time_step=False, dt=54.0)) == 0.0
    # MOD(n*54, 3600) == 0 first at n = 200.
    assert [n for n in range(201) if output.boundary_due(n * 54.0, 3600.0)] == [0, 200]


def test_an_adaptive_clock_lands_on_the_marks():
    from woof.core.adaptive_clock import _interval_total_ticks

    run = SimpleNamespace(prec_acc_dt=60.0, prec_acc_dt1=15.0, gsd_diagnostics=1, reset_interval1=30)
    assert _interval_total_ticks(run, SimpleNamespace(start_ticks=700), 100) == [
        (360000, 700), (90000, 700), (180000, 700)]  # all on the domain's own start
    assert _interval_total_ticks(SimpleNamespace(prec_acc_dt=0.0), SimpleNamespace(start_ticks=0), 100) == []


@pytest.mark.gpu
@pytest.mark.parametrize("dt", [54.0, 60.0])
def test_the_hourly_rain_of_each_frame_is_one_hour_of_rain(dt):
    cp = pytest.importorskip("cupy")
    from woof.config import RunConfig

    shape = (3, 4)
    cfg = RunConfig(nx=4, ny=3, nz=10, dx=9000.0, dy=9000.0, ztop=20000.0, dt=dt, run_seconds=14400.0,
                    output_interval_s=3600.0, mp_physics=6, prec_acc_dt=60.0, prec_acc_dt1=60.0)
    scratch = {"output_zero": cp.zeros(shape, cp.float32), "prec_acc_epoch": cp.zeros(2, cp.float32)}
    for name in ("prec_acc_c", "prec_acc_nc", "snow_acc_nc", "graup_acc_nc"):
        scratch[name], scratch[name + "1"] = cp.zeros(shape, cp.float32), cp.zeros(shape, cp.float32)
    rain = cp.full(shape, MM_PER_HOUR * dt / 3600.0, cp.float32)
    state = SimpleNamespace(
        scratch=lambda _shape, name: scratch[name], existing_scratch=scratch.get, elapsed_seconds=0.0,
        physics=SimpleNamespace(cu_raincv=None, fields={}, microphysics=SimpleNamespace(
            rainncv=rain, snowncv=0.25 * rain, graupelncv=0.5 * rain)))
    totals = []
    for step in range(int(10800 / dt)):
        state.elapsed_seconds = step * dt
        output.update_precipitation(state, cfg)
        ends = (step + 1) * dt
        if ends % 3600.0 < dt:
            totals.append((ends, *(float(scratch[name][0, 0]) for name in
                                   ("prec_acc_nc", "prec_acc_nc1", "snow_acc_nc", "graup_acc_nc"))))
    assert len(totals) == 3
    before = 0.0
    for ends, native, fork, snow, graupel in totals:
        right = MM_PER_HOUR * (ends - before) / 3600.0
        assert np.allclose((native, fork, snow, graupel), (right, right, right / 4, right / 2), rtol=1e-4), totals
        before = ends


@pytest.mark.gpu
@pytest.mark.parametrize("dt", [54.0, 60.0])
def test_the_noahmp_hourly_interception_is_one_hour(dt):
    """``noahmp_acc_dt`` restarts on the same marks: 0.001 mm/s for an hour is 3.6 mm in every frame."""
    cp = pytest.importorskip("cupy")
    from woof.core import noahmp_output

    fields = {noahmp_output.CARRIERS[name]: cp.zeros((2, 3), cp.float32)
              for name in (*noahmp_output.ACCUMULATORS, *noahmp_output.INPUTS)}
    fields[noahmp_output.CARRIERS["qints"]].fill(0.001)
    cfg = SimpleNamespace(sf_surface_physics=4, noahmp_output=3, noahmp_acc_dt=60.0, dt=dt, opt_run=3,
                          use_adaptive_time_step=False)
    state = SimpleNamespace(physics=SimpleNamespace(fields=fields, stepwtd=1), elapsed_seconds=0.0)
    totals = []
    for step in range(int(10800 / dt)):
        state.elapsed_seconds = step * dt
        noahmp_output.update(state, cfg)
        ends = (step + 1) * dt
        if ends % 3600.0 < dt:
            totals.append((ends, float(fields[noahmp_output.CARRIERS["acints"]][0, 0])))
    before = 0.0
    for ends, got in totals:
        assert got == pytest.approx(0.001 * (ends - before), rel=1e-4), totals
        before = ends
