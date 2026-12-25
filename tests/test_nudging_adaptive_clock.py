"""Nudging runs under the adaptive time step.

The defect: a case written by ``woof domain`` steps adaptively, and turning
nudging on stopped its preparation with NUDGING_ADAPTIVE_CLOCK.  The host now
writes each step's own time and length into the operator's clock.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.spectral_nudging import live_clock
from woof.spectral_nudging.config import NudgingConfig, NudgingOptions
from woof.spectral_nudging.prepared import AnalysisWriter

KERNELS = Path(live_clock.__file__).with_name("kernels.cu").read_text(encoding="utf-8")


def test_the_preparation_of_an_adaptive_case_writes_its_analyses(tmp_path):
    run = SimpleNamespace(nz=2, ny=3, nx=4, dt=17., use_adaptive_time_step=True, use_theta_m=0)
    exp = SimpleNamespace(root=SimpleNamespace(grid_id=1, run=run), start_time=datetime(2023, 7, 1),
                          run_seconds=10800., nudging=NudgingOptions(((1, NudgingConfig(enabled=True)),)))
    writer = AnalysisWriter(tmp_path / "p", exp, [exp.start_time + timedelta(hours=h) for h in range(4)], "source")
    assert writer.header["offsets"] == [0., 3600., 7200., 10800.]


def test_the_kernels_read_the_schedule_from_the_clock_and_a_fixed_run_keeps_its_own():
    live = live_clock.kernel_source(KERNELS)
    assert "clock[4]" in live and "clock[5]" in live and "llround" not in live
    assert "clock[4]" not in KERNELS and KERNELS.count("llround(clock[0]") == 2
    with pytest.raises(RuntimeError):
        live_clock.kernel_source(live)


@pytest.mark.parametrize("cadence", [1, 2, 3, 7])
def test_on_even_steps_the_schedule_is_the_fixed_runs_own(cadence):
    dt, last = 12., None
    for step in range(1, 40):
        elapsed = (step - 1) * dt
        due, clear = live_clock.schedule(elapsed, dt, cadence * dt / 60., last)
        last = dt
        assert due == (step == 1 or step % cadence == 0), step
        if not due:  # the kernels clear only between refreshes
            assert clear == ((step - 1) % cadence == 0), step


def test_uneven_steps_refresh_once_a_period_and_clear_once_after_it():
    steps = [14., 17., 19., 10., 13., 22., 24., 1., 24., 24., 12., 9., 23., 24., 4.] * 12
    elapsed, last, refreshed, cleared = 0., None, [], []
    for dt in steps:
        due, clear = live_clock.schedule(elapsed, dt, 2., last)
        refreshed += [elapsed + dt] if due else []
        cleared += [elapsed] if clear and not due else []
        elapsed, last = elapsed + dt, dt
    assert [math.floor(t / 120. + 1e-9) for t in refreshed[1:]] == list(range(1, len(refreshed)))
    assert cleared == refreshed[1:len(cleared) + 1]


def test_a_sum_of_uneven_steps_stays_inside_its_interval():
    elapsed, dt = live_clock.bracketed(3582.7000000000003, 17.3000000001, 0., 3600.)
    assert elapsed + dt <= 3600. and dt == pytest.approx(17.3, abs=1e-6)
    assert live_clock.bracketed(3599.9999999999995, 20., 3600., 7200.) == (3600., 20.)
    assert live_clock.bracketed(3590., 20., 0., 3600.) == (3590., 20.)  # a step that does leave it is still caught


def test_the_strength_check_uses_the_longest_step_the_clock_may_take():
    run = SimpleNamespace(dx=9000., dy=9000., dt=45., max_time_step=-1, max_time_step_den=0)
    assert live_clock.largest_step(run) == 72.
    run.max_time_step, run.max_time_step_den = 121, 2
    assert live_clock.largest_step(run) == 60.5


def test_held_tendencies_are_kept_whenever_fgdt_is_set():
    adaptive, fixed = (SimpleNamespace(use_adaptive_time_step=on, dt=45.) for on in (True, False))
    assert NudgingConfig(fgdt=0.).holds(adaptive) is False
    assert NudgingConfig(fgdt=.5).holds(adaptive) is True and NudgingConfig(fgdt=.5).holds(fixed) is False


def _nudger(value, controls, *, live, target=10., slope=0.):
    import cupy as cp
    from woof.spectral_nudging.gpu import FieldBinding, SpectralNudger
    shape = value.shape
    binding = FieldBinding(value, cp.full(shape, target, "f"), cp.full(shape, target + slope, "f"), cp.full(shape, 9000., "f"),
                           cp.zeros(shape[-2:], "f"), cp.ones(shape, "f"), cp.zeros(shape, "f"))
    return SpectralNudger(controls, {"u": binding}, elapsed_seconds=0., dt_seconds=10., interval_start=0.,
                          interval_end=3600., live=live)


@requires_gpu
@pytest.mark.parametrize("fgdt,zero", [(0., 0), (.5, 0), (.5, 1)])
def test_even_steps_give_the_fixed_runs_field_word_for_word(fgdt, zero):
    import cupy as cp
    controls = NudgingConfig(enabled=True, mode="grid", convention="wrf", guv=.01, fgdt=fgdt, fgdtzero=zero, boundary_cells=0)
    start = cp.random.default_rng(1).standard_normal((3, 12, 16), dtype=cp.float32)
    fixed, live = start.copy(), start.copy()
    a, b = _nudger(fixed, controls, live=False, slope=6.), _nudger(live, controls, live=True, slope=6.)
    state, cfg = SimpleNamespace(elapsed_seconds=0.), SimpleNamespace(dt=10.)
    for _ in range(12):
        a.enqueue(); b.launch_step(state, cfg)
        state.elapsed_seconds += cfg.dt
    cp.cuda.get_current_stream().synchronize()
    a.check_at_seam(); b.check_at_seam()
    np.testing.assert_array_equal(fixed.get().view(np.uint32), live.get().view(np.uint32))
    assert np.abs(live.get() - start.get()).max() > .1


@requires_gpu
def test_uneven_steps_follow_the_analysis_at_each_steps_own_time():
    import cupy as cp
    controls = NudgingConfig(enabled=True, mode="grid", convention="wrf", guv=.01, boundary_cells=0)
    value = cp.zeros((2, 6, 8), "f")
    plan = _nudger(value, controls, live=True, slope=36.)
    state, expected = SimpleNamespace(elapsed_seconds=0.), 0.
    for dt in (14., 17.3, 9.1, 22.):
        expected += .01 * dt * (10. + 36. * state.elapsed_seconds / 3600. - expected)
        plan.launch_step(state, SimpleNamespace(dt=dt))
        state.elapsed_seconds += dt
    cp.cuda.get_current_stream().synchronize()
    plan.check_at_seam()
    np.testing.assert_allclose(value.get(), expected, rtol=2e-6)
