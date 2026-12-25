"""Host arithmetic of the clocks that close hourly means and count the days of the deep soil."""
from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def fast(monkeypatch):
    from woof import numerics, wrf_exact

    if wrf_exact.ENABLED:
        pytest.skip("GPUWM_WRF_EXACT=1 keeps WRF's step counts")
    monkeypatch.setattr(numerics, "_mode", "fast")


@pytest.mark.parametrize("dt", [100.0 / 45.0, 20.0 / 27.0, 20.0 / 3.0, 20.0, 54.0])
def test_no_mark_is_missed_when_the_clock_hands_over_binary32_seconds(dt, fast):
    """THE BREAKAGE THIS PREVENTS: past day 6 the clock's REAL(4) seconds lie 0.0625 s apart, a step of 2.2 s missed the
    end of its hour, and T2MEAN was written as an unfinished sum of 27,540 K."""
    from woof.core.output_diagnostics import interval_marks

    cfg = SimpleNamespace(dt=float(np.float32(dt)), use_adaptive_time_step=False)
    first = int(5.9 * 86400 / dt)
    marks = [(n, interval_marks(cfg, float(np.float32(n * dt)), 60)) for n in range(first, first + int(86400 * 1.5 / dt))]
    begin, end = [n for n, m in marks if m & 1], [n for n, m in marks if m & 2]
    assert len(begin) in (35, 36, 37) and set(np.diff(begin)) <= {int(3600 / dt), int(np.ceil(3600 / dt)), int(3600 / dt) - 1}
    closed = [n + 1 for n in end if n + 1 >= begin[0]]
    assert closed[:len(begin)] == begin[:len(closed)] and len(closed) >= len(begin) - 1


def test_the_day_is_rounded_before_one_is_taken_off(monkeypatch):
    """WRF forms REAL(dayOfYear) - 1.0: in the last second of day 256 REAL(4) rounds that day up to 257."""
    from woof.core import tmn_update

    seen = {}
    monkeypatch.setattr(tmn_update, "launch", lambda fields, tsk, **kw: seen.update(kw))
    valid = datetime(2026, 9, 13, 23, 59, 59)
    tmn_update.advance({"tsk": None}, start_time=valid - timedelta(hours=6), elapsed_seconds=21600.0, dt=1.0)
    day = 256 + (23 + 59 / 60 + 59 / 3600) / 24
    assert seen["julian"] == np.float32(np.float32(day) - np.float32(1))
    assert seen["julian"] == 256.0


@pytest.mark.parametrize("second_cadence", [None, 360000])
def test_adaptive_clock_lands_on_frames_and_means_counted_from_the_analysis(monkeypatch, second_cadence):
    """dfi_opt = 1 with use_adaptive_time_step: the forecast starts 30 minutes into the clock, and its hourly frames,
    checkpoints and interval means count from there."""
    from types import SimpleNamespace as NS
    from woof import numerics
    from woof.core.adaptive_clock import AdaptiveClockDriver
    from woof.core.clock import DomainClock, DomainTicks

    monkeypatch.setattr(numerics, "_mode", "fast")
    hour, analysis = 360000, 180000
    spec = DomainTicks(grid_id=1, parent_id=0, parent_time_step_ratio=1, step_ticks=2000, dt_fp32=np.float32(20),
                       history_ticks=hour, restart_ticks=2 * hour, radt_ticks=None, stepra=None, cudt_ticks=None,
                       stepcu=None, bldt_ticks=None, stepbl=None,
                       **({} if second_cadence is None else dict(history_interval2_ticks=second_cadence,
                                                                 history_interval_change_ticks=hour)))
    run = NS(prec_acc_dt=0.0, prec_acc_dt1=0.0, output_diagnostics=1, auxhist3_interval=60, diag_int=60, wind_int=60,
             radt=0.0, cudt=0.0, bldt=0.0, use_adaptive_time_step=True)
    clock = DomainClock(spec, 100, 10 ** 8)
    clock.ticks = clock.dfi_start_ticks = analysis
    driver = object.__new__(AdaptiveClockDriver)
    driver.tick_den, driver.deadline_source, driver.model = 100, None, NS(node=lambda _g: NS(cfg=NS(run=run)))
    frames, checkpoints, step = [], [], 0
    while clock.ticks < analysis + 4 * hour:
        left = int(driver._to_next_alarm_anywhere({1: clock}) * 100)
        ticks = 2000 + 37 * (step % 11)
        step += 1
        clock.ticks += left if ticks >= left else ticks
        if clock.history_due():
            frames.append(clock.ticks - analysis)
        if clock.restart_due():
            checkpoints.append(clock.ticks - analysis)
    assert frames == [hour, 2 * hour, 3 * hour, 4 * hour]
    assert checkpoints == [2 * hour, 4 * hour]
    # The hourly means count from the analysis; the three-hourly diurnal marks are hours of the day and do not move.
    # Strict numerics, which this suite runs under, keeps WRF's own landing times.
    from woof.core import nwp_diagnostics
    from woof.core.adaptive_clock import _interval_total_ticks
    monkeypatch.setattr(nwp_diagnostics, "native_window", lambda: False)
    run.diurnal_diag = 1
    assert _interval_total_ticks(run, spec, 100, analysis) == [(hour, analysis), (3 * hour, 0)]
