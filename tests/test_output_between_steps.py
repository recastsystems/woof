"""Output on a step that does not divide the interval, as WRF writes it.

3.0.19 and earlier refused hourly output at 54 s (WRF's 6 x dx at 9 km) and
5 minute output at 18 s; wrf.exe writes on the first step at or after each.
"""
from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta
from fractions import Fraction

import pytest

from woof.core.clock import DomainClock, resolve_clock
from test_clock import _chain_experiment


def _tree(ratios, *, step, history, run_seconds, restart=0.0):
    """A chain of domains on a whole-second root step with one output interval."""
    exp = _chain_experiment(ratios, run_seconds=run_seconds)
    domains, dt = [], None
    for dc in exp.domains:
        import numpy as np
        dt = np.float32(step) if dc.parent_id == 0 else dt / np.float32(dc.parent_time_step_ratio)
        run = dataclasses.replace(dc.run, dt=float(dt), output_interval_s=history,
                                  radt=0.0, radt_minutes=0.0, cudt_minutes=0.0)
        extra = {"time_step": step} if dc.parent_id == 0 else {}
        domains.append(dataclasses.replace(dc, history_interval_s=history, run=run, **extra))
    return dataclasses.replace(exp, domains=tuple(domains), restart_interval_s=restart)


def _seconds(clock, index):
    spec = clock.domains[index]
    return [float(Fraction(at, clock.tick_den)) for at in
            spec.history_offsets(clock.run_ticks)]


def test_hourly_output_at_54_seconds_is_written_on_the_next_step():
    clock = resolve_clock(_tree((1, 3), step=54, history=3600.0, run_seconds=10800.0))
    assert _seconds(clock, 0) == [0.0, 3618.0, 7236.0, 10800.0]
    # The nest's 18 s step reaches the hour itself.
    assert _seconds(clock, 1) == [0.0, 3600.0, 7200.0, 10800.0]


def test_a_walk_of_the_clock_writes_the_same_frames():
    exp = _tree((1,), step=18, history=300.0, run_seconds=1800.0, restart=600.0)
    clock = resolve_clock(exp)
    spec = clock.domains[0]
    walked, held, restarts = [], [], []
    dom = DomainClock(spec, clock.tick_den, clock.run_ticks)
    for _ in range(clock.run_ticks // spec.step_ticks + 1):
        if dom.history_due():
            walked.append(dom.ticks)
        if dom.history_rings_within_step():
            held.append(dom.ticks + dom.step_ticks)
        if dom.restart_due():
            restarts.append(dom.ticks)
        dom.ticks += dom.step_ticks
    assert walked == [0, 306, 612, 900, 1206, 1512, 1800]
    # The step before each frame holds its reflectivity.
    assert held == [306, 612, 900, 1206, 1512, 1800]
    assert restarts == [612, 1206, 1800]

    # The single-domain loop rings on the same steps.
    from woof.runtime import alarm_steps, history_output_due
    every = alarm_steps(300.0, 18.0, "output_interval_s")
    assert [step + 1 for step in range(100) if history_output_due(step, every)] == [
        at // 18 for at in walked[1:]]
    assert alarm_steps(3600.0, 18.0, "output_interval_s") == 200

    # And the prepared run's own inventory names those files.
    from woof.prepared_single_domain_forecast import _history_output_schedule
    rows = _history_output_schedule(
        start_time=datetime(2026, 7, 28, 12), run_seconds=1800.0,
        cadence_seconds=300.0, step_seconds=Fraction(18))
    assert [row[0] for row in rows] == [float(at) for at in walked]
    assert rows[1][2] == "wrfout_d01_2026-07-28_12_05_06"


def test_a_nest_step_that_is_not_whole_seconds_writes_on_a_whole_second():
    clock = resolve_clock(_tree((1, 3), step=13, history=600.0, run_seconds=1300.0))
    root, nest = _seconds(clock, 0), _seconds(clock, 1)
    assert root == [0.0, 611.0, 1209.0]
    assert nest == [0.0, 611.0, 1209.0]
    assert all(value == int(value) for value in nest)


def test_an_interval_the_steps_divide_is_the_calendar_it_was():
    clock = resolve_clock(_tree((1, 3), step=60, history=900.0, run_seconds=3600.0,
                                restart=1800.0))
    assert all(spec.history_round_ticks == spec.restart_round_ticks == 1
               for spec in clock.domains)
    assert _seconds(clock, 1) == [0.0, 900.0, 1800.0, 2700.0, 3600.0]


def test_a_full_lead_rounded_to_a_step_is_a_full_frame():
    from woof.io.history_selection import HistorySelection
    chosen = HistorySelection.from_mapping(
        {"full_history_interval_s": 3600, "between_preset": "minimal"}, source="t")
    assert chosen.for_lead(3618.0, 54.0) is chosen
    assert chosen.for_lead(3672.0, 54.0) is not chosen
    assert chosen.for_lead(3600.0) is chosen


def test_checkpoint_at_accepts_the_interval_and_the_step_it_lands_on():
    from woof.checkpoint_schedule import resolve
    start = datetime(2026, 7, 28, 12)
    def at(item):
        return resolve((item,), start_time=start, run_ticks=10800, restart_ticks=3600,
                       tick_den=1, restart_round_ticks=54).ticks
    assert at("2026-07-28_13:00:00") == at("2026-07-28_13:00:18") == frozenset({3618})
    with pytest.raises(ValueError, match="no checkpoint is ever written"):
        at("2026-07-28_13:00:54")
