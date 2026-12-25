"""A boundary time may fall inside a root step (54 s steps with hourly boundaries).

Breakage this prevents: every such run was refused.  WRF takes the step, but resets its boundary clock only where a step
starts on the boundary time, so from 3618 s on its edges are those of an hour later, and from 7236 s of two.
"""
import dataclasses
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from woof import numerics
from woof.core.clock import DomainClock, resolve_clock
from woof.ingest.lateral_bc import interval_index
from test_output_between_steps import _tree

HOURS = [SimpleNamespace(start_seconds=3600.0 * n, end_seconds=3600.0 * (n + 1)) for n in range(3)]


def _served(clock):
    """(step end, the time its boundary values belong to) of every step, as a launch reads them."""
    rows = []
    while not clock.at_stop_time:
        if clock.lbc_reset_due():
            clock.mark_force()
        clock.prepare_step()
        record = HOURS[interval_index(HOURS, clock.elapsed_seconds)]
        rows.append(((clock.ticks + clock.step_ticks) / clock.tick_den,
                     record.start_seconds + float(clock.dtbc_launch_fp32)))
        clock.advance()
    return np.array(rows)


def test_the_edges_are_those_of_the_step(monkeypatch):
    monkeypatch.setattr(numerics, "_mode", "fast")
    clock = resolve_clock(_tree((1, 3), step=54, history=3600.0, run_seconds=10800.0), lbc_interval_s=3600)
    rows = _served(DomainClock(clock.domains[0], clock.tick_den, clock.run_ticks))
    assert len(rows) == 200
    np.testing.assert_allclose(rows[:, 1], rows[:, 0], rtol=0, atol=1e-3)


def test_a_step_that_divides_the_interval_keeps_its_clock_bit_for_bit(monkeypatch):
    monkeypatch.setattr(numerics, "_mode", "fast")
    clock = resolve_clock(_tree((1, 3), step=60, history=3600.0, run_seconds=10800.0), lbc_interval_s=3600)
    assert clock.root.lbc_round_ticks == 1
    root, dtbc = DomainClock(clock.root, clock.tick_den, clock.run_ticks), np.float32(0)
    while not root.at_stop_time:
        assert root.lbc_reset_due() == (root.ticks % 3600 == 0)
        if root.lbc_reset_due():
            root.mark_force()
            dtbc = np.float32(0)
        root.prepare_step()
        dtbc = np.float32(dtbc + root.dt_fp32)
        assert root.dtbc_fp32.tobytes() == dtbc.tobytes()
        root.advance()


def test_an_adaptive_clock_lands_on_the_seam(monkeypatch):
    monkeypatch.setattr(numerics, "_mode", "fast")
    tree = _tree((1,), step=54, history=3600.0, run_seconds=10800.0)
    tree = dataclasses.replace(tree, domains=tuple(dataclasses.replace(
        dc, run=dataclasses.replace(dc.run, use_adaptive_time_step=True)) for dc in tree.domains))
    assert resolve_clock(tree, lbc_interval_s=3600).root.lbc_round_ticks == 1


def test_strict_numerics_says_what_wrf_does_with_it(monkeypatch):
    monkeypatch.setattr(numerics, "_mode", "strict")
    with pytest.raises(ValueError, match=r"d01 dt = 54 s exactly, cadence/dt = 200/3.*run a whole interval ahead"):
        resolve_clock(_tree((1, 3), step=54, history=3600.0, run_seconds=10800.0), lbc_interval_s=3600)


def test_a_child_made_from_a_history_takes_it_too(monkeypatch):
    from woof.offline_child_run import _child_boundary_clock
    monkeypatch.setattr(numerics, "_mode", "fast")
    clock = _child_boundary_clock(SimpleNamespace(dt=54.0, grid_id=2), lbc_interval_seconds=Fraction(3600), steps=200,
                                  output_steps=200)
    rows = _served(clock)
    np.testing.assert_allclose(rows[:, 1], rows[:, 0], rtol=0, atol=1e-3)
