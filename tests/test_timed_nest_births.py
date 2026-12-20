"""A nest with a ``time`` trigger is born at the time it declares.

The spawn walk asked its watches only on the leg lattice, the root's
history interval by default, so ``at_s = 300`` under hourly history was
born at 3600 s, and in a run shorter than an hour never.  The walk now ends
a leg on the instant of every ``time`` trigger (birth, retirement, re-arm)
and keeps the lattice for everything that reads a field.

Real clocks, real schedules and the real executor; only
``woof.core.dycore.step`` is stood in, as in ``test_spawn_runner``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from woof.core import uh_diag
from woof.core.nest_lifecycle import RearmConfig, RetireConfig
from woof.core.nest_spawn import SpawnConfig
from woof.core.spawn_runner import SpawnRunner
from test_nest_spawn_init import _live_parent
from test_spawn_runner import (_CountingCoupler, _CountingPreparer, _Prepared,
                               _leg_walk_case)

ROOT_STEP = 60.0


def _case(*, run_s, root_history_s, at_s=300.0, child_history_s=60.0, **child):
    exp = _leg_walk_case()

    def timed(dc, history, **extra):
        return replace(dc, history_interval_s=history, **extra,
                       run=replace(dc.run, run_seconds=run_s, output_interval_s=history))

    return replace(exp, run_seconds=run_s, domains=(
        timed(exp.domains[0], root_history_s),
        timed(exp.domains[1], child_history_s,
              spawn=SpawnConfig(trigger="time", at_s=at_s), **child)))


def _tree(monkeypatch, dexp, *, stepped):
    from woof.verify.cases.nest_ideal_common import assemble_idealized_tree

    parent, grids = _live_parent(dexp)
    monkeypatch.setattr("woof.core.dycore.step",
                        lambda state, cfg, **_k: stepped.append(cfg.grid_id))
    runner = SpawnRunner.from_experiment(
        dexp, on_child_built=_CountingPreparer(), array_module=np)
    model = assemble_idealized_tree(
        runner.active, parent.state, grids=(grids[0],),
        coupler_factory=_CountingCoupler, domain_preparer=lambda *_a, **_k: None)
    model._prepared_by_grid_id = {1: _Prepared()}
    return model, runner


def _walk(model, dexp, runner, **kwargs):
    from woof.runtime import walk_spawn_legs

    return walk_spawn_legs(model, dexp, None, spawn_runner=runner, writers=None,
                           lbc_interval_s=None, coupler_factory=_CountingCoupler,
                           validate_state=False, **kwargs)


def _carry_to(model, seconds):
    """The clocks as a restore of a checkpoint taken at ``seconds`` leaves them."""
    for node in model.walk_parent_first():
        clock = node.clock
        clock.ticks = int(round(float(seconds) * clock.tick_den))
        clock.step_count = max(
            0, (clock.ticks - clock.spec.start_ticks) // clock.spec.step_ticks)
    model._resumed = True
    model._resume_committed_history_grid_ids = frozenset()


def _events(runner, event):
    return [row["elapsed_seconds"] for row in runner.receipts if row["event"] == event]


@pytest.mark.parametrize("run_s", [1200.0, 7200.0])
def test_a_300_s_birth_lands_at_300_s_under_hourly_history(monkeypatch, run_s):
    """Both halves of the defect: in the 7200 s run the nest was born at
    3600 s, and in the 1200 s run it was never born."""
    dexp = _case(run_s=run_s, root_history_s=3600.0)
    stepped, frames = [], []
    model, runner = _tree(monkeypatch, dexp, stepped=stepped)
    _walk(model, dexp, runner, history_handler=lambda _model, node, _ticks: frames.append(
        (int(node.cfg.grid_id), float(node.clock.elapsed_seconds))))

    assert runner.birth_times == {2: 300.0}
    assert _events(runner, "spawned") == [300.0]
    assert stepped.count(1) == run_s / ROOT_STEP
    assert stepped.count(2) == 3 * (run_s - 300.0) / ROOT_STEP
    assert float(model.root.clock.elapsed_seconds) == run_s
    # The extra leg end publishes nothing of the parent's: its frames stay on
    # its own hourly calendar.
    assert [t for gid, t in frames if gid == 1] == [
        t for t in (0.0, 3600.0, 7200.0) if t <= run_s]
    assert min(t for gid, t in frames if gid == 2) == 300.0


def test_at_s_zero_is_born_one_root_step_in(monkeypatch):
    dexp = _case(run_s=1200.0, root_history_s=3600.0, at_s=0.0)
    model, runner = _tree(monkeypatch, dexp, stepped=[])
    _walk(model, dexp, runner)
    assert runner.birth_times == {2: ROOT_STEP}


def test_a_timed_episode_retires_and_rearms_on_its_own_times(monkeypatch):
    """``retire.at_s`` is episode age and ``cooldown_s`` follows the
    retirement: 300 + 420 = 720, 720 + 180 = 900, 900 + 420 = 1320."""
    dexp = _case(run_s=1800.0, root_history_s=3600.0,
                 retire=RetireConfig(trigger="time", at_s=420.0),
                 rearm=RearmConfig(max_firings=2, cooldown_s=180.0))
    model, runner = _tree(monkeypatch, dexp, stepped=[])
    _walk(model, dexp, runner)
    assert _events(runner, "spawned") == [300.0, 900.0]
    retired = [row["elapsed_seconds"] for row in runner.receipts if row.get("retired_grid_ids")]
    assert retired == [720.0, 1320.0]
    assert runner.episodes == {2: 2}


def test_a_resume_on_the_birth_instant_births_the_nest_there(monkeypatch):
    """A checkpoint is written before its boundary is asked, so the resume
    owes the birth, between two ticks of the lattice as on one."""
    from woof.runtime import resume_boundary_due

    dexp = _case(run_s=1200.0, root_history_s=3600.0)
    stepped = []
    model, runner = _tree(monkeypatch, dexp, stepped=stepped)
    _carry_to(model, 240.0)
    assert not resume_boundary_due(model, runner, leg=3600.0, total=1200.0)
    _carry_to(model, 300.0)
    assert resume_boundary_due(model, runner, leg=3600.0, total=1200.0)
    _walk(model, dexp, runner)
    assert runner.birth_times == {2: 300.0} and runner.spawns_executed == 1
    assert stepped.count(1) == 15 and stepped.count(2) == 45


def test_a_field_watch_is_not_asked_between_two_ticks_of_its_lattice(monkeypatch):
    """Two slots on the root: d02 timed at 60 s, d03 on updraft helicity.  The
    boundary taken for d02 must not evaluate d03 or spend the "strongest since
    I last looked" window d03 reads at 120 s."""
    dexp = _case(run_s=240.0, root_history_s=120.0, at_s=60.0)
    uh = replace(dexp.domains[1], grid_id=3,
                 run=replace(dexp.domains[1].run, grid_id=3),
                 spawn=SpawnConfig(trigger="uh", threshold=100.0, earliest_s=0.0,
                                   latest_s=240.0))
    dexp = replace(dexp, domains=(*dexp.domains, uh))
    model, runner = _tree(monkeypatch, dexp, stepped=[])
    root = model.root
    window = root.state.scratch((int(root.cfg.run.ny), int(root.cfg.run.nx)),
                                uh_diag.UH_SPAWN_WINDOW_SLOT)
    window[...] = np.float32(7.5)

    seen = []
    ask = runner.on_leg_boundary

    def watched(tree, **kwargs):
        record = ask(tree, **kwargs)
        seen.append((kwargs["t"], float(np.asarray(window).max())))
        return record

    monkeypatch.setattr(runner, "on_leg_boundary", watched)
    _walk(model, dexp, runner)
    assert runner.birth_times == {2: 60.0}
    assert seen == [(60.0, 7.5), (120.0, 0.0)]
    looked = [row["t"] for entry in runner.receipts for row in entry.get("watch_receipts", ())
              if row.get("grid_id") == 3 and "t" in row]
    assert looked == [120.0]


def test_a_birth_time_inside_a_root_step_takes_the_next_root_step():
    """``at_s`` is checked on the parent's step, which below d01 is finer than
    the root's; a leg can only end on a whole root step."""
    dexp = _case(run_s=1200.0, root_history_s=3600.0, at_s=320.0)
    runner = SpawnRunner.from_experiment(
        dexp, on_child_built=lambda *_a: None, array_module=np)
    assert runner.next_timed_instant(0.0) == 360.0
    assert not runner.timed_action_owed(300.0) and runner.timed_action_owed(360.0)


def test_a_fractional_root_step_keeps_the_declared_instant():
    """dt = 20/3 s: 300 s is 45 steps exactly, and no float may make it 46."""
    dexp = _case(run_s=1200.0, root_history_s=3600.0)
    root = replace(dexp.domains[0], time_step=6, time_step_fract_num=2, time_step_fract_den=3)
    runner = SpawnRunner.from_experiment(
        replace(dexp, domains=(root, dexp.domains[1])), on_child_built=lambda *_a: None,
        array_module=np)
    assert runner.next_timed_instant(0.0) == 300.0


def test_an_adaptive_clock_goes_on_through_a_leg_end(monkeypatch):
    """The walk resolves the calendar anew at every leg end.  The step an
    adaptive clock had reached, its count and its controller's memory were lost
    there, so each leg began again at the configured time step."""
    from woof.runtime import _retarget_tree_schedule

    dexp = _case(run_s=1200.0, root_history_s=3600.0)
    model, runner = _tree(monkeypatch, dexp, stepped=[])
    _retarget_tree_schedule(model, runner.active, 300.0, None)
    clock = model.root.clock
    configured = clock.step_ticks
    _carry_to(model, 300.0)
    memory = {"last_dt_num": 90, "last_dt_den": 1}
    clock.step_count, clock.step_ticks, clock.adaptive_state = 4, configured * 3 // 2, memory
    clock.dt_fp32 = np.float32(90.0)
    _retarget_tree_schedule(model, runner.active, 1200.0, None)
    after = model.root.clock
    assert after.elapsed_seconds == 300.0 and after.run_ticks / after.tick_den == 1200.0
    assert (after.step_count, after.step_ticks, float(after.dt_fp32)) == (4, configured * 3 // 2, 90.0)
    assert after.adaptive_state is memory
    # A fixed clock keeps no memory and its count stays the division it was.
    after.adaptive_state = None
    _retarget_tree_schedule(model, runner.active, 1200.0, None)
    assert (model.root.clock.step_count, model.root.clock.step_ticks) == (5, configured)


@pytest.mark.parametrize("at_s", [300.0, None])
def test_the_outer_boundary_follows_the_model_time_through_every_leg(monkeypatch, at_s):
    """The root's lateral boundary reads the model time off the clock it was
    bound to before the run.  The walk gave the root another one at its first
    leg, so a run with a nest to be born kept the boundary of its first instant
    to the end.  Here the boundary's time is read inside every root step, for a
    nest born at 300 s and for one that waits the whole run."""
    from types import SimpleNamespace

    dexp = _case(run_s=1200.0, root_history_s=600.0, at_s=at_s or 0.0)
    if at_s is None:
        dexp = replace(dexp, domains=(dexp.domains[0], replace(
            dexp.domains[1], spawn=SpawnConfig(trigger="uh", threshold=1.0e6,
                                               earliest_s=0.0, latest_s=1200.0))))
    model, runner = _tree(monkeypatch, dexp, stepped=[])
    root = model.root
    root.state.scratch((int(root.cfg.run.ny), int(root.cfg.run.nx)),
                       uh_diag.UH_SPAWN_WINDOW_SLOT)[...] = np.float32(0.0)
    boundary = SimpleNamespace(clock=root.clock, rolling=False)
    seen = []

    def step(state, cfg, **_kwargs):
        if cfg.grid_id == 1:
            seen.append((float(boundary.clock.elapsed_seconds), float(boundary.clock.dtbc_fp32),
                         float(root.clock.elapsed_seconds)))

    monkeypatch.setattr("woof.core.dycore.step", step)
    _walk(model, dexp, runner)
    assert len(seen) == 1200.0 / ROOT_STEP
    assert [held for held, _dtbc, _now in seen] == [now for _held, _dtbc, now in seen]
    assert seen[-1][0] == 1200.0 - ROOT_STEP and seen[-1][1] == 1200.0
    assert runner.birth_times == ({} if at_s is None else {2: 300.0})
