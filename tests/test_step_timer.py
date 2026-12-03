"""WOOF_STEP_TIMING (opt-in): where a model step's time goes, stage by stage.

Off by default, and off it patches nothing: every function the step path
calls is the original object.  On, the stages add up to the timed card time,
nested stages are counted once, the first outer step of a leg is not timed,
every Nth outer step is timed, and a whole forecast is word for word the
forecast without it.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import time
from dataclasses import replace

import numpy as np
import pytest

from conftest import requires_gpu


def _originals():
    from woof.core import step_timer
    from woof.core.physics import PhysicsDriver
    from woof.core.physics_inventory import PHYSICS_SLOT_DISPATCH

    rows = {}
    for module_name, attribute, _stage, _kind in step_timer.MODULE_PATCHES:
        module = importlib.import_module(module_name)
        rows[f"{module_name}.{attribute}"] = getattr(module, attribute)
    names = {name for name, _stage in step_timer.DRIVER_METHODS}
    for selector, _stage in step_timer.SLOT_STAGES:
        names |= {m for m in PHYSICS_SLOT_DISPATCH[selector].values() if m}
    for name in sorted(names):
        rows[f"PhysicsDriver.{name}"] = PhysicsDriver.__dict__.get(name)
    return rows


def test_switch_is_off_by_default(monkeypatch):
    from woof.core import step_timer

    monkeypatch.delenv(step_timer.ENV_ENABLE, raising=False)
    assert step_timer.sampling_interval() == 0
    assert step_timer.from_environment() is None
    for off in ("0", "off", "false", "no", ""):
        assert step_timer.sampling_interval({step_timer.ENV_ENABLE: off}) == 0
    assert step_timer.sampling_interval({step_timer.ENV_ENABLE: "1"}) == 1
    assert step_timer.sampling_interval({step_timer.ENV_ENABLE: "on"}) == 1
    assert step_timer.sampling_interval({step_timer.ENV_ENABLE: "25"}) == 25
    with pytest.raises(ValueError, match="WOOF_STEP_TIMING"):
        step_timer.sampling_interval({step_timer.ENV_ENABLE: "fast"})
    assert step_timer.table_interval({}) == step_timer.DEFAULT_TABLE_EVERY
    assert step_timer.table_interval({step_timer.ENV_TABLE: "0"}) == 0


def test_every_patch_target_exists():
    """A renamed stage function fails here, not silently in a run."""
    rows = _originals()
    missing = [name for name, fn in rows.items()
               if not name.startswith("PhysicsDriver.") and fn is None]
    assert not missing
    from woof.core.physics import PhysicsDriver

    for name in rows:
        if name.startswith("PhysicsDriver."):
            assert callable(getattr(PhysicsDriver, name.split(".", 1)[1])), name


def test_install_puts_every_original_back():
    from woof.core import step_timer

    before = _originals()
    timer = step_timer.StepTimer(1, 0, clock=step_timer.HostClock())
    timer.install()
    during = _originals()
    changed = [name for name in before if during[name] is not before[name]]
    assert changed, "install patched nothing"
    assert not timer.unpatched
    timer.uninstall()
    after = _originals()
    assert all(after[name] is before[name] for name in before)


def _drive(timer, periods, *, sleep=0.002):
    """A two-domain schedule with nested stages, on the host clock."""
    calls = []
    steppers = {}

    def inner(stage):
        opened = timer.push(None, stage)
        time.sleep(sleep)
        if opened:
            timer.pop()

    def on_step(grid_id, clock):
        time.sleep(sleep)            # checks
        inner("acoustic")
        inner("microphysics")
        calls.append(("step", grid_id))

    def on_force(child, parent, *_):
        time.sleep(sleep)
        calls.append(("force", child))

    def on_history(grid, ticks):
        time.sleep(sleep)

    wrapped = timer.wrap_callbacks(
        {"step": on_step, "force": on_force, "history": on_history,
         "feedback_prepare": None, "feedback_commit": None,
         "feedback_finalize": None, "restart": None,
         "period_begin": None, "period_commit": None}, steppers)
    for period in range(periods):
        wrapped["period_begin"](period, {})
        wrapped["step"](1, None)
        for _ in range(3):
            wrapped["force"](2, 1, None, None)
            wrapped["step"](2, None)
        wrapped["history"](1, 0)
        time.sleep(sleep)            # between steps
        wrapped["period_commit"](period, {})
    return calls, steppers


def test_stages_add_up_and_nest_once():
    from woof.core import step_timer

    timer = step_timer.StepTimer(1, 0, clock=step_timer.HostClock())
    timer.leg_begin()
    try:
        _drive(timer, periods=4)
    finally:
        timer.uninstall()
    receipt = timer.receipt()
    assert receipt["outer_steps"] == 4
    assert receipt["timed_outer_steps"] == 3      # the first is warm-up
    assert receipt["domains"]["1"]["steps_timed"] == 3
    assert receipt["domains"]["2"]["steps_timed"] == 9
    total = sum(row["seconds"] for row in receipt["rows"])
    assert total == pytest.approx(receipt["card_seconds"], rel=1e-6, abs=1e-5)
    stages = {(row["domain"], row["stage"]): row for row in receipt["rows"]}
    for key in ((1, "acoustic"), (1, "microphysics"), (1, "step_checks"),
                (2, "acoustic"), (2, "nest_forcing"), (1, "output"),
                (0, "between_steps")):
        assert key in stages, key
    # Exclusive time: each stage holds about its own sleeps, not its children's.
    per_call = 0.002
    assert stages[(2, "acoustic")]["seconds"] == pytest.approx(9 * per_call, rel=0.6)
    assert stages[(2, "step_checks")]["seconds"] < 2 * 9 * per_call
    assert "acoustic sub-steps" in timer.table()


def test_every_nth_outer_step_and_table_cadence():
    from woof.core import step_timer

    printed = []

    class Sink:
        enabled = True

        def step_timing(self, *, text, receipt, final):
            printed.append((receipt["outer_steps"], final))

    timer = step_timer.StepTimer(3, 4, clock=step_timer.HostClock(), sink=Sink())
    timer.leg_begin()
    try:
        _drive(timer, periods=10, sleep=0.0)
    finally:
        timer.leg_end()
    # Leg outer steps 1..10: 1 is warm-up; 4, 7 and 10 are timed.
    assert timer.timed_outer_steps == 3
    assert timer.steps[1] == 3
    assert printed == [(4, False), (8, False), (10, True)]


def test_step_log_carries_the_table(tmp_path):
    from datetime import datetime

    from woof.core import step_timer
    from woof.progress_log import STEP_LOG_FILENAME, StepLog, read_step_log

    log = StepLog(start_time=datetime(2012, 3, 2, 12), run_seconds=60.0,
                  jsonl_path=tmp_path / STEP_LOG_FILENAME)
    timer = step_timer.StepTimer(1, 0, clock=step_timer.HostClock(), sink=log)
    timer.leg_begin()
    try:
        _drive(timer, periods=2, sleep=0.0)
    finally:
        timer.leg_end()
    log.close(status="SUCCESS")
    records = [r for r in read_step_log(tmp_path / STEP_LOG_FILENAME)
               if r["event"] == "step_timing"]
    assert len(records) == 1 and records[0]["final"] is True
    assert records[0]["step_timing"]["schema"] == step_timer.SCHEMA
    assert records[0]["text"].startswith("Step timing (WOOF_STEP_TIMING=1)")
    json.dumps(records[0])


def _snapshot(state, cp):
    arrays = {k: v for k, v in vars(state).items() if isinstance(v, cp.ndarray)}
    arrays.update({"scratch/" + k: v for k, v in state._scratch.items()})
    physics = getattr(state, "physics", None)
    if physics is not None:
        arrays.update({"physics/" + k: v for k, v in physics.fields.items()
                       if isinstance(v, cp.ndarray)})
    rows = {}
    for name, array in sorted(arrays.items()):
        if name.endswith("_ptr"):
            # Scratch that holds device addresses (the health ledger's
            # pointer tables): where an array was allocated, not a value.
            continue
        host = np.ascontiguousarray(cp.asnumpy(array))
        rows[name] = hashlib.sha256(host.tobytes()).hexdigest()
    return rows


def _nested_forecast(monkeypatch, switch):
    """The TEMF nested test's tree: a 3 km parent with a 1 km child, LES-style
    Smagorinsky mixing (km_opt 4), a PBL and a surface layer, feedback on."""
    import cupy as cp
    from test_physics_driver import _full_state
    from idealised_parent_fixture import _experiment
    from woof.experiment import DomainConfig
    from woof.core import step_timer
    from woof.core.nest import NestCoupler
    from woof.core.model import execute_experiment, FeedbackScratch
    from woof.core.physics import initialize_physics
    from woof.ingest.lateral_bc import (attach_lateral_boundaries,
                                         build_state_lateral_boundaries)
    from woof.verify.cases.nest_ideal_common import assemble_idealized_tree

    monkeypatch.setenv(step_timer.ENV_ENABLE, switch)
    monkeypatch.setenv(step_timer.ENV_TABLE, "0")
    step_timer.reset()
    state, cfg, _driver = _full_state(nx=33, ny=33, nz=24, dt=6.,
        dx=3000., dy=3000., ztop=15000., run_seconds=24.,
        bl_pbl_physics=10, sf_sfclay_physics=10, sf_surface_physics=0,
        ra_physics=0, mp_physics=0, cu_physics=0, bldt=0., km_opt=4,
        specified=True, spec_bdy_width=5, spec_zone=1, relax_zone=4)
    attach_lateral_boundaries(state, build_state_lateral_boundaries(
        [state, state], [0., 3600.], spec_bdy_width=5, spec_zone=1, relax_zone=4))
    exp = _experiment(cfg)
    root = replace(exp.root, time_step=6, history_interval_s=12.)
    child_cfg = replace(cfg, nx=27, ny=27, dx=1000., dy=1000., dt=2.,
                        nested=True, grid_id=2, specified=False)
    child = DomainConfig(grid_id=2, parent_id=1, i_parent_start=12,
        j_parent_start=12, parent_grid_ratio=3, parent_time_step_ratio=3,
        history_interval_s=12., run=child_cfg)
    exp = replace(exp, run_seconds=24., domains=(root, child), feedback=1)

    def prepare(s, dc, grid, start):
        if getattr(s, 'physics', None) is None:
            initialize_physics(s, dc.run, landmask=1., tsk=299., glw=310., swdown=450.)

    model = assemble_idealized_tree(exp, state, domain_preparer=prepare,
        coupler_factory=lambda node: NestCoupler(node, feedback=1))
    node = model.node(2)
    node.coupler.feedback_prepare(node, FeedbackScratch())
    node.coupler.feedback_commit(node)
    node.coupler.feedback_finalize(node)
    execute_experiment(model, experiment=exp)
    cp.cuda.Stream.null.synchronize()
    assert model.node(1).clock.step_count == 4
    assert model.node(2).clock.step_count == 12
    return {gid: _snapshot(model.node(gid).state, cp) for gid in (1, 2)}


@pytest.mark.gpu
@requires_gpu
def test_nested_forecast_is_word_for_word_and_tabled(monkeypatch):
    from woof.core import step_timer

    before = _originals()
    plain = _nested_forecast(monkeypatch, "0")
    assert step_timer.run_receipt() is None
    timed = _nested_forecast(monkeypatch, "1")
    for gid in (1, 2):
        differing = [k for k in sorted(set(plain[gid]) | set(timed[gid]))
                     if plain[gid].get(k) != timed[gid].get(k)]
        assert not differing, f"d{gid:02d}: {differing}"
    after = _originals()
    assert all(after[name] is before[name] for name in before)
    receipt = step_timer.run_receipt()
    step_timer.reset()
    assert receipt["clock"] == "CardClock"
    assert receipt["timed_outer_steps"] == 3
    assert receipt["domains"]["1"]["steps_timed"] == 3
    assert receipt["domains"]["2"]["steps_timed"] == 9
    # RK3 with time_step_sound 4 (the fixture's default): 1 + 2 + 4 sub-steps.
    sound = receipt["domains"]["2"]["acoustic_substeps_per_step"]
    assert sound and sound == int(sound) and sound >= 3
    stages = {(row["domain"], row["stage"]) for row in receipt["rows"]}
    for key in ((1, "rk_large_step"), (1, "acoustic"), (1, "advection_momentum"),
                (1, "advection_scalar"), (1, "diffusion_les"), (1, "pbl"),
                (1, "surface_land"), (1, "lateral_boundaries"),
                (2, "acoustic"), (2, "nest_forcing"), (2, "feedback"),
                (1, "halo_copy"), (0, "between_steps")):
        assert key in stages, key
    total = sum(row["seconds"] for row in receipt["rows"])
    assert total == pytest.approx(receipt["card_seconds"], rel=1e-6, abs=1e-5)
    assert receipt["card_seconds"] <= receipt["host_seconds"] * 1.05


def test_config_route_report_carries_the_table_only_when_on(tmp_path, monkeypatch):
    """woof run CONFIG writes report.json from runtime._write_runtime_report."""
    from datetime import datetime
    from types import SimpleNamespace

    from woof import runtime
    from woof.core import step_timer

    exp = SimpleNamespace(name="t", start_time=datetime(2012, 3, 2, 12),
                          run_seconds=60.0, domains=())
    summary = SimpleNamespace(nan_free=True, completed_seconds=60.0,
                              wrfout_paths=[], hydro_receipts=None)
    monkeypatch.delenv(step_timer.ENV_ENABLE, raising=False)
    step_timer.reset()
    assert step_timer.from_environment() is None
    off = json.loads(runtime._write_runtime_report(
        tmp_path, exp, summary, wall_seconds=1.0).read_text())
    assert "step_timing" not in off
    monkeypatch.setenv(step_timer.ENV_ENABLE, "1")
    monkeypatch.setenv(step_timer.ENV_TABLE, "0")
    step_timer.reset()
    timer = step_timer.from_environment()
    timer._clock = step_timer.HostClock()
    timer.leg_begin()
    try:
        _drive(timer, periods=2, sleep=0.0)
    finally:
        timer.leg_end()
    on = json.loads(runtime._write_runtime_report(
        tmp_path, exp, summary, wall_seconds=1.0).read_text())
    step_timer.reset()
    assert on["step_timing"]["schema"] == step_timer.SCHEMA
    assert on["step_timing"]["timed_outer_steps"] == 1
    assert {k: v for k, v in on.items() if k != "step_timing"} == off
