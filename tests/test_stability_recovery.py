"""CPU checkpoint I/O, retry discrimination and owned-output rollback."""
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from fractions import Fraction
import json
from pathlib import Path
from threading import Condition
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core.health import HealthCheckError, validate_fields_cpu
from conftest import requires_cupy
from woof.io import restart
from woof.io.wrfout import PerDomainWrfoutWriters, wrfout_filename
from woof.output_identity import completed_file_record
from woof.progress_log import write_frame_marker
from woof.stability_recovery import (CLOCK_POLICY_FIELDS, RAISE_AFTER_S, RAISE_INTERVAL_S,
                                      RAISE_STEPS, NestedHealthRecovery, raised_clock_policy,
                                      reduced_clock_policy)
from test_restart import _cfg, _sealed_tree_fixture


@dataclass(frozen=True)
class Domain:
    grid_id: int
    parent_id: int
    run: object
    start_time: object = None
    i_parent_start: int = 1
    j_parent_start: int = 1
    spawn: object = None
    retire: object = None
    follow: object = None


@dataclass(frozen=True)
class Experiment:
    start_time: object
    domains: tuple
    relocation: object


def _health_error():
    report = validate_fields_cpu({"w": np.array([239.79], np.float32)},
                                phase="post-d01-sync.d02")
    assert not report.ok
    return HealthCheckError(report)


def _checkpoint(monkeypatch, tmp_path):
    model, start = _sealed_tree_fixture(
        monkeypatch, forcing_count=3, run_seconds=7200, payload_seed=4,
        run_overrides={"use_adaptive_time_step": True,
                       "max_time_step": 20, "min_time_step": 5})
    for node in model.walk_parent_first():
        cfg = node.cfg
        node.cfg = Domain(cfg.grid_id, cfg.parent_id, cfg.run,
                          i_parent_start=cfg.i_parent_start,
                          j_parent_start=cfg.j_parent_start)
        node.state.w[...] = 0
        node.clock.step_ticks = 10
        node.clock.dt_fp32 = np.float32(10)
        node.clock.elapsed_seconds = 3600
        node.clock.adaptive_state = None
    checkpoint = restart.write_tree_restart(
        tmp_path, model, start + timedelta(seconds=3600))
    experiment = Experiment(start, tuple(node.cfg for node in
                                        model.walk_parent_first()),
                            SimpleNamespace(enabled=False))

    class WValidator:
        def __init__(self, node):
            self.node = node

        def require_healthy(self, *, phase):
            report = validate_fields_cpu({"w": self.node.state.w}, phase=phase)
            if not report.ok:
                raise HealthCheckError(report)

    import woof.core.health as health
    monkeypatch.setattr(health, "health_validator_for_domain",
                        lambda _model, node: WValidator(node))
    return model, experiment, checkpoint


def test_policy_halves_actual_step_and_caps_the_next_adaptive_leg():
    cfg = _cfg(use_adaptive_time_step=True, max_time_step=30,
               min_time_step=5, target_cfl=1.2, target_hcfl=.7)
    reduced, evidence = reduced_clock_policy(
        cfg, failed_dt=Fraction(621, 100), checkpoint_dt=Fraction(7))
    assert Fraction(reduced.max_time_step, reduced.max_time_step_den) == Fraction(31, 10)
    assert Fraction(reduced.starting_time_step, reduced.starting_time_step_den) == Fraction(31, 10)
    assert Fraction(reduced.min_time_step, reduced.min_time_step_den) == Fraction(31, 10)
    assert reduced.target_cfl == .6 and reduced.target_hcfl == .35
    assert evidence["maximum_step_s"] == [30., 3.1]
    assert reduced.w_damping == cfg.w_damping
    assert reduced.epssm == cfg.epssm


# NEEDS CUPY INSTALLED, and opens no device: the recovery restores a real checkpoint, and the restore imports
# woof.core.microphysics (its spec-zone ring guard), which imports CuPy at module scope.  On an install without
# CuPy, as the public CPU job is, the restore raised ModuleNotFoundError and no recovery was tested.
@requires_cupy
def test_real_two_domain_checkpoint_restores_corruption_and_records_retry(
        monkeypatch, tmp_path):
    model, exp, checkpoint = _checkpoint(monkeypatch, tmp_path)
    history = [{"ticks": 3600}, {"ticks": 3700}]
    notices = []
    observer = SimpleNamespace(restarting=notices.append,
        warn=lambda code, message, **record: notices.append((code, record)))
    recovery = NestedHealthRecovery(model=model, experiment=exp,
        output_directory=tmp_path, history=history, observer=observer)
    calls = []

    def execute(active):
        calls.append(active)
        if len(calls) == 1:
            model.node(2).state.w[...] = np.float32(239.79)
            model.root.clock.ticks = 3700
            model.root.clock.elapsed_seconds = 3700
            raise _health_error()
        np.testing.assert_array_equal(model.node(2).state.w, 0)
        assert model.root.clock.ticks == 3600
        assert model.node(2).coupler.valid is False
        assert active.domains[1].run.max_time_step == 5
        assert model.node(2).cfg.run.target_cfl == exp.domains[1].run.target_cfl / 2
        return "clean-replayed-leg"

    assert recovery.run(execute) == "clean-replayed-leg"
    assert len(calls) == 2
    assert history == [{"ticks": 3600}]
    receipt = json.loads(recovery.receipt_path.read_text())
    assert receipt["status"] == "RECOVERED"
    assert receipt["attempts"][0]["checkpoint"] == str(checkpoint.resolve())
    assert receipt["failures"][0]["domain"] == "d02"
    assert any(isinstance(event, tuple) and event[0] == "stability_retry"
               for event in notices)


@requires_cupy
def test_retry_is_bounded_and_each_cap_shrinks(monkeypatch, tmp_path):
    model, exp, _ = _checkpoint(monkeypatch, tmp_path)
    recovery = NestedHealthRecovery(model=model, experiment=exp,
                                    output_directory=tmp_path)
    calls = []

    def execute(active):
        calls.append(active.domains[0].run.max_time_step /
                     (active.domains[0].run.max_time_step_den or 1))
        model.root.clock.ticks = 3700
        model.root.clock.elapsed_seconds = 3700
        raise _health_error()

    with pytest.raises(HealthCheckError):
        recovery.run(execute)
    assert calls == [20, 5, 2.5]
    receipt = json.loads(recovery.receipt_path.read_text())
    assert receipt["status"] == "EXHAUSTED"
    assert len(receipt["attempts"]) == 2
    assert len(receipt["failures"]) == 3


@pytest.mark.parametrize("failure", [MemoryError("capacity"),
    ValueError("bad config"), FloatingPointError("untyped nonfinite")])
def test_only_typed_full_state_gate_failures_retry(monkeypatch, tmp_path, failure):
    model, exp, _ = _checkpoint(monkeypatch, tmp_path)
    recovery = NestedHealthRecovery(model=model, experiment=exp,
                                    output_directory=tmp_path)
    calls = []
    def execute(_active):
        calls.append(1)
        raise failure
    with pytest.raises(type(failure)) as observed:
        recovery.run(execute)
    assert observed.value is failure
    assert calls == [1] and recovery.receipt["attempts"] == []


@pytest.mark.parametrize("reason", ["missing", "torn", "fixed", "moving"])
def test_unproven_recovery_fails_closed(monkeypatch, tmp_path, reason):
    model, exp, checkpoint = _checkpoint(monkeypatch, tmp_path)
    if reason == "missing":
        model._last_checkpoint = None
    elif reason == "torn":
        child = restart.tree_restart_members(checkpoint)[2]
        child.unlink()
    elif reason == "fixed":
        exp = replace(exp, domains=tuple(replace(dc,
            run=replace(dc.run, use_adaptive_time_step=False)) for dc in exp.domains))
        for dc in exp.domains:
            model.node(dc.grid_id).cfg = dc
    else:
        exp = replace(exp, relocation=SimpleNamespace(enabled=True))
    recovery = NestedHealthRecovery(model=model, experiment=exp,
                                    output_directory=tmp_path)
    def execute(_active):
        raise _health_error()
    with pytest.raises(HealthCheckError):
        recovery.run(execute)
    assert json.loads(recovery.receipt_path.read_text())["status"] == "REFUSED"


def _writer_shell(tmp_path):
    manager = object.__new__(PerDomainWrfoutWriters)
    manager.output_dir = tmp_path / "wrfout"
    manager.output_dir.mkdir()
    paths = []
    for hour in (0, 1, 2):
        path = manager.output_dir / wrfout_filename(datetime(2026, 10, 4, hour), 2)
        path.write_bytes(f"owned frame {hour}".encode())
        paths.append(path)
        write_frame_marker(tmp_path / "ready", domain=2,
                           valid_time=datetime(2026, 10, 4, hour), path=path)
    writer = SimpleNamespace(paths=paths.copy(), _condition=Condition(),
        _completed_records=[completed_file_record(path) for path in paths])
    writer.completed_records = tuple(writer._completed_records)
    manager._writers = {2: writer}
    manager._archived_paths = []
    manager._archived_records = []
    manager._captured_paths = []
    manager._published_paths = set(paths)
    manager.drain = lambda: None
    return manager, paths


def test_writer_rewind_discards_only_owned_suffix_and_markers(tmp_path):
    manager, paths = _writer_shell(tmp_path)
    unrelated = manager.output_dir / "unrelated"
    unrelated.write_text("preserve")
    receipts = manager.rewind_to_checkpoint(datetime(2026, 10, 4, 1),
        marker_directory=tmp_path / "ready",
        before_delete=lambda records: (
            all(path.exists() for path in paths) or pytest.fail(
                "deletion started before its receipt was recorded")))
    assert [path.exists() for path in paths] == [True, True, False]
    assert unrelated.exists()
    assert manager.paths == tuple(paths[:2])
    assert len(receipts) == 2
    assert receipts[0]["bytes"] == len(b"owned frame 2")
    assert not (tmp_path / "ready" / f"{paths[2].name}.json").exists()
    assert paths[2] not in manager._published_paths


def test_writer_rewind_refuses_modified_output_before_deleting_anything(tmp_path):
    manager, paths = _writer_shell(tmp_path)
    paths[2].write_bytes(b"modified externally")
    with pytest.raises(RuntimeError, match="changed|replaced|wrote"):
        manager.rewind_to_checkpoint(datetime(2026, 10, 4, 0),
                                     marker_directory=tmp_path / "ready")
    assert all(path.exists() for path in paths)


def _counting_coupler(child):
    from woof.core.nest import NestCoupler
    from woof.core.microphysics_transition import resolve_microphysics_transition
    coupler = object.__new__(NestCoupler)
    coupler.child_node = child
    coupler.microphysics_transition = resolve_microphysics_transition(
        child.parent.cfg.run, child.cfg.run)
    coupler.reset_restart_observation()
    coupler._valid = True
    return coupler


def test_actual_restart_resets_force_observation_without_relaxing_coverage(
        monkeypatch, tmp_path):
    from woof.runtime import _write_microphysics_transition_receipt
    model, exp, checkpoint = _checkpoint(monkeypatch, tmp_path)
    child = model.node(2)
    coupler = _counting_coupler(child)
    child.coupler = coupler
    coupler.force_count = 3650
    coupler.first_parent_ticks = 10
    coupler.last_parent_ticks = 3700
    coupler.first_parent_step = 1
    coupler.last_parent_step = 3650
    coupler._last_tables = object()
    coupler._prepared_feedback = object()
    model.root.clock.step_count = 3650
    model.root.clock.ticks = 3700
    restart.restore_tree_restart(checkpoint, model)
    assert coupler.force_count == 0
    assert coupler.first_parent_step is None and coupler.last_parent_step is None
    assert coupler._last_tables is None and coupler._prepared_feedback is None
    assert not coupler.valid
    assert model.root.clock.step_count == 3600
    # Ten replayed parent steps have exactly ten newly observed forces.
    model.root.clock.step_count = 3610
    model.root.clock.ticks = 3700
    model.root.clock.elapsed_seconds = 3700
    coupler.force_count = 10
    coupler.first_parent_ticks = 3610
    coupler.last_parent_ticks = 3700
    coupler.first_parent_step = 3601
    coupler.last_parent_step = 3610
    evidence = tmp_path / "evidence"
    evidence.mkdir(exist_ok=True)
    path, _sha, edges = _write_microphysics_transition_receipt(
        evidence, model, SimpleNamespace(name="restart-coverage"), resumed=True)
    assert edges[0]["process_force_count"] == 10
    assert edges[0]["force_count_matches_parent_steps"] is True
    assert json.loads(path.read_text())["resumed_process"] is True
    # Removing one FORCE still fails the unchanged full coverage gate.
    coupler.force_count = 9
    with pytest.raises(RuntimeError, match="coverage is incomplete"):
        _write_microphysics_transition_receipt(
            evidence, model, SimpleNamespace(name="restart-coverage"), resumed=True)


@requires_cupy
def test_retry_receipt_preserves_abandoned_force_observation(monkeypatch, tmp_path):
    model, exp, _checkpoint_path = _checkpoint(monkeypatch, tmp_path)
    child = model.node(2)
    child.coupler = _counting_coupler(child)
    child.coupler.force_count = 11
    child.coupler.first_parent_step = 3601
    child.coupler.last_parent_step = 3611
    child.coupler.first_parent_ticks = 3610
    child.coupler.last_parent_ticks = 3710
    recovery = NestedHealthRecovery(model=model, experiment=exp,
                                    output_directory=tmp_path)
    calls = []
    def execute(_active):
        calls.append(1)
        if len(calls) == 1:
            model.root.clock.ticks = 3710
            raise _health_error()
        assert child.coupler.force_count == 0
        return "replayed"
    assert recovery.run(execute) == "replayed"
    abandoned = recovery.receipt["attempts"][0]["discarded_leg_force_observations"]
    assert abandoned["d02"]["process_force_count"] == 11



@requires_cupy
def test_what_the_failed_steps_left_in_the_nest_s_boundary_fields_does_not_stop_the_retry(monkeypatch, tmp_path):
    """THE BREAKAGE: 12, 3 and 1 km over Mount Rainier went unstable, was taken back to its checkpoint, and was refused
    there: "nest.scratch.nest_child_field ... non-finite value nan". No checkpoint holds these fields; the next FORCE
    writes them before they are read."""
    model, exp, _path = _checkpoint(monkeypatch, tmp_path)
    child = model.node(2)
    child.coupler = _counting_coupler(child)
    left = {slot: np.full((3, 4), np.nan, np.float32) for slot in ("nest_parent_field", "nest_child_field", "nest_u_bxs", "nest_u_btxs")}
    donors = np.arange(4.0, dtype=np.float32)
    calls = []

    def execute(_active):
        calls.append(1)
        if len(calls) == 1:
            monkeypatch.setattr(child.state, "_scratch", {**getattr(child.state, "_scratch", {}), **left, "nest_sint_ci_m": donors},
                                raising=False)
            model.root.clock.ticks = 3710
            raise _health_error()
        return "replayed"
    recovery = NestedHealthRecovery(model=model, experiment=exp, output_directory=tmp_path)
    assert recovery.run(execute) == "replayed"
    assert not any(value.any() for value in left.values())
    assert donors.tolist() == [0.0, 1.0, 2.0, 3.0]


def _step_gate_error(grid_id=2, step=4):
    from woof.core.health import StepStabilityError
    return StepStabilityError(
        f"d{grid_id:02d} integration produced a non-finite state at model step {step}",
        grid_id=grid_id, step=step, variable="u/w/theta'")


def test_step_gate_failure_is_typed_and_keeps_its_message():
    """Brought from jacobbieker/woof#115 (Apache-2.0)."""
    from woof.core.health import StepStabilityError
    error = _step_gate_error(grid_id=3, step=4)
    # Still the RuntimeError every reader matched, with the same text.
    assert isinstance(error, RuntimeError)
    assert isinstance(error, StepStabilityError)
    assert str(error) == "d03 integration produced a non-finite state at model step 4"
    assert (error.grid_id, error.step, error.phase) == (3, 4, "step.d03")
    assert error.variable == "u/w/theta'"


@requires_cupy
def test_step_gate_failure_enters_recovery_and_retries(monkeypatch, tmp_path):
    """A blow-up trips the per-step gate before the full-state validator;
    that failure must reach the recovery, not bypass it.  THE BREAKAGE: the
    gate raised a plain RuntimeError, the recovery caught only
    HealthCheckError, and its receipt read attempts: [] and failures: [].
    Brought from jacobbieker/woof#115 (Apache-2.0)."""
    model, exp, _ = _checkpoint(monkeypatch, tmp_path)
    recovery = NestedHealthRecovery(model=model, experiment=exp,
                                    output_directory=tmp_path)
    calls = []

    def execute(active):
        calls.append(active)
        if len(calls) == 1:
            model.root.clock.ticks = 3700
            model.root.clock.elapsed_seconds = 3700
            raise _step_gate_error()
        return "replayed"

    assert recovery.run(execute) == "replayed"
    receipt = json.loads(recovery.receipt_path.read_text())
    assert receipt["status"] == "RECOVERED"
    assert len(receipt["attempts"]) == 1
    failure = receipt["failures"][0]
    assert failure["error_type"] == "StepStabilityError"
    assert (failure["domain"], failure["phase"]) == ("d02", "step.d02")
    assert failure["variable"] == "u/w/theta'"


def test_unrecoverable_step_gate_failure_says_why(monkeypatch, tmp_path):
    """A moving tree cannot be rolled back; the receipt names the failure
    and the refusal.  Brought from jacobbieker/woof#115 (Apache-2.0)."""
    model, exp, _ = _checkpoint(monkeypatch, tmp_path)
    exp = replace(exp, relocation=SimpleNamespace(enabled=True))
    recovery = NestedHealthRecovery(model=model, experiment=exp,
                                    output_directory=tmp_path)
    error = _step_gate_error(grid_id=3)

    def execute(_active):
        raise error

    with pytest.raises(RuntimeError) as observed:
        recovery.run(execute)
    assert observed.value is error
    receipt = json.loads(recovery.receipt_path.read_text())
    assert receipt["status"] == "REFUSED"
    assert receipt["attempts"] == []
    assert receipt["failures"][0]["domain"] == "d03"
    assert "moving" in receipt["refusal"]


def test_the_step_gates_raise_the_typed_failure():
    """Both per-step gates (the inline one and the deferred ledger one)
    raise StepStabilityError, so the recovery sees them."""
    import inspect
    from woof.core import model as model_module, streaming
    inline = inspect.getsource(model_module.execute_experiment)
    assert inline.count("raise StepStabilityError(") == 2
    assert "StepStabilityError(" in inspect.getsource(streaming.defer_step_health)


@requires_cupy
def test_deferred_drain_failure_enters_recovery_and_retries(monkeypatch, tmp_path):
    """On a default run the health ledger is on, and a blow-up is found at
    its deferred drain, not at the per-step gate.  THE BREAKAGE: the drain
    raised an untyped FloatingPointError, so a nested 12-3 km run that blew
    up at a 600 s start ended with attempts: [] and failures: [] (3.0.5
    front-door run).  The drain now raises the typed DeferredHealthError."""
    from woof.core.health_ledger import DeferredHealthError
    model, exp, _ = _checkpoint(monkeypatch, tmp_path)
    recovery = NestedHealthRecovery(model=model, experiment=exp,
                                    output_directory=tmp_path)
    calls = []

    def execute(active):
        calls.append(active)
        if len(calls) == 1:
            model.root.clock.ticks = 3700
            model.root.clock.elapsed_seconds = 3700
            raise DeferredHealthError(
                "microphysics RAINNC contains a non-finite value",
                site="microphysics RAINNC")
        return "replayed"

    assert recovery.run(execute) == "replayed"
    receipt = json.loads(recovery.receipt_path.read_text())
    assert receipt["status"] == "RECOVERED"
    assert len(receipt["attempts"]) == 1
    assert receipt["failures"][0]["error_type"] == "DeferredHealthError"
    assert receipt["failures"][0]["phase"] == "microphysics RAINNC"


def test_the_deferred_drain_types_a_site_s_nonfinite_refusal():
    """A site whose description raises a plain FloatingPointError reaches
    the caller as DeferredHealthError with the same text."""
    import numpy as np
    from woof.core.health_ledger import DeferredHealthError, HealthLedger

    def describe(_flags):
        raise FloatingPointError("the GFS PBL returned non-finite u")

    ledger = HealthLedger.__new__(HealthLedger)
    ledger._index = {"gfs_pbl": 0}
    with pytest.raises(DeferredHealthError) as observed:
        ledger._raise_flags(np.array([1], dtype=np.uint32), {"gfs_pbl": describe})
    assert isinstance(observed.value, FloatingPointError)
    assert str(observed.value) == "the GFS PBL returned non-finite u"
    assert observed.value.phase == "gfs_pbl"


def _policy(run):
    return tuple(getattr(run, name) for name in CLOCK_POLICY_FIELDS)


def test_the_raise_returns_to_the_declared_clock_in_equal_parts():
    declared = _cfg(use_adaptive_time_step=True, max_time_step=20, min_time_step=5,
                    target_cfl=1.2, target_hcfl=.8)
    reduced, _ = reduced_clock_policy(declared, failed_dt=Fraction(8), checkpoint_dt=Fraction(8))
    run, caps = reduced, []
    for step in range(1, RAISE_STEPS + 1):
        run, change = raised_clock_policy(run, reduced=reduced, declared=declared, step=step)
        caps.append((change["maximum_step_s"][1], change["minimum_step_s"][1], round(run.target_cfl, 6)))
    assert caps == [(8., 4.25, .75), (12., 4.5, .9), (16., 4.75, 1.05), (20., 5., 1.2)]
    assert _policy(run) == _policy(declared)


def test_the_raise_ends_on_an_unset_cap_as_it_was_configured():
    declared = _cfg(use_adaptive_time_step=True, max_time_step=-1, min_time_step=-1)
    reduced, _ = reduced_clock_policy(declared, failed_dt=Fraction(2), checkpoint_dt=Fraction(2))
    assert reduced.max_time_step != -1
    run, _ = raised_clock_policy(reduced, reduced=reduced, declared=declared, step=RAISE_STEPS)
    assert run.max_time_step == -1 and _policy(run) == _policy(declared)


def _step_to(model, recovery, seconds, every=300):
    """The executor's progress call after each root step, up to ``seconds``."""
    callback = recovery.watching(None)
    while model.root.clock.elapsed_seconds < seconds:
        model.root.clock.elapsed_seconds += every
        model.root.clock.ticks += every
        callback(model_elapsed_seconds=model.root.clock.elapsed_seconds)


@requires_cupy
def test_a_recovered_run_returns_to_its_clock_and_the_receipt_says_when(monkeypatch, tmp_path):
    model, exp, _ = _checkpoint(monkeypatch, tmp_path)
    recovery = NestedHealthRecovery(model=model, experiment=exp, output_directory=tmp_path)
    calls, held = [], []

    def execute(active):
        calls.append(active)
        if len(calls) == 1:
            _step_to(model, recovery, 3900)
            assert recovery.receipt["attempts"] == []
            raise _health_error()
        _step_to(model, recovery, 3900 + RAISE_AFTER_S - 300)
        held.append(_policy(model.node(2).cfg.run))
        _step_to(model, recovery, 9000)
        return "done"

    assert recovery.run(execute) == "done"
    receipt = json.loads(recovery.receipt_path.read_text())
    (attempt,) = receipt["attempts"]
    assert held == [_policy(calls[1].domains[1].run)] and held[0] != _policy(exp.domains[1].run)
    assert [row["model_seconds"] for row in attempt["clock_raises"]] == [
        3900 + RAISE_AFTER_S + part * RAISE_INTERVAL_S for part in range(RAISE_STEPS)]
    assert attempt["clock_raises"][-1]["clock_policy_changes"]["d02"]["maximum_step_s"][1] == 20.
    for dc in recovery.experiment.domains:
        declared = next(d for d in exp.domains if d.grid_id == dc.grid_id)
        assert _policy(dc.run) == _policy(declared.run) == _policy(model.node(dc.grid_id).cfg.run)
    assert model._declared_experiment is recovery.experiment
    assert receipt["status"] == "RECOVERED"


@requires_cupy
def test_a_failure_after_a_raise_keeps_the_shorter_clock_and_costs_no_retry(monkeypatch, tmp_path):
    model, exp, _ = _checkpoint(monkeypatch, tmp_path)
    recovery = NestedHealthRecovery(model=model, experiment=exp, output_directory=tmp_path)
    caps = []

    def execute(active):
        caps.append(active.domains[0].run.max_time_step / (active.domains[0].run.max_time_step_den or 1))
        if len(caps) == 1:
            _step_to(model, recovery, 3900)
        elif len(caps) == 2:
            _step_to(model, recovery, 3900 + RAISE_AFTER_S + RAISE_INTERVAL_S)
            assert recovery._raised == 2
            for node in model.walk_parent_first():
                node.clock.step_ticks = 9  # the raised step, past the 5 s the shorter clock allowed
        else:
            _step_to(model, recovery, 12000)
            assert "clock_raises" not in recovery.receipt["attempts"][-1]
        raise _health_error()

    with pytest.raises(HealthCheckError):
        recovery.run(execute)
    # 20 s declared, 5 s after the first failure, 5 s again after the one on the raised step, then
    # the second ordinary retry: the run gets the two it always had.
    assert caps == [20, 5, 5, 2.5]
    receipt = json.loads(recovery.receipt_path.read_text())
    assert [bool(a.get("after_clock_raise")) for a in receipt["attempts"]] == [False, True, False]
    assert receipt["status"] == "EXHAUSTED" and len(receipt["failures"]) == 4
