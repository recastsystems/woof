"""An interruption request survives a failed write and is consumed once."""
from dataclasses import replace

import pytest

from woof.core.restart_request import RESTART_REQUEST_ENV, RestartRequest


@pytest.mark.parametrize("periodic", [False, True])
def test_request_runs_at_synchronized_boundary_without_duplicate_periodic_write(
        tmp_path, monkeypatch, periodic):
    from test_model import _model
    from woof.core.clock import build_schedule, resolve_clock
    from woof.core.model import PERIOD_BEGIN, execute_experiment

    exp, model = _model()
    if periodic:
        exp = replace(exp, restart_interval_s=6.0)
        model.schedule = build_schedule(exp, resolve_clock(exp))
        clocks = model.schedule.clock.clocks()
        for node in model.walk_parent_first():
            node.clock = clocks[node.cfg.grid_id]
    path = tmp_path / "restart.request"
    path.write_text("interruption")
    monkeypatch.setenv(RESTART_REQUEST_ENV, str(path))
    monkeypatch.setattr("woof.core.dycore.step", lambda *a, **k: None)
    monkeypatch.setattr("woof.core.model._ask_the_checkpoints_question", lambda n: None)
    writes = []

    def write(tree, ticks):
        assert tree._runtime_status.schedule_cursor == PERIOD_BEGIN
        assert tree._runtime_status.pending_feedback == 0
        assert {node.clock.ticks for node in tree.walk_parent_first()} == {ticks}
        writes.append(ticks)

    execute_experiment(model, restart_handler=write, validate_state=False,
                       pool_trim_per_period=False)
    assert writes == (list(range(6, 61, 6)) if periodic else [6])
    assert not path.exists()


def test_requested_restart_event_retains_measured_duration(tmp_path):
    from test_progress_log import START, make_log
    from woof.progress_log import STEP_LOG_FILENAME, read_step_log

    checkpoint = tmp_path / "checkpoint.npz"
    checkpoint.write_bytes(b"restart")
    log, _ = make_log(tmp_path)
    log.restart_written(domain=1, valid_time=START, path=checkpoint,
                        wall_seconds=1.23456789)
    log.close(status="SUCCESS")
    record = next(r for r in read_step_log(tmp_path / STEP_LOG_FILENAME)
                  if r["event"] == "restart_written")
    assert record["wall_seconds"] == 1.234568
    assert record["size_bytes"] == 7


def test_pending_request_is_acknowledged_only_after_success(tmp_path, monkeypatch):
    path = tmp_path / "restart.request"
    monkeypatch.setenv(RESTART_REQUEST_ENV, str(path))
    request = RestartRequest()
    assert not request.pending()
    path.write_text("spot interruption")
    assert request.pending()
    # A writer exception never calls acknowledge, so a new boundary can
    # retry and the worker cannot mistake the request for a durable file.
    assert RestartRequest().pending()
    request.acknowledge()
    assert not path.exists()
    assert not request.pending()


def _adaptive_run(monkeypatch, steps, *, start=0, on_restart=None):
    """execute_experiment on the two-domain tree with the root steps the adaptive clock chose; the root's instants."""
    from test_model import _model
    from woof.core.model import execute_experiment

    _, model = _model()
    for node in model.walk_parent_first():
        node.cfg = replace(node.cfg, run=replace(node.cfg.run, use_adaptive_time_step=True))
        node.clock.ticks = start
        node._started = True
        if node.coupler is not None:
            node.coupler.force = lambda node: setattr(node.coupler, "valid", True)    # not on the configured interval
    left, seen = iter(steps), []

    def controller(period, clocks):
        root = clocks[1]
        root.step_ticks = min(next(left, 6), root.run_ticks - root.ticks)
        clocks[2].step_ticks = root.step_ticks // 3

    controller.before_step = lambda grid_id: None
    monkeypatch.setattr("woof.core.adaptive_clock.AdaptiveClockDriver", lambda *a, **k: controller)
    monkeypatch.setattr("woof.core.dycore.step", lambda *a, **k: None)
    monkeypatch.setattr("woof.core.model._ask_the_checkpoints_question", lambda n: None)
    execute_experiment(model, restart_handler=on_restart, validate_state=False, pool_trim_per_period=False,
                       progress_callback=lambda **event: seen.append(event["model_elapsed_seconds"]))
    return seen[1:]


def test_a_request_between_configured_steps_of_an_adaptive_run_is_stored_and_resumed(monkeypatch, tmp_path):
    """THE BREAKAGE: "tree checkpoint tick 1364400 is not a PERIOD_BEGIN boundary" ended the forecast.

    The configured root step is 6 s and the adaptive clock took 9 s, then 12 s."""
    from woof.io.restart import require_tree_checkpoint_legal

    path = tmp_path / "restart.request"
    path.write_text("interruption")
    monkeypatch.setenv(RESTART_REQUEST_ENV, str(path))
    stored = []
    whole = _adaptive_run(monkeypatch, (9, 12, 3),
                          on_restart=lambda tree, ticks: stored.append(require_tree_checkpoint_legal(tree)[0]))
    assert stored == [9] and not path.exists() and whole[:3] == [9.0, 21.0, 24.0] and whole[-1] == 60.0
    assert _adaptive_run(monkeypatch, (12, 3), start=9) == whole[1:]


def test_a_checkpoint_inside_a_step_is_still_refused():
    from test_model import _model
    from woof.core.clock import on_period_boundary
    from woof.io.restart import RestartMismatchError, require_tree_checkpoint_legal

    _, model = _model()
    for node in model.walk_parent_first():
        node.cfg = replace(node.cfg, run=replace(node.cfg.run, use_adaptive_time_step=True))
    model._runtime_status.schedule_cursor = "PERIOD_BODY"
    with pytest.raises(RestartMismatchError, match="legal only at explicit PERIOD_BEGIN"):
        require_tree_checkpoint_legal(model)
    model._runtime_status.schedule_cursor = "PERIOD_BEGIN"
    model.nodes_by_grid_id[2].clock.ticks = 2
    with pytest.raises(RestartMismatchError, match="elapsed tick mismatch"):
        require_tree_checkpoint_legal(model)
    # A fixed step keeps its lattice.
    assert on_period_boundary(12, 6, adaptive=False) and not on_period_boundary(13, 6, adaptive=False)
