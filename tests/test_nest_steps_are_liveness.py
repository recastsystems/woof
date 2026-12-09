"""A nest's step lines keep a deep tree's integration alive.

The supervisor's heartbeat beats once per ROOT step.  Under a 9 km d01 one
root step of a 200 m d04 is 45 nest steps, over a minute, and a newborn
nest's first step builds its kernels: the stale-integration bound, taken
from root steps measured while the nest was unborn, stopped a healthy
two-card 1505 x 1135 x 118 forecast 120 s after the nest's birth.  The
worker writes one step-log line per domain step; while integrating, a
growing step log is a signal, and a worker that writes nothing is still
stopped by the same bound.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import woof.supervisor as supervisor
import test_supervisor as harness
from woof.progress_log import STEP_LOG_FILENAME
from woof.supervisor import SupervisorError, supervise_experiment


class _NestStepProcess(harness._ScriptedProcess):
    """A scripted worker that may append nest step lines to its step log."""

    def poll(self):
        if self.returncode is None and self.script and "nest_lines" in self.script[0]:
            event = self.script[0]
            log = self.heartbeat_path.parent / STEP_LOG_FILENAME
            with log.open("a", encoding="utf-8") as stream:
                for _ in range(int(event["nest_lines"])):
                    stream.write('{"event": "step", "domain": 4}\n')
        return super().poll()


def _scripted(monkeypatch, tmp_path, scripts, **kwargs):
    monkeypatch.setattr(harness, "_ScriptedProcess", _NestStepProcess)
    return harness._install_scripted_supervisor(
        monkeypatch, tmp_path, scripts, **kwargs)


def test_the_step_log_name_is_the_progress_log_name():
    assert supervisor._STEP_LOG_FILENAME == STEP_LOG_FILENAME


def test_nest_steps_keep_a_long_root_step_alive(monkeypatch, tmp_path):
    """Root step 3 takes 305 s of nest steps; each 61 s poll sees new lines."""
    config, checkpoint, processes = _scripted(
        monkeypatch, tmp_path, [[
            {"status": "integrating", "step": 1},
            {"status": "integrating", "step": 2},
            {"nest_lines": 40}, {"nest_lines": 40}, {"nest_lines": 40},
            {"nest_lines": 40}, {"nest_lines": 40},
            {"status": "integrating", "step": 3},
            {"status": "complete", "step": 3, "exit": 0},
        ]], clock_step=61.0)

    result = supervise_experiment(
        config, tmp_path / "out", restart=checkpoint,
        max_restarts=0, poll_seconds=0.05)

    assert result.attempts == 1
    assert result.heartbeat.status == "complete"
    assert processes[0].terminated is False


def test_a_worker_that_writes_no_step_lines_is_still_stopped(
        monkeypatch, tmp_path):
    """CONTROL: the same silence with no step lines is a stall."""
    config, checkpoint, processes = _scripted(
        monkeypatch, tmp_path, [[
            {"status": "integrating", "step": 1},
            {"status": "integrating", "step": 2},
            {}, {}, {}, {}, {},
            {"status": "integrating", "step": 3},
        ]], clock_step=61.0)

    with pytest.raises(SupervisorError, match="integrating heartbeat became stale"):
        supervise_experiment(
            config, tmp_path / "out", restart=checkpoint,
            max_restarts=0, poll_seconds=0.05)
    assert processes[0].terminated


def test_step_lines_during_preparation_are_not_integration(
        monkeypatch, tmp_path):
    """Step-log growth before the first integrating record changes nothing:
    preparation keeps its own timeout."""
    config, checkpoint, processes = _scripted(
        monkeypatch, tmp_path, [[
            {"status": "preparing:load-config"},
            {"nest_lines": 1}, {"nest_lines": 1}, {"nest_lines": 1},
        ]], clock_step=61.0)

    with pytest.raises(SupervisorError, match="preparation timed out"):
        supervise_experiment(
            config, tmp_path / "out", restart=checkpoint,
            max_restarts=0, poll_seconds=0.05, prep_timeout_seconds=120.0)
    assert processes[0].terminated
