"""A nest's step lines keep a deep tree's integration alive.

The supervisor's heartbeat beats once per ROOT step.  Under a 9 km d01 one
root step of a 200 m d04 is 45 nest steps, over a minute, and a newborn
nest's first step builds its kernels: the stale-integration bound, taken
from root steps measured while the nest was unborn, stopped a healthy
two-card 1505 x 1135 x 118 forecast 120 s after the nest's birth.  The
worker writes one step-log line per domain step; while integrating, a
growing step log is a signal, and a worker that writes nothing is still
stopped by the same bound.

The bound these tests run against is the supervisor's own: no hang bound
until ``HANG_MIN_TIMED_STEPS`` root steps are timed (that time is
preparation), then ``max(HANG_P99_FACTOR x p99, HANG_FLOOR_SECONDS)`` of
silence (671fc803ab).  Each scripted worker therefore times that many steps
before it goes quiet, and stays quiet past the floor; written against the
old ``max(3 x p99, 120 s)`` with one timed step, the control had no bound at
all and the supervisor polled it for ever.  A scripted worker that is still
polled after its script is spent, or after ``_WALL_LIMIT_SECONDS`` of real
time, fails the test rather than holding a worker.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import pytest

import woof.supervisor as supervisor
import test_supervisor as harness
from woof.progress_log import STEP_LOG_FILENAME
from woof.supervisor import SupervisorError, supervise_experiment


#: Polls a scripted worker answers after its script is spent before the test
#: fails: the supervisor never stopped it, and would poll it for ever.
_SPENT_POLL_LIMIT = 1000
#: Real seconds one test may spend inside the supervisor's loop.
_WALL_LIMIT_SECONDS = 120.0

#: Root steps a worker times before it may be stopped as hung, and the
#: silence after which it is (p99 is 1 s under this harness, so the floor
#: decides).
_TIMED_STEPS = supervisor.HANG_MIN_TIMED_STEPS
_HANG_SECONDS = supervisor.HANG_FLOOR_SECONDS
_POLL_SECONDS = 61.0
#: Silent polls that carry the silence past the hang bound.
_SILENT_POLLS = math.ceil(_HANG_SECONDS / _POLL_SECONDS) + 1


def _timed_steps(first: int = 1) -> list[dict]:
    """Enough integrating records that the hang bound is in force."""
    return [{"status": "integrating", "step": step}
            for step in range(first, first + _TIMED_STEPS + 1)]


class _NestStepProcess(harness._ScriptedProcess):
    """A scripted worker that may append nest step lines to its step log."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._spent_polls = 0
        self._started = time.perf_counter()

    def poll(self):
        if self.returncode is None:
            if time.perf_counter() - self._started > _WALL_LIMIT_SECONDS:
                pytest.fail(
                    f"the supervisor was still polling a scripted worker after "
                    f"{_WALL_LIMIT_SECONDS:.0f} s of real time", pytrace=False)
            if not self.script:
                self._spent_polls += 1
                if self._spent_polls > _SPENT_POLL_LIMIT:
                    pytest.fail(
                        f"the supervisor never stopped a worker whose script "
                        f"was spent ({_SPENT_POLL_LIMIT} further polls); it "
                        f"would have polled it for ever", pytrace=False)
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
    """One root step outlasts the hang bound in nest steps; each 61 s poll
    sees new lines."""
    last = _TIMED_STEPS + 1
    config, checkpoint, processes = _scripted(
        monkeypatch, tmp_path, [
            _timed_steps()
            + [{"nest_lines": 40}] * _SILENT_POLLS
            + [{"status": "integrating", "step": last + 1},
               {"status": "complete", "step": last + 1, "exit": 0}],
        ], clock_step=_POLL_SECONDS)
    assert _SILENT_POLLS * _POLL_SECONDS > _HANG_SECONDS

    result = supervise_experiment(
        config, tmp_path / "out", restart=checkpoint,
        max_restarts=0, poll_seconds=0.05)

    assert result.attempts == 1
    assert result.heartbeat.status == "complete"
    assert processes[0].terminated is False


def test_a_worker_that_writes_no_step_lines_is_still_stopped(
        monkeypatch, tmp_path):
    """CONTROL: the same silence with no step lines is a stall."""
    last = _TIMED_STEPS + 1
    config, checkpoint, processes = _scripted(
        monkeypatch, tmp_path, [
            _timed_steps()
            + [{}] * _SILENT_POLLS
            + [{"status": "integrating", "step": last + 1}],
        ], clock_step=_POLL_SECONDS)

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
