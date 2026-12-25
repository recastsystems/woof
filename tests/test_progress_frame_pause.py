"""The step log says how long each history frame paused the model.

THE BREAKAGE (3.0.19): docs/public/PROGRESS.md said WOOF-ArWen writes history "on a per-domain side thread and the model
is never stalled", while the stepping thread copies each frame on the card and waits for room in the writer's queue
before it steps on: the step after each output hour was the slowest of its hour, and nothing in progress.jsonl said
what the frame cost. The hand-over is now timed and published (``model_paused_seconds`` on ``output_written``,
``output_pause_seconds`` on the next ``step``), and the manual says what pauses and where to read it.
"""
from __future__ import annotations

import time
import types
from datetime import datetime, timedelta
from pathlib import Path

from woof.io.wrfout import PerDomainWrfoutWriters
from woof.progress_log import (FRAME_MARKER_DIRNAME, STEP_LOG_FILENAME, LandingFanout, StepLog,
                                read_step_log)

START = datetime(2026, 7, 28, 6)


def _log(tmp_path):
    return StepLog(start_time=START, run_seconds=7200.0, jsonl_path=tmp_path / STEP_LOG_FILENAME,
                   frame_marker_dir=tmp_path / FRAME_MARKER_DIRNAME)


def _records(tmp_path):
    return list(read_step_log(tmp_path / STEP_LOG_FILENAME))


def test_the_pause_is_on_the_frame_and_on_the_next_step(tmp_path):
    log = _log(tmp_path)
    log.domain_step(grid_id=1, step_count=1, model_seconds=3600.0, step_wall_seconds=0.01)
    hour = START + timedelta(hours=1)
    frame = tmp_path / "wrfout_d01_2026-07-28_07_00_00"
    frame.write_bytes(b"x")
    log.frame_submitted(domain=1, valid_time=hour)
    log.frame_paused(domain=1, valid_time=hour, seconds=0.206)
    log.output_committed(domain=1, valid_time=hour, path=frame)
    log.domain_step(grid_id=1, step_count=2, model_seconds=3612.0, step_wall_seconds=0.01)
    log.domain_step(grid_id=1, step_count=3, model_seconds=3624.0, step_wall_seconds=0.01)
    log.close(status="SUCCESS")
    rows = _records(tmp_path)
    written = [r for r in rows if r["event"] == "output_written"]
    steps = {r["step"]: r for r in rows if r["event"] == "step"}
    assert written[0]["model_paused_seconds"] == 0.206
    assert steps[2]["output_pause_seconds"] == 0.206
    assert "output_pause_seconds" not in steps[1] and "output_pause_seconds" not in steps[3]


def test_the_writer_set_reports_its_hand_over(monkeypatch):
    told = []
    writers = PerDomainWrfoutWriters.__new__(PerDomainWrfoutWriters)
    writers.start_time = START
    writers._writers = {}
    writers._frame_log = [[1, "wrfout_d01_2026-07-28_07_00_00", None]]

    def hand_over(node, ticks, *, refl_field=None, submitted=None):
        time.sleep(0.03)

    writers._submit = hand_over
    writers.attach_progress_callback(types.SimpleNamespace(
        frame_paused=lambda **event: told.append(event), output_committed=None, frame_submitted=None))
    node = types.SimpleNamespace(cfg=types.SimpleNamespace(grid_id=1),
                                 clock=types.SimpleNamespace(tick_den=1))
    writers.submit(node, 3600)
    assert len(told) == 1, told
    assert told[0]["domain"] == 1 and told[0]["valid_time"] == START + timedelta(hours=1)
    assert told[0]["seconds"] >= 0.03
    assert writers._frame_log[0][2] == told[0]["seconds"]


def test_the_landing_fan_out_carries_the_pause_to_the_step_log(tmp_path):
    log = _log(tmp_path)
    hour = START + timedelta(hours=1)
    LandingFanout(log.output_committed).frame_paused(domain=1, valid_time=hour, seconds=0.5)
    log.domain_step(grid_id=1, step_count=1, model_seconds=3612.0, step_wall_seconds=0.01)
    log.close(status="SUCCESS")
    steps = [r for r in _records(tmp_path) if r["event"] == "step"]
    assert steps[0]["output_pause_seconds"] == 0.5


def test_the_manual_no_longer_says_the_model_never_stalls():
    text = (Path(__file__).resolve().parents[1] / "docs" / "public" / "PROGRESS.md").read_text(encoding="utf-8")
    assert "never stalled" not in text
    assert "model_paused_seconds" in text and "output_pause_seconds" in text
