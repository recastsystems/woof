"""G6 host orchestration on the MPAS-physics route: moving publication cadence and the step record writer.

CPU tier; the whole-run evidence (storm-following and zoom step times, bitwise streams) is in the release row.
"""
import pytest
import json
from types import SimpleNamespace

import numpy as np

from woof.hex.cuda_physics_v841 import CudaMpasStageSourcesV842
from woof.hex.mpasphys.runtime_v842 import (ResidentNativeCoupling, StepRecordWriter,
                                           moving_columns_due, moving_publication_due,
                                           native_publication_required)


def route(**kw):
    values = dict(control=object(), frame_seconds=900.0, offset_seconds=0.0, shock=False)
    values.update(kw)
    return SimpleNamespace(**values)


def test_moving_route_downloads_pools_only_at_frames_and_ends():
    moving = route()
    dt, steps = 18.75, 192
    due = [s for s in range(steps + 1) if moving_publication_due(moving, step=s, steps=steps, dt=dt)]
    # 900 s frames at 18.75 s: every 48th step, plus the start and the last step.
    assert due == [0, 48, 96, 144, 192]
    assert not moving_publication_due(None, step=48, steps=steps, dt=dt)


def test_moving_frame_cadence_follows_a_resumed_carrier_offset():
    moving = route(offset_seconds=3600.0, frame_seconds=1800.0)
    due = [s for s in range(1, 200) if moving_publication_due(moving, step=s, steps=500, dt=18.75)]
    assert due == [96, 192]


def test_a_checkpoint_route_downloads_pools_at_every_checkpoint_step():
    """The checkpoint carrier seals the host pool views; a mid-run checkpoint step must download them, or a
    restart from it starts from stale pools (restart != straight)."""
    checkpoints = route(control=None, checkpoint_due=lambda step, dt: step * dt == 3600.0)
    due = [s for s in range(13) if moving_publication_due(checkpoints, step=s, steps=12, dt=600.0)]
    assert due == [0, 6, 12]


def test_moving_without_controller_needs_only_the_last_step_and_shock_needs_columns():
    quiet = route(control=None)
    assert [s for s in range(11) if moving_publication_due(quiet, step=s, steps=10, dt=60.0)] == [0, 10]
    shock = route(control=None, shock=True)
    assert all(moving_columns_due(shock, step=s, steps=10, dt=60.0) for s in range(11))
    assert not moving_publication_due(shock, step=5, steps=10, dt=60.0)


def test_publication_policy_no_longer_forces_every_moving_step():
    streams = []
    native = SimpleNamespace(alarm_ringing=lambda name: False)
    common = dict(steps=10, lazy=True)
    assert not native_publication_required(native, streams, step=5, moving=None, **common)
    assert native_publication_required(native, streams, step=5, moving=route(), **common)
    assert native_publication_required(native, streams, step=0, moving=None, **common)


def test_step_record_writer_keeps_call_log_bytes_and_order(tmp_path):
    clock = iter(range(0, 1000, 5))
    writer = StepRecordWriter(every_seconds=30.0, clock=lambda: next(clock))
    calls = tmp_path / 'physics-calls.jsonl'
    receipt_path = tmp_path / 'native-physics-receipt.json'
    expected = ''
    call_rows = []
    for step in range(1, 21):
        call_rows[:] = [dict(slot='pbl', step=step)]
        expected += json.dumps(dict(step=step, calls=call_rows)) + '\n'
        writer.append_calls(calls, step=step, calls=call_rows)
        writer.receipt(receipt_path, dict(steps_completed=step), force=step <= 1)
    call_rows.clear()
    writer.close()
    assert calls.read_text() == expected
    # Forced at step 1, then at most one serialisation per 30 s of the (fake) clock.
    assert 1 < writer.receipt_writes < 20
    assert json.loads(receipt_path.read_text())['steps_completed'] >= 14
    assert not (tmp_path / 'native-physics-receipt.json.partial').exists()


def test_step_record_writer_every_step_when_interval_is_zero(tmp_path):
    writer = StepRecordWriter(every_seconds=0.0)
    path = tmp_path / 'r.json'
    for step in range(5):
        assert writer.receipt(path, dict(step=step))
    writer.drain()
    assert json.loads(path.read_text()) == dict(step=4)
    writer.close()


def test_regional_sources_initialize_only_the_extra_column(monkeypatch):
    monkeypatch.setenv("GPUWM_FWD_SPEED", "0")
    monkeypatch.setenv("WOOF_HEX_INLINE_SCRUB", "1")
    physical = np.arange(12, dtype=np.float32).reshape(3, 4)
    scalars = np.stack([physical, -physical])
    state = SimpleNamespace(rho=np.empty((3, 5)), scalars=np.empty((2, 3, 5)))
    saved = SimpleNamespace(normal_velocity=np.empty((3, 5)))
    sources = CudaMpasStageSourcesV842(physical, physical, None, scalars)
    padded = ResidentNativeCoupling.pad_regional_sources(
        SimpleNamespace(cp=np), sources, state=state, saved=saved)
    assert padded.rho_theta is None
    for actual, expected in ((padded.rho, physical), (padded.rho_u, physical),
                             (padded.scalars, scalars)):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual[..., :-1], expected)
        assert (actual[..., -1] == 0).all()


@pytest.fixture(autouse=True)
def _speed_word_off(monkeypatch):
    """These tests state the law with WOOF_HEX_PUBLISH_LEAN off (it is on by default since 19 Nov; speed_words)."""
    monkeypatch.setenv("WOOF_HEX_PUBLISH_LEAN", "0")
