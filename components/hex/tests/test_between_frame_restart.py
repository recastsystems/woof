"""Checkpoint clocks and windows on the public forecast routes."""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import uh_layers
from woof.hex.drivers import run_cuda_v841_forecast as column
from woof.hex.mpasphys.checkpoint_v842 import resolve_route


def test_column_seal_does_not_add_or_reset_history(tmp_path, monkeypatch):
    monkeypatch.setattr(column, "DT_SECONDS", 60)
    schedule = column.build_schedule(hours=4, history_every_minutes=120, start_text="2026-11-18_06:00:00")
    options = SimpleNamespace(checkpoint_hours=(1, 2), da_analysis=None)
    assert column.cycling_options(options, schedule, tmp_path)["checkpoint_steps"] == {60, 120}
    assert schedule["capture_steps"] == [0, 120, 240]
    assert column.checkpoint_time(schedule, 60) == "2026-11-18_07:00:00"
    for hour in (-1, 0.001, 5):
        options.checkpoint_hours = (hour,)
        with pytest.raises(ValueError):
            column.cycling_options(options, schedule, tmp_path)


def test_native_between_frames():
    options = SimpleNamespace(checkpoint_hours="1,2", history_every_minutes=120)
    route, _ = resolve_route(options, "&nhyd_model\nconfig_start_time='2026-11-18_06:00:00'\n/\n")
    assert route.resolve_schedule(14400, 60, []) == 14400
    assert route.checkpoint_due(60, 60)
    assert route.checkpoint_due(120, 60)
    route.offset_seconds = 3600
    route.begin("2026-11-18_07:00:00")
    assert route.checkpoint_due(60, 60)


def test_layers_carry_all_bands_without_draining_them():
    layers = SimpleNamespace(acc=np.arange(12, dtype=np.float32).reshape(4, 3),
                             cp=SimpleNamespace(asnumpy=np.copy, asarray=np.asarray), error=None)
    expected = layers.acc.copy()
    saved = uh_layers.checkpoint_words(layers)
    np.testing.assert_array_equal(layers.acc, expected)
    layers.acc.fill(0)
    uh_layers.restore_words(layers, saved)
    np.testing.assert_array_equal(layers.acc, expected)
    with pytest.raises(ValueError):
        uh_layers.restore_words(layers, {k: v[:-1] for k, v in saved.items()})
    # A seal of several ranks or rate classes has the native dummy cell behind the mesh's; a rank takes its own cells.
    layers.acc.fill(0)
    uh_layers.restore_words(layers, {k: np.append(v, np.float32(0)) for k, v in saved.items()})
    np.testing.assert_array_equal(layers.acc, expected)
    layers.n = 2
    layers.acc.fill(-1)
    uh_layers.restore_words(layers, {k: v[:2] for k, v in saved.items()})
    np.testing.assert_array_equal(layers.acc, np.column_stack([expected[:, :2], np.full(4, -1)]))


def test_native_continuation_keeps_layer_and_convective_words_separate():
    from woof.hex.mpasphys.resident_output_diagnostics_v842 import ResidentOutputDiagnostics
    diagnostics = object.__new__(ResidentOutputDiagnostics)
    diagnostics.cp = SimpleNamespace(asnumpy=np.copy, asarray=np.asarray)
    diagnostics.buffers = {("diag", "rain"): np.array([1., 2.], np.float32)}
    diagnostics.convective_maxima = ("rain",)
    expected = np.arange(8, dtype=np.float32).reshape(4, 2)
    diagnostics.uh_layers = SimpleNamespace(cp=diagnostics.cp, acc=expected.copy(), error=None)
    state = diagnostics.accumulator_state()
    diagnostics.uh_layers.acc.fill(0)
    diagnostics.resume_accumulators(state)
    np.testing.assert_array_equal(diagnostics.uh_layers.acc, expected)
    assert list(diagnostics._resume) == ["rain"]


@pytest.mark.parametrize("dt", [360, 90, 18])
def test_hourly_continuation_clock(dt, monkeypatch, tmp_path):
    """Every interior hourly cut, including all day boundaries and on-frame seals."""
    from datetime import datetime, timedelta

    from woof.hex.streams_v842 import Stream, StreamAlarms

    start = datetime(2026, 11, 18, 6)
    finish = start + timedelta(hours=48)
    hours = range(1, 48)
    per_hour = 3600 // dt
    cadence = 12
    frames = range(0, 49, cadence)
    monkeypatch.setattr(column, "DT_SECONDS", dt)
    clock = column.build_schedule(hours=48, history_every_minutes=cadence * 60,
                                  start_text=start.strftime("%Y-%m-%d_%H:%M:%S"))
    seals = column.cycling_options(SimpleNamespace(checkpoint_hours=hours, da_analysis=None),
                                   clock, tmp_path)
    assert seals["checkpoint_steps"] == {h * per_hour for h in hours}
    assert clock["capture_steps"] == [h * per_hour for h in frames]
    stream_options = dict(type="output", output_interval="12:00:00")
    streams = {name: Stream(name, stream_options, ()) for name in ("output", "diagnostics")}
    options = SimpleNamespace(checkpoint_hours=",".join(map(str, hours)),
                              history_every_minutes=cadence * 60)
    route, _ = resolve_route(options, "&nhyd_model\nconfig_start_time='2026-11-18_06:00:00'\n/\n")
    assert route.resolve_schedule(48 * 3600, dt, []) == 48 * 3600
    route.cli_restart = True
    for hour in hours:
        instant = start + timedelta(hours=hour)
        text = instant.strftime("%Y-%m-%d_%H:%M:%S")
        assert column.checkpoint_time(clock, hour * per_hour) == text
        route.offset_seconds = 3600 * hour
        route.begin(text)
        assert route.resolve_schedule(48 * 3600, dt, []) == 3600 * (48 - hour)
        assert not route.checkpoint_due(1, dt)
        assert route.checkpoint_due(per_hour, dt) == (hour < 47)
        alarms = StreamAlarms(streams, instant, start, finish, do_restart=True)
        for name in streams:
            assert not alarms.due(name, instant)
            for h in frames:
                if h > hour:
                    frame = start + timedelta(hours=h)
                    assert not alarms.due(name, frame - timedelta(seconds=dt))
                    assert alarms.due(name, frame)
                    alarms.reset(name, frame)
