"""The climate extremes (output_diagnostics) and the RASM means begin and end on their interval marks.

WRF finds the marks in step numbers, NINT(seconds/dt) against NINT(interval/dt).
With a step that varies NINT(2x) is not 2 NINT(x): the closing step of the
second hour is missed and T2MEAN is left as a sum of a few hundred values.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def fast(monkeypatch):
    from woof import numerics, wrf_exact

    if wrf_exact.ENABLED:
        pytest.skip("GPUWM_WRF_EXACT=1 keeps WRF's step counts")
    monkeypatch.setattr(numerics, "_mode", "fast")


def varying(seconds, mark):
    """Steps of 17 to 23 s that land on every mark, the last two before it shared, as the adaptive clock takes them."""
    out, at, k = [], 0.0, 0
    while at < seconds - 1e-6:
        dt, left = 20.0 + 3.0 * np.sin(k / 37.0), mark - at % mark
        dt = left if dt >= left - 1e-6 else left / 2 if 2 * dt > left else dt
        out.append((at, dt))
        at, k = at + dt, k + 1
        if abs(at / mark - round(at / mark)) * mark < 1e-6:
            at = round(at / mark) * mark
    return out


def fixed(seconds, dt):
    return [(n * dt, dt) for n in range(int(seconds / dt + .5))]


@pytest.mark.parametrize("dt", [6.0, 7.0, 20.0, 54.0, 100.0 / 3.0, 20.0 / 9.0, None])
def test_each_interval_begins_once_and_ends_on_the_step_before(dt, fast):
    from woof.core.output_diagnostics import interval_marks

    steps = fixed(5 * 86400, dt) if dt else varying(5 * 86400, 3600.0)
    for minutes in (60, 1440):
        begin, end = [], []
        for n, (at, step) in enumerate(steps):
            marks = interval_marks(SimpleNamespace(dt=float(np.float32(step)), use_adaptive_time_step=dt is None), at, minutes)
            if marks & 1:
                begin.append(n)
            if marks & 2:
                end.append(n)
        count = 5 * 1440 // minutes
        assert [n + 1 for n in end][:count - 1] == begin[1:count], minutes
        for k, n in enumerate(begin[:count]):
            late = steps[n][0] - k * minutes * 60.0
            assert -1e-3 <= late < steps[n][1], (minutes, k, late)


def test_strict_numerics_keeps_the_native_step_count(monkeypatch):
    from woof import numerics
    from woof.core.output_diagnostics import interval_marks

    monkeypatch.setattr(numerics, "_mode", "strict")
    assert interval_marks(SimpleNamespace(dt=20.0, use_adaptive_time_step=False), 0.0, 60) == -1


@pytest.mark.parametrize("dt", [20.0, 100.0 / 3.0, 20.0 / 3.0, 7.0])
def test_a_month_closes_once(dt, fast):
    from woof.core import rasm

    cfg = SimpleNamespace(dt=float(np.float32(dt)), use_adaptive_time_step=False)
    start = datetime(2027, 1, 31, 23, 0)
    flags = [rasm._months(cfg, start + timedelta(seconds=n * dt)) for n in range(int(7200 / dt))]
    begin, end = [n for n, f in enumerate(flags) if f[0]], [n for n, f in enumerate(flags) if f[1]]
    assert begin == [int(np.ceil(3600 / dt - 1e-6))] and end == [begin[0] - 1]


def state_for(slots, fields, integers=()):
    import cupy as cp

    store = {name: cp.zeros((2, 3), cp.int32 if name in integers else cp.float32) for name in slots}
    physics = SimpleNamespace(fields=fields, cu_raincv=cp.zeros((2, 3), cp.float32), microphysics=None)
    return SimpleNamespace(existing_scratch=store.__getitem__, physics=physics, elapsed_seconds=0.0), store


@pytest.mark.gpu
@pytest.mark.parametrize("form,steps", [("stock", "varying"), ("stock", 20.0), ("other", "varying"), ("other", 20.0 / 9.0)])
def test_hourly_mean_and_extremes_of_two_metre_temperature(form, steps, fast):
    cp = pytest.importorskip("cupy")
    from woof.core import climate_diagnostics, clwrf

    if form == "stock":
        slots, integers = (*clwrf.PERSISTENT, "clwrf_zero"), ("clwrf_nsteps",)
        base = dict(output_diagnostics=1, auxhist3_interval=60, diag_int=15, wind_int=5)
        mean, low, high = "clwrf_t2mean", "clwrf_t2min", "clwrf_t2max"
        if mean not in clwrf.HISTORY:
            mean, low, high = (next(s for s, row in clwrf.HISTORY.items() if row[0] == n) for n in ("T2MEAN", "T2MIN", "T2MAX"))
    else:
        slots, integers = (*climate_diagnostics.PERSISTENT, "cl_zero"), ()
        base = dict(output_diagnostics=1, auxhist3_interval=0, diag_int=60, wind_int=60)
        mean, low, high = "t2mean", "t2min", "t2max"
    fields = {name: cp.ones((2, 3), cp.float32) for name in ("t2", "q2", "tsk", "swdown", "swddni", "u10", "v10")}
    state, store = state_for(slots, fields, integers)
    schedule = varying(6 * 3600.0, 3600.0) if steps == "varying" else fixed(6 * 3600.0, steps)
    values, bad = [], []
    for at, dt in schedule:
        hour = int((at + .01 * dt) // 3600)
        value = np.float32(288.0 + hour + (at % 3600.0) / 3600.0)
        fields["t2"].fill(value)
        state.elapsed_seconds = at
        cfg = SimpleNamespace(nx=3, ny=2, mp_physics=0, dt=float(np.float32(dt)),
                              use_adaptive_time_step=steps == "varying", **base)
        climate_diagnostics.update(state, cfg)
        values.append(float(value))
        if abs((at + dt) / 3600.0 - round((at + dt) / 3600.0)) < 1e-6:
            got = [float(store[name][0, 0]) for name in (mean, low, high)]
            right = [float(np.mean(values)), min(values), max(values)]
            print(f"{form}, steps {steps}, hour {hour + 1}: mean/min/max {got[0]:.2f} {got[1]:.2f} {got[2]:.2f} K, "
                  f"right {right[0]:.2f} {right[1]:.2f} {right[2]:.2f} K")
            if not np.allclose(got, right, atol=0.05, rtol=0):
                bad.append((hour + 1, got, right))
            values = []
    assert not bad, bad


@pytest.mark.gpu
@pytest.mark.parametrize("steps", ["varying", 20.0, 100.0 / 3.0])
def test_the_rasm_hourly_and_three_hour_means(steps, fast):
    """``mean_diag`` with an hourly mean and ``diurnal_diag``: 2 m temperature, on the card."""
    cp = pytest.importorskip("cupy")
    from woof.core import rasm

    base = dict(nx=3, ny=2, mean_diag=1, mean_freq=3, mean_interval=1, diurnal_diag=1, use_adaptive_time_step=steps == "varying")
    scratch = {name: cp.zeros(shape, cp.int32 if name in rasm.COUNTERS else cp.float32)
               for name, shape in rasm.scratch_shapes(SimpleNamespace(**base)).items()}
    fields = {name: cp.ones((2, 3), cp.float32) for name in rasm.SURFACE}
    fields["psfc"].fill(1.0e5)
    column = lambda value: cp.full((2, 2, 3), value, cp.float32)
    state = SimpleNamespace(existing_scratch=scratch.__getitem__, elapsed_seconds=0.0, p=column(1.0e5), pb=column(9.0e4),
                            qv=column(0.01), thp=column(1.0), thb=column(290.0), ht=cp.zeros((2, 3), cp.float32), use_theta_m=0,
                            physics=SimpleNamespace(fields=fields, native_diagnostic_epoch=datetime(2027, 1, 31, 18, 0)))
    schedule = varying(9 * 3600.0, 3600.0) if steps == "varying" else fixed(9 * 3600.0, steps)
    hour_values, three_values, bad = [], [], []
    for at, dt in schedule:
        value = np.float32(288.0 + at / 3600.0)
        fields["t2"].fill(value)
        state.elapsed_seconds = at
        cfg = SimpleNamespace(dt=float(np.float32(dt)), **base)
        rasm.prepare(state, cfg)
        rasm.update(state, cfg)
        hour_values.append(float(value))
        three_values.append(float(value))
        hours = (at + dt) / 3600.0
        for every, values, name in ((1, hour_values, "rasm_t2_mean"), (3, three_values, "rasm_t2_dtmp")):
            if abs(hours / every - round(hours / every)) * every < 1e-6:
                got, right = float(scratch[name][0, 0]), float(np.mean(values))
                print(f"RASM {name}, steps {steps}, hour {hours:.0f}: {got:.2f} K, right {right:.2f} K")
                if abs(got - right) > 0.05:
                    bad.append((name, hours, got, right))
                values.clear()
    assert not bad, bad
