"""The hourly maxima and the hourly mean updraft are what their names say.

Two defects of a plain run (20 Dec 2026): the hourly maximum reflectivity was
the larger of two snapshots, because nothing computed reflectivity between
output times, and W_MEAN read 472 m/s where the strongest updraft was
25.5 m/s, because the sum was divided only on a fixed step count that a varying
step never meets.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import nwp_diagnostics as nwp
from woof.core.dycore import hourly_reflectivity_due

HOUR = 3600.0


def _steps(rng, hours=2):
    """(start, length) of varying steps that land on every hour, as the adaptive clock's do."""
    now, out = 0.0, []
    while now < hours * HOUR - 1e-6:
        left = HOUR - now % HOUR
        dt = float(min(rng.uniform(6.0, 24.0), left))
        now += dt
        out.append((now - dt, dt))
    return out


def test_the_weight_keeps_a_time_mean_on_varying_steps_and_restarts_each_hour():
    rng = np.random.default_rng(3)
    mean, total, span, resets = 0.0, 0.0, 0.0, 0
    for start, dt in _steps(rng):
        w = float(rng.normal(3.0, 2.0))
        weight = nwp.window_weight(start, dt, HOUR)
        if weight >= 1.0:
            mean = total = span = 0.0
            resets += 1
        mean += (w - mean) * weight
        total, span = total + w * dt, span + dt
        assert mean == pytest.approx(total / span, rel=1e-9)
    assert resets == 2


def test_the_step_end_restarts_the_window_on_each_hours_first_step(monkeypatch):
    """The step's end runs before the clock advances, so the model time it reads is the step's start.

    Read as the step's end, the restart fell on the hour's second step, and only when that step was no shorter than
    the first: in a 12-hour run half the hours kept the hours before them (1.7 times the storm area, then six times).
    """
    from woof.core import kernels, nwp_hail
    from woof.core.state import refresh_model_time
    from test_restart import _cfg, _shim_state
    from woof import numerics, wrf_exact
    # This is the engine's own window (fast numerics).  Strict numerics keeps WRF's: weight 0, the sum divided at
    # MOD(itimestep, idump) == 0 (module_diag_nwp.F:220, 360-363), which nwp_diagnostics.native_window selects.
    if wrf_exact.ENABLED:
        pytest.skip("GPUWM_WRF_EXACT=1 keeps WRF's window")
    monkeypatch.setattr(numerics, "_mode", "fast")
    calls = []
    monkeypatch.setattr(kernels, "get_kernel", lambda *name: lambda grid, block, args: calls.append(args))
    monkeypatch.setattr(nwp_hail, "update", lambda *a, **k: None)
    cfg = _cfg(nwp_diagnostics=1, output_interval_s=3600, use_adaptive_time_step=1)
    state = _shim_state(cfg, monkeypatch)
    state.physics = None
    starts, weights = [], []
    for count, (start, dt) in enumerate(_steps(np.random.default_rng(11), hours=4)):
        ticks = round(start * 1000)
        refresh_model_time(state, SimpleNamespace(ticks=ticks, step_ticks=round(dt * 1000), tick_den=1000,
                                                  step_count=count, spec=SimpleNamespace(start_ticks=0)))
        cfg = _cfg(nwp_diagnostics=1, output_interval_s=3600, use_adaptive_time_step=1, dt=dt)
        nwp.update(state, cfg)
        starts.append(start)
        weights.append(float(calls[-1][-1]))
    hours = [round(s / HOUR) for s, w in zip(starts, weights) if w >= 1.0]
    assert hours == [0, 1, 2, 3]
    assert all(abs(s % HOUR) < 0.01 or HOUR - s % HOUR < 0.01 for s, w in zip(starts, weights) if w >= 1.0)


def test_a_plain_run_computes_reflectivity_at_every_microphysics_call():
    from woof.domain_wizard import _SHARED_GRID_AND_DYNAMICS as wizard
    plain = SimpleNamespace(nwp_diagnostics=wizard["nwp_diagnostics"], gsd_diagnostics=0,
                            do_radar_ref=wizard.get("do_radar_ref", 0), mp_physics=8)
    from woof import numerics
    # Strict numerics keeps WRF's gate, do_radar_ref = 1 (module_mp_thompson.F:1450).
    assert hourly_reflectivity_due(plain) is (plain.do_radar_ref == 1 or not numerics.strict_promised())
    assert not hourly_reflectivity_due(SimpleNamespace(**{**vars(plain), "nwp_diagnostics": 0}))
    assert not hourly_reflectivity_due(SimpleNamespace(**{**vars(plain), "gsd_diagnostics": 1}))


@pytest.mark.gpu
def test_the_kernels_mean_updraft_never_passes_its_maximum():
    cp = pytest.importorskip("cupy")
    from woof.core.kernels import get_kernel
    nz, ny, nx, rng = 40, 3, 50, np.random.default_rng(5)
    n = ny * nx
    column = (nz + 1, ny, nx)
    phb = cp.asarray(np.broadcast_to(np.linspace(0, 1.8e5, nz + 1, dtype="f4")[:, None, None], column).copy())
    znw = cp.asarray(np.linspace(1, 0, nz + 1, dtype="f4"))
    inside = (np.linspace(1, 0, nz + 1, dtype="f4") >= .5) & (np.linspace(1, 0, nz + 1, dtype="f4") <= .8)
    below = cp.full((2, ny, nx), 0xFFFFFFFF, cp.uint32)
    zeros = cp.zeros(column, cp.float32)
    flat = cp.zeros((ny, nx), cp.float32)
    planes = [cp.zeros((ny, nx), cp.float32) for _ in range(9)]
    total, span, peak, refl_peak = np.zeros((ny, nx)), 0.0, np.zeros((ny, nx)), np.zeros((ny, nx))
    for step, (start, dt) in enumerate(_steps(rng), 1):
        w = rng.normal(4.0, 6.0, column).astype("f4")
        refl = rng.uniform(0, 60, (ny, nx)).astype("f4")
        weight = nwp.window_weight(start, dt, HOUR)
        if weight >= 1.0:
            total, span, peak, refl_peak = total * 0, 0.0, peak * 0, refl_peak * 0
        get_kernel("nwp_windows", "nwp_window_resident")(((n + 127) // 128,), (128,), (
            cp.asarray(w), below, znw, zeros, np.int32(0), zeros, zeros, phb, np.int32(1), flat, flat,
            cp.asarray(refl), *planes, np.int32(nz), np.int32(ny), np.int32(nx), np.float32(dt),
            np.float32(start / 60), np.int32(60), np.int32(step), np.int32(1), np.int32(24), np.float32(weight)))
        total, span = total + w[inside].mean(0) * dt, span + dt
        peak, refl_peak = np.maximum(peak, w.max(0)), np.maximum(refl_peak, refl)
    up, mean, refd = (planes[i].get() for i in (2, 4, 6))
    assert np.allclose(mean, total / span, atol=2e-3)
    assert (mean <= up).all() and np.allclose(up, peak) and np.allclose(refd, refl_peak)
