"""Surface and Pleim-Xiu soil nudging run under the adaptive time step.

The defect: a case written by ``woof domain`` steps adaptively, and surface
nudging (grid_sfdda, FASDAS too) or PX soil nudging stopped it with
SURFACE_FDDA_ADAPTIVE_CLOCK or PX_ANALYSIS_ADAPTIVE_CLOCK, because both counted
fixed model steps on the card.  The host now writes each step's own start and
length into their clocks, as it does for grid and spectral nudging.
"""
from __future__ import annotations

from dataclasses import replace
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.spectral_nudging import live_clock
from woof.spectral_nudging.config import NudgingConfig
from woof.spectral_nudging.surface_forecast import memory_shapes

SURFACE = Path(live_clock.__file__).with_name("surface_forecast.cu").read_text(encoding="utf-8")
card = pytest.mark.skipif(os.environ.get("WOOF_DOWNSCALE_GPU_TEST") != "1", reason="explicit GPU test opt-in")


def test_the_surface_kernels_read_the_step_from_the_clock_and_a_fixed_run_keeps_its_own():
    live = live_clock.kernel_source(SURFACE, live_clock.SURFACE_EDITS)
    assert "llround" not in live and "dt=clock[1]" in live and "clock[0]-clock[1]" in live
    assert "control[0]=clock[2]!=0.;" in live and "control[1]=clock[3]!=0.;" in live
    assert SURFACE.count("llround(now/dt)") == 1 and "clock[1]" not in SURFACE
    with pytest.raises(RuntimeError):
        live_clock.kernel_source(live, live_clock.SURFACE_EDITS)


def test_a_step_a_rounding_short_of_an_analysis_time_starts_on_it():
    times = [0., 10800., 21600.]
    assert live_clock.on_record(10800. - 2.e-9, times) == 10800.
    assert live_clock.on_record(10790., times) == 10790.
    assert live_clock.on_record(10800., times) == 10800.


def test_the_price_holds_the_three_words_of_the_adaptive_clock():
    controls = NudgingConfig(enabled=True, mode="grid", convention="wrf", grid_sfdda=1,
                             sgfdda_interval_m=180, sgfdda_end_h=6, rinblw=250, guv_sfc=.0003, fgdt=.75,
                             guv=0., gt=0., gq=0.)
    run = SimpleNamespace(nz=3, ny=4, nx=5, use_adaptive_time_step=False)
    fixed = memory_shapes(run, controls, 7200.)["surface_fdda.clock_and_controls"]
    live = memory_shapes(replace_ns(run, use_adaptive_time_step=True), controls, 7200.)
    assert live["surface_fdda.clock_and_controls"] == (fixed[0] + 3,)


def replace_ns(ns, **changes):
    return SimpleNamespace(**{**vars(ns), **changes})


@card
@pytest.mark.parametrize("zero", [0, 1])
@pytest.mark.parametrize("fasdas", [False, True])
def test_even_adaptive_steps_give_the_fixed_runs_surface_tendencies_word_for_word(monkeypatch, tmp_path, zero, fasdas):
    import cupy as cp
    from tests.test_surface_fdda_gpu import fixture
    from woof.spectral_nudging.surface_forecast import HELD
    create, attach = fixture(monkeypatch, tmp_path, zero=zero, fasdas=fasdas)
    fixed_state = create(); fixed = attach(fixed_state)
    create_live, attach_live = fixture(monkeypatch, tmp_path, zero=zero, fasdas=fasdas, adaptive=True)
    live_state = create_live(); live = attach_live(live_state)
    assert live.live and not fixed.live
    for n in range(9):
        live_state.elapsed_seconds = n * 15.
        a = fixed.fold(None); b = live.fold(None, SimpleNamespace(dt=15.))
        cp.cuda.get_current_stream().synchronize()
        for name in ("ru", "rv", "rtheta", "rqv"):
            np.testing.assert_array_equal(getattr(a, name).view(cp.uint32).get(), getattr(b, name).view(cp.uint32).get())
        for name in HELD:
            np.testing.assert_array_equal(getattr(fixed_state, name).view(cp.uint32).get(),
                                          getattr(live_state, name).view(cp.uint32).get())
        assert fixed.clock.get()[0] == live.clock.get()[0] == (n + 1) * 15.


@card
def test_uneven_adaptive_steps_take_their_own_time_and_refresh_once_a_period(monkeypatch, tmp_path):
    import cupy as cp
    from tests.test_surface_fdda_gpu import fixture
    create, attach = fixture(monkeypatch, tmp_path, upper=True, adaptive=True)
    state = create(); owner = attach(state)
    elapsed, last = 0., None
    for dt in (14., 17., 19., 10., 13., 22., 24., 1., 24., 24., 12., 9.):
        state.elapsed_seconds = elapsed
        due, _ = live_clock.schedule(elapsed, dt, .75, last); last = dt
        rates = owner.fold(None, SimpleNamespace(dt=dt))
        cp.cuda.get_current_stream().synchronize()
        assert owner.clock.get()[:3].tolist() == [elapsed + dt, dt, float(due)]
        assert bool(owner.control.get()[0]) == due
        minutes = np.float32(elapsed / 60.)
        expected = (minutes - np.float32(math.floor(minutes / 180.) * 180.)) / np.float32(180.)
        assert owner.fields["time_factors"].get()[0] == pytest.approx(float(expected), abs=1.e-7)
        assert np.isfinite(rates.rtheta.get()).all() and np.any(rates.rtheta.get() != 0.)
        elapsed += dt


@requires_gpu
@pytest.mark.gpu
def test_soil_nudging_reads_each_adaptive_steps_own_start_and_crosses_its_records(monkeypatch, tmp_path):
    import cupy as cp
    from woof.core.dycore import step
    from tests.test_pxlsm_runtime import attach_px_analysis, build_px
    fixed_state, cfg, fixed_px = build_px(); cfg = replace(cfg, pxlsm_soil_nudge=1, sgfdda_interval_m=1)
    fixed = attach_px_analysis(fixed_state, cfg, monkeypatch, tmp_path)
    live_state, _, live_px = build_px()
    live = attach_px_analysis(live_state, replace(cfg, use_adaptive_time_step=True), monkeypatch, tmp_path)
    assert live.live and not fixed.live
    # Even steps: the fixed run's soil, word for word.
    for _ in range(4):
        step(fixed_state, cfg); step(live_state, cfg)
    for name in ("t2_ndg_old", "t2obs", "tsk", "smois", "tslb"):
        assert cp.array_equal(fixed_px.fields[name].view(cp.uint32), live_px.fields[name].view(cp.uint32)).item(), name
    for name in ("u", "v", "thp", "qv"):
        assert cp.array_equal(getattr(fixed_state, name), getattr(live_state, name)).item(), name
    # Uneven steps: each reads its own start and the record pair that holds it.
    for dt in (10., 14., 9., 13., 11., 12., 10., 14., 9., 13., 11.):
        start = float(live_state.elapsed_seconds)
        step(live_state, replace(cfg, dt=dt))
        assert live.current.get()[0] == start and live.clock.get()[0] == start + dt
        slot = int(start // 60.)
        assert cp.all(live_px.fields["t2_ndg_old"] == 301. + slot).item(), (start, slot)
    assert live_state.elapsed_seconds > 120.
    assert cp.isfinite(live_px.fields["t2obs"]).all().item()
