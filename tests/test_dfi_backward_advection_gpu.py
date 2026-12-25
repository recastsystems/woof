"""Card half of tests/test_dfi_backward_advection.py: the backward tier damps.

The breakage this prevents: integrated backward (dt < 0, the digital
filter's backward pass), the advection unit's forward-signed upwind
dissipation amplifies grid-scale noise at the rate it damps it forward; on
real 3 km starts the backward pass reached not-a-number within 240 s.  WRF
multiplies that dissipation by sign(1,time_step).  Here a 1-D periodic
column of the unit's own fifth-order flux_div_scalar kernel is integrated
backward with WRF's RK3: the forward tier grows a two-grid-length wave, the
backward tier damps it, and both carry a smooth wave the same way.  The
positive-definite moisture unit (moist_adv_dfi_opt = 1, pd_advection.cu
pd_fluxes and its renormalised apply) is integrated the same way on a
positive field.
"""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

TIER = (("GPUWM_ADV_TIME_REVERSED", 1),)


def _integrate(defines, *, dt, steps, nx=64, u0=10.0, dx=3000.0, amplitude=1.0e-3):
    from woof.core.kernels import get_kernel, get_kernel_int_defines

    kern = (get_kernel_int_defines("advection", "flux_div_scalar", defines)
            if defines else get_kernel("advection", "flux_div_scalar"))
    x = np.arange(nx)
    smooth = np.sin(2.0 * np.pi * x / nx)
    noise = amplitude * (-1.0) ** x
    q = cp.asarray((smooth + noise).reshape(1, 1, nx), dtype=cp.float32)
    ru = cp.full((1, 1, nx + 1), u0, dtype=cp.float32)
    rv = cp.zeros((1, 2, nx), dtype=cp.float32)
    rw = cp.zeros((2, 1, nx), dtype=cp.float32)
    tend = cp.zeros((1, 1, nx), dtype=cp.float32)
    tail = (cp.full(1, -1.0, dtype=cp.float32), cp.zeros(1, dtype=cp.float32),
            cp.zeros(1, dtype=cp.float32), cp.ones((1, nx), dtype=cp.float32),
            np.float32(1.0 / dx), np.float32(1.0 / dx), np.int32(1), np.int32(1),
            np.int32(nx), np.int32(0), np.int32(0), np.int32(0), np.int32(0), np.int32(3))
    grid = ((nx + 127) // 128, 1, 1)

    def rhs(field):
        tend[...] = 0
        kern(grid, (128, 1, 1), (field, ru, rv, rw, tend) + tail)
        return tend.copy()

    for _ in range(steps):           # WRF RK3: dt/3, dt/2, dt from the step's start
        q1 = q + (dt / 3.0) * rhs(q)
        q2 = q + (dt / 2.0) * rhs(q1)
        q = q + dt * rhs(q2)
    out = cp.asnumpy(q).ravel().astype(np.float64)
    two_grid = abs(np.mean(out * (-1.0) ** x)) / amplitude
    wave = np.abs(np.fft.rfft(out))[1] / (nx / 2)
    return two_grid, wave


def test_the_backward_tier_damps_the_two_grid_wave_the_forward_tier_grows():
    grown, wave_forward_tier = _integrate((), dt=-20.0, steps=60)
    damped, wave_backward_tier = _integrate(TIER, dt=-20.0, steps=60)
    assert grown > 4.0, grown          # the defect: forward-signed dissipation, dt < 0
    assert damped < 0.25, damped       # WRF's sign(1,time_step)
    assert abs(wave_forward_tier - wave_backward_tier) < 1.0e-3
    assert abs(wave_backward_tier - 1.0) < 1.0e-2


def test_the_backward_tier_backward_is_the_forward_unit_forward():
    """Mirror image: dt < 0 with the tier damps as dt > 0 does without it."""
    forward, _ = _integrate((), dt=20.0, steps=60)
    backward, _ = _integrate(TIER, dt=-20.0, steps=60)
    assert forward < 0.25 and abs(forward - backward) < 1.0e-3 * max(1.0, forward)


# The positive-definite transport (moist_adv_dfi_opt = 1): launch_pd_fluxes and
# launch_pd_renorm_apply, as the moist stage runs them, on a 1-D periodic column
# of a positive field.  Going backward the limiter does not act (its outflow is
# dt times the outgoing flux, negative for dt < 0, as in WRF's advect_scalar_pd),
# so the dissipation's sign alone decides whether a two-grid wave grows.

def _integrate_pd(*, dt, steps, backward, nx=64, u0=10.0, dx=3000.0, amplitude=1.0e-3):
    from types import SimpleNamespace

    from woof.core import advection, moist

    x = np.arange(nx)
    smooth = np.sin(2.0 * np.pi * x / nx)
    noise = amplitude * (-1.0) ** x
    q0 = cp.asarray((2.0 + smooth + noise).reshape(1, 1, nx), dtype=cp.float32)
    ru = cp.full((1, 1, nx + 1), u0, dtype=cp.float32)
    rv = cp.zeros((1, 2, nx), dtype=cp.float32)
    rw = cp.zeros((2, 1, nx), dtype=cp.float32)
    coord = SimpleNamespace(c1h=[1.0], c2h=[0.0], rdnw=[-1.0], fnm=[0.5, 0.5], fnp=[0.5, 0.5])
    bufs = (cp.zeros((1, 1, nx + 1), cp.float32), cp.zeros((1, 1, nx + 1), cp.float32),
            cp.zeros((1, 2, nx), cp.float32), cp.zeros((1, 2, nx), cp.float32),
            cp.zeros((2, 1, nx), cp.float32), cp.zeros((2, 1, nx), cp.float32))
    tend = cp.zeros((1, 1, nx), dtype=cp.float32)

    def stage(q, step):
        tend[...] = 0
        moist.launch_pd_fluxes(q, q0, ru, rv, rw, 1.0, coord, dx, dx, step, *bufs)
        moist.launch_pd_renorm_apply(q0, 1.0, *bufs, tend=tend, coord=coord, dx=dx, dy=dx, dt=step)
        return q0 + step * tend

    with advection.time_direction(-1.0 if backward else 1.0):
        for _ in range(steps):       # WRF RK3: dt/3, dt/2, dt from the step's start
            q1 = stage(q0, dt / 3.0)
            q2 = stage(q1, dt / 2.0)
            q0 = stage(q2, dt)
    out = cp.asnumpy(q0).ravel().astype(np.float64)
    two_grid = abs(np.mean(out * (-1.0) ** x)) / amplitude
    wave = np.abs(np.fft.rfft(out - 2.0))[1] / (nx / 2)
    return two_grid, wave


def test_the_pd_backward_tier_damps_the_two_grid_wave_the_forward_tier_grows():
    grown, wave_forward_tier = _integrate_pd(dt=-20.0, steps=60, backward=False)
    damped, wave_backward_tier = _integrate_pd(dt=-20.0, steps=60, backward=True)
    assert grown > 4.0, grown          # the defect: forward-signed dissipation, dt < 0
    assert damped < 0.25, damped       # WRF advect_scalar_pd's sign(1,time_step)
    assert abs(wave_forward_tier - wave_backward_tier) < 1.0e-2
    assert abs(wave_backward_tier - 1.0) < 2.0e-2


def test_the_pd_backward_tier_backward_is_the_forward_unit_forward():
    forward, _ = _integrate_pd(dt=20.0, steps=60, backward=False)
    backward, _ = _integrate_pd(dt=-20.0, steps=60, backward=True)
    assert forward < 0.25 and abs(forward - backward) < 1.0e-2 * max(1.0, forward)
