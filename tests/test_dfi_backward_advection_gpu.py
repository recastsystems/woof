"""Card half of tests/test_dfi_backward_advection.py: the backward tier damps.

The breakage this prevents: integrated backward (dt < 0, the digital
filter's backward pass), the advection unit's forward-signed upwind
dissipation amplifies grid-scale noise at the rate it damps it forward; on
real 3 km starts the backward pass reached not-a-number within 240 s.  WRF
multiplies that dissipation by sign(1,time_step).  Here a 1-D periodic
column of the unit's own fifth-order flux_div_scalar kernel is integrated
backward with WRF's RK3: the forward tier grows a two-grid-length wave, the
backward tier damps it, and both carry a smooth wave the same way.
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
