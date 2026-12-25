"""diff_opt = 1 mixes theta's departure from the base state, from the first step on.

WRF's ``horizontal_diffusion_3dmp`` takes ``base_3d = t_init``, and start_em
forms ``t_init`` from the base pressure.  With the first instant's own theta
as the reference, the temperature pattern a forecast starts with was never
mixed.
"""
import dataclasses

import numpy as np
import pytest

from conftest import requires_gpu
from woof.wrf_exact import ENABLED

pytestmark = pytest.mark.gpu


@requires_gpu
@pytest.mark.skipif(ENABLED, reason="the strict carrier is tested in test_coordinate_reference_prime")
def test_the_first_step_mixes_the_pattern_the_run_starts_with():
    import cupy as cp

    from woof.core.dycore import _PROGNOSTICS, launch_coordinate_horizontal, prepare_fixed_tendencies
    from woof.verify.npref import random_acoustic_state

    state, cfg = random_acoustic_state(seed=11, nz=8, ny=14, nx=16, hybrid_opt=2, hill_height=800.0)
    cfg = dataclasses.replace(cfg, diff_opt=1, km_opt=4)
    state.thb += cp.float32(0.0035 / 9.81) * state.phb[:1]
    for name in _PROGNOSTICS:
        getattr(state, name + "0")[...] = getattr(state, name)
    prepare_fixed_tendencies(state, cfg)
    msf = state.msft if state.has_msf else cp.float32(1.0)
    got = cp.asnumpy(state.scratch(state.thp.shape, "smag_rth") * msf)
    base = state.thb - cp.float32(300.0)
    want = cp.zeros_like(state.thp)
    launch_coordinate_horizontal(
        base + state.thp0, state.scratch(state.p.shape, "smag_kh"), state.mub2d + state.mup0, state.c1h, state.c2h,
        state.msft, state.msfu, state.msfv, cfg.dx, cfg.dy, want, theta_initial=base)
    want = cp.asnumpy(want)
    assert np.abs(want).max() > 0.0
    np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-3 * np.abs(want).max())
    # Mixing damps the pattern: it runs down its own gradient.
    assert float((got * cp.asnumpy(state.thp0)).sum()) < 0.0
