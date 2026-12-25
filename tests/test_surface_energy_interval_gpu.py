"""ACHFX, ACLHF and ACGRDFLX are the time integrals of the fluxes at any ``bldt``.

WRF adds HFX*DT at each surface call.  With ``bldt`` above zero a call stands
for several steps, and the total held one step of each: a tenth of the heat at
bldt = 1 min and a 6 s step.
"""
from __future__ import annotations

import numpy as np
import pytest


@pytest.mark.gpu
@pytest.mark.parametrize("bldt", [0.0, 1.0])
def test_the_accumulated_fluxes_are_the_time_integrals(bldt, monkeypatch):
    cp = pytest.importorskip("cupy")
    from woof import numerics, wrf_exact

    if wrf_exact.ENABLED:
        pytest.skip("GPUWM_WRF_EXACT=1 keeps WRF's one-step increment")
    monkeypatch.setattr(numerics, "_mode", "fast")
    from tilestream import harness
    from tilestream import test_moving_nest as moving

    dt = 6.0
    cfg = moving.parent_cfg(nx=48, ny=48, nz=24, dt=dt, run_seconds=600.0,
                            radt_minutes=1.0, cudt_minutes=0.5, bldt=bldt)
    state, _ = moving.build_parent(cfg, boundaries=moving.domain_boundaries(cfg, seconds=21600.0), warmup=0)
    fields = state.physics.fields
    pairs = {"achfx": "hfx", "aclhf": "lh", "acgrdflx": "grdflx", "acswdnb": "swdnb", "aclwdnb": "lwdnb"}
    pairs = {total: flux for total, flux in pairs.items() if total in fields and flux in fields}
    assert {"achfx", "aclhf"} <= set(pairs)
    every = max(1, round(bldt * 60.0 / dt))
    steps = 100
    integral = {total: 0.0 for total in pairs}
    for _ in range(steps):
        harness.run_steps(state, cfg, 1)
        for total, flux in pairs.items():
            integral[total] = integral[total] + cp.asnumpy(fields[flux]).astype(np.float64) * dt
    for total, flux in pairs.items():
        right, got = float(np.mean(integral[total])), float(cp.mean(fields[total]))
        peak = float(np.abs(cp.asnumpy(fields[flux])).max())
        # A held flux is added at its call, so the ends differ by at most one interval.
        assert abs(got - right) <= 2.5 * every * dt * peak, (total, got, right)
        if total == "achfx":
            print(f"bldt {bldt} min: ACHFX mean {got:.0f} J/m2, the sum of HFX*dt {right:.0f} J/m2")
            assert abs(got / right - 1.0) < 0.25, (got, right)
