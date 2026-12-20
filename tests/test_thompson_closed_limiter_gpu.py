"""Thompson's closed limiter (default in fast numerics) keeps a column's water; WRF's caps do not.

Breakage this catches: WRF's classic Thompson caps each collection rate on its own, so on a
melting-level column of heavy snow over rain a call can move more into graupel than it took
from rain and snow.  The 3.0.16 release's forecast route (fast numerics, mp_physics=8) did
that on a real 3 km convective case by up to 0.72 kg m-2 in one call.  The test runs the
production adapter once on a constructed column (rain 0.5 g/kg under snow 5 g/kg at 272 K,
dt 20 s, a one-cell example widened to a column) with the closed limiter and with WRF's,
and grades the call's column water budget (vapour and condensate change times dry-air mass,
plus surface precipitation).
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu


def _column_state(mp_physics: int):
    import cupy as cp
    from woof.config import RunConfig
    from woof.core.diagnostics import update_diagnostics
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.state import init_theta_perturbation

    cfg = RunConfig(nx=12, ny=10, nz=30, dx=3000.0, dy=3000.0, ztop=12000.0, dt=20.0,
                    run_seconds=20.0, time_step_sound=4, moist=True, mp_physics=mp_physics)
    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, lambda z: 272.5 + 0.004 * np.asarray(z, dtype=float),
                           p_surf=cfg.p_surf, ztop=cfg.ztop)
    state = init_theta_perturbation(cfg, coord, base, lambda x, z: 0.0 * np.asarray(z)[:, None, None])
    update_diagnostics(state, cfg.hypsometric_opt)
    nz = cfg.nz
    rng = np.random.default_rng(7)
    shape = (nz, cfg.ny, cfg.nx)
    layer = np.zeros(nz)
    layer[1:9] = 1.0
    jitter = rng.uniform(0.5, 1.5, shape)
    fields = {"qv": 3.5e-3 * np.ones(shape), "qr": 5.0e-4 * layer[:, None, None] * jitter,
              "qs": 5.0e-3 * layer[:, None, None] * jitter[::-1], "qg": 2.0e-4 * layer[:, None, None],
              "qc": 1.0e-4 * layer[:, None, None], "qi": 1.0e-6 * layer[:, None, None]}
    for name, value in fields.items():
        getattr(state, name)[...] = cp.asarray(value, dtype=getattr(state, name).dtype)
    state.nr[...] = cp.asarray(2.0e4 * layer[:, None, None] * np.ones(shape), dtype=state.nr.dtype)
    state.ni[...] = cp.asarray(1.0e3 * layer[:, None, None] * np.ones(shape), dtype=state.ni.dtype)
    update_diagnostics(state, cfg.hypsometric_opt)
    return state, cfg


def _created(state, cfg):
    """Column water created by one production microphysics call (kg m-2, per column)."""
    import cupy as cp
    from woof.core import microphysics
    names = ("qv", "qc", "qr", "qi", "qs", "qg")
    before = {n: getattr(state, n).astype(cp.float64, copy=True) for n in names}
    res = microphysics._apply_thompson(state, cfg, float(cfg.dt))
    thb = state.thb if state.thb.ndim == 3 else state.thb[:, None, None]
    th = (thb + state.thp).astype(cp.float64)
    p = state.p.astype(cp.float64)
    t = th * (p / 1.0e5) ** (287.04 / 1004.5)
    rho = 0.622 * p / (287.04 * t * (cp.maximum(state.qv.astype(cp.float64), 1e-10) + 0.622))
    phb = state.phb if state.phb.ndim == 3 else state.phb[:, None, None]
    z = (phb + state.php).astype(cp.float64) / 9.81
    dq = sum(getattr(state, n).astype(cp.float64) - before[n] for n in names)
    return cp.asnumpy((dq * rho * (z[1:] - z[:-1])).sum(axis=0) + res.rainncv.astype(cp.float64))


def _measure(mp_physics: int) -> None:
    import os
    from woof import numerics
    # importing this module ran tests/conftest.py, which names strict numerics for the battery
    os.environ["GPUWM_NUMERICS"] = "fast"
    numerics._mode = None
    state, cfg = _column_state(mp_physics)
    created = _created(state, cfg)
    print("CREATED", float(created.max()), float(np.abs(created).max()))


@requires_gpu
@pytest.mark.parametrize("closed", ["1", "0"])
def test_mp8_forecast_route_column_water(closed):
    """One fresh process per limiter: the kernel caches are per process, as in a forecast."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    env = dict(os.environ, GPUWM_NUMERICS="fast", WOOF_FAST_DEFAULTS="1",
               WOOF_THOMPSON_CLOSED=closed)
    env.pop("GPUWM_WRF_EXACT", None)
    here = Path(__file__).resolve().parent
    code = ("import sys; sys.path.insert(0, %r); "
            "import test_thompson_closed_limiter_gpu as t; t._measure(8)" % str(here))
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                         timeout=900)
    assert out.returncode == 0, out.stderr[-3000:]
    line = [l for l in out.stdout.splitlines() if l.startswith("CREATED ")][-1]
    created_max, created_abs = (float(x) for x in line.split()[1:])
    if closed == "1":
        # closed: what the call created is float32 round-off of the state
        assert created_abs < 1.0e-4, created_abs
    else:
        # WRF's caps (the 3.0.16 default route): the same call creates water
        assert created_max > 1.0e-3, created_max
