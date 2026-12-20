"""Positive-definite moisture transport on radiative-open domains.

Before 3.0.16 a radiative-open domain (open_x/open_y, not specified) skipped
the positive-definite final stage: the unlimited stage ran and the update's
clamp then zeroed every undershoot, so each clamped word added scalar mass
that the flow never carried (WK82 open supercell, 168 x 168 x 60, 2 h: 2.6e9
kg of cloud water and 1.5e9 kg of rain manufactured).  WRF's
advect_scalar_pd runs on open domains with its own non-cb edge blocks
(module_advect_em.F 4.7.1 lines 7255-7330); the final stage now does the
same (moist.add_open_pd_boundary_terms).
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = requires_gpu


def _wrf_open_blocks(q, q0, ru, rv, tend, rdx, rdy, open_x, open_y):
    """module_advect_em.F 7255-7330, loop for loop, in float64."""
    t = tend.astype(np.float64).copy()
    q = q.astype(np.float64)
    q0 = q0.astype(np.float64)
    ru = ru.astype(np.float64)
    rv = rv.astype(np.float64)
    nz, ny, nx = q.shape
    if open_x:
        for j in range(ny):
            for k in range(nz):
                ub = min(0.5 * (ru[k, j, 0] + ru[k, j, 1]), 0.0)
                t[k, j, 0] -= rdx * (ub * (q0[k, j, 1] - q0[k, j, 0])
                                     + q[k, j, 0] * (ru[k, j, 1] - ru[k, j, 0]))
                ub = max(0.5 * (ru[k, j, nx - 1] + ru[k, j, nx]), 0.0)
                t[k, j, nx - 1] -= rdx * (
                    ub * (q0[k, j, nx - 1] - q0[k, j, nx - 2])
                    + q[k, j, nx - 1] * (ru[k, j, nx] - ru[k, j, nx - 1]))
    if open_y:
        for k in range(nz):
            for i in range(nx):
                vb = min(0.5 * (rv[k, 0, i] + rv[k, 1, i]), 0.0)
                t[k, 0, i] -= rdy * (vb * (q0[k, 1, i] - q0[k, 0, i])
                                     + q[k, 0, i] * (rv[k, 1, i] - rv[k, 0, i]))
                vb = max(0.5 * (rv[k, ny - 1, i] + rv[k, ny, i]), 0.0)
                t[k, ny - 1, i] -= rdy * (
                    vb * (q0[k, ny - 1, i] - q0[k, ny - 2, i])
                    + q[k, ny - 1, i] * (rv[k, ny, i] - rv[k, ny - 1, i]))
    return t


@pytest.mark.parametrize("open_x,open_y", [(True, False), (False, True), (True, True)])
def test_open_edge_terms_are_wrf_blocks(open_x, open_y):
    import cupy as cp

    from woof.core.moist import add_open_pd_boundary_terms
    from woof.core.state import DTYPE

    rng = np.random.default_rng(7)
    nz, ny, nx = 5, 9, 11
    q = rng.uniform(0.0, 0.02, (nz, ny, nx)).astype(DTYPE)
    q0 = rng.uniform(0.0, 0.02, (nz, ny, nx)).astype(DTYPE)
    ru = rng.normal(0.0, 4.0e5, (nz, ny, nx + 1)).astype(DTYPE)
    rv = rng.normal(0.0, 4.0e5, (nz, ny + 1, nx)).astype(DTYPE)
    tend = rng.normal(0.0, 1.0, (nz, ny, nx)).astype(DTYPE)
    dx, dy = 1000.0, 1500.0
    want = _wrf_open_blocks(q, q0, ru, rv, tend, 1.0 / dx, 1.0 / dy,
                            open_x, open_y)
    got_d = cp.asarray(tend)
    add_open_pd_boundary_terms(cp.asarray(q), cp.asarray(q0), cp.asarray(ru),
                               cp.asarray(rv), got_d, dx, dy,
                               open_x=open_x, open_y=open_y)
    got = cp.asnumpy(got_d).astype(np.float64)
    scale = np.abs(want).max()
    assert np.abs(got - want).max() <= 2e-6 * scale
    edge = np.zeros((nz, ny, nx), bool)
    if open_x:
        edge[:, :, [0, nx - 1]] = True
    if open_y:
        edge[:, [0, ny - 1], :] = True
    # Interior words are untouched, bit for bit; every edge word moved.
    assert np.array_equal(got[~edge], tend.astype(np.float64)[~edge])
    assert np.all(got[edge] != tend.astype(np.float64)[edge])


def _open_moist_case(**changes):
    """Open-domain Kessler bubble in shear with a square cloud-water slab
    the unlimited fifth-order stage overshoots at once."""
    import cupy as cp

    from woof.config import RunConfig, validate_run_config
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.moist import init_moist_balanced
    from woof.core.state import DTYPE

    cfg = validate_run_config(RunConfig(**{**dict(
        nx=40, ny=36, nz=20, dx=1000.0, dy=1000.0, ztop=12000.0, dt=4.0,
        run_seconds=0.0, moist=True, mp_physics=1, moist_adv_opt=1,
        km_opt=4, diff_6th_opt=2, diff_6th_factor=0.12,
        open_x=True, open_y=True, emdiv=0.01), **changes}))
    vc = make_vertical_coord(cfg.nz)
    th = lambda z: 300.0 * np.exp(1e-4 * np.asarray(z, float) / 9.81)
    b = make_base_state(vc, th, p_surf=cfg.p_surf, ztop=cfg.ztop)
    qv = lambda z: 0.012 * np.exp(-np.asarray(z, float) / 2500.0)
    s = init_moist_balanced(cfg, vc, b, qv)
    s.u[...] = DTYPE(12.0)
    s.v[...] = DTYPE(-7.0)
    slab = cp.zeros(s.qc.shape, dtype=DTYPE)
    slab[3:9, 12:24, 14:26] = DTYPE(2.0e-3)
    s.qc[...] = slab
    return s, cfg, vc


def test_open_domain_final_stage_makes_no_scalar_mass(monkeypatch):
    """The clamp after the final stage may only remove FP32 rounding."""
    import cupy as cp

    from woof.core import moist
    from woof.core import constants as c
    from woof.core.dycore import step

    state, cfg, vc = _open_moist_case()
    dnw = cp.asarray(np.abs(np.asarray(vc.dnw, dtype=np.float64)))
    cell = cfg.dx * cfg.dy / c.G
    orig = moist._update_scalar_in_place
    made = {"neg": 0.0, "total": 0.0, "calls": 0}

    def measured(q, q0, tend, c1h, c2h, mu0, mu, dt_eff, *, msft=None,
                 physics=None, fixed=None, clamp):
        orig(q, q0, tend, c1h, c2h, mu0, mu, dt_eff, msft=msft,
             physics=physics, fixed=fixed, clamp=False)
        if clamp and q.data.ptr == state.qc.data.ptr:
            w = ((cp.asarray(c1h, dtype=cp.float64)[:, None]
                  * mu.astype(cp.float64)[None, :]
                  + cp.asarray(c2h, dtype=cp.float64)[:, None])
                 * dnw[:, None]).reshape(q.shape) * cell
            qd = q.astype(cp.float64)
            made["neg"] += float(cp.sum(cp.where(qd < 0, -qd, 0.0) * w))
            made["total"] += float(cp.sum(cp.abs(qd) * w))
            made["calls"] += 1
        if clamp:
            cp.maximum(q, 0, out=q)

    monkeypatch.setattr(moist, "_update_scalar_in_place", measured)
    for _ in range(4):
        step(state, cfg)
    assert made["calls"] == 4
    assert bool(cp.isfinite(state.qc).all())
    # Cloud water clamped back in.  Unlimited final stage (3.0.15): a
    # visible share of the slab.  Positive-definite final stage: rounding.
    assert made["neg"] <= 1e-6 * made["total"], made


@pytest.mark.parametrize("changes,arrays", [
    ({}, ("qv", "qc", "qr")),
    ({"km_opt": 2}, ("qv", "qc", "qr", "tke")),
    ({"tracer_opt": 2}, ("qv", "qc", "qr") + tuple(f"tr17_{i}" for i in range(1, 9))),
    ({"chem_sets": "tracer_test"}, ("qv", "qc", "qr", "chem_passive_1")),
])
def test_every_limited_scalar_gets_the_edge_terms(monkeypatch, changes, arrays):
    """TKE, the passive tracers and the chemistry rows take the limited
    final stage on an open domain too, each with WRF's edge terms: a route
    without them freezes that scalar's inflow edge."""
    import cupy as cp

    from woof.core import chem_transport, moist
    from woof.core.dycore import step

    state, cfg, _ = _open_moist_case(**changes)
    if "chem_passive_1" in arrays:
        state.chem_passive_1[...] = 1.0
    real, seen = moist.add_open_pd_boundary_terms, []

    def counted(q, *args, **kwargs):
        seen.append(q.data.ptr)
        assert kwargs == {"open_x": True, "open_y": True}
        return real(q, *args, **kwargs)

    monkeypatch.setattr(moist, "add_open_pd_boundary_terms", counted)
    monkeypatch.setattr(chem_transport, "add_open_pd_boundary_terms", counted)
    step(state, cfg)
    for name in arrays:
        assert getattr(state, name).data.ptr in seen, name
        assert bool(cp.isfinite(getattr(state, name)).all()), name
    assert len(seen) == len(set(seen))          # the final stage only
