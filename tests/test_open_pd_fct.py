"""``GPUWM_OPEN_PD_FCT=1`` (experimental, opt-in): the flux-corrected open-domain scalar step.

The breakages these prevent (woof/core/open_pd_fct.py): a run without the switch moving by a bit;
a limiter that lets a cell pay more than it holds (the floor then makes scalar mass); a face whose
two cells book different fluxes (mass lost inside the domain); and a strict run taking the route.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu


def _cfg(**changes):
    values = dict(open_x=True, open_y=True, specified=False, nested=False, cu_physics=0,
                  dx=1000.0, dy=1500.0)
    values.update(changes)
    return SimpleNamespace(**values)


def test_the_switch_is_off_by_default_recorded_and_refused_under_strict(monkeypatch):
    import woof.wrf_exact as exact
    from woof import numerics
    from woof.core import open_pd_fct, regional_speed

    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setattr(exact, "ENABLED", False)
    for name in (open_pd_fct.ENV, "GPUWM_WRF_EXACT", "GPUWM_NUMERICS", regional_speed.ALL_FAST_ENV):
        monkeypatch.delenv(name, raising=False)
    assert not open_pd_fct.enabled()
    monkeypatch.setenv(regional_speed.ALL_FAST_ENV, "1")
    assert not open_pd_fct.enabled()          # not a speed switch: the umbrella leaves it off
    monkeypatch.delenv(regional_speed.ALL_FAST_ENV)
    monkeypatch.setenv(open_pd_fct.ENV, "1")
    assert open_pd_fct.enabled()
    assert regional_speed.switches_set() == {open_pd_fct.ENV: "1"}
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    assert regional_speed.refused_under_strict() == [f"{open_pd_fct.ENV}=1"]
    with pytest.raises(ValueError, match="refused under strict numerics"):
        open_pd_fct.enabled()


def test_only_radiative_open_domains_are_covered():
    from woof.core.open_pd_fct import open_domain
    assert open_domain(_cfg()) and open_domain(_cfg(open_y=False))
    for changes in (dict(open_x=False, open_y=False), dict(specified=True), dict(nested=True)):
        assert not open_domain(_cfg(**changes))


def _inputs(cp, *, open_x, open_y, courant, seed=3, smooth=False):
    """A mapped hybrid slab with a nonnegative scalar, rough (many empty cells) or smooth."""
    from woof.core.state import DTYPE
    rng = np.random.default_rng(seed)
    nz, ny, nx = 9, 18, 21
    dt = 6.0
    eta = np.linspace(1.0, 0.0, nz + 1) ** 1.3
    dnw = np.diff(eta)
    half = 0.5 * (eta[1:] + eta[:-1])
    c1h = np.clip(1.4 * half, 0.0, 1.0)
    c2h = (1.0 - c1h) * 9.0e4
    fnm = np.full(nz, 0.5)
    msft = 1.0 + 0.04 * rng.random((ny, nx))
    mu0 = 9.0e4 + 300.0 * rng.standard_normal((ny, nx))
    if smooth:
        k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
        q0 = 5e-3 * (1.5 + np.sin(0.21 * i + 0.1 * k) * np.cos(0.17 * j))
        q = q0 * (1.0 + 0.01 * np.sin(0.3 * j))
    else:
        q0 = 5e-3 * np.maximum(rng.random((nz, ny, nx)) - 0.45, 0.0)
        q = np.maximum(q0 + 1e-3 * rng.standard_normal((nz, ny, nx)), 0.0)
    scale = courant * 9.0e4 * 1000.0 / dt / 3.0
    ru = scale * rng.uniform(-1, 1, (nz, ny, nx + 1))
    rv = scale * rng.uniform(-1, 1, (nz, ny + 1, nx))
    if not open_x:
        ru[:, :, nx] = ru[:, :, 0]
    if not open_y:
        rv[:, ny] = rv[:, 0]
    rw = np.zeros((nz + 1, ny, nx))
    rw[1:nz] = courant * 9.0e4 * np.abs(dnw).min() / dt / 3.0 * rng.uniform(-1, 1, (nz - 1, ny, nx))
    mu = mu0 + 40.0 * rng.standard_normal((ny, nx))
    a = lambda x: cp.asarray(np.asarray(x), dtype=DTYPE)
    scratch = {}
    state = SimpleNamespace(
        c1h=a(c1h), c2h=a(c2h), rdnw=a(1.0 / dnw), fnm=a(fnm), fnp=a(1.0 - fnm), msft=a(msft),
        has_msf=True, scratch=lambda shape, name: scratch.setdefault(name, cp.empty(shape, dtype=DTYPE)))
    bufs = tuple(cp.empty(shape, dtype=DTYPE) for shape in (
        (nz, ny, nx + 1), (nz, ny, nx + 1), (nz, ny + 1, nx), (nz, ny + 1, nx), (nz + 1, ny, nx), (nz + 1, ny, nx)))
    return state, a(q), a(q0), a(ru), a(rv), a(rw), a(mu0), a(mu), dt, bufs, dnw


def _mass(cp, state, q, mu, dnw):
    """Scalar mass per unit dx*dy/g: (c1h*mu + c2h)*|dnw|*q/msft**2."""
    f = np.float64
    c1, c2 = cp.asnumpy(state.c1h).astype(f), cp.asnumpy(state.c2h).astype(f)
    m = cp.asnumpy(state.msft).astype(f)
    mass = c1[:, None, None] * cp.asnumpy(mu).astype(f)[None] + c2[:, None, None]
    return mass * np.abs(dnw)[:, None, None] * cp.asnumpy(q).astype(f) / m ** 2


@requires_gpu
@pytest.mark.parametrize("open_x,open_y", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("courant", [0.5, 2.5])
@pytest.mark.parametrize("vorder", [3, 5])
def test_every_cell_pays_only_what_it_holds_and_faces_balance(open_x, open_y, courant, vorder):
    """No floor (clamp=False) and no negative value, at Courant numbers above one as well; the total
    changes by exactly the donor flux through the open edges."""
    import cupy as cp
    from woof.core import open_pd_fct

    cfg = _cfg(open_x=open_x, open_y=open_y)
    state, q, q0, ru, rv, rw, mu0, mu, dt, bufs, dnw = _inputs(
        cp, open_x=open_x, open_y=open_y, courant=courant)
    before = _mass(cp, state, q0, mu0, dnw)
    out = q.copy()
    assert open_pd_fct.advance(state, cfg, "qc", out, q0, ru, rv, rw, mu0, mu, dt, bufs,
                               horder=5, vorder=vorder, clamp=False)
    got = cp.asnumpy(out)
    assert np.isfinite(got).all() and got.min() >= 0.0
    assert np.count_nonzero(got == 0.0) < got.size // 2

    alpha_paid = cp.asnumpy(state.scratch(q.shape, "moist_rq_t")).astype(np.float64)
    assert alpha_paid.min() >= 0.0 and alpha_paid.max() <= 1.0
    assert (alpha_paid < 1.0).any() == (courant > 1.0)
    thick = np.abs(dnw)[:, None]
    edge = 0.0
    for axis_open, flux, share_lo, share_hi, d in (
            (open_x, cp.asnumpy(ru).astype(np.float64), alpha_paid[:, :, 0], alpha_paid[:, :, -1], cfg.dx),
            (open_y, np.swapaxes(cp.asnumpy(rv).astype(np.float64), 1, 2),
             alpha_paid[:, 0], alpha_paid[:, -1], cfg.dy)):
        if not axis_open:
            continue
        q_edge = cp.asnumpy(q0).astype(np.float64)
        if d == cfg.dy:
            q_edge = np.swapaxes(q_edge, 1, 2)
        lo, hi = flux[:, :, 0], flux[:, :, -1]
        lo = lo * np.where(lo < 0, share_lo, 1.0) * q_edge[:, :, 0]
        hi = hi * np.where(hi > 0, share_hi, 1.0) * q_edge[:, :, -1]
        edge += dt / d * (thick * (lo - hi)).sum()
    after = _mass(cp, state, out, mu, dnw)
    assert abs(after.sum() - before.sum() - edge) <= 2e-6 * before.sum()


@requires_gpu
def test_unlimited_interior_is_the_default_operator():
    """Where nothing is limited, cells clear of the open edges take the same high-order update as the
    default positive-definite stage."""
    import cupy as cp
    from woof.core import moist, open_pd_fct

    cfg = _cfg()
    state, q, q0, ru, rv, rw, mu0, mu, dt, bufs, dnw = _inputs(
        cp, open_x=True, open_y=True, courant=0.15, smooth=True)
    mine = q.copy()
    open_pd_fct.advance(state, cfg, "qc", mine, q0, ru, rv, rw, mu0, mu, dt, bufs, horder=5, vorder=3)
    tend = cp.zeros_like(q)
    moist.launch_pd_fluxes(q, q0, ru, rv, rw, mu, state, cfg.dx, cfg.dy, dt, *bufs, msft=state.msft,
                           has_msf=True, open_x=True, open_y=True, vorder=3, horder=5)
    moist.launch_pd_renorm_apply(q0, mu0, *bufs, tend=tend, coord=state, dx=cfg.dx, dy=cfg.dy, dt=dt,
                                 msft=state.msft, has_msf=True, open_x=True, open_y=True)
    stock = q.copy()
    moist._update_scalar_in_place(stock, q0, tend, state.c1h, state.c2h, mu0.reshape(-1), mu.reshape(-1),
                                  dt, msft=state.msft.reshape(-1), clamp=True)
    inner = (slice(None), slice(2, -2), slice(2, -2))
    a, b = cp.asnumpy(mine)[inner].astype(np.float64), cp.asnumpy(stock)[inner].astype(np.float64)
    moved = np.abs(b - cp.asnumpy(q0)[inner]).max()
    assert moved > 1e-4
    assert np.abs(a - b).max() <= 3e-6 * np.abs(b).max()


@requires_gpu
def test_forecast_off_is_the_default_and_on_needs_no_floor(monkeypatch):
    import cupy as cp
    from woof.core import open_pd_fct
    from woof.core.dycore import step
    from test_open_pd_boundary import _open_moist_case

    def run(value):
        if value is None:
            monkeypatch.delenv(open_pd_fct.ENV, raising=False)
        else:
            monkeypatch.setenv(open_pd_fct.ENV, value)
        state, cfg, _ = _open_moist_case()
        for _ in range(3):
            step(state, cfg)
        return {name: cp.asnumpy(getattr(state, name)) for name in ("u", "w", "thp", "qv", "qc", "qr")}

    calls = []
    real = open_pd_fct.advance

    def counted(state, cfg, name, q, q0, *rest, **kwargs):
        source = float(q0.min())
        ran = real(state, cfg, name, q, q0, *rest, **{**kwargs, "clamp": False})
        calls.append((name, source, float(q.min())))
        cp.maximum(q, 0, out=q)
        return ran

    monkeypatch.setattr(open_pd_fct, "advance", counted)
    # The battery runs under strict numerics, where the switch is refused by name (the test above).
    monkeypatch.setattr(open_pd_fct, "enabled", open_pd_fct.requested)
    unset, off = run(None), run("0")
    assert not calls
    for name in unset:
        assert np.array_equal(unset[name].view(np.uint32), off[name].view(np.uint32)), name
    on = run("1")
    assert [c[0] for c in calls] == ["qv", "qc", "qr"] * 3
    # A nonnegative folded scalar never comes out negative.
    for name, source, low in calls:
        assert source < 0.0 or low >= 0.0, (name, source, low)
    assert any(source >= 0.0 for _, source, _ in calls)
    assert not np.array_equal(unset["qc"], on["qc"])
    assert np.abs(unset["qc"] - on["qc"]).max() < 2e-4
