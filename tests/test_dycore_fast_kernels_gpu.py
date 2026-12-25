"""The experimental dycore kernels stay close to the ordinary ones, and off means off.

The breakages these prevent: an opt-in kernel that solves a different equation
(a dropped term, a wrong face, a cache read across stages) would pass as merely
"value-changing"; and the reciprocal tier leaking into the default advection unit
would move every forecast.  Each fast kernel is run beside the ordinary one on the
same inputs: the difference must be at the rounding level, and not zero (so the
switch really selects the fast kernel).
"""
import dataclasses

import numpy as np
import pytest

from conftest import requires_gpu


def _rel(a, b):
    import cupy as cp
    a, b = cp.asnumpy(a).astype(np.float64), cp.asnumpy(b).astype(np.float64)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-30))


def _advection_inputs(nz, ny, nx, seed):
    import cupy as cp
    rng = np.random.default_rng(seed)
    f = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))

    class Coord:
        rdnw = f(-nz * (1 + 0.1 * rng.random(nz)))
        fnm = f(0.5 + 0.02 * rng.random(nz))
        fnp = f(0.5 - 0.02 * rng.random(nz))
        c1h = f(np.linspace(1.0, 0.1, nz))
        c2h = f(np.linspace(0.0, 5e3, nz))
    ru = f(8.5e4 * (10 + 5 * rng.standard_normal((nz, ny, nx + 1))))
    rv = f(8.5e4 * (5 * rng.standard_normal((nz, ny + 1, nx))))
    rw = f(8.5e4 * 1e-3 * rng.standard_normal((nz + 1, ny, nx)))
    rw[0] = 0
    rw[nz] = 0
    return Coord, ru, rv, rw, f, rng


@requires_gpu
@pytest.mark.gpu
def test_fast_scalar_flux_divergence_is_the_ordinary_one_to_rounding(monkeypatch):
    import cupy as cp
    from woof.core import advection, dycore_fast
    nz, ny, nx = 10, 33, 47
    coord, ru, rv, rw, f, rng = _advection_inputs(nz, ny, nx, 3)
    q = f(1e-3 * rng.random((nz, ny, nx)))
    msf = f(1.0 + 0.05 * rng.random((ny, nx)))
    out = []
    for on in (False, True):
        monkeypatch.setattr(dycore_fast, "advection_enabled", lambda on=on: on)
        tend = cp.zeros((nz, ny, nx), cp.float32)
        advection.launch_flux_div_scalar(q, ru, rv, rw, tend, coord, 3000.0, 3000.0,
                                         open_x=True, open_y=True, msf=msf, has_msf=True,
                                         spec=True, vorder=3, horder=5)
        out.append(tend)
    rel = _rel(out[1], out[0])
    assert 0.0 < rel < 1e-5, rel


@requires_gpu
@pytest.mark.gpu
def test_fast_u_flux_divergence_is_the_ordinary_one_to_rounding(monkeypatch):
    import cupy as cp
    from woof.core import advection, dycore_fast
    nz, ny, nx = 10, 33, 47
    coord, ru, rv, rw, f, rng = _advection_inputs(nz, ny, nx, 4)
    u = f(10 + 5 * rng.standard_normal((nz, ny, nx + 1)))
    msfu = f(1.0 + 0.05 * rng.random((ny, nx + 1)))
    out = []
    for on in (False, True):
        monkeypatch.setattr(dycore_fast, "advection_enabled", lambda on=on: on)
        tend = cp.zeros((nz, ny, nx + 1), cp.float32)
        advection.launch_flux_div_u(u, ru, rv, rw, tend, coord, 3000.0, 3000.0,
                                    open_x=True, open_y=True, msf=msfu, has_msf=True,
                                    spec=True, vorder=3)
        out.append(tend)
    rel = _rel(out[1], out[0])
    assert 0.0 < rel < 1e-5, rel



@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("phys,fix", [(False, False), (True, False), (True, True)])
def test_fused_stage_update_is_the_tendency_then_the_ordinary_update(phys, fix):
    """Mode 1 writes what mode 0's tendency gives through _update_scalar_in_place.

    The breakage this prevents: the fused stage 1-2 update dropping the map
    factor, a physics or fixed tendency, or coupling with the wrong column mass.
    The fused kernel and the ordinary update kernel use the same operations in
    the same order on the same tendency, so every word must agree.
    """
    import cupy as cp
    from woof.core import advection
    from woof.core.moist import _update_scalar_in_place
    nz, ny, nx = 10, 33, 47
    coord, ru, rv, rw, f, rng = _advection_inputs(nz, ny, nx, 5)
    q = f(1e-3 * rng.random((nz, ny, nx)))
    q0 = f(1e-3 * rng.random((nz, ny, nx)))
    msf = f(1.0 + 0.05 * rng.random((ny, nx)))
    mu0 = f(8.5e4 + 2e3 * rng.random((ny, nx)))
    mu = f(8.5e4 + 2e3 * rng.random((ny, nx)))
    p = f(1e-8 * rng.standard_normal((nz, ny, nx))) if phys else None
    x = f(1e-8 * rng.standard_normal((nz, ny, nx))) if fix else None
    dt = 6.0
    tend = cp.zeros((nz, ny, nx), cp.float32)
    advection.launch_flux_div_scalar_shfl(q, ru, rv, rw, tend, coord, 3000.0, 3000.0,
                                          msf=msf, has_msf=True, vorder=3)
    ordinary = cp.full((nz, ny, nx), np.nan, cp.float32)
    _update_scalar_in_place(ordinary, q0, tend, coord.c1h, coord.c2h, mu0.reshape(-1),
                            mu.reshape(-1), dt, msft=msf.reshape(-1), physics=p, fixed=x,
                            clamp=False)
    fused = cp.full((nz, ny, nx), np.nan, cp.float32)
    advection.launch_flux_div_scalar_shfl(q, ru, rv, rw, fused, coord, 3000.0, 3000.0,
                                          msf=msf, has_msf=True, vorder=3, mode=1, q_base=q0,
                                          phys=p, fix=x, mu0=mu0, mu=mu, dt_eff=dt)
    assert np.isfinite(cp.asnumpy(fused)).all()
    np.testing.assert_array_equal(cp.asnumpy(fused).view(np.uint32),
                                  cp.asnumpy(ordinary).view(np.uint32))


def test_the_default_advection_unit_keeps_its_ieee_quotients():
    from woof.core.kernels import module_source
    source = module_source("advection")
    default = source.split("#if GPUWM_ADVECTION_RECIPROCAL", 1)[1].split("#else", 1)[1].split("#endif", 1)[0]
    assert "#define ADV_DIV60(x) __fdiv_rn((x), 60.0f)" in default
    assert "#define ADV_DIV12(x) __fdiv_rn((x), 12.0f)" in default


def _acoustic_arms(monkeypatch, *, specified, moist=False, damped=False):
    """The ordinary and fast acoustic substeps on the same random state: 4 substeps each."""
    import cupy as cp
    from woof.core import acoustic, dycore_fast
    from woof.verify.npref import random_acoustic_state
    fields = ("u_pp", "v_pp", "w_pp", "ph_pp", "mu_pp", "th_pp", "p_pp", "ww_pp")
    out = []
    for on in (False, True):
        monkeypatch.setattr(dycore_fast, "acoustic_enabled", lambda on=on: on)
        state, cfg = random_acoustic_state(seed=11, nz=12, ny=17, nx=21, msf_amp=0.1,
                                           hill_height=300.0, moist=moist,
                                           mp_physics=1 if moist else 0)
        if moist:
            # Water in every column, so the moisture factor cqw is not 1.
            rng = np.random.default_rng(5)
            for name, scale in (("qv", 1.2e-2), ("qc", 5e-4), ("qr", 3e-4)):
                target = getattr(state, name)
                target[...] = cp.asarray(scale * rng.random(target.shape), dtype=target.dtype)
        if specified:
            cfg = dataclasses.replace(cfg, specified=True, spec_zone=1, relax_zone=4,
                                      spec_bdy_width=5)
        if damped:
            # WRF's implicit Rayleigh damping of w over the top 5 km of the 8 km column.
            cfg = dataclasses.replace(cfg, damp_opt=3, dampcoef=0.2, zdamp=5000.0)
        coefficients = acoustic.prepare_acoustic_coefficients(state, cfg, 0.75)
        launch = acoustic.prepare_acoustic_substep_launch(state, cfg, 0.75, coefficients)
        for i in range(4):
            launch(first=(i == 0))
        cp.cuda.runtime.deviceSynchronize()
        out.append({name: getattr(state, name).copy() for name in fields})
    return fields, out


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("variant", ["moist", "damped"])
def test_fast_acoustic_substeps_keep_moisture_and_damping(variant, monkeypatch):
    """The fast w-phi solve with water in the columns (its cqw factor) and with damp_opt = 3
    reaching the top levels (its Rayleigh term): the substeps stay the ordinary ones to
    rounding.  The breakage this prevents: either term dropped from the fast kernel, which a dry,
    undamped state cannot see."""
    from woof.core import acoustic
    if acoustic.WRF_EXACT:
        pytest.skip("strict numerics refuses the switch")
    fields, out = _acoustic_arms(monkeypatch, specified=True, moist=(variant == "moist"),
                                 damped=(variant == "damped"))
    worst = 0.0
    for name in fields:
        assert np.isfinite(cp_host(out[1][name])).all(), name
        worst = max(worst, _rel(out[1][name], out[0][name]))
    assert 0.0 < worst < 1e-4, worst


def cp_host(a):
    import cupy as cp
    return cp.asnumpy(a)


def _smag_fields(nz, ny, nx, *, phb3d, seed):
    """Terrain-following winds, geopotential and map factors for the deformation kernels."""
    import cupy as cp
    rng = np.random.default_rng(seed)
    f = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))
    jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    hill = 900.0 * np.exp(-(((ii - nx / 2) / (nx / 5)) ** 2 + ((jj - ny / 2) / (ny / 4)) ** 2))
    z = np.linspace(0.0, 18000.0, nz + 1)[:, None, None]
    phi = 9.81 * (z + hill[None] * (1.0 - z / 18000.0))
    phb = phi if phb3d else phi[:, 0, 0]
    msft = 1.0 + 0.05 * np.cos(jj / ny * np.pi)
    msfu = np.concatenate([msft, msft[:, -1:]], axis=1)
    msfv = np.concatenate([msft, msft[-1:, :]], axis=0)
    dnw = -np.full(nz, 1.0 / nz)
    return [
        f(10 + 8 * rng.standard_normal((nz, ny, nx + 1))),
        f(-3 + 8 * rng.standard_normal((nz, ny + 1, nx))),
        f(0.5 * rng.standard_normal((nz + 1, ny, nx))),
        f(2.0 * rng.standard_normal((nz + 1, ny, nx))), f(phb),
        f(0.8 + 0.4 * rng.random((nz, ny, nx))), f(0.01 * rng.random((nz, ny, nx))),
        f(msft), f(msfu), f(msfv),
        f(0.5 + 0.02 * rng.standard_normal(nz)), f(0.5 + 0.02 * rng.standard_normal(nz)),
        f(dnw * (1 + 0.1 * rng.random(nz))), f(dnw),
    ]


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("bx,by", [(1, 1), (0, 0), (1, 0)])
@pytest.mark.parametrize("phb3d", [True, False])
@pytest.mark.parametrize("moist", [1, 0])
def test_fast_deformation_is_the_ordinary_one_to_rounding(bx, by, phb3d, moist):
    """GPUWM_DYCORE_FAST_DEFORMATION's ``wrf_smag_deform_fast`` against ``wrf_smag_deform`` on
    the same terrain-following fields: D11, D22 and D12 finite, not all equal (the fast unit
    ran), and within 1e-5 of the ordinary tensors relative to each tensor's largest value.  The
    breakage this prevents: a fast kernel that forms a different tensor (a wrong face, a missing
    map factor or slope) passing as merely rounded differently."""
    import cupy as cp
    from woof.core import dycore_fast
    from woof.core.kernels import get_kernel
    nz, ny, nx = 12, 37, 45
    arrays = _smag_fields(nz, ny, nx, phb3d=phb3d, seed=7 + bx + 2 * by)
    scalars = [np.float32(1 / 3000.0), np.float32(1 / 3000.0), np.float32(3000.0),
               np.float32(3000.0), np.float32(1.6), np.float32(-0.7), np.float32(0.1),
               np.int32(moist)]
    dims = [np.int32(nz), np.int32(ny), np.int32(nx), np.int32(phb3d), np.int32(bx), np.int32(by)]
    arms = []
    for kernel, grid, block in (
            (get_kernel("smag2d", "wrf_smag_deform"), ((nx + 127) // 128, ny, nz), (128, 1, 1)),
            (dycore_fast.get_kernel("smag_deform_fast", "wrf_smag_deform_fast"),
             ((nx + 31) // 32, (ny + 7) // 8, nz), (32, 8, 1))):
        out = [cp.full((nz, ny, nx), np.nan, cp.float32) for _ in range(3)]
        kernel(grid, block, tuple(arrays + scalars + out + dims))
        arms.append(out)
    moved = False
    for name, ordinary, fast in zip(("d11", "d22", "d12"), *arms):
        assert np.isfinite(cp.asnumpy(fast)).all(), name
        rel = _rel(fast, ordinary)
        moved |= rel > 0.0
        assert rel < 1e-5, (name, rel)
    assert moved, "the fast deformation gave the ordinary words: the fast unit did not run"


def _pd_case(seed):
    """A last-stage positive-definite step of one species on a specified-boundary domain."""
    import cupy as cp
    from types import SimpleNamespace
    nz, ny, nx = 10, 33, 47
    coord, ru, rv, rw, f, rng = _advection_inputs(nz, ny, nx, seed)
    q0 = 1e-3 * rng.random((nz, ny, nx))
    q0[:, 10:20, 15:30] = 0.0                     # dry patch: the limiter acts at its edges
    q = q0 + 2e-5 * rng.standard_normal((nz, ny, nx))
    scratch = {}

    def take(shape, slot):
        if slot not in scratch:
            scratch[slot] = cp.full(shape, np.nan, cp.float32)
        return scratch[slot]

    state = SimpleNamespace(c1h=coord.c1h, c2h=coord.c2h, rdnw=coord.rdnw, fnm=coord.fnm,
                            fnp=coord.fnp, msft=f(1.0 + 0.05 * rng.random((ny, nx))),
                            has_msf=True, scratch=take)
    cfg = SimpleNamespace(dx=3000.0, dy=3000.0, cu_physics=0, h_sca_adv_order=5,
                          v_sca_adv_order=3, spec_zone=1, specified=True, nested=False,
                          open_x=False, open_y=False)
    mu0 = f(8.5e4 + 2e3 * rng.random((ny, nx)))
    mu = f(8.5e4 + 2e3 * rng.random((ny, nx)))
    bufs = (f(np.zeros((nz, ny, nx + 1))), f(np.zeros((nz, ny, nx + 1))),
            f(np.zeros((nz, ny + 1, nx))), f(np.zeros((nz, ny + 1, nx))),
            f(np.zeros((nz + 1, ny, nx))), f(np.zeros((nz + 1, ny, nx))))
    return state, cfg, f(q), f(q0), ru, rv, rw, mu0, mu, bufs


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("implicit", [False, True])
def test_fast_positive_definite_stage_is_the_ordinary_one_to_rounding(implicit, monkeypatch):
    """GPUWM_DYCORE_FAST_ADVECTION's last-stage limiter (``moist._fast_pd_stage``: the fast
    fluxes, the stored low-order divergence and the apply with its fused clamped update)
    against the ordinary launches (``pd_fluxes``, ``pd_renorm_apply``, the spec-zone ring and
    ``_update_scalar_in_place`` with its clamp) on the same species: finite, non-negative, not
    equal, and within 1e-5 of the ordinary field relative to its largest value.  The breakage
    this prevents: a fast limiter that solves another update (a lost map factor, the ring
    advected, the clamp gone).  ``implicit``: with ``zadvect_implicit = 1`` the limiter takes the
    explicit share of the mass flux and the implicit share is solved on the updated species
    (``ieva.solve_updated``) instead of on its tendency."""
    import cupy as cp
    from woof.core import dycore_fast, ieva, moist
    state, cfg, q, q0, ru, rv, rw, mu0, mu, bufs = _pd_case(21)
    dt = 6.0
    split = None
    if implicit:
        monkeypatch.setattr(ieva, "_FLUX_FORM", True)       # the default's rows, whatever numerics the suite runs in
        state.p = q
        moving = (cp.arange(q.shape[2]) % 3 != 0).astype(cp.float32)       # every third column has no implicit flux
        wwI = 0.6 * rw * moving
        wwI[0] = wwI[-1] = 0.0
        split = ieva.ScalarSplit(rw - wwI, wwI)
        rw = split[0]
    monkeypatch.setattr(dycore_fast, "advection_enabled", lambda: False)
    ordinary = q.copy()
    tend = cp.zeros(q.shape, cp.float32)
    moist.launch_pd_fluxes(ordinary, q0, ru, rv, rw, mu, state, cfg.dx, cfg.dy, dt, *bufs,
                           msft=state.msft, has_msf=True, open_x=True, open_y=True,
                           vorder=3, horder=5)
    moist.launch_pd_renorm_apply(q0, mu0, *bufs, tend=tend, coord=state, dx=cfg.dx, dy=cfg.dy,
                                 dt=dt, msft=state.msft, has_msf=True, open_x=True, open_y=True)
    if implicit:
        explicit = tend.copy()
        moist._ieva_scalar(state, tend, q0, split, mu0, mu, dt)
        assert _rel(tend, explicit) > 1e-2, "the implicit share moved nothing"
    moist._exclude_specified_ring_advection(tend, cfg.spec_zone)
    moist._update_scalar_in_place(ordinary, q0, tend, state.c1h, state.c2h, mu0.reshape(-1),
                                  mu.reshape(-1), dt, msft=state.msft.reshape(-1), clamp=True)
    assert not moist._fast_pd_stage(state, cfg, "qr", q.copy(), q0, ru, rv, rw, mu0, mu, dt,
                                    bufs, implicit=split, boundary_x=True, boundary_y=True,
                                    boundary_forced=True)
    monkeypatch.setattr(dycore_fast, "advection_enabled", lambda: True)
    fast = q.copy()
    assert moist._fast_pd_stage(state, cfg, "qr", fast, q0, ru, rv, rw, mu0, mu, dt, bufs,
                                implicit=split, boundary_x=True, boundary_y=True,
                                boundary_forced=True)
    host = cp.asnumpy(fast)
    assert np.isfinite(host).all() and (host >= 0.0).all()
    rel = _rel(fast, ordinary)
    print("fast PD stage, largest relative difference:", rel)
    assert 0.0 < rel < 1e-5, rel


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("specified", [True, False])
def test_fast_acoustic_substeps_are_the_ordinary_ones_to_rounding(specified, monkeypatch):
    import cupy as cp
    from woof.core import acoustic, dycore_fast
    from woof.verify.npref import random_acoustic_state
    if acoustic.WRF_EXACT:
        pytest.skip("strict numerics refuses the switch")
    fields = ("u_pp", "v_pp", "w_pp", "ph_pp", "mu_pp", "th_pp", "p_pp", "ww_pp")
    out = []
    for on in (False, True):
        monkeypatch.setattr(dycore_fast, "acoustic_enabled", lambda on=on: on)
        state, cfg = random_acoustic_state(seed=11, nz=12, ny=17, nx=21, msf_amp=0.1,
                                           hill_height=300.0, moist=False, mp_physics=0)
        if specified:
            cfg = dataclasses.replace(cfg, specified=True, spec_zone=1, relax_zone=4,
                                      spec_bdy_width=5)
        coefficients = acoustic.prepare_acoustic_coefficients(state, cfg, 0.75)
        launch = acoustic.prepare_acoustic_substep_launch(state, cfg, 0.75, coefficients)
        for i in range(4):
            launch(first=(i == 0))
        cp.cuda.runtime.deviceSynchronize()
        out.append({name: getattr(state, name).copy() for name in fields})
    worst = 0.0
    for name in fields:
        assert np.isfinite(cp.asnumpy(out[1][name])).all(), name
        worst = max(worst, _rel(out[1][name], out[0][name]))
    assert 0.0 < worst < 1e-4, worst
