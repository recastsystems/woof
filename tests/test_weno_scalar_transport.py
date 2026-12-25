"""moist_adv_opt and scalar_adv_opt 3 and 4: WRF's WENO scalar transport.

WRF 4.7.1 moves each species on the last Runge-Kutta stage with
``advect_scalar_weno`` (option 3) or ``advect_scalar_wenopd`` (option 4: the
same WENO fluxes through the positive-definite limiter), and theta with
``advect_scalar_weno`` whenever either array asks for 3 or 4 (module_em.F
rk_tendency and rk_scalar_tend).  A WRF namelist that asked for either was
refused at import, and a configuration file that said 3 or 4 was refused too.
The reference below is the Fortran's arithmetic: REAL stencil and smoothness
expressions, DOUBLE PRECISION weights with eps = 1.0d-40.
"""
import numpy as np
import pytest

from woof.config import RunConfig, validate_run_config

F32 = np.float32


def _cfg(**changes):
    values = dict(nx=24, ny=16, nz=12, dx=3000., dy=3000., ztop=12000., dt=20.,
                  run_seconds=60., moist=True, mp_physics=8)
    return RunConfig(**(values | changes))


@pytest.mark.parametrize("name", ["moist_adv_opt", "scalar_adv_opt"])
@pytest.mark.parametrize("option", [3, 4])
def test_the_weno_options_are_admitted(name, option):
    validate_run_config(_cfg(**{name: option}))
    # WENO fixes its own fifth-order stencils, so the configured orders do not refuse it.
    validate_run_config(_cfg(**{name: option}, h_sca_adv_order=3, v_sca_adv_order=3))
    with pytest.raises(ValueError, match=f"{name} = 5: .*4 \\(WENO, positive definite\\)"):
        validate_run_config(_cfg(**{name: 5}))


def test_each_array_follows_its_own_option_and_theta_follows_either():
    from woof.core.advection import theta_weno
    from woof.core.moist import species_adv_opt
    both = _cfg(moist_adv_opt=3, scalar_adv_opt=1)
    assert [species_adv_opt(both, name) for name in ("qv", "qi", "qr", "nr", "ni")] == [3, 3, 3, 1, 1]
    numbers = _cfg(moist_adv_opt=1, scalar_adv_opt=4)
    assert [species_adv_opt(numbers, name) for name in ("qv", "qr", "nr", "ni")] == [1, 1, 4, 4]
    assert theta_weno(both) and theta_weno(numbers)
    assert not theta_weno(_cfg()) and not theta_weno(_cfg(moist_adv_opt=2, scalar_adv_opt=2))


def test_the_limited_option_has_its_buffers_planned():
    from woof.core.preflight import scratch_slot_registry
    assert {"pd_fxl", "pd_fxc", "pd_fyl", "pd_fyc", "pd_fzl", "pd_fzc"} <= set(
        scratch_slot_registry(_cfg(moist_adv_opt=4, scalar_adv_opt=4)))
    assert {"pd_fxl", "pd_fzc"} <= set(scratch_slot_registry(_cfg(moist_adv_opt=3, scalar_adv_opt=4)))


def test_the_backward_tier_flips_the_weno_upwind_side():
    from woof.core.kernels import TIME_REVERSED_DEFINE, module_source, time_reversed_upwind
    for unit in ("advection", "pd_advection"):
        text = time_reversed_upwind(unit, module_source(unit), ((TIME_REVERSED_DEFINE, 1),))
        assert "bool from_left = vertical ? vel >= 0.0f : -vel >= 0.0f;" in text


# --------------------------------------------------------------------------
# The Fortran's arithmetic, face by face (0-based: x face f lies between
# cells f-1 and f, eta face kf between levels kf-1 and kf).
# --------------------------------------------------------------------------

def _weno(a, b, c, d, e, vel):
    a, b, c, d, e = (np.asarray(v, F32) for v in (a, b, c, d, e))
    f0 = (F32(1. / 3.) * a - F32(7. / 6.) * b + F32(11. / 6.) * c).astype(np.float64)
    f1 = (-F32(1. / 6.) * b + F32(5. / 6.) * c + F32(1. / 3.) * d).astype(np.float64)
    f2 = (F32(1. / 3.) * c + F32(5. / 6.) * d - F32(1. / 6.) * e).astype(np.float64)
    q = F32(13. / 12.)
    b0 = (q * (a - F32(2) * b + c) ** 2 + F32(.25) * (a - F32(4) * b + F32(3) * c) ** 2).astype(np.float64)
    b1 = (q * (b - F32(2) * c + d) ** 2 + F32(.25) * (b - d) ** 2).astype(np.float64)
    b2 = (q * (c - F32(2) * d + e) ** 2 + F32(.25) * (e - F32(4) * d + F32(3) * c) ** 2).astype(np.float64)
    w0, w1, w2 = .1 / (1e-40 + b0) ** 2, .6 / (1e-40 + b1) ** 2, .3 / (1e-40 + b2) ** 2
    return (np.float64(vel) * (w0 * f0 + w1 * f1 + w2 * f2) / (w0 + w1 + w2)).astype(F32)


def _flux3(qm2, qm1, q0, qp1, ua):
    return (F32(7. / 12.) * (q0 + qm1) - F32(1. / 12.) * (qp1 + qm2)
            + np.sign(ua).astype(F32) * F32(1. / 12.) * ((qp1 - qm2) - F32(3) * (q0 - qm1)))


def _line_fluxes(q, vel):
    """WRF's specified-boundary ladder along the last axis of ``q``: faces 1..n-1."""
    n = q.shape[-1]
    out = np.zeros(q.shape[:-1] + (n + 1,), F32)
    for f in range(1, n):
        v = vel[..., f]
        if min(f, n - f) == 1:
            out[..., f] = F32(.5) * v * (q[..., f] + q[..., f - 1])
        elif min(f, n - f) == 2:
            out[..., f] = v * _flux3(q[..., f - 2], q[..., f - 1], q[..., f], q[..., f + 1], v)
        else:
            left = v >= 0
            pick = lambda l, r: np.where(left, q[..., l], q[..., r])
            out[..., f] = _weno(pick(f - 3, f + 2), pick(f - 2, f + 1), pick(f - 1, f),
                                pick(f, f - 1), pick(f + 1, f - 2), v)
    return out


def _vertical_fluxes(q, rw, fnm, fnp):
    nz = q.shape[0]
    out = np.zeros((nz + 1,) + q.shape[1:], F32)
    for kf in range(1, nz):
        v = rw[kf]
        if kf in (1, nz - 1):
            out[kf] = v * (fnm[kf] * q[kf] + fnp[kf] * q[kf - 1])
        elif kf in (2, nz - 2):
            out[kf] = v * _flux3(q[kf - 2], q[kf - 1], q[kf], q[kf + 1], -v)
        else:
            left = -v >= 0
            pick = lambda l, r: np.where(left, q[l], q[r])
            out[kf] = _weno(pick(kf - 3, kf + 2), pick(kf - 2, kf + 1), pick(kf - 1, kf),
                            pick(kf, kf - 1), pick(kf + 1, kf - 2), v)
    return out


def np_advect_scalar_weno(q, ru, rv, rw, msft, rdnw, fnm, fnp, dx, dy):
    """WRF advect_scalar_weno on a specified domain: the tendency it adds."""
    nz, ny, nx = q.shape
    fx = _line_fluxes(q, ru)
    fy = np.moveaxis(_line_fluxes(np.moveaxis(q, 1, 2), np.moveaxis(rv, 1, 2)), 2, 1)
    fz = _vertical_fluxes(q, rw, fnm, fnp)
    tend = np.zeros_like(q, dtype=np.float64)
    tend[:, 1:-1, :] -= msft[None, 1:-1, :] / dy * (fy[:, 2:-1, :] - fy[:, 1:-2, :])
    tend[:, :, 1:-1] -= msft[None, :, 1:-1] / dx * (fx[:, :, 2:-1] - fx[:, :, 1:-2])
    tend -= rdnw[:, None, None] * (fz[1:] - fz[:-1])
    return tend, fx, fz


def _fields(rng, nz=12, ny=16, nx=24):
    """A moisture-like field with a sharp edge, flat zeros and tiny values, and mixed winds."""
    base = np.exp(-np.linspace(0., 3., nz))[:, None, None] * 1e-2
    q = (base * (1. + .3 * rng.standard_normal((nz, ny, nx)))).astype(F32)
    q[:, 4:9, 6:14] *= F32(4.)
    q[:, :, :4] = F32(0.)                          # dry columns
    q[:, 10:, 18:] = F32(3e-12)                   # a flat tiny value
    q = np.maximum(q, F32(0.))
    mass = F32(9e4)
    ru = (mass * rng.uniform(-30., 30., (nz, ny, nx + 1))).astype(F32)
    rv = (mass * rng.uniform(-30., 30., (nz, ny + 1, nx))).astype(F32)
    rw = (mass * rng.uniform(-.02, .02, (nz + 1, ny, nx))).astype(F32)
    rw[0] = rw[-1] = 0.
    msft = rng.uniform(.98, 1.04, (ny, nx)).astype(F32)
    return q, ru, rv, rw, msft


def _coord(nz):
    from types import SimpleNamespace
    eta = np.linspace(1., 0., nz + 1)
    rdnw = (1. / np.diff(eta)).astype(F32)
    fnm = np.full(nz, .5, F32)
    fnp = np.full(nz, .5, F32)
    fnm[1:], fnp[1:] = F32(.55), F32(.45)
    return SimpleNamespace(rdnw=rdnw, fnm=fnm, fnp=fnp, c1h=np.ones(nz, F32),
                           c2h=np.zeros(nz, F32))


@pytest.mark.gpu
def test_the_weno_flux_divergence_is_wrf_advect_scalar_weno():
    cp = pytest.importorskip("cupy")
    from woof.core.advection import launch_flux_div_scalar
    rng = np.random.default_rng(145)
    q, ru, rv, rw, msft = _fields(rng)
    coord = _coord(q.shape[0])
    expected, _, _ = np_advect_scalar_weno(q, ru, rv, rw, msft, coord.rdnw, coord.fnm,
                                           coord.fnp, 3000., 3000.)
    tend = cp.zeros(q.shape, cp.float32)
    dev = lambda a: cp.asarray(a, cp.float32)
    launch_flux_div_scalar(dev(q), dev(ru), dev(rv), dev(rw), tend, coord, 3000., 3000.,
                           open_x=True, open_y=True, msf=dev(msft), has_msf=True, spec=True,
                           vorder=3, horder=3, weno=True)
    got = cp.asnumpy(tend)
    assert np.isfinite(got).all()
    scale = np.abs(expected).max()
    np.testing.assert_allclose(got, expected, rtol=0, atol=2e-6 * scale)
    # It is not the ordinary fifth-order transport.
    plain = cp.zeros(q.shape, cp.float32)
    launch_flux_div_scalar(dev(q), dev(ru), dev(rv), dev(rw), plain, coord, 3000., 3000.,
                           open_x=True, open_y=True, msf=dev(msft), has_msf=True, spec=True,
                           vorder=5, horder=5)
    assert np.abs(cp.asnumpy(plain) - expected).max() > 1e-3 * scale


@pytest.mark.gpu
def test_the_limited_weno_fluxes_are_wrf_advect_scalar_wenopd():
    cp = pytest.importorskip("cupy")
    from woof.core.moist import launch_pd_fluxes
    rng = np.random.default_rng(4)
    q, ru, rv, rw, msft = _fields(rng)
    nz, ny, nx = q.shape
    coord = _coord(nz)
    _, fx, fz = np_advect_scalar_weno(q, ru, rv, rw, msft, coord.rdnw, coord.fnm, coord.fnp,
                                      3000., 3000.)
    dev = lambda a: cp.asarray(a, cp.float32)
    bufs = [cp.zeros(shape, cp.float32) for shape in
            ((nz, ny, nx + 1),) * 2 + ((nz, ny + 1, nx),) * 2 + ((nz + 1, ny, nx),) * 2]
    launch_pd_fluxes(dev(q), dev(q), dev(ru), dev(rv), dev(rw), cp.full((ny, nx), 9e4, cp.float32),
                     coord, 3000., 3000., 20., *bufs, msft=dev(msft), has_msf=True,
                     open_x=True, open_y=True, vorder=3, horder=3, weno=True)
    high_x = cp.asnumpy(bufs[0] + bufs[1])
    high_z = cp.asnumpy(bufs[4] + bufs[5])
    scale_x, scale_z = np.abs(fx).max(), np.abs(fz).max()
    np.testing.assert_allclose(high_x[:, :, 1:-1], fx[:, :, 1:-1], rtol=0, atol=2e-6 * scale_x)
    np.testing.assert_allclose(high_z[1:-1], fz[1:-1], rtol=0, atol=2e-6 * scale_z)


@pytest.mark.gpu
def test_a_flat_tiny_field_gives_a_finite_flux():
    """eps = 1e-40 is below binary32's normal range; binary32 weights would give 0/0 here."""
    cp = pytest.importorskip("cupy")
    from woof.core.advection import launch_flux_div_scalar
    nz, ny, nx = 12, 16, 24
    coord = _coord(nz)
    q = cp.full((nz, ny, nx), 1e-30, cp.float32)
    ru = cp.full((nz, ny, nx + 1), 2e6, cp.float32)
    rv = cp.full((nz, ny + 1, nx), -1e6, cp.float32)
    rw = cp.zeros((nz + 1, ny, nx), cp.float32)
    tend = cp.zeros((nz, ny, nx), cp.float32)
    launch_flux_div_scalar(q, ru, rv, rw, tend, coord, 3000., 3000., open_x=True, open_y=True,
                           msf=cp.ones((ny, nx), cp.float32), has_msf=True, spec=True, weno=True)
    got = cp.asnumpy(tend)
    assert np.isfinite(got).all() and np.abs(got).max() <= 1e-36


def _binary32_kernels(cp, monkeypatch):
    """Serve the launchers the binary32 text a default run compiles (woof.fp32), not the file's text."""
    from woof import fp32_source
    from woof.core import advection, kernels, moist

    def load(name, func, defines, shape=()):
        source = kernels.module_source_int_defines(
            name, defines, prefix="\n".join(f"#define {k} {v}" for k, v in defines))
        text = fp32_source.rewrite(source, ("-std=c++17",))
        return cp.RawModule(code=text, options=("-std=c++17",)).get_function(func)

    monkeypatch.setattr(advection, "get_kernel_int_defines", load)
    monkeypatch.setattr(moist, "get_kernel_int_defines", load)


@pytest.mark.gpu
def test_a_default_runs_binary32_weno_is_finite_on_small_mixing_ratios(monkeypatch):
    """A default run compiles every kernel in binary32.  The binary64 weights, so rewritten, made eps = 1e-40 a
    subnormal that flushed to zero: a flat stencil gave 0/0, and so did a mixing ratio of 1e-6 whose squared
    smoothness underflowed.  A real 3 km case with moist_adv_opt = 3 or 4 went non-finite in its first step."""
    cp = pytest.importorskip("cupy")
    from woof.core.advection import launch_flux_div_scalar
    from woof.core.moist import launch_pd_fluxes
    _binary32_kernels(cp, monkeypatch)
    rng = np.random.default_rng(7)
    q, ru, rv, rw, msft = _fields(rng)
    nz, ny, nx = q.shape
    q = (q * F32(1e-4)).astype(F32)            # an upper-air vapour mixing ratio, about 1e-6
    q[:, :, 4:8] = F32(1e-6)                   # flat stencils at that size
    coord = _coord(nz)
    expected, fx, fz = np_advect_scalar_weno(q, ru, rv, rw, msft, coord.rdnw, coord.fnm, coord.fnp,
                                             3000., 3000.)
    dev = lambda a: cp.asarray(a, cp.float32)
    tend = cp.zeros(q.shape, cp.float32)
    launch_flux_div_scalar(dev(q), dev(ru), dev(rv), dev(rw), tend, coord, 3000., 3000.,
                           open_x=True, open_y=True, msf=dev(msft), has_msf=True, spec=True, weno=True)
    got = cp.asnumpy(tend)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, expected, rtol=0, atol=2e-6 * np.abs(expected).max())
    bufs = [cp.zeros(shape, cp.float32) for shape in
            ((nz, ny, nx + 1),) * 2 + ((nz, ny + 1, nx),) * 2 + ((nz + 1, ny, nx),) * 2]
    launch_pd_fluxes(dev(q), dev(q), dev(ru), dev(rv), dev(rw), cp.full((ny, nx), 9e4, cp.float32),
                     coord, 3000., 3000., 20., *bufs, msft=dev(msft), has_msf=True,
                     open_x=True, open_y=True, weno=True)
    high_x, high_z = cp.asnumpy(bufs[0] + bufs[1]), cp.asnumpy(bufs[4] + bufs[5])
    assert all(np.isfinite(cp.asnumpy(b)).all() for b in bufs)
    np.testing.assert_allclose(high_x[:, :, 1:-1], fx[:, :, 1:-1], rtol=0, atol=2e-6 * np.abs(fx).max())
    np.testing.assert_allclose(high_z[1:-1], fz[1:-1], rtol=0, atol=2e-6 * np.abs(fz).max())
    # An all-zero species (no rain yet) moves nothing and stays finite.
    zero = cp.zeros(q.shape, cp.float32)
    tend.fill(0)
    launch_flux_div_scalar(zero, dev(ru), dev(rv), dev(rw), tend, coord, 3000., 3000.,
                           open_x=True, open_y=True, msf=dev(msft), has_msf=True, spec=True, weno=True)
    assert not cp.asnumpy(tend).any()


def _state(cp, cfg):
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.state import init_at_rest
    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, lambda z: np.full_like(z, 300.), cfg.p_surf, cfg.ztop)
    state = init_at_rest(cfg, coord, base)
    block = np.zeros((cfg.nz, cfg.ny, cfg.nx), dtype=np.float32)
    block[2:5, 3:9, 6:12] = 1.
    for name, low, high in (("qv", .002, .012), ("qr", 0., 1e-3), ("nr", 0., 5e4)):
        getattr(state, name)[:] = cp.asarray(low + (high - low) * block, dtype=cp.float32)
    state.mup0[:] = state.mup
    return state


@pytest.mark.gpu
@pytest.mark.parametrize("option", [3, 4])
def test_a_block_carried_forty_steps_keeps_its_mass(option):
    """Both keep the carried mass of a field that never nears zero.  Rain and its
    number start at zero outside the block: the limited transport (4) keeps their
    mass too, while 3, like WRF's, can undershoot there and the moisture floor
    then adds a little."""
    cp = pytest.importorskip("cupy")
    from woof.core.moist import advance_scalars_stage
    cfg = _cfg(moist_adv_opt=option, scalar_adv_opt=option)
    state = _state(cp, cfg)
    names = ("qv", "qr", "nr")
    total = [float(getattr(state, name).astype(cp.float64).sum()) for name in names]
    mass = state.c1h[:, None, None] * state.mub2d[None] + state.c2h[:, None, None]
    ru = cp.zeros_like(state.u)
    ru[:, :, :-1] = 20. * mass
    ru[:, :, -1] = ru[:, :, 0]
    rv, ww = cp.zeros_like(state.v), cp.zeros_like(state.w)
    for _ in range(40):
        for name in names:
            getattr(state, name + "0")[:] = getattr(state, name)
        for dt_eff, final in ((cfg.dt / 3., False), (cfg.dt / 2., False), (cfg.dt, True)):
            advance_scalars_stage(state, cfg, ru, rv, ww, dt_eff=dt_eff, final=final)
    for name, before in zip(names, total):
        field = getattr(state, name)
        assert bool(cp.isfinite(field).all())
        assert float(field.min()) >= 0.
        after = float(field.astype(cp.float64).sum())
        if name == "qv" or option == 4:
            np.testing.assert_allclose(after, before, rtol=5e-6)
        else:
            assert before <= after < before * 1.01
    # The block has moved and kept most of its peak.
    assert float(state.qv.max()) > .01


@pytest.mark.gpu
@pytest.mark.parametrize("settings", [
    dict(moist_adv_opt=3, scalar_adv_opt=3), dict(moist_adv_opt=4, scalar_adv_opt=4),
    dict(diff_opt=2, km_opt=4, damp_opt=1, zdamp=4000.0, dampcoef=0.2)], ids=["weno", "weno-pd", "damping-layer"])
def test_a_step_on_tiles_writes_the_words_of_one_card(settings, monkeypatch):
    """The transport's reach and the damping layer's coefficients do not depend on how the grid is cut."""
    from types import SimpleNamespace
    from woof import numerics
    from woof.core import streaming
    from woof.core.dycore import step
    from tilestream import physics_inventory, test_join as join
    cp = pytest.importorskip("cupy")
    monkeypatch.setattr(numerics, "strict_promised", lambda: False)
    cfg = join.join_cfg(nx=96, ny=88, nz=29, rung="+YSU PBL", dt=3.0, run_seconds=180.0, **settings)
    first, _ = join.build_domain(cfg, warmup=0)
    last, _ = join.build_domain(cfg, seed=join.SEED + 1, warmup=0)
    edges = join.domain_boundaries(cfg, first, last, seconds=3600.0)
    states = []
    for _ in range(2):
        state, _ = join.build_domain(cfg, boundaries=edges, warmup=0)
        for _ in range(10):
            step(state, cfg, refl_10cm_due=False)
        states.append(state)
    whole, cut = states
    options = streaming.StreamingOptions(mode="on", tile_nx=24, tile_ny=32, nbuffers=1, store="host", max_redundancy=False)
    node = SimpleNamespace(parent=None, cfg=SimpleNamespace(grid_id=1))
    tiles = streaming.make_stepper(cut, cfg, options, build=streaming.prepared_domain_builder(node))
    streaming.make_stepper(whole, cfg, streaming.OFF)(whole, cfg, refl_10cm_due=False)
    tiles(cut, cfg, refl_10cm_due=False)
    cp.cuda.get_current_stream().synchronize()
    expected = physics_inventory.carrier_inventory(whole)
    assert [name for name, value in expected.items()
            if cp.asnumpy(value).tobytes() != np.asarray(tiles.store[name]).tobytes()] == []


def test_the_default_text_drops_the_strict_weno_branches():
    """The advection receipts patch the text the default compile runs; a strict branch that reader does not know stops
    their capture, and with it the receipts of this kernel text on every card."""
    from woof.core.kernels import module_source
    from woof.verify.advect_oracle import control_source

    for module in ("advection", "pd_advection", "pd_vertical_sl"):
        for variant in ("mutation", "wrf_flux", "wrf_flux_no_fma"):
            text = control_source(module, variant)
            assert text != module_source(module)
            assert not [line for line in text.splitlines() if line.lstrip().startswith("#") and "GPUWM_WRF_EXACT" in line]
