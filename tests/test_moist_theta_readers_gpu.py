"""What reads temperature off a run gives the same answer whichever theta the run carries.

WHAT BREAKAGE THIS PREVENTS (gate law): under ``use_theta_m = 1`` the prognostic is theta * (1 + Rv/Rd * qv) and
``thp`` is that less the run's own base profile.  Radar heating added its dry rate to the moist variable and dropped the
vapour change of the same step; observation and surface analysis nudging compared moist theta with observed theta (about 3 K
at 10 g/kg); trajectories took ``thp + 300`` for theta, off by the base profile on met_em and GRIB starts.
Each test builds one atmosphere twice, dry and moist carried, and asks both for the same numbers.
"""
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]
RATIO = np.float32(461.6 / 287.0)


def _twins(**kw):
    """(dry, moist, cfg): the same cloudy column state, carried as theta and as moist theta."""
    import cupy as cp
    from test_radar_tten_forcing import _moist_state
    dry, cfg = _moist_state(**kw)
    moist, _ = _moist_state(**kw)
    base = moist.thb[:, None, None] if moist.thb.ndim == 1 else moist.thb
    moist.thp[...] = (base + dry.thp) * (np.float32(1) + RATIO * dry.qv) - base
    moist.use_theta_m = 1
    assert float(cp.abs(moist.total_theta() - dry.total_theta()).max()) < 1e-4
    return dry, moist, cfg


def _condense(state, heat, dq):
    """One step of a scheme by hand: ``heat`` K of dry theta and ``dq`` of vapour, in whichever theta it carries."""
    base = state.thb[:, None, None] if state.thb.ndim == 1 else state.thb
    theta = state.total_theta() + heat
    state.qv += dq
    factor = (np.float32(1) + RATIO * state.qv) if getattr(state, "use_theta_m", 0) else np.float32(1)
    state.thp[...] = theta * factor - base


def test_radar_heating_replaces_the_same_dry_heating():
    import cupy as cp
    from woof.da import radar_tten
    dry, moist, cfg = _twins(specified=True)
    rng = np.random.default_rng(2)
    slot = np.where(rng.random(dry.thp.shape) < 0.5, rng.uniform(-0.004, 0.01, dry.thp.shape), -20.0).astype(np.float32)
    before = dry.total_theta().copy()
    for state in (dry, moist):
        forcing = radar_tten.RadarTtenForcing([cp.asarray(slot)], [15.0])
        forcing.before_microphysics(state, cfg, cfg.dt)
        _condense(state, np.float32(2.5), np.float32(-1.0e-3))
        left = state.thp.copy()
        forcing.after_microphysics(state, cfg, cfg.dt, ring_width=1)
        covered = cp.zeros(slot.shape, bool)
        covered[:-1, 1:-1, 1:-1] = cp.asarray(slot)[:-1, 1:-1, 1:-1] >= -1.0
        cp.testing.assert_array_equal(state.thp[~covered], left[~covered])
        want = before + cp.asarray(slot) * np.float32(cfg.dt)
        assert float(cp.abs(state.total_theta() - want)[covered].max()) < 2e-4
    assert float(cp.abs(moist.total_theta() - dry.total_theta()).max()) < 2e-4


def test_latent_heat_nudging_and_its_background_are_dry():
    import cupy as cp
    from woof.da import radar_tten
    dry, moist, cfg = _twins()
    nz, ny, nx = dry.thp.shape
    ref = cp.full(dry.thp.shape, np.float32(35.0))
    out = []
    start = dry.total_theta().copy()
    for state in (dry, moist):
        cp.testing.assert_allclose(radar_tten.background_from_state(state)["theta"], start, atol=1e-4)
        nudging = radar_tten.build_nudging(state, [ref], (60.0,))
        nudging.before_microphysics(state, cfg, cfg.dt)
        _condense(state, np.float32(0.5), np.float32(-2.0e-4))
        state.scratch((ny, nx), "mp_rainncv")[...] = np.float32(2.0 * cfg.dt / 3600.0)
        nudging.after_microphysics(state, cfg, cfg.dt)
        out.append((state.total_theta().copy(), state.qv.copy(), nudging.receipt()))
    assert out[0][2]["point_steps_nudged_up"] + out[0][2]["point_steps_nudged_down"] > 0
    assert float(cp.abs(out[0][0] - out[1][0]).max()) < 5e-4
    cp.testing.assert_allclose(out[0][1], out[1][1], rtol=1e-4)


def test_observation_nudging_packs_dry_theta_and_converts_its_tendency():
    import cupy as cp
    import woof.fddaobs.forecast as forecast
    from woof.core.theta_m_physics import _kernel
    here = Path(forecast.__file__)
    source = "\n".join(here.with_name(n).read_text() for n in ("kernels.cu", "forecast.cu", "theta_m.cu"))
    module = cp.RawModule(code=source, options=("--std=c++17",))
    nz, ny, nx = 5, 4, 6
    rng = np.random.default_rng(4)
    f32 = lambda shape, lo, hi: cp.asarray(rng.uniform(lo, hi, shape), cp.float32)
    qv = f32((nz, ny, nx), 1e-3, 1.8e-2)
    theta = f32((nz, ny, nx), 292., 312.)
    thb = cp.asarray(np.linspace(291., 330., nz), cp.float32)
    plane = {name: f32((ny, nx), lo, hi) for name, lo, hi in (
        ("ht", 0, 500), ("mub", 9e4, 9.1e4), ("mup", -50, 50), ("msft", 1, 1), ("u10", 2, 4), ("v10", 2, 4),
        ("th2", 290, 310), ("regime", 4, 4), ("pblh", 300, 800))}
    u, v = f32((nz, ny, nx + 1), 2, 8), f32((nz, ny + 1, nx), 2, 8)
    p, pb = f32((nz, ny, nx), 7e4, 9.9e4), cp.asarray(np.linspace(9.9e4, 7e4, nz), cp.float32)
    ph, phb = cp.zeros((nz + 1, ny, nx), cp.float32), cp.arange(nz + 1, dtype=cp.float32) * 981
    msfu, msfv = cp.ones((ny, nx + 1), cp.float32), cp.ones((ny + 1, nx), cp.float32)
    kpbl = cp.ones((ny, nx), cp.int32)
    nxy, volume = (nx + 1) * (ny + 1), (nx + 1) * (ny + 1) * nz
    grid = ((volume + 127) // 128,)
    frame = cp.zeros(32, cp.uint8)
    frame.view("i4")[3] = 0

    def pack(thp, moist):
        vol = {n: cp.zeros(volume, cp.float32) for n in ("ub", "vb", "tb", "qv", "pb", "pp", "z", "au", "av", "at", "aq")}
        flat = {n: cp.zeros(nxy, cp.float32) for n in ("ur", "vr", "tr", "mu", "muu", "muv", "mx", "my", "mux", "muy",
                                                       "vx", "vy", "ht", "rg", "pbl")}
        kp = cp.zeros(nxy, cp.int32)
        module.get_function("fddaobs_pack")(grid, (128,), (
            u, v, thp, thb, qv, p, pb, p, ph, phb, plane["ht"], plane["mub"], plane["mup"], plane["msft"], msfu, msfv,
            plane["u10"], plane["v10"], plane["th2"], plane["regime"], plane["pblh"], kpbl,
            *(vol[n] for n in ("ub", "vb", "tb", "qv", "pb", "pp", "z")), flat["ur"], flat["vr"], flat["tr"],
            *(flat[n] for n in ("mu", "muu", "muv", "mx", "my", "mux", "muy", "vx", "vy", "ht", "rg", "pbl")), kp,
            *(vol[n] for n in ("au", "av", "at", "aq")),
            *(np.int32(n) for n in (nx, ny, nz, 0, 0, 0, 0, 1, 1, 5)), frame))
        if moist:
            module.get_function("fddaobs_dry_theta")(grid, (128,), (
                vol["tb"], vol["qv"], flat["tr"], np.int32(nx), np.int32(ny), np.int32(nz), np.int32(5), frame))
        return vol, flat

    base = thb[:, None, None]
    dry, dry_flat = pack(theta - base, False)
    wet, wet_flat = pack(theta * (np.float32(1) + RATIO * qv) - base, True)
    assert float(cp.abs(dry["tb"]).max()) > 1
    cp.testing.assert_allclose(wet["tb"], dry["tb"], atol=2e-4)
    cp.testing.assert_allclose(wet_flat["tr"], dry_flat["tr"], rtol=1e-6)

    at, aq = f32((volume,), -20, 20), f32((volume,), -2e-2, 2e-2)
    want = at.copy()
    _kernel("physics_tendency")((dry["tb"] + 300) * (np.float32(1) + RATIO * dry["qv"]), dry["qv"], aq, RATIO, want)
    module.get_function("fddaobs_moist_tendency")(grid, (128,), (at, aq, dry["tb"], dry["qv"], np.int32(volume)))
    cp.testing.assert_allclose(at, want, rtol=1e-5, atol=1e-4)


def test_surface_analysis_nudging_reads_dry_theta(monkeypatch, tmp_path):
    import cupy as cp
    from test_surface_fdda_gpu import fixture
    make, owner = fixture(monkeypatch, tmp_path)
    dry, moist = make(), make()
    dry.thb[:] = moist.thb[:] = cp.asarray(np.linspace(296, 310, dry.thb.size), cp.float32)
    moist.thp[...] = (moist.thb[:, None, None] + moist.thp) * (np.float32(1) + RATIO * moist.qv) - moist.thb[:, None, None]
    moist.use_theta_m = 1
    a, b = owner(dry), owner(moist)
    for name in ("theta", "temperature", "tendencies"):
        cp.testing.assert_allclose(b.fields[name], a.fields[name], atol=2e-4, rtol=1e-5)


def test_trajectories_sample_theta_whatever_the_base_profile():
    import cupy as cp
    from woof.core.trajectory import _launch
    nz, ny, nx = 4, 5, 6
    thb = cp.asarray(np.linspace(290., 330., nz), cp.float32)
    shape = (nz, ny, nx)
    ramp = cp.asarray(np.arange(nz * ny * nx).reshape(shape) * 0.01, cp.float32)
    qv, p = cp.full(shape, np.float32(0.01)), cp.full(shape, np.float32(8.0e4))
    theta = thb[:, None, None] + ramp
    moist = theta * (np.float32(1) + RATIO * qv)
    dry_thp, moist_thp = cp.ascontiguousarray(theta - thb[:, None, None]), cp.ascontiguousarray(moist - thb[:, None, None])
    rows = [(dry_thp, thb, p, 8), (dry_thp, thb, p, 10), (moist_thp, thb, p, 10), (moist_thp, thb, qv, 11)]
    ptrs = cp.asarray([a.data.ptr for row in rows for a in row[:3]], cp.uint64)
    desc = cp.asarray([[kind, nx, ny, 1] for *_, kind in rows], cp.int32)
    coords = cp.asarray([[3.], [2.], [2.], [0.], [0.]], cp.float32)
    out = cp.zeros(5 + len(rows), cp.float32)
    ones = cp.ones(len(rows), cp.int32)
    _launch("trajectory_sample", 5 + len(rows), (coords, np.int32(1), np.int32(1), ptrs, desc, ones, ones, out, np.int32(0),
                                                 np.int32(len(rows)), np.int32(nx), np.int32(ny), np.int32(nz)))
    at = (1, 1, 2)
    want = [float(theta[at]) * (0.8 ** (287. / 1004.5)), float(theta[at]) - 300, float(moist[at]) - 300, float(theta[at]) - 300]
    np.testing.assert_allclose(cp.asnumpy(out[5:]), want, atol=2e-3)
