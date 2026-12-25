"""GFS v17's phase-one order (RunConfig physics_order = "gfs_v17"; woof.core.gfs_physics_order).

THE BREAKAGE THIS FILE PREVENTS: suite gfs_v17 names GFS v17's order, in which deep convection
reads the step-start state advanced by the summed radiation + boundary-layer + drag rates and
shallow convection reads that advanced again by deep convection's (GFS_typedefs.F90 3577-3587,
tend_opt_* defaults).  If the hook stops reaching the schemes, gfs_v17 silently runs WRF's
process split and its receipt still says GFS.  And if the hook leaks into the default order,
every existing suite's forecast moves.  Both are checked on a bound driver with the real PBL.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu

cp = pytest.importorskip("cupy")

_BASE = dict(nx=6, ny=5, nz=30, dx=12000.0, dy=12000.0, ztop=18000.0, dt=120.0,
             run_seconds=0.0, moist=True, mp_physics=10, bldt=0.0, cu_physics=3,
             cu_gf_version="wrf_461", cudt_minutes=0.0, bl_pbl_physics=1,
             sf_sfclay_physics=91, shcu_physics=4,
             # The rates a scheme hands back are read as they are: the default recounts its vapour over dry air.
             cumulus_dry_mass_coupling=False)


def _driver(cfg):
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.moist import init_moist_balanced
    from woof.core.physics import DECLARED_CONSTANT_GLW_WM2, initialize_physics

    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, lambda z: 296.0 + 0.004 * np.asarray(z),
                           p_surf=cfg.p_surf, ztop=cfg.ztop)
    state = init_moist_balanced(cfg, coord, base,
                                lambda z: 0.018 * np.exp(-np.asarray(z) / 3500.0))
    # Wind shear, so the PBL's momentum rates are not zero.
    nz = state.u.shape[0]
    state.u[...] = cp.asarray(np.linspace(2.0, 25.0, nz, dtype=np.float32)[:, None, None])
    driver = initialize_physics(state, cfg, landmask=1.0, tsk=305.0,
                                glw=DECLARED_CONSTANT_GLW_WM2, swdown=0.0)
    return state, driver


class _Recorder:
    """A cumulus scheme that records the atmosphere it is handed and returns fixed rates."""

    def __init__(self, shape):
        self.seen = None
        self.rth = cp.full(shape, 2.0e-4, dtype=cp.float32)
        self.rqv = cp.full(shape, -1.0e-7, dtype=cp.float32)

    def __call__(self, *, atmosphere, fields, state, cfg):
        from woof.core.physics import CumulusResult

        self.seen = {k: v.copy() for k, v in atmosphere.items() if hasattr(v, "copy")}
        return CumulusResult(rthcuten=self.rth, rqvcuten=self.rqv)


def _run(order, monkeypatch):
    from woof.config import RunConfig, validate_run_config
    import woof.core.shallow_runtime as shallow_runtime

    cfg = validate_run_config(RunConfig(**_BASE, physics_order=order))
    state, driver = _driver(cfg)
    recorder = _Recorder(state.p.shape)
    driver.cumulus_callable = recorder
    # A held radiative heating, so the radiation term of GFS's running sum is exercised.
    driver.rthratenlw[...] = cp.float32(-3.0e-5)
    driver.rthratensw[...] = cp.float32(1.0e-5)
    pbl_rates = {}
    couple = driver._couple_pbl_slot

    def couple_and_keep(cfg_, rates, *args, **kwargs):
        out = couple(cfg_, rates, *args, **kwargs)
        pbl_rates.update({k: v.copy() for k, v in rates.items() if hasattr(v, "copy")})
        return out

    driver._couple_pbl_slot = couple_and_keep
    shallow_seen = {}

    def shallow_record(drv, atmosphere, state_, cfg_):
        shallow_seen.update({k: v.copy() for k, v in atmosphere.items() if hasattr(v, "copy")})

    monkeypatch.setattr(shallow_runtime, "before_compose", shallow_record)
    driver.compute(state, cfg)
    assert driver.call_counts["ysu"] == 1 and driver.call_counts["cumulus"] == 1
    return cfg, recorder, pbl_rates, shallow_seen


def _close(a, b):
    a = cp.asnumpy(a).astype(np.float64)
    b = cp.asnumpy(b).astype(np.float64)
    # One float32 rounding of the sum and one of the product with exner.
    return np.allclose(a, b, rtol=2.0e-7, atol=0.0) or float(np.max(np.abs(a - b))) <= \
        4.0 * float(np.spacing(np.float32(np.max(np.abs(b)))))


@pytest.mark.gpu
@requires_gpu
def test_gfs_v17_deep_convection_reads_the_state_after_radiation_pbl_and_drag(monkeypatch):
    cfg, wrf, wrf_rates, wrf_shallow = _run("wrf", monkeypatch)
    cfg, gfs, gfs_rates, gfs_shallow = _run("gfs_v17", monkeypatch)
    dt = float(cfg.dt)
    start = wrf.seen
    # Both arms start from the same state through the same deterministic schemes, so the WRF arm's
    # cumulus input is the GFS arm's step start.
    # The PBL really moved something, or the comparison below measures nothing.
    assert float(cp.max(cp.abs(gfs_rates["dtheta"]))) > 0.0
    assert float(cp.max(cp.abs(gfs_rates["du"]))) > 0.0
    rad = cp.float32(-3.0e-5) + cp.float32(1.0e-5)
    want_theta = start["theta"] + cp.float32(dt) * (gfs_rates["dtheta"] + rad)
    assert _close(gfs.seen["theta"], want_theta)
    assert _close(gfs.seen["temperature"], want_theta * start["exner"])
    assert _close(gfs.seen["qv"], start["qv"] + cp.float32(dt) * gfs_rates["dqv"])
    assert _close(gfs.seen["u"], start["u"] + cp.float32(dt) * gfs_rates["du"])
    assert _close(gfs.seen["v"], start["v"] + cp.float32(dt) * gfs_rates["dv"])
    # Pressure, exner, density and depths stay the step start's, as GFS keeps prsl/prslk/del.
    for key in ("pressure", "exner", "rho", "dz", "p_interface"):
        assert np.array_equal(cp.asnumpy(gfs.seen[key]), cp.asnumpy(start[key])), key
    # Shallow convection reads deep convection's input advanced by deep convection's rates.
    want_shallow = gfs.seen["theta"] + cp.float32(dt) * gfs.rth
    assert _close(gfs_shallow["theta"], want_shallow)
    assert _close(gfs_shallow["qv"], gfs.seen["qv"] + cp.float32(dt) * gfs.rqv)


@pytest.mark.gpu
@requires_gpu
def test_the_default_order_hands_every_scheme_the_step_start(monkeypatch):
    cfg, wrf, rates, shallow = _run("wrf", monkeypatch)
    for key in ("theta", "temperature", "qv", "u", "v"):
        assert np.array_equal(cp.asnumpy(wrf.seen[key]), cp.asnumpy(shallow[key])), key


def test_an_unknown_order_is_refused():
    from woof.config import RunConfig, validate_run_config

    with pytest.raises(ValueError, match="physics_order"):
        validate_run_config(RunConfig(**_BASE, physics_order="gfs"))
