"""Particle sizes for the radiation tables (woof.core.ice_size) on the card: the shipped kernel and its twin, both
radiation codes on one ice cloud, the RTE+RRTMGP paths of every scheme, and ISHMAEL's radius."""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.core import ice_size

pytestmark = [pytest.mark.gpu, requires_gpu]
F = np.float32


@pytest.mark.parametrize("sw", [False, True])
@pytest.mark.parametrize("name", ["THOMPSON", "WSM", "WDM", "NSSL", "GODDARD", "P3", "ISHMAEL"])
def test_the_card_and_the_numpy_twin_agree(monkeypatch, name, sw):
    """Bit for bit; Goddard's snow goes through each library's own power."""
    import cupy as cp
    import test_rrtmg_legacy_prep_device as base
    from woof.core import rrtmg_legacy_device as dev, rrtmg_legacy_prep as ref
    monkeypatch.setattr(ref, "_PERFWAVE_DEVICE_XP", None)
    kw = base.synthetic(3000)
    for key, factor in (("re_ice", 3), ("re_snow", 4)):                  # past the end of the table as well
        kw[key] *= F(factor)
    kw["has_reqs"] = int(name not in ("P3", "ISHMAEL"))
    kw = {**base.side_kwargs(kw, sw), "cloud_sizes": getattr(ice_size, name)}
    host = (ref.swrad_prep_batch if sw else ref.lwrad_prep_batch)(**kw)
    sizes = kw.pop("cloud_sizes")
    card = (dev.swrad_prep_batch_device if sw else dev.lwrad_prep_batch_device)(**base.device_kwargs(kw), cloud_sizes=sizes)
    for key in ("ciwpmcl", "clwpmcl", "cswpmcl"):
        host[key] = host[key].transpose(1, 2, 0)
    for key in ("ciwpmcl", "clwpmcl", "cswpmcl", "reicmcl", "relqmcl", "resnmcl"):
        got = cp.asnumpy(card[key])
        if name == "GODDARD" and key in ("cswpmcl", "resnmcl"):
            assert got == pytest.approx(host[key], rel=1e-6), key
        else:
            assert np.array_equal(got, host[key]), key
        assert np.isfinite(got).all()
    assert float(cp.asnumpy(card["resnmcl"]).max()) <= 140.0


def adapter_call(engine, qi, qs, effi, effs, *, mp_physics=28, mynn=None):
    """Sunshine at the ground and outgoing longwave (W/m2) of one production adapter over the layers of a late-summer
    column with ice (kg/kg) and its radii (um) at 25 to 40 kPa.  ``mynn``: a version of MYNN that carries no cloud."""
    import cupy as cp
    from test_rrtmgp_subgrid_cloud_radii import _ETA, _P_TOP, _hot_afternoon_column
    plev, play, t, qv, dz = _hot_afternoon_column()
    nz, nx = play.size, len(qi)
    cloud = (play > 25000.0) & (play < 40000.0)
    es = 611.2 * np.exp(22.46 * (t - 273.15) / (t - 0.55))
    grid = lambda x, k=nz: cp.asarray(np.broadcast_to(np.asarray(x, F)[:, None, None], (k, 1, nx)).copy())
    inside = lambda values, outside=0.0: cp.asarray(np.where(cloud[:, None, None], np.asarray(values, F), F(outside)).astype(F))
    exner = (play / 1.0e5) ** (287.0 / 1004.0)
    dnw = np.diff(_ETA.astype(np.float64))
    dn = 0.5 * (dnw[1:] + dnw[:-1])
    fnm, fnp = np.zeros(nz, F), np.zeros(nz, F)
    fnp[1:], fnm[1:] = 0.5 * dnw[1:] / dn, 0.5 * dnw[:-1] / dn
    zero = cp.zeros((nz, 1, nx), cp.float32)
    state = SimpleNamespace(
        elapsed_seconds=600.0, qv=grid(np.where(cloud, 1.02 * 0.622 * es / (play - es), qv)), qc=zero, qr=zero, qg=zero,
        qi=inside(qi), qs=inside(qs), effc=cp.full_like(zero, 2.49), effi=inside(effi, 4.99), effs=inside(effs, 9.99),
        fnm=cp.asarray(fnm), fnp=cp.asarray(fnp), p_top=F(_P_TOP), physics=None)
    atmosphere = dict(pressure=grid(play), p_interface=grid(plev, nz + 1), temperature=grid(t), theta=grid(t / exner),
                      exner=grid(exner), dz=grid(dz), z_interface=grid(np.concatenate([[0.0], np.cumsum(dz)]), nz + 1),
                      qv=state.qv, qc=state.qc, qi=state.qi)
    plane = lambda value: cp.full((1, nx), value, cp.float32)
    fields = dict(tsk=plane(305.0), albedo=plane(0.17), emiss=plane(0.95), xland=plane(1.0), xice=plane(0.0), snow=plane(0.0))
    if mynn:
        fields.update({name: zero for name in ("qc_bl", "qi_bl", "cldfra_bl")})
    if engine == "rte":
        from woof.core.rrtmgp import RRTMGPRadiation as Radiation
        adapter = Radiation(datetime(2026, 8, 27, 20), plane(34.21), plane(-118.49))
    else:
        from woof.core.rrtmg_legacy import RRTMGLegacyRadiation as Radiation
        adapter = Radiation(datetime(2026, 8, 27, 20), plane(34.21), plane(-118.49), p_top=_P_TOP)
    result = adapter(atmosphere=atmosphere, fields=fields, state=state, cfg=SimpleNamespace(
        mp_physics=mp_physics, dt=60.0, radt=12.0, radt_minutes=12.0, bl_pbl_physics=5 if mynn else 1, icloud_bl=int(bool(mynn)), icloud=1,
        sf_surface_physics=2, use_theta_m=0, bl_mynn_version=mynn or "wrf_461"))
    return cp.asnumpy(result.swdown).ravel(), cp.asnumpy(result.olr).ravel()


def test_both_radiation_codes_see_one_ice_cloud(monkeypatch):
    """Ice alone, snow alone, both, and snow in large flakes: the heat they let out is the same in the legacy code and in
    RTE+RRTMGP once both read the sizes.  (Sunshine stays 60 to 100 W/m2 apart: the crystals of Fu's table send more light
    forward, asymmetry 0.79 to 0.83 against 0.75, and that is the tables' own.)"""
    qi, qs = [6e-5, 0.0, 4e-5, 0.0], [0.0, 1.5e-4, 1e-4, 4e-4]
    effi, effs = [40.0, 4.99, 35.0, 4.99], [9.99, 120.0, 90.0, 350.0]
    apart = {}
    for on in (False, True):
        monkeypatch.setattr(ice_size, "enabled", lambda cfg, on=on: on)
        (sw, lw), (sw2, lw2) = (adapter_call(e, qi, qs, effi, effs) for e in ("legacy", "rte"))
        print(on, "legacy", sw.round(1), lw.round(1), "rte", sw2.round(1), lw2.round(1))
        apart[on] = np.abs(sw - sw2), np.abs(lw - lw2)
    assert apart[False][1].max() > 20.0
    assert apart[True][1].max() < 3.0


def paths(microphysics, sizes, qc, qi, qs, **radii):
    import cupy as cp
    from woof.core import rrtmgp
    line = lambda x: cp.asarray(np.asarray(x, F)[:, None])
    n = len(qc)
    plev = cp.asarray(np.tile(np.array([[30000.0, 25000.0]], F), (n, 1)))
    out = rrtmgp.hydrometeor_paths(plev, line(qc), None, line(qi), line(qs), microphysics=microphysics, sizes=sizes,
                                   **{k: line(v) for k, v in radii.items()})
    return [cp.asnumpy(getattr(out, name)).ravel() for name in ("clwp", "ciwp", "reliq", "dgice")]


@pytest.mark.parametrize("scheme, mp_physics", [("thompson", 28), ("wsm6", 6), ("nssl", 18), ("p3", 50), ("cam-mg", 11),
                                                ("morrison", 10), ("milbrandt2", 9), ("nssl1", 18)])
def test_the_paths_of_rrtmgp_keep_the_area(scheme, mp_physics):
    """Twice the area of the droplets (3/2 path/r) and of the ice (3/2 path/(density r)) is the scheme's own."""
    sizes = ice_size.row(mp_physics)
    qc, qi, qs = [2e-5, 3e-5, 1e-5], [3e-5, 2e-5, 1e-5], [1e-5, 1e-4, 1e-3]
    rc, ri, rs = np.array([9.0, 14.0, 30.0]), np.array([20.0, 60.0, 130.0]), np.array([72.0, 100.0, 300.0])
    grams = 5000.0 / 9.80665 * 1000.0
    area = lambda r_ice, r_snow: grams * (np.array(qi) / r_ice + np.array(qs) / r_snow)
    if scheme == "p3":
        qs = [0.0, 0.0, 0.0]
        got = paths(scheme, sizes, qc, qi, qs, effc=rc, effi=ri)
        want = area(ri, 1.0)
    elif scheme in ("thompson", "wsm6", "nssl"):
        got = paths(scheme, sizes, qc, qi, qs, effc=rc, effi=ri, effs=rs)
        want = area(ri, rs)
    elif scheme == "cam-mg":
        got = paths(scheme, sizes, qc, qi, qs, effc=rc, effi=ri, tlay=[230.0] * 3)
        want = area(ri * 500 / 917, ri * 500 / 917)
    elif scheme == "nssl1":
        got = paths(scheme, sizes, qc, qi, qs, effc=rc, effi=ri)
        want = area(ice_size.TABLE_RADIUS * ri, ice_size.TABLE_RADIUS * ri)
    elif scheme == "morrison":
        got = paths(scheme, sizes, qc, qi, qs, effc=rc, effr=rc, effi=ri, effs=rs, play=[27500.0] * 3, tlay=[230.0] * 3,
                    nc=[3e8] * 3, nr=[0.0] * 3, ni=[1e5] * 3, ns=[1e3] * 3)
        want = area(ri * 500 / 917, rs * 100 / 917)
    else:
        from woof.core.milbrandt2_constants import CONSTANTS
        ni, ns, nc = np.full(3, 1e5), np.full(3, 1e3), np.full(3, 1e8)
        r = lambda q, n, icex, power: 1.5e6 * (np.array(q) * float(icex) / n) ** power
        got = paths(scheme, sizes, qc, qi, qs, nc=nc, ni=ni, ns=ns)
        want = area(ice_size.solid(np, r(qi, ni, CONSTANTS["icexi9"], 1 / 3), sizes.ice),
                    ice_size.solid(np, r(qs, ns, CONSTANTS["iGS20"], float(CONSTANTS["idms"])), sizes.snow))
        rc = None
    clwp, ciwp, reliq, diameter = got
    assert 2.0 * ciwp / diameter == pytest.approx(want, rel=2e-4)
    assert diameter.min() >= 10.0 and diameter.max() <= 180.0
    if rc is not None:
        assert clwp / reliq == pytest.approx(grams * np.array(qc) / rc, rel=2e-4)


def test_ishmael_hands_over_solid_ice(tmp_path, monkeypatch):
    """The three categories have densities of their own inside the kernel.  Its other words stay bit for bit."""
    import cupy as cp
    from woof.core import microphysics
    from woof.physics_registry import consumer_row_for_selector
    from test_mp_spec_zone_ring import _square_moist_state
    row = consumer_row_for_selector("microphysics", "native_column", 55)
    kept = {}
    for on in (False, True):
        monkeypatch.setattr(ice_size, "enabled", lambda cfg, on=on: on)
        state, cfg = _square_moist_state(ny=8, nx=9, nz=12, mp=55, dt=12, specified=False)
        for habit, tag in enumerate(("", "2", "3"), 1):          # the first habit alone in four rows, all three in five
            for name, value in (("qi", 2e-5), ("ni", 1e5), ("qvoli", 2.4e-8), ("qaoli", 2.2e-8)):
                getattr(state, name + tag)[6:, :, 0 if habit == 1 else 4:] = np.float32(value * habit)
        microphysics.apply(state, cfg, 12)
        kept[on] = ({n: cp.asnumpy(getattr(state, n)) for n in row["transport"]}, cp.asnumpy(state.effi),
                    [cp.asnumpy(state.scratch(state.p.shape, f"native_column_rhobar{i}")) for i in (1, 2, 3)])
    for name in kept[False][0]:
        assert np.array_equal(kept[False][0][name], kept[True][0][name]), name
    masses, mean, density = kept[False]
    solid = kept[True][1]
    alone = (masses["qi"] > 1e-8) & (masses["qi2"] + masses["qi3"] < 1e-5 * masses["qi"]) & (mean > 5.5) & (solid > 5.2)
    assert alone.sum() > 60 and density[0][alone].min() < 100.0 < 900.0 < density[0][alone].max()
    assert solid[alone] == pytest.approx((mean * density[0] / 917.0)[alone], rel=0.02)
