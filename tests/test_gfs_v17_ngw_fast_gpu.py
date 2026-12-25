# SPDX-License-Identifier: Apache-2.0
"""The fast non-orographic gravity-wave drag of gfs_v17 against the binary64 kernel, on the same columns.

Breakage this prevents: the fast kernel had its own form of the launch flux.  Rain, which the scheme takes in metres
per step, was turned into metres per day before it met limits written for a step, its share did not grow towards the
equator, and the southern flux fell off over 18 degrees of latitude where NOAA has 23.  Columns with rain launched 0.27
to 2 times the flux.  And the closing diffusion multiplied the whole temperature by 1/dt and by dt, which in binary32
is not one: every column was warmed, or at other time steps cooled.
"""
import numpy as np
import pytest

LEVS = 55


def _columns(nc=640, dt=360.0):
    rng = np.random.default_rng(7)
    zi = np.concatenate([[0.0], np.cumsum(np.geomspace(40.0, 3200.0, LEVS))])
    zi *= 60.0e3 / zi[-1]
    zi = np.repeat(zi[:, None], nc, 1)
    zl = 0.5 * (zi[1:] + zi[:-1])
    lat = np.linspace(-89.0, 89.0, nc)
    ts = 300.0 - 45.0 * np.sin(np.radians(lat)) ** 2
    t = np.maximum(ts - 6.5e-3 * zl, 205.0 + 1.0e-3 * np.maximum(zl - 20.0e3, 0.0))
    p = np.empty((LEVS + 1, nc)); p[0] = 1.0e5
    for k in range(LEVS):
        p[k + 1] = p[k] * np.exp(-9.80665 * (zi[k + 1] - zi[k]) / (287.05 * t[k]))
    pl = np.sqrt(p[1:] * p[:-1])
    jet = 35.0 * np.exp(-((zl - 11.0e3) / 6.0e3) ** 2) + 30.0 * np.exp(-((zl - 50.0e3) / 15.0e3) ** 2)
    u = jet * np.sin(2.0 * np.radians(np.abs(lat))) + rng.normal(0.0, 2.0, (LEVS, nc))
    v = 5.0 * np.sin(zl / 9.0e3) + rng.normal(0.0, 1.5, (LEVS, nc))
    # metres in one step: a third dry, the rest from drizzle to 100 mm a day
    rain = np.where(rng.random(nc) < 0.33, 0.0, 10.0 ** rng.uniform(-6.5, -3.4, nc))
    return dict(u=u, v=v, t=t, q=np.full_like(t, 1.0e-3) * np.exp(-zl / 2500.0), prsl=pl, prslk=(pl / 1.0e5) ** 0.2857,
                phil=9.80665 * zl, prsi=p, phii=9.80665 * zi, xlat_d=lat, sinlat=np.sin(np.radians(lat)), rain=rain)


def _run(cp, columns, dt, fast):
    from woof.core import gfs_v17_fast_kernels as fk, ugwpv1_gsldrag as U
    real = np.float32 if fast else np.float64
    settings = U.GfsV17DragSettings()
    zu = columns["phii"][1:, 0] / 9.80665
    tables = U.ngw_tables(zu, settings)
    nc = columns["u"].shape[1]
    # both start from the same binary32 numbers
    c = {k: cp.asarray(np.ascontiguousarray(v.astype(np.float32).astype(real))) for k, v in columns.items()}
    d = {k: cp.asarray(getattr(tables, k).astype(real)) for k in ("constants", "zci", "zdci", "zcosang", "zsinang", "kvg", "kion")}
    out = {k: cp.zeros((LEVS, nc), real) for k in ("du", "dv", "dt", "kdis")}
    out.update({k: cp.zeros(nc, real) for k in ("zngw", "tau")})
    nwav, nazd, lp = len(tables.zci), len(tables.zcosang), LEVS + 2
    nthr = nc
    scr = cp.zeros((U.NGW_ARRAYS * lp + 4 * nazd * lp + 3 * nwav * nazd) * (nthr + 32), real)
    if fast:
        kernel = fk._ugwp_fast_modules()[0].get_function("gfs_ugwpv1_ngw_fast25")
        zl, zi = c["phil"], c["phii"]
    else:
        kernel = U._kernel("gfs_ugwpv1_ngw", "double")
        zl, zi = c["phil"] * tables.named["rgrav"], c["phii"] * tables.named["rgrav"]
    kernel(((nthr + 127) // 128,), (128,), (
        np.int32(nc), np.int32(LEVS), np.int32(nthr), np.int32(nwav), np.int32(nazd),
        c["u"], c["v"], c["t"], c["q"], c["prsl"], c["prslk"], zl, c["prsi"], zi, c["xlat_d"], c["sinlat"], c["rain"],
        d["zci"], d["zdci"], d["zcosang"], d["zsinang"], d["kvg"], d["kion"], real(dt), d["constants"],
        out["du"], out["dv"], out["dt"], out["kdis"], out["zngw"], out["tau"], scr))
    return {k: cp.asnumpy(v).astype(np.float64) for k, v in out.items()}


@pytest.mark.gpu
def test_the_launch_flux_is_noaas():
    cp = pytest.importorskip("cupy")
    columns = _columns()
    ref, fast = _run(cp, columns, 360.0, False), _run(cp, columns, 360.0, True)
    ratio = fast["tau"] / ref["tau"]
    wet = (columns["rain"] > 1.0e-5) & (np.abs(columns["xlat_d"]) < 41.0)
    assert wet.sum() > 100 and ref["tau"].min() > 0.0
    assert np.abs(ratio - 1.0).max() < 2.0e-6, (float(ratio.min()), float(ratio.max()))


@pytest.mark.gpu
@pytest.mark.parametrize("dt", [60.0, 90.0, 360.0])
def test_the_diffusion_does_not_warm_or_cool_the_column(dt):
    cp = pytest.importorskip("cupy")
    columns = _columns()
    columns["rain"][:] = 0.0          # the launch flux is not under test here
    ref, fast = _run(cp, columns, dt, False), _run(cp, columns, dt, True)
    south = columns["xlat_d"] > -31.0
    shift = (fast["dt"] - ref["dt"])[:, south].sum(0)
    size = np.abs(ref["dt"])[:, south].sum(0).mean()
    up = float((shift > 0).mean())
    assert abs(shift.mean()) < 0.01 * size, (float(shift.mean() / size), up)
    assert 0.02 < up < 0.98, up
    for name in ("du", "dv"):
        err = np.sqrt(np.mean((fast[name] - ref[name])[:, south] ** 2) / np.mean(ref[name][:, south] ** 2))
        assert err < 3.0e-3, (name, float(err))
