"""Tests of writer_limits.limit_change on made-up columns, numpy and netCDF4 only (runs without a card)."""
import itertools

import netCDF4 as nc
import numpy as np
try:
    from woof_rda.engines.fourdvar.writer_limits import CRYSTALS_PER_M3, RV_RD, limit_change
except ImportError:
    from writer_limits import CRYSTALS_PER_M3, RV_RD, limit_change

NC, NZ, NE = 12, 20, 15
RNG = np.random.default_rng(4)
C0, C1 = RNG.integers(0, NC, NE), RNG.integers(0, NC, NE)
DZW, ZZ = np.full(NZ, 500.0), np.linspace(1.0, 0.9, NZ)[None]
KW = dict(cell0=C0, cell1=C1, share0=np.full(NE, 0.5), share1=np.full(NE, 0.5), edge_free=np.arange(NE) > 1, dzw=DZW, zz=np.broadcast_to(ZZ, (NC, NZ)))


def fields():
    rho = np.exp(-np.arange(NZ) * 0.05)[None] * (1 + 0.01 * RNG.random((NC, NZ)))
    one = np.ones((NC, NZ))
    return dict(rho=rho, rho_zz=rho / ZZ, theta=300 + 5.0 * np.arange(NZ)[None] * one, qv=0.012 * rho, w=np.zeros((NC, NZ + 1)), u=3.0 * np.ones((NE, NZ)),
                ni=1.2e7 * one, nr=1e4 * one, qr=0.001 * one, qs=0.001 * one, qg=0.012 * one, ng=500.0 * one, volg=1.5e-5 * one)


COUNT = itertools.count()


def dataset(f):
    d = nc.Dataset(f"limits-{next(COUNT)}.nc", "w", diskless=True)
    for n, k in dict(Time=1, c=NC, e=NE, z=NZ, zp=NZ + 1).items():
        d.createDimension(n, k)
    for n, v in f.items():
        d.createVariable(n, "f4", ("Time", "e" if v.shape[0] == NE else "c", "zp" if v.shape[1] == NZ + 1 else "z"))[0] = v
    return d


g = lambda d, n: np.asarray(d[n][0], np.float64)
density_times_warmth = lambda d: g(d, "rho") * g(d, "theta") * (1 + RV_RD * g(d, "qv"))        # the pressure depends on this alone


def test_no_change_leaves_the_forecast_alone():
    f = fields(); have, an = dataset(f), dataset(f)
    done = limit_change(have, an, **KW)
    assert not any(done.values())
    for n in f:
        np.testing.assert_allclose(g(an, n), g(have, n), rtol=3e-7, atol=1e-12, err_msg=n)


def test_a_limited_change_keeps_pressure_and_the_flow_through_each_edge():
    f = fields(); have = dataset(f); h = {k: v.copy() for k, v in f.items()}
    h["theta"][3, 5:12] += 12.0; h["qv"][3, 5:12] += 0.004; h["qv"][4, :6] += 0.008
    keep = f["theta"] * (1 + RV_RD * f["qv"]) / (h["theta"] * (1 + RV_RD * h["qv"])); h["rho"] *= keep; h["rho_zz"] *= keep
    h["u"][:, 2:6] += 25.0; an = dataset(h); p0 = density_times_warmth(an)
    flow = lambda d: ((0.5 * (g(d, "rho_zz")[C0] + g(d, "rho_zz")[C1])) * g(d, "u") * DZW).sum(1); q0 = flow(an)
    done = limit_change(have, an, **KW)
    assert done["theta"] == 7 and done["qv"] == 6 and done["u"] == 4 * NE
    np.testing.assert_allclose(density_times_warmth(an), p0, rtol=1e-6)
    np.testing.assert_allclose(flow(an)[2:], q0[2:], rtol=1e-6)
    np.testing.assert_allclose(g(an, "rho") / g(an, "rho_zz"), np.broadcast_to(ZZ, (NC, NZ)), rtol=1e-6)
    assert np.abs(g(an, "theta") - f["theta"]).max() < 5.0001
    np.testing.assert_allclose(g(an, "u")[:2, 2:6], 15.0)                                       # boundary zone: cut only


def test_water_is_cut_only_above_what_the_forecast_holds_and_its_number_with_it():
    f = fields(); have = dataset(f); h = {k: v.copy() for k, v in f.items()}
    h["qg"][2] = 0.024; h["ng"][2] = 1000.0; h["volg"][2] = 3.0e-5; h["qr"][5] = 0.016; h["nr"][5] = 8e4; h["ni"][1] = 9e7
    an = dataset(h); done = limit_change(have, an, **KW)
    assert done["qg"] == done["qr"] == NZ
    np.testing.assert_allclose(g(an, "qg"), 0.012, rtol=1e-6)
    np.testing.assert_allclose(g(an, "qg") / g(an, "volg"), 800.0, rtol=1e-5)
    np.testing.assert_allclose(g(an, "ng")[2], 500.0, rtol=1e-5)
    np.testing.assert_allclose(g(an, "nr")[5], 4e4, rtol=1e-5)
    np.testing.assert_allclose(g(an, "ni")[1], np.maximum(1.2e7, CRYSTALS_PER_M3 / g(an, "rho")[1]), rtol=1e-5)
    np.testing.assert_allclose(g(an, "ni")[0], 1.2e7, rtol=1e-5)
