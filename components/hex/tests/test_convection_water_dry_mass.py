# SPDX-License-Identifier: Apache-2.0
"""WB6: the water a cumulus scheme takes from the column is the rain it gives (woof.hex.mpasphys.convection_water).

THE BREAKAGE THIS PREVENTS: New Tiedtke, Grell-Freitas and GF-Li close their water budget on the moist layer mass dp/g,
and their tendencies were added to mixing ratios on dry mass, so column and rain gauge parted by 1 to 2 % of the
convective rain.  The members below run the forecast's own slots on deep moist columns, exact and correct."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import convection_water as W
from woof.hex.mpasphys.driver_v842 import CORRECTIONS_V842, table_declarations
from woof.hex.mpasphys.rrfs.fork_corrections import FORK_CORRECTIONS

G, RD, CP, RV, DT = 9.80616, 287.0, 1004.5, 461.6, 360.0


def columns(n=64, nz=55):
    """Deep moist columns: surface 299 to 303 K, 80 to 90 % humidity low down, on a stretched 55-level grid to 25 km,
    hydrostatic with rho_dry (1 + qv), moistened and lifted by the large scale."""
    z = 25000.0 * (np.linspace(0, 1, nz + 1) ** 1.7)
    mid, dz = 0.5 * (z[1:] + z[:-1]), np.diff(z)
    ts = np.linspace(299.0, 303.0, n)
    t = np.maximum(ts - 0.0070 * mid[:, None], 200.0)
    rh = np.where(mid[:, None] < 12000.0, np.linspace(0.85, 0.95, n) - 0.35 * mid[:, None] / 12000.0, 0.05)
    p8 = np.empty((nz + 1, n))
    p8[0] = 101000.0
    qv = np.empty((nz, n))
    p = np.empty((nz, n))
    for k in range(nz):
        pk = p8[k].copy()
        for _ in range(8):
            es = 611.2 * np.exp(17.67 * (t[k] - 273.15) / (t[k] - 29.65))
            q = 0.622 * rh[k] * es / np.maximum(pk - es, 1.0)
            pk = p8[k] * np.exp(-0.5 * G * dz[k] / (RD * t[k] * (1 + 0.608 * q)))
        qv[k], p[k] = q, pk
        p8[k + 1] = 2 * pk - p8[k]
    rho = (p8[:-1] - p8[1:]) / (G * dz[:, None]) / (1 + qv)      # dry
    pi = (p / 1.0e5) ** (RD / CP)
    lift = np.sin(np.pi * np.clip(z / 14000.0, 0, 1))[:, None] * np.linspace(0.01, 0.05, n)
    wind = np.broadcast_to(5.0 + 10.0 * mid[:, None] / 12000.0, (nz, n))
    moist = 2.0e-7 * np.exp(-mid / 3000.0)[:, None] * np.ones(n)
    return dict(z=z, dz=np.broadcast_to(dz[:, None], (nz, n)), t=t, qv=qv, p=p, p8=p8, rho=rho, pi=pi, w=lift, u=wind,
                moist=moist, n=n, nz=nz)


def _pools(cp, c, supply_in_q=False):
    n, nz = c["n"], c["nz"]
    f = lambda a: cp.asarray(np.ascontiguousarray(a), cp.float32)
    zero = lambda *s: cp.zeros(s, cp.float32)
    prepared = {"u_p": f(c["u"]), "v_p": zero(nz, n), "w_p": f(c["w"]), "t_p": f(c["t"]), "qv_p": f(c["qv"]),
                "qc_p": zero(nz, n), "qi_p": zero(nz, n), "pres_hyd_p": f(c["p"]), "pi_p": f(c["pi"]),
                "rho_p": f(c["rho"]), "dz_p": f(c["dz"]), "pres2_hyd_p": f(c["p8"]), "cu_act_flag": cp.zeros(n, bool)}
    tend = {k: zero(nz, n) for k in ("rthcuten", "rqvcuten", "rqccuten", "rqicuten", "rucuten", "rvcuten", "rthdynten",
                                     "rthblten", "rqvblten", "rthratenlw", "rthratensw", "rqrcuten", "rqscuten")}
    tend["rqvdynten"] = f(c["moist"])
    if supply_in_q:                                         # M dq = Md dr, so dq/dt = dr/dt / (1 + r)
        share = np.float32(1) + c["qv"].astype(np.float32)
        tend["rqvdynten"] = f(c["moist"].astype(np.float32) / share)
    diag = {k: zero(n) for k in ("raincv", "cuprec", "cutop", "cubot", "xmb_total", "xmb_shallow", "gsw")}
    diag.update({k: cp.zeros(n, cp.int32) for k in ("k22_shallow", "kbcon_shallow", "ktop_shallow")})
    diag.update(w0avg=f(0.5 * (c["w"][1:] + c["w"][:-1])), nca=cp.full(n, -100.0, cp.float32))
    prepared["th_p"], prepared["znu_hyd_p"] = f(c["t"] / c["pi"]), f((c["p"] - c["p8"][-1]) / (c["p8"][0] - c["p8"][-1]))
    diag.update(hfx=cp.full(n, 60.0, cp.float32), qfx=cp.full(n, 1.5e-4, cp.float32), kpbl=cp.full(n, 8, cp.int32),
                qc_cu=zero(nz, n), qi_cu=zero(nz, n))
    mesh = {"meshDensity": cp.ones(n, cp.float32), "areaCell": cp.full(n, 1.2e10, cp.float32),
            "zgrid": f(np.broadcast_to(c["z"][:, None], (nz + 1, n)))}
    return prepared, tend, diag, mesh, {"xland": cp.full(n, 2.0, cp.float32)}


def _run(cp, scheme, corrections, supply_in_q=False):
    from woof.hex.mpasphys import gf_mpas_v842 as GF
    from woof.hex.mpasphys import ntiedtke_v842 as NT
    c = columns()
    prepared, tend, diag, mesh, sfc = _pools(cp, c, supply_in_q)
    call = SimpleNamespace(slot="convection", scheme=scheme, backend="hex-cuda", itimestep=5, corrections=corrections,
                           options={"config_convection_scheme": scheme, "config_gfconv_closure_deep": 0,
                                    "config_gfconv_closure_shallow": 0, "config_len_disp": 120000.0})
    if scheme == "cu_grell_freitas":
        call.pools = dict(prepared=prepared, tend_physics=tend, diag_physics=diag, mesh=mesh, sfc_input=sfc,
                          nCellsSolve=c["n"], dt_dyn=DT, cu_act_flag=prepared["cu_act_flag"], len_disp=120000.0)
        GF.run_slot(call)
    elif scheme in ("cu_kain_fritsch", "cu_tiedtke"):
        from woof.hex.mpasphys import kain_fritsch_v842 as KF
        from woof.hex.mpasphys import tiedtke_v842 as TK
        # rho_p of the driver: moist
        prepared["rho_p"] = cp.asarray(np.ascontiguousarray(c["rho"] * (1 + c["qv"])), cp.float32)
        call.dt = DT
        call.pools = dict(prepared=prepared, tend_physics=tend, diag_physics=diag, mesh=mesh, sfc_input=sfc, dt_dyn=DT, n_cu=1,
                          len_disp=120000.0, cu_act_flag=prepared["cu_act_flag"], f_qc=True, f_qi=True, config_do_restart=False)
        params = [0, 0, 0, 3.15e6, 2370, 2.905e6, 259.532, CP, RD, G, RV / RD - 1, RD / RV, .6112, 17.67, 29.65, 273.15]
        call.pools["kain_fritsch"] = dict(params=cp.asarray(params, cp.float32), flags=cp.asarray([0, 0, 0, 0, 1, 1, 1], cp.int32))
        (KF.launch if scheme == "cu_kain_fritsch" else TK.run_slot)(call)
    else:
        provider = {"prepared": prepared, "tend_physics": tend, "diag_physics": diag, "mesh": mesh, "sfc_input": sfc}
        fields = dict(t3d="t_p", qv3d="qv_p", qc3d="qc_p", qi3d="qi_p", u3d="u_p", v3d="v_p", pcps="pres_hyd_p",
                      dz8w="dz_p", rho3d="rho_p", exner="pi_p", p8w="pres2_hyd_p", w="w_p")
        fields = {k: prepared[v] for k, v in fields.items()}
        fields.update(xland=sfc["xland"], hfx=diag["hfx"], qfx=diag["qfx"], meshDensity=mesh["meshDensity"])
        fields.update({k: tend[k] for k in ("rthdynten", "rthblten", "rthratenlw", "rthratensw", "rqvdynten", "rqvblten")})
        target = {k: tend[k] for k in NT.LEVEL_OUTPUTS}
        target.update(raincv=diag["raincv"], cuprec=diag["cuprec"], cu_act_flag=prepared["cu_act_flag"])
        constants = NT.Constants()
        call.pools = {"ntiedtke_v842": dict(constants=constants, binding=NT.DriverBinding(
            fields=fields, target=target, dt_dyn=DT, stepcu=1, len_disp=120000.0, restart=False, f_qc=True, f_qi=True))}
        NT.run_slot(call)
        del provider
    dry = (c["p8"][:-1] - c["p8"][1:]) / G / (1.0 + c["qv"])
    out = {k: cp.asnumpy(v).astype(np.float64) for k, v in tend.items()}
    moved = (dry * sum(out[k] for k in ("rqvcuten", "rqccuten", "rqicuten", "rqrcuten", "rqscuten"))).sum(0) * DT
    return moved, cp.asnumpy(diag["raincv"]).astype(np.float64), out


def _wet(cp, scheme):
    # New Tiedtke is also handed its vapour supply in its own q: the exact run is given the same supply by hand
    exact, rain0, before = _run(cp, scheme, (), supply_in_q=scheme == "cu_ntiedtke")
    moved, rain, after = _run(cp, scheme, (W.FINDING,))
    wet = rain > 0.05                                       # millimetres in one 360 s step
    assert np.array_equal(rain, rain0) and wet.sum() > 8
    for name in ("rthcuten", "rucuten", "rvcuten"):
        assert np.array_equal(before[name], after[name])    # heat and wind are not touched
    return exact, moved, rain, wet, before, after


@pytest.mark.gpu
def test_new_tiedtke_takes_from_the_column_what_it_rains():
    """The scheme's own budget closes, so what is left is the hand-over: 1.3 % of the rain before, rounding after."""
    cp = pytest.importorskip("cupy")
    exact, moved, rain, wet, _, _ = _wet(cp, "cu_ntiedtke")
    assert (-(exact + rain)[wet] / rain[wet]).min() > 0.008     # the column lost more than it rained
    assert np.abs((moved + rain)[wet] / rain[wet]).max() < 3e-6


@pytest.mark.gpu
def test_new_tiedtke_is_supplied_with_vapour_on_its_own_layer_mass():
    """It closes on the sum of M dq, and the supply is Md dr: dr/dt as it stands is 1 + r too much in these columns."""
    cp = pytest.importorskip("cupy")
    _, as_mpas, _ = _run(cp, "cu_ntiedtke", ())
    _, in_q, _ = _run(cp, "cu_ntiedtke", (), supply_in_q=True)
    _, corrected, _ = _run(cp, "cu_ntiedtke", (W.FINDING,))
    assert np.array_equal(corrected, in_q) and not np.array_equal(corrected, as_mpas)
    _, gf_exact, _ = _run(cp, "cu_grell_freitas", ())
    _, gf_corrected, _ = _run(cp, "cu_grell_freitas", (W.FINDING,))
    assert np.array_equal(gf_exact, gf_corrected)            # its q is the mixing ratio


@pytest.mark.gpu
@pytest.mark.parametrize("scheme", ["cu_ntiedtke", "cu_grell_freitas"])
def test_every_layer_receives_the_schemes_own_water(scheme):
    """Md dr = M dq layer by layer, with M = dp/g the scheme's mass and Md = M / (1 + qv) the dynamics' dry mass."""
    cp = pytest.importorskip("cupy")
    _, _, _, _, before, after = _wet(cp, scheme)
    qv = columns()["qv"].astype(np.float32).astype(np.float64)
    r1 = qv + before["rqvcuten"] * DT
    vapour = (r1 / (1 + r1) - qv / (1 + qv)) / DT if scheme == "cu_ntiedtke" else before["rqvcuten"]
    for dq, name in ((vapour, "rqvcuten"), (before["rqccuten"], "rqccuten"), (before["rqicuten"], "rqicuten")):
        got = after[name] / (1 + qv)
        assert np.abs(got - dq).max() <= 3e-6 * np.abs(dq).max() + 1e-16, name
        if name == "rqvcuten":
            assert np.abs(before[name] / (1 + qv) - dq).max() > 5e-3 * np.abs(dq).max()


@pytest.mark.gpu
@pytest.mark.parametrize("scheme", ["cu_kain_fritsch", "cu_tiedtke"])
def test_the_two_older_schemes_take_from_the_column_what_they_rain(scheme):
    """Through the slots the forecast runs; tests/test_older_cumulus_budgets.py has their kernel text on many columns."""
    cp = pytest.importorskip("cupy")
    exact, rain0, _ = _run(cp, scheme, ())
    moved, rain, after = _run(cp, scheme, (W.FINDING, "TK1") if scheme == "cu_tiedtke" else (W.FINDING,))
    wet = rain > 0.05
    assert wet.sum() > 8 and np.isfinite(moved).all()
    assert np.abs((exact + rain0)[wet] / rain0[wet]).max() > 0.004
    assert np.abs((moved + rain)[wet] / rain[wet]).max() < 3e-5


def test_the_finding_is_declared_by_every_slot_that_carries_it():
    from woof.hex.physics_suites import load_table
    schemes = ("cu_ntiedtke", "cu_grell_freitas", "cu_kain_fritsch", "cu_tiedtke")
    assert CORRECTIONS_V842["WB6"]["slots"] == {"convection": schemes}
    for scheme in schemes:
        assert "WB6" in table_declarations("convection", scheme, "hex-cuda")
        assert "WB6" not in table_declarations("convection", scheme, "native-cpu")
    for route in ("mpasphys_rrfs", "mpasphys_rrfs_44c0849"):
        rows = load_table()[route]["slots"]["convection"]["cuda_entries"]
        carried = [scheme for scheme in FORK_CORRECTIONS["WB6"]["schemes"] if scheme in rows]
        assert len(carried) >= 3 and set(rows) - {"off"} <= set(carried)       # every scheme on the card
        for scheme in carried:
            assert "WB6" in rows[scheme]["corrections"], (route, scheme)


def test_exact_mode_launches_nothing():
    W.per_dry_air(SimpleNamespace(corrections=()), None, None, 64, 55)      # would fail on None had it gone on
