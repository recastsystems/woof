# SPDX-License-Identifier: Apache-2.0
"""GPU: every reverse kernel of --inner-physics simplified against central finite differences of its own forward.

The kernels run here compiled in double (the same source, ``simplified_physics.source_for(..., "f64")``), so a wrong
reverse rule shows as a relative error far above the bar instead of hiding under single-precision rounding; the
single-precision build that runs is checked against the double one (same forward to single rounding). The columns are
built from a standard atmosphere with cloud, night and day, land and sea, and two boundary-zone cells.
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:   # pragma: no cover - a host without a card
    pytest.skip("no CUDA device", allow_module_level=True)

from woof.hex.ad.compiled import simplified_physics as S

NZ, NC = 59, 48
NCP = NC + 1
DT = 20.0
#: relative bar of the double-precision derivative check (measured 1e-9 to 1e-7 on sm_120; a wrong term reads 1e-3+)
BAR = 1e-5


def _columns(seed=7, dtype=np.float64):
    rng = np.random.default_rng(seed)
    dz1 = 20.0 * 1.075 ** np.arange(NZ)
    zi = np.concatenate([[0.0], np.cumsum(dz1)])
    zm = 0.5 * (zi[1:] + zi[:-1])
    lev = lambda a: np.repeat(a[:, None], NCP, axis=1) * (1.0 + 0.002 * rng.standard_normal((NZ, NCP)))
    z = lev(zm)
    dz = lev(dz1)
    p = 1.0e5 * np.exp(-z / 8000.0)
    exner = (p / 1.0e5) ** (287.0 / 1004.5)
    theta = 288.0 + 3.5e-3 * z + 0.3 * rng.standard_normal((NZ, NCP))
    theta[0] -= 1.5 * rng.random(NCP)            # a few unstable surface layers
    T = theta * exner
    rho = p / (287.0 * T)
    qv = 0.009 * np.exp(-z / 2300.0) * (0.6 + 0.4 * rng.random((NZ, NCP)))
    cloud = np.exp(-((z - 1500.0) / 400.0) ** 2) * (rng.random(NCP) > 0.4)
    qc = 3.0e-4 * cloud
    ice = np.exp(-((z - 7000.0) / 1200.0) ** 2) * (rng.random(NCP) > 0.5)
    qi, qs, qg = 6e-5 * ice, 1.2e-4 * ice, 2e-5 * ice
    dp = rho * 9.80665 * dz
    u = 4.0 + 12.0 * np.tanh(z / 2000.0) + rng.standard_normal((NZ, NCP))
    v = -2.0 + 6.0 * np.tanh(z / 3000.0) + rng.standard_normal((NZ, NCP))
    land = (rng.random(NCP) > 0.3).astype(float)
    keep = np.ones(NCP)
    keep[[3, 17]] = 0.0
    keep[-1] = 0.0
    c = dict(theta=theta, qv=qv, qc=qc, qi=qi, qs=qs, qg=qg, rho=rho, exner=exner, pres=p, dz=dz, dp=dp, z=z, u=u, v=v,
             tskin=T[0] + 3.0 * rng.standard_normal(NCP), tsoil=T[0] + rng.standard_normal(NCP),
             tdeep=T[0] - 2.0, cosz=np.linspace(-0.25, 0.95, NCP), keep=keep, land=land,
             smois=0.08 + 0.3 * rng.random(NCP), vegfra=rng.random(NCP), z0=np.where(land > 0.5, 0.05 + 0.6 * rng.random(NCP), 2e-4),
             albedo=0.08 + 0.2 * rng.random(NCP), sw=600.0 * rng.random(NCP), lw=250.0 + 100.0 * rng.random(NCP),
             chv=0.004 + 0.02 * rng.random(NCP))
    return {k: cp.asarray(np.ascontiguousarray(val, dtype=dtype)) for k, val in c.items()}, rng


def _check(f, x: dict, adjoint, rng, names, sizes, out_weights=None, h=1e-3):
    """Central FD of J = <w, f(x)> along a random dx against <adjoint(w), dx>; returns the relative error. The
    directions are already small (sizes), so h = 1e-3 keeps both truncation and the rounding of J far below the bar."""
    y0 = f(x)
    w = {k: cp.asarray(rng.standard_normal(v.shape)) for k, v in y0.items()} if out_weights is None else out_weights
    for k, v in w.items():   # the pad column is a copy of column 0, not an output of its own
        if v.shape[-1] == NCP:
            v[..., NC:] = 0.0
    g = adjoint(x, w)
    dx = {k: cp.asarray(rng.standard_normal(x[k].shape)) * sizes[k] for k in names}
    J = lambda s: sum(float(cp.sum(w[k] * v)) for k, v in f({**x, **{n: x[n] + s * dx[n] for n in names}}).items())
    fd = (J(h) - J(-h)) / (2 * h)
    ad = sum(float(cp.sum(g[n] * dx[n])) for n in names)
    return abs(fd - ad) / max(abs(fd), abs(ad), 1e-300), fd, ad


def test_radiation_reverse_matches_finite_differences_in_double():
    x, rng = _columns()
    m = S.SimplifiedRadiationF32(NZ, NC, NCP, DT, precision="f64")
    args = ("theta", "qv", "qc", "qi", "qs", "qg", "rho", "exner", "dz", "dp", "tskin", "cosz", "keep")

    def f(x):
        th, sw, lw = m.forward(*(x[k] for k in args))
        return {"theta": th, "sw": sw, "lw": lw}

    def ad(x, w):
        return m.adjoint(*(x[k] for k in args), w["theta"], w["sw"], w["lw"])

    sizes = {"theta": 0.5, "qv": x["qv"] * 0.1, "qc": x["qc"] * 0.1 + 1e-7, "qi": x["qi"] * 0.1 + 1e-7,
             "qs": x["qs"] * 0.1, "qg": x["qg"] * 0.1, "rho": x["rho"] * 1e-3, "exner": x["exner"] * 1e-3,
             "dp": x["dp"] * 1e-2, "tskin": 1.0}
    for names in (("theta",), ("qv", "qc", "qi", "qs", "qg"), ("rho",), ("exner",), ("dp",), ("tskin",),
                  tuple(sizes)):
        rel, fd, a = _check(f, x, ad, rng, names, sizes)
        assert rel < BAR, (names, rel, fd, a)


def test_surface_boundary_layer_reverse_matches_finite_differences_in_double():
    x, rng = _columns(11)
    m = S.SimplifiedSurfaceBoundaryLayerF32(NZ, NC, NCP, DT, precision="f64")
    args = ("u", "v", "theta", "qv", "rho", "pres", "exner", "z", "dz", "tskin", "smois", "vegfra", "land", "z0",
            "keep")

    def f(x):
        o = m.forward(*(x[k] for k in args))
        return {k: o[k] for k in ("theta", "qv", "chv", "km", "cdrag")}

    def ad(x, w):
        o = m.adjoint(*(x[k] for k in args), w["theta"], w["qv"], a_chv=w["chv"], a_km=w["km"], a_cdrag=w["cdrag"])
        rho0 = cp.zeros_like(x["rho"])
        p0 = cp.zeros_like(x["pres"])
        rho0[0] = o["rho0"]
        p0[0] = o["p0"]
        return {**o, "rho": rho0, "pres": p0}

    sizes = {"u": 0.5, "v": 0.5, "theta": 0.3, "qv": x["qv"] * 0.05, "rho": x["rho"] * 1e-3, "pres": x["pres"] * 1e-3,
             "tskin": 0.7}
    for names in (("u", "v"), ("theta",), ("qv",), ("rho",), ("pres",), ("tskin",), tuple(sizes)):
        rel, fd, a = _check(f, x, ad, rng, names, sizes)
        assert rel < BAR, (names, rel, fd, a)


def test_edge_momentum_reverse_matches_finite_differences_in_double():
    x, rng = _columns(13)
    m = S.SimplifiedSurfaceBoundaryLayerF32(NZ, NC, NCP, DT, precision="f64")
    ne = 3 * NC
    c0 = cp.asarray(rng.integers(0, NC, ne).astype(np.int32))
    c1 = cp.asarray(((cp.asnumpy(c0) + 1 + rng.integers(0, NC - 1, ne)) % NC).astype(np.int32))
    ekeep = cp.asarray((rng.random(ne + 1) > 0.05).astype(np.float64))
    lists = [[] for _ in range(NC)]
    for e, (a, b) in enumerate(zip(cp.asnumpy(c0), cp.asnumpy(c1))):
        lists[a].append(e)
        lists[b].append(e)
    me = max(len(v) for v in lists)
    eoc = cp.asarray(np.array([v + [0] * (me - len(v)) for v in lists], dtype=np.int32))
    valid = cp.asarray(np.array([[1] * len(v) + [0] * (me - len(v)) for v in lists], dtype=bool))
    x["ue"] = cp.asarray(5.0 + 8.0 * np.tanh(np.linspace(0, 3, NZ))[:, None] + rng.standard_normal((NZ, ne + 1)))
    x["km"] = cp.asarray(1.0 + 50.0 * rng.random((S.KPBL - 1, NCP)))
    x["cdrag"] = cp.asarray(0.01 + 0.02 * rng.random(NCP))

    def f(x):
        return {"ue": m.edge_momentum(x["ue"], x["km"], x["cdrag"], x["z"], x["dz"], c0, c1, ekeep, ne)}

    def ad(x, w):
        a_ue, a_km, a_cd = m.edge_momentum_adjoint(x["ue"], x["km"], x["cdrag"], x["z"], x["dz"], c0, c1, ekeep, ne,
                                                   w["ue"], eoc, valid)
        return {"ue": a_ue, "km": a_km, "cdrag": a_cd}

    w = {"ue": cp.asarray(rng.standard_normal((NZ, ne + 1)))}
    w["ue"][:, ne:] = 0.0     # the pad column is a copy, not an output
    sizes = {"ue": 0.5, "km": 2.0, "cdrag": 0.002}
    for names in (("ue",), ("km",), ("cdrag",), tuple(sizes)):
        rel, fd, a = _check(f, x, ad, rng, names, sizes, out_weights=w)
        assert rel < BAR, (names, rel, fd, a)
    # the reverse repeats byte for byte (the door's repeat test): no atomics
    g1, g2 = ad(x, w), ad(x, w)
    for k in g1:
        assert bool((g1[k].view(cp.uint8) == g2[k].view(cp.uint8)).all()), k


def test_surface_diagnostics_reverse_matches_finite_differences_in_double():
    x, rng = _columns(17)
    m = S.SimplifiedSurfaceBoundaryLayerF32(NZ, NC, NCP, DT, precision="f64")
    lv = {k: cp.ascontiguousarray(x[k][0]) for k in ("u", "v", "theta", "qv", "rho", "pres", "exner", "z")}

    def f(y):
        t2, q2, u10, v10 = m.diagnose(y["u"], y["v"], y["theta"], y["qv"], y["rho"], y["pres"], y["exner"], lv["z"],
                                      y["tskin"], x["smois"], x["vegfra"], x["land"], x["z0"])
        return {"t2m": t2, "q2m": q2, "u10": u10, "v10": v10}

    def ad(y, w):
        g = m.diagnose_adjoint(y["u"], y["v"], y["theta"], y["qv"], y["rho"], y["pres"], y["exner"], lv["z"],
                               y["tskin"], x["smois"], x["vegfra"], x["land"], x["z0"], w["t2m"], w["q2m"], w["u10"],
                               w["v10"])
        pad = lambda a: cp.concatenate([a, cp.zeros((1,), dtype=a.dtype)])
        return {"u": pad(g["u0"]), "v": pad(g["v0"]), "theta": pad(g["th0"]), "qv": pad(g["qv0"]),
                "tskin": pad(g["tskin"]), "exner": pad(g["ex0"]), "pres": pad(g["p0"]), "rho": pad(g["rho0"])}

    y = {**lv, "tskin": x["tskin"]}
    sizes = {"u": 0.5, "v": 0.5, "theta": 0.3, "qv": y["qv"] * 0.05, "rho": y["rho"] * 1e-3, "pres": y["pres"] * 1e-3,
             "exner": y["exner"] * 1e-4, "tskin": 0.7}
    for names in (("u", "v"), ("theta",), ("qv",), ("rho", "pres"), ("exner",), ("tskin",), tuple(sizes)):
        rel, fd, a = _check(f, y, ad, rng, names, sizes)
        assert rel < BAR, (names, rel, fd, a)


def test_force_restore_land_reverse_matches_finite_differences_in_double():
    x, rng = _columns(19)
    m = S.ForceRestoreLandF32(NC, NCP, DT, precision="f64")
    y = {"tskin": x["tskin"], "tsoil": x["tsoil"], "sw": x["sw"], "lw": x["lw"], "chv": x["chv"],
         "th0": cp.ascontiguousarray(x["theta"][0]), "qv0": cp.ascontiguousarray(x["qv"][0]),
         "rho0": cp.ascontiguousarray(x["rho"][0]), "p0": cp.ascontiguousarray(x["pres"][0])}
    z1 = cp.ascontiguousarray(x["z"][0])

    def f(y):
        ts, t1 = m.forward(y["tskin"], y["tsoil"], x["tdeep"], y["sw"], y["lw"], y["chv"], y["th0"], y["qv0"],
                           y["rho0"], y["p0"], z1, x["albedo"], x["smois"], x["vegfra"], x["land"], x["keep"])
        return {"tskin": ts, "tsoil": t1}

    def ad(y, w):
        return m.adjoint(y["tskin"], y["tsoil"], x["tdeep"], y["sw"], y["lw"], y["chv"], y["th0"], y["qv0"], y["rho0"],
                         y["p0"], z1, x["albedo"], x["smois"], x["vegfra"], x["land"], x["keep"], w["tskin"],
                         w["tsoil"])

    sizes = {"tskin": 0.7, "tsoil": 0.4, "sw": 10.0, "lw": 5.0, "chv": 1e-3, "th0": 0.3, "qv0": y["qv0"] * 0.05,
             "rho0": y["rho0"] * 1e-3, "p0": y["p0"] * 1e-3}
    for names in (("tskin", "tsoil"), ("sw", "lw"), ("chv",), ("th0", "qv0"), ("rho0",), ("p0",), tuple(sizes)):
        rel, fd, a = _check(f, y, ad, rng, names, sizes)
        assert rel < BAR, (names, rel, fd, a)


def test_single_precision_build_is_the_double_forward_to_rounding():
    x64, _ = _columns(23)
    x32 = {k: v.astype(cp.float32) for k, v in x64.items()}
    for prec, x in (("f64", x64), ("f32", x32)):
        r = S.SimplifiedRadiationF32(NZ, NC, NCP, DT, precision=prec)
        th, sw, lw = r.forward(*(x[k] for k in ("theta", "qv", "qc", "qi", "qs", "qg", "rho", "exner", "dz", "dp",
                                                "tskin", "cosz", "keep")))
        b = S.SimplifiedSurfaceBoundaryLayerF32(NZ, NC, NCP, DT, precision=prec)
        o = b.forward(*(x[k] for k in ("u", "v", "theta", "qv", "rho", "pres", "exner", "z", "dz", "tskin", "smois",
                                       "vegfra", "land", "z0", "keep")))
        if prec == "f64":
            ref = (th, sw, lw, o["theta"], o["qv"])
        else:
            for a, b64 in zip((th, sw, lw, o["theta"], o["qv"]), ref):
                d = float(cp.max(cp.abs(a.astype(cp.float64) - b64)))
                assert d <= 1e-4 * float(cp.max(cp.abs(b64))) + 1e-6, d


def test_single_precision_reverse_is_the_double_reverse_to_rounding():
    """The build that runs (single) against the checked one (double): the reverse kernels, whose miscompile in single
    precision would not show in the double-precision checks above."""
    x64, rng = _columns(31)
    x32 = {k: v.astype(cp.float32) for k, v in x64.items()}
    w = {k: rng.standard_normal(x64["theta"].shape) for k in ("theta", "qv")}
    w1 = {k: rng.standard_normal(NCP) for k in ("chv", "cdrag", "sw", "lw", "ts", "t1")}
    wk = rng.standard_normal((S.KPBL - 1, NCP))
    got = {}
    for prec, x in (("f64", x64), ("f32", x32)):
        d = np.float64 if prec == "f64" else np.float32
        W = {k: cp.asarray(v.astype(d)) for k, v in {**w, **w1, "km": wk}.items()}
        b = S.SimplifiedSurfaceBoundaryLayerF32(NZ, NC, NCP, DT, precision=prec)
        g = b.adjoint(*(x[k] for k in ("u", "v", "theta", "qv", "rho", "pres", "exner", "z", "dz", "tskin", "smois",
                                       "vegfra", "land", "z0", "keep")), W["theta"], W["qv"], a_chv=W["chv"],
                      a_km=W["km"], a_cdrag=W["cdrag"])
        r = S.SimplifiedRadiationF32(NZ, NC, NCP, DT, precision=prec)
        gr = r.adjoint(*(x[k] for k in ("theta", "qv", "qc", "qi", "qs", "qg", "rho", "exner", "dz", "dp", "tskin",
                                        "cosz", "keep")), W["theta"], W["sw"], W["lw"])
        lv = lambda k: cp.ascontiguousarray(x[k][0])
        gl = S.ForceRestoreLandF32(NC, NCP, DT, precision=prec).adjoint(
            x["tskin"], x["tsoil"], x["tdeep"], x["sw"], x["lw"], x["chv"], lv("theta"), lv("qv"), lv("rho"),
            lv("pres"), lv("z"), x["albedo"], x["smois"], x["vegfra"], x["land"], x["keep"], W["ts"], W["t1"])
        got[prec] = {**{"bl_" + k: v for k, v in g.items()}, **{"rad_" + k: v for k, v in gr.items()},
                     **{"land_" + k: v for k, v in gl.items()}}
    for k, ref in got["f64"].items():
        a = got["f32"][k].astype(cp.float64)
        n = float(cp.linalg.norm(ref))
        assert bool(cp.isfinite(a).all()), k
        assert float(cp.linalg.norm(a - ref)) <= 2e-3 * n + 1e-30, (k, float(cp.linalg.norm(a - ref)) / max(n, 1e-30))


def test_kernels_compile_without_double_arithmetic_in_single_precision():
    """THE BREAKAGE THIS CATCHES: a double literal or call in a kernel promotes it to double arithmetic, which runs at
    1/64 of the single rate on sm_120 and on most consumer cards."""
    from cupy.cuda import nvrtc
    for name, src in (("radiation", S.RADIATION_SOURCE), ("surface-bl", S.SURFACE_BL_SOURCE),
                      ("land", S.LAND_SOURCE)):
        major, minor = cp.cuda.Device().compute_capability[:-1], cp.cuda.Device().compute_capability[-1]
        prog = nvrtc.createProgram(src, f"{name}.cu", [], [])
        try:
            nvrtc.compileProgram(prog, ["--std=c++14", f"--gpu-architecture=compute_{major}{minor}"])
            text = nvrtc.getPTX(prog).decode("utf-8", errors="replace")
        finally:
            nvrtc.destroyProgram(prog)
        assert ".target" in text or ".version" in text
        bad = [ln for ln in text.splitlines() if ".f64" in ln and not ln.strip().startswith("//")]
        assert not bad, (name, bad[:3])


# ---------------------------------------------------------------------------------------------------------------------
# the forwards against a NumPy transcription of the same equations. THE BREAKAGE THESE CATCH: a miscompiled kernel
# whose forward and reverse are wrong together (the derivative checks above compare the code with itself). Seen once:
# NVRTC 12.9 inlining the K-profile (see simplified_physics.eval_k_profile_f32), with O(1) errors.
# ---------------------------------------------------------------------------------------------------------------------
#: relative bar against NumPy: the kernels' constants are single-precision literals (0.6f is 0.6 + 2.4e-8) even in the
#: double build, so the two part at about 1e-7
REF = 1e-6
def _sp(x, b):
    z = x / b
    return np.where(z > 20, x, np.where(z < -20, 0.0, b * np.log1p(np.exp(np.minimum(z, 20.0)))))


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def _sclip(x, lo, hi):
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    return mid + half * np.tanh((x - mid) / half)


def _smooth(a):
    """The 1/4, 1/2, 1/4 smoothing over interfaces (2/3, 1/3 at the ends) of the closure's N^2 and S^2."""
    out = np.empty_like(a)
    out[1:-1] = 0.25 * a[:-2] + 0.5 * a[1:-1] + 0.25 * a[2:]
    out[0] = (2 * a[0] + a[1]) / 3
    out[-1] = (a[-2] + 2 * a[-1]) / 3
    return out


def _surface_np(u0, v0, th0, qv0, ts, rho0, p0, ex0, z1, z0, sm, vf, land):
    p = np.maximum(5e4, p0 + rho0 * 9.80665 * z1)
    ex = (p / 1e5) ** (287.0 / 1004.5)
    theta_s = ts / ex
    Tc = _sclip(ts - 273.15, -70, 55)
    es = 611.2 * np.exp(17.67 * Tc / (Tc + 243.5))
    qsat = 0.622 * es / np.maximum(p - 0.378 * es, 1000.0)
    beta = np.where(land > 0.5, 0.12 + 0.78 * _sclip((sm - 0.04) / 0.36, 0.02, 1.0) * (0.65 + 0.35 * vf), 1.0)
    V1 = np.sqrt(u0 ** 2 + v0 ** 2 + 0.25)
    tv0 = th0 * (1 + 0.608 * qv0)
    qe = beta * qsat + (1 - beta) * qv0
    tvs = theta_s * (1 + 0.608 * qe)
    lnm, lnh = np.log((z1 + z0) / z0), np.log((z1 + 0.1 * z0) / (0.1 * z0))
    cdn, chn = 0.16 / lnm ** 2, 0.16 / (lnm * lnh)
    ri = _sclip(9.80665 * z1 / np.maximum(200, tv0) * (tv0 - tvs) / V1 ** 2, -5, 2)
    wu, rm, rp = _sig(-ri / 0.08), _sp(-ri, 0.05), _sp(ri, 0.05)
    zr, sq = np.sqrt(np.maximum(1, z1 / z0)), np.sqrt(rm + 1e-4)
    fmu, fhu = 1 + 9.4 * rm / (1 + 9.4 * 7.4 * cdn * zr * sq), 1 + 9.4 * rm / (1 + 9.4 * 5.3 * chn * zr * sq)
    fs = 1 / (1 + 4.7 * rp) ** 2
    fm = 0.05 + _sp(wu * fmu + (1 - wu) * fs - 0.05, 0.02)
    fh = 0.05 + _sp(wu * fhu + (1 - wu) * fs - 0.05, 0.02)
    a2 = _sclip(np.log((2 + 0.1 * z0) / (0.1 * z0)) / lnh + 0.12 * np.tanh(-2.5 * ri), 0.25, 0.92)
    a10 = _sclip(np.log((10 + z0) / z0) / lnm, 0.6, 1.05)
    return dict(cdrag=cdn * fm * V1, chv=chn * fh * V1, theta_s=theta_s, qsat=qsat, beta=beta,
                t2m=ts + a2 * (th0 * ex0 - ts), q2m=qe + a2 * (qv0 - qe), u10=a10 * u0, v10=a10 * v0)


def test_boundary_layer_and_diagnostics_forward_match_numpy():
    x, _ = _columns(11)
    m = S.SimplifiedSurfaceBoundaryLayerF32(NZ, NC, NCP, DT, precision="f64")
    o = {k: cp.asnumpy(v) for k, v in m.forward(*(x[k] for k in ("u", "v", "theta", "qv", "rho", "pres", "exner", "z",
                                                                  "dz", "tskin", "smois", "vegfra", "land", "z0",
                                                                  "keep"))).items()}
    X = {k: cp.asnumpy(v) for k, v in x.items()}
    K = S.KPBL
    diag = [cp.asnumpy(a) for a in m.diagnose(*(cp.ascontiguousarray(x[k][0]) for k in ("u", "v", "theta", "qv", "rho",
                                                                                      "pres", "exner", "z")),
                                              x["tskin"], x["smois"], x["vegfra"], x["land"], x["z0"])]
    for c in range(NC):
        if X["keep"][c] <= 0:
            continue
        u, v, th, qv, zm = (X[k][:K, c] for k in ("u", "v", "theta", "qv", "z"))
        dzk = np.maximum(1.0, X["dz"][:K, c])
        s = _surface_np(u[0], v[0], th[0], qv[0], X["tskin"][c], X["rho"][0, c], X["pres"][0, c], X["exner"][0, c],
                        max(2.0, zm[0]), X["z0"][c], X["smois"][c], X["vegfra"][c], X["land"][c])
        for name, got in zip(("t2m", "q2m", "u10", "v10"), diag):
            assert abs(got[c] - s[name]) <= REF * max(1.0, abs(s[name])), (name, c)
        assert abs(o["chv"][c] - s["chv"]) <= REF * s["chv"] and abs(o["cdrag"][c] - s["cdrag"]) <= REF * s["cdrag"]
        hp = _sp(s["chv"] * (s["theta_s"] - th[0]), 0.01)
        hpbl = 400 + 1200 * np.tanh(hp / 0.15)
        ws = ((9.80665 / 300) * hp * hpbl + 1e-4) ** (1 / 3)
        inv = 1 / np.maximum(5, zm[1:] - zm[:-1])
        S2r = ((u[1:] - u[:-1]) * inv) ** 2 + ((v[1:] - v[:-1]) * inv) ** 2 + 1e-4
        tv = th * (1 + 0.608 * qv)
        N2r = 9.80665 / np.maximum(200, 0.5 * (tv[1:] + tv[:-1])) * (tv[1:] - tv[:-1]) * inv
        S2, N2 = _smooth(S2r), _smooth(N2r)
        ri = _sclip(N2 / S2, -5, 3)
        zif = 0.5 * (zm[1:] + zm[:-1])
        lk = 0.4 * zif / (1 + 0.4 * zif / 120)
        base = lk ** 2 * np.sqrt(S2)
        wu, rm, rp = _sig(-ri / 0.1), _sp(-ri, 0.05), _sp(ri, 0.05)
        dmr, fs = 1 + 2 * np.sqrt(rm + 1e-4), 1 / (1 + 5 * rp) ** 2
        eta = zif / hpbl
        knl = 0.65 * 0.4 * ws * zif * _sp(1 - eta, 0.08) ** 2 * _sig((1.05 - eta) / 0.08)
        Km = 0.15 + 220 * np.tanh((base * (wu * (1 + 6 * rm / dmr) + (1 - wu) * fs) + 0.75 * knl) / 220)
        Kh = 0.15 + 220 * np.tanh((base * (wu * (1 + 8 * rm / dmr) + (1 - wu) * fs) + knl) / 220)
        assert np.max(np.abs(o["km"][:, c] - Km)) <= REF * 220, c
        M = np.eye(K)
        for k in range(K):
            if k > 0:
                f = DT / (dzk[k] * max(5, zm[k] - zm[k - 1])) * Kh[k - 1]
                M[k, k - 1] -= f
                M[k, k] += f
            if k < K - 1:
                f = DT / (dzk[k] * max(5, zm[k + 1] - zm[k])) * Kh[k]
                M[k, k + 1] -= f
                M[k, k] += f
        fac = DT * s["chv"] / dzk[0]
        Mt, rt = M.copy(), th.copy()
        Mt[0, 0] += fac
        rt[0] += fac * s["theta_s"]
        Mq, rq = M.copy(), qv.copy()
        Mq[0, 0] += fac * s["beta"]
        rq[0] += fac * s["beta"] * s["qsat"]
        assert np.max(np.abs((o["theta"][:K, c] - th) - (np.linalg.solve(Mt, rt) - th))) <= REF * 10, c
        assert np.max(np.abs(o["qv"][:K, c] - np.linalg.solve(Mq, rq))) <= REF * 1e-2, c


def test_radiation_and_land_forward_match_numpy():
    x, _ = _columns(29)
    X = {k: cp.asnumpy(v) for k, v in x.items()}
    r = S.SimplifiedRadiationF32(NZ, NC, NCP, DT, precision="f64")
    th, sw, lw = (cp.asnumpy(a) for a in r.forward(*(x[k] for k in ("theta", "qv", "qc", "qi", "qs", "qg", "rho",
                                                                     "exner", "dz", "dp", "tskin", "cosz", "keep"))))
    sig_sb = 5.670374e-8
    for c in range(NC):
        if X["keep"][c] <= 0:
            continue
        q = {k: _sp(X[k][:, c], 1e-6) for k in ("qv", "qc", "qi", "qs", "qg")}
        q.update({k: q[k] - 0.69314718 * 1e-6 for k in ("qc", "qi", "qs", "qg")})
        rdz = np.maximum(1e-5, X["rho"][:, c]) * np.maximum(1, X["dz"][:, c])
        tk = 145 * rdz * q["qc"] + 55 * rdz * (q["qi"] + 0.35 * q["qs"] + 0.15 * q["qg"])
        wv = rdz * q["qv"]
        sww = 0.012 * wv + 0.015 * tk
        eps = 1 - np.exp(-np.minimum(0.085 * wv + 0.65 * tk + 0.22 * np.maximum(1, X["dp"][:, c]) * 1e-5, 25))
        B = sig_sb * np.clip(X["theta"][:, c] * X["exner"][:, c], 150, 360) ** 4
        fd = np.zeros(NZ + 1)
        for k in range(NZ - 1, -1, -1):
            fd[k] = (1 - eps[k]) * fd[k + 1] + eps[k] * B[k]
        fu = np.zeros(NZ + 1)
        fu[0] = 0.97 * sig_sb * np.clip(X["tskin"][c], 200, 360) ** 4 + 0.03 * fd[0]
        for k in range(NZ):
            fu[k + 1] = (1 - eps[k]) * fu[k] + eps[k] * B[k]
        mu = _sp(X["cosz"][c], 0.03)
        tclr = 0.78 * np.exp(-0.08 / (mu + 0.08) - 0.035 * (wv.sum() * 0.1 + 0.05) ** 0.3)
        tcld = 1 / (1 + 0.13 * tk.sum() / (mu + 0.15))
        assert abs(sw[c] - 1361 * mu * tclr * tcld) <= REF * 1361 and abs(lw[c] - fd[0]) <= REF * 400, c
        absw = 1361 * mu * (1 - tclr) * 0.45 * (1 - np.exp(-sww.sum()))
        raw = ((fd[1:] - fd[:-1]) - (fu[1:] - fu[:-1]) + absw * sww / (sww.sum() + 1e-5)) / (
            np.maximum(1e-5, X["rho"][:, c]) * 1004.5 * np.maximum(0.1, X["exner"][:, c]) * np.maximum(1, X["dz"][:, c]))
        assert np.max(np.abs((th[:, c] - X["theta"][:, c]) - DT * 0.015 * np.tanh(raw / 0.015))) <= REF * DT * 0.015, c
    land = S.ForceRestoreLandF32(NC, NCP, DT, precision="f64")
    z1 = cp.ascontiguousarray(x["z"][0])
    lv = lambda k: cp.ascontiguousarray(x[k][0])
    ts, t1 = (cp.asnumpy(a) for a in land.forward(x["tskin"], x["tsoil"], x["tdeep"], x["sw"], x["lw"], x["chv"],
                                                  lv("theta"), lv("qv"), lv("rho"), lv("pres"), z1, x["albedo"],
                                                  x["smois"], x["vegfra"], x["land"], x["keep"]))
    for c in range(NC):
        if X["keep"][c] <= 0 or X["land"][c] <= 0.5:
            assert ts[c] == X["tskin"][c] and t1[c] == X["tsoil"][c]
            continue
        sm, Ts, T1 = X["smois"][c], X["tskin"][c], X["tsoil"][c]
        p = max(5e4, X["pres"][0, c] + X["rho"][0, c] * 9.80665 * max(2, X["z"][0, c]))
        ex = (p / 1e5) ** (287 / 1004.5)
        g1, g2 = (0.55 + 1.45 * sm) / 0.05, (0.55 + 1.45 * sm) / 0.25
        beta = 0.12 + 0.78 * _sclip((sm - 0.04) / 0.36, 0.02, 1.0) * (0.65 + 0.35 * X["vegfra"][c])
        Tc = np.clip(Ts - 273.15, -70, 55)
        qsat = 0.622 * 611.2 * np.exp(17.67 * Tc / (Tc + 243.5)) / p
        dq = qsat * 17.67 * 243.5 / (Tc + 243.5) ** 2
        kh = X["rho"][0, c] * 1004.5 * X["chv"][c] / ex
        kq = X["rho"][0, c] * 2.5e6 * X["chv"][c] * beta
        F = ((1 - X["albedo"][c]) * X["sw"][c] + 0.97 * X["lw"][c] - 0.97 * sig_sb * Ts ** 4
             - kh * (Ts - X["theta"][0, c] * ex) - kq * (qsat - X["qv"][0, c]) - g1 * (Ts - T1))
        A = np.array([[4.5e4 * (0.85 + 0.5 * sm) / DT + 4 * 0.97 * sig_sb * Ts ** 3 + kh + kq * dq + g1, -g1],
                      [-g1, 2.2e5 * (0.75 + sm) / DT + g1 + g2]])
        d = np.linalg.solve(A, [F, g1 * (Ts - T1) - g2 * (T1 - X["tdeep"][c])])
        assert abs((ts[c] - Ts) - d[0]) <= REF * 10 and abs((t1[c] - T1) - d[1]) <= REF * 10, c


# -- the coupled model on a real regional case ---------------------------------------------------------------------
# The kernel tests above check each scheme alone. These check simplified_model, which composes them: the
# thermodynamics (theta, the density rho_zz * zz, the pressure and the Exner function from rho and rho_theta), the
# commit back to rho_theta and qv, the cell winds and the edge density, and the order radiation, boundary layer, land.
# They need a real regional case, named as in test_ad_compiled_regional_gpu.py.

import os  # noqa: E402

_GRID = os.environ.get("WOOF_HEX_REGIONAL_GRID")
_INIT = os.environ.get("WOOF_HEX_REGIONAL_INIT")
_CASE = os.environ.get("WOOF_HEX_REGIONAL_CASE")
_START = os.environ.get("WOOF_HEX_REGIONAL_START")
real = pytest.mark.skipif(not (_GRID and _INIT and _CASE),
                          reason="needs WOOF_HEX_REGIONAL_GRID, WOOF_HEX_REGIONAL_INIT and WOOF_HEX_REGIONAL_CASE")
#: relative bar of the coupled one-step check in double (measured 7e-13 to 1.4e-7 on the 30,120-cell 3 km case; a
#: dropped or wrong coupling term reads 1e-3 or more)
COUPLED_BAR = 1e-5
#: the condensate's bar: in one step it reaches the outputs only through the radiation, about 1e-6 of what
#: rho_theta moves, so its centred difference carries the rounding of the other outputs (measured 1.4e-4, and each
#: species' error falls as the size grows: rounding, not a wrong rule). A dropped or wrong term reads order 1.
CONDENSATE_BAR = 1e-3


def _real_model():
    from pathlib import Path
    from woof.hex.ad.compiled import regional_moist_door as rd
    from woof.hex.ad.compiled.simplified_model import SimplifiedPhysicsRegionalModel
    start = Path(_START or _INIT)
    dt = rd.default_dt(Path(_GRID), Path(_CASE))   # the driving forecast's step, as the door takes it
    series = rd.boundary_series(Path(_CASE), rd._file_time(start), dt)
    return SimplifiedPhysicsRegionalModel(Path(_GRID), Path(_INIT), start, dt=dt, boundary_series=series,
                                          max_vram_bytes=int(cp.cuda.runtime.memGetInfo()[0] * 0.5))


def _in_double(m):
    """The model's physics in double, for the derivative check only: the schemes from the f64 source, the static
    fields cast, and the cell-wind map (a single-precision kernel) as a double gather with its transpose."""
    import cupyx
    f64 = cp.float64
    nC, nCp, nz = m.n_cells, m.n_cells_pad, m.nz
    m.rad = S.SimplifiedRadiationF32(nz, nC, nCp, m.dt, precision="f64")
    m.bl = S.SimplifiedSurfaceBoundaryLayerF32(nz, nC, nCp, m.dt, precision="f64")
    m.land = S.ForceRestoreLandF32(nC, nCp, m.dt, precision="f64")
    cosz = m._cosz_at(0)
    for name in ("zz", "dz", "zm", "lat_rad", "lon_rad", "landmask", "albedo", "tskin0", "tsoil0", "tdeep", "smois",
                 "vegfra", "z0", "cell_keep_d", "edge_keep_d", "rho_edge0"):
        setattr(m, name, getattr(m, name).astype(f64))
    m._cosz[0] = cosz.astype(f64)
    eoc = m._eoc.astype(cp.int64)
    we, wn = m._we.astype(f64), m._wn.astype(f64)

    def winds(u_edge):
        g = u_edge.astype(f64)[:, eoc]
        uc = cp.empty((nz, nCp), f64)
        vc = cp.empty((nz, nCp), f64)
        uc[:, :nC] = cp.sum(we[None] * g, axis=2)
        vc[:, :nC] = cp.sum(wn[None] * g, axis=2)
        uc[:, nC:] = uc[:, :1]
        vc[:, nC:] = vc[:, :1]
        return uc, vc

    def winds_adjoint(a_u, a_v):
        out = cp.zeros((nz, m.n_edges_pad), f64)
        for j in range(m.max_edges):
            cupyx.scatter_add(out, (slice(None), eoc[:, j]),
                              we[:, j][None, :] * a_u[:, :nC].astype(f64) + wn[:, j][None, :] * a_v[:, :nC].astype(f64))
        return out

    return winds, winds_adjoint


@real
def test_cell_winds_kernel_is_the_gather_and_its_reverse_is_its_transpose_on_the_real_case():
    """THE BREAKAGE THIS CATCHES: a wrong slot, weight or edge in the cell-wind kernel or in its gather reverse."""
    m = _real_model()
    try:
        x0 = m.initial_state()
        ue = (x0["rho_u"] / m.rho_edge0).astype(cp.float32)
        uk, vk = m.cell_winds(ue)
        a_u = cp.asarray(np.random.default_rng(3).standard_normal(uk.shape), dtype=cp.float32)
        a_v = cp.asarray(np.random.default_rng(4).standard_normal(uk.shape), dtype=cp.float32)
        nC, nE = m.n_cells, m.n_edges
        a_u[:, nC:] = 0.0
        a_v[:, nC:] = 0.0
        a_e = m.cell_winds_adjoint(a_u, a_v)
        winds, _ = _in_double(m)
        ud, vd = winds(ue)
        assert float(cp.max(cp.abs(uk - ud)) / cp.max(cp.abs(ud))) < 1e-6
        assert float(cp.max(cp.abs(vk - vd)) / cp.max(cp.abs(vd))) < 1e-6
        lhs = float(cp.sum(uk[:, :nC].astype(cp.float64) * a_u[:, :nC])
                    + cp.sum(vk[:, :nC].astype(cp.float64) * a_v[:, :nC]))
        rhs = float(cp.sum(ue[:, :nE].astype(cp.float64) * a_e[:, :nE]))
        assert abs(lhs - rhs) <= 1e-6 * abs(lhs), (lhs, rhs)
    finally:
        m.close()


@real
def test_the_coupled_physics_step_and_diagnostics_reverse_match_finite_differences_on_the_real_case():
    """THE BREAKAGE THIS CATCHES: an error in how simplified_model composes the schemes, which the kernel tests do not
    see. One physics step (_physics_forward_arrays / _physics_reverse) and the 2 m / 10 m diagnostics
    (diagnose_surface / diagnose_surface_adjoint) on the real start in double: along a random relative change of each
    input block, the reverse is within COUPLED_BAR (CONDENSATE_BAR for the condensate) of the centred difference at
    one of three sizes."""
    from woof.hex.ad.compiled.simplified_model import STATE_KEYS, SURFACE_METRICS
    m = _real_model()
    try:
        f64 = cp.float64
        x0 = m.initial_state()
        m.cell_winds, m.cell_winds_adjoint = _in_double(m)
        X = {k: v.astype(f64) for k, v in x0.items()}
        ck, ek = m.cell_keep_d, m.edge_keep_d
        keep_of = lambda k: ek if k == "rho_u" else ck   # noqa: E731
        rng = np.random.default_rng(11)

        def mask(k, a):
            return a * (keep_of(k)[None, None, :] if a.ndim == 3 else keep_of(k))

        # the cotangent the reverse reads in single for rho_theta, qv and rho_u: round it there so J is its own
        c = {k: mask(k, cp.asarray(rng.standard_normal(X[k].shape))).astype(cp.float32).astype(f64) for k in STATE_KEYS}

        def step(s):
            (rt, qv, ru, ts, t1), _ = m._physics_forward_arrays(0, s["rho"], s["rho_theta"], s["rho_u"], s["scalars"],
                                                                s["tskin"], s["tsoil"])
            sc = s["scalars"].copy()
            sc[0] = qv
            return {"rho": s["rho"], "rho_theta": rt, "rho_u": ru, "rho_w": s["rho_w"], "scalars": sc, "tskin": ts,
                    "tsoil": t1}

        w = {n: cp.asarray(rng.standard_normal(m.n_cells)).astype(cp.float32).astype(f64) for n in SURFACE_METRICS}

        def diag(s):
            d, _ = m.diagnose_surface(s)
            return {n: d[n][:m.n_cells] for n in SURFACE_METRICS}

        g_step = m._physics_reverse({k: X[k] for k in ("rho", "rho_theta", "rho_u", "scalars", "tskin", "tsoil")}, 0,
                                    {k: c[k] for k in STATE_KEYS})
        g_diag = m.diagnose_surface_adjoint(m.diagnose_surface(X)[1], w)
        blocks = {"rho": ("rho", None), "rho_theta": ("rho_theta", None), "rho_u": ("rho_u", None),
                  "rho_w": ("rho_w", None), "qv": ("scalars", [0]), "condensate": ("scalars", [1, 3, 4, 5]),
                  "tskin": ("tskin", None), "tsoil": ("tsoil", None)}
        worst = {}
        for name, (fn, weights, grad) in {"step": (step, c, g_step), "diagnostics": (diag, w, g_diag)}.items():
            for i, (block, (key, idx)) in enumerate(blocks.items()):
                d = {k: cp.zeros(X[k].shape, f64) for k in STATE_KEYS}
                r = cp.asarray(np.random.default_rng(100 + i).standard_normal(X[key].shape))
                if idx is None:
                    d[key] = mask(key, X[key] * r)
                else:
                    for j in idx:
                        d[key][j] = X[key][j] * r[j] * keep_of(key)[None, :]
                ad = sum(float(cp.sum(grad[k].astype(f64) * d[k])) for k in STATE_KEYS)
                errs = []
                for e in (1e-7, 1e-6, 1e-5):
                    yp = fn({k: X[k] + e * d[k] for k in STATE_KEYS})
                    ym = fn({k: X[k] - e * d[k] for k in STATE_KEYS})
                    fd = sum(float(cp.sum((yp[k] - ym[k]) * weights[k])) for k in yp) / (2 * e)
                    errs.append(abs(fd - ad) / max(abs(fd), abs(ad), 1e-300))
                if name == "diagnostics" and block in ("rho_w", "condensate", "tsoil"):
                    assert ad == 0.0, (name, block, ad)   # the diagnostics do not read these
                    continue
                worst[(name, block)] = min(errs)
        print("coupled one-step relative errors:", {f"{a}/{b}": f"{v:.1e}" for (a, b), v in worst.items()})
        bad = {k: v for k, v in worst.items()
               if v > (CONDENSATE_BAR if k == ("step", "condensate") else COUPLED_BAR)}
        assert not bad, (bad, worst)
    finally:
        m.close()
