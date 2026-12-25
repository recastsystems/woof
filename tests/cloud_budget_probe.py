"""Water, heat and finite values of one cloud scheme over real and built columns, for test_cloud_schemes_keep_their_water_gpu.py.

usage: cloud_budget_probe.py MODE MP[,key=value..] SETS DTS      MODE is fast (the plain default) or strict; one JSON line per row

storms  200 real 3 km columns (data/cloud_budget_columns.npz): spring storms, a winter storm, a hurricane
edge    built columns: thin and thick layers, melting, freezing, heavy hail, dry air, traces, water at the lid
box     cells of both with layers 1e8 m deep, so nothing leaves a cell: phase changes alone, for the heat
warm    3 g/kg of warm cloud for 20 minutes
usedup  a little rain in much ice at 240 K, in amounts a rounding apart: every step takes all of it

Water made = the change of all water in the column (dry air times contents) + the rain that reached the ground.
"""
import json, os, sys
mode, spec, sets, dts = sys.argv[1:5]
os.environ["WOOF_FAST_DEFAULTS"] = "1"
if mode == "strict": os.environ["GPUWM_WRF_EXACT"] = "1"
else: os.environ["GPUWM_NUMERICS"] = "fast"
import numpy as np, cupy as cp
from woof.config import RunConfig
from woof.core import constants as c, microphysics
from woof.core.physics import initialize_physics
from woof.core.state import DomainState
HERE = os.path.dirname(os.path.abspath(__file__))
F, D = np.float32, np.float64
SPAN = 60.0
BOX = 1e8
MASS = ("qv", "qc", "qr", "qi", "qs", "qg", "qh", "qi2", "qi3")
ICE = ("qi", "qs", "qg", "qh", "qi2", "qi3")
NUM = {"nc": "qc", "nr": "qr", "ni": "qi", "ns": "qs", "ng": "qg", "nh": "qh", "ni2": "qi2", "ni3": "qi3"}
PER = {"nc": 1e11, "nr": 1e6, "ni": 1e9, "ns": 1e7, "ng": 1e6, "nh": 2e4}


def storms():
    z = np.load(HERE + "/data/cloud_budget_columns.npz")
    g = lambda k: z[k].astype(D)
    pii = (g("p") / c.P0) ** c.RCP
    q = {k: g(k) for k in ("qc", "qr", "qi", "qs", "qg", "nc", "ni", "nr")}
    strong = (q["qg"].max(0) > 2e-3) & (q["qr"].max(0) > 1e-3)
    q["qh"] = np.where(strong & (q["qg"] > 1e-3), .4 * q["qg"], 0.0); q["qg"] = q["qg"] - q["qh"]
    return dict(p=g("p"), th=g("t") / pii, qv=np.maximum(g("qv"), 1e-8), zf=g("zf") - g("zf")[0], w=g("w"), **q)


def edge(nz=50):
    """Built columns.  A row: name, surface T, relative humidity, first layer, stretching, {species: (base, top, content)}."""
    rows = [
        ("rain in moist warm air", 301, 1.0, 45, 1.052, {"qr": (800, 4000, 2e-3)}), ("rain in dry warm air", 301, .5, 45, 1.052, {"qr": (800, 4000, 2e-3)}),
        ("cloud, warm", 301, 1.0, 45, 1.052, {"qc": (800, 4000, 2e-3)}), ("cloud and rain, warm", 301, 1.0, 45, 1.052, {"qc": (800, 4000, 1.5e-3), "qr": (800, 4000, 1.5e-3)}),
        ("cloud ice", 268, 1.0, 45, 1.052, {"qi": (1000, 5000, 3e-4)}), ("snow", 268, 1.0, 45, 1.052, {"qs": (1000, 5000, 1e-3)}),
        ("graupel", 268, 1.0, 45, 1.052, {"qg": (1000, 5000, 1e-3)}), ("hail", 268, 1.0, 45, 1.052, {"qh": (1000, 5000, 1e-3), "qg": (1000, 5000, 1e-4)}),
        ("snow melts", 285, 1.0, 45, 1.052, {"qs": (1000, 5000, 1e-3)}), ("graupel melts", 285, 1.0, 45, 1.052, {"qg": (1000, 5000, 1e-3)}),
        ("hail melts", 285, 1.0, 45, 1.052, {"qh": (1000, 5000, 1e-3), "qg": (1000, 5000, 1e-4)}), ("cloud freezes", 268, 1.0, 45, 1.052, {"qc": (1000, 5000, 1e-3)}),
        ("rain freezes", 268, 1.0, 45, 1.052, {"qr": (1000, 5000, 1e-3)}), ("too much vapour", 290, 1.02, 45, 1.052, {}),
        ("all species, melting level", 292, 1.0, 45, 1.052, {"qc": (1000, 6000, 1e-3), "qr": (300, 5000, 2e-3), "qi": (4000, 9000, 3e-4), "qs": (2500, 9000, 2e-3), "qg": (2000, 8000, 3e-3), "qh": (1500, 8000, 1e-3)}),
        ("all species, severe", 303, 1.0, 45, 1.052, {"qc": (1000, 9000, 4e-3), "qr": (300, 6000, 8e-3), "qi": (6000, 12000, 1e-3), "qs": (4000, 12000, 3e-3), "qg": (3000, 11000, 1.2e-2), "qh": (0, 10000, 6e-3)}),
        ("thin layers, heavy rain", 301, .9, 8, 1.13, {"qr": (0, 5000, 8e-3), "qc": (500, 3000, 1e-3)}), ("thin layers, hail", 299, .8, 8, 1.13, {"qh": (0, 8000, 8e-3), "qg": (0, 8000, 4e-3), "qr": (0, 5000, 3e-3)}),
        ("thin layers, snow", 270, 1.0, 8, 1.13, {"qs": (0, 6000, 2e-3), "qi": (0, 6000, 3e-4)}), ("thick layers", 300, 1.0, 400, 1.0, {"qr": (0, 6000, 3e-3), "qg": (4000, 9000, 3e-3)}),
        ("very cold ice", 235, 1.1, 45, 1.052, {"qi": (0, 6000, 2e-4), "qs": (0, 6000, 5e-4)}), ("very dry air", 305, .05, 45, 1.052, {"qr": (1500, 5000, 1e-3), "qs": (4000, 7000, 1e-3), "qg": (4000, 7000, 1e-3), "qc": (1500, 5000, 1e-3), "qi": (5000, 7000, 1e-4)}),
        ("traces of all", 290, .9, 45, 1.052, {q: (0, 12000, 1e-8) for q in ("qc", "qr", "qi", "qs", "qg", "qh")}), ("water at the lid", 290, 1.0, 45, 1.052, {"qi": (9000, 25000, 3e-4), "qs": (9000, 25000, 5e-4), "qg": (9000, 25000, 5e-4)})]
    n = len(rows); f = {k: np.zeros((nz, n)) for k in ("p", "th", "qv", "w", *MASS[1:7], *PER)}; f["zf"] = np.zeros((nz + 1, n))
    for i, (_, ts, rh, dz0, grow, sp) in enumerate(rows):
        dz = np.minimum(dz0 * grow ** np.arange(nz), 900.); zf = np.concatenate([[0.], np.cumsum(dz)]); z = .5 * (zf[1:] + zf[:-1])
        t = np.maximum(ts - 6.5e-3 * z, 205.); pw = 1.0e5; p = np.empty(nz)
        for k in range(nz):
            p[k] = pw * np.exp(-.5 * dz[k] * c.G / (287. * t[k])); pw *= np.exp(-dz[k] * c.G / (287. * t[k]))
        es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65)); ei = 611.2 * np.exp(21.8745584 * (t - 273.16) / (t - 7.66))
        e = np.where(t < 273.15, ei, es)
        f["p"][:, i], f["th"][:, i], f["zf"][:, i] = p, t / (p / c.P0) ** c.RCP, zf
        f["qv"][:, i] = np.maximum(rh * .622 * e / np.maximum(p - e, e), 1e-8)
        for q, (lo, hi, amt) in sp.items():
            f[q][:, i] = amt * np.where((z >= lo) & (z < hi), np.maximum(np.sin(np.pi * np.clip((z - lo) / (hi - lo), 0, 1)), .05), 0)
    for num, per in PER.items(): f[num] = f[NUM[num]] * per
    return f, [r[0] for r in rows]


def box():
    """Cells of the storms and of the built columns, in layers 1e8 m deep: no flux divergence worth the name."""
    a, b = storms(), edge()[0]
    keep = np.linspace(0, a["p"].shape[1] - 1, min(4000, a["p"].shape[1])).astype(int)
    f = {k: np.concatenate([a[k][:, keep] if k in a else np.zeros((50, keep.size)), b[k]], 1) for k in b if k != "zf"}
    f["zf"] = np.broadcast_to(np.arange(51)[:, None] * BOX, (51, f["p"].shape[1])).astype(D)
    return f


def warm(nz=50):
    """3 g/kg of cloud between 800 and 3200 m, saturated, no ice anywhere; the drops are left to the scheme."""
    f, _ = edge(); f = {k: v[:, 2:3].repeat(4, 1) for k, v in f.items()}
    z = .5 * (f["zf"][1:] + f["zf"][:-1])
    f["qc"] = np.where((z > 800) & (z < 3200), 3e-3, 0) * np.ones(4)
    f["nc"] = np.where(f["qc"] > 0, 1e8, 0)
    return f


def usedup(nz=6, n=2000):
    f, _ = edge(); f = {k: np.zeros((nz, n)) for k in f if k != "zf"}; o = np.ones((nz, n))
    f["p"], f["zf"] = 35000. * o, np.arange(nz + 1)[:, None] * 1e6 * np.ones((1, n))
    ice = 611.2 * np.exp(21.8745584 * (240. - 273.16) / (240. - 7.66))
    f["th"], f["qv"] = 240. / (.35 ** c.RCP) * o, .622 * ice / (35000. - ice) * o
    f["qi"], f["ni"], f["qr"], f["nr"] = 1e-3 * o, 2e4 * o, 2e-5 * np.linspace(1, 1.02, n) * o, 50. * o
    return f


def make(cfg, f):
    nz, n = f["p"].shape; shape = (nz, cfg.ny, cfg.nx); s = DomainState(cfg)
    full = lambda a, k=nz: cp.asarray(np.asarray(a, dtype=F).reshape(k, cfg.ny, cfg.nx))
    if s.thb.ndim == 3: s.thb[...] = full(f["th"])
    else: s.thb[...] = cp.asarray(f["th"].mean(1).astype(F))
    thb = cp.asnumpy(s.thb).astype(D); thb = thb if thb.ndim == 3 else np.broadcast_to(thb[:, None, None], shape)
    s.thp[...] = full(f["th"].reshape(shape) - thb)
    gz = f["zf"] * c.G
    if s.phb.ndim == 3: s.phb[...] = full(gz, nz + 1)
    else: s.phb[...] = cp.asarray(gz.mean(1).astype(F))
    phb = cp.asnumpy(s.phb).astype(D); phb = phb if phb.ndim == 3 else np.broadcast_to(phb[:, None, None], (nz + 1, *shape[1:]))
    s.php[...] = full(gz.reshape(nz + 1, *shape[1:]) - phb, nz + 1)
    s.p[...] = full(f["p"]); s.qv[...] = full(f["qv"])
    t = f["th"] * (f["p"] / c.P0) ** c.RCP
    s.alt[...] = full(c.RD * t * (1 + c.RVOVRD * f["qv"]) / f["p"])
    if getattr(s, "w", None) is not None and s.w.shape[0] == nz + 1: s.w[...] = full(np.concatenate([np.zeros((1, n)), .5 * (f["w"][1:] + f["w"][:-1]), np.zeros((1, n))]), nz + 1)
    initialize_physics(s, cfg)
    have = [q for q in MASS if getattr(s, q, None) is not None]
    if cfg.mp_physics == 18 and cfg.nssl_hail_on == 0: have.remove("qh")      # carried by the state, not by the scheme
    p3 = "qi" in have and "qs" not in have and "qg" not in have and cfg.mp_physics in (50, 51, 52, 53)
    for q in have[1:]:
        a = f.get(q)
        if a is None: continue
        if p3 and q == "qi": a = f["qi"] + f["qs"] + f["qg"] + f["qh"]
        elif q == "qg" and "qh" not in have: a = f["qg"] + f["qh"]
        elif q == "qs" and "qg" not in have: a = f["qs"] + f["qg"] + f["qh"]
        elif q == "qi" and "qs" not in have and not p3: a = f["qi"] + f["qs"] + f["qg"] + f["qh"]
        getattr(s, q)[...] = full(a)
    for num, q in NUM.items():
        if getattr(s, num, None) is not None and q in have and num in f and getattr(s, num).shape == shape:
            a = f[num] if num in ("nc", "ni", "nr") else np.zeros((nz, n))
            m = cp.asnumpy(getattr(s, q)).astype(D).reshape(nz, n)
            getattr(s, num)[...] = full(np.where((a > 0) & (m > 0), a, m * PER.get(num, 1e6)))
    if p3:
        for name, a in (("qir", .6 * (f["qg"] + f["qh"])), ("qib", .6 * (f["qg"] + f["qh"]) / 500.), ("bir", .6 * (f["qg"] + f["qh"]) / 500.)):
            if getattr(s, name, None) is not None: getattr(s, name)[...] = full(a)
    if getattr(s, "nn", None) is not None: s.nn.fill(1.0e8)
    if cfg.mp_physics == 95:      # Eta Ferrier carries the total and its shares
        s.qt[...] = s.qc + s.qr + s.qs
        s.f_ice_phy[...] = cp.where(s.qt > 0, s.qs / cp.maximum(s.qt, F(1e-20)), F(0)); s.f_rimef_phy.fill(1.0)
        s.f_rain_phy[...] = cp.where(s.qc + s.qr > 0, s.qr / cp.maximum(s.qc + s.qr, F(1e-20)), F(0))
    return s, have


def cam_inputs(s, T, m, P, q):
    """What the physics step hands the CAM scheme: temperature, the weight of the air with its water, some mixing."""
    f = s.physics.fields; nz, n = T.shape; shape = s.p.shape
    pw = cp.zeros((nz + 1, n)); weight = m * (1 + sum(q.values())) * c.G
    pw[:-1] = cp.cumsum(weight[::-1], axis=0)[::-1]
    pw += cp.maximum(P[-1] - .5 * weight[-1], 100.)
    f["cam_t_phy"][...] = T.reshape(shape).astype(cp.float32); f["cam_p8w"][...] = pw.reshape(nz + 1, *shape[1:]).astype(cp.float32)
    f["cam_p_hyd"][...] = (.5 * (pw[1:] + pw[:-1])).reshape(shape).astype(cp.float32)
    f["cam_kvh"][...] = 0; f["cam_kvh"][1:20] = 10.0


def run(spec, name, dt, calls, f, names=None):
    parts = spec.split(","); mp = int(parts[0]); kw = {k: (int(v) if v.lstrip("-").isdigit() else v if v[0].isalpha() else float(v)) for k, v in (x.split("=") for x in parts[1:])}
    nz, n = f["p"].shape; ny = 100 if n == 20000 else 1
    cfg = RunConfig(nx=n // ny, ny=ny, nz=nz, dx=3000., dy=3000., ztop=float(f["zf"][-1].mean()), dt=dt, run_seconds=0., moist=True, mp_physics=mp, use_theta_m=0, **kw)
    s, have = make(cfg, f)
    G = lambda x: x.astype(cp.float64).reshape(nz, n)
    dz = cp.asarray(np.diff(f["zf"], axis=0)); pii = cp.asarray((f["p"] / c.P0) ** c.RCP); P = cp.asarray(f["p"])
    acc = cp.zeros(n); gap = cp.zeros(n); worst = cp.zeros(n); per_call = cp.zeros(n); thr = cp.zeros(n)
    fitA, fitb, amount = None, None, 0.0; rn0 = cp.zeros(n); bad = 0; minq = 0.0; low = 1e30
    num = {k: [0, 0, 0] for k in NUM if getattr(s, k, None) is not None and getattr(s, k).shape == s.qv.shape}
    heat = []
    for it in range(calls):
        T0 = G(s.total_theta()) * pii; q0 = {q: G(getattr(s, q)) for q in have}
        s.alt[...] = (c.RD * T0 * (1 + c.RVOVRD * q0["qv"]) / P).astype(cp.float32).reshape(s.alt.shape)
        rho = 1 / G(s.alt); m = rho * dz
        if mp == 11: cam_inputs(s, T0, m, P, {q: q0[q] for q in have})
        d = microphysics.apply(s, cfg, dt)
        T1 = G(s.total_theta()) * pii; q1 = {q: G(getattr(s, q)) for q in have}
        rn = d.rainnc.astype(cp.float64).reshape(n); pr = rn - rn0; rn0 = rn.copy()
        per_call += d.rainncv.astype(cp.float64).reshape(n)
        held = [q for q in have if not (mp == 11 and q in ("qr", "qs"))]      # CAM's rain and snow are a diagnosed flux, not a store
        dq = sum(q1[q] - q0[q] for q in held); e = (dq * m).sum(0) + pr
        gap += e; acc += pr; worst = cp.maximum(worst, cp.abs(e)); thr += sum((cp.abs(q1[q] - q0[q]) * m).sum(0) for q in have)
        bad += int((~cp.isfinite(T1)).sum()) + sum(int((~cp.isfinite(q1[q])).sum()) for q in have)
        minq = min(minq, min(float(cp.nanmin(q1[q])) for q in have))
        for k in num:
            q, a = q1.get(NUM[k]), G(getattr(s, k))
            if q is None: continue
            num[k][0] += int((q > 1e-8).sum()); num[k][1] += int(((q > 1e-8) & (a * rho < 1e-6)).sum()); num[k][2] += int(((q <= 1e-14) & (a * rho > 1.0)).sum())
        if name == "box":
            # c_pm dT = -(Lv0 + Lv1 t) dqv + (Lf0 + Lf1 t) dqice, in the scheme's own constants: fitted, then the misfit
            ice = sum((q1[q] - q0[q] for q in held if q in ICE), start=cp.zeros_like(T0))
            t = .5 * (T0 + T1) - 273.15; hk = 1004.5 * (1 + .887 * q0["qv"])
            heat.append([x[(cp.abs(q1["qv"] - q0["qv"]) + cp.abs(ice)) > 1e-7] for x in (hk * (T1 - T0), -(q1["qv"] - q0["qv"]), ice, t, dq)])
    A = cp.asnumpy(acc); E = cp.asnumpy(gap); W = cp.asnumpy(worst); PC = cp.asnumpy(per_call)
    row = dict(mp=spec, mode=mode, set=name, dt=dt, calls=calls, columns=n, rain=float(A.mean()), gap=float(E.mean()), absgap=float(np.abs(E).mean()),
               percent=float(100 * E.sum() / max(A.sum(), 1e-12)), abspercent=float(100 * np.abs(E).sum() / max(A.sum(), 1e-12)), worst=float(W.max()),
               moved=float(cp.asnumpy(thr).mean()), percall=float((PC - A).mean()), bad=bad, minq=minq, numbers={k: v for k, v in num.items()})
    if name == "box" and heat:
        h, v, i, t, dq = (cp.asnumpy(cp.concatenate([r[j] for r in heat])) for j in range(5))
        if h.size > 10:
            X = np.stack([v, v * t, i, i * t], 1); wgt = 1.0 / (2.5e6 * np.abs(v) + 3.3e5 * np.abs(i) + 1.0)
            use = np.ones(h.size, bool)
            for _ in range(6):
                coef, *_ = np.linalg.lstsq((X * wgt[:, None])[use], (h * wgt)[use], rcond=None)
                r = h - X @ coef; lim = max(5e-4, 3 * np.median(np.abs(r * wgt))); use = np.abs(r * wgt) < lim
                if use.sum() < 100: use[:] = True; break
            row["heat"] = dict(cells=int(h.size), Lv0=float(coef[0]), Lv1=float(coef[1]), Lf0=float(coef[2]), Lf1=float(coef[3]), outliers=int((np.abs(r) > 0.02 * 1004.5).sum()),
                               worstK=float(np.abs(r).max() / 1004.5), percent=float(100 * np.abs(r).sum() / np.abs(h).sum()), net=float(100 * r.sum() / np.abs(h).sum()),
                               water=float(100 * np.abs(dq).sum() / max(np.abs(v).sum() + np.abs(i).sum(), 1e-30)), worstq=float(np.abs(dq).max()))
    if names:
        row["columns_by_name"] = {nm: [float(A[j]), float(E[j])] for j, nm in enumerate(names)}
    if name == "warm":
        row["warm_rain"] = float(A.mean())
    if name == "usedup":
        row["rain_left"], row["drops_left"] = int((s.qr > 0).sum()), float(s.nr.max())
    return row


for name in sets.split(","):
    f, names = edge() if name == "edge" else ({"storms": storms, "box": box, "warm": warm, "usedup": usedup}[name](), None)
    for dt in ([15.0] if name == "warm" else [float(x) for x in dts.split(",")]):
        calls = 80 if name == "warm" else 1 if name in ("box", "usedup") else max(1, int(round(SPAN / dt)))
        print("PROBE " + json.dumps(run(spec, name, dt, calls, f, names)), flush=True)
