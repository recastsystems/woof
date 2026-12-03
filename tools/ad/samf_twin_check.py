#!/usr/bin/env python3
"""Proof of the GFS v17 convection twin (woof.ad.samf_twin) on real 60 km columns.

  samf_twin_check.py --cols DIR --out result.json [--tests t1,fd,dot,cost,valid] [--replicate N]

t1    : twin primal (double) and the TL/AD values against the forward chain (woof.core.samf_ccpp, fast numerics)
fd    : TL against centred finite differences of the FORWARD chain, every input group x every output field, at
        five sizes; per column the switch test (centred residual not falling ~h^2 between sizes, or an integer
        output changing between x+h and x-h) separates on-switch columns, reported apart
dot   : <TL dx, ybar> against <dx, AD ybar>, random dx on every input and ybar on every output
cost  : forward, TL and AD time for the column set (and replicated to the whole mesh), tape and memory
valid : TL validity over 1 call, 10 calls (1 h) and 30 calls (3 h) of 360 s in a convection-only column model
        whose large-scale forcing is held at the value that keeps each analysis column steady; perturbations of
        analysis-increment size (1 K, 1 m/s, 1 g/kg, smooth in the vertical); correlation and amplitude ratio of
        the TL evolution against the difference of two nonlinear runs, by field

WOOF-ArWen contribution, Apache-2.0.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import cupy as cp

from woof.core import samf_ccpp as S
from woof.ad import samf_twin as T

ap = argparse.ArgumentParser()
ap.add_argument("--cols", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tests", default="t1,fd,dot,cost,valid")
ap.add_argument("--replicate", type=int, default=80)
ap.add_argument("--seed", type=int, default=20261201)
ap.add_argument("--ncol", type=int, default=0)
ap.add_argument("--multiplicative", action="store_true")
a = ap.parse_args()
tests = set(a.tests.split(","))
rng = np.random.default_rng(a.seed)

sc = open(os.path.join(a.cols, "scalars.txt")).read().split()
ncol, km, nn, ntr, ntk, ntrac, progsig, first, restart = (int(v) for v in sc[:9])
delt = float(sc[9])
NC0 = ncol
if a.ncol:
    ncol = min(ncol, a.ncol)


def rd(name, shape, dt=np.float64):
    x = np.fromfile(os.path.join(a.cols, name + ".bin"), dtype=dt).reshape(shape[:-1] + (NC0,))
    return cp.asarray(np.ascontiguousarray(x[..., :ncol]))


X0 = dict(gt0=rd("t1", (km, 0)), gu0=rd("u1", (km, 0)), gv0=rd("v1", (km, 0)), gq0=rd("gq0", (ntrac, km, 0)),
          clw=rd("qtr", (nn, km, 0)), prsl=rd("prslp", (km, 0)), delp=rd("delp", (km, 0)), phil=rd("phil", (km, 0)),
          dot=rd("dot", (km, 0)), q=rd("q", (km, 0)), prevsq=rd("prevsq", (km, 0)), qmicro=rd("qmicro", (km, 0)),
          tkeh=rd("tkeh", (km + 1, 0)), tmf=rd("tmf", (ntrac, km, 0)), psp=rd("psp", (0,)),
          garea=rd("garea", (0,)), hpbl=rd("hpbl", (0,)), sigmain=rd("sigmain", (km, 0)),
          sigmaout=rd("sigmaout", (km, 0)), ca_deep=rd("ca_deep", (0,)), cnvw=rd("cnvw", (km, 0)),
          cnvc=rd("cnvc", (km, 0)))
KI = dict(kcnv=rd("kcnv", (0,), np.int32), islimsk=rd("islimsk", (0,), np.int32))
CLS = np.fromfile(os.path.join(a.cols, "column_class.bin"), dtype=np.int32)[:ncol]
q1_matches = bool(cp.array_equal(X0["gq0"][0], rd("q1", (km, 0))))
settings = S.SamfSettings(progsigma=bool(progsig))
res = {"columns": ncol, "levels": km, "delt": delt, "progsigma": bool(progsig), "first_time_step": bool(first),
       "q1_is_gq0_row1": q1_matches, "classes": {int(k): int(v) for k, v in zip(*np.unique(CLS, return_counts=True))},
       "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode()}

BUFS = {"ten_t": "ten_t", "ten_u": "ten_u", "ten_v": "ten_v", "ten_q": "ten_q", "dqtr": "dqtr", "ud_mf": "ud_mf",
        "dd_mf": "dd_mf", "dt_mf": "dt_mf", "cnvw": "cnvw", "cnvc": "cnvc", "omegain": "omegain",
        "omegaout": "omegaout", "qlcn": "qlcn", "qicn": "qicn", "w_upi": "w_upi", "cf_upi": "cf_upi",
        "cnv_mfd": "cnv_mfd", "cnv_dqldt": "cnv_dqldt", "clcn": "clcn", "cnv_fice": "cnv_fice",
        "cnv_ndrop": "cnv_ndrop", "cnv_nice": "cnv_nice", "cldwrk_b": "cldwrk", "rn": "rn", "rainevap": "rainevap",
        "maxmf": "maxmf"}
STATE = ["gt0", "gu0", "gv0", "gq0", "clw", "prsl", "delp", "phil", "dot", "q", "prevsq", "qmicro", "tkeh", "tmf",
         "psp", "garea", "hpbl", "sigmain", "sigmaout", "ca_deep", "cnvw_phy_f3d", "rainc", "cldwrk"]
FWD = S.SamfGfsV17(km, ncol, numerics="fast", settings=settings)


ONE = ("psp", "garea", "hpbl", "ca_deep", "rainc", "cldwrk")


def fshape(n):
    if n in ("gq0", "tmf"):
        return (ntrac, km, ncol)
    if n == "clw":
        return (nn, km, ncol)
    if n == "tkeh":
        return (km + 1, ncol)
    if n in ONE:
        return (ncol,)
    return (km, ncol)


def fwd(x):
    """The real forward chain (woof.core.samf_ccpp, fast binary64) on a copy of x; outputs in the twin's names."""
    b = FWD.buf
    for tn, bn in BUFS.items():
        if tn in x:
            b[bn][...] = x[tn].reshape(b[bn].shape)
        else:
            b[bn][...] = 0.0
    st = {}
    for n in STATE:
        st[n] = cp.ascontiguousarray(x[n].reshape(fshape(n))).copy() if n in x else cp.zeros(fshape(n))
    st["kcnv"] = KI["kcnv"].copy()
    st["islimsk"] = KI["islimsk"]
    out = FWD.chain(st, delt=delt, first_time_step=bool(first), restart=bool(restart))
    y = {n: st[n] for n in STATE}
    for tn, bn in BUFS.items():
        y[tn] = b[bn].copy()
    y["rn_deep"] = out["deep"]["rn"]
    y["ud_mf_deep"] = out["deep"]["ud_mf"]
    y["dt_mf_deep"] = out["deep"]["dt_mf"]
    ints = dict(kcnv=st["kcnv"], kbot=out["shallow"]["kbot"], ktop=out["shallow"]["ktop"],
                kbot_deep=out["deep"]["kbot"], ktop_deep=out["deep"]["ktop"])
    return y, ints


tw = {m: T.SamfChainTwin(km, ncol, mode=m, settings=settings,
                         tile=min(ncol, 2048 if m != "ad" else int(os.environ.get("AD_TILE", "256"))))
      for m in ("primal", "tl", "ad")}
ACT = tw["tl"].active
WORDS = dict(zip(ACT, tw["tl"].words.tolist()))


def full(x):
    return {n: (x[n] if n in x else cp.zeros((WORDS[n], ncol))).reshape(WORDS[n], ncol) for n in ACT}


def twin(mode, x, d=None):
    y, g, ints = tw[mode].run(x, dx=d if mode == "tl" else None, ybar=d if mode == "ad" else None, kints=KI,
                              delt=delt, first_time_step=bool(first), restart=bool(restart))
    return y, g, ints


xf = full(X0)
y0, i0 = fwd(X0)
y0 = full(y0)

# ------------------------------------------------------------------ T1
if "t1" in tests:
    t1 = {}
    for mode in ("primal", "tl", "ad"):
        yt, _, it = twin(mode, X0, {n: cp.zeros_like(xf[n]) for n in ACT})
        diff = {}
        for n in ACT:
            r = y0[n]
            g = yt[n].reshape(r.shape)
            nd = int((r != g).sum())
            if nd:
                diff[n] = [nd, float(cp.abs(r - g).max() / max(float(cp.abs(r).max()), 1e-300))]
        idiff = {n: int((i0[n] != it[n]).sum()) for n in i0}
        t1[mode] = {"fields_differing": diff, "int_words_differing": idiff}
    res["t1"] = t1
    print("T1", json.dumps(t1)[:2000], flush=True)

# ------------------------------------------------------------------ input groups and scales
TR = list(S.GFSV17_TEMPO.names)


def groups():
    """(label, array, row or None, scale per word as a cupy array): one input direction each."""
    g = [("gt0", "gt0", None, 1.0), ("gu0", "gu0", None, 1.0), ("gv0", "gv0", None, 1.0)]
    for r, nm in enumerate(TR):
        g.append((f"gq0[{nm}]", "gq0", r, None))
    for r in range(nn):
        g.append((f"clw[{r}]", "clw", r, None))
    for n in ("prsl", "delp", "phil", "psp", "garea"):
        g.append((n, n, None, "rel"))
    for n in ("dot", "q", "prevsq", "qmicro", "tkeh", "tmf", "hpbl", "cnvw", "cnvc", "cnvw_phy_f3d", "rainc",
              "cldwrk", "sigmain", "sigmaout", "ca_deep"):
        g.append((n, n, None, None))
    return g


def direction(name, row, scale):
    x = xf[name]
    d = cp.zeros_like(x)
    nw = WORDS[name]
    if row is not None:
        sl = slice(row * km, (row + 1) * km)
        base = x[sl]
    else:
        sl = slice(0, nw)
        base = x
    noise = cp.asarray(rng.standard_normal(base.shape))
    if scale == "rel":
        s = 1e-3 * cp.abs(base)
    elif scale is None:
        rms = float(cp.sqrt(cp.mean(base * base)))
        # --multiplicative: tracers moved by 10 % of their own value only, so no word crosses zero (the
        # positivity limits of the tracer transport stay on the trajectory's side)
        add = 0.0 if a.multiplicative else 0.01 * rms
        s = 0.1 * cp.abs(base) + add if name in ("gq0", "clw", "q", "prevsq", "tkeh") else \
            cp.full(base.shape, rms if rms > 0 else 1e-6)
        if name in ("gq0", "q", "prevsq") and (row in (None, 0)):
            s = cp.minimum(1e-3, 0.2 * cp.abs(base) + 1e-7)
    else:
        s = cp.full(base.shape, float(scale))
    d[sl] = noise * s
    return d


INTN = ("kcnv", "kbot", "ktop", "kbot_deep", "ktop_deep")


def incr(y, x):
    """The chain's change: outputs minus their inputs (the identity part is the same in both)."""
    return {n: y[n].reshape(WORDS[n], ncol) - x[n].reshape(WORDS[n], ncol) for n in ACT}


# ------------------------------------------------------------------ FD
if "fd" in tests:
    H = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    fd_res = {}
    worst_ratio_dev = 0.0
    onswitch_any = np.zeros(ncol, bool)
    for label, name, row, scale in groups():
        d = direction(name, row, scale)
        dx = {n: cp.zeros_like(xf[n]) for n in ACT}
        dx[name] = d
        _, dyt, _ = twin("tl", xf, dx)
        tl = {n: dyt[n].reshape(WORDS[n], ncol) - dx[n] for n in ACT}
        tlnorm = {n: cp.sqrt((tl[n] ** 2).sum(axis=0)) for n in ACT}
        if all(float(v.max()) == 0.0 for v in tlnorm.values()):
            fd_res[label] = {"tl_zero": True}
        fds, intflip, resid = [], [], []
        tn = cp.zeros(ncol)
        for n in ACT:
            tn += (tl[n] ** 2).sum(axis=0)
        tn = cp.sqrt(tn)
        fmax = cp.zeros(ncol)
        fmin = cp.full(ncol, cp.inf)
        for h in H:
            xp = {n: xf[n] + h * dx[n] for n in ACT}
            xm = {n: xf[n] - h * dx[n] for n in ACT}
            yp, ip = fwd(xp)
            ym, im = fwd(xm)
            yp, ym = full(yp), full(ym)
            # the chain's change on each side ((y - x) is exactly 0 where nothing convects), then centred
            fd = {n: ((yp[n] - xp[n]) - (ym[n] - xm[n])) / (2 * h) for n in ACT}
            fds.append(fd)
            flip = np.zeros(ncol, bool)
            for n in INTN:
                flip |= cp.asnumpy(ip[n] != im[n])
            intflip.append(flip)
            num = cp.zeros(ncol)
            fn = cp.zeros(ncol)
            for n in ACT:
                num += ((fd[n] - tl[n]) ** 2).sum(axis=0)
                fn += (fd[n] ** 2).sum(axis=0)
            resid.append(cp.sqrt(num))
            fmax = cp.maximum(fmax, cp.sqrt(fn))
            fmin = cp.minimum(fmin, cp.sqrt(fn))
        resid = cp.stack(resid)                          # (size, col): |FD - TL| over every output
        rel = resid / cp.maximum(tn, 1e-300)[None, :]
        best_i = cp.argmin(rel, axis=0)
        best_rel = rel[best_i, cp.arange(ncol)]
        # no derivative either side (no convection, an input the chain does not read): TL exactly zero and the
        # centred difference at the rounding floor of (x + h dx + change) - (x + h dx) at some size, below 1e-9 |dx|
        # (that floor grows as 1/h, so the size with the least of it is the one read)
        dxn = cp.sqrt(sum((dx[n] ** 2).sum(axis=0) for n in ACT))
        zero = (tn == 0) & (fmin <= 1e-9 * dxn)
        agree = (tn > 0) & (best_rel <= 1e-6)
        sw = ~(zero | agree)
        sw_tl0 = sw & (tn == 0)                          # FD moves, TL zero: a column sitting on a trigger
        flips_all = np.logical_and.reduce(intflip)
        flips_any = np.logical_or.reduce(intflip)
        bi = cp.asnumpy(best_i)
        fields = {}
        for n in ACT:
            t = tl[n]
            if not bool(agree.any()) or float((t[:, agree] ** 2).sum()) == 0.0:
                continue
            fb = cp.zeros_like(t)
            for i in range(len(H)):
                m = cp.asarray(bi == i) & agree
                fb[:, m] = fds[i][n][:, m]
            ta, fa = t[:, agree], fb[:, agree]
            ratio = float((fa * ta).sum() / (ta * ta).sum())
            cn = cp.sqrt((ta * ta).sum(axis=0))
            sig = cn > 1e-8 * float(cn.max())
            colr = cp.sqrt(((fa - ta) ** 2).sum(axis=0))[sig] / cn[sig]
            fields[n] = {"ratio": ratio, "worst_col_rel": float(colr.max()) if colr.size else 0.0}
        dev = max([abs(v["ratio"] - 1) for v in fields.values()] or [0.0])
        worst_ratio_dev = max(worst_ratio_dev, dev)
        swn = cp.asnumpy(sw)
        onswitch_any |= swn
        sizes = {str(h): int(((bi == i) & cp.asnumpy(agree)).sum()) for i, h in enumerate(H)}
        fd_res[label] = {"zero_both": int(zero.sum()), "agree_1e-6": int(agree.sum()), "on_switch": int(sw.sum()),
                         "on_switch_tl_zero_fd_moves": int(sw_tl0.sum()),
                         "on_switch_with_int_flip_at_every_size": int((swn & flips_all).sum()),
                         "on_switch_with_int_flip_at_some_size": int((swn & flips_any).sum()),
                         "on_switch_by_class": {int(k): int(swn[CLS == k].sum()) for k in np.unique(CLS)},
                         "agree_best_size_counts": sizes, "worst_ratio_dev": dev, "fields": fields,
                         "on_switch_median_rel": float(cp.median(best_rel[sw & (tn > 0)])) if bool((sw & (tn > 0)).any()) else None}
        print(f"FD {label:14s} zero {int(zero.sum()):4d} agree {int(agree.sum()):4d} switch {int(sw.sum()):4d} "
              f"worst |ratio-1| {dev:.2e} sizes {sizes}", flush=True)
    res["fd"] = {"worst_ratio_dev": worst_ratio_dev, "on_switch_any_direction": int(onswitch_any.sum()),
                 "on_switch_any_by_class": {int(k): int(onswitch_any[CLS == k].sum()) for k in np.unique(CLS)},
                 "sizes": H, "groups": fd_res}

# ------------------------------------------------------------------ dot test
if "dot" in tests:
    dots = []
    for trial in range(3):
        dx = {n: cp.zeros_like(xf[n]) for n in ACT}
        for label, name, row, scale in groups():
            dx[name] = dx[name] + direction(name, row, scale)
        ybar = {n: cp.asarray(rng.standard_normal(xf[n].shape)) for n in ACT}
        _, dy, _ = twin("tl", xf, dx)
        _, xbar, _ = twin("ad", xf, ybar)
        lhs_col = sum((dy[n].reshape(WORDS[n], ncol) * ybar[n]).sum(axis=0) for n in ACT)
        rhs_col = sum((dx[n] * xbar[n].reshape(WORDS[n], ncol)).sum(axis=0) for n in ACT)
        lhs, rhs = float(lhs_col.sum()), float(rhs_col.sum())
        colrel = cp.abs(lhs_col - rhs_col) / cp.maximum(cp.abs(lhs_col), cp.abs(rhs_col))
        dots.append({"lhs": lhs, "rhs": rhs, "rel": abs(lhs - rhs) / max(abs(lhs), abs(rhs)),
                     "worst_column_rel": float(colrel.max())})
        print("DOT", dots[-1], flush=True)
    peak = int(tw["ad"].peak.get()[0])
    res["dot"] = {"trials": dots, "worst_rel": max(d["rel"] for d in dots),
                  "worst_column_rel": max(d["worst_column_rel"] for d in dots), "tape_peak_nodes_per_column": peak}

# ------------------------------------------------------------------ cost
if "cost" in tests:
    def timed(fn, n=5):
        fn(); cp.cuda.Device().synchronize()
        ts = []
        for _ in range(n):
            e0, e1 = cp.cuda.Event(), cp.cuda.Event()
            e0.record(); fn(); e1.record(); e1.synchronize()
            ts.append(cp.cuda.get_elapsed_time(e0, e1))
        return float(np.median(ts))
    dx = {n: cp.zeros_like(xf[n]) for n in ACT}
    dx["gt0"] = direction("gt0", None, 1.0)
    ybar = {n: cp.asarray(rng.standard_normal(xf[n].shape)) for n in ACT}
    c = {"columns": ncol}
    c["forward_ms"] = timed(lambda: fwd(X0))
    c["primal_twin_ms"] = timed(lambda: twin("primal", xf))
    c["tl_ms"] = timed(lambda: twin("tl", xf, dx))
    c["ad_ms"] = timed(lambda: twin("ad", xf, ybar))
    aos = T.SamfChainTwin(km, ncol, mode="ad", settings=settings, tile=tw["ad"].nt, tape="aos")
    c["ad_aos_tape_ms"] = timed(lambda: aos.run(xf, ybar=ybar, kints=KI, delt=delt, first_time_step=bool(first),
                                                restart=bool(restart)))
    del aos
    c["tl_x_forward"] = c["tl_ms"] / c["forward_ms"]
    c["ad_x_forward"] = c["ad_ms"] / c["forward_ms"]
    c["ad_tape_bytes_per_column"] = int(tw["ad"].peak.get()[0]) * 32
    c["ad_tape_reserved_bytes"] = int(tw["ad"].nodes.nbytes + tw["ad"].adj.nbytes)
    c["ad_arena_ws_bytes_per_column"] = int((tw["ad"].arena.nbytes + tw["ad"].ws.nbytes) / tw["ad"].nt)
    c["tl_arena_ws_bytes_per_column"] = int((tw["tl"].arena.nbytes + tw["tl"].ws.nbytes) / tw["tl"].nt)
    res["cost"] = c
    print("COST", c, flush=True)

# ------------------------------------------------------------------ TL validity
if "valid" in tests:
    STATEV = ["gt0", "gu0", "gv0", "gq0", "clw", "tkeh"]
    ACC = ("rainc", "cldwrk")
    # large-scale forcing held at the value that keeps each analysis column steady: F = x0 - chain(x0)
    F = {n: xf[n] - y0[n] for n in STATEV}

    def step_nl(x):
        y, _ = fwd(x)
        y = full(y)
        nx = dict(y)
        for n in STATEV:
            nx[n] = y[n] + F[n]
        for n in ACC:
            nx[n] = cp.zeros_like(y[n])
        for n in ("prsl", "delp", "phil", "dot", "q", "prevsq", "qmicro", "tmf", "psp", "garea", "hpbl",
                  "sigmain", "ca_deep"):
            nx[n] = xf[n]
        return nx, y

    def step_tl(x, d):
        y, dy, _ = twin("tl", x, d)
        nd = {n: dy[n].reshape(WORDS[n], ncol) for n in ACT}
        for n in ACC:
            nd[n] = cp.zeros_like(nd[n])
        for n in ("prsl", "delp", "phil", "dot", "q", "prevsq", "qmicro", "tmf", "psp", "garea", "hpbl",
                  "sigmain", "ca_deep"):
            nd[n] = cp.zeros_like(nd[n])
        return nd, dy

    def smooth_noise(shape, amp):
        z = cp.asarray(rng.standard_normal(shape))
        for _ in range(3):
            z[1:-1] = 0.25 * z[:-2] + 0.5 * z[1:-1] + 0.25 * z[2:]
        z /= cp.sqrt(cp.mean(z * z))
        return amp * z

    def pert(kind, amp=1.0):
        d = {n: cp.zeros_like(xf[n]) for n in ACT}
        if kind in ("T", "all"):
            d["gt0"] = smooth_noise((km, ncol), 1.0)
        if kind in ("uv", "all"):
            d["gu0"] = smooth_noise((km, ncol), 1.0)
            d["gv0"] = smooth_noise((km, ncol), 1.0)
        if kind in ("q", "all"):
            qv = xf["gq0"][:km]
            dq = smooth_noise((km, ncol), 1e-3)
            dq = cp.clip(dq, -0.2 * qv, 0.2 * qv)     # 1 g/kg, held inside 20 % of the local humidity
            d["gq0"] = d["gq0"].copy()
            d["gq0"][:km] = dq
        return {n: amp * v for n, v in d.items()}

    FIELDS = {"T": ("gt0", slice(None)), "u": ("gu0", slice(None)), "v": ("gv0", slice(None)),
              "qv": ("gq0", slice(0, km)), "qc": ("gq0", slice(km, 2 * km)), "qi": ("gq0", slice(3 * km, 4 * km)),
              "tke": ("gq0", slice(8 * km, 9 * km)), "o3": ("gq0", slice(9 * km, 10 * km)),
              "rain_step": ("rainc", slice(None)), "cnvw": ("cnvw_phy_f3d", slice(None))}
    valid = {}
    base = dict(xf)
    for kind, amp in (("T", 1.0), ("uv", 1.0), ("q", 1.0), ("all", 1.0), ("all", 1e-2), ("all", 1e-4), ("all", 1e-6)):
        d0 = pert(kind, amp)
        xa, xb, dd = dict(base), {n: base[n] + d0[n] for n in ACT}, dict(d0)
        out = {}
        for n_call in range(1, 31):
            xa_next, ya = step_nl(xa)
            xb_next, yb = step_nl(xb)
            dd_next, dyt = step_tl(xa, dd)
            if n_call in (1, 10, 30):
                rec = {}
                g0 = cp.sqrt((d0["gt0"] ** 2).sum(axis=0) + (d0["gu0"] ** 2).sum(axis=0) + (d0["gv0"] ** 2).sum(axis=0)
                             + 1e6 * (d0["gq0"][:km] ** 2).sum(axis=0))
                g1 = cp.sqrt((dd_next["gt0"] ** 2).sum(axis=0) + (dd_next["gu0"] ** 2).sum(axis=0)
                             + (dd_next["gv0"] ** 2).sum(axis=0) + 1e6 * (dd_next["gq0"][:km] ** 2).sum(axis=0))
                grow = g1 / cp.maximum(g0, 1e-300)
                bounded = grow <= 10.0
                rec["tl_growth_gt10_cols"] = int((~bounded).sum())
                rec["tl_growth_gt10_by_class"] = {int(k): int(((~bounded).get() & (CLS == k)).sum()) for k in np.unique(CLS)}
                for f, (nm, sl) in FIELDS.items():
                    for subset, mask in (("bounded", bounded),):
                        if f == "rain_step":
                            nlb = (yb[nm] - ya[nm]).reshape(WORDS[nm], ncol)[sl][:, mask].ravel()
                            tlb = dyt[nm].reshape(WORDS[nm], ncol)[sl][:, mask].ravel()
                        else:
                            nlb = (xb_next[nm] - xa_next[nm])[sl][:, mask].ravel()
                            tlb = dd_next[nm][sl][:, mask].ravel()
                        a_, b_ = float(cp.sqrt((nlb * nlb).sum())), float(cp.sqrt((tlb * tlb).sum()))
                        den = float(cp.sqrt(((nlb - nlb.mean()) ** 2).sum() * ((tlb - tlb.mean()) ** 2).sum()))
                        rec[f + "@" + subset] = {"corr": float(((nlb - nlb.mean()) * (tlb - tlb.mean())).sum()) / den if den > 0 else None,
                                                 "amp_ratio": b_ / a_ if a_ > 0 else None}
                    srcn = nm
                    if f == "rain_step":
                        nl = (yb[nm] - ya[nm])[sl].ravel()
                        tl = dyt[nm].reshape(WORDS[nm], ncol)[sl].ravel()
                    else:
                        nl = (xb_next[nm] - xa_next[nm])[sl].ravel()
                        tl = dd_next[nm][sl].ravel()
                    nn_, tt = float(cp.sqrt((nl * nl).sum())), float(cp.sqrt((tl * tl).sum()))
                    corr = float(((nl - nl.mean()) * (tl - tl.mean())).sum() /
                                 max(float(cp.sqrt(((nl - nl.mean()) ** 2).sum() * ((tl - tl.mean()) ** 2).sum())), 1e-300))
                    rec[f] = {"corr": corr, "amp_ratio": tt / nn_ if nn_ > 0 else None, "nl_rms": nn_ / max(nl.size, 1) ** 0.5}
                # columns whose deep/shallow trigger differs between the two nonlinear runs at this call
                _, ia = fwd(xa)
                _, ib = fwd(xb)
                rec["trigger_flipped_cols"] = int((ia["kcnv"] != ib["kcnv"]).sum())
                rec["cloud_bounds_moved_cols"] = int(((ia["kbot_deep"] != ib["kbot_deep"]) |
                                                      (ia["ktop_deep"] != ib["ktop_deep"]) |
                                                      (ia["kbot"] != ib["kbot"]) | (ia["ktop"] != ib["ktop"])).sum())
                out[{1: "1_step", 10: "1_h", 30: "3_h"}[n_call]] = rec
                print("VALID", kind, amp, n_call, json.dumps({k: (v if isinstance(v, int) else
                      {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})
                      for k, v in rec.items()})[:1500], flush=True)
            xa, xb, dd = xa_next, xb_next, dd_next
        valid[f"{kind}@{amp:g}"] = out
    res["valid"] = {"model": "convection-only column model, 360 s calls, large-scale forcing held at x0 - chain(x0) "
                             "(each analysis column steady), perturbations smooth in the vertical",
                    "runs": valid}

json.dump(res, open(a.out, "w"), indent=1)
print("WROTE", a.out)
