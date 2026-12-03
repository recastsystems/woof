#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Gates of the GFS v17 surface twins (woof.ad.gfsv17.surface) on real columns, binary64.

    python tools/ad/gfsv17/surface_gates.py --dumps DIR --out receipt.json

DIR is a reference pool of the GFS v17 harness (00_pool_before_get_prs_fv3.nc and the per-scheme
dumps, ccpp-physics 8b1a0085).  The bound gfs_v17 group (woof.core.gfs_v17_bind) runs one physics step
on those columns, chained, as the forecast runs it; every call of a surface kernel (both passes of the
surface loop) is captured with its inputs, and on each captured call:

* G1: the twins' recorded trajectory against the forward kernel (words equal);
* TL against centred finite differences of the forward kernel, input field by input field, every
  output, at relative size h and h/10; a column whose finite difference changes between the two sizes
  beyond the linear rate, or whose discrete fields differ between +h and -h, sits on a switch and is
  reported apart (the linearisation holds the trajectory's branch);
* the dot test <TL dx, w> = <dx, AD w> on random dx, w and in the sum-of-squares form (w = TL dx);
* cost: forward, TL and AD kernel time (CUDA events, median of 7) and tape memory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

HUGE_CUT = 1.0e30
SFC_SCHEMES = ("gfs_generic_pre", "gfs_composites_pre", "gfs_composites_inter", "gfs_sfc_diff", "gfs_loop_part1",
               "gfs_loop_part2", "gfs_composites_post", "gfs_sfc_diag", "gfs_sfc_diag_post", "gfs_generic_post")
SFC_DISCRETE = {"islmsk", "islmsk_cice", "dry", "flag_cice", "flag_guess", "flag_iter", "flag_lakefreeze", "icy",
                "wet", "slmsk", "vegtype", "soiltyp", "slopetyp", "use_lake_model", "lake", "kdt"}
NSST_DISCRETE = {"ifd"}
SICE_DISCRETE = {"srflag"}


def load_nc(path, cp):
    import netCDF4
    out = {}
    with netCDF4.Dataset(path) as d:
        d.set_auto_mask(False)
        for k, v in d.variables.items():
            a = v[...]
            if v.ndim == 0:
                out[k] = np.asarray(a).item()
                continue
            a = np.asarray(a)
            if a.dtype.kind == "f":
                a = a.astype(np.float64)
            elif a.dtype.kind in "iub":
                a = a.astype(np.int32)
            else:
                continue
            out[k] = cp.asarray(np.ascontiguousarray(a))
    return out


def capture(dumps, stop_after="GFS_surface_generic_post"):
    """Run the bound group on the pool, chained, and capture every surface kernel call."""
    import cupy as cp
    from woof.core import gfs_group as G
    from woof.core import gfs_v17_bind as B
    from woof.core import gfs_sice_ocean as so
    from woof.core import gfs_surface as gs
    from woof.core.gfs_state import GfsState
    from woof.ocean import nsst

    pool = load_nc(os.path.join(dumps, "00_pool_before_get_prs_fv3.nc"), cp)
    classes = cp.asnumpy(pool["column_class"]) if "column_class" in pool else None
    for cur, start in (("air_temperature", "physics_timestep_initial_air_temperature"),
                       ("x_wind", "physics_timestep_initial_x_wind"), ("y_wind", "physics_timestep_initial_y_wind"),
                       ("tracer_concentration", "physics_timestep_initial_tracer_concentration")):
        if cur not in pool and start in pool:
            pool[cur] = pool[start].copy()
    ncol = int(pool["physics_timestep_initial_air_temperature"].shape[1])
    nlev = int(pool["physics_timestep_initial_air_temperature"].shape[0])
    state = GfsState(fields=pool)
    binder = B.GfsV17Bindings(ncol, nlev, numerics="strict", drag_overrides={"knob_ugwp_tauamp": 7.75e-3},
                              radiation_data=os.environ.get("WOOF_GFS_RADIATION_DATA"))
    bind = binder.bindings()
    calls = []

    orig_launch = gs.GfsSurface._launch

    def launch(self, func, *args):
        base = func
        if self.sfx == "f64" and base in SFC_SCHEMES:
            calls.append(dict(kind="surface", scheme=base, X=self.S.copy(), args=tuple(
                (a.copy() if isinstance(a, cp.ndarray) and a.dtype == cp.int32 else a) for a in args)))
        return orig_launch(self, func, *args)
    gs.GfsSurface._launch = launch

    orig_pass = nsst.run_pass

    def run_pass(inputs, st, flag_bytes, **kw):
        calls.append(dict(kind="nsst", X=cp.stack([cp.asarray(inputs[k], dtype=cp.float64) for k in nsst.INPUTS]
                                                   + [cp.asarray(st[k], dtype=cp.float64) for k in nsst.STATE]),
                          flags=flag_bytes.copy(), kw=dict(kw)))
        return orig_pass(inputs, st, flag_bytes, **kw)
    nsst.run_pass = run_pass

    orig_sice = so.sfc_sice

    def sfc_sice(arrays, *, delt, thsfc_loc):
        calls.append(dict(kind="sice", X=cp.stack([cp.asarray(arrays[k], dtype=cp.float64) for k in so.SICE_IN + so.SICE_INOUT]),
                          flags={k: cp.asarray(arrays[k]).copy() for k in so.SICE_FLAGS}, delt=float(delt),
                          thsfc_loc=bool(thsfc_loc)))
        return orig_sice(arrays, delt=delt, thsfc_loc=thsfc_loc)
    so.sfc_sice = sfc_sice

    ctx = G.StepContext(dt=float(pool["timestep_for_physics"]), kdt=int(pool.get("index_of_timestep", 1)),
                        extra={"dtf": float(pool["timestep_for_dynamics"])})
    try:
        for scheme, it in G.physics_schedule():
            ctx.iteration = it
            n0 = len(calls)
            if scheme == "dcyc2t3" and not os.environ.get("WOOF_GFS_RADIATION_DATA"):
                # no RRTMGP tables on this node: dcyc2t3's outputs replayed from the reference step
                import glob
                ref = load_nc(glob.glob(os.path.join(dumps, "*_dcyc2t3_iter1.nc"))[0], cp)
                for kk, v in ref.items():
                    if kk in pool and hasattr(pool[kk], "shape") and hasattr(v, "shape") and pool[kk].shape == v.shape:
                        pool[kk][...] = v
                    else:
                        pool[kk] = v
                continue
            bind[scheme](state, ctx)
            cp.cuda.Device().synchronize()
            for c in calls[n0:]:
                c["slot"] = scheme
                c["iteration"] = max(it, 1)
            if scheme == stop_after:
                break
    finally:
        gs.GfsSurface._launch = orig_launch
        nsst.run_pass = orig_pass
        so.sfc_sice = orig_sice
    return calls, classes, ncol


# ------------------------------------------------------------------------------------------------
class Case:
    """One captured call: forward F, TL, AD on (rows, n) binary64 arrays."""

    def __init__(self, call, n):
        import cupy as cp
        from woof.ad.gfsv17 import surface as T
        self.call, self.n, self.cp = call, n, cp
        kind = call["kind"]
        if kind == "surface":
            from woof.core.gfs_surface import FIELDS
            from woof.core.kernels import get_kernel
            self.names_in = self.names_out = list(FIELDS)
            self.discrete_in = [f in SFC_DISCRETE for f in FIELDS]
            self.twin = T.SurfaceTwin(n)
            self.fwd = get_kernel("gfs_surface", call["scheme"] + "_f64")
            self.name = call["scheme"]
        elif kind == "nsst":
            from woof.ocean import nsst
            self.names_in = list(nsst.INPUTS) + list(nsst.STATE)
            self.names_out = list(nsst.STATE)
            self.discrete_in = [f in NSST_DISCRETE for f in self.names_in]
            self.twin = T.NsstTwin(n)
            kw = call["kw"]
            self.scal = T.NsstTwin.scalars(call["flags"], timestep=kw["timestep"], kdt=kw["kdt"], solhr=kw["solhr"],
                                           nstf_name1=kw.get("nstf_name1", 2), nstf_name4=kw.get("nstf_name4", 0),
                                           nstf_name5=kw.get("nstf_name5", 0), lseaspray=kw.get("lseaspray", True),
                                           thsfc_loc=kw.get("thsfc_loc", True))
            self.name = "nsst"
        else:
            from woof.core import gfs_sice_ocean as so
            self.names_in = list(so.SICE_IN) + list(so.SICE_INOUT)
            self.names_out = list(so.SICE_INOUT)
            self.discrete_in = [f in SICE_DISCRETE for f in self.names_in]
            self.twin = T.SiceTwin(n)
            fl = call["flags"]
            self.scal = self.twin.scalars(fl["flag_iter"], fl["use_lake_model"], fl["islmsk"], delt=call["delt"],
                                          thsfc_loc=call["thsfc_loc"])
            self.name = "sfc_sice"
        self.out_rows = [self.names_in.index(k) for k in self.names_out]
        self.discrete_out = [self.discrete_in[r] for r in self.out_rows]

    def F(self, X):
        cp, c = self.cp, self.call
        if c["kind"] == "surface":
            S = X.copy()
            args = tuple((a.copy() if isinstance(a, cp.ndarray) and a.dtype == cp.int32 else a) for a in c["args"])
            self.fwd(((self.n + 127) // 128,), (128,), (S, np.int64(self.n)) + args)
            return S
        if c["kind"] == "nsst":
            from woof.ocean import nsst
            nin = len(nsst.INPUTS)
            inputs = {k: X[i].copy() for i, k in enumerate(nsst.INPUTS)}
            st = {k: X[nin + i].copy() for i, k in enumerate(nsst.STATE)}
            nsst.run_pass(inputs, st, c["flags"], **c["kw"])
            return cp.stack([st[k] for k in nsst.STATE])
        from woof.core import gfs_sice_ocean as so
        arrays = {k: X[i].copy() for i, k in enumerate(so.SICE_IN + so.SICE_INOUT)}
        arrays.update({k: v.copy() for k, v in c["flags"].items()})
        so.sfc_sice(arrays, delt=c["delt"], thsfc_loc=c["thsfc_loc"])
        return cp.stack([arrays[k] for k in so.SICE_INOUT])

    def TL(self, X, dX):
        c = self.call
        if c["kind"] == "surface":
            return self.twin.tl(c["scheme"], X, dX, c["args"])
        return self.twin.tl(X, dX, self.scal)

    def AD(self, X, Yb):
        c = self.call
        if c["kind"] == "surface":
            return self.twin.ad(c["scheme"], X, Yb, c["args"])
        return self.twin.ad(X, Yb, self.scal)


def _scale(cp, x):
    a = cp.abs(x)
    ok = a < HUGE_CUT
    nz = a[ok & (a > 0)]
    floor = float(cp.median(nz)) * 1e-2 if nz.size else 1e-6
    return cp.where(ok, cp.maximum(a, floor), 0.0)


def run_case(case, classes, h=1e-6, seed=7):
    cp = case.cp
    X = case.call["X"]
    n = case.n
    rec = dict(scheme=case.name, slot=case.call.get("slot"), iteration=case.call.get("iteration"), columns=n)
    Y0 = case.F(X)
    # G1: the twins' trajectory is the forward's
    Ytl, _ = case.TL(X, cp.zeros_like(X))
    Yad, _ = case.AD(X, cp.zeros((len(case.names_out), n)))
    rec["g1_tl_words_differing"] = int(cp.count_nonzero(Ytl != Y0) - cp.count_nonzero(cp.isnan(Y0) & cp.isnan(Ytl)))
    rec["g1_ad_words_differing"] = int(cp.count_nonzero(Yad != Y0) - cp.count_nonzero(cp.isnan(Y0) & cp.isnan(Yad)))
    rec["g1_fields"] = {case.names_out[k]: [int(cp.count_nonzero((Ytl[k] != Y0[k]) & ~(cp.isnan(Y0[k]) & cp.isnan(Ytl[k])))),
                                            int(cp.count_nonzero((Yad[k] != Y0[k]) & ~(cp.isnan(Y0[k]) & cp.isnan(Yad[k])))),
                                            float(cp.nanmax(cp.abs(Yad[k] - Y0[k]) / cp.maximum(cp.abs(Y0[k]), 1e-300)))]
                        for k in range(len(case.names_out))
                        if bool(cp.any((Ytl[k] != Y0[k]) | (Yad[k] != Y0[k]))) and not bool(cp.all(cp.isnan(Y0[k])))}
    # columns the scheme changes at all
    changed = cp.any((Y0 != X[case.out_rows]) & ~(cp.isnan(Y0) & cp.isnan(X[case.out_rows])), axis=0)
    rec["columns_changed"] = int(cp.count_nonzero(changed))
    disc_out = cp.asarray(np.asarray(case.discrete_out))
    yscale = cp.where(cp.abs(Y0) < HUGE_CUT, cp.abs(Y0), 0.0)
    pairs = []
    switch_any = cp.zeros(n, dtype=bool)
    sw_pairs = 0
    live_pairs = 0
    worst = dict(ratio_dev=0.0, col_rel=0.0)
    ladder = (1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
    okY = cp.isfinite(Y0) & (cp.abs(Y0) < HUGE_CUT)
    for j, name in enumerate(case.names_in):
        if case.discrete_in[j]:
            continue
        s = _scale(cp, X[j])
        if not bool(cp.any(s > 0)):
            continue
        u = cp.zeros_like(X)
        u[j] = s                     # direction; size h multiplies it
        _, dY = case.TL(X, u)        # TL is linear: TL(h u) = h TL(u)
        live = (cp.abs(dY) > 0) & cp.isfinite(dY) & okY
        if j in case.out_rows:       # the identity part of an in-out field is not a derivative to test
            r = case.out_rows.index(j)
            live[r] = live[r] & (dY[r] != u[j])
        live &= ~disc_out[:, None]
        if not bool(cp.any(live)):
            continue
        fds, flips, kinks = {}, {}, {}
        for hh in ladder:
            Yp, Ym = case.F(X + hh * u), case.F(X - hh * u)
            fds[hh] = (Yp - Ym) / (2.0 * hh)
            flips[hh] = cp.any((Yp != Ym) & disc_out[:, None], axis=0)
            # one-sided differences: a kink AT the trajectory (a clamp met exactly, snow or ice at a limit,
            # a fraction at 0 or 1) gives a centred difference of half the branch's slope at every size
            fw, bw = (Yp - Y0) / hh, (Y0 - Ym) / hh
            kinks[hh] = (cp.abs(fw - bw), 1e-6 * cp.maximum(cp.abs(fw), cp.abs(bw)) + 20 * 2.2e-16 * cp.abs(Y0) / hh)
        # a column sits on a switch for this direction when a discrete output flips at the test size, when
        # the trajectory sits on a kink, or when its finite difference is not linear between the test size
        # and ten times smaller
        f6, f7 = fds[1e-6], fds[1e-7]
        rnd = 1e-15 * cp.abs(Y0) / 1e-7 + 1e-300
        nonlin = cp.any((cp.abs(f6 - f7) > 1e-4 * cp.abs(f6) + 10 * rnd) & live, axis=0)
        # a kink keeps its one-sided asymmetry as the size shrinks; smooth curvature loses it with the size
        a6, t6 = kinks[1e-6]
        a5, _ = kinks[1e-5]
        kink = cp.any((a6 > t6) & (a6 > 0.3 * a5) & live, axis=0)
        sw = flips[1e-6] | nonlin | kink
        colive = cp.any(live, axis=0)
        switch_any |= sw & colive
        sw_pairs += int(cp.count_nonzero(sw & colive))
        live_pairs += int(cp.count_nonzero(colive))
        ok = ~sw
        for k in range(len(case.names_out)):
            m = live[k] & ok
            if not bool(cp.any(m)):
                continue
            t = dY[k][m]
            den = float(cp.sum(t * t))
            if den == 0.0:
                continue
            best = None
            for hh in ladder:
                f = fds[hh][k][m]
                if not bool(cp.all(cp.isfinite(f))):
                    continue
                ratio = float(cp.sum(f * t)) / den
                # FD rounding floor at this size, relative to the signal: eps |Y| / (h |TL|)
                floor = float(cp.sum(2.2e-16 * cp.abs(Y0[k][m]) * cp.abs(t))) / (hh * den)
                colrel = cp.abs(f - t) / cp.maximum(cp.abs(t), 2.2e-16 * cp.abs(Y0[k][m]) / hh + 1e-300)
                cand = dict(h=hh, ratio=ratio, rounding_floor=floor, worst_column_rel=float(cp.max(colrel)),
                            columns_within_1e6=int(cp.count_nonzero(colrel <= 1e-6)))
                if best is None or abs(ratio - 1.0) < abs(best["ratio"] - 1.0):
                    best = cand
            if best is None:
                continue
            best.update(input=name, output=case.names_out[k], columns=int(cp.count_nonzero(m)),
                        on_switch=int(cp.count_nonzero(live[k] & sw)),
                        under_fd_rounding=bool(best["rounding_floor"] > 1e-7))
            pairs.append(best)
            if not best["under_fd_rounding"]:
                worst["ratio_dev"] = max(worst["ratio_dev"], abs(best["ratio"] - 1.0))
                worst["col_rel"] = max(worst["col_rel"], best["worst_column_rel"])
    judged = [p for p in pairs if not p["under_fd_rounding"]]
    rec["pairs_tested"] = len(pairs)
    rec["pairs_judged"] = len(judged)
    rec["pairs_under_fd_rounding"] = [(p["input"], p["output"], p["rounding_floor"], p["ratio"]) for p in pairs
                                      if p["under_fd_rounding"]]
    rec["inputs_tested"] = len({p["input"] for p in pairs})
    rec["worst_ratio_dev"] = worst["ratio_dev"]
    rec["worst_column_rel"] = worst["col_rel"]
    rec["pairs_ratio_within_1e6"] = sum(1 for p in judged if abs(p["ratio"] - 1.0) <= 1e-6)
    rec["columns_on_switch"] = int(cp.count_nonzero(switch_any))
    rec["switch_share_of_column_input_pairs"] = sw_pairs / max(1, live_pairs)
    rec["switch_share_of_changed"] = (int(cp.count_nonzero(switch_any & changed)) / max(1, rec["columns_changed"]))
    if classes is not None:
        sw = cp.asnumpy(switch_any)
        rec["switch_by_class"] = {int(c): int(sw[classes == c].sum()) for c in np.unique(classes)}
    rec["pairs"] = sorted(judged, key=lambda p: -abs(p["ratio"] - 1.0))[:40]
    # dot test (non-finite words of the forward, e.g. arithmetic on absent-surface fill values, are counted
    # and left out of both sides: their tangent is not part of the map)
    rng = cp.random.default_rng(seed)
    cont = cp.asarray(~np.asarray(case.discrete_in))
    dX = cp.where(cont[:, None], rng.standard_normal(X.shape) * cp.stack([_scale(cp, X[j]) for j in range(X.shape[0])]), 0.0) * 1e-3
    _, dY = case.TL(X, dX)
    okout = okY & cp.isfinite(dY)
    rec["tl_nonfinite_words_at_finite_outputs"] = int(cp.count_nonzero(okY & ~cp.isfinite(dY)))
    W = cp.where(okout, rng.standard_normal(dY.shape), 0.0)
    _, Xb = case.AD(X, W)
    rec["ad_nonfinite_words_at_perturbed_inputs"] = int(cp.count_nonzero((dX != 0) & ~cp.isfinite(Xb)))
    sd = lambda a, b, m: float(cp.sum(cp.where(m, a * b, 0.0)))
    lhs, rhs = sd(dY, W, okout), sd(dX, Xb, dX != 0)
    rec["dot_random"] = dict(lhs=lhs, rhs=rhs, rel=abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300))
    W2 = cp.where(okout, dY, 0.0)
    _, Xb2 = case.AD(X, W2)
    lhs2, rhs2 = sd(dY, W2, okout), sd(dX, Xb2, dX != 0)
    rec["dot_squares"] = dict(lhs=lhs2, rhs=rhs2, rel=abs(lhs2 - rhs2) / max(abs(lhs2), abs(rhs2), 1e-300))
    # cost
    def timed(fn):
        ts = []
        for _ in range(7):
            a, b = cp.cuda.Event(), cp.cuda.Event()
            a.record(); fn(); b.record(); b.synchronize()
            ts.append(cp.cuda.get_elapsed_time(a, b))
        return float(np.median(ts))
    tf = timed(lambda: case.F(X))
    tt = timed(lambda: case.TL(X, dX))
    ta = timed(lambda: case.AD(X, W))
    rec["cost_ms"] = dict(forward=tf, tl=tt, ad=ta, tl_x=tt / tf, ad_x=ta / tf)
    rec["tape"] = dict(max_nodes=case.twin.tape.max_nodes, peak_nodes=case.twin.tape.peak_nodes(),
                       bytes=case.twin.tape.bytes)
    return rec


def validity(case, steps=(1, 10, 30)):
    """Tangent-linear validity of a prognostic surface model carried over many 360 s steps (NSST, sea
    ice), offline: the atmosphere and the exchange coefficients held at the captured step's values, the
    model's own state carried.  Perturbation of analysis-increment size: +1 K air temperature, +1 m/s
    wind, +1 g/kg humidity (capped at half the humidity), and separately +1 K in the model's own
    temperature state.  Reported per carried field: correlation and amplitude ratio (sum D.TL / sum
    TL.TL) of the tangent-linear evolution against the difference of two nonlinear runs."""
    cp = case.cp
    X0 = case.call["X"]
    names = case.names_in
    out_rows = case.out_rows
    dt = 360.0

    def advance(c_kw, k):
        if case.call["kind"] != "nsst":
            return None
        kw = dict(c_kw)
        kw["kdt"] = int(kw["kdt"]) + k
        kw["solhr"] = (float(kw["solhr"]) + k * dt / 3600.0) % 24.0
        return kw

    def step_F(X, k):
        if case.call["kind"] == "nsst":
            save = case.call["kw"]
            case.call["kw"] = advance(save, k)
            try:
                return case.F(X)
            finally:
                case.call["kw"] = save
        return case.F(X)

    def step_TL(X, dX, k):
        if case.call["kind"] == "nsst":
            from woof.ad.gfsv17 import surface as T
            kw = advance(case.call["kw"], k)
            scal = T.NsstTwin.scalars(case.call["flags"], timestep=kw["timestep"], kdt=kw["kdt"], solhr=kw["solhr"])
            return case.twin.tl(X, dX, scal)
        return case.TL(X, dX)

    atm = {"t1": 1.0, "wind": 1.0, "u1": None, "v1": None, "q1": 1e-3}
    dA = cp.zeros_like(X0)
    for k, v in atm.items():
        if k in names and v is not None:
            j = names.index(k)
            dA[j] = cp.minimum(v, 0.5 * X0[j]) if k == "q1" else v
    if "u1" in names and "v1" in names:   # 1 m/s along the wind
        ju, jv = names.index("u1"), names.index("v1")
        sp = cp.maximum(cp.hypot(X0[ju], X0[jv]), 1e-3)
        dA[ju], dA[jv] = X0[ju] / sp, X0[jv] / sp
    dS = cp.zeros_like(X0)
    for k in ("tref", "tice", "tiice1", "tiice2"):
        if k in names:
            dS[names.index(k)] = 1.0
    res = {}
    for label, d0 in (("atmosphere_1K_1ms_1gkg", dA), ("state_1K", dS)):
        if not bool(cp.any(d0 != 0)):
            continue
        Xb, Xp, dX = X0.copy(), X0 + d0, d0.copy()
        by = {}
        for s in range(1, max(steps) + 1):
            Yb = step_F(Xb, s - 1)
            Yp = step_F(Xp, s - 1)
            _, dY = step_TL(Xb, dX, s - 1)
            Xb[out_rows], Xp[out_rows], dX[out_rows] = Yb, Yp, dY
            if s in steps:
                rows = {}
                for k, r in enumerate(out_rows):
                    D, L = Xp[r] - Xb[r], dX[r]
                    m = (cp.abs(Xb[r]) < HUGE_CUT) & (cp.abs(D) + cp.abs(L) > 0)
                    if not bool(cp.any(m)):
                        continue
                    D, L = D[m], L[m]
                    tt = float(cp.sum(L * L))
                    if tt == 0.0:
                        continue
                    dd = float(cp.sum(D * D))
                    corr = float(cp.sum(D * L)) / max(np.sqrt(dd * tt), 1e-300)
                    rows[case.names_out[k]] = dict(columns=int(m.sum()), corr=corr, amp=float(cp.sum(D * L)) / tt,
                                                   rms_nonlinear=float(np.sqrt(dd / int(m.sum()))))
                by[f"{s}_steps_{s * dt / 3600.0:g}h"] = rows
        res[label] = by
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--h", type=float, default=1e-6)
    ap.add_argument("--validity", action="store_true", help="also the 1, 10 and 30 step validity of NSST and sea ice")
    a = ap.parse_args()
    import cupy as cp
    t0 = time.time()
    calls, classes, n = capture(a.dumps)
    print(f"captured {len(calls)} surface calls on {n} columns in {time.time() - t0:.1f} s", flush=True)
    recs = []
    for c in calls:
        if a.validity and c["kind"] in ("nsst", "sice") and c.get("iteration") == 1:
            case = Case(c, n)
            v = validity(case)
            recs.append(dict(scheme=case.name, slot=c.get("slot"), iteration=1, validity=v))
            for lab, by in v.items():
                for st, rows in by.items():
                    print(f"VALIDITY {case.name} {lab} {st}: " + ", ".join(
                        f"{k} r={x['corr']:.4f} amp={x['amp']:.4f}" for k, x in list(rows.items())[:8]), flush=True)
            json.dump(dict(columns=n, calls=recs), open(a.out, "w"), indent=1)
            continue
        if a.validity:
            continue
        t = time.time()
        case = Case(c, n)
        r = run_case(case, classes, h=a.h)
        r["seconds"] = time.time() - t
        recs.append(r)
        print(f"{r['slot']:32s} it{r['iteration']} {r['scheme']:22s} cols {r['columns_changed']:5d} "
              f"G1 {r['g1_tl_words_differing']}/{r['g1_ad_words_differing']} pairs {r['pairs_judged']:4d}/{r['pairs_tested']:4d} "
              f"worst|r-1| {r['worst_ratio_dev']:.2e} col {r['worst_column_rel']:.2e} "
              f"switch {r['columns_on_switch']:4d} ({100*r['switch_share_of_column_input_pairs']:.2f}%) dot {r['dot_random']['rel']:.1e}/{r['dot_squares']['rel']:.1e} "
              f"cost TL {r['cost_ms']['tl_x']:.1f}x AD {r['cost_ms']['ad_x']:.1f}x peak {r['tape']['peak_nodes']}",
              flush=True)
        json.dump(dict(device=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), h=a.h, columns=n,
                       classes={int(k): int(v) for k, v in zip(*np.unique(classes, return_counts=True))} if classes is not None else None,
                       calls=recs), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
