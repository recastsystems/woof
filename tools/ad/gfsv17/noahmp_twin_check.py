#!/usr/bin/env python3
"""Prove the GFS v17 Noah-MP twin (woof.ad.gfsv17.noahmp) on real columns, in binary64.

    python tools/ad/gfsv17/noahmp_twin_check.py COLUMNS.nc [COLUMNS2.nc ...] --out RESULT.json
        [--h 1e-4] [--chunk 256] [--max-nodes N] [--only primal,dot,fd]

COLUMNS.nc: a harness columns file of noahmpdrv_run's inputs by CCPP standard name (gfsv17/noahmp-gfs/ref/run
c55-2024052112.noahmpdrv.in.nc: 2,048 columns of the 60 km case; tools/noahmp_gfs/make_noahmp_columns.py).

primal  the twin's own forward words (TL kernel, zero tangent) against the engine kernel NoahmpGFS('f64'):
        words that differ, worst relative difference (adjoint guide G1).
dot     <TL dx, w> against <dx, AD w> for a random direction over every active input and random weights over
        every active output (G2, T3): relative difference.
fd      for EVERY active input field separately, the tangent-linear against the centred finite difference of the
        engine's own forward kernel at sizes h and h/2 of the field's scale, for EVERY output field.  A column is
        ON A SWITCH for that input when the two centred differences disagree (a branch flips inside +-h): it is
        reported apart.  On the others: relative error ||FD - TL|| / ||TL|| per (input, output) pair, pairs under
        the rounding floor of the difference counted apart.
"""
from __future__ import annotations

import argparse
import json
import time
import sys

import numpy as np

EPS = np.finfo(np.float64).eps
#: Outputs the forward leaves undefined on some columns: noahmpdrv_run's local albedo_direct_snow /
#: albedo_diffuse_snow (dimension 2) are set only when albedo() runs (sunlit columns), as in the Fortran, and the CCPP
#: diagnostics copy them out on every column.  Their words on the other columns are whatever the thread's local memory
#: held, so they differ run to run; they are left out of every comparison here (reported to the forward's owner).
UNDEFINED_OUTPUTS = ("albedo_direct_snow_ccpp", "albedo_diffuse_snow_ccpp")


def load_columns(paths, layout):
    import netCDF4 as nc
    arrays, scalars, classes = {}, {}, None
    ncols = []
    for p in paths:
        D = nc.Dataset(p)
        n = D.dimensions["col"].size
        ncols.append(n)
        for f in layout["drv_args"]:
            nm, std = f["name"], f.get("std")
            if f["kind"] == "array":
                if std and std in D.variables:
                    v = np.array(D[std][:])
                    dt = {"real_t": np.float64, "int": np.int32, "bool": np.bool_}[f["ctype"]]
                    arrays.setdefault(nm, []).append(v.astype(dt))
            elif f["kind"] == "scalar" and std and std in D.variables and nm not in scalars:
                scalars[nm] = np.array(D[std][:]).item()
        if "column_class" in D.variables:
            c = np.array(D["column_class"][:])
            classes = c if classes is None else np.concatenate([classes, c])
        D.close()
    out = {k: np.concatenate(v, axis=-1) for k, v in arrays.items() if len(v) == len(paths)}
    return out, scalars, sum(ncols), classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("columns", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ladder", default="1e-2,1e-3,1e-4", help="sizes h of the finite-difference ladder (x scale)")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--max-nodes", type=int, default=600_000)
    ap.add_argument("--only", default="primal,dot,fd")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--fields", default="", help="comma list of input fields for fd (default: every active one)")
    a = ap.parse_args()
    import cupy as cp
    from woof.core.noahmp_gfs import NoahmpGFS
    from woof.ad.gfsv17.noahmp import NoahmpGFSTwin, manifest
    only = set(a.only.split(","))
    twin = NoahmpGFSTwin()
    layout = twin.layout
    host, scalars, ncol, classes = load_columns(a.columns, layout)
    scalars.setdefault("itime", 1)
    for k in ("thsfc_loc", "cpllnd", "cpllnd2atm", "do_mynnsfclay"):
        scalars.setdefault(k, k == "thsfc_loc")
    run_col = host["dry"].astype(bool) & host["flag_iter"].astype(bool)
    R = {"columns": a.columns, "ncol": ncol, "land_columns_run": int(run_col.sum()),
         "forward_sha256": manifest()["forward_sha256"], "card": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
         "ladder": a.ladder}
    print(json.dumps({k: R[k] for k in ("ncol", "land_columns_run", "card")}), flush=True)
    ext = dict(twin.fwd.STATE_FIELDS, albedo_direct_snow_ccpp=2, albedo_diffuse_snow_ccpp=2)  # two bands
    for f in layout["drv_args"]:  # outputs the file does not carry start at zero (as the forward's runner does)
        if f["kind"] == "array" and f["name"] not in host:
            host[f["name"]] = np.zeros((ncol,) if f["rank"] == 1 else (ext[f["name"]], ncol), np.float64)
    act_in, act_io = twin.active_in, [k for k in twin.active_inout if k not in UNDEFINED_OUTPUTS]
    active = act_in + act_io

    fwd = NoahmpGFS("f64")
    fwd_args = {k: v for k, v in host.items()}

    def forward(pert: dict | None = None):
        arr = {k: cp.asarray(v.copy()) for k, v in fwd_args.items()}
        if pert:
            for k, d in pert.items():
                arr[k] += d
        fwd.bind(arr, {k: v for k, v in scalars.items() if k != "im"}, ncol)
        fwd.launch()
        cp.cuda.Device().synchronize()
        return arr

    def dev_values():
        return {k: cp.asarray(v.copy()) for k, v in host.items()}

    sc = {k: v for k, v in scalars.items() if k != "im"}
    t0 = time.time()
    base = forward()
    t_fwd = time.time() - t0
    t0 = time.time()
    for _ in range(3):
        forward()
    t_fwd = (time.time() - t0) / 3
    R["forward_seconds"] = t_fwd

    # direction scales: analysis-increment sizes.  Temperatures 1 K; every other field 1 % of its typical size (the
    # median of its nonzero words over the columns the forward runs), 1e-3 when it is zero everywhere.
    TEMPS = {"t1", "tg3", "tskin", "tsurf", "stc", "tvxy", "tgxy", "tahxy", "tsnoxy"}
    scale = {}
    for k in act_in + twin.active_inout:
        if k in TEMPS:
            scale[k] = 1.0
            continue
        v = np.abs(host[k][..., run_col])
        v = v[v > 0]
        scale[k] = 0.01 * float(np.median(v)) if v.size else 1e-3
    R["scales"] = scale

    if "primal" in only:
        t0 = time.time()
        outs, douts = twin.tangent(dev_values(), {}, sc, ncol)
        cp.cuda.Device().synchronize()
        R["tl_seconds_first_call"] = time.time() - t0
        t0 = time.time()
        for _ in range(3):
            twin.tangent(dev_values(), {}, sc, ncol)
        cp.cuda.Device().synchronize()
        R["tl_seconds"] = (time.time() - t0) / 3
        nd, worst, nwords = 0, 0.0, 0
        per = {}
        for k in act_io:
            o, r = cp.asnumpy(outs[k]), cp.asnumpy(base[k])
            nk = int(np.sum((o != r) & ~(np.isnan(o) & np.isnan(r))))
            if nk:
                rel = np.abs(o - r) / np.maximum(np.abs(r), 1e-300)
                j = np.unravel_index(int(np.argmax(rel)), rel.shape)
                per[k] = (nk, float(rel[j]), float(o[j]), float(r[j]), int(j[-1]))
            nd += int(np.sum(o != r))
            nwords += o.size
            den = np.maximum(np.abs(r), 1e-300)
            worst = max(worst, float(np.max(np.abs(o - r) / den)))
            zt = float(cp.abs(douts[k]).max())
            if zt != 0:
                R.setdefault("primal_nonzero_tangent_with_zero_seed", []).append(k)
        R["primal"] = {"words": nwords, "words_differing": nd, "worst_relative": worst, "per_field": per}
        for k, v in sorted(per.items(), key=lambda kv: -kv[1][0])[:40]:
            print("  primal", k, v)
        print("primal", R["primal"], f"tl {R['tl_seconds']:.4f}s fwd {t_fwd:.4f}s", flush=True)

    rng = np.random.default_rng(a.seed)
    if "dot" in only:
        # the dot test takes every active array (the twin's own forward is defined everywhere)
        all_io = twin.active_inout
        all_act = act_in + all_io
        dx = {k: cp.asarray(rng.standard_normal(host[k].shape) * scale[k]) for k in all_act}
        _, dy = twin.tangent(dev_values(), dx, sc, ncol)
        w = {}
        for k in all_io:
            s = float(cp.abs(dy[k]).max())
            w[k] = cp.asarray(rng.standard_normal(host[k].shape)) / (s if s > 0 else 1.0)
        t0 = time.time()
        _, gx, info = twin.adjoint(dev_values(), w, sc, ncol, max_nodes=a.max_nodes, chunk=a.chunk)
        cp.cuda.Device().synchronize()
        t_ad = time.time() - t0
        lhs = sum(float(cp.sum(dy[k] * w[k])) for k in all_io)
        rhs = sum(float(cp.sum(dx[k] * gx[k])) for k in all_act)
        terms = [float(cp.sum(cp.abs(dy[k] * w[k]))) for k in all_io]
        # the land columns only (sea columns are the identity: their pass-through term is exact by construction)
        m = cp.asarray(run_col)
        lhs_l = sum(float(cp.sum((dy[k] * w[k])[..., m])) for k in all_io)
        rhs_l = sum(float(cp.sum((dx[k] * gx[k])[..., m])) for k in all_act)
        R["dot"] = {"tl_w": lhs, "dx_adw": rhs, "relative": abs(lhs - rhs) / max(abs(lhs), abs(rhs)),
                    "land_only_relative": abs(lhs_l - rhs_l) / max(abs(lhs_l), abs(rhs_l)),
                    "sum_abs_terms": sum(terms), "ad_seconds": t_ad, "peak_tape_nodes": info["peak_nodes"],
                    "chunk": a.chunk, "max_nodes": a.max_nodes}
        print("dot", R["dot"], flush=True)

    if "fd" in only:
        # For every active input k separately, direction d = +-scale_k per word, on a ladder of sizes h.  At each h
        # a column is ON A SWITCH for k when (a) the one-sided differences disagree (a kink: a max/min/branch decided
        # at the trajectory point itself, e.g. max(0, x) at x = 0), (b) the centred ones at h and h/2 do (a jump
        # inside +-h), or (c) the tangent-linear itself is not the same at x +- h/2 d (an equality test such as
        # `swe != 0` at swe = 0, whose two sides share a slope the trajectory's branch does not have).  The house
        # linearisation holds the trajectory's branch, so those columns are counted, not judged.  Elsewhere the
        # Richardson extrapolation of the centred differences at h and h/2 is judged against the tangent-linear:
        # ||FD - TL|| / ||TL|| per (input, output) pair.  A pair's figure is its best size on the ladder (the
        # linear range: large enough to clear the cancellation in outputs formed as differences of large terms,
        # small enough to cross no switch); every size's figure is kept.
        fields = [f for f in a.fields.split(",") if f] or active
        hs = [float(x) for x in a.ladder.split(",")]
        pairs, per_field = {}, {}
        switch_any = {h: np.zeros(ncol, bool) for h in hs}
        f0 = {y: cp.asnumpy(base[y]) for y in act_io}
        t0 = time.time()
        for k in fields:
            sgn = rng.choice([-1.0, 1.0], size=host[k].shape)
            d = sgn * scale[k]
            _, dy = twin.tangent(dev_values(), {k: cp.asarray(d)}, sc, ncol)
            tl = {y: cp.asnumpy(dy[y]) for y in act_io}
            per_field[k] = {"scale": scale[k]}
            for h in hs:
                tls = []
                for s_ in (0.5, -0.5):
                    vv = dev_values()
                    vv[k] = vv[k] + cp.asarray(s_ * h * d)
                    tls.append(twin.tangent(vv, {k: cp.asarray(d)}, sc, ncol)[1])
                runs = {s_: forward({k: cp.asarray(s_ * h * d)}) for s_ in (1.0, -1.0, 0.5, -0.5)}
                sw = np.zeros(ncol, bool)
                fdd, nse = {}, {}
                for y in act_io:
                    fp1, fm1 = cp.asnumpy(runs[1.0][y]), cp.asnumpy(runs[-1.0][y])
                    fp2, fm2 = cp.asnumpy(runs[0.5][y]), cp.asnumpy(runs[-0.5][y])
                    dc = (fp1 - fm1) / (2 * h)
                    dc2 = (fp2 - fm2) / h
                    dp = (fp1 - f0[y]) / h
                    dm = (f0[y] - fm1) / h
                    t_ = tl[y]
                    noise = 8 * EPS * np.maximum(np.abs(f0[y]), np.abs(fp1)) / h
                    lim = 4 * noise + 1e-300
                    kink = np.abs(dp - dm) > 1e-3 * (np.abs(dc) + np.abs(t_)) + lim
                    jump = np.abs(dc - dc2) > 1e-4 * (np.abs(dc) + np.abs(t_)) + lim
                    tlp, tlm = cp.asnumpy(tls[0][y]), cp.asnumpy(tls[1][y])
                    moves = (np.abs(tlp - t_) > 1e-4 * (np.abs(t_) + np.abs(dc)) + lim) | \
                            (np.abs(tlm - t_) > 1e-4 * (np.abs(t_) + np.abs(dc)) + lim)
                    bad = kink | jump | moves
                    if bad.ndim == 2:
                        bad = bad.any(axis=0)
                    sw |= bad
                    fdd[y], nse[y] = (4.0 * dc2 - dc) / 3.0, 3.0 * noise
                sw &= run_col
                switch_any[h] |= sw
                smooth = run_col & ~sw
                per_field[k][f"on_switch_columns_h{h:g}"] = int(sw.sum())
                for y in act_io:
                    fd_, t_ = fdd[y], tl[y]
                    sel = smooth if fd_.ndim == 1 else np.broadcast_to(smooth, fd_.shape)
                    ntl, nfd = float(np.linalg.norm(t_[sel])), float(np.linalg.norm(fd_[sel]))
                    floor = float(np.linalg.norm(nse[y][sel]))
                    if max(ntl, nfd) <= 1e6 * floor:
                        pairs.setdefault((k, y), {})[h] = None if max(ntl, nfd) > 0 else "independent"
                        continue
                    rel = float(np.linalg.norm(fd_[sel] - t_[sel])) / max(ntl, nfd)
                    ratio = float(np.dot(fd_[sel].ravel(), t_[sel].ravel()) / max(ntl * ntl, 1e-300))
                    pairs.setdefault((k, y), {})[h] = (rel, ratio, int(smooth.sum()))
            best = []
            for y in act_io:
                got = [v for v in pairs.get((k, y), {}).values() if isinstance(v, tuple)]
                if got:
                    best.append((min(got)[0], y))
            wk = max(best) if best else (0.0, None)
            per_field[k]["worst_rel_best_size"] = wk[0]
            per_field[k]["worst_output"] = wk[1]
            print(f"fd {k}: switch {[per_field[k][f'on_switch_columns_h{h:g}'] for h in hs]} worst {wk[0]:.2e} ({wk[1]})",
                  flush=True)
        judged = []
        for (k, y), byh in pairs.items():
            tup = [(v[0], v[1], h, v[2]) for h, v in byh.items() if isinstance(v, tuple)]
            if tup:
                b = min(tup)
                judged.append((k, y, b[0], b[1], b[2], b[3], {f"{h:g}": (v[0] if isinstance(v, tuple) else v)
                                                              for h, v in byh.items()}))
        worst = max(judged, key=lambda p: p[2]) if judged else None
        R["fd"] = {"ladder": hs, "judged_against": "Richardson extrapolation of the centred differences at h and h/2",
                   "pairs_judged": len(judged),
                   "pairs_under_rounding_floor_at_every_size": sum(1 for (k, y), byh in pairs.items()
                                                                   if all(v is None for v in byh.values())),
                   "worst_relative_error": worst[2] if worst else None,
                   "worst_pair": [worst[0], worst[1], worst[4]] if worst else None,
                   "worst_ratio_minus_1": max(abs(p[3] - 1) for p in judged) if judged else None,
                   "pairs_over_1e-6": [p for p in judged if p[2] > 1e-6],
                   "per_input": per_field,
                   "land_columns_on_a_switch_any_input": {f"{h:g}": int(v.sum()) for h, v in switch_any.items()},
                   "share_on_a_switch_any_input": {f"{h:g}": float(v.sum() / max(run_col.sum(), 1))
                                                   for h, v in switch_any.items()},
                   "seconds": time.time() - t0}
        if classes is not None:
            R["fd"]["on_switch_by_class"] = {f"{h:g}": {str(c): [int((v & (classes == c)).sum()),
                                                                 int((run_col & (classes == c)).sum())]
                                                         for c in np.unique(classes)} for h, v in switch_any.items()}
        print("fd", {k: v for k, v in R["fd"].items() if k not in ("per_input", "pairs_over_1e-6")}, flush=True)
    with open(a.out, "w") as fh:
        json.dump(R, fh, indent=1, default=str)


if __name__ == "__main__":
    main()
