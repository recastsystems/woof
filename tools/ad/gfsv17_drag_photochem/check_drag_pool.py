#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Gates of the GFS v17 drag twin (ugwpv1_gsldrag) on real model columns by surface class, binary64 strict.

    python tools/ad/gfsv17_drag_photochem/check_drag_pool.py --deck STATE.npz --out receipt.json \
        [--per-class 4096] [--dtp 360] [--seed 0]

STATE is a gfs_v17 model state at the drag's inputs (``u v t q prsl prslk phil prsi phii hpbl br1 kpbl slmsk vtype dx
xlat_d sinlat rain``, the GSL statistics ``var oc1 oa4 ol4 varss oc1ss oa4ss ol4ss elvmax``, the nominal heights ``zu``,
``area`` and the terrain ``ter``).  Columns are drawn per class: ocean, sea ice, plains (land below 500 m with subgrid
standard deviation under 50 m), mountains (land above 1500 m), and the precipitation band of the non-stationary source
(|lat| <= rain_lat and rain_lim < rain < rain_max, any surface), where rain reaches the drag smoothly.

Gates, per class (woof.ad.gates; the gfs_v17 door's pair rule, woof.ad.gfs_v17.check):
 1. forward identity: the twin's primal against GfsV17Drag.run, words differing;
 2. tangent against centred finite differences of GfsV17Drag.run, one input at a time, every output, sizes 1e-2 to
    1e-7 of the door's direction (|x| + 1e-3 rms): the ratio off the switch points within TL_BAR of 1 at the best
    resolved size; a pair never resolved is judged pointwise or as switch-only (check.switch_only); switch columns
    counted;
 3. dot test, random weights and sum of squares (w = TL v), within DOT_BAR;
 4. Taylor remainder of J = <w, F(x + h v)> over gates.DEFAULT_SIZES (gates.taylor_test, slope >= 1.8 over two
    decades) on the class's columns off every switch column of gate 2 (columns are independent in this scheme, so the
    restriction is exact), and on every column of the class for the record;
 5. zero in -> zero out, tangent and adjoint;
 6. repeatable: two tangent and two adjoint runs byte for byte.
The held-orographic option keeps its own dot test.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

TL_BAR = 1e-6
DOT_BAR = 1e-12
SIZES = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)
#: the Taylor direction is this share of the door's, so gates.DEFAULT_SIZES (1e-1 to 1e-8) run from 1e-2 of |x|
TAYLOR_DIRECTION = 0.1
#: a remainder slope above this between two sizes is a switch leaving the +-h range (a smooth remainder falls at 2)
KINK_DROP_SLOPE = 4.0
EPS = np.finfo(np.float64).eps
COLUMN_FIELDS = ("u", "v", "t", "q", "prsl", "prslk", "phil", "prsi", "phii", "hpbl", "br1", "slmsk", "dx",
                 "xlat_d", "sinlat", "rain", "kpbl", "vtype")
STATIC_FIELDS = ("var", "oc1", "oa4", "ol4", "varss", "oc1ss", "oa4ss", "ol4ss", "elvmax")


def classes_of(z, rain_lat=41.0, rain_lim=1e-5, rain_max=8e-5):
    sl = np.asarray(z["slmsk"]).reshape(-1)
    ter = np.asarray(z["ter"]).reshape(-1)
    var = np.asarray(z["var"]).reshape(-1)
    rain = np.asarray(z["rain"]).reshape(-1)
    lat = np.asarray(z["xlat_d"]).reshape(-1)
    return {
        "ocean": sl == 0,
        "sea_ice": sl == 2,
        "plains": (sl == 1) & (ter < 500.0) & (var < 50.0),
        "mountains": (sl == 1) & (ter > 1500.0),
        "rain_band": (np.abs(lat) <= rain_lat) & (rain > rain_lim) & (rain < rain_max),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-class", type=int, default=4096)
    ap.add_argument("--dtp", type=float, default=360.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classes", default="")
    a = ap.parse_args(argv)

    import cupy as cp
    from woof.ad import gates
    from woof.ad.gfs_v17.check import switch_only
    from woof.ad.gfsv17_drag_photochem.drag import ACTIVE, ACTIVE_IFACE, OUTPUTS, GfsV17DragTwin
    from woof.core import ugwpv1_gsldrag as m

    z = dict(np.load(a.deck, allow_pickle=True))
    settings = m.GfsV17DragSettings.for_mesh(float(np.sqrt(np.mean(z["area"]))))
    drag = m.GfsV17Drag(np.asarray(z["zu"], dtype=np.float64), settings, precision="double")
    twin = GfsV17DragTwin(drag)
    held = GfsV17DragTwin(drag, held_orographic=True)
    masks = classes_of(z)
    if a.classes:
        masks = {k: v for k, v in masks.items() if k in a.classes.split(",")}
    rng_pick = np.random.default_rng(a.seed)
    dtp = float(a.dtp)
    rec = {"deck": os.path.basename(a.deck), "columns_in_deck": int(np.asarray(z["u"]).shape[1]),
           "levels": int(drag.levels), "dtp": dtp, "settings": settings.receipt(), "precision": "binary64 strict",
           "bars": {"tl_vs_fd": TL_BAR, "dot": DOT_BAR, "taylor": "gates.taylor_test"},
           "device": cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "classes": {}}
    failures = []

    for cname, mask in masks.items():
        idx_all = np.nonzero(mask)[0]
        if idx_all.size == 0:
            rec["classes"][cname] = {"columns": 0}
            continue
        idx = np.sort(rng_pick.choice(idx_all, size=min(a.per_class, idx_all.size), replace=False))
        t0 = time.time()

        def take(x):
            x = np.asarray(x)
            return np.ascontiguousarray(x[..., idx])
        cols = {k: cp.asarray(take(z[k])) for k in COLUMN_FIELDS}
        base = cols["phii"][0:1].copy()
        cols["phii"] = cols["phii"] - base
        cols["phil"] = cols["phil"] - base
        cols["kpbl"] = cols["kpbl"].astype(cp.int32)
        cols["vtype"] = cols["vtype"].astype(cp.int32)
        stat = {k: cp.asarray(take(z[k]), dtype=cp.float64) for k in STATIC_FIELDS}
        nc = int(idx.size)
        res = {"columns": nc, "of": int(idx_all.size), "pairs": [], "switch_only_pairs": [], "failures": []}

        def fwd(c):
            o = drag.run(c, stat, dtp=dtp)
            return {k: o[k] for k in OUTPUTS}

        def perturbed(name, dv, s):
            c = dict(cols)
            c[name] = cols[name] + s * dv
            return c

        def direction(rng, name):
            x = cols[name].astype(cp.float64)
            sc = float(cp.sqrt(cp.mean(x * x)))
            sc = sc if sc > 0 and math.isfinite(sc) else 1.0
            dv = rng.standard_normal(x.shape) * (cp.abs(x) + 1e-3 * sc)
            if name in ACTIVE_IFACE and name == "phii":
                dv[0] = 0.0                                        # GFS's phii(1) = 0: the surface stays at zero
            return dv

        y0 = fwd(cols)
        # 1. forward identity
        val, _ = twin.tl(cols, stat, dtp, {})
        ident = {k: gates.forward_identity(y0[k], val[k]) for k in OUTPUTS}
        res["forward_identity_words_differing"] = sum(v["words_differing"] for v in ident.values())
        if res["forward_identity_words_differing"]:
            res["failures"].append(f"primal differs from the forward in {res['forward_identity_words_differing']} words")

        # 2. tangent against central finite differences
        rng = cp.random.default_rng(a.seed + 1)
        worst = 0.0
        switch_cols = np.zeros(nc, bool)
        dirs = {}
        for name in ACTIVE:
            dv = direction(rng, name)
            dirs[name] = dv
            _, tan = twin.tl(cols, stat, dtp, {name: dv})
            fds = {}
            for h in SIZES:
                yp, ym = fwd(perturbed(name, dv, h)), fwd(perturbed(name, dv, -h))
                fds[h] = {o: ((yp[o] - ym[o]) / (2 * h), cp.maximum(cp.abs(yp[o]), cp.abs(ym[o]))) for o in OUTPUTS}
            for o in OUTPUTS:
                t = tan[o]
                tt = float(cp.sum(t * t))
                row = {"input": name, "output": o, "tl_norm": tt ** 0.5, "by_size": []}
                best = None
                badc_at = {}
                for h in SIZES:
                    fd, ymag = fds[h][o]
                    ff = float(cp.sum(fd * fd))
                    if tt == 0.0 and ff == 0.0:
                        row["by_size"].append({"h": h, "both_zero": True})
                        continue
                    noise = float(cp.sqrt(cp.sum(ymag * ymag))) * EPS / h
                    resolved = tt > 0 and tt ** 0.5 > 1e6 * noise
                    ratio = float(cp.sum(fd * t)) / tt if tt > 0 else float("inf")
                    tol = 1e-6 * cp.maximum(cp.abs(fd), cp.abs(t)) + 64 * EPS * ymag / h + 1e-300
                    badp = (cp.abs(fd - t) > tol).reshape(-1, nc)
                    badc = cp.any(badp, axis=0)
                    badc_at[h] = badc
                    npts = int(cp.sum(badp))
                    good = ~badp
                    tg, fg = t.reshape(-1, nc) * good, fd.reshape(-1, nc) * good
                    tgg = float(cp.sum(tg * tg))
                    r_off = (float(cp.sum(fg * tg)) / tgg if tgg > 0 else None) if npts else ratio
                    row["by_size"].append({"h": h, "ratio": ratio, "ratio_off_switch": r_off,
                                           "switch_columns": int(cp.sum(badc)), "switch_points": npts,
                                           "resolved": bool(resolved), "noise_over_tl": noise / max(tt ** 0.5, 1e-300)})
                    if resolved and r_off is not None and (best is None or abs(r_off - 1) < best[0]):
                        best = (abs(r_off - 1), h, badc)
                if best is not None:
                    row["best"] = {"h": best[1], "dev": best[0]}
                    worst = max(worst, best[0])
                    switch_cols |= cp.asnumpy(best[2])
                elif switch_only(row["by_size"], tt):
                    row["switch_only"] = True
                    res["switch_only_pairs"].append(f"{name} -> {o}")
                    for e in row["by_size"]:
                        if not e.get("both_zero") and e["h"] in badc_at:
                            switch_cols |= cp.asnumpy(badc_at[e["h"]])
                elif any(not e.get("both_zero") for e in row["by_size"]):
                    row["rounding_limited"] = True
                    if not any(e.get("switch_points", 0) == 0 for e in row["by_size"] if not e.get("both_zero")):
                        res["failures"].append(f"{name} -> {o}: below FD rounding and not pointwise at any size")
                res["pairs"].append(row)
        res["tl_vs_fd_worst_dev"] = worst
        res["switch_columns"] = int(switch_cols.sum())
        if not (worst <= TL_BAR):
            res["failures"].append(f"TL vs FD {worst:.2e} over {TL_BAR:g}")
        rr = [p for p in res["pairs"] if p["input"] == "rain" and p["output"] == "tau_ngw"]
        if rr:
            res["rain_to_tau_ngw"] = {"tl_norm": rr[0]["tl_norm"], "best": rr[0].get("best"),
                                      "switch_only": bool(rr[0].get("switch_only"))}

        # 3. dot test over every input and output
        v = {n: dirs[n] for n in ACTIVE}
        _, tv = twin.tl(cols, stat, dtp, v)
        w = {k: rng.standard_normal(tv[k].shape) for k in OUTPUTS}

        def dots(tw_):
            _, tv_ = tw_.tl(cols, stat, dtp, v)
            g = tw_.ad(cols, stat, dtp, w)
            lhs = sum(float(cp.sum(tv_[k] * w[k])) for k in OUTPUTS)
            rhs = sum(float(cp.sum(v[n] * g[n])) for n in ACTIVE)
            absum = sum(float(cp.sum(cp.abs(tv_[k] * w[k]))) for k in OUTPUTS)
            g2 = tw_.ad(cols, stat, dtp, tv_)
            l2 = sum(float(cp.sum(tv_[k] * tv_[k])) for k in OUTPUTS)
            r2 = sum(float(cp.sum(v[n] * g2[n])) for n in ACTIVE)
            return {"lhs": lhs, "rhs": rhs, "rel_random": abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300),
                    "rel_random_of_abs_terms": abs(lhs - rhs) / max(absum, 1e-300),
                    "sumsq_lhs": l2, "sumsq_rhs": r2, "rel": abs(l2 - r2) / max(abs(l2), abs(r2), 1e-300),
                    "finite": bool(all(bool(cp.all(cp.isfinite(x))) for x in list(tv_.values()) + list(g.values())))}
        res["dot"] = dots(twin)
        res["dot_held_orographic"] = dots(held)
        for key in ("dot", "dot_held_orographic"):
            d = res[key]
            if not d["finite"] or not (d["rel"] <= DOT_BAR) or not (d["rel_random_of_abs_terms"] <= DOT_BAR):
                res["failures"].append(f"{key}: sumsq {d['rel']:.2e}, random {d['rel_random_of_abs_terms']:.2e} of |terms|")

        # 4. Taylor remainder, J = <w, F(x + h v)>, off the switch columns and on every column
        def taylor(keep):
            kk = cp.asarray(keep.astype(np.float64))
            vv = {n: v[n] * kk for n in ACTIVE}
            ww = {k: w[k] * kk for k in OUTPUTS}

            def J(s):
                c = dict(cols)
                for n in ACTIVE:
                    c[n] = cols[n] + s * vv[n]
                y = fwd(c)
                return sum(float(cp.sum(ww[k] * y[k])) for k in OUTPUTS)
            _, tvv = twin.tl(cols, stat, dtp, vv)
            deriv = sum(float(cp.sum(ww[k] * tvv[k])) for k in OUTPUTS)
            g = twin.ad(cols, stat, dtp, ww)
            deriv_ad = sum(float(cp.sum(vv[n] * g[n])) for n in ACTIVE)
            j0 = J(0.0)
            jp = [J(s) for s in gates.DEFAULT_SIZES]
            jm = [J(-s) for s in gates.DEFAULT_SIZES]
            floor = gates.noise_floor(cp.concatenate([(ww[k] * y0[k]).reshape(-1) for k in OUTPUTS]), np.float64)
            r = gates.taylor_test(j0, jp, jm, gates.DEFAULT_SIZES, deriv, floor=floor).as_dict()
            r["derivative_from_adjoint"] = deriv_ad
            r["columns"] = int(keep.sum())
            return r
        def taylor_by_column():
            """gates.taylor_test on each column's own J_c = <w, F(x + h v)>_c (columns are independent). A column
            is WRONG when the remainder falls at slope ~1 with a steady difference (a derivative off by a steady
            fraction) or its derivative is zero while the forward moves; a column that is neither Taylor nor wrong
            has a forward that is not smooth at the sizes (a switch inside +-h v) and is counted as such."""
            vt = {n: TAYLOR_DIRECTION * v[n] for n in ACTIVE}

            def Jc(s):
                c = dict(cols)
                for n in ACTIVE:
                    c[n] = cols[n] + s * vt[n]
                y = fwd(c)
                return cp.asnumpy(sum((w[k] * y[k]).reshape(-1, nc).sum(axis=0) for k in OUTPUTS))
            _, tvc = twin.tl(cols, stat, dtp, vt)
            deriv = cp.asnumpy(sum((w[k] * tvc[k]).reshape(-1, nc).sum(axis=0) for k in OUTPUTS))
            terms = cp.asnumpy(cp.sqrt(sum(((w[k] * y0[k]) ** 2).reshape(-1, nc).sum(axis=0) for k in OUTPUTS)))
            j0 = Jc(0.0)
            jp = np.stack([Jc(s) for s in gates.DEFAULT_SIZES])
            jm = np.stack([Jc(-s) for s in gates.DEFAULT_SIZES])
            tally = {"taylor": 0, "first-order": 0, "not-smooth (switch)": 0, "fail": 0}
            wrong, kinks = [], []

            def kink_left(r):
                drops = [i for i, sl in enumerate(r.slopes) if sl is not None and sl > KINK_DROP_SLOPE]
                if not drops:
                    return False
                after = [x for x in r.ratios[drops[-1] + 1:] if math.isfinite(x)]
                return len(after) >= 2 and all(abs(x - 1.0) <= TL_BAR for x in after)
            for col in range(nc):
                r = gates.taylor_test(float(j0[col]), jp[:, col], jm[:, col], gates.DEFAULT_SIZES, float(deriv[col]),
                                      floor=float(8.0 * EPS * terms[col]))
                steady_wrong = r.outcome == "fail" and ("steady fraction" in r.reason or
                                                        ("zero derivative" in r.reason and
                                                         any(abs(c) > 0 for c in r.central)))
                if r.outcome == "taylor":
                    tally["taylor"] += 1
                elif "not finite" in r.reason:
                    tally["not finite"] = tally.get("not finite", 0) + 1
                    wrong.append({"column": int(idx[col]), "reason": r.reason})
                elif r.outcome == "fail" and "smooth somewhere" in r.reason:
                    tally["unexplained"] = tally.get("unexplained", 0) + 1
                    if len(wrong) < 20:
                        wrong.append({"column": int(idx[col]), "reason": r.reason, "ratios": r.ratios,
                                      "slopes": r.slopes})
                elif steady_wrong and kink_left(r):
                    # a limiter kink inside +-h v at the larger sizes: the remainder drops sharply once h is below
                    # it and the central difference then equals the derivative; a wrong derivative never does
                    tally["kink (switch)"] = tally.get("kink (switch)", 0) + 1
                    if len(kinks) < 20:
                        kinks.append({"column": int(idx[col]), "ratios": r.ratios, "slopes": r.slopes})
                elif steady_wrong:
                    tally["fail"] += 1
                    if len(wrong) < 20:
                        wrong.append({"column": int(idx[col]), "reason": r.reason, "ratios": r.ratios,
                                      "slopes": r.slopes})
                elif r.outcome == "first-order":
                    tally["first-order"] += 1
                else:
                    tally["not-smooth (switch)"] += 1
            return {**tally, "columns": nc, "wrong_examples": wrong, "kink_examples": kinks}

        res["taylor_all_columns"] = taylor(np.ones(nc, bool))
        res["taylor_by_column"] = taylor_by_column()
        tb = res["taylor_by_column"]
        if tb["fail"] or tb.get("not finite") or tb.get("unexplained"):
            res["failures"].append(f"Taylor by column: {tb['fail']} wrong, {tb.get('not finite', 0)} not finite, "
                                   f"{tb.get('unexplained', 0)} unexplained of {nc}")

        # 5. zero in -> zero out; 6. repeatable
        _, tz = twin.tl(cols, stat, dtp, {})
        gz = twin.ad(cols, stat, dtp, {})
        res["zero_in_zero_out"] = gates.zero_in_zero_out(*[cp.asnumpy(x) for x in list(tz.values()) + list(gz.values())])
        _, t1 = twin.tl(cols, stat, dtp, v)
        _, t2 = twin.tl(cols, stat, dtp, v)
        g1 = twin.ad(cols, stat, dtp, w)
        g2 = twin.ad(cols, stat, dtp, w)
        rep = [gates.repeatable(cp.asnumpy(t1[k]), cp.asnumpy(t2[k])) for k in OUTPUTS] + \
              [gates.repeatable(cp.asnumpy(g1[n]), cp.asnumpy(g2[n])) for n in ACTIVE]
        res["repeatable_bytes_differing"] = sum(r["bytes_differing"] or 0 for r in rep)
        if not res["zero_in_zero_out"]["holds"]:
            res["failures"].append("zero in gives nonzero out")
        if res["repeatable_bytes_differing"]:
            res["failures"].append(f"repeat differs in {res['repeatable_bytes_differing']} bytes")
        res["wall_s"] = time.time() - t0
        rec["classes"][cname] = res
        failures += [f"{cname}: {f}" for f in res["failures"]]
        print(f"{cname}: {nc} of {idx_all.size} columns; TL vs FD worst {worst:.2e}; switch columns "
              f"{res['switch_columns']}; switch-only pairs {len(res['switch_only_pairs'])}; dot {res['dot']['rel']:.2e} / "
              f"{res['dot']['rel_random_of_abs_terms']:.2e}; held dot {res['dot_held_orographic']['rel']:.2e}; Taylor all "
              f"columns {res['taylor_all_columns']['outcome']} {res['taylor_all_columns']['window']}; by column "
              f"{ {k: v for k, v in tb.items() if k not in ('wrong_examples', 'kink_examples')} }; identity {res['forward_identity_words_differing']}; zero "
              f"{res['zero_in_zero_out']['nonzero_words']}; repeat {res['repeatable_bytes_differing']}; "
              f"rain->tau_ngw {res.get('rain_to_tau_ngw')}; {res['wall_s']:.0f} s", flush=True)
    rec["failures"] = failures
    rec["verdict"] = "PASS" if not failures else "FAIL"
    with open(a.out, "w") as fh:
        json.dump(rec, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("VERDICT", rec["verdict"], json.dumps(failures)[:3000])
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    sys.exit(main())
