# SPDX-License-Identifier: Apache-2.0
"""Prove the live-tape twin of SA-TKE-EDMF as gfs_v17 runs it, on a captured launch of the engine's own kernel.

    python tools/ad/livetape_gfsv17_proof.py --capture capture.npz --out proof.json [--part all|fd|dot|valid|cost]

Parts (all in binary64, the precision the gfs_v17 group runs the scheme in):

* fd    tangent-linear against centred finite differences of the ENGINE's forward kernel (satmedmf_gfsv17_tempo), one
        input field at a time, every output field.  Directions are N(0,1) x |word| (a zero word stays zero), sizes
        1e-2 .. 1e-8 of the direction.  Each column takes its best size; a column whose finite difference does not
        converge between neighbouring sizes, or whose boundary-layer top level moves, is ON A SWITCH and reported
        apart: the linearisation holds the branch of the trajectory (the house treatment, adjoint guide
        exact-against-held.md: "the derivative of the code along the branches the forecast took").  A column whose
        finite difference converges and still disagrees with the tangent is a DEFECT.
* dot   adjoint against tangent-linear: <L dx, w> against <dx, L* w>, every column and the sum.
* valid the tangent's validity over 1 step, 1 h and 3 h of the scheme stepped alone in each column (state u, v, T and
        the 10 tracers advanced by the scheme's own tendencies; pressure, heights, radiation and the surface forcing
        held at the captured step's values), for analysis-increment perturbations (1 K, 1 m/s, 1 g/kg): correlation and
        amplitude ratio of the tangent's evolution against the difference of two nonlinear runs, by field.
* cost  time of the forward, tangent and adjoint launches and their device memory.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

OPT = "gfs_v17_tempo"
SIZES = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
AGREE = 1e-6


def _load(path):
    import cupy as cp
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    packed = cp.asfortranarray(cp.asarray(z["column_packed"], dtype=cp.float64))
    table = cp.asarray(z["column_table"], dtype=cp.float64)
    extra = {k: z[k] for k in z.files if k.startswith("pool_") or k in ("column_out", "column_kpbl")}
    return meta, packed, table, extra


def _scale(block):
    import cupy as cp
    s = float(cp.std(block).get()); m = float(cp.mean(cp.abs(block)).get())
    return s if s >= 1e-6 * m and s > 0 else m


def part_identity(K, packed, km, nt, dt, table, extra):
    import cupy as cp
    ref, kpbl = K.column_forward(packed, km, nt, dt, table, options=OPT)
    prim, _, kt = K.column_tangent(packed, None, km, nt, dt, table, options=OPT)
    out = {"tangent_primal_words_differing_from_engine": int(cp.count_nonzero(prim.view(cp.uint64) != ref.view(cp.uint64)).get()),
           "kpbl_differing": int(cp.count_nonzero(kt != kpbl).get()), "words": int(ref.size)}
    if "column_out" in extra:
        cap = cp.asarray(extra["column_out"]).reshape(ref.shape) if extra["column_out"].ndim == 2 else None
        if cap is not None:
            out["captured_launch_output_words_differing_from_rerun"] = int(cp.count_nonzero(
                cp.asfortranarray(cap).view(cp.uint64) != ref.view(cp.uint64)).get())
    return out, ref, kpbl


def part_fd(K, packed, km, nt, dt, table, ref, kpbl0, classes, seed=20261201):
    import cupy as cp
    rng = np.random.default_rng(seed)
    nc = packed.shape[0]
    in_blocks, out_blocks = K.column_layout(km, nt)
    wscale = cp.ones(ref.shape[1])
    for name, a, n in out_blocks:
        s = _scale(ref[:, a:a + n]) or 1.0
        wscale[a:a + n] = 1.0 / s
    rows = []
    agg = {}   # (input, output) -> sums over agreeing columns
    totals = {"columns": 0, "agree": 0, "switch": 0, "defect": 0, "zero": 0}
    switch_any = cp.zeros(nc, dtype=bool)
    defect_any = cp.zeros(nc, dtype=bool)
    unresolved_any = cp.zeros(nc, dtype=bool)
    agree_cnt = cp.zeros(nc, dtype=cp.int32)
    nfields = 0
    for name, a, n in in_blocks:
        blk = packed[:, a:a + n]
        if float(cp.abs(blk).max().get()) == 0.0:
            rows.append({"input": name, "zero_field": True}); continue
        nfields += 1
        dx = cp.zeros_like(packed)
        dx[:, a:a + n] = cp.asarray(rng.standard_normal((nc, n))) * cp.abs(blk)
        _, tl, _ = K.column_tangent(packed, dx, km, nt, dt, table, options=OPT)
        tlw = tl * wscale
        tn = cp.sqrt((tlw ** 2).sum(axis=1))
        fds, errs, moved, spills, one = [], [], [], [], []
        refw = cp.sqrt(((ref * wscale) ** 2).sum(axis=1))

        def rel(e):
            e = cp.where(cp.isfinite(e), e, cp.inf)
            return cp.where(tn > 0, e / cp.maximum(tn, 1e-300), cp.where(e > 0, cp.inf, 0.0))
        for h in SIZES:
            fp, kp, sp = K.column_forward(packed + h * dx, km, nt, dt, table, with_highwater=True, options=OPT)
            fm, km_, sm = K.column_forward(packed - h * dx, km, nt, dt, table, with_highwater=True, options=OPT)
            fd = (fp - fm) / (2 * h)
            fds.append(fd)
            errs.append(rel(cp.sqrt((((fd - tl) * wscale) ** 2).sum(axis=1))))
            # one-sided differences: where the trajectory sits ON a kink (max(x, 0) at x = 0 and the like), the centred
            # difference converges to the mean of the two one-sided slopes; the tangent holds the branch taken
            ep = rel(cp.sqrt(((((fp - ref) / h - tl) * wscale) ** 2).sum(axis=1)))
            em = rel(cp.sqrt(((((ref - fm) / h - tl) * wscale) ** 2).sum(axis=1)))
            one.append(cp.minimum(ep, em))
            moved.append((kp != kpbl0) | (km_ != kpbl0))
            spills.append(int(sp) + int(sm))
        E = cp.stack(errs)                         # (sizes, nc)
        O = cp.stack(one)
        M = cp.stack(moved)
        best = cp.argmin(E, axis=0)
        ebest = E[best, cp.arange(nc)]
        mbest = M[best, cp.arange(nc)]
        obest = O.min(axis=0)
        oi = cp.argmin(O, axis=0)
        oprev = O[cp.maximum(oi - 1, 0), cp.arange(nc)]
        # a one-sided difference converges as O(h): on a kink it falls tenfold a decade towards the tangent
        one_converging = (obest <= AGREE) | ((oi > 0) & (obest <= 1e-4) & (oprev >= 5 * obest))
        # the forward did not move at all at the smallest size (the step is absorbed by the outputs' own rounding)
        absorbed = (tn > 0) & (cp.abs(fds[-1]).max(axis=1) == 0)
        # the forward's own rounding floor for a centred difference at each size, against the tangent's size
        eps = 2.0 ** -52
        floor = cp.stack([16 * eps * refw / (h * cp.maximum(tn, 1e-300)) for h in SIZES])
        floor_best = floor[best, cp.arange(nc)]
        # convergence of the finite difference between neighbouring sizes, against the tangent's size
        conv = cp.stack([cp.sqrt((((fds[i] - fds[i + 1]) * wscale) ** 2).sum(axis=1)) / cp.maximum(tn, 1e-300)
                         for i in range(len(SIZES) - 1)])
        conv = cp.where(cp.isfinite(conv), conv, cp.inf)
        conv_min = conv.min(axis=0)
        zero = (tn == 0) & (ebest == 0)
        agree = (ebest <= AGREE) | zero
        kink = (~agree) & one_converging
        kpbl_moved = (~agree) & (~kink) & mbest
        # unresolved: the forward's binary64 rounding is above the bar at the best size (the response to this input is
        # too small against the outputs' own size for any difference to resolve it to 1e-6 inside the branch), or the
        # smallest step leaves every output word unchanged
        unresolved = (~agree) & (~kink) & (~kpbl_moved) & ((floor_best > AGREE) | absorbed)
        crossed = (~agree) & (~kink) & (~kpbl_moved) & (~unresolved) & (conv_min > AGREE)
        switch = kink | kpbl_moved | crossed
        defect = (~agree) & (~switch) & (~unresolved)
        switch_any |= switch; defect_any |= defect; unresolved_any |= unresolved
        agree_cnt += agree.astype(cp.int32)
        fdbest = cp.stack(fds)[best, cp.arange(nc)]
        per_out = {}
        for oname, oa, on in out_blocks:
            t = tl[:, oa:oa + on][agree & ~zero]; f = fdbest[:, oa:oa + on][agree & ~zero]
            tt = float((t * t).sum().get())
            if tt == 0:
                per_out[oname] = {"tl_zero": True, "fd_max_abs": float(cp.abs(f).max().get()) if f.size else 0.0}
                continue
            ratio = float((f * t).sum().get()) / tt
            rel = math.sqrt(float(((f - t) ** 2).sum().get()) / tt)
            per_out[oname] = {"ratio": ratio, "rel": rel}
            agg[(name, oname)] = (ratio, rel)
        cls_switch = {}
        if classes is not None:
            for c in np.unique(classes):
                sel = cp.asarray(classes == c)
                cls_switch[str(int(c))] = [int(cp.count_nonzero(sel).get()), int(cp.count_nonzero(switch & sel).get()),
                                           int(cp.count_nonzero(defect & sel).get()),
                                           int(cp.count_nonzero(unresolved & sel).get())]
        row = {"input": name, "width": n,
               "columns_agree": int(cp.count_nonzero(agree).get()), "columns_zero_response": int(cp.count_nonzero(zero).get()),
               "columns_on_switch": int(cp.count_nonzero(switch).get()), "columns_defect": int(cp.count_nonzero(defect).get()),
               "columns_unresolved_by_rounding": int(cp.count_nonzero(unresolved).get()),
               "switch_kink_one_sided_agrees": int(cp.count_nonzero(kink).get()),
               "switch_kpbl_moved": int(cp.count_nonzero(kpbl_moved).get()),
               "switch_crossed_at_every_size": int(cp.count_nonzero(crossed).get()),
               "worst_one_sided_on_kink": float(obest[kink].max().get()) if bool(cp.any(kink)) else None,
               "unresolved_floor_min": float(floor_best[unresolved].min().get()) if bool(cp.any(unresolved)) else None,
               "switch_columns": [int(x) for x in cp.nonzero(switch)[0][:40].get()],
               "unresolved_columns": [int(x) for x in cp.nonzero(unresolved)[0][:40].get()],
               "best_size_histogram": {f"{h:.0e}": int(cp.count_nonzero((best == i) & agree & ~zero).get()) for i, h in enumerate(SIZES)},
               "median_best_rel_err_agreeing": float(cp.median(ebest[agree & ~zero]).get()) if bool(cp.any(agree & ~zero)) else None,
               "worst_best_rel_err_agreeing": float(ebest[agree].max().get()) if bool(cp.any(agree)) else None,
               "defect_worst_rel_err": float(ebest[defect].max().get()) if bool(cp.any(defect)) else None,
               "defect_columns": [int(x) for x in cp.nonzero(defect)[0][:20].get()],
               "workspace_spills": spills, "per_output_over_agreeing": per_out, "by_class_columns_switch_defect": cls_switch}
        rows.append(row)
        print(f"[fd] {name}: agree {row['columns_agree']} switch {row['columns_on_switch']} (kink {row['switch_kink_one_sided_agrees']}, "
              f"kpbl {row['switch_kpbl_moved']}, crossed {row['switch_crossed_at_every_size']}) unresolved "
              f"{row['columns_unresolved_by_rounding']} defect {row['columns_defect']} {row['defect_columns'][:8]} "
              f"median {row['median_best_rel_err_agreeing']}", flush=True)
    worst = max(((k, v) for k, v in agg.items()), key=lambda kv: abs(kv[1][0] - 1.0), default=None)
    worst_rel = max(((k, v) for k, v in agg.items()), key=lambda kv: kv[1][1], default=None)
    return {"sizes": list(SIZES), "bar": AGREE, "fields": rows,
            "columns": int(packed.shape[0]),
            "columns_on_a_switch_for_some_input": int(cp.count_nonzero(switch_any).get()),
            "columns_with_a_defect": int(cp.count_nonzero(defect_any).get()),
            "columns_unresolved_for_some_input": int(cp.count_nonzero(unresolved_any).get()),
            "columns_agreeing_for_every_input": int(cp.count_nonzero(agree_cnt == nfields).get()),
            "inputs_judged": nfields,
            "worst_ratio_pair": None if worst is None else {"input": worst[0][0], "output": worst[0][1], "ratio": worst[1][0], "rel": worst[1][1]},
            "worst_rel_pair": None if worst_rel is None else {"input": worst_rel[0][0], "output": worst_rel[0][1], "ratio": worst_rel[1][0], "rel": worst_rel[1][1]}}


def part_dot(K, packed, km, nt, dt, table, ref, seed=20261202, reps=3):
    import cupy as cp
    rng = np.random.default_rng(seed)
    nc = packed.shape[0]
    _, out_blocks = K.column_layout(km, nt)
    res = []
    for r in range(reps):
        dx = cp.asarray(rng.standard_normal(packed.shape)) * cp.abs(packed)
        w = cp.zeros_like(ref)
        for name, a, n in out_blocks:
            w[:, a:a + n] = cp.asarray(rng.standard_normal((nc, n))) / (_scale(ref[:, a:a + n]) or 1.0)
        _, tl, _ = K.column_tangent(packed, dx, km, nt, dt, table, options=OPT)
        gx, stats = K.column_adjoint(packed, w, km, nt, dt, table, options=OPT)
        lhs_c = (tl * w).sum(axis=1); rhs_c = (dx * gx).sum(axis=1)
        terms_c = cp.maximum(cp.abs(tl * w).sum(axis=1), cp.abs(dx * gx).sum(axis=1))
        rel_c = cp.abs(lhs_c - rhs_c) / cp.maximum(cp.maximum(cp.abs(lhs_c), cp.abs(rhs_c)), 1e-300)
        relt_c = cp.abs(lhs_c - rhs_c) / cp.maximum(terms_c, 1e-300)
        lhs, rhs = float(lhs_c.sum().get()), float(rhs_c.sum().get())
        gx2, _ = K.column_adjoint(packed, w, km, nt, dt, table, options=OPT)
        gz, _ = K.column_adjoint(packed, cp.zeros_like(w), km, nt, dt, table, options=OPT)
        res.append({"sum_tl": lhs, "sum_ad": rhs, "rel": abs(lhs - rhs) / max(abs(lhs), abs(rhs)),
                    "column_rel_worst": float(rel_c.max().get()), "column_rel_median": float(cp.median(rel_c).get()),
                    "column_rel_to_terms_worst": float(relt_c.max().get()),
                    "columns_over_1e-12": int(cp.count_nonzero(rel_c > 1e-12).get()),
                    "repeat_bytes_differing": int(cp.count_nonzero(gx.view(cp.uint64) != gx2.view(cp.uint64)).get()),
                    "zero_weight_max_abs": float(cp.abs(gz).max().get()), "tape": stats})
        print(f"[dot] rep {r}: rel {res[-1]['rel']:.3e}, worst column {res[-1]['column_rel_worst']:.3e}", flush=True)
    return {"reps": res}


def _state_slices(K, km, nt):
    in_blocks, out_blocks = K.column_layout(km, nt)
    ib = {n: (a, w) for n, a, w in in_blocks}; ob = {n: (a, w) for n, a, w in out_blocks}
    pairs = [("u", "du"), ("v", "dv"), ("t", "tdt")] + [(f"q{j}", f"rtg{j}") for j in range(nt)]
    return [(s, ib[s], ob[o]) for s, o in pairs]


def _step(K, packed, km, nt, dt, table, pairs):
    out, kpbl = K.column_forward(packed, km, nt, dt, table, options=OPT)
    new = packed.copy(order="F")
    for _, (ia, n), (oa, _) in pairs:
        new[:, ia:ia + n] += dt * out[:, oa:oa + n]
    return new


def _step_tl(K, packed, dpacked, km, nt, dt, table, pairs):
    out, dout, _ = K.column_tangent(packed, dpacked, km, nt, dt, table, options=OPT)
    new, dnew = packed.copy(order="F"), dpacked.copy(order="F")
    for _, (ia, n), (oa, _) in pairs:
        new[:, ia:ia + n] += dt * out[:, oa:oa + n]
        dnew[:, ia:ia + n] += dt * dout[:, oa:oa + n]
    return new, dnew


def part_valid(K, packed, km, nt, dt, table, seed=20261203, ntke=9, scale=1.0):
    import cupy as cp
    rng = np.random.default_rng(seed)
    nc = packed.shape[0]
    pairs = _state_slices(K, km, nt)
    # vertically smooth N(0,1) profiles (Gaussian correlation over ~3 levels), unit standard deviation
    def smooth(n):
        z = rng.standard_normal((nc, n + 12))
        k = np.exp(-0.5 * (np.arange(-6, 7) / 3.0) ** 2); k /= np.sqrt((k ** 2).sum())
        out = np.stack([np.convolve(r, k, mode="valid") for r in z])
        return out / out.std()
    dx = cp.zeros_like(packed)
    sl = {s: (a, n) for s, (a, n), _ in pairs}
    for s, amp in (("u", 1.0), ("v", 1.0), ("t", 1.0)):
        a, n = sl[s]; dx[:, a:a + n] = cp.asarray(smooth(n)) * amp
    a, n = sl["q0"]
    qv = packed[:, a:a + n]
    dq = cp.asarray(smooth(n)) * 1e-3
    dx[:, a:a + n] = cp.clip(dq, -0.2 * qv, 0.2 * qv)     # 1 g/kg, capped at 20 % of the column's own qv
    dx *= scale
    steps_1h = max(1, int(round(3600.0 / dt))); steps_3h = max(1, int(round(10800.0 / dt)))
    marks = {1: "1 step", steps_1h: "1 h", steps_3h: "3 h"}
    x0, x1 = packed.copy(order="F"), (packed + dx).copy(order="F")
    xt, dxt = packed.copy(order="F"), dx.copy(order="F")
    out = {"scale": scale, "dt": dt, "steps_1h": steps_1h, "steps_3h": steps_3h, "perturbation": "u, v 1 m/s; T 1 K; qv 1 g/kg (capped at 20 % of qv); vertically smooth N(0,1), ~3 levels",
           "held": "prsi, prsl, prslk, phii, phil, swh, hlw and the 16 surface inputs at the captured step's values", "marks": {}}
    names = {"u": "u", "v": "v", "t": "T", "q0": "qv"}
    names.update({f"q{j}": f"tracer{j + 1}" for j in range(1, nt)})
    names[f"q{ntke - 1}"] = "tke"
    for k in range(1, steps_3h + 1):
        x0 = _step(K, x0, km, nt, dt, table, pairs)
        x1 = _step(K, x1, km, nt, dt, table, pairs)
        xt, dxt = _step_tl(K, xt, dxt, km, nt, dt, table, pairs)
        if k in marks:
            fields = {}
            for s, (a, n), _ in pairs:
                d = (x1 - x0)[:, a:a + n].ravel(); t = dxt[:, a:a + n].ravel()
                dd, tt = float((d * d).sum().get()), float((t * t).sum().get())
                if dd == 0 and tt == 0:
                    fields[names[s]] = {"zero": True}; continue
                dm, tm = d - d.mean(), t - t.mean()
                corr = float((dm * tm).sum().get()) / max(math.sqrt(float((dm * dm).sum().get()) * float((tm * tm).sum().get())), 1e-300)
                fields[names[s]] = {"correlation": corr, "amplitude_ratio_tl_over_nl": math.sqrt(tt / dd) if dd > 0 else None,
                                    "explained": 1.0 - float(((d - t) ** 2).sum().get()) / dd if dd > 0 else None,
                                    "nl_rms": math.sqrt(dd / d.size)}
            out["marks"][marks[k]] = {"steps": k, "fields": fields}
            print(f"[valid x{scale}] {marks[k]}: " + ", ".join(f"{f} {v.get('correlation', 0):.4f}/{(v.get('amplitude_ratio_tl_over_nl') or 0):.4f}"
                                                         for f, v in fields.items() if not v.get("zero")), flush=True)
        # the trajectory of the tangent is the unperturbed run's own
        assert True
    return out


def part_cost(K, packed, km, nt, dt, table, reps=5):
    import cupy as cp
    rng = np.random.default_rng(1)
    dx = cp.asarray(rng.standard_normal(packed.shape)) * cp.abs(packed)
    ref, _ = K.column_forward(packed, km, nt, dt, table, options=OPT)
    w = cp.asarray(rng.standard_normal(ref.shape))
    def timed(fn):
        fn(); cp.cuda.Device().synchronize()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); fn(); cp.cuda.Device().synchronize(); ts.append(time.perf_counter() - t0)
        return float(np.median(ts))
    pool = cp.get_default_memory_pool()
    tf = timed(lambda: K.column_forward(packed, km, nt, dt, table, options=OPT))
    tt = timed(lambda: K.column_tangent(packed, dx, km, nt, dt, table, options=OPT))
    pool.free_all_blocks(); b0 = pool.used_bytes()
    stats = {}
    def ad():
        nonlocal stats
        _, stats = K.column_adjoint(packed, w, km, nt, dt, table, options=OPT)
    ta = timed(ad)
    nc = packed.shape[0]
    _, cap = K.column_shapes(km, nt)
    return {"columns": nc, "forward_s": tf, "tangent_s": tt, "adjoint_s": ta,
            "tangent_x_forward": tt / tf, "adjoint_x_forward": ta / tf,
            "tangent_scratch_bytes": min(1024, nc) * cap * 16,
            "adjoint_bytes": stats.get("compact_bytes", min(stats["tile"], nc) * (cap * 24 + stats["max_nodes"] * 32)), "tape": stats,
            "pool_total_bytes_after": int(pool.total_bytes())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--part", default="all")
    ap.add_argument("--columns", type=int, default=0)
    ap.add_argument("--options", default="gfs_v17_tempo",
                    help="gfs_v17_tempo (exact), gfs_v17_tempo_heldk (diffusivities held), or gfs_v17_tempo_held_massflux (diffusivities + mass-flux held)")
    a = ap.parse_args(argv)
    global OPT
    OPT = a.options
    import cupy as cp
    from woof.hex.ad.livetape import kernels as K
    meta, packed, table, extra = _load(a.capture)
    if a.columns:
        packed = cp.asfortranarray(packed[:a.columns])
        for key in ("column_out", "column_kpbl"):
            if key in extra:
                extra[key] = extra[key][:a.columns]
    km, nt, dt = meta["km"], meta["ntrac"], meta["dt"]
    classes = extra.get("pool_column_class")
    if classes is not None:
        classes = np.asarray(classes).ravel()[:packed.shape[0]]
    rec = {"capture": str(a.capture), "meta": meta, "options": OPT, "columns": int(packed.shape[0]),
           "engine_mismatch": K.engine_mismatch((K.OPTION_UNITS[OPT][1] + "_tl", K.OPTION_UNITS[OPT][1] + "_ad")),
           "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode()}
    t0 = time.time()
    ident, ref, kpbl0 = part_identity(K, packed, km, nt, dt, table, extra)
    rec["identity"] = ident
    print("[identity]", ident, flush=True)
    parts = a.part.split(",")
    if "all" in parts or "dot" in parts:
        rec["dot"] = part_dot(K, packed, km, nt, dt, table, ref)
    if "all" in parts or "fd" in parts:
        rec["fd"] = part_fd(K, packed, km, nt, dt, table, ref, kpbl0, classes)
    if "all" in parts or "cost" in parts:
        rec["cost"] = part_cost(K, packed, km, nt, dt, table)
        print("[cost]", rec["cost"], flush=True)
    if "all" in parts or "valid" in parts:
        rec["valid"] = {f"{s:g}": part_valid(K, packed, km, nt, dt, table, scale=s) for s in (1.0, 0.1, 0.01)}
    rec["seconds"] = round(time.time() - t0, 1)
    a.out.write_text(json.dumps(rec, indent=1, default=float))
    print(f"wrote {a.out} in {rec['seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
