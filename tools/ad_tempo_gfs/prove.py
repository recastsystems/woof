# SPDX-License-Identifier: Apache-2.0
"""Proofs of the TEMPO twin (woof.ad.tempo_gfs) on real 60 km columns, binary64, strict numerics.

  GPUWM_WRF_EXACT=1 prove.py COLS.npz TABLES OUT.json [--tile 512] [--limiter upstream|closed]
                    [--only replay,fd,dot,validity,cost] [--calls 10,30]

  replay    the record kernel's primal outputs against the forward (TempoRuntime.step, the gfs_v17 profile's
            call) on every column: bytes that differ (must be 0).
  fd        tangent-linear against centred finite differences of the forward, for every input field and
            every output: free (the forward as it is; columns whose branch or integer log changes at the
            size are ON-SWITCH and reported apart) and branch-held (the logged branches imposed: the house
            switch treatment, exact-against-held.md), at sizes 1e-4..1e-7 of the direction.
  dot       <TL x, y> against <x, AD y> per column.
  validity  TEMPO-only column model: N chained calls of 360 s (p, w, dz held), the tangent-linear evolution
            against the difference of two nonlinear runs for increments of 1 K, 1 g/kg (capped at 0.3 qv),
            1 m/s: correlation and amplitude ratio by field.
  cost      forward, record, tangent and adjoint times per call; tape bytes per column.
"""
import json, sys, time
import numpy as np

cols_path, tables, out_path = sys.argv[1:4]
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
TILE = int(arg("--tile", "512"))
LIMITER = arg("--limiter", None)
ONLY = set(arg("--only", "replay,fd,dot,validity,cost").split(","))
CALLS = [int(x) for x in arg("--calls", "1,10,30").split(",")]
DT = float(arg("--dt", "360"))
REGULARIZED = ("--regularized" in sys.argv) or ("--held-precip" in sys.argv)
sys.path.insert(0, arg("--eng", "."))
import cupy as cp
from woof import numerics
from woof.core import tempo_runtime as tr
from woof.ad.tempo_gfs.runtime import (TempoGfsTwin, ctx_for, gfs_v17_config, IN_FIELDS, OUT_FIELDS,
                                        OUT_SURFACE)

D = np.load(cols_path)
cats = D["category"]
ncol, nz = D["t"].shape
X0 = {k: np.ascontiguousarray(D[k]) for k in IN_FIELDS}   # (ncol, nz)
rt = tr.TempoRuntime(table_dir=tables, hailaware=False, nz_max=nz, version="v3.2.5", host_constants="gfs")
cfg = gfs_v17_config(LIMITER)
t0 = time.time()
tw = TempoGfsTwin(rt, nz, regularized=REGULARIZED)
R = {"numerics": numerics.mode(), "limiter": tr.rain_snow_limiter(cfg.rain_snow_limiter), "ncol": int(ncol),
     "nz": int(nz), "dt": DT, "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
     "twin_compile_s": time.time() - t0, "manifest": tw.manifest,
     "categories": {c: int((cats == c).sum()) for c in np.unique(cats)}}
print(f"twin ready {R['twin_compile_s']:.0f}s ncol {ncol} nz {nz} {R['device']} {R['numerics']} {R['limiter']}",
      flush=True)
ctx = ctx_for(rt, cfg, DT, first_call=False)
NIN, NOUT = len(IN_FIELDS) * nz, len(OUT_FIELDS) * nz + len(OUT_SURFACE)
OUTN = [f for f in OUT_FIELDS] + list(OUT_SURFACE)


def out_slices():
    s = {f: slice(m * nz, (m + 1) * nz) for m, f in enumerate(OUT_FIELDS)}
    for m, f in enumerate(OUT_SURFACE):
        s[f] = slice(len(OUT_FIELDS) * nz + m, len(OUT_FIELDS) * nz + m + 1)
    return s


OS = out_slices()


def dev_fields(X):
    """name -> (nz, ncol) device arrays."""
    return {k: cp.asarray(np.ascontiguousarray(X[k].T)) for k in IN_FIELDS}


def forward(X, dt=DT):
    """The gfs_v17 profile's TEMPO call (TempoRuntime.step, binary64): outputs as the twin orders them."""
    dev = {k: cp.asarray(np.ascontiguousarray(X[k].T.reshape(nz, 1, -1))) for k in IN_FIELDS}
    for k in ("nc", "nwfa", "nifa", "ng", "qb"):
        dev[k] = cp.zeros_like(dev["t"])
    rt.first_call = False
    o = rt.step(dev, dt, cfg, skip_coldiag=True)
    y = np.zeros((NOUT, X["t"].shape[0]))
    for m, f in enumerate(OUT_FIELDS):
        y[OS[f]] = cp.asnumpy(dev[f]).reshape(nz, -1)
    for f in OUT_SURFACE:
        y[OS[f]] = cp.asnumpy(o["surface"][f]).reshape(1, -1)
    return y


def tiles():
    for c0 in range(0, ncol, TILE):
        yield c0, min(ncol, c0 + TILE)


SCALE = {"t": None, "p": "abs", "w": None, "dz": "abs", "qv": "abs"}
FLOOR = {"t": 1.0, "p": 0.0, "w": 0.1, "dz": 0.0, "qv": 1e-6, "qc": 1e-6, "qr": 1e-6, "qi": 1e-6, "qs": 1e-6,
         "qg": 1e-6, "ni": 1e3, "nr": 1e3}


def direction(X, rng, fields=IN_FIELDS):
    """(nin, ncol) direction: N(0,1) times (|x| + floor) per input field (zero outside `fields`)."""
    d = np.zeros((NIN, X["t"].shape[0]))
    for j, f in enumerate(IN_FIELDS):
        if f not in fields:
            continue
        # t and w: absolute (1 K, 0.1 m/s); every other input relative to its own value, so a species or
        # number that is zero stays zero (creating one where none exists is TEMPO's existence switch, not a
        # derivative) and a centred difference never makes a negative mixing ratio.
        scale = FLOOR[f] if f in ("t", "w") else np.abs(X[f].T)
        d[j * nz:(j + 1) * nz] = rng.standard_normal((nz, X["t"].shape[0])) * scale
    return d


def changed(r0, r1):
    """Per column: does the branch / integer log of r1 differ from r0's?"""
    c0, c1 = r0["counts"], r1["counts"]
    diff = (c0[:, :3] != c1[:, :3]).any(axis=1)
    nb = min(r0["br"].shape[0], r1["br"].shape[0]); ni = min(r0["il"].shape[0], r1["il"].shape[0])
    diff |= cp.asnumpy((r0["br"][:nb] != r1["br"][:nb]).any(axis=0))
    diff |= cp.asnumpy((r0["il"][:ni] != r1["il"][:ni]).any(axis=0))
    return diff


timing = {"forward_s": 0.0, "record_s": 0.0, "count_s": 0.0, "tl_s": 0.0, "adj_s": 0.0}
sync = cp.cuda.Device().synchronize
rng = np.random.default_rng(20261201)

if "replay" in ONLY or "cost" in ONLY:
    sync(); t1 = time.time(); yf = forward(X0); sync(); timing["forward_s"] = time.time() - t1
    F = dev_fields(X0)
    diff_words = 0; worst = 0.0; nodes = []; bits = []; ints = []; col_bytes = []; total_tape_bytes = 0
    for c0, c1 in tiles():
        sync(); t1 = time.time()
        rec = tw.record(F, ctx, np.arange(c0, c1))
        sync(); timing["record_s"] += time.time() - t1
        y = cp.asnumpy(rec["yout"])
        diff_words += int((y.view(np.int64) != yf[:, c0:c1].view(np.int64)).sum())
        worst = max(worst, float(np.max(np.abs(y - yf[:, c0:c1]))))
        nodes += list(rec["counts"][:, 0]); bits += list(rec["counts"][:, 1]); ints += list(rec["counts"][:, 2])
        col_bytes += list(rec["tape_bytes_per_col"]); total_tape_bytes += int(rec["total_tape_bytes"])
        xd = cp.asarray(direction({k: X0[k][c0:c1] for k in IN_FIELDS}, rng))
        sync(); t1 = time.time(); tw.tl(rec, xd); sync(); timing["tl_s"] += time.time() - t1
        yb = cp.asarray(rng.standard_normal((NOUT, c1 - c0)))
        sync(); t1 = time.time(); tw.adj(rec, yb); sync(); timing["adj_s"] += time.time() - t1
        del rec
    nodes = np.array(nodes)
    R["replay"] = {"words": int(yf.size), "words_differing": diff_words, "max_abs_diff": worst,
                   "verdict": "PASS" if diff_words == 0 else "FAIL"}
    R["cost"] = {**timing, "tile": TILE,
                 "record_over_forward": timing["record_s"] / timing["forward_s"],
                 "tl_over_forward": timing["tl_s"] / timing["forward_s"],
                 "adj_over_forward": timing["adj_s"] / timing["forward_s"],
                 "tape_nodes_per_column": {"median": float(np.median(nodes)), "max": int(nodes.max())},
                 "branch_bits_per_column_max": int(max(bits)), "int_log_per_column_max": int(max(ints)),
                 "tape_bytes_per_column_median": float(np.median(col_bytes)),
                 "tape_bytes_per_column_mean": float(np.mean(col_bytes)),
                 "tape_bytes_per_column_max": int(max(col_bytes)),
                 "total_tape_bytes": int(total_tape_bytes),
                 "tl_scratch_bytes_per_column_max": int(nodes.max()) * 8}
    print("replay", R["replay"], flush=True); print("cost", R["cost"], flush=True)

if "fd" in ONLY:
    EPS = [1e-4, 1e-5, 1e-6, 1e-7]
    F = dev_fields(X0)
    acc = {}   # (eps, mode, input, output) -> [sum fd*tl, sum tl*tl, sum (fd-tl)^2]
    onsw = {e: {f: np.zeros(ncol, bool) for f in IN_FIELDS} for e in EPS}
    for c0, c1 in tiles():
        n = c1 - c0
        Xt = {k: X0[k][c0:c1] for k in IN_FIELDS}
        base = tw.record(F, ctx, np.arange(c0, c1), log_branches=True)
        for j, f in enumerate(IN_FIELDS):
            d = direction(Xt, rng, fields=(f,))
            yt = cp.asnumpy(tw.tl(base, cp.asarray(d)))
            for e in EPS:
                res = {}
                for sgn in (+1, -1):
                    xp = cp.asarray(sgn * e * d)
                    rf = tw.record(F, ctx, np.arange(c0, c1), xpert=xp, log_branches=True)
                    rh = tw.record(F, ctx, np.arange(c0, c1), xpert=xp, replay=base, log_branches=True)
                    res[sgn] = (cp.asnumpy(rf["yout"]), cp.asnumpy(rh["yout"]), changed(base, rf))
                    del rf, rh
                sw = res[1][2] | res[-1][2]
                onsw[e][f][c0:c1] = sw
                for mode, ix in (("free", 0), ("held", 1)):
                    fd = (res[1][ix] - res[-1][ix]) / (2 * e)
                    for o in OUTN:
                        s = OS[o]
                        for part, mask in (("off", ~sw), ("on", sw), ("all", np.ones(n, bool))):
                            if mode == "held" and part != "all":
                                continue
                            ok = mask & np.isfinite(fd[s]).all(axis=0)
                            a, b = fd[s][:, ok], yt[s][:, ok]
                            k = (e, mode + "_" + part, f, o)
                            v = acc.setdefault(k, np.zeros(4))
                            v += [float((a * b).sum()), float((b * b).sum()), float(((a - b) ** 2).sum()),
                                  float((mask & ~ok).sum())]
        del base
        print(f"fd tile {c0}-{c1} done", flush=True)
    table = {}
    for (e, mode, f, o), (ab, bb, dd, bad) in acc.items():
        if bb == 0.0:
            continue
        table.setdefault(f"{e:g}", {}).setdefault(mode, {}).setdefault(f, {})[o] = {
            "ratio": ab / bb, "rel_l2": (dd / bb) ** 0.5, "nonfinite_columns": int(bad)}
    best = {}
    for mode in ("held_all", "free_off"):
        rows = []
        for f in IN_FIELDS:
            for o in OUTN:
                cand = [(abs(table[e][mode][f][o]["ratio"] - 1.0), e) for e in table
                        if mode in table[e] and f in table[e][mode] and o in table[e][mode][f]]
                if cand:
                    rows.append((min(cand), f, o))
        if not rows:
            continue
        w = max(rows)
        best[mode] = {"pairs": len(rows), "pairs_within_1e-6": sum(1 for r in rows if r[0][0] <= 1e-6),
                      "worst": {"abs_ratio_minus_1": w[0][0], "size": w[0][1], "input": w[1], "output": w[2]},
                      "median_abs_ratio_minus_1": float(np.median([r[0][0] for r in rows])),
                      "over_1e-6": [{"input": r[1], "output": r[2], "abs_ratio_minus_1": r[0][0], "size": r[0][1]}
                                    for r in sorted(rows, reverse=True) if r[0][0] > 1e-6]}
    worst = {}
    for e, modes in table.items():
        for mode, ins in modes.items():
            pairs = [(abs(v["ratio"] - 1.0), f, o, v) for f, outs in ins.items() for o, v in outs.items()]
            w = max(pairs)
            worst.setdefault(e, {})[mode] = {"worst_abs_ratio_minus_1": w[0], "input": w[1], "output": w[2],
                                            "rel_l2": w[3]["rel_l2"], "pairs": len(pairs),
                                            "pairs_within_1e-6": sum(1 for p in pairs if p[0] <= 1e-6)}
    share = {}
    for e in EPS:
        anyc = np.zeros(ncol, bool)
        for f in IN_FIELDS:
            anyc |= onsw[e][f]
        share[f"{e:g}"] = {"any_input": float(anyc.mean()),
                           "by_input": {f: float(onsw[e][f].mean()) for f in IN_FIELDS},
                           "by_category_any_input": {c: float(anyc[cats == c].mean()) for c in np.unique(cats)}}
    R["fd"] = {"sizes": EPS, "table": table, "worst": worst, "best_size_per_pair": best,
               "on_switch_share": share}
    print("fd best size per pair", json.dumps({m: {k: v for k, v in b.items() if k != "over_1e-6"}
                                               for m, b in best.items()}), flush=True)
    print("fd pairs over 1e-6 (held)", json.dumps(best.get("held_all", {}).get("over_1e-6", [])[:40]), flush=True)
    print("fd worst", json.dumps(worst, indent=0), flush=True)
    print("on-switch share", json.dumps({e: s["any_input"] for e, s in share.items()}), flush=True)

if "dot" in ONLY:
    F = dev_fields(X0)
    rels = []; relt = []
    for c0, c1 in tiles():
        n = c1 - c0
        rec = tw.record(F, ctx, np.arange(c0, c1))
        xd = direction({k: X0[k][c0:c1] for k in IN_FIELDS}, rng)
        yb = rng.standard_normal((NOUT, n))
        y0 = cp.asnumpy(rec["yout"])
        for o in OUTN:                    # each output field weighted by the inverse of its own size
            rms = float(np.sqrt(np.mean(y0[OS[o]] ** 2)))
            yb[OS[o]] /= rms if rms > 0 else 1.0
        yt = cp.asnumpy(tw.tl(rec, cp.asarray(xd)))
        xb = cp.asnumpy(tw.adj(rec, cp.asarray(yb)))
        lhs = (yt * yb).sum(axis=0); rhs = (xd * xb).sum(axis=0)
        terms = np.abs(yt * yb).sum(axis=0) + 1e-300
        rels += list(np.abs(lhs - rhs) / np.maximum(np.maximum(np.abs(lhs), np.abs(rhs)), 1e-300))
        relt += list(np.abs(lhs - rhs) / terms)
        del rec
    rels = np.array(rels); relt = np.array(relt)
    R["dot"] = {"columns": int(rels.size), "max_rel": float(rels.max()), "median_rel": float(np.median(rels)),
                "p99_rel": float(np.percentile(rels, 99)), "columns_over_1e-12": int((rels > 1e-12).sum()),
                "max_rel_to_summed_terms": float(relt.max()), "median_rel_to_summed_terms": float(np.median(relt)),
                "columns_over_1e-12_of_summed_terms": int((relt > 1e-12).sum()),
                "worst_columns": [int(i) for i in np.argsort(-rels)[:5]],
                "worst_columns_category": [str(cats[i]) for i in np.argsort(-rels)[:5]]}
    print("dot", R["dot"], flush=True)

if "validity" in ONLY:
    kinds = {"T_1K": ("t", 1.0), "qv_1gkg": ("qv", 1.0e-3), "w_1ms": ("w", 1.0)}
    STATE = ("t", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
    R["validity"] = {}
    for name, (f, amp) in kinds.items():
        rng2 = np.random.default_rng(7)
        dx = {k: np.zeros_like(X0[k]) for k in IN_FIELDS}
        r = rng2.standard_normal(X0[f].shape)
        dx[f] = amp * r if f != "qv" else np.clip(amp * r, -0.3 * X0["qv"], 0.3 * X0["qv"])
        Xb = {k: X0[k].copy() for k in IN_FIELDS}
        Xp = {k: X0[k] + dx[k] for k in IN_FIELDS}
        xdot = {k: dx[k].copy() for k in IN_FIELDS}
        precip_tl = np.zeros(ncol); precip_b = np.zeros(ncol); precip_p = np.zeros(ncol)
        res = {}
        for call in range(1, max(CALLS) + 1):
            # tangent along the base trajectory, one tape per call (p, w, dz held: TEMPO-only column model)
            F = dev_fields(Xb)
            ynext = np.zeros((NOUT, ncol)); ydot = np.zeros((NOUT, ncol))
            for c0, c1 in tiles():
                rec = tw.record(F, ctx, np.arange(c0, c1))
                xd = np.concatenate([xdot[k][c0:c1].T for k in IN_FIELDS], axis=0)
                ydot[:, c0:c1] = cp.asnumpy(tw.tl(rec, cp.asarray(xd)))
                ynext[:, c0:c1] = cp.asnumpy(rec["yout"])
                del rec
            yp = forward(Xp)
            for m, k in enumerate(STATE):
                Xb[k] = ynext[OS[k]].T.copy(); Xp[k] = yp[OS[k]].T.copy(); xdot[k] = ydot[OS[k]].T.copy()
            for s_ in ("rain_precip", "ice_liquid_equiv_precip", "snow_liquid_equiv_precip",
                       "graupel_liquid_equiv_precip"):
                precip_tl += ydot[OS[s_]][0]; precip_b += ynext[OS[s_]][0]; precip_p += yp[OS[s_]][0]
            if call in CALLS:
                row = {}
                for k in STATE:
                    nl = (Xp[k] - Xb[k]).ravel(); tl = xdot[k].ravel()
                    if np.all(nl == 0) and np.all(tl == 0):
                        continue
                    c = float(np.corrcoef(nl, tl)[0, 1]) if nl.std() > 0 and tl.std() > 0 else float("nan")
                    row[k] = {"corr": c, "amp_ratio": float(np.linalg.norm(tl) / max(np.linalg.norm(nl), 1e-300))}
                nl = precip_p - precip_b; tl = precip_tl
                if nl.std() > 0 and tl.std() > 0:
                    row["surface_precip"] = {"corr": float(np.corrcoef(nl, tl)[0, 1]),
                                             "amp_ratio": float(np.linalg.norm(tl) / np.linalg.norm(nl))}
                res[f"{call}x{int(DT)}s"] = row
                print(name, call, json.dumps({k: (round(v['corr'], 4), round(v['amp_ratio'], 4))
                                              for k, v in row.items()}), flush=True)
        R["validity"][name] = res

json.dump(R, open(out_path, "w"), indent=1, default=float)
print("wrote", out_path)
