# SPDX-License-Identifier: Apache-2.0
"""The four house gates (woof.ad.gates) of the gfs_v17 TEMPO twin on real columns, binary64, strict numerics.

  GPUWM_WRF_EXACT=1 gate.py COLS.npz TABLES OUT.json [--tile 560] [--inputs t,p,...] [--sizes ...]

G1  the twin's recorded primal against the forward (TempoRuntime.step, the gfs_v17 profile's call): words differing.
G2  <TL x, w> against <x, AD w> per column, binary64 (bar 1e-12 of the summed terms, the summed-terms form the twin's
    tape needs: its internal terms are up to 1e9 times its outputs in deep convection) and compensated (dd) sweeps.
G3  per (input field, output field): J(h) = <TL_o, y_o(x + h d)> / <TL_o, TL_o> on the branch-held forward (the
    house switch treatment: the trajectory's logged branches and integer indices imposed), d drawn as the TEMPO
    gate's own direction (N(0,1) x |x| for species, numbers, p and dz; 1 K for t), the 15 house sizes 1e-1 .. 1e-8, then
    woof.ad.gates.taylor_test (taylor / first-order / not-judgeable / fail) and hex's unit Taylor-V reading (best
    |ratio - 1| over the sizes; hrrrv5's bar for smooth unit cases is 1e-3).  The columns whose free (unheld) forward
    leaves the trajectory's branches at a size are counted per size (on a switch), never dropped.
G4  zero in gives exactly zero out (tangent and adjoint); the adjoint twice gives the same bytes.
"""
import json
import math
import sys
import time

import numpy as np

cols_path, tables, out_path = sys.argv[1:4]
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
TILE = int(arg("--tile", "560"))
sys.path.insert(0, arg("--eng", "."))
import cupy as cp
from woof import numerics
from woof.ad import gates as G
from woof.core import tempo_runtime as tr
from woof.ad.tempo_gfs.runtime import (TempoGfsTwin, ctx_for, gfs_v17_config, IN_FIELDS, OUT_FIELDS,
                                        OUT_SURFACE)

SIZES = [float(x) for x in arg("--sizes", ",".join(f"{s:.6g}" for s in G.DEFAULT_SIZES)).split(",")]
INPUTS = [x for x in arg("--inputs", ",".join(f for f in IN_FIELDS if f != "w")).split(",") if x]
UNIT_BAR = 1e-3        # hex docs/differentiable/CHECKS.md, Taylor V: smooth unit cases
DOT_BAR = 1e-12

D = np.load(cols_path)
cats = D["category"]
ncol, nz = D["t"].shape
X0 = {k: np.ascontiguousarray(D[k]) for k in IN_FIELDS}
rt = tr.TempoRuntime(table_dir=tables, hailaware=False, nz_max=nz, version="v3.2.5", host_constants="gfs")
cfg = gfs_v17_config(None)
t0 = time.time()
tw = TempoGfsTwin(rt, nz)
R = {"numerics": numerics.mode(), "limiter": tr.rain_snow_limiter(cfg.rain_snow_limiter), "columns": int(ncol),
     "levels": int(nz), "pool": cols_path, "sizes": SIZES,
     "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "twin_compile_s": time.time() - t0,
     "manifest": tw.manifest, "categories": {str(c): int((cats == c).sum()) for c in np.unique(cats)}}
print(f"twin ready {R['twin_compile_s']:.0f}s {ncol} cols {nz} levels {R['device']} {R['numerics']} {R['limiter']}",
      flush=True)
DT = 360.0
ctx = ctx_for(rt, cfg, DT, first_call=False)
NIN, NOUT = len(IN_FIELDS) * nz, len(OUT_FIELDS) * nz + len(OUT_SURFACE)
OUTN = list(OUT_FIELDS) + list(OUT_SURFACE)
OS = {f: slice(m * nz, (m + 1) * nz) for m, f in enumerate(OUT_FIELDS)}
for m, f in enumerate(OUT_SURFACE):
    OS[f] = slice(len(OUT_FIELDS) * nz + m, len(OUT_FIELDS) * nz + m + 1)
F = {k: cp.asarray(np.ascontiguousarray(X0[k].T)) for k in IN_FIELDS}
rng = np.random.default_rng(20261201)
tiles = [(c0, min(ncol, c0 + TILE)) for c0 in range(0, ncol, TILE)]


def direction(f, c0, c1):
    d = np.zeros((NIN, c1 - c0))
    j = IN_FIELDS.index(f)
    scale = {"t": 1.0, "w": 0.1}.get(f)
    scale = np.abs(X0[f][c0:c1].T) if scale is None else scale
    d[j * nz:(j + 1) * nz] = rng.standard_normal((nz, c1 - c0)) * scale
    return d


def changed(r0, r1):
    c0, c1 = r0["counts"], r1["counts"]
    diff = (c0[:, :3] != c1[:, :3]).any(axis=1)
    nb = min(r0["br"].shape[0], r1["br"].shape[0]); ni = min(r0["il"].shape[0], r1["il"].shape[0])
    diff |= cp.asnumpy((r0["br"][:nb] != r1["br"][:nb]).any(axis=0))
    diff |= cp.asnumpy((r0["il"][:ni] != r1["il"][:ni]).any(axis=0))
    return diff


# ---------------------------------------------------------------- G1, G2, G4
dev = {k: cp.asarray(np.ascontiguousarray(X0[k].T.reshape(nz, 1, -1))) for k in IN_FIELDS}
for k in ("nc", "nwfa", "nifa", "ng", "qb"):
    dev[k] = cp.zeros_like(dev["t"])
rt.first_call = False
o = rt.step(dev, DT, cfg, skip_coldiag=True)
yf = np.zeros((NOUT, ncol))
for m, f in enumerate(OUT_FIELDS):
    yf[OS[f]] = cp.asnumpy(dev[f]).reshape(nz, -1)
for f in OUT_SURFACE:
    yf[OS[f]] = cp.asnumpy(o["surface"][f]).reshape(1, -1)
g1 = {"words": 0, "words_differing": 0}
g2 = {"columns": 0, "over_bar_terms": 0, "worst_terms": 0.0, "worst_plain": 0.0, "over_bar_plain": 0,
      "dd_over_bar_terms": 0, "dd_worst_terms": 0.0, "dd_worst_plain": 0.0, "dd_over_bar_plain": 0,
      "worst_column": None}
g4 = {"tl_zero_nonzero_words": 0, "ad_zero_nonzero_words": 0, "ad_repeat_bytes_differing": 0}
g2t = {"plain_s": 0.0, "default_s": 0.0}
agg = {"a": 0.0, "b": 0.0}
for c0, c1 in tiles:
    rec = tw.record(F, ctx, np.arange(c0, c1))
    y = cp.asnumpy(rec["yout"])
    g1["words"] += int(y.size)
    g1["words_differing"] += int((y.view(np.int64) != yf[:, c0:c1].view(np.int64)).sum())
    n = c1 - c0
    x = np.concatenate([direction(f, c0, c1)[IN_FIELDS.index(f) * nz:(IN_FIELDS.index(f) + 1) * nz]
                        for f in IN_FIELDS], axis=0)
    x[IN_FIELDS.index("w") * nz:(IN_FIELDS.index("w") + 1) * nz] = rng.standard_normal((nz, n)) * 0.1
    rms = np.sqrt(np.mean(y.reshape(-1, n) ** 2, axis=1, keepdims=True)) + 1e-300
    w = rng.standard_normal((NOUT, n)) / np.where(rms > 0, rms, 1.0)
    xd, wd = cp.asarray(x), cp.asarray(w)
    # "" = the plain binary64 sweeps (compensated=False); "dd_" = the twin's default (compensated) sweeps
    cp.cuda.Device().synchronize(); ts = time.time()
    tlx = cp.asnumpy(tw.tl(rec, xd, compensated=False)); adw = cp.asnumpy(tw.adj(rec, wd, compensated=False))
    cp.cuda.Device().synchronize(); g2t["plain_s"] += time.time() - ts; ts = time.time()
    tlx_dd = cp.asnumpy(tw.tl(rec, xd)); adw_dd = cp.asnumpy(tw.adj(rec, wd))
    cp.cuda.Device().synchronize(); g2t["default_s"] += time.time() - ts
    adw2 = cp.asnumpy(tw.adj(rec, wd))
    agg["a"] += math.fsum((tlx_dd * w).ravel().tolist()); agg["b"] += math.fsum((x * adw_dd).ravel().tolist())
    g4["ad_repeat_bytes_differing"] += int((adw_dd.view(np.uint8) != adw2.view(np.uint8)).sum())
    g4["tl_zero_nonzero_words"] += int(np.count_nonzero(cp.asnumpy(tw.tl(rec, cp.zeros_like(xd)))))
    g4["ad_zero_nonzero_words"] += int(np.count_nonzero(cp.asnumpy(tw.adj(rec, cp.zeros_like(wd)))))
    for c in range(n):
        for tag, tl_, ad_ in (("", tlx, adw), ("dd_", tlx_dd, adw_dd)):
            a_ = math.fsum((tl_[:, c] * w[:, c]).tolist()); b_ = math.fsum((x[:, c] * ad_[:, c]).tolist())
            terms = math.fsum(np.abs(tl_[:, c] * w[:, c]).tolist()) + math.fsum(np.abs(x[:, c] * ad_[:, c]).tolist())
            rel_t = abs(a_ - b_) / max(terms, 1e-300)
            if tag == "":
                g2["columns"] += 1
                rel_p = abs(a_ - b_) / max(abs(a_), abs(b_), 1e-300)
                g2["worst_plain"] = max(g2["worst_plain"], rel_p)
                if rel_t > g2["worst_terms"]:
                    g2["worst_terms"] = rel_t; g2["worst_column"] = int(c0 + c)
                g2["over_bar_terms"] += int(rel_t > DOT_BAR)
                g2["over_bar_plain"] += int(rel_p > DOT_BAR)
            else:
                rel_p = abs(a_ - b_) / max(abs(a_), abs(b_), 1e-300)
                g2["dd_worst_terms"] = max(g2["dd_worst_terms"], rel_t)
                g2["dd_over_bar_terms"] += int(rel_t > DOT_BAR)
                g2["dd_worst_plain"] = max(g2["dd_worst_plain"], rel_p)
                g2["dd_over_bar_plain"] += int(rel_p > DOT_BAR)
    del rec
R["G1"] = {**g1, "holds": g1["words_differing"] == 0}
R["G2"] = {**g2, **g2t, "bar_of_summed_terms": DOT_BAR,
           "default_sweeps_whole_set": G.dot_test(agg["a"], agg["b"], "float64"),
           "holds": g2["dd_over_bar_terms"] == 0 and G.dot_test(agg["a"], agg["b"], "float64")["holds"]}
R["G4"] = {**g4, "holds": all(v == 0 for v in g4.values())}
print("G1", R["G1"], "\nG2", R["G2"], "\nG4", R["G4"], flush=True)

# ---------------------------------------------------------------- G3
# J is summed over the columns whose branch-held forward stays finite at every size and sign for the input (a held
# branch off its trajectory can leave a function's domain, a log of a negative mass for instance); the columns left
# out are counted per input, never dropped silently.
pairs = []
onsw = {f: {f"{h:g}": 0 for h in SIZES} for f in INPUTS}
dropped = {}
NS = len(SIZES)
for f in INPUTS:
    acc = {o: {"j0": np.zeros(ncol), "tt": np.zeros(ncol), "terms": np.zeros(ncol), "jp": np.zeros((NS, ncol)),
               "jm": np.zeros((NS, ncol))} for o in OUTN}
    finite = np.ones(ncol, bool)
    for c0, c1 in tiles:
        d = direction(f, c0, c1)
        base = tw.record(F, ctx, np.arange(c0, c1), log_branches=True)
        tl = cp.asnumpy(tw.tl(base, cp.asarray(d)))
        y0 = cp.asnumpy(base["yout"])
        for o in OUTN:
            t_ = tl[OS[o]]
            acc[o]["tt"][c0:c1] = np.sum(t_ * t_, axis=0)
            acc[o]["j0"][c0:c1] = np.sum(t_ * y0[OS[o]], axis=0)
            acc[o]["terms"][c0:c1] = np.sum((t_ * y0[OS[o]]) ** 2, axis=0)
        for i, h in enumerate(SIZES):
            for s in (1, -1):
                xp = cp.asarray(s * h * d)
                rh = tw.record(F, ctx, np.arange(c0, c1), xpert=xp, replay=base, log_branches=True, keep=False)
                yh = cp.asnumpy(rh["yout"]); del rh
                if s == 1:
                    rf = tw.record(F, ctx, np.arange(c0, c1), xpert=xp, log_branches=True, prune=False)
                    onsw[f][f"{h:g}"] += int(changed(base, rf).sum()); del rf
                finite[c0:c1] &= np.isfinite(yh).all(axis=0)
                for o in OUTN:
                    with np.errstate(all="ignore"):
                        v = np.sum(tl[OS[o]] * yh[OS[o]], axis=0)
                    (acc[o]["jp"] if s == 1 else acc[o]["jm"])[i, c0:c1] = v
        del base
    dropped[f] = {"columns": int((~finite).sum()),
                  "by_category": {str(c): int(((~finite) & (cats == c)).sum()) for c in np.unique(cats)}}
    for o in OUTN:
        a = acc[o]
        tt = float(a["tt"][finite].sum())
        if tt == 0.0:
            continue
        j0 = float(a["j0"][finite].sum()) / tt
        jp = [float(a["jp"][i][finite].sum()) / tt for i in range(NS)]
        jm = [float(a["jm"][i][finite].sum()) / tt for i in range(NS)]
        floor = 8.0 * np.finfo(np.float64).eps * math.sqrt(float(a["terms"][finite].sum())) / tt
        res = G.taylor_test(j0, jp, jm, SIZES, 1.0, floor=floor,
                            switches=[onsw[f][f"{h:g}"] for h in SIZES])
        ratios = [r for r in res.ratios]
        errs = [abs(r - 1.0) if math.isfinite(r) else math.inf for r in ratios]
        ib = int(np.argmin(errs))
        pairs.append({"input": f, "output": o, "g3": res.outcome, "g3_reason": res.reason,
                      "g3_window": res.window, "taylor_v_best_err": errs[ib], "taylor_v_best_h": SIZES[ib],
                      "unit_bar_1e-3": errs[ib] <= UNIT_BAR, "ratios": ratios, "slopes": res.slopes,
                      "remainders": res.remainders, "columns_left_out": dropped[f]["columns"]})
        print(f"{f}->{o}: {res.outcome:13s} best |r-1| {errs[ib]:.2e} at {SIZES[ib]:g}  window {res.window}",
              flush=True)
    print(f"{f}: held forward not finite at some size in {dropped[f]['columns']} of {ncol} columns (left out of J)",
          flush=True)
R["G3"] = {"pairs": pairs, "on_switch_columns_by_input_and_size": onsw, "held_not_finite_columns": dropped,
           "outcomes": {k: sum(1 for p in pairs if p["g3"] == k) for k in ("taylor", "first-order", "not-judgeable",
                                                                         "fail", "held")},
           "unit_bar_pass": sum(1 for p in pairs if p["unit_bar_1e-3"]), "pairs_judged": len(pairs)}
print("G3 outcomes", R["G3"]["outcomes"], "unit bar", R["G3"]["unit_bar_pass"], "/", len(pairs), flush=True)
json.dump(R, open(out_path, "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
print("wrote", out_path)
