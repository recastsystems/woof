# SPDX-License-Identifier: Apache-2.0
"""Dot-test rounding scale of the TEMPO twin: per column, |<TL x, y> - <x, AD y>| against
S = sum over tape nodes of |tvdot_n * avbar_n| (the size of the terms the two sweeps accumulate).
A transpose defect shows as a ratio far above binary64 rounding; rounding in a cancelling chain shows as
a ratio near 1e-16 with S much larger than |<TL x, y>|.
  GPUWM_WRF_EXACT=1 dot_scale.py COLS.npz TABLES OUT.json [--tile 640]"""
import json, sys
import numpy as np
sys.path.insert(0, ".")
import cupy as cp
from woof.core import tempo_runtime as tr
from woof.ad.tempo_gfs.runtime import TempoGfsTwin, ctx_for, gfs_v17_config, IN_FIELDS, OUT_FIELDS, OUT_SURFACE
cols_path, tables, out = sys.argv[1:4]
TILE = int(sys.argv[sys.argv.index("--tile") + 1]) if "--tile" in sys.argv else 640
D = np.load(cols_path); cats = D["category"]; ncol, nz = D["t"].shape
rt = tr.TempoRuntime(table_dir=tables, hailaware=False, nz_max=nz, version="v3.2.5", host_constants="gfs")
cfg = gfs_v17_config(None); tw = TempoGfsTwin(rt, nz); ctx = ctx_for(rt, cfg, 360.0)
F = {k: cp.asarray(np.ascontiguousarray(D[k].T)) for k in IN_FIELDS}
NOUT = len(OUT_FIELDS) * nz + len(OUT_SURFACE)
rng = np.random.default_rng(20261201)
FLOOR = {"t": 1.0, "p": 0.0, "w": 0.1, "dz": 0.0, "qv": 1e-6, "qc": 1e-6, "qr": 1e-6, "qi": 1e-6, "qs": 1e-6,
         "qg": 1e-6, "ni": 1e3, "nr": 1e3}
r_terms, r_S, ratioS = [], [], []
r_dd, r_dd_terms, tl_dd_vs_tl = [], [], []
for c0 in range(0, ncol, TILE):
    c1 = min(ncol, c0 + TILE); n = c1 - c0
    rec = tw.record(F, ctx, np.arange(c0, c1))
    xd = np.concatenate([rng.standard_normal((nz, n)) * ((np.abs(D[f][c0:c1].T) if f not in ("t", "w") else 0.0)
                                                         + FLOOR[f]) for f in IN_FIELDS])
    y0 = cp.asnumpy(rec["yout"]); yb = rng.standard_normal((NOUT, n))
    for m in range(len(OUT_FIELDS)):
        s = slice(m * nz, (m + 1) * nz); rms = np.sqrt(np.mean(y0[s] ** 2)); yb[s] /= rms if rms > 0 else 1
    for m in range(len(OUT_SURFACE)):
        s = len(OUT_FIELDS) * nz + m; rms = np.sqrt(np.mean(y0[s] ** 2)); yb[s] /= rms if rms > 0 else 1
    yt, tv = tw.tl(rec, cp.asarray(xd), scratch=True)
    S = cp.asnumpy(cp.abs(tv).max(axis=0))          # placeholder overwritten below
    xb, av = tw.adj(rec, cp.asarray(yb), scratch=True)
    N = cp.asarray(rec["counts"][:, 0])
    rows = cp.arange(tv.shape[0])[:, None]
    mask = rows < N[None, :]
    S = cp.asnumpy(cp.where(mask, cp.abs(tv * av), 0.0).sum(axis=0))
    yt = cp.asnumpy(yt); xb = cp.asnumpy(xb)
    lhs = (yt * yb).sum(axis=0); rhs = (xd * xb).sum(axis=0)
    e = np.abs(lhs - rhs)
    r_terms += list(e / (np.abs(yt * yb).sum(axis=0) + 1e-300)); r_S += list(e / (S + 1e-300))
    yt2 = cp.asnumpy(tw.tl_dd(rec, cp.asarray(xd))); xb2 = cp.asnumpy(tw.adj_dd(rec, cp.asarray(yb)))
    l2 = (yt2 * yb).sum(axis=0); r2 = (xd * xb2).sum(axis=0)
    r_dd += list(np.abs(l2 - r2) / np.maximum(np.maximum(np.abs(l2), np.abs(r2)), 1e-300))
    r_dd_terms += list(np.abs(l2 - r2) / (np.abs(yt2 * yb).sum(axis=0) + 1e-300))
    tl_dd_vs_tl += list(np.abs(yt2 - yt).max(axis=0) / (np.abs(yt2).max(axis=0) + 1e-300))
    ratioS += list(S / (np.abs(yt * yb).sum(axis=0) + 1e-300))
    del rec, tv, av
r_terms = np.array(r_terms); r_S = np.array(r_S); ratioS = np.array(ratioS)
w = np.argsort(-r_terms)[:10]
r_dd = np.array(r_dd); r_dd_terms = np.array(r_dd_terms); tl_dd_vs_tl = np.array(tl_dd_vs_tl)
R = {"columns": int(ncol),
     "dd_sweeps": {"max_rel": float(r_dd.max()), "median_rel": float(np.median(r_dd)),
                   "columns_over_1e-12": int((r_dd > 1e-12).sum()), "max_rel_to_output_terms": float(r_dd_terms.max()),
                   "binary64_tl_vs_dd_tl_max_rel_of_column_max": float(tl_dd_vs_tl.max())}, "max_err_over_output_terms": float(r_terms.max()),
     "max_err_over_node_terms_S": float(r_S.max()), "median_err_over_S": float(np.median(r_S)),
     "worst10": [{"col": int(i), "cat": str(cats[i]), "err_over_terms": float(r_terms[i]),
                  "err_over_S": float(r_S[i]), "S_over_output_terms": float(ratioS[i])} for i in w]}
json.dump(R, open(out, "w"), indent=1); print(json.dumps(R, indent=1))
