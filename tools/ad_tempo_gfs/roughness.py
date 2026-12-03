# SPDX-License-Identifier: Apache-2.0
"""The forward's own binary64 roughness along a held direction (TEMPO twin, gfs_v17 column).

  GPUWM_WRF_EXACT=1 roughness.py COLS.npz TABLES OUT.json [--cols 0:1120]

For an input field and an output: the branch-held forward at x + k h d, k = -10..10, h = 1e-9 (relative
directions, as the FD proofs), fitted by a line in k per column and level.  The residual R is the forward's
last-bit roughness along d (curvature is below 1e-16 over that span).  It predicts the FD error a size e
can reach: R / (e * ||TL d||); the measured FD error (fd_noise.py) is set beside it.
"""
import json, sys
import numpy as np
sys.path.insert(0, ".")
import cupy as cp
from woof.core import tempo_runtime as tr
from woof.ad.tempo_gfs.runtime import TempoGfsTwin, ctx_for, gfs_v17_config, IN_FIELDS, OUT_FIELDS, OUT_SURFACE

cols_path, tables, out = sys.argv[1:4]
a, b = (int(x) for x in (sys.argv[sys.argv.index("--cols") + 1] if "--cols" in sys.argv else "0:1120").split(":"))
D = np.load(cols_path); ncol, nz = D["t"].shape
rt = tr.TempoRuntime(table_dir=tables, hailaware=False, nz_max=nz, version="v3.2.5", host_constants="gfs")
tw = TempoGfsTwin(rt, nz); ctx = ctx_for(rt, gfs_v17_config(None), 360.0)
F = {k: cp.asarray(np.ascontiguousarray(D[k].T)) for k in IN_FIELDS}
OS = {f: slice(m * nz, (m + 1) * nz) for m, f in enumerate(OUT_FIELDS)}
for m, f in enumerate(OUT_SURFACE):
    OS[f] = slice(len(OUT_FIELDS) * nz + m, len(OUT_FIELDS) * nz + m + 1)
n = b - a
cols = np.arange(a, b)
base = tw.record(F, ctx, cols)
rng = np.random.default_rng(11)
h = 1e-9
K = np.arange(-10, 11)
R = {}
for f in ("t", "p", "dz", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr"):
    j = IN_FIELDS.index(f)
    d = np.zeros((len(IN_FIELDS) * nz, n))
    scale = 1.0 if f == "t" else np.abs(D[f][a:b].T)
    d[j * nz:(j + 1) * nz] = rng.standard_normal((nz, n)) * scale
    yt = cp.asnumpy(tw.tl(base, cp.asarray(d)))
    Y = np.stack([cp.asnumpy(tw.record(F, ctx, cols, xpert=cp.asarray(k * h * d), replay=base)["yout"]) for k in K])
    for o in ("qr", "nr", "rain_precip", "qc", "t", "qv", "qs", "qg", "qi"):
        y = Y[:, OS[o], :]                                    # (21, levels, n)
        A = np.vstack([np.ones_like(K), K]).T.astype(float)
        flat = y.reshape(len(K), -1)
        ok = np.isfinite(flat).all(axis=0)
        coef, *_ = np.linalg.lstsq(A, flat[:, ok], rcond=None)
        res = flat[:, ok] - A @ coef
        rough = float(np.sqrt((res ** 2).mean(axis=0).sum()))       # per-sample residual norm over columns/levels
        sig = float(np.linalg.norm(yt[OS[o]].reshape(-1)[ok]))
        if sig == 0:
            continue
        R.setdefault(f, {})[o] = {"roughness": rough, "tl_norm": sig,
                                  "predicted_fd_error": {f"{e:g}": rough / (e * sig) for e in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7)}}
json.dump(R, open(out, "w"), indent=1)
for f, outs in R.items():
    print(f, " ".join("%s:%s" % (o, ",".join("%.0e" % v for v in r["predicted_fd_error"].values())) for o, r in outs.items()))
