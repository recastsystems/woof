# SPDX-License-Identifier: Apache-2.0
"""House gates of the twin of GFS v17's TEMPO radii for radiation (TempoGfsTwin.record_radii) on real columns,
binary64, strict numerics: G1 against TempoRuntime.gfs_radii (out64), G2 per column with the default sweeps, G3
(woof.ad.gates.taylor_test on the branch-held forward) per (input, radius) pair, G4 zero / repeat.

  GPUWM_WRF_EXACT=1 radii_gate.py COLS.npz TABLES OUT.json [--tile 560]
"""
import json
import math
import sys

import numpy as np

cols_path, tables, out_path = sys.argv[1:4]
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
TILE = int(arg("--tile", "560"))
sys.path.insert(0, arg("--eng", "."))
import cupy as cp
from woof.ad import gates as G
from woof.core import tempo_runtime as tr
from woof.ad.tempo_gfs.runtime import TempoGfsTwin, IN_FIELDS

SIZES = list(G.DEFAULT_SIZES)
INPUTS = ("t", "p", "qv", "qc", "qi", "qs", "ni")
RADII = ("cloud", "ice", "snow")
D = np.load(cols_path)
cats = D["category"]
ncol, nz = D["t"].shape
X0 = {k: np.ascontiguousarray(D[k]) for k in IN_FIELDS}
rt = tr.TempoRuntime(table_dir=tables, hailaware=False, nz_max=nz, version="v3.2.5", host_constants="gfs")
tw = TempoGfsTwin(rt, nz)
rng = np.random.default_rng(31)
# the land mask: every other column land, so both droplet numbers are exercised (the pool carries no mask)
land = cp.asarray((np.arange(ncol) % 2 == 0).astype(np.float32))
F = {k: cp.asarray(np.ascontiguousarray(X0[k].T)) for k in IN_FIELDS}
NIN = len(IN_FIELDS) * nz
R = {"columns": int(ncol), "levels": int(nz), "manifest_radii_sha256": tw.manifest.get("radii_kernel_sha256")}

# G1
out64 = cp.zeros((3, nz, 1, ncol), dtype=cp.float64)
dev = {k: cp.asarray(np.ascontiguousarray(X0[k].T.reshape(nz, 1, -1))) for k in IN_FIELDS}
for k in ("nc", "nwfa", "nifa", "ng", "qb"):
    dev[k] = cp.zeros_like(dev["t"])
rt.gfs_radii(dev, land.reshape(1, -1), out64=out64)
ref = cp.asnumpy(out64).reshape(3 * nz, ncol)
tiles = [(c0, min(ncol, c0 + TILE)) for c0 in range(0, ncol, TILE)]
diff = 0; words = 0
for c0, c1 in tiles:
    rec = tw.record_radii(F, land, np.arange(c0, c1))
    y = cp.asnumpy(rec["yout"])
    words += y.size
    diff += int((y.view(np.int64) != ref[:, c0:c1].view(np.int64)).sum())
R["G1"] = {"words": words, "words_differing": diff, "holds": diff == 0}
print("G1", R["G1"], flush=True)


def direction(f, c0, c1):
    d = np.zeros((NIN, c1 - c0))
    j = IN_FIELDS.index(f)
    scale = 1.0 if f == "t" else np.abs(X0[f][c0:c1].T)
    d[j * nz:(j + 1) * nz] = rng.standard_normal((nz, c1 - c0)) * scale
    return d


# G2 / G4
g2 = {"worst_plain": 0.0, "over": 0}; g4 = {"tl0": 0, "ad0": 0, "repeat": 0}
A = B = 0.0
for c0, c1 in tiles:
    rec = tw.record_radii(F, land, np.arange(c0, c1))
    n = c1 - c0
    x = sum(direction(f, c0, c1) for f in INPUTS)
    w = rng.standard_normal((3 * nz, n))
    tl = cp.asnumpy(tw.tl(rec, cp.asarray(x))); ad = cp.asnumpy(tw.adj(rec, cp.asarray(w)))
    ad2 = cp.asnumpy(tw.adj(rec, cp.asarray(w)))
    g4["repeat"] += int((ad.view(np.uint8) != ad2.view(np.uint8)).sum())
    g4["tl0"] += int(np.count_nonzero(cp.asnumpy(tw.tl(rec, cp.zeros((NIN, n))))))
    g4["ad0"] += int(np.count_nonzero(cp.asnumpy(tw.adj(rec, cp.zeros((3 * nz, n))))))
    for c in range(n):
        a_ = math.fsum((tl[:, c] * w[:, c]).tolist()); b_ = math.fsum((x[:, c] * ad[:, c]).tolist())
        if a_ == 0.0 and b_ == 0.0:
            continue
        rel = abs(a_ - b_) / max(abs(a_), abs(b_))
        g2["worst_plain"] = max(g2["worst_plain"], rel); g2["over"] += int(rel > 1e-12)
    A += math.fsum((tl * w).ravel().tolist()); B += math.fsum((x * ad).ravel().tolist())
R["G2"] = {**g2, "whole_set": G.dot_test(A, B, "float64")}
R["G4"] = {**g4, "holds": not any(g4.values())}
print("G2", R["G2"], "\nG4", R["G4"], flush=True)

# G3
pairs = []
for f in INPUTS:
    acc = {r: {"tt": 0.0, "j0": 0.0, "jp": np.zeros(len(SIZES)), "jm": np.zeros(len(SIZES)), "terms": 0.0}
           for r in RADII}
    for c0, c1 in tiles:
        d = direction(f, c0, c1)
        base = tw.record_radii(F, land, np.arange(c0, c1), log_branches=True)
        tl = cp.asnumpy(tw.tl(base, cp.asarray(d))); y0 = cp.asnumpy(base["yout"])
        for m, r in enumerate(RADII):
            t_ = tl[m * nz:(m + 1) * nz]
            acc[r]["tt"] += float(np.sum(t_ * t_)); acc[r]["j0"] += float(np.sum(t_ * y0[m * nz:(m + 1) * nz]))
            acc[r]["terms"] += float(np.sum((t_ * y0[m * nz:(m + 1) * nz]) ** 2))
        for i, h in enumerate(SIZES):
            for s in (1, -1):
                rh = tw.record_radii(F, land, np.arange(c0, c1), xpert=cp.asarray(s * h * d), replay=base,
                                     log_branches=True, keep=False)
                yh = cp.asnumpy(rh["yout"])
                for m, r in enumerate(RADII):
                    v = float(np.sum(tl[m * nz:(m + 1) * nz] * yh[m * nz:(m + 1) * nz]))
                    (acc[r]["jp"] if s == 1 else acc[r]["jm"])[i] += v
        del base
    for r in RADII:
        a = acc[r]
        if a["tt"] == 0.0:
            pairs.append({"input": f, "output": r, "g3": "zero tangent"}); continue
        tt = a["tt"]
        res = G.taylor_test(a["j0"] / tt, list(a["jp"] / tt), list(a["jm"] / tt), SIZES, 1.0,
                            floor=8 * np.finfo(np.float64).eps * math.sqrt(a["terms"]) / tt)
        errs = [abs(x - 1.0) if math.isfinite(x) else math.inf for x in res.ratios]
        ib = int(np.argmin(errs))
        pairs.append({"input": f, "output": r, "g3": res.outcome, "reason": res.reason, "window": res.window,
                      "best_err": errs[ib], "best_h": SIZES[ib], "ratios": res.ratios})
        print(f"{f}->{r}: {res.outcome} best |r-1| {errs[ib]:.2e} at {SIZES[ib]:g} window {res.window}", flush=True)
R["G3"] = pairs
json.dump(R, open(out_path, "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
print("wrote", out_path)
