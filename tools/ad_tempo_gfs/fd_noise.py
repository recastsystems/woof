# SPDX-License-Identifier: Apache-2.0
"""Branch-held finite differences of the TEMPO twin against its tangent-linear, with each pair's own floor.

  GPUWM_WRF_EXACT=1 fd_noise.py COLS.npz TABLES OUT.json [--tile 1120]

For every input field and every output: the held FD error ||FD - TL|| / ||TL|| at sizes 1e-3..1e-8, beside the
binary64 rounding floor of that difference, 2.2e-16 * ||y|| / (size * ||TL||) (the forward's own last-bit
roughness divided by the signal the size produces).  A pair whose error tracks the floor at the small sizes
and grows as size^2 at the large ones is limited by binary64, not by the derivative; a pair whose error sits
above the floor at every size points at the derivative.
"""
import json, sys
import numpy as np
sys.path.insert(0, ".")
import cupy as cp
from woof.core import tempo_runtime as tr
from woof.ad.tempo_gfs.runtime import TempoGfsTwin, ctx_for, gfs_v17_config, IN_FIELDS, OUT_FIELDS, OUT_SURFACE

cols_path, tables, out = sys.argv[1:4]
TILE = int(sys.argv[sys.argv.index("--tile") + 1]) if "--tile" in sys.argv else 1120
D = np.load(cols_path); ncol, nz = D["t"].shape
rt = tr.TempoRuntime(table_dir=tables, hailaware=False, nz_max=nz, version="v3.2.5", host_constants="gfs")
tw = TempoGfsTwin(rt, nz); ctx = ctx_for(rt, gfs_v17_config(None), 360.0)
F = {k: cp.asarray(np.ascontiguousarray(D[k].T)) for k in IN_FIELDS}
OUTN = list(OUT_FIELDS) + list(OUT_SURFACE)
OS = {f: slice(m * nz, (m + 1) * nz) for m, f in enumerate(OUT_FIELDS)}
for m, f in enumerate(OUT_SURFACE):
    OS[f] = slice(len(OUT_FIELDS) * nz + m, len(OUT_FIELDS) * nz + m + 1)
SIZES = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
rng = np.random.default_rng(11)
acc = {}
for c0 in range(0, ncol, TILE):
    c1 = min(ncol, c0 + TILE); n = c1 - c0
    base = tw.record(F, ctx, np.arange(c0, c1))
    y0 = cp.asnumpy(base["yout"])
    for j, f in enumerate(IN_FIELDS):
        if f == "w":
            continue
        d = np.zeros((len(IN_FIELDS) * nz, n))
        scale = 1.0 if f == "t" else np.abs(D[f][c0:c1].T)
        d[j * nz:(j + 1) * nz] = rng.standard_normal((nz, n)) * scale
        yt = cp.asnumpy(tw.tl(base, cp.asarray(d)))
        for e in SIZES:
            yp = cp.asnumpy(tw.record(F, ctx, np.arange(c0, c1), xpert=cp.asarray(e * d), replay=base)["yout"])
            ym = cp.asnumpy(tw.record(F, ctx, np.arange(c0, c1), xpert=cp.asarray(-e * d), replay=base)["yout"])
            fd = (yp - ym) / (2 * e)
            for o in OUTN:
                s = OS[o]
                ok = np.isfinite(fd[s]).all(axis=0)
                a, b, y = fd[s][:, ok], yt[s][:, ok], y0[s][:, ok]
                v = acc.setdefault((f, o, e), np.zeros(4))
                v += [float(((a - b) ** 2).sum()), float((b * b).sum()), float((y * y).sum()), float((a * b).sum())]
    del base
R = {}
for (f, o, e), (dd, bb, yy, ab) in acc.items():
    if bb == 0.0:
        continue
    R.setdefault(f, {}).setdefault(o, {})[f"{e:g}"] = {
        "err": (dd / bb) ** 0.5, "ratio_minus_1": ab / bb - 1.0, "floor": 2.2e-16 * (yy ** 0.5) / (e * bb ** 0.5)}
summ = []
for f, outs in R.items():
    for o, by in outs.items():
        best = min(by.items(), key=lambda kv: abs(kv[1]["ratio_minus_1"]))
        resolved = [k for k, v in by.items() if v["floor"] < 1e-7]
        summ.append({"input": f, "output": o, "best_size": best[0], "best_abs_ratio_minus_1": abs(best[1]["ratio_minus_1"]),
                     "floor_at_best": best[1]["floor"], "sizes_with_floor_below_1e-7": resolved,
                     "best_among_resolved": min((abs(by[k]["ratio_minus_1"]) for k in resolved), default=None)})
summ.sort(key=lambda r: -r["best_abs_ratio_minus_1"])
json.dump({"pairs": R, "summary": summ}, open(out, "w"), indent=1)
res = [r for r in summ if r["best_among_resolved"] is not None]
print("pairs", len(summ), "resolved (floor < 1e-7 at some size)", len(res),
      "resolved within 1e-6", sum(1 for r in res if r["best_among_resolved"] <= 1e-6))
for r in summ[:40]:
    print(json.dumps(r))
