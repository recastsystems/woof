#!/usr/bin/env python3
"""cmp_steps.py IN.nc GPUPREFIX REFPREFIX steps: per step, per field max |diff|, max relative diff, words differing."""
import sys, json
import numpy as np, netCDF4 as nc
inp, gp, rp, steps = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")]
I = nc.Dataset(inp)
dry = np.array(I["flag_nonzero_land_surface_fraction"][:]).astype(bool)
cls = np.array(I["column_class"][:])
summary = {}
for s in steps:
    G, R = nc.Dataset(f"{gp}.{s}.nc"), nc.Dataset(f"{rp}{s}.nc")
    worst = []
    tot_words = tot_diff = 0
    for k in G.variables:
        if k not in R.variables:
            continue
        g = np.array(G[k][:], np.float64); r = np.array(R[k][:], np.float64)
        if g.shape != r.shape:
            continue
        m = np.broadcast_to(dry, g.shape)
        d = np.abs(g - r)[m]; sc = np.abs(r)[m]
        nd = int((g[m] != r[m]).sum()); tot_words += int(m.sum()); tot_diff += nd
        rel = float(np.max(d / np.maximum(sc, 1e-30))) if d.size else 0.0
        worst.append((rel, k, float(d.max()) if d.size else 0.0, nd))
    worst.sort(reverse=True)
    summary[s] = {"words": tot_words, "words_differing": tot_diff, "worst": worst[:6]}
    print(f"step {s}: {tot_diff}/{tot_words} words differ; worst rel:")
    for w in worst[:6]:
        print(f"   {w[1]:70s} rel {w[0]:.3e} abs {w[2]:.3e} words {w[3]}")
json.dump(summary, open(f"{gp}.compare.json", "w"), indent=1)
