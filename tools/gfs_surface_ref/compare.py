"""Compare GPU stage dumps with the Fortran reference, field by field and stage by stage.

usage: compare.py REF_PREFIX GPU_PREFIX META.npz NSTAGES [--fields a,b] [--worst K]
Prints, for each stage, every field that differs: max abs, max rel (|d|/max(|ref|,tiny)),
count of differing columns, and ULP distance (binary64) of the worst; columns are classed.
"""
import sys, argparse
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("ref"); ap.add_argument("gpu"); ap.add_argument("meta"); ap.add_argument("nst", type=int)
ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()
meta = np.load(a.meta)
names = [str(x) for x in meta["names"]]
klass = meta["klass"]
def load(p):
    h = np.fromfile(p, dtype=np.int64, count=2)
    return np.fromfile(p, dtype=np.float64, offset=16).reshape(int(h[1]), int(h[0]))
def ulps(x, y):
    xi = x.view(np.int64); yi = y.view(np.int64)
    xi = np.where(xi < 0, np.int64(-2**63) - xi, xi); yi = np.where(yi < 0, np.int64(-2**63) - yi, yi)
    return np.abs(xi - yi)
worst_all = {}
for k in range(a.nst):
    R = load(f"{a.ref}.{k:02d}.bin"); G = load(f"{a.gpu}.{k:02d}.bin")
    lines = []
    for f, name in enumerate(names):
        r, g = R[f], G[f]
        both_nan = np.isnan(r) & np.isnan(g)
        d = np.where(both_nan, 0.0, np.abs(g - r))
        if not np.any(d > 0) and not np.any(np.isnan(d)):
            continue
        rel = d / np.maximum(np.abs(r), 1e-300)
        i = int(np.nanargmax(rel))
        u = int(ulps(r[i:i+1], g[i:i+1])[0])
        nd = int((d > 0).sum())
        lines.append(f"  {name:14s} n={nd:5d} maxabs={np.nanmax(d):.3e} maxrel={rel[i]:.3e} ulp={u} worst col {i} class {klass[i]} ref={r[i]:.17g} gpu={g[i]:.17g}")
        worst_all[name] = max(worst_all.get(name, 0.0), float(rel[i]))
    if lines and not a.quiet:
        print(f"stage {k:02d}: {len(lines)} fields differ")
        print("\n".join(lines))
    elif not a.quiet:
        print(f"stage {k:02d}: identical")
print("SUMMARY max rel over all stages:", "none" if not worst_all else
      ", ".join(f"{k}={v:.2e}" for k, v in sorted(worst_all.items(), key=lambda kv: -kv[1])[:20]))
