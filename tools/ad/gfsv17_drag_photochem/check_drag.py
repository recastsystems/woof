#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prove the GFS v17 drag twin on real columns (binary64): tangent against centred finite differences of the
engine's forward, per input and per output; the dot test; the twin's own primal against the forward; cost.

    python tools/ad/gfsv17_drag_photochem/check_drag.py --deck DECK.npz --out receipt.json [--h 1e-5] [--seed 0]

DECK is the drag port's 60 km column deck (x1.163842 L55, 4,001 columns with category masks:
sea, land, land ice, sea ice, tropics, polar night, deep convection, high terrain, blocking).
A column is "on a switch" for an input when the forward's finite difference at h and at h/10 disagree by more
than 1e-5 of the output's scale there (a branch of the trajectory flips inside +-h): the tangent holds the
trajectory's branch (adjoint guide, exact-against-held.md), so those columns are reported separately.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np


#: a column is on a switch for an input when its finite difference at h and h/10 differ by more than this share of
#: the column's own scale (floored at SCALE_FLOOR of the output's largest value, so a column where an output is
#: rounding-sized is not called a switch for its rounding)
SWITCH_TOL = 1e-5
SCALE_FLOOR = 1e-6


def main(argv=None):
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _fdcheck
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--h", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=512)
    a = ap.parse_args(argv)
    import cupy as cp
    from woof.core import ugwpv1_gsldrag as m
    from woof.ad.gfsv17_drag_photochem.drag import ACTIVE, ACTIVE_MASS, ACTIVE_IFACE, OUTPUTS, OUT_MASS, GfsV17DragTwin

    z = dict(np.load(a.deck, allow_pickle=True))
    nc = z["u"].shape[1]
    dtp = float(z.get("dtp", 150.0))
    s = m.GfsV17DragSettings.for_mesh(float(np.sqrt(np.mean(z["area"]))))
    drag = m.GfsV17Drag(z["zu"], s, precision="double", threads=nc)
    twin = GfsV17DragTwin(drag, chunk=a.chunk)
    cols = {k: cp.asarray(z[k]) for k in m.MASS_FIELDS + m.INTERFACE_FIELDS + m.SURFACE_FIELDS + ("kpbl", "vtype")}
    stat = {k: cp.asarray(z[k]) for k in m.STATIC_FIELDS + m.STATIC_PLANES}
    cats = {str(n): np.asarray(z["category_masks"][i], bool) for i, n in enumerate(z["category_names"])}

    def fwd(c):
        o = drag.run(c, stat, dtp=dtp)
        return {k: o[k] for k in OUTPUTS}

    # natural scale of each input: the analysis-increment sizes for u, v, T, q; 1e-3 relative for the rest
    rng = np.random.default_rng(a.seed)
    def direction(name):
        x = z[name]
        if name in ("u", "v"):
            sc = np.ones_like(x)
        elif name == "t":
            sc = np.ones_like(x)
        elif name == "q":
            sc = np.maximum(1e-3 * np.ones_like(x), 0.0) * 1.0
        else:
            sc = 1e-3 * np.abs(x) + (1e-7 if name == "rain" else 1e-12)
        dx = rng.standard_normal(x.shape) * sc
        if name in ACTIVE_IFACE:
            dx[0] = 0.0 if name == "phii" else dx[0]          # GFS's phii(1) = 0: the surface stays at zero
        if name == "q":
            dx = np.where(x + 10 * a.h * np.abs(dx) > 0, dx, 0.0)
        return cp.asarray(dx)

    base = fwd(cols)
    ev = [cp.cuda.Event() for _ in range(6)]
    # twin primal == forward
    ev[0].record(); val, _ = twin.tl(cols, stat, dtp, {}); ev[1].record(); ev[1].synchronize()
    t_tl = cp.cuda.get_elapsed_time(ev[0], ev[1])
    prim = {k: float(cp.max(cp.abs(val[k] - base[k])) / max(float(cp.max(cp.abs(base[k]))), 1e-300)) for k in OUTPUTS}
    ev[2].record(); fwd(cols); ev[3].record(); ev[3].synchronize()
    t_fwd = cp.cuda.get_elapsed_time(ev[2], ev[3])

    rec = {"columns": int(nc), "levels": int(drag.levels), "dtp": dtp, "h": a.h, "primal_vs_forward_max_rel": prim,
           "tl_vs_fd": {}, "switch_columns": {}}
    worst = 0.0
    switch_any = np.zeros(nc, bool)
    for name in ACTIVE:
        dx = direction(name)
        _, tan = twin.tl(cols, stat, dtp, {name: dx})

        per, sw, w_ = _fdcheck.compare(fwd, cols, name, dx, tan, OUTPUTS, nc, y0=base)
        worst = max(worst, w_)
        rec["tl_vs_fd"][name] = per
        rec["switch_columns"][name] = {"count": int(sw.sum()), "share": float(sw.mean()),
                                       "by_category": {c: int((sw & mk).sum()) for c, mk in cats.items()}}
        switch_any |= sw
        print(name, "switch", int(sw.sum()), {k: (None if v.get("ratio") is None else (v["ratio"] - 1, v["worst_column_rel_error"], v["columns_judged"], v["switch_columns"]))
                                              for k, v in per.items()}, flush=True)
    rec["worst_abs_ratio_minus_1_off_switch"] = worst
    rec["switch_any_input"] = {"count": int(switch_any.sum()), "share": float(switch_any.mean()),
                               "by_category": {c: {"on_switch": int((switch_any & mk).sum()), "of": int(mk.sum())}
                                               for c, mk in cats.items()}}

    # dot test: all inputs, all outputs at once
    dx = {n: direction(n) for n in ACTIVE}
    _, tan = twin.tl(cols, stat, dtp, dx)
    w = {k: cp.asarray(rng.standard_normal(tan[k].shape)) for k in OUTPUTS}
    ev[4].record(); g = twin.ad(cols, stat, dtp, w); ev[5].record(); ev[5].synchronize()
    t_ad = cp.cuda.get_elapsed_time(ev[4], ev[5])
    lhs = sum(float(cp.sum(tan[k] * w[k])) for k in OUTPUTS)
    rhs = sum(float(cp.sum(dx[n] * g[n])) for n in ACTIVE)
    # sum-of-squares form: weight the dot by the tangent itself
    g2 = twin.ad(cols, stat, dtp, tan)
    lhs2 = sum(float(cp.sum(tan[k] * tan[k])) for k in OUTPUTS)
    rhs2 = sum(float(cp.sum(dx[n] * g2[n])) for n in ACTIVE)
    rec["dot_test"] = {"tl_w": lhs, "dx_adw": rhs, "rel": abs(lhs - rhs) / max(abs(lhs), abs(rhs)),
                       "sumsq_form": {"tl_tl": lhs2, "dx_ad_tl": rhs2, "rel": abs(lhs2 - rhs2) / max(abs(lhs2), 1e-300)}}
    import time

    def warm(fn, n=3):
        fn(); cp.cuda.Device().synchronize(); t0 = time.perf_counter()
        for _ in range(n):
            fn()
        cp.cuda.Device().synchronize()
        return (time.perf_counter() - t0) / n * 1e3
    t_fwd = warm(lambda: drag.run(cols, stat, dtp=dtp))
    t_tl = warm(lambda: twin.tl(cols, stat, dtp, dx))
    t_ad = warm(lambda: twin.ad(cols, stat, dtp, w))
    free, total = cp.cuda.runtime.memGetInfo()
    rec["cost"] = {"forward_ms": t_fwd, "tl_ms": t_tl, "ad_ms": t_ad, "tl_x_forward": t_tl / t_fwd,
                   "ad_x_forward": t_ad / t_fwd, "tape": twin.stats, "ad_chunk_columns": a.chunk,
                   "pool_used_bytes": int(cp.get_default_memory_pool().used_bytes()),
                   "pool_total_bytes": int(cp.get_default_memory_pool().total_bytes()),
                   "card": cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()}
    print(json.dumps({k: rec[k] for k in ("worst_abs_ratio_minus_1_off_switch", "switch_any_input", "dot_test",
                                          "cost", "primal_vs_forward_max_rel")}, indent=1))
    with open(a.out, "w") as fh:
        json.dump(rec, fh, indent=1)


if __name__ == "__main__":
    main()
