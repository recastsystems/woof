#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""G3 (Taylor) and G4 (repeatable, zero in zero out) of gfs_v17 slot twins on a real column pool, binary64.

    python tools/ad_gfs_v17/slot_taylor.py POOL.nc OUT.json [slot,slot,...]

The pool is a reference pool of the GFS v17 harness (as woof.ad.gfs_v17.columns.run_columns reads it); the bound
forward is chained over it as a step runs, and at each named slot (both passes of the surface loop):

* G3, woof.ad.gates.taylor_test: one direction v over every active input of the slot, J = <w, y> over every output
  (w random, scaled by each output's size; GFS HUGE filler words weighted 0), J(x +- e v) of the bound forward at the
  15 default sizes 1e-1 .. 1e-8, against <w, TL v> and <AD w, v>; the remainder's slope must reach 1.8 over two
  decades above the noise floor ("taylor"), or a slot linear along v shows a remainder at rounding at every size
  ("linear", named apart).  A column whose forward is not differentiable at x along v (a max or
  min at a tie, a threshold met exactly: one-sided slopes that differ, or a jump; woof.ad.gfs_v17.check._on_switch
  at two consecutive sizes <= 1e-4) is left out of J and counted by class: there the remainder can only fall as e,
  whatever the tangent.  The tangent at such points is judged input by input by the door's own gates
  (woof.ad.gfs_v17.check.slot_gates: equal to one side's slope).  A column whose remainder is first order for any
  other reason stays in J and fails the test.  The direction keeps the forward in its domain as the whole-step gate
  does (woof.ad.gfs_v17.check.step_gates): an exact zero is not pushed negative, a fraction stays inside [0, 1],
  flags and masks are not moved; the words so held are counted.
* G4: the tangent and the adjoint twice give the same bytes; a zero direction gives an exactly zero tangent and a
  zero weight an exactly zero adjoint.
"""
from __future__ import annotations

import json
import sys
import time


def _direction(cp, rng, name, x):
    from woof.ad.gfs_v17.check import _MONOTONIC_COORD_FIELDS, _SENTINEL_ABS
    xf = cp.asarray(x, dtype=cp.float64)
    valid = cp.isfinite(xf) & (cp.abs(xf) < _SENTINEL_ABS) & (xf != 0.0)
    if "area_type" in name or name.startswith("flag_") or name.endswith("_mask"):
        return cp.zeros_like(xf), int(xf.size)
    mag = cp.where(valid, cp.abs(xf), 0.0)
    if "fraction" in name or "albedo" in name or "emissivity" in name or "cosine_of_" in name:
        margin = cp.minimum(cp.maximum(xf, 0.0), cp.maximum(1.0 - xf, 0.0))
        mag = cp.where(valid & (xf > 0.0) & (xf < 1.0), cp.minimum(mag, 0.5 * margin), 0.0)
    fac = 1.0e-2 if name in _MONOTONIC_COORD_FIELDS else 0.1
    draw = cp.clip(rng.standard_normal(x.shape), -2.5, 2.5)
    return draw * mag * fac, int(cp.sum(mag == 0.0))


def slot_taylor(binding, twin, pre, ctx, iteration, seed, classes=None):
    import cupy as cp
    import numpy as np
    from woof.ad import gates as G
    from woof.ad.gfs_v17.check import _SENTINEL_ABS, deep_copy
    from woof.ad.gfs_v17.pool import DerivPool, dot, pool_shapes, record_slot
    from woof.core import gfs_v17_bind as B
    from woof.core.gfs_state import GfsState

    def run(pool):
        ctx.iteration = iteration
        binding(GfsState(fields=pool), ctx)
        cp.cuda.Device().synchronize()
        return pool

    post = deep_copy(pre)
    ctx.iteration = iteration
    snap = record_slot(binding, twin, GfsState(fields=post), ctx)
    cp.cuda.Device().synchronize()
    shapes = pool_shapes(pre)
    lay = pool_shapes(post)
    own = shapes.pop("__own__") | lay.pop("__own__")
    shapes.update(lay)
    shapes["__own__"] = own
    inputs = [n for n in twin.inputs_for(snap) if B.get(pre, n) is not None]
    outputs = [n for n in twin.outputs_for(snap) if B.get(post, n) is not None]
    out = {"slot": twin.slot, "iteration": iteration, "inputs": len(inputs), "outputs": len(outputs)}
    if not inputs or not outputs:
        out["note"] = "no active input or output"
        return out
    rng = cp.random.default_rng(seed)
    v = DerivPool(shapes)
    held = {}
    for n in inputs:
        d, k = _direction(cp, rng, n, B.get(pre, n))
        v(n)[...] = d
        if k:
            held[n] = k
    w = DerivPool(shapes)
    wy = []
    for o in outputs:
        y = B.get(post, o).astype(cp.float64)
        ok = cp.isfinite(y) & (cp.abs(y) < _SENTINEL_ABS)
        sc = float(cp.sqrt(cp.sum(cp.where(ok, y * y, 0.0)) / max(int(cp.sum(ok)), 1))) or 1.0
        w(o)[...] = cp.where(ok, rng.standard_normal(y.shape) / sc, 0.0)
        wy.append(cp.where(ok, w(o) * y, 0.0).ravel())
    v0, w0 = v.copy(), w.copy()

    def Jc(pool):
        """J by column (every array of the pool has the column last)."""
        acc = None
        for o in outputs:
            y = B.get(pool, o).astype(cp.float64)
            t = (w0(o) * cp.where(cp.isfinite(y), y, 0.0))
            t = t.reshape(-1, t.shape[-1]).sum(axis=0)
            acc = t if acc is None else acc + t
        return acc

    def Jabs(pool):
        acc = None
        for o in outputs:
            y = B.get(pool, o).astype(cp.float64)
            t = cp.abs(w0(o) * cp.where(cp.isfinite(y), y, 0.0))
            t = t.reshape(-1, t.shape[-1]).sum(axis=0)
            acc = t if acc is None else acc + t
        return acc

    tv = v0.copy()
    twin.tl(snap, tv)
    tv2 = v0.copy()
    twin.tl(snap, tv2)
    aw = w0.copy()
    twin.ad(snap, aw)
    aw2 = w0.copy()
    twin.ad(snap, aw2)
    dc = None
    for o in outputs:
        t = (w0(o) * tv(o))
        t = t.reshape(-1, t.shape[-1]).sum(axis=0)
        dc = t if dc is None else dc + t
    d_ad_all = dot(v0, aw, names=sorted(set(v0) & set(aw)))
    j0c, a0 = Jc(post), Jabs(post)
    sizes = list(G.DEFAULT_SIZES)
    jpc, jmc = [], []
    for e in sizes:
        xp, xm = deep_copy(pre), deep_copy(pre)
        for base, dv in v0.items():
            xp[base][...] += e * dv
            xm[base][...] -= e * dv
        jpc.append(Jc(run(xp)))
        jmc.append(Jc(run(xm)))
    # columns on a switch at x along v, explained as check._explained explains a point
    from woof.ad.gfs_v17.check import EPS, _on_switch
    rd = cp.maximum(64 * EPS * a0, 1e-300)
    sw = cp.zeros(j0c.shape, dtype=bool)
    prev = None
    for k, e in enumerate(sizes[:-1]):
        if e > 1e-4:
            continue
        e2 = sizes[k + 1]
        now = _on_switch(e, jpc[k] - j0c, j0c - jmc[k], e2, jpc[k + 1] - j0c, j0c - jmc[k + 1], rd)
        if prev is not None:
            sw |= now & prev
        prev = now
    keep = ~sw
    # the columns whose own remainder falls only as e at the smallest sizes (first order) and is above rounding:
    # named in the receipt with the outputs that carry it, so a failure points at its columns
    ks = [k for k, e in enumerate(sizes) if e <= 1e-6]
    if len(ks) >= 2:
        ka, kb = ks[0], ks[-1]
        ra = cp.abs(jpc[ka] - j0c - sizes[ka] * dc)
        rb = cp.abs(jpc[kb] - j0c - sizes[kb] * dc)
        lvl = 64 * EPS * a0
        fo = keep & (rb > 8 * lvl) & (ra < 4 * rb * (sizes[ka] / sizes[kb]) ** 1.5)
        idx = cp.asnumpy(cp.argsort(-cp.where(fo, rb, 0.0))[:8])
        cols = []
        for c in idx:
            c = int(c)
            if not bool(fo[c]):
                continue
            by_out = {}
            cols.append({"col": c, "class": None if classes is None else int(np.asarray(classes)[c]),
                         "rem_small": float(rb[c]), "rem_ratio": float(ra[c] / max(float(rb[c]), 1e-300)),
                         "tl": float(dc[c]), "rd": float(rd[c]),
                         "d_plus": [float(jpc[k][c] - j0c[c]) for k in range(len(sizes))],
                         "d_minus": [float(j0c[c] - jmc[k][c]) for k in range(len(sizes))]})
        out["first_order_columns"] = {"count": int(cp.sum(fo)), "worst": cols}
    out["switch_columns_left_out"] = int(cp.sum(sw))
    if classes is not None and bool(cp.any(sw)):
        cl = np.asarray(classes)[cp.asnumpy(sw)]
        out["switch_columns_by_class"] = {str(a): int(b) for a, b in zip(*np.unique(cl, return_counts=True))}
    j0 = float(cp.sum(j0c[keep]))
    jp = [float(cp.sum(a[keep])) for a in jpc]
    jm = [float(cp.sum(a[keep])) for a in jmc]
    d_tl = float(cp.sum(dc[keep]))
    # the adjoint's directional derivative over the same columns: <AD w, v> column by column
    adc = None
    for base in sorted(set(v0) & set(aw)):
        t = (v0[base] * aw[base])
        t = t.reshape(-1, t.shape[-1]).sum(axis=0)
        adc = t if adc is None else adc + t
    d_ad = float(cp.sum(adc[keep])) if adc is not None else 0.0
    floor = G.noise_floor(cp.concatenate(wy), np.float64)
    tr = G.taylor_test(j0, jp, jm, sizes, d_tl, floor=floor)
    out["G3_tl"] = tr.as_dict()
    out["G3_ad"] = G.taylor_test(j0, jp, jm, sizes, d_ad, floor=floor).as_dict()["outcome"]
    # a slot that is linear along v (copies, sums, weights: the remainder is rounding even at the largest size) has no
    # remainder to show a slope; it is named so, never counted as a Taylor pass
    lin = (d_tl != 0.0 and max(tr.remainders) <= 1e-10 * abs(d_tl) * sizes[0])
    out["linear_along_direction"] = bool(lin)
    if lin:
        out["G3_tl"]["outcome"] = "linear"
        out["G3_ad"] = "linear" if out["G3_ad"] in ("first-order", "taylor") else out["G3_ad"]
    out["dot_all_columns_rel"] = abs(float(cp.sum(dc)) - d_ad_all) / max(abs(float(cp.sum(dc))), abs(d_ad_all), 1e-300)
    out["tl_vs_ad_derivative_rel"] = abs(d_tl - d_ad) / max(abs(d_tl), abs(d_ad), 1e-300)
    out["held_input_words"] = held
    # G4
    rep_tl = all(G.repeatable(tv[k], tv2[k])["holds"] for k in tv)
    rep_ad = all(G.repeatable(aw[k], aw2[k])["holds"] for k in aw)
    z = DerivPool(shapes)
    for n in inputs:
        z(n)
    twin.tl(snap, z)
    za = DerivPool(shapes)
    for o in outputs:
        za(o)
    twin.ad(snap, za)
    out["G4"] = {"tl_repeatable": rep_tl, "ad_repeatable": rep_ad,
                 "zero_in_zero_out_tl": G.zero_in_zero_out(*[z[k] for k in z])["holds"],
                 "zero_in_zero_out_ad": G.zero_in_zero_out(*[za[k] for k in za])["holds"]}
    return out


def main(argv):
    import cupy as cp
    from woof.ad.gfs_v17 import columns as C
    from woof.ad.gfs_v17 import step as S
    from woof.ad.gfs_v17.check import deep_copy
    from woof.core import gfs_group as G
    from woof.core import gfs_v17_bind as B
    from woof.core.gfs_state import GfsState

    pool = C.load_pool(argv[1])
    classes = cp.asnumpy(pool["column_class"]) if "column_class" in pool else None
    only = tuple(argv[3].split(",")) if len(argv) > 3 else ()
    t = pool["physics_timestep_initial_air_temperature"]
    nlev, ncol = int(t.shape[0]), int(t.shape[1])
    bind = B.GfsV17Bindings(ncol, nlev, numerics="strict").bindings()
    ctx = G.StepContext(dt=float(pool["timestep_for_physics"]), kdt=int(pool.get("index_of_timestep", 1)),
                        extra={"dtf": float(pool["timestep_for_dynamics"])})
    twins = S.registered_twins(check_pins=True)
    state = GfsState(fields=pool)
    rep = {"pool": argv[1], "columns": ncol, "levels": nlev, "precision": "binary64 strict",
           "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "slots": []}
    seed = 100
    for scheme, it in G.physics_schedule():
        if scheme in twins and (not only or scheme in only):
            seed += 1
            r = slot_taylor(bind[scheme], twins[scheme](), deep_copy(pool), ctx, it, seed, classes=classes)
            rep["slots"].append(r)
            g3 = r.get("G3_tl", {})
            print(f"{scheme} it{it}: G3 {g3.get('outcome')} (ad {r.get('G3_ad')}) slopes "
                  f"{[None if s is None else round(s, 2) for s in g3.get('slopes', [])]} G4 {r.get('G4')} "
                  f"tl/ad {r.get('tl_vs_ad_derivative_rel', float('nan')):.1e} switch cols {r.get('switch_columns_left_out')} "
                  f"{r.get('switch_columns_by_class', '')} {r.get('note', '')}", flush=True)
        ctx.iteration = it
        bind[scheme](state, ctx)
        cp.cuda.Device().synchronize()
    with open(argv[2], "w") as fh:
        json.dump(rep, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    bad = [f"{r['slot']} it{r['iteration']}" for r in rep["slots"] if "G3_tl" in r and
           (r["G3_tl"]["outcome"] not in ("taylor", "linear") or r["G3_ad"] != r["G3_tl"]["outcome"]
            or not all(r["G4"].values()))]
    print("G3/G4", "PASS" if not bad else "FAIL " + ", ".join(bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
