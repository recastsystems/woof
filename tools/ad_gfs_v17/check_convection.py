#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 convection twins' gates on a real column pool, binary64 strict, through the step's own slots.

  check_convection.py POOL.nc OUT.json [--seed N]          the gates
  check_convection.py POOL.nc OUT.json --forward-only       the forward alone, woof.ad never imported

The pool is a reference-harness pool (CCPP standard names, (lev, col)); the bound forward is chained from it as a
forecast step runs, and before each convection slot (GFS_suite_interstitial_3, the fused SAMF chain samfdeepcnv ->
GFS_DCNV_generic_post -> samfshalcnv -> GFS_SCNV_generic_post, GFS_suite_interstitial_4, cnvc90) a copy of the
state is taken and judged:

  fd       TL against centred finite differences of the bound forward, every input x every output, sizes 1e-2 .. 1e-7
           (woof.ad.gfs_v17.check.slot_gates: switch columns counted; declared held pairs proven from the forward)
  dot      <TL v, w> against <v, AD w>, whole derivative pool, sum-of-squares form against 1e-12
  taylor   woof.ad.gates.taylor_test per input direction, J = sum <w, y> over the outputs, half-decade sizes
           from 1e-3 to 1e-10, by trigger class; columns on a switch are found from the forward alone (an integer
           output flips, or the centred second difference does not fall at second order) and are excluded and
           counted
  zero     a zero tangent gives exactly zero outputs; a zero adjoint seed gives exactly zero inputs
  repeat   the tangent twice and the adjoint twice give the same bytes
  identity the sha256 of every pool field after each convection slot; compared with a --forward-only run

Columns are classed by what the forward did: 1 deep convection (flag_deep_convection 1 after the chain), 2 shallow
only (2), 0 neither.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

CONV = ("GFS_suite_interstitial_3", "samfdeepcnv", "GFS_suite_interstitial_4", "cnvc90")
INT_OUT = ("flag_deep_convection", "vertical_index_at_cloud_base", "vertical_index_at_cloud_top")
SIZES = tuple(10.0 ** (-k / 2.0) for k in range(6, 21))       # 1e-3 .. 1e-10, half decades (15 sizes, 7 decades)


def _decades(a, b):
    return math.log10(a / b)


def load_pool(path):
    import cupy as cp
    import netCDF4
    out = {}
    with netCDF4.Dataset(path) as d:
        d.set_auto_mask(False)
        for k, v in d.variables.items():
            a = v[...]
            if v.ndim == 0:
                out[k] = np.asarray(a).item()
                continue
            a = np.asarray(a)
            if a.dtype.kind == "f":
                a = a.astype(np.float64)
            elif a.dtype.kind in "iub":
                a = a.astype(np.int32)
            else:
                continue
            out[k] = cp.asarray(np.ascontiguousarray(a))
    for cur, start in (("air_temperature", "physics_timestep_initial_air_temperature"),
                       ("x_wind", "physics_timestep_initial_x_wind"), ("y_wind", "physics_timestep_initial_y_wind"),
                       ("tracer_concentration", "physics_timestep_initial_tracer_concentration")):
        if cur not in out and start in out:
            out[cur] = out[start].copy()
    return out


def copy_pool(pool):
    import cupy as cp
    return {k: (v.copy() if isinstance(v, cp.ndarray) else v) for k, v in pool.items()}


def digest(pool):
    import cupy as cp
    h = hashlib.sha256()
    for k in sorted(pool):
        v = pool[k]
        h.update(k.encode())
        if isinstance(v, cp.ndarray):
            h.update(str(v.dtype).encode())
            h.update(cp.asnumpy(cp.ascontiguousarray(v)).tobytes())
        else:
            h.update(repr(v).encode())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pool")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--forward-only", action="store_true")
    a = ap.parse_args()

    import cupy as cp
    from woof.core import gfs_group as G
    from woof.core import gfs_v17_bind as B
    from woof.core.gfs_state import GfsState

    pool = load_pool(a.pool)
    t = pool["physics_timestep_initial_air_temperature"]
    nlev, ncol = int(t.shape[0]), int(t.shape[1])
    bind = B.GfsV17Bindings(ncol, nlev, numerics="strict").bindings()
    ctx = G.StepContext(dt=float(pool["timestep_for_physics"]), kdt=int(pool.get("index_of_timestep", 1)),
                        extra={"dtf": float(pool["timestep_for_dynamics"])})
    rep = {"pool": os.path.basename(a.pool), "columns": ncol, "levels": nlev,
           "numerics": os.environ.get("GPUWM_NUMERICS"), "precision": "binary64",
           "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "forward_only": a.forward_only,
           "gpuwm_ad_imported": False, "identity": {}, "slots": []}

    def run(slot, p, it):
        ctx.iteration = it
        bind[slot](GfsState(fields=p), ctx)
        cp.cuda.Device().synchronize()
        return p

    classes = None
    state = pool
    for scheme, it in G.physics_schedule():
        if scheme in CONV and not a.forward_only:
            pre = copy_pool(state)
            if scheme == "samfdeepcnv":
                post = run("samfdeepcnv", copy_pool(pre), 0)
                if True:
                    classes = cp.asnumpy(B.get(post, "flag_deep_convection")).astype(np.int32).reshape(-1)
                    rep["trigger_classes"] = {"deep": int(np.sum(classes == 1)), "shallow_only": int(np.sum(classes == 2)),
                                              "neither": int(np.sum(classes == 0))}
            rep["slots"].append(gates(scheme, it, pre, run, classes, a.seed + len(rep["slots"])))
            rep["gpuwm_ad_imported"] = True
            print(json.dumps({k: v for k, v in rep["slots"][-1].items() if k in ("slot", "summary")}), flush=True)
        run(scheme, state, it)
        if scheme in CONV:
            rep["identity"][scheme] = digest(state)
        if scheme == CONV[-1]:
            break
    rep["gpuwm_ad_imported"] = "woof.ad" in sys.modules
    rep["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("IDENTITY", json.dumps(rep["identity"]))


def gates(scheme, it, pre, run, classes, seed):
    import cupy as cp
    from woof.ad import gates as Gt
    from woof.ad.gfs_v17 import check as C
    from woof.ad.gfs_v17 import step as S
    from woof.ad.gfs_v17.pool import DerivPool, pool_shapes, snapshot
    from woof.core import gfs_v17_bind as B

    twin = S.registered_twins(check_pins=True)[scheme]()

    class _Bind:                       # slot_gates calls binding(state, ctx)
        def __call__(self, st, ctx):
            run(scheme, st.fields, it)

    class _Ctx:
        iteration = it

    t0 = time.time()
    r = C.slot_gates(_Bind(), twin, C.deep_copy(pre), _Ctx(), seed=seed, classes=classes, iteration=it)
    r["iteration"] = it
    r["fd_dot_wall_s"] = time.time() - t0

    post = run(scheme, C.deep_copy(pre), it)
    shapes = pool_shapes(pre)
    lay = pool_shapes(post)
    own = shapes.pop("__own__") | lay.pop("__own__")
    shapes.update(lay)
    shapes["__own__"] = own
    snap = snapshot(pre, twin.reads)
    inputs, outputs = r["inputs"], r["outputs"]
    rng = cp.random.default_rng(seed + 1000)
    held = set(getattr(twin, "held_inputs", ()) or ())

    # zero in, zero out; repeatability
    if inputs and outputs:
        d = DerivPool(shapes)
        twin.tl(snap, d)
        nz_tl = sum(int(cp.count_nonzero(d(o))) for o in outputs)
        a0 = DerivPool(shapes)
        twin.ad(snap, a0)
        nz_ad = sum(int(cp.count_nonzero(a0(n))) for n in inputs)
        r["zero_in_zero_out"] = {"tl_nonzero_words": nz_tl, "ad_nonzero_words": nz_ad, "holds": nz_tl == 0 and nz_ad == 0}
        v = DerivPool(shapes)
        for n in inputs:
            v(n)[...] = rng.standard_normal(B.get(pre, n).shape) * C._dir(B.get(pre, n))
        w = DerivPool(shapes)
        for o in outputs:
            w(o)[...] = rng.standard_normal(w(o).shape)
        outs = []
        for _ in range(2):
            vv = v.copy()
            twin.tl(snap, vv)
            ww = w.copy()
            twin.ad(snap, ww)
            outs.append(([cp.asnumpy(vv(o)) for o in outputs], [cp.asnumpy(ww(n)) for n in inputs]))
        diff_tl = sum(int(np.count_nonzero(x.view(np.uint8) != y.view(np.uint8))) for x, y in zip(outs[0][0], outs[1][0]))
        diff_ad = sum(int(np.count_nonzero(x.view(np.uint8) != y.view(np.uint8))) for x, y in zip(outs[0][1], outs[1][1]))
        r["repeat"] = {"tl_bytes_differing": diff_tl, "ad_bytes_differing": diff_ad, "holds": diff_tl == 0 and diff_ad == 0}

    # Taylor remainder per input direction (woof.ad.gates.taylor_test).  Columns on a switch are found from the
    # FORWARD alone, never from the tangent (a wrong tangent in a smooth column stays in J and fails):
    #   flip   an integer output of the forward (trigger, cloud base, cloud top) differs from x at x +- h v
    #   rough  the forward's centred second difference |y(x+hv) + y(x-hv) - 2 y(x)|, resolved at 100x its rounding,
    #          does not fall by 5x to 20x between neighbouring half-decade sizes (smooth falls by 10x: h^2; a kink
    #          by 3x; a jump not at all or all at once)
    # For each class of columns the ladder starts at the largest size whose switch columns (at that size and every
    # smaller one) are at most a quarter of the class, keeping at least 8 sizes over 4 decades; the switch columns
    # are excluded from J and counted.
    tay = []
    eps = float(np.finfo(np.float64).eps)
    ncol = int(B.get(pre, "physics_timestep_initial_air_temperature").shape[-1])
    for name in inputs:
        x = B.get(pre, name)
        v = rng.standard_normal(x.shape) * C._dir(x)
        ws = {o: rng.standard_normal(B.get(post, o).shape) for o in outputs}
        y0 = {o: B.get(post, o).astype(cp.float64) for o in outputs}
        base_int = {k: B.get(post, k).copy() for k in INT_OUT if B.get(post, k) is not None}
        runs, flip = [], []
        for h in SIZES:
            pair = []
            f = cp.zeros(ncol, dtype=bool)
            for sgn in (1.0, -1.0):
                xp = C.deep_copy(pre)
                B.get(xp, name)[...] += sgn * h * v
                run(scheme, xp, it)
                pair.append({o: B.get(xp, o).astype(cp.float64) for o in outputs})
                for k, b in base_int.items():
                    f |= C._cols(B.get(xp, k) != b).any(axis=0)
                del xp
            flip.append(f)
            runs.append(pair)
        n = len(SIZES)
        sw = []          # per size i: {output: points on a switch} (the column flipped, or rough between i and i+1)
        for i in range(n):
            s = {}
            for o in outputs:
                m = cp.broadcast_to(flip[i], C._cols(y0[o]).shape).copy()
                if i + 1 < n:
                    a = cp.abs(runs[i][0][o] + runs[i][1][o] - 2.0 * y0[o])
                    b = cp.abs(runs[i + 1][0][o] + runs[i + 1][1][o] - 2.0 * y0[o])
                    na = 64.0 * eps * (cp.abs(runs[i][0][o]) + cp.abs(runs[i][1][o]) + 2.0 * cp.abs(y0[o]))
                    judged = a > 100.0 * na
                    m |= C._cols(judged & ((b > a / 5.0) | (b < a / 20.0)))
                s[o] = m
            sw.append(s)
        tail = [None] * n                       # points on a switch at size i and every smaller size
        acc = {o: cp.zeros(C._cols(y0[o]).shape, dtype=bool) for o in outputs}
        for i in range(n - 1, -1, -1):
            acc = {o: acc[o] | sw[i][o] for o in outputs}
            tail[i] = acc
        d = DerivPool(shapes)
        d(name)[...] = v
        twin.tl(snap, d)

        def cols_of(pts, grp):
            c_ = cp.zeros(ncol, dtype=bool)
            for o in outputs:
                c_ |= pts[o].any(axis=0)
            return int(cp.sum(c_ & grp))

        ent = {"input": name, "by_class": {},
               "switch_columns_by_size": [cols_of(s, cp.ones(ncol, dtype=bool)) for s in sw]}
        groups = {"all": cp.ones(ncol, dtype=bool)}
        if classes is not None:
            cl = cp.asarray(classes)
            for k, lab in ((1, "deep"), (2, "shallow_only"), (0, "neither")):
                groups[lab] = cl == k
        for lab, grp in groups.items():
            ng = int(cp.sum(grp))
            npts = sum(int(cp.sum(cp.broadcast_to(grp, C._cols(y0[o]).shape))) for o in outputs)
            i0 = n - 9                          # the smallest ladder G3 takes: 9 half-decade sizes, 4 decades
            for i in range(0, n - 8):
                bad = sum(int(cp.sum(tail[i][o] & grp)) for o in outputs)
                if _decades(SIZES[i], SIZES[-1]) >= 4.0 - 1e-9 and bad <= npts // 4:
                    i0 = i
                    break
            keep = {o: grp & ~tail[i0][o] for o in outputs}
            hs = list(SIZES[i0:])
            kept = sum(int(cp.sum(keep[o])) for o in outputs)

            def J(y, keep=keep):
                return math.fsum(float(cp.sum(C._cols(ws[o] * y[o]) * keep[o])) for o in outputs)
            der = math.fsum(float(cp.sum(C._cols(ws[o] * d(o)) * keep[o])) for o in outputs)
            terms = cp.concatenate([(C._cols(ws[o] * y0[o]) * keep[o]).ravel() for o in outputs])
            floor = Gt.noise_floor(cp.asnumpy(terms), np.float64)
            j0 = J(y0)
            jp = [J(p[0]) for p in runs[i0:]]
            jm = [J(p[1]) for p in runs[i0:]]
            e = {"class_columns": ng, "points": npts, "points_kept": kept,
                 "switch_points_excluded": npts - kept, "switch_columns_touched": cols_of(tail[i0], grp),
                 "sizes": [hs[0], hs[-1]]}
            if kept == 0:
                e.update({"outcome": "no columns", "reason": "every point of the class is on a switch"})
            elif der == 0.0 and all(v_ == j0 for v_ in jp + jm):
                e.update({"outcome": "independent", "derivative": 0.0,
                          "reason": "zero tangent and the forward is exactly unchanged at every size"})
            else:
                res = Gt.taylor_test(j0, jp, jm, hs, der, floor=floor,
                                     switches=[cols_of(s, grp) for s in sw[i0:]], held=name in held)
                e.update({"outcome": res.outcome, "reason": res.reason, "window": res.window, "derivative": der,
                          "floor": floor, "slopes": res.slopes, "remainders": res.remainders, "ratios": res.ratios})
            if lab == "all":
                ent.update(e)
            else:
                ent["by_class"][lab] = e
        del runs
        tay.append(ent)
    r["taylor"] = tay
    r["taylor_outcomes"] = {k: sum(1 for e in tay if e["outcome"] == k) for k in sorted({e["outcome"] for e in tay})}
    r["taylor_outcomes_by_class"] = {lab: {k: sum(1 for e in tay if e["by_class"].get(lab, {}).get("outcome") == k)
                                           for k in sorted({e["by_class"][lab]["outcome"] for e in tay
                                                            if lab in e["by_class"]})}
                                     for lab in ("deep", "shallow_only", "neither")}
    dot = r.get("dot", {})
    r["summary"] = {"tl_vs_fd_worst_dev": r["tl_vs_fd_worst_dev"], "switch_columns": r["switch_columns"],
                    "switch_columns_by_class": r.get("switch_columns_by_class"),
                    "held_pairs": r.get("held_pairs"), "held_switch_columns": r.get("held_switch_columns"),
                    "held_pairs_failing": r.get("held_pairs_failing", []),
                    "unresolved": r.get("unresolved_pairs_off_pointwise", []), "dot_rel": dot.get("rel"),
                    "nonfinite": dot.get("nonfinite_words"), "taylor": r["taylor_outcomes"],
                    "taylor_by_class": r["taylor_outcomes_by_class"],
                    "zero": (r.get("zero_in_zero_out") or {}).get("holds"), "repeat": (r.get("repeat") or {}).get("holds")}
    return r


if __name__ == "__main__":
    main()
