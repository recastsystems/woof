#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prove the photochemistry twin on NOAA's own pool (binary64): tangent against centred finite
differences of the bound forward slot itself (woof.core.gfs_v17_bind), per input and per output; the dot test.

    python tools/ad/gfsv17_drag_photochem/check_slots.py --dumps DIR --out receipt.json [--h 1e-6]

DIR holds the reference harness's ref_gfsv17_pool dumps of one GFS v17 step on the 2,048 c55 columns
(00_pool_before_get_prs_fv3.nc and NN_<scheme>_iter<K>.nc).  Each slot is judged on its own inputs (isolated: the
pool after every earlier slot of the Fortran).  The interstitial slots' twins are generated
(woof.ad.gfs_v17.gen_bookkeeping) and proved by the slot gates (tools/ad_gfs_v17/check_slot_hp.py).  Switch columns as in check_drag.py.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fdcheck  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--h", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    import cupy as cp
    from tools.gfs_v17_bind.harness import load_nc
    from woof.core import gfs_group as G
    from woof.core import gfs_v17_bind as V
    from woof.core.gfs_state import GfsState
    from woof.ad.gfsv17_drag_photochem.photochem import GfsPhotochemTwin

    base = load_nc(os.path.join(a.dumps, "00_pool_before_get_prs_fv3.nc"), cp)
    dumps = sorted(glob.glob(os.path.join(a.dumps, "[0-9][0-9]_*_iter*.nc")))
    def num(p):
        return int(os.path.basename(p)[:2])
    def pool_before(n):
        pool = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in base.items()}
        for p in dumps:
            if num(p) >= n or num(p) == 0:
                continue
            for k, v in load_nc(p, cp).items():
                if k in pool and hasattr(v, "shape") and hasattr(pool[k], "shape") and pool[k].shape == v.shape:
                    pool[k][...] = v
                else:
                    pool[k] = v
        return pool
    nlev, ncol = base["physics_timestep_initial_air_temperature"].shape
    classes = cp.asnumpy(base["column_class"]) if "column_class" in base else np.zeros(ncol, int)
    fv = float(base["ratio_of_vapor_to_dry_air_gas_constants_minus_one"])
    sc = lambda k, d=None: V.scalar(base, k, d)
    ntoz = int(sc("index_of_ozone_mixing_ratio_in_tracer_concentration_array")) - 1
    ntqv = int(sc("index_of_specific_humidity_in_tracer_concentration_array")) - 1
    ntiw = int(sc("index_of_cloud_ice_mixing_ratio_in_tracer_concentration_array")) - 1
    ntinc = int(sc("index_of_mass_number_concentration_of_cloud_ice_in_tracer_concentration_array")) - 1
    dtp = float(base["timestep_for_physics"])
    nums = {s: i + 1 for i, s in enumerate(list(G.PHYS_PS_BEFORE_LOOP) + list(G.SURFACE_LOOP)
                                           + list(G.PHYS_PS_AFTER_LOOP) + list(G.PHYS_TS))}
    rng = np.random.default_rng(a.seed)

    def rd(pool, spec):
        name, idx = spec
        x = V.get(pool, name)
        x = x[idx] if idx is not None else x
        return cp.array(x, dtype=cp.float64, copy=True)

    def wr(pool, spec, val):
        name, idx = spec
        x = V.get(pool, name)
        if idx is not None:
            x[idx] = val
        else:
            x[...] = val

    def run_slots(pre, slots, xin, outs, binder):
        pool = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in pre.items()}
        for spec, val in xin.items():
            wr(pool, spec, val)
        st = GfsState(fields=pool)
        ctx = G.StepContext(dt=dtp, kdt=int(pool.get("index_of_timestep", 1)),
                            extra={"dtf": float(pool["timestep_for_dynamics"])})
        for s in slots:
            binder[s](st, ctx)
        return {o: rd(pool, o) for o in outs}

    receipt = {"columns": int(ncol), "levels": int(nlev), "h": a.h, "slots": {}}

    def prove(label, slots, ins, outs, tl, ad, scale):
        pre = pool_before(nums[slots[0]])
        binder = V.GfsV17Bindings(ncol, nlev, numerics="strict").bindings()
        x0 = {s: rd(pre, s) for s in ins}
        ctxobj = binder[slots[0]].__self__
        y0 = run_slots(pre, slots, x0, outs, binder)
        res = {"tl_vs_fd": {}, "switch": {}}
        worst = 0.0
        swany = np.zeros(ncol, bool)
        for s in ins:
            dx = cp.asarray(rng.standard_normal(x0[s].shape)) * scale(s, x0[s])
            dy = tl(x0, {k: (dx if k == s else cp.zeros_like(v)) for k, v in x0.items()}, ctxobj)
            fwd = lambda xx: run_slots(pre, slots, xx, outs, binder)
            per, sw, w_ = _fdcheck.compare(fwd, x0, s, dx, dy, outs, ncol, y0=y0)
            worst = max(worst, w_)
            res["tl_vs_fd"][str(s)] = per
            res["switch"][str(s)] = int(sw.sum())
            swany |= sw
            print(label, s, "switch", int(sw.sum()), {k: (None if v["ratio"] is None else (v["ratio"] - 1, v["worst_column_rel_error"], v["columns_judged"], v["switch_columns"])) for k, v in per.items()},
                  flush=True)
        res["worst_abs_ratio_minus_1_off_switch"] = worst
        res["switch_any"] = {"count": int(swany.sum()), "share": float(swany.mean()),
                             "by_class": {str(c): [int((swany & (classes == c)).sum()), int((classes == c).sum())]
                                          for c in np.unique(classes)}}
        dx = {s: cp.asarray(rng.standard_normal(x0[s].shape)) * scale(s, x0[s]) for s in ins}
        dy = tl(x0, dx, ctxobj)
        w = {o: cp.asarray(rng.standard_normal(dy[o].shape)) for o in outs}
        g = ad(x0, w, ctxobj)
        lhs = sum(float(cp.sum(dy[o] * w[o])) for o in outs)
        rhs = sum(float(cp.sum(dx[s] * g[s])) for s in ins)
        res["dot_test"] = {"tl_w": lhs, "dx_adw": rhs, "rel": abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)}
        ev = [cp.cuda.Event() for _ in range(4)]
        ev[0].record(); run_slots(pre, slots, x0, outs, binder); ev[1].record(); ev[1].synchronize()
        ev[2].record(); tl(x0, dx, ctxobj); ad(x0, w, ctxobj); ev[3].record(); ev[3].synchronize()
        res["cost_ms"] = {"forward_incl_pool_copy": cp.cuda.get_elapsed_time(ev[0], ev[1]),
                          "tl_plus_ad": cp.cuda.get_elapsed_time(ev[2], ev[3])}
        print(label, "worst", worst, "dot", res["dot_test"]["rel"], "switch", res["switch_any"]["count"], flush=True)
        receipt["slots"][label] = res

    def rel(s, x):
        return 1e-2 * cp.abs(x) + 1e-12

    # GFS_photochemistry + GFS_photochemistry_post ------------------------------------------------------------
    H_IN = [("air_pressure", None), ("air_pressure_difference_between_midlayers", None), ("air_temperature", None),
            ("tracer_concentration", ntoz), ("tracer_concentration", ntqv)]
    H_OUT = [("tracer_concentration", ntoz), ("tracer_concentration", ntqv)]
    twin_box = {}
    def ph_twin(obj):
        if "t" not in twin_box:
            twin_box["t"] = GfsPhotochemTwin(obj._photo)
        return twin_box["t"]
    def elapsed():
        return float(base["forecast_time"]) * 3600.0
    def ph_x(x):
        return {"p": x[H_IN[0]], "dp": x[H_IN[1]], "t": x[H_IN[2]], "oz": x[H_IN[3]], "q": x[H_IN[4]]}
    def ph_tl(x, dx, obj):
        _, d = ph_twin(obj).tl(ph_x(x), dtp, elapsed(), ph_x(dx))
        return {H_OUT[0]: dx[H_IN[3]] + dtp * d["ten_oz"], H_OUT[1]: dx[H_IN[4]] + dtp * d["ten_q"]}
    def ph_ad(x, w, obj):
        g = ph_twin(obj).ad(ph_x(x), dtp, elapsed(), {"ten_oz": dtp * w[H_OUT[0]], "ten_q": dtp * w[H_OUT[1]]})
        return {H_IN[0]: g["p"], H_IN[1]: g["dp"], H_IN[2]: g["t"], H_IN[3]: g["oz"] + w[H_OUT[0]],
                H_IN[4]: g["q"] + w[H_OUT[1]]}
    def ph_scale(s, x):
        if s[0] == "air_temperature":
            return cp.ones_like(x)
        return 1e-2 * cp.abs(x) + 1e-15
    prove("GFS_photochemistry+post", ["GFS_photochemistry", "GFS_photochemistry_post"], H_IN, H_OUT, ph_tl, ph_ad,
          ph_scale)
    # the tendency kernel's own dot test (without the post's identity, which would dominate the sums)
    pre = pool_before(nums["GFS_photochemistry"])
    xk = {k: rd(pre, s_) for k, s_ in zip(("p", "dp", "t", "oz", "q"), H_IN)}
    tw = next(iter(twin_box.values()))
    dxk = {k: cp.asarray(rng.standard_normal(v.shape)) * (cp.ones_like(v) if k == "t" else 1e-2 * cp.abs(v)) for k, v in xk.items()}
    _, dten = tw.tl(xk, dtp, elapsed(), dxk)
    wk = {k: cp.asarray(rng.standard_normal(v.shape)) for k, v in dten.items()}
    gk = tw.ad(xk, dtp, elapsed(), wk)
    lhs = sum(float(cp.sum(dten[k] * wk[k])) for k in dten)
    rhs = sum(float(cp.sum(dxk[k] * gk[k])) for k in dxk)
    receipt["photochem_kernel_dot_test"] = {"tl_w": lhs, "dx_adw": rhs, "rel": abs(lhs - rhs) / max(abs(lhs), abs(rhs)),
                                            "tape": tw.stats}
    print("photochem kernel dot", receipt["photochem_kernel_dot_test"], flush=True)

    receipt["card"] = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()
    with open(a.out, "w") as fh:
        json.dump(receipt, fh, indent=1, default=str)
    print(json.dumps({k: {"worst": v["worst_abs_ratio_minus_1_off_switch"], "dot": v["dot_test"]["rel"],
                          "switch": v["switch_any"]["count"]} for k, v in receipt["slots"].items()}, indent=1))


if __name__ == "__main__":
    main()
