"""Run the bound GFS v17 physics group on the reference harness's columns and compare it, slot by slot,
with NOAA's Fortran step (ccpp-physics 8b1a0085, the harness's ref_gfsv17_pool dumps).

usage:
  python tools/gfs_v17_bind/harness.py --dumps DIR [--out DIR] [--isolated] [--numerics strict|fast]
         [--radiation-data DIR] [--only SLOT[,SLOT]]

DIR holds 00_pool_before_get_prs_fv3.nc (the whole pool after GFS_time_vary_pre and GFS_phys_time_vary)
and NN_<scheme>_iter<K>.nc (each scheme's written fields after each call), as ref_gfsv17_pool writes them.
Chained (default): our state flows slot to slot from the 00 pool, as a forecast step runs.  --isolated:
before each slot the pool is reset to the Fortran's own state at that point, so each slot is judged on its
own inputs.  Each slot's outputs are compared with the Fortran's dump of the same slot; fused runs
(woof.core.gfs_v17_bind.FUSED) are compared at their last slot, over every field the run writes.

Writes OUT/compare.json and prints one line a slot: fields, bitwise share, worst field and its max |d|
and max relative difference, the worst column's class.  Stops at the first slot no piece binds.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))


def load_nc(path, cp):
    import netCDF4
    out = {}
    with netCDF4.Dataset(path) as d:
        d.set_auto_mask(False)
        for k, v in d.variables.items():
            a = v[...]
            if v.ndim == 0:
                a = np.asarray(a).item()
                out[k] = a
                continue
            a = np.asarray(a)
            if a.dtype.kind == "f":
                a = a.astype(np.float64)
            elif a.dtype.kind in "iub":
                a = a.astype(np.int32)
            else:
                continue
            out[k] = cp.asarray(np.ascontiguousarray(a))
    return out


def chain_numbers():
    from woof.core import gfs_group as G
    names = list(G.PHYS_PS_BEFORE_LOOP) + list(G.SURFACE_LOOP) + list(G.PHYS_PS_AFTER_LOOP) + list(G.PHYS_TS) \
        + list(G.MICROPHYSICS) + list(G.STOCHASTICS)
    return {s: i + 1 for i, s in enumerate(names)}


def compare(ours, ref, classes, cp):
    rows = []
    for k, rv in ref.items():
        if k in ("cell_index", "column_class") or not hasattr(rv, "shape"):
            continue
        ov = ours.get(k)
        if ov is None:
            rows.append(dict(field=k, missing=True))
            continue
        a = cp.asnumpy(cp.asarray(ov)).astype(np.float64)
        b = cp.asnumpy(rv).astype(np.float64)
        if a.shape != b.shape:
            if a.size == b.size:
                a = a.reshape(b.shape)
            elif a.ndim == b.ndim and all(x >= y for x, y in zip(a.shape, b.shape)):
                a = a[tuple(slice(0, y) for y in b.shape)]
            else:
                rows.append(dict(field=k, shape=[list(a.shape), list(b.shape)]))
                continue
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        d = np.abs(a - b)
        d[same] = 0.0
        scale = np.maximum(np.abs(b), 1e-300)
        rel = d / scale
        r = dict(field=k, n=int(a.size), bitwise=float(same.mean()), maxabs=float(np.nanmax(d)) if d.size else 0.0,
                 maxrel=float(np.nanmax(rel)) if d.size else 0.0)
        if r["maxabs"] > 0:
            idx = np.unravel_index(int(np.nanargmax(d)), d.shape)
            col = idx[-1]
            r["worst"] = dict(index=[int(i) for i in idx], ours=float(a[idx]), ref=float(b[idx]),
                              cls=int(classes[col]) if classes is not None else None)
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--isolated", action="store_true")
    ap.add_argument("--numerics", default="strict")
    ap.add_argument("--radiation-data", default=os.environ.get("WOOF_GFS_RADIATION_DATA"))
    ap.add_argument("--only", default="")
    ap.add_argument("--save", action="store_true", help="write our fields of each compared slot as .npz")
    ap.add_argument("--drag-overrides", default='{"knob_ugwp_tauamp": 7.75e-3}')
    a = ap.parse_args()
    # the Fortran ran Noah-MP as written; a forecast takes the land heat correction (woof.core.noahmp_gfs)
    os.environ.setdefault("WOOF_GFS_V17_LAND_HEAT", "0")
    os.environ.setdefault("WOOF_GFS_V17_LAND_WATER", "0")
    import cupy as cp
    from woof.core import gfs_group as G
    from woof.core import gfs_v17_bind as B
    from woof.core.gfs_state import GfsState

    out = a.out or os.path.join(a.dumps, "gpu-" + ("isolated" if a.isolated else "chained"))
    os.makedirs(out, exist_ok=True)
    pool = load_nc(os.path.join(a.dumps, "00_pool_before_get_prs_fv3.nc"), cp)
    classes = cp.asnumpy(pool["column_class"]) if "column_class" in pool else None
    for cur, start in (("air_temperature", "physics_timestep_initial_air_temperature"),
                       ("x_wind", "physics_timestep_initial_x_wind"), ("y_wind", "physics_timestep_initial_y_wind"),
                       ("tracer_concentration", "physics_timestep_initial_tracer_concentration")):
        if cur not in pool and start in pool:
            pool[cur] = pool[start].copy()
    ncol = int(pool["physics_timestep_initial_air_temperature"].shape[1])
    nlev = int(pool["physics_timestep_initial_air_temperature"].shape[0])
    refpool = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in pool.items()}
    state = GfsState(fields=pool)
    # The harness's input.nml (R/run) sets no knob_ugwp_tauamp, so its Fortran runs the module default
    # 7.75e-3; the forecast takes the resolution's GFS value (1.5e-3 at C192 / 60 km).
    drag_overrides = json.loads(a.drag_overrides) if a.drag_overrides else {}
    binder = B.GfsV17Bindings(ncol, nlev, numerics=a.numerics, radiation_data=a.radiation_data,
                              drag_overrides=drag_overrides)
    bind = binder.bindings_full()
    only = set(x for x in a.only.split(",") if x)
    nums = chain_numbers()
    ctx = G.StepContext(dt=float(pool["timestep_for_physics"]), kdt=int(pool.get("index_of_timestep", 1)),
                        extra={"dtf": float(pool["timestep_for_dynamics"])})
    report = []
    fused_ref = {}
    for scheme, it in G.physics_schedule():
        k = max(it, 1)
        path = os.path.join(a.dumps, "%02d_%s_iter%d.nc" % (nums[scheme], scheme, k))
        ref = load_nc(path, cp) if os.path.exists(path) else {}
        if scheme not in bind:
            print(f"STOP {scheme} iter{k}: no binding (owner {G.OWNERS[scheme]})", flush=True)
            report.append(dict(slot=scheme, iteration=k, bound=False))
            break
        if a.isolated and scheme not in B.FUSED:
            for kk, v in refpool.items():
                if kk in pool and hasattr(v, "shape") and hasattr(pool[kk], "shape") and pool[kk].shape == v.shape:
                    pool[kk][...] = v
                elif not hasattr(v, "shape"):
                    pool[kk] = v
        ctx.iteration = it
        t0 = time.time()
        err = None
        try:
            bind[scheme](state, ctx)
            cp.cuda.Device().synchronize()
        except Exception as e:  # report and stop: the next slot would run on a broken state
            err = f"{type(e).__name__}: {e}"
        dt = time.time() - t0
        for kk, v in ref.items():
            if kk in refpool and hasattr(refpool[kk], "shape") and hasattr(v, "shape") and refpool[kk].shape == v.shape:
                refpool[kk][...] = v
            else:
                refpool[kk] = v
        fused_ref.update(ref)
        if err is not None:
            print(f"ERROR {scheme} iter{k}: {err}", flush=True)
            report.append(dict(slot=scheme, iteration=k, bound=True, error=err))
            break
        in_run = scheme in B.FUSED or scheme in B.FUSED.values()
        if in_run and scheme not in LAST_OF_RUN:
            continue
        cmpref = fused_ref if in_run else ref
        rows = compare(pool, cmpref, classes, cp)
        if a.save:
            np.savez_compressed(os.path.join(out, "%02d_%s_iter%d.npz" % (nums[scheme], scheme, k)),
                                **{kk: cp.asnumpy(cp.asarray(pool[kk])) for kk in cmpref
                                   if kk in pool and hasattr(pool[kk], "shape")})
        fused_ref = {}
        if only and scheme not in only:
            continue
        rows_d = [r for r in rows if r.get("missing") or r.get("shape") or r.get("bitwise", 1.0) < 1.0]
        worst = max((r for r in rows if "maxrel" in r), key=lambda r: (r["maxrel"] if r["maxabs"] > 0 else 0),
                    default=None)
        nbit = sum(1 for r in rows if r.get("bitwise", 0) == 1.0)
        line = f"{nums[scheme]:02d} {scheme} iter{k}: {len(rows)} fields, {nbit} bitwise"
        miss = [r["field"] for r in rows if r.get("missing")]
        if miss:
            line += f"; NOT WRITTEN {len(miss)}: {', '.join(miss[:6])}"
        if worst is not None and worst["maxabs"] > 0:
            line += (f"; worst {worst['field']} max|d| {worst['maxabs']:.3g} rel {worst['maxrel']:.3g}"
                     f" (class {worst.get('worst', {}).get('cls')})")
        line += f" [{dt * 1e3:.1f} ms]"
        print(line, flush=True)
        report.append(dict(slot=scheme, iteration=k, bound=True, rows=rows, differing=[r["field"] for r in rows_d],
                           ms=dt * 1e3))
    json.dump(dict(mode="isolated" if a.isolated else "chained", numerics=a.numerics, slots=report),
              open(os.path.join(out, "compare.json"), "w"), indent=1)


#: The last slot of each fused run, where the run is compared.
LAST_OF_RUN = {"sfc_nst_post", "GFS_SCNV_generic_post"}


if __name__ == "__main__":
    main()
