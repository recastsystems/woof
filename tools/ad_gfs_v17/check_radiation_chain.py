# SPDX-License-Identifier: Apache-2.0
"""The radiation step composed with the whole gfs_v17 phase-one step, as the coupled step composes them on a radiation
step (GFS_radiation, then every slot of the physics group, one derivative pool): the dot test through the chain, the
replay of the forward, and the tangent of the radiation-carried fields at the end of the step against centred finite
differences (the heating and surface fluxes the later steps reuse, and the temperature tendency dcyc2t3 makes of
them).  Binary64 strict, on a reference-harness pool.

  python tools/ad_gfs_v17/check_radiation_chain.py POOL.nc OUT.json
"""
from __future__ import annotations

import json
import sys
import time

CARRIED = ("tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep",
           "tendency_of_air_temperature_due_to_longwave_heating_on_radiation_timestep",
           "surface_downwelling_longwave_flux_on_radiation_timestep",
           "surface_net_downwelling_shortwave_flux_on_radiation_timestep",
           "surface_upwelling_direct_nir_shortwave_flux_on_radiation_timestep")


def main(argv=None):
    import cupy as cp
    import numpy as np
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    import check_radiation_step as C
    from woof.ad.gfs_v17.check import _dir, _dot_forms, deep_copy
    from woof.ad.gfs_v17.pool import DerivPool, pool_shapes
    from woof.ad.gfs_v17.radiation import step as RS
    from woof.ad.gfs_v17.step import GfsV17StepTwin
    from woof.core import gfs_group as G
    from woof.core import gfs_v17_bind as B
    from woof.core.gfs_state import GfsState
    argv = sys.argv[1:] if argv is None else argv
    pool = C.prepare(argv[0])
    nlev, ncol = pool["air_temperature"].shape
    bind = B.GfsV17Bindings(ncol, nlev, numerics="strict").bindings()
    ctx = G.StepContext(dt=float(pool["timestep_for_physics"]), kdt=int(pool.get("index_of_timestep", 1)),
                        extra={"dtf": float(pool["timestep_for_dynamics"])})
    rctx = pool["__radiation_context__"]
    rs = RS.RadiationStep()
    step = GfsV17StepTwin(bind)
    state = {}

    def forward(f):
        snap = rs.record(f, start_time=rctx["start_time"], valid=rctx["valid"], dt=rctx["dt"],
                         radii={n: f[n] for _, n in RS.RADII})
        step.record(GfsState(fields=f), ctx)
        cp.cuda.Device().synchronize()
        return snap

    t0 = time.time()
    base = deep_copy(pool)
    state["snap"] = forward(base)
    t_fw = time.time() - t0
    shapes = pool_shapes(base)
    own = shapes.pop("__own__")
    shapes.update({k: v for k, v in step.shapes.items() if k != "__own__"})
    shapes["__own__"] = own | set(step.shapes.get("__own__", ()))
    records = list(step.records)

    def tl(d):
        rs.tl(state["snap"], d)
        step.records = records
        step.tl(d)
        return d

    def ad(a):
        step.records = records
        step.ad(a)
        rs.ad(state["snap"], a)
        return a

    if "--per-slot" in argv:
        # every twin of the chain alone, on its own record of the chained trajectory, as a map of the WHOLE derivative
        # pool (fields it does not touch pass through): a twin whose TL and AD are not each other's transpose over
        # the pool (an output accumulated instead of set, an overwritten output's adjoint not consumed) shows here
        # even when its own gate, seeded on its declared inputs and outputs only, passes
        from woof.ad.gfs_v17.pool import dot as pdot
        rows = []
        keys = [k for k in shapes if k != "__own__"]
        for j, (slot, it, snap) in enumerate([("GFS_radiation", 0, state["snap"])] + records):
            twin = rs if j == 0 else step.twins[slot]
            if twin is None or snap is None:
                continue
            g = cp.random.default_rng(100 + j)
            v = DerivPool(shapes)
            w = DerivPool(shapes)
            for k in keys:
                if k in shapes and len(shapes[k]) > 0:
                    v(k)[...] = g.standard_normal(shapes[k])
                    w(k)[...] = g.standard_normal(shapes[k])
            tv, aw = v.copy(), w.copy()
            twin.tl(snap, tv)
            twin.ad(snap, aw)
            lhs, rhs = pdot(tv, w), pdot(v, aw)
            changed = [k for k in keys if k in tv and not bool(cp.array_equal(tv[k], v[k]))]
            rows.append({"slot": slot, "iteration": it, "lhs": lhs, "rhs": rhs,
                         "rel": abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300), "tl_changes": changed})
            print(f"{slot} it{it}: rel {rows[-1]['rel']:.2e} (changes {len(changed)} fields)", flush=True)
        with open(argv[1], "w") as fh:
            json.dump({"pool": argv[0], "per_slot": rows}, fh, indent=1,
                      default=lambda o: o.item() if hasattr(o, "item") else str(o))
        return 0

    rng = cp.random.default_rng(3)
    ins = ["air_temperature", "tracer_concentration", "air_pressure", "surface_skin_temperature",
           "surface_albedo_direct_visible_over_land", "effective_radius_of_stratiform_cloud_liquid_water_particle"]
    v = DerivPool(shapes)
    for n in ins:
        x = B.get(pool, n)
        v(n)[...] = cp.clip(rng.standard_normal(x.shape), -2.5, 2.5) * _dir(x) * 0.1
    v0 = v.copy()
    outs = list(dict.fromkeys(list(RS.OUTPUTS) + [o for s, it, sn in records if sn is not None
                                                  for o in step.twins[s].outputs_for(sn)]))
    outs = [o for o in outs if B.get(base, o) is not None]
    w = DerivPool(shapes)
    for o in outs:
        w(o)[...] = rng.standard_normal(w(o).shape)
    w0 = w.copy()
    rep = {"pool": argv[0], "columns": int(ncol), "chain": ["GFS_radiation"] + [s for s, _ in step.schedule],
           "inputs": ins, "outputs_seeded": len(outs), "numerics": "strict binary64",
           "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode()}
    t0 = time.time()
    rep["dot"] = _dot_forms(tl, ad, v0, w0)
    rep["tl_plus_ad_s"] = time.time() - t0
    rep["forward_record_s"] = t_fw
    cp.get_default_memory_pool().free_all_blocks()
    again = deep_copy(pool)
    forward(again)
    rep["replay_differs"] = [o for o in outs if not bool(cp.array_equal(B.get(again, o), B.get(base, o), equal_nan=True))]
    # tangent of the radiation-carried fields at the end of the step
    d = tl(v0.copy())
    eps = np.finfo(np.float64).eps
    rows = []
    for h in (1e-3, 1e-4, 1e-5, 1e-6):
        xp, xm = deep_copy(pool), deep_copy(pool)
        for n, dv in v0.items():
            xp[n][...] += h * dv
            xm[n][...] -= h * dv
        forward(xp)
        forward(xm)
        cp.get_default_memory_pool().free_all_blocks()
        for o in CARRIED:
            t = d(o)
            fd = (B.get(xp, o) - B.get(xm, o)) / (2 * h)
            ymag = cp.maximum(cp.abs(B.get(xp, o)), cp.abs(B.get(xm, o)))
            tol = 1e-6 * cp.maximum(cp.abs(fd), cp.abs(t)) + 64 * eps * ymag / h + 1e-300
            bad = cp.abs(fd - t) > tol
            tg, fg = t * ~bad, fd * ~bad
            tgg = float(cp.sum(tg * tg))
            rows.append({"h": h, "output": o, "ratio_off_switch": float(cp.sum(fg * tg)) / tgg if tgg else None,
                         "switch_columns": int(cp.sum(bad.reshape(-1, bad.shape[-1]).any(axis=0)))})
    step.records = records
    rep["carried_fields"] = rows
    best = {}
    for r in rows:
        if r["ratio_off_switch"] is not None:
            dev = abs(r["ratio_off_switch"] - 1)
            if r["output"] not in best or dev < best[r["output"]][0]:
                best[r["output"]] = (dev, r["h"], r["switch_columns"])
    rep["carried_best"] = best
    with open(argv[1], "w") as fh:
        json.dump(rep, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("dot", json.dumps(rep["dot"], default=str)[:400])
    print("replay differs", rep["replay_differs"])
    print("carried best", json.dumps(best))
    print("forward+record s", t_fw, "tl+ad s", rep["tl_plus_ad_s"])


if __name__ == "__main__":
    sys.exit(main())
