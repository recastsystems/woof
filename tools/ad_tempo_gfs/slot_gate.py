# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 step's gates (woof.ad.gfs_v17.check.slot_gates) of the microphysics slots mp_tempo and mp_tempo_post
on a real GFS pool: the bound forward chained through phase one as a step runs it (woof.core.gfs_group's
physics_schedule), then each microphysics slot gated on the state the step hands it.

  GPUWM_WRF_EXACT=1 slot_gate.py POOL.nc OUT.json [--sizes 1e-2,...] [--only mp_tempo,mp_tempo_post]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    pool_path, out_path = sys.argv[1:3]
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    sizes = tuple(float(x) for x in arg("--sizes", "1e-1,1e-2,1e-3,1e-4,1e-5,1e-6,1e-7").split(","))
    only = tuple(x for x in arg("--only", "mp_tempo,mp_tempo_post").split(",") if x)
    import cupy as cp
    from woof.core import gfs_group as G
    from woof.core import gfs_v17_bind as B
    from woof.core.gfs_state import GfsState
    from woof.ad.gfs_v17 import step as S
    from woof.ad.gfs_v17.check import deep_copy, slot_gates
    from woof.ad.gfs_v17.columns import load_pool
    pool = load_pool(pool_path)
    classes = cp.asnumpy(pool["column_class"]) if "column_class" in pool else None
    t = pool["physics_timestep_initial_air_temperature"]
    nlev, ncol = int(t.shape[0]), int(t.shape[1])
    binder = B.GfsV17Bindings(ncol, nlev, numerics="strict",
                              radiation_data=os.environ.get("WOOF_GFS_RADIATION_DATA"))
    bind = binder.bindings_full() if hasattr(binder, "bindings_full") else binder.bindings()
    ctx = G.StepContext(dt=float(pool["timestep_for_physics"]), kdt=int(pool.get("index_of_timestep", 1)),
                        extra={"dtf": float(pool["timestep_for_dynamics"])})
    twins = S.registered_twins(check_pins=True)
    state = GfsState(fields=pool)
    out = {"pool": pool_path, "columns": ncol, "levels": nlev,
           "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "slots": [],
           "twins_registered": sorted(s for s in ("mp_tempo", "mp_tempo_post") if s in twins)}
    for scheme, it in S.step_schedule(microphysics=True):
        if scheme in only:
            if scheme not in twins:
                out["slots"].append({"slot": scheme, "refused": "no twin registered (or its forward pin is stale)"})
                print(scheme, "REFUSED: no twin", flush=True)
            else:
                t0 = time.time()
                r = slot_gates(bind[scheme], twins[scheme](), deep_copy(pool), ctx, sizes=sizes, seed=17,
                               classes=classes, iteration=it)
                r["wall_s"] = time.time() - t0
                out["slots"].append(r)
                dot = r.get("dot", {})
                print(f"{scheme}: TL vs FD worst |ratio-1| off switch {r['tl_vs_fd_worst_dev']:.2e} (switch columns "
                      f"{r['switch_columns']}, rounding-limited pairs {r['rounding_limited_pairs']}, unresolved "
                      f"{r.get('unresolved_pairs_off_pointwise', [])}); dot {dot.get('rel', float('nan')):.2e} "
                      f"random {dot.get('rel_random_of_abs_terms', float('nan')):.2e}; {r['wall_s']:.0f} s", flush=True)
                for p in r["pairs"]:
                    if "best" in p:
                        print(f"   {p['input']} -> {p['output']}: best {p['best']['dev']:.2e} at {p['best']['h']:g}",
                              flush=True)
        ctx.iteration = it
        bind[scheme](state, ctx)
        cp.cuda.Device().synchronize()
        if scheme == only[-1]:
            break
    from woof.ad.gfs_v17.columns import dump
    dump(out, out_path)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
