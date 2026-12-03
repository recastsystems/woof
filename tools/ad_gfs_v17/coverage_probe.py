# SPDX-License-Identifier: Apache-2.0
"""Silent-coverage probe of the gfs_v17 step's slot twins (a fold check).

For every slot that has a twin, on the real chained state of a column pool:
  OUTPUTS: run the real forward slot on a copy and list every real-valued pool array it changes that the twin does not
           declare as an output (the twin's TL would leave its derivative untouched: an identity nobody declared).
  INPUTS:  bump, one at a time, every real-valued pool array the twin does not declare as an input, rerun the forward
           slot, and list those that move any real output (a dependence the twin's TL cannot carry).
The gates (woof adjoint-test) only perturb declared inputs and judge declared outputs, so they cannot see either.
usage: python coverage_probe.py POOL.nc OUT.json
"""
import json
import sys
import time

import cupy as cp

from woof.ad.gfs_v17 import step as S
from woof.ad.gfs_v17.columns import load_pool
from woof.ad.gfs_v17.check import deep_copy
from woof.ad.gfs_v17.pool import base_of
from woof.core import gfs_group as G
from woof.core import gfs_v17_bind as B
from woof.core.gfs_state import GfsState


def real_arrays(f):
    return [k for k, v in f.items() if isinstance(v, cp.ndarray) and v.dtype.kind == "f" and v.size > 0]


def bases(names):
    return {base_of(n)[0] for n in names} | set(names)


def run(bind, pool, ctx, slot, it):
    g = deep_copy(pool)
    ctx.iteration = it
    bind[slot](GfsState(fields=g), ctx)
    cp.cuda.Device().synchronize()
    ctx.iteration = 0
    return g


def changed(a, b, keys):
    out = {}
    for k in keys:
        x, y = a.get(k), b.get(k)
        if not isinstance(x, cp.ndarray) or not isinstance(y, cp.ndarray) or x.shape != y.shape:
            continue
        both_nan = cp.isnan(x) & cp.isnan(y)
        d = (x != y) & ~both_nan
        n = int(cp.count_nonzero(d))
        if n:
            den = float(cp.max(cp.abs(cp.where(cp.isfinite(x), x, 0)))) or 1.0
            mx = float(cp.max(cp.abs(cp.where(d & cp.isfinite(x) & cp.isfinite(y), y - x, 0))))
            out[k] = {"words": n, "max_abs": mx, "max_rel_to_field": mx / den}
    return out


def main():
    pool_path, out_path = sys.argv[1], sys.argv[2]
    pool = load_pool(pool_path)
    t = pool["physics_timestep_initial_air_temperature"]
    nlev, ncol = int(t.shape[0]), int(t.shape[1])
    binder = B.GfsV17Bindings(ncol, nlev, numerics="strict")
    bind = binder.bindings()
    ctx = G.StepContext(dt=float(pool["timestep_for_physics"]), kdt=int(pool.get("index_of_timestep", 1)),
                        extra={"dtf": float(pool["timestep_for_dynamics"])})
    twins = S.registered_twins(check_pins=True)
    state = GfsState(fields=pool)
    rep = {"pool": pool_path, "columns": ncol, "levels": nlev,
           "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "slots": []}
    for slot, it in G.physics_schedule():
        if slot in twins:
            t0 = time.time()
            tw = twins[slot]()
            outs = bases(tw.outputs_for(pool) if hasattr(tw, "outputs_for") else tw.outputs)
            ins = bases(tw.inputs_for(pool) if hasattr(tw, "inputs_for") else tw.inputs)
            keys = real_arrays(pool)
            base = run(bind, pool, ctx, slot, it)
            ch = changed(pool, base, keys)
            undeclared_out = {k: v for k, v in ch.items() if base_of(k)[0] not in outs and k not in outs}
            # inputs: every real array the twin does not take, bumped by 1e-4 of its rms (1e-6 where it is zero)
            dep = {}
            out_keys = [o for o in keys if o in outs or base_of(o)[0] in outs]
            for k in keys:
                if k in ins or base_of(k)[0] in ins:
                    continue
                a = pool[k]
                fin = cp.isfinite(a)
                rms = float(cp.sqrt(cp.mean(cp.where(fin, a, 0) ** 2))) or 1e-2
                g = deep_copy(pool)
                g[k] = a + cp.where(fin, 1e-4 * rms, 0)
                # a slice array the pool holds as a view of its base would not see this bump: rebind views
                ctx.iteration = it
                try:
                    bind[slot](GfsState(fields=g), ctx)
                except Exception as e:  # noqa: BLE001
                    dep[k] = {"error": repr(e)[:200]}
                    continue
                finally:
                    ctx.iteration = 0
                cp.cuda.Device().synchronize()
                moved = changed(base, g, [o for o in out_keys if o != k])
                if moved:
                    worst = max(moved.items(), key=lambda kv: kv[1]["max_rel_to_field"])
                    dep[k] = {"outputs_moved": len(moved), "worst": worst[0], **worst[1]}
            r = {"slot": slot, "iteration": it, "declared_inputs": len(ins), "declared_outputs": len(outs),
                 "undeclared_outputs_changed": undeclared_out, "undeclared_inputs_moving_outputs": dep,
                 "wall_s": time.time() - t0}
            rep["slots"].append(r)
            print(f"{slot} it{it}: undeclared outputs changed {sorted(undeclared_out)}; undeclared inputs moving "
                  f"outputs {sorted(dep)}", flush=True)
        ctx.iteration = it
        bind[slot](state, ctx)
        cp.cuda.Device().synchronize()
    ctx.iteration = 0
    with open(out_path, "w") as fh:
        json.dump(rep, fh, indent=1, default=str)


if __name__ == "__main__":
    main()
