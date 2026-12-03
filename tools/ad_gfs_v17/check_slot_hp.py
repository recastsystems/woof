#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""A gfs_v17 slot's tangent judged at every word against its forward evaluated in binary128 on the processor.

    python tools/ad_gfs_v17/check_slot_hp.py POOL.nc OUT.json SLOT [--iteration N] [--inputs NAME,NAME]
                                                                  [--live-words]

For a slot whose twin offers ``forward_difference_hp`` (the forward kernel's own source built for the processor in
binary128).  The state is the one the chained bound forward gives the slot on the pool's real columns, the
direction of each input is the door's own (the same generator, seed and scale as
woof.ad.gfs_v17.columns.run_columns), the tangent is the registered twin's on the card, and the difference is the
probe's at two sizes (1e-8 and 1e-10), with the one-sided slopes where a pair needs them.  Every word is classed by
woof.ad.gfs_v17.hp_judge.judge_pair: agree; a switch inside the larger step (counted); a held side or a corner on a
zero or tie at the state (counted); WRONG (the forward is smooth there and has another derivative) or a corner off
a tie, which fail by the slot gate's own band and share.  With --live-words each direction moves only the words of
its input that sit on no zero or level tie, and no tie is excused: the pairs whose words the first form can only
count are judged outright.

The tangent's own binary64 rounding is allowed for by output: 16 ulps of the largest tangent word that output has
along any input (a derivative that cancels to nothing leaves a residue of the terms that cancel, and those are as
large as the output's real dependences).

The binary64 door cannot make this judgement where the forward keeps a step of the state in a tendency word; this
tool can, and it also fails a tangent that misses a term there.  Exit 0 when no pair fails.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pool")
    ap.add_argument("out")
    ap.add_argument("slot")
    ap.add_argument("--iteration", type=int, default=None)
    ap.add_argument("--inputs", default="")
    ap.add_argument("--sizes", default="1e-8,1e-10")
    ap.add_argument("--live-words", action="store_true",
                    help="move only the words of each input that sit on no zero or level tie, and excuse no tie")
    a = ap.parse_args(argv)

    import cupy as cp
    from woof.ad.gfs_v17 import columns as C
    from woof.ad.gfs_v17 import hp_judge as J
    from woof.ad.gfs_v17 import step as S
    from woof.ad.gfs_v17.check import _dir, _scale, _ties, deep_copy
    from woof.ad.gfs_v17.pool import DerivPool, forward_record, pool_shapes, snapshot
    from woof.core import gfs_group as G
    from woof.core import gfs_v17_bind as B
    from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
    from woof.core.gfs_state import GfsState

    sizes = tuple(sorted((float(x) for x in a.sizes.split(",")), reverse=True))
    only = tuple(x for x in a.inputs.split(",") if x)
    rd = os.environ.get("WOOF_GFS_RADIATION_DATA") or ensure_radiation_data_dir()
    pool = C.load_pool(a.pool)
    t = pool["physics_timestep_initial_air_temperature"]
    nlev, ncol = int(t.shape[0]), int(t.shape[1])
    bind = B.GfsV17Bindings(ncol, nlev, numerics="strict", radiation_data=rd, drag_overrides={}).bindings()
    ctx = G.StepContext(dt=float(pool["timestep_for_physics"]), kdt=int(pool.get("index_of_timestep", 1)),
                        extra={"dtf": float(pool["timestep_for_dynamics"])})
    twins = S.registered_twins(check_pins=True)
    state = GfsState(fields=pool)
    seed, found = 0, None
    for scheme, it in G.physics_schedule():
        if scheme in twins:
            seed += 1                                   # the door's seed of this slot call
            if scheme == a.slot and (a.iteration is None or it == a.iteration):
                found = (seed, it)
                break
        ctx.iteration = it
        bind[scheme](state, ctx)
        cp.cuda.Device().synchronize()
    if found is None:
        print(f"{a.slot}: no such slot call with a twin in the schedule", file=sys.stderr)
        return 2
    seed, it = found
    twin = twins[a.slot]()
    if not hasattr(twin, "forward_difference_hp"):
        print(f"{a.slot}: its twin offers no higher-precision forward", file=sys.stderr)
        return 2
    pre = deep_copy(pool)
    post = deep_copy(pool)
    ctx.iteration = it
    bind[a.slot](GfsState(fields=post), ctx)
    cp.cuda.Device().synchronize()
    shapes = pool_shapes(pre)
    lay = pool_shapes(post)
    own = shapes.pop("__own__") | lay.pop("__own__")
    shapes.update(lay)
    shapes["__own__"] = own
    snap = snapshot(pre, twin.reads)
    snap.update(forward_record(twin, bind[a.slot]))
    inputs = [n for n in twin.inputs_for(snap) if B.get(pre, n) is not None]
    outputs = [n for n in twin.outputs_for(snap) if B.get(post, n) is not None]
    rng = cp.random.default_rng(seed)
    rep = {"pool": a.pool, "slot": a.slot, "iteration": it, "seed": seed, "columns": ncol, "levels": nlev,
           "sizes": list(sizes), "live_words_only": bool(a.live_words),
           "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "pairs": []}
    # every input's direction (the door's) and tangent first: an output's rounding floor reads all of them
    dirs, tls, tie_of = {}, {}, {}
    for name in inputs:
        x = B.get(pre, name)
        v = rng.standard_normal(x.shape) * _dir(x)      # drawn for every input, so each has the door's direction
        if a.live_words:
            v = v * cp.asarray(J.live_words(cp.asnumpy(x), cp.asnumpy(cp.asarray(_scale(x)))))
        d = DerivPool(shapes)
        d(name)[...] = v
        twin.tl(snap, d)
        dirs[name] = v
        tls[name] = {o: cp.asnumpy(d(o)) for o in outputs}
        tie_of[name] = None if a.live_words else cp.asnumpy(_ties(x))
    floor = {o: J.TANGENT_ROUNDING_ULPS * J.EPS * max(float(np.max(np.abs(tls[n][o]))) if tls[n][o].size else 0.0
                                                      for n in inputs) for o in outputs}
    for name in inputs:
        if only and name not in only:
            continue
        v = dirs[name]
        t0 = time.time()
        fd = twin.forward_difference_hp(snap, name, v, sizes)
        sides = None
        for o in outputs:
            if o not in fd[sizes[0]]:
                continue
            tl = tls[name][o]
            coarse, fine = fd[sizes[0]][o], fd[sizes[-1]][o]
            j = J.judge_pair(tl, fine, coarse, floor=floor[o])
            if j["differs"]:
                # words that differ where the centred sizes agree: the one-sided slopes say whether the forward
                # has a kink at the state there (a held side, or a corner on a tie) or the tangent is wrong
                if sides is None:
                    sides = (twin.forward_difference_hp(snap, name, v, (sizes[-1],), side=1)[sizes[-1]],
                             twin.forward_difference_hp(snap, name, v, (sizes[-1],), side=-1)[sizes[-1]])
                j = J.judge_pair(tl, fine, coarse, sides[0][o], sides[1][o], tie_of[name], floor=floor[o])
            j.update({"input": name, "output": o})
            rep["pairs"].append(j)
            if not j["pass"]:
                print("FAIL %s -> %s: %d words wrong where the forward is smooth, %d at a corner off a tie; worst "
                      "%.2e of the word, %.2e of the pair; e.g. %s" % (
                          name, o, j["wrong"], j["corner_off_a_tie"], j["worst_relative_gap"],
                          j["share_of_the_pair"], j["examples"][0]), flush=True)
        print(f"{name}: judged in {time.time() - t0:.1f} s", flush=True)
    bad = [p for p in rep["pairs"] if not p["pass"]]
    keys = ("words", "agree", "switch_inside_the_larger_step", "held_side_at_the_state", "corner_on_a_zero_or_tie",
            "smooth_along_the_direction_on_a_tie", "corner_off_a_tie", "wrong")
    rep["totals"] = {"pairs": len(rep["pairs"]), "pairs_failing": len(bad),
                     **{k: sum(p[k] for p in rep["pairs"]) for k in keys}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    print("TOTALS", json.dumps(rep["totals"]))
    print("VERDICT", "PASS" if not bad else f"FAIL {len(bad)}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
