# SPDX-License-Identifier: Apache-2.0
"""The step twin's record-and-replay machinery on the sub-chain of slots that have twins (gates only, never a door).

usage: python tools/ad_gfs_v17/check_chain.py --pool POOL --out OUT.json [--slots a,b,...]

Runs woof.ad.gfs_v17.check.step_gates over GfsV17StepTwin(bindings, slots=...): the real bound forward of those slots
in schedule order, TL against centred FD per output field for one direction over every input, and the dot test.  When
every slot has a twin the same call with slots=None is the whole step's gate.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--slots", default="")
    a = ap.parse_args()
    from woof.ad.gfs_v17 import step as S
    from woof.ad.gfs_v17.check import step_gates
    from woof.ad.gfs_v17.columns import dump, load_pool
    from woof.core import gfs_group as G
    from woof.core import gfs_v17_bind as B
    pool = load_pool(a.pool)
    t = pool["physics_timestep_initial_air_temperature"]
    bind = B.GfsV17Bindings(int(t.shape[1]), int(t.shape[0]), numerics="strict", radiation_data=os.environ.get("WOOF_GFS_RADIATION_DATA")).bindings()
    tw = S.registered_twins()
    slots = [x for x in a.slots.split(",") if x] or list(dict.fromkeys(s for s, _ in S.step_schedule(microphysics=False) if s in tw))
    step = S.GfsV17StepTwin(bind, slots=slots)
    ctx = G.StepContext(dt=float(pool["timestep_for_physics"]), kdt=int(pool.get("index_of_timestep", 1)),
                        extra={"dtf": float(pool["timestep_for_dynamics"])})
    ins = []
    for s in slots:
        ins += list(S.registered_twins()[s].inputs)
    rep = step_gates(step, pool, ctx, inputs=list(dict.fromkeys(ins)))
    rep["columns"], rep["levels"] = int(t.shape[1]), int(t.shape[0])
    dump(rep, a.out)
    for r in rep["fields"]:
        b = r.get("best")
        print(f"{r['output']}: {'|ratio-1| %.2e at h %g, switch columns %d' % (b['dev'], b['h'], b['switch_columns']) if b else 'not resolved / TL zero'}")
    print("chain:", " > ".join(rep["slots"]))
    print(f"worst |ratio-1| {rep['tl_vs_fd_worst_dev']:.2e}; dot (sum of squares) rel {rep['dot']['rel']:.2e}; random-weight dot rel {rep['dot']['rel_random']:.2e} ({rep['dot']['rel_random_of_abs_terms']:.2e} of the summed |terms|); cost {rep['cost']}")


if __name__ == "__main__":
    main()
