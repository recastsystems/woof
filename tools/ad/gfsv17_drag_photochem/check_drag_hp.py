#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Judge the GFS v17 drag tangent at every output word against the forward evaluated in binary128.

    python tools/ad/gfsv17_drag_photochem/check_drag_hp.py --pool POOL.nc --out receipt.json [--seed N]

POOL is a gfs_v17 column pool (the door's: ``woof adjoint-test --suite gfs_v17 --columns POOL``).  The bound forward
is chained to the drag slot as a forecast step runs it; for each active input one direction is drawn as the door's
gate draws it, the slot twin gives the tangent on the card, and the forward kernel's own source, built for the
processor in binary128 (woof.ad.gfsv17_drag_photochem.host_probe), gives centred differences at 1e-6 and 1e-8.

WHY NOT THE BINARY64 FORWARD.  The non-orographic tendencies are formed as (mixed state - state) / dt and keep
ulp(state) / dt a word; a binary64 difference cannot see a response under that step (host_probe's docstring).

PASS: at every word of every pair the tangent equals the binary128 difference within 1e-6 of the larger, or the
two binary128 sizes disagree there (a switch inside the 1e-6 step: counted).  Two allowances, both the TANGENT's
own binary64 rounding and both stated in the receipt: 16 ulps of the pair's largest tangent word
(host_probe.tangent_floor), and, where the input is the state whose own tendency the output is (u -> du/dt,
v -> dv/dt, T -> dT/dt, and the totals that hold them), 8 eps |d(state)| / dt at that level, since there the tangent
cancels the direction itself: d(tendency) = (d(mixed state) - d(state)) / dt.  A gap under them is rounding, not a
term.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

SLOT = "ugwpv1_gsldrag"
SIZES = (1e-6, 1e-8)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=None, help="default: the door's seed for this slot")
    a = ap.parse_args(argv)
    import cupy as cp
    from woof.ad.gfs_v17 import check as CK
    from woof.ad.gfs_v17 import columns as C
    from woof.ad.gfs_v17 import step as S
    from woof.ad.gfs_v17.pool import DerivPool, forward_record, pool_shapes, snapshot
    from woof.ad.gfsv17_drag_photochem import host_probe as HP
    from woof.core import gfs_group as G
    from woof.core import gfs_v17_bind as B
    from woof.core import ugwpv1_gsldrag as U
    from woof.core.gfs_state import GfsState

    pool = C.load_pool(a.pool)
    t = pool["physics_timestep_initial_air_temperature"]
    nlev, ncol = int(t.shape[0]), int(t.shape[1])
    bind = B.GfsV17Bindings(ncol, nlev, numerics="strict").bindings()
    ctx = G.StepContext(dt=float(pool["timestep_for_physics"]), kdt=int(pool.get("index_of_timestep", 1)),
                        extra={"dtf": float(pool["timestep_for_dynamics"])})
    twins = S.registered_twins(check_pins=True)
    state = GfsState(fields=pool)
    seed, it_slot = 0, 0
    for scheme, it in G.physics_schedule():        # the chained forward up to the slot, and the door's seed for it
        if scheme in twins:
            seed += 1
        if scheme == SLOT:
            it_slot = it
            break
        ctx.iteration = it
        bind[scheme](state, ctx)
        cp.cuda.Device().synchronize()
    seed = seed if a.seed is None else a.seed
    pre = CK.deep_copy(pool)
    post = CK.deep_copy(pre)
    ctx.iteration = it_slot
    bind[SLOT](GfsState(fields=post), ctx)
    cp.cuda.Device().synchronize()
    tw = twins[SLOT]()
    shapes = pool_shapes(pre)
    lay = pool_shapes(post)
    own = shapes.pop("__own__") | lay.pop("__own__")
    shapes.update(lay)
    shapes["__own__"] = own
    snap = snapshot(pre, tw.reads)
    snap.update(forward_record(tw, bind[SLOT]))
    inputs = [n for n in tw.inputs_for(snap) if B.get(pre, n) is not None]
    outputs = [n for n in tw.outputs_for(snap) if B.get(post, n) is not None]
    dtp = float(ctx.dt)
    eps = float(np.finfo(np.float64).eps)
    # the pairs whose tangent cancels its own direction (see the module docstring)
    W, R = U.SLOT_WRITES, U.SLOT_READS
    own_state = {R["u"]: (W["du_gw"], W["du_ngw"]), R["v"]: (W["dv_gw"], W["dv_ngw"]), R["t"]: (W["dt_gw"], W["dt_ngw"])}
    rep = {"pool": a.pool, "columns": ncol, "levels": nlev, "seed": seed, "sizes": list(SIZES),
           "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "pairs": [], "identity": {}}

    # the host build is the forward: its binary64 outputs against the card's, and the card's against binary128
    probe = HP.DragHostProbe(tw._build_twin(snap).drag)
    cols, statics, _ = tw._pack(snap)
    y64 = HP.slot_outputs(probe.values(cols, statics, dtp, precision="binary64"))
    y128 = HP.slot_outputs(probe.values(cols, statics, dtp))
    for o in outputs:
        if o not in y64:
            continue
        g = cp.asnumpy(cp.asarray(B.get(post, o), dtype=cp.float64))
        scale = max(float(np.max(np.abs(g))), 1e-300)
        relq = np.where(y128[o] != 0, np.abs(g - y128[o]) / np.maximum(np.abs(y128[o]), 1e-300), 0.0)
        rep["identity"][o] = {"host_binary64_vs_card_worst_of_field": float(np.max(np.abs(y64[o] - g))) / scale,
                              "card_vs_binary128_worst_of_word": float(np.max(relq)),
                              "card_words_over_1e-6_from_binary128": int(np.sum(relq > 1e-6)), "words": int(g.size)}

    rng = cp.random.default_rng(seed)
    t0 = time.time()
    bad = []
    for name in inputs:
        x = B.get(pre, name)
        v = rng.standard_normal(x.shape) * CK._dir(x)
        d = DerivPool(shapes)
        d(name)[...] = v
        tw.tl(snap, d)
        fd = tw.forward_difference_hp(snap, name, v, SIZES)
        for o in outputs:
            if o not in fd[SIZES[0]]:
                continue                                  # an output the kernels do not form (zeroed by the binding)
            tan = cp.asnumpy(d(o))
            allow = HP.tangent_floor(tan)
            if o in own_state.get(name, ()):
                allow = allow + 8.0 * eps * np.abs(cp.asnumpy(v)) / dtp
            j = HP.judge(tan, fd[SIZES[1]][o], fd[SIZES[0]][o], allowance=allow)
            j.update({"input": name, "output": o, "tl_norm": float(np.sqrt(np.sum(tan * tan))),
                      "own_state_allowance": o in own_state.get(name, ())})
            rep["pairs"].append(j)
            if not j["pass"]:
                bad.append(f"{name} -> {o}: {j['differ_converged']} words where the binary128 forward is smooth and "
                           f"has another derivative, worst {j['worst_relative_gap']:.2e} of the word, "
                           f"{j['share_of_the_pair']:.1e} of the pair ({json.dumps(j['examples'][:1])})")
    rep["wall_s"] = time.time() - t0
    rep["words"] = sum(p["words"] for p in rep["pairs"])
    rep["words_agree"] = sum(p["agree"] for p in rep["pairs"])
    rep["words_switch_inside_the_larger_step"] = sum(p["switch_inside_the_larger_step"] for p in rep["pairs"])
    rep["worst_ratio_minus_1"] = max((abs(p["ratio"] - 1.0) for p in rep["pairs"] if "ratio" in p), default=0.0)
    rep["failures"] = bad
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    print(f"pairs {len(rep['pairs'])}; words {rep['words']}; agree {rep['words_agree']}; a switch inside the 1e-6 step "
          f"{rep['words_switch_inside_the_larger_step']}; worst |ratio - 1| {rep['worst_ratio_minus_1']:.2e}")
    for o, r in rep["identity"].items():
        print(f"  forward {o}: host binary64 vs card {r['host_binary64_vs_card_worst_of_field']:.1e} of the field; "
              f"card words over 1e-6 from binary128: {r['card_words_over_1e-6_from_binary128']} of {r['words']} "
              f"(worst {r['card_vs_binary128_worst_of_word']:.1e})")
    print("VERDICT", "PASS" if not bad else f"FAIL {len(bad)}")
    for b in bad:
        print("  ", b[:500])
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
