# SPDX-License-Identifier: Apache-2.0
"""Gates of TEMPO in the coupled gfs_v17 step (woof.hex.ad.gfs_v17_coupled phase two) on a real global mesh.

  python gfs_v17_phase2_check.py --grid GRID.nc --init INIT.nc --dt 720 --steps 2 --out OUT.json [--levels 55]

The coupled operator is run with the dynamics and phase two only (the phase-one physics group is gated scheme by
scheme elsewhere; ``slots=()`` with ``allow_partial_slots_for_gate=True`` is this gate's own word), so what is
measured is TEMPO's place in the step: the clamp, the post-RK preparation, TEMPO, the lagged heating into the next
step's dynamics, and the recovery.

* replay: phase two run again from each step's post-dynamics snapshot (the point the tangent and adjoint linearise
  about) gives the next step's start state bit for bit;
* dot: <TL dx, w> against <dx, AD w> over the whole state after ``--steps`` steps (binary64 tangent and adjoint);
* zero: a zero direction gives exactly zero;
* tangent against the coupled forward run again from nudged starts, J = <w, x_N>, central differences over the
  house sizes, classified by woof.ad.gates.taylor_test; and the same tangent with phase two removed, to show
  how much of J's change TEMPO carries.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--dt", type=float, default=720.0)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--levels", type=int, default=55)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prec", default="f32", help="the dynamics' tangent and adjoint (the physics is binary64)")
    ap.add_argument("--ad-vram-gib", type=float, default=None,
                    help="card memory the dynamics' adjoint engine may hold before it moves tape to the host")
    ap.add_argument("--sizes", default="1e-1,3.16e-2,1e-2,3.16e-3,1e-3,3.16e-4,1e-4,3.16e-5,1e-5")
    a = ap.parse_args()
    import cupy as cp
    from woof.ad import gates as G
    from woof.hex.ad import gfs_v17_coupled as C
    from woof.hex.ad.compiled import engine as E

    t0 = time.time()
    dycore, mesh, pg, prg, names = C.build_column_coupled_dycore(a.grid, a.init, n_levels=a.levels, dt=a.dt)
    op = C.StepPhysicsOperator(slots=(), allow_partial_slots_for_gate=True, include_radiation=False,
                               include_microphysics=True)
    win = C.CoupledGfsV17Adjoint(dycore, pg, prg, names, op, dt=a.dt, prec=a.prec)
    if a.ad_vram_gib:
        m = dycore.atmosphere.mesh

        def _ad_engine():
            return E.NativeCompiledAdjointEngine(
                use_fast_gather=True, max_vram_bytes=int(a.ad_vram_gib * 1024**3), cells_on_edge=m.cells_on_edge,
                edges_on_cell=m.edges_on_cell, n_edges_on_cell=m.n_edges_on_cell,
                max_edges=int(m.edges_on_cell.shape[1]), edges_on_vertex=m.edges_on_vertex,
                vertex_degree=int(m.edges_on_vertex.shape[1]), precision=win.prec)
        win._new_ad_engine = _ad_engine
    x0 = E.snapshot_dycore_state(dycore)
    R = {"grid": a.grid, "init": a.init, "dt": a.dt, "steps": a.steps, "cells": int(dycore.atmosphere.state.rho.shape[1]),
         "levels": a.levels, "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
         "operator": "dynamics + phase two (TEMPO, clamp, post-RK preparation, lagged heating, recovery); "
                     "phase-one physics not in this gate", "build_s": time.time() - t0}
    keys = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")

    def mem(what):
        free, total = cp.cuda.runtime.memGetInfo()
        pool = cp.get_default_memory_pool()
        print(f"card {what}: used {(total - free) / 2**20:.0f} MiB, pool used {pool.used_bytes() / 2**20:.0f} MiB, "
              f"pool held {pool.total_bytes() / 2**20:.0f} MiB", flush=True)

    def forward_from(x):
        E.restore_dycore_state(dycore, x, rebuild_saved=True)
        win.record_forward(a.steps)
        return E.snapshot_dycore_state(dycore)

    t0 = time.time()
    xN = forward_from(x0)
    R["forward_s"] = time.time() - t0
    print("forward", R["forward_s"], flush=True)

    # replay: phase two again from each post-dynamics snapshot
    rep = []
    for k in range(a.steps):
        E.restore_dycore_state(dycore, win.mid_snaps[k], rebuild_saved=False)
        rate, _ = win._phase2_forward(win.obs_cache)
        got = E.snapshot_dycore_state(dycore)
        want = win.state_snaps[k + 1] if k + 1 < a.steps else xN
        d = {key: int(np.count_nonzero(got[key].view(np.uint32) != want[key].view(np.uint32))) for key in keys}
        dr = int(cp.count_nonzero(rate.view(cp.uint32) != win.lagged_out[k].view(cp.uint32)))
        rep.append({"step": k, "words_differing": d, "lagged_rate_words_differing": dr})
    R["replay"] = rep
    print("replay", rep, flush=True)
    # TEMPO's own forward against the forecast's TempoRuntime.step, on the last post-dynamics state
    E.restore_dycore_state(dycore, win.mid_snaps[-1], rebuild_saved=False)
    prepared, species, _ = win._phase2_inputs(win.obs_cache)
    r1 = win.phase2.forward(prepared.th_p, prepared.pres_p, prepared.z_p, prepared.w_p, species)
    r2 = win.phase2.forward_runtime(prepared.th_p, prepared.pres_p, prepared.z_p, prepared.w_p, species)
    g1 = int(cp.count_nonzero(r1["theta"].view(cp.uint32) != r2["theta"].view(cp.uint32)))
    g1 += sum(int(cp.count_nonzero(r1["species"][k].view(cp.uint32) != r2["species"][k].view(cp.uint32)))
              for k in r1["species"])
    R["tempo_twin_primal_vs_runtime_words_differing"] = g1
    print("G1 phase-two TEMPO twin vs runtime: words differing", g1, flush=True)
    E.restore_dycore_state(dycore, x0, rebuild_saved=True)
    win.record_forward(a.steps)
    cp.get_default_memory_pool().free_all_blocks()

    rng = np.random.default_rng(11)

    def direction():
        d = {}
        for key in keys:
            arr = np.asarray(x0[key], dtype=np.float64)
            if key in ("rho_theta",):
                d[key] = rng.standard_normal(arr.shape) * np.abs(arr) * 1e-3
            elif key == "scalars":
                d[key] = rng.standard_normal(arr.shape) * np.abs(arr) * 1e-1
            else:
                d[key] = np.zeros(arr.shape)
        return d

    dx = direction()
    mem("before the tangent")
    t0 = time.time()
    tl = win.run_tl({k: cp.asarray(v) for k, v in dx.items()})
    R["tl_s"] = time.time() - t0
    tl = {k: cp.asnumpy(v) for k, v in tl.items()}
    cp.get_default_memory_pool().free_all_blocks()
    mem("after the tangent")
    w = {k: rng.standard_normal(np.asarray(xN[k]).shape) / (np.sqrt(np.mean(np.asarray(xN[k], np.float64) ** 2)) + 1e-30)
         for k in keys}
    t0 = time.time()
    ad = win.run_ad({k: cp.asarray(v) for k, v in w.items()})
    R["ad_s"] = time.time() - t0
    ad = {k: cp.asnumpy(v) for k, v in ad.items()}
    cp.get_default_memory_pool().free_all_blocks()
    mem("after the adjoint")
    lhs = math.fsum(float(cp.sum(cp.asarray(tl[k], dtype=cp.float64) * cp.asarray(w[k]))) for k in keys)
    rhs = math.fsum(float(cp.sum(cp.asarray(dx[k]) * cp.asarray(ad[k], dtype=cp.float64))) for k in keys)
    terms = math.fsum(float(cp.sum(cp.abs(cp.asarray(tl[k], dtype=cp.float64) * cp.asarray(w[k])))) for k in keys)
    R["dot_random"] = {**G.dot_test(lhs, rhs, "float64" if a.prec == "f64" else "float32"),
                       "relative_to_summed_terms": abs(lhs - rhs) / max(terms, 1e-300)}
    print("dot (random weights)", R["dot_random"], flush=True)
    # the sum-of-squares form (w = TL dx over the whole state): no cancellation on the left
    ad2 = win.run_ad({k: cp.asarray(tl[k], dtype=cp.float64) for k in keys})
    ad2 = {k: cp.asnumpy(v) for k, v in ad2.items()}
    cp.get_default_memory_pool().free_all_blocks()
    l2 = math.fsum(float(np.sum(np.asarray(tl[k], np.float64) ** 2)) for k in keys)
    r2 = math.fsum(float(np.sum(dx[k] * np.asarray(ad2[k], np.float64))) for k in keys)
    R["dot"] = G.dot_test(l2, r2, "float64" if a.prec == "f64" else "float32")
    print("dot (sum of squares)", R["dot"], flush=True)
    z = win.run_tl({k: cp.zeros(np.asarray(x0[k]).shape) for k in keys})
    R["zero_tl_nonzero_words"] = int(sum(int(cp.count_nonzero(z[k])) for k in keys))
    print("zero", R["zero_tl_nonzero_words"], flush=True)

    # tangent against the coupled forward from nudged starts along a smooth warm bubble (rho_theta, 1e-3 of itself,
    # Gaussian of 600 km about the cloudiest column, every level), J = <TL dx, x_N(h)> / <TL dx, TL dx> (slope 1)
    lat = np.asarray(mesh.arrays["latCell"], np.float64)
    lon = np.asarray(mesh.arrays["lonCell"], np.float64)
    sc0 = np.asarray(x0["scalars"], np.float64)
    names = list(win.scalar_names)
    cond = sum(sc0[names.index(n)] for n in ("qc", "qr", "qi", "qs", "qg") if n in names).sum(axis=0)
    c0 = int(np.argmax(cond))
    cosd = np.sin(lat) * np.sin(lat[c0]) + np.cos(lat) * np.cos(lat[c0]) * np.cos(lon - lon[c0])
    dist = 6.371e6 * np.arccos(np.clip(cosd, -1.0, 1.0))
    bump = np.exp(-(dist / 6.0e5) ** 2)
    dxb = {k: np.zeros(np.asarray(x0[k]).shape) for k in keys}
    dxb["rho_theta"] = np.asarray(x0["rho_theta"], np.float64) * 1e-3 * bump[None, :]
    tlb = win.run_tl({k: cp.asarray(v) for k, v in dxb.items()})
    tlb = {k: cp.asnumpy(cp.asarray(v, dtype=cp.float64)) for k, v in tlb.items()}
    tt = sum(float(np.sum(tlb[k] ** 2)) for k in keys)

    def J(x):
        return sum(float(np.sum(np.asarray(x[k], np.float64) * tlb[k])) for k in keys) / tt

    sizes = [float(s) for s in a.sizes.split(",")]
    j0 = J(xN)
    jp, jm = [], []
    for h in sizes:
        for s, lst in ((1, jp), (-1, jm)):
            xs = {k: (np.asarray(x0[k], np.float64) + s * h * dxb[k]).astype(np.asarray(x0[k]).dtype) for k in keys}
            xs.update({k: v for k, v in x0.items() if k not in keys})
            lst.append(J(forward_from(xs)))
        print(f"h {h:g}: ratio {((jp[-1] - jm[-1]) / (2 * h)):.8f}", flush=True)
    E.restore_dycore_state(dycore, x0, rebuild_saved=True)
    floor = 8 * np.finfo(np.float32).eps * math.sqrt(sum(float(np.sum((np.asarray(xN[k], np.float64) * tlb[k]) ** 2))
                                                         for k in keys)) / tt
    res = G.taylor_test(j0, jp, jm, sizes, 1.0, floor=floor)
    ratios = [(p - m) / (2 * h) for p, m, h in zip(jp, jm, sizes)]
    errs = [abs(r - 1.0) for r in ratios]
    R["fd"] = {"direction": "warm bubble, rho_theta x 1e-3, 600 km about the cloudiest column", "center_cell": c0,
               "sizes": sizes, "ratios": ratios, "best_err": min(errs), "best_h": sizes[int(np.argmin(errs))],
               "door_bar_whole_forecast": 1e-2, "g3": res.as_dict()}
    print("G3", res.outcome, res.reason, "best |r-1|", min(errs), flush=True)

    # how much of the tangent TEMPO carries: the same direction with phase two off
    win.phase2, saved = None, win.phase2
    E.restore_dycore_state(dycore, x0, rebuild_saved=True)
    win.record_forward(a.steps)
    tl_off = win.run_tl({k: cp.asarray(v) for k, v in dxb.items()})
    win.phase2 = saved
    diff = sum(float(np.sum((cp.asnumpy(cp.asarray(tl_off[k], dtype=cp.float64)) - tlb[k]) ** 2)) for k in keys)
    R["tangent_change_from_phase_two_rel"] = (diff / tt) ** 0.5
    print("|TL with phase two - TL without| / |TL with|", R["tangent_change_from_phase_two_rel"], flush=True)
    with open(a.out, "w") as fh:
        json.dump(R, fh, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
