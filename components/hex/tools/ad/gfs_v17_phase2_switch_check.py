# SPDX-License-Identifier: Apache-2.0
"""Why the coupled gfs_v17 step's tangent and its nudged forward agree only so far: TEMPO's switches, counted.

  python gfs_v17_phase2_switch_check.py --grid GRID.nc --init INIT.nc --dt 720 --steps 2 --out OUT.json
                                        [--levels 55] [--prec f32] [--sizes 1,0.316,...] [--direction theta|qv]

The operator is the one of gfs_v17_phase2_check.py (the dynamics and phase two: the clamp, the post-RK preparation,
TEMPO, the lagged heating, the recovery).  The tangent is set against the coupled forward run again from nudged
starts along a smooth bubble, twice at every size:

* free: the forward as the forecast runs it.  At every step TEMPO is also run branch-held on the same inputs (the
  base trajectory's logged branches, table bins and substep counts imposed), and the columns whose free result
  differs from the held one in any word are counted: these are the columns that crossed a switch at this size.
* held: the same forward with the branch-held TEMPO result committed (the house's switch treatment; a column whose
  held forward leaves its function's domain takes the free result and is counted).

The derivative each difference is set against is the tangent of the step the starts really took after rounding to
the state's precision (the tangent applied to (x+ - x-) / 2h), so the rounding of a small nudge is not read as an
error of the tangent.  J = <TL dx, x_N> / <TL dx, TL dx>, for the whole state and for each field on its own (each
field's part of TL dx is its weight), with each one's rounding floor beside it.
"""
import argparse
import json
import math
import time

import numpy as np


class Phase2Switch:
    """This gate's wrapper of TempoPhase2.forward: logs the base trajectory's branches, then runs free and held
    TEMPO on every later step's inputs and counts the columns where they differ."""

    def __init__(self, phase2):
        self.orig = phase2.forward
        self.mode = "plain"
        self.logs = []
        self.k = 0
        self.crossed = []
        self.left = []
        self.rel = []
        self.cols = []
        self.rounding = []

    def start(self, mode):
        self.mode, self.k, self.crossed, self.left, self.rel, self.cols = mode, 0, [], [], [], []
        if mode == "log":
            self.logs, self.rounding = [], []

    @staticmethod
    def _compare(free, held):
        """(columns where any word differs, columns whose held result is finite, the largest change of a species
        in each column as a fraction of that species' column maximum)."""
        import cupy as cp
        differ = cp.any(free["theta"].view(cp.uint32) != held["theta"].view(cp.uint32), axis=0)
        finite = cp.all(cp.isfinite(held["theta"]), axis=0)
        worst = cp.zeros(differ.shape, dtype=cp.float64)
        for n in free["species"]:
            a, b = free["species"][n], held["species"][n]
            differ |= cp.any(a.view(cp.uint32) != b.view(cp.uint32), axis=0)
            finite &= cp.all(cp.isfinite(b), axis=0)
            scale = cp.maximum(cp.abs(a).max(axis=0), 1e-30).astype(cp.float64)
            worst = cp.maximum(worst, cp.nan_to_num(cp.abs(a.astype(cp.float64) - b.astype(cp.float64)).max(axis=0)
                                                    / scale, nan=0.0, posinf=0.0))
        return differ, finite, worst

    def __call__(self, theta, pressure, z, w, species, **kw):
        import cupy as cp
        if self.mode == "plain" or kw:
            return self.orig(theta, pressure, z, w, species, **kw)
        if self.mode == "log":
            rec = self.orig(theta, pressure, z, w, species, log_branches=True)
            self.logs.append(rec["logs"])
            # the columns decided by rounding: theta moved by one unit in the last place, either way, and the free
            # result set against the held one
            decided = None
            for way in (np.inf, -np.inf):
                th1 = cp.nextafter(cp.ascontiguousarray(theta, dtype=cp.float32), cp.float32(way))
                d, _, _ = self._compare(self.orig(th1, pressure, z, w, species),
                                        self.orig(th1, pressure, z, w, species, held=rec["logs"]))
                decided = d if decided is None else (decided | d)
            self.rounding.append(cp.asnumpy(cp.nonzero(decided)[0]))
            return rec
        k = self.k
        self.k += 1
        free = self.orig(theta, pressure, z, w, species)
        held = self.orig(theta, pressure, z, w, species, held=self.logs[k])
        names = list(free["species"])
        differ, finite, worst = self._compare(free, held)
        self.crossed.append(int(cp.count_nonzero(differ)))
        self.cols.append([int(c) for c in cp.asnumpy(cp.nonzero(differ)[0])[:64]])
        self.left.append(int(cp.count_nonzero(~finite)))
        # the largest change of any species in a crossing column, as a fraction of that species' column maximum
        self.rel.append(float(worst.max()))
        if self.mode == "free":
            return free
        out = dict(free)
        out["theta"] = cp.where(finite[None, :], held["theta"], free["theta"])
        out["species"] = {n: cp.where(finite[None, :], held["species"][n], free["species"][n]) for n in names}
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--dt", type=float, default=720.0)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--levels", type=int, default=55)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prec", default="f32",
                    help="the dynamics tangent (binary32, the form the step has; the physics is binary64)")
    ap.add_argument("--sizes", default="1,3.16e-1,1e-1,3.16e-2,1e-2,3.16e-3,1e-3,3.16e-4,1e-4")
    ap.add_argument("--direction", default="theta", choices=("theta", "qv"))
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
    sw = Phase2Switch(win.phase2)
    win.phase2.forward = sw
    x0 = E.snapshot_dycore_state(dycore)
    keys = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")
    snames = list(win.scalar_names)
    ncell = int(dycore.atmosphere.state.rho.shape[1])
    R = {"grid": a.grid, "init": a.init, "dt": a.dt, "steps": a.steps, "cells": ncell, "levels": a.levels,
         "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "tangent_precision": a.prec,
         "state_precision": str(np.asarray(x0["rho_theta"]).dtype),
         "operator": "dynamics + phase two (TEMPO, clamp, post-RK preparation, lagged heating, recovery)",
         "build_s": time.time() - t0}

    def mem(what):
        free, total = cp.cuda.runtime.memGetInfo()
        print(f"card {what}: used {(total - free) / 2**20:.0f} MiB", flush=True)

    def forward_from(x, mode="plain"):
        E.restore_dycore_state(dycore, x, rebuild_saved=True)
        sw.start(mode)
        end = win.record_forward(a.steps)
        got = E.snapshot_dycore_state(dycore)
        stats = {"crossed": list(sw.crossed), "left_domain": list(sw.left), "largest_species_change": list(sw.rel),
                 "crossed_columns": list(sw.cols)}
        sw.mode = "plain"
        cp.get_default_memory_pool().free_all_blocks()
        return got, stats

    def words(x, y):
        return int(sum(np.count_nonzero(np.asarray(x[k]).view(np.uint32) != np.asarray(y[k]).view(np.uint32))
                       for k in keys))

    t0 = time.time()
    xN, _ = forward_from(x0)
    R["forward_s"] = time.time() - t0
    t0 = time.time()
    xL, _ = forward_from(x0, "log")
    R["logging_forward_s"] = time.time() - t0
    R["logging_forward_words_differing"] = words(xN, xL)
    R["columns_decided_by_rounding"] = {"what": "theta moved one unit in the last place, either way: the free TEMPO "
                                                "result differs from the branch-held one in some word",
                                        "by_step": [int(c.size) for c in sw.rounding],
                                        "columns_by_step": [[int(v) for v in c[:400]] for c in sw.rounding]}
    print("columns decided by rounding (theta moved one unit in the last place), by step:",
          R["columns_decided_by_rounding"]["by_step"], "of", ncell, flush=True)
    xH, st0 = forward_from(x0, "held")
    R["held_forward_at_base_words_differing"] = words(xN, xH)
    R["held_forward_at_base"] = st0
    print("forward", R["forward_s"], "s; with logs", R["logging_forward_s"], "s; words differing: logging",
          R["logging_forward_words_differing"], "held at the base", R["held_forward_at_base_words_differing"], st0,
          flush=True)
    mem("after the logged forwards")
    xN, _ = forward_from(x0)                     # the plain trajectory is the recorded one for the tangents

    # the direction: a smooth bubble of 600 km about the cloudiest column, every level
    lat = np.asarray(mesh.arrays["latCell"], np.float64)
    lon = np.asarray(mesh.arrays["lonCell"], np.float64)
    sc0 = np.asarray(x0["scalars"], np.float64)
    cond = sum(sc0[snames.index(n)] for n in ("qc", "qr", "qi", "qs", "qg") if n in snames).sum(axis=0)
    c0 = int(np.argmax(cond))
    cosd = np.sin(lat) * np.sin(lat[c0]) + np.cos(lat) * np.cos(lat[c0]) * np.cos(lon - lon[c0])
    bump = np.exp(-(6.371e6 * np.arccos(np.clip(cosd, -1.0, 1.0)) / 6.0e5) ** 2)
    dxb = {k: np.zeros(np.asarray(x0[k]).shape) for k in keys}
    if a.direction == "theta":
        dxb["rho_theta"] = np.asarray(x0["rho_theta"], np.float64) * 1e-3 * bump[None, :]
        R["direction"] = "warm bubble, rho_theta x 1e-3, 600 km about the cloudiest column"
    else:
        iq = snames.index("qv")
        dxb["scalars"][iq] = sc0[iq] * 1e-2 * bump[None, :]
        R["direction"] = "moist bubble, qv carrier x 1e-2, 600 km about the cloudiest column"
    R["center_cell"] = c0

    def tangent(d):
        t = win.run_tl({k: cp.asarray(v) for k, v in d.items()})
        t = {k: cp.asnumpy(cp.asarray(v, dtype=cp.float64)) for k, v in t.items()}
        cp.get_default_memory_pool().free_all_blocks()
        return t

    t0 = time.time()
    tlb = tangent(dxb)
    R["tl_s"] = time.time() - t0
    mem("after the tangent")
    fields = ["rho", "rho_theta", "rho_u", "rho_w"] + snames

    def proj(x):
        out = {k: float(np.sum(np.asarray(x[k], np.float64) * tlb[k])) for k in ("rho", "rho_theta", "rho_u", "rho_w")}
        sc = np.asarray(x["scalars"], np.float64)
        for i, n in enumerate(snames):
            out[n] = float(np.sum(sc[i] * tlb["scalars"][i]))
        return out

    def proj2(x):
        out = {k: float(np.sum((np.asarray(x[k], np.float64) * tlb[k]) ** 2)) for k in ("rho", "rho_theta", "rho_u",
                                                                                         "rho_w")}
        sc = np.asarray(x["scalars"], np.float64)
        for i, n in enumerate(snames):
            out[n] = float(np.sum((sc[i] * tlb["scalars"][i]) ** 2))
        return out

    tt = proj(tlb)
    live = [f for f in fields if tt[f] > 0.0]
    tt_all = math.fsum(tt[f] for f in live)
    eps = float(np.finfo(np.asarray(x0["rho_theta"]).dtype).eps)
    p2 = proj2(xN)
    floor = {f: 8 * eps * math.sqrt(p2[f]) / tt[f] for f in live}
    floor["all"] = 8 * eps * math.sqrt(math.fsum(p2[f] for f in live)) / tt_all
    # the dry state and vapour together (what the doors' measures read), each field weighed by 1 / its mean square
    group = [f for f in ("rho", "rho_theta", "rho_u", "rho_w", "qv") if f in live]

    def mean_square(f):
        arr = np.asarray(xN[f] if f in keys else xN["scalars"][snames.index(f)], np.float64)
        return float(np.mean(arr * arr))

    wg = {f: 1.0 / mean_square(f) for f in group}
    tt_grp = math.fsum(tt[f] * wg[f] for f in group)
    floor["dry_and_vapour"] = 8 * eps * math.sqrt(math.fsum(p2[f] * wg[f] ** 2 for f in group)) / tt_grp
    judged = live + ["all", "dry_and_vapour"]

    def J(x):
        p = proj(x)
        out = {f: p[f] / tt[f] for f in live}
        out["all"] = math.fsum(p[f] for f in live) / tt_all
        out["dry_and_vapour"] = math.fsum(p[f] * wg[f] for f in group) / tt_grp
        return out

    sizes = [float(s) for s in a.sizes.split(",")]
    # the starts each size really takes, and the tangent along them (the base trajectory is the recorded one)
    def start(h, s):
        xs = {k: (np.asarray(x0[k], np.float64) + s * h * dxb[k]).astype(np.asarray(x0[k]).dtype) for k in keys}
        xs.update({k: v for k, v in x0.items() if k not in keys})
        return xs

    dcen = []
    for h in sizes:
        xp_, xm_ = start(h, 1), start(h, -1)
        took = {k: (np.asarray(xp_[k], np.float64) - np.asarray(xm_[k], np.float64)) / (2 * h) for k in keys}
        del xp_, xm_
        dcen.append(J(tangent(took)))
        print(f"h {h:g}: derivative along the step taken, whole state {dcen[-1]['all']:.8f}", flush=True)
    j0 = J(xN)
    rows = []
    curves = {"free": {f: {"jp": [], "jm": []} for f in judged},
              "held": {f: {"jp": [], "jm": []} for f in judged}}
    for i, h in enumerate(sizes):
        row = {"h": h}
        for mode in ("free", "held"):
            st = {}
            for s, key in ((0, "jp"), (1, "jm")):
                x, stats = forward_from(start(h, 1 if s == 0 else -1), mode)
                j = J(x)
                for f in judged:
                    curves[mode][f][key].append(j[f])
                st["plus" if s == 0 else "minus"] = stats
            row[mode] = st
            row[mode + "_ratio"] = {f: (curves[mode][f]["jp"][-1] - curves[mode][f]["jm"][-1]) / (2 * h) / dcen[i][f]
                                    if dcen[i][f] != 0.0 else None for f in judged}
        rows.append(row)
        cf = row["free"]["plus"]["crossed"], row["free"]["minus"]["crossed"]
        print(f"h {h:g}: whole state free ratio {row['free_ratio']['all']:.8f} held ratio "
              f"{row['held_ratio']['all']:.8f}; dry state and vapour free {row['free_ratio']['dry_and_vapour']:.8f} "
              f"held {row['held_ratio']['dry_and_vapour']:.8f}; "
              f"columns crossing a TEMPO switch by step (+h, -h) {cf}; left the held domain "
              f"{row['held']['plus']['left_domain']} {row['held']['minus']['left_domain']}", flush=True)
        print("   by field, |ratio - 1| free / held: " + " ".join(
            f"{f}:{abs(row['free_ratio'][f] - 1):.1e}/{abs(row['held_ratio'][f] - 1):.1e}" for f in live
            if row['free_ratio'][f] is not None), flush=True)
    E.restore_dycore_state(dycore, x0, rebuild_saved=True)
    R["sizes"] = sizes
    R["rows"] = rows
    R["floor"] = floor
    R["derivative_along_step_taken"] = dcen
    verdicts = {}
    for mode in ("free", "held"):
        verdicts[mode] = {}
        for f in judged:
            jp, jm = curves[mode][f]["jp"], curves[mode][f]["jm"]
            dc = [d[f] for d in dcen]
            try:
                res = G.taylor_test(j0[f], jp, jm, sizes, 1.0, floor=floor[f], central_derivatives=dc)
                errs = [abs(r - 1.0) if (r is not None and math.isfinite(r)) else math.inf for r in res.ratios]
                ib = int(np.argmin(errs))
                verdicts[mode][f] = {"outcome": res.outcome, "reason": res.reason, "window": res.window,
                                     "best_err": errs[ib], "best_h": sizes[ib], "ratios": res.ratios,
                                     "slopes": res.slopes, "floor": floor[f]}
            except Exception as error:                          # a gate's own refusal is a result
                verdicts[mode][f] = {"outcome": "not judged", "reason": str(error)}
        for f in ("all", "dry_and_vapour"):
            v = verdicts[mode][f]
            print(f"{f}, {mode}: {v.get('outcome')} ({v.get('reason')}); best |ratio - 1| {v.get('best_err')} at "
                  f"h {v.get('best_h')}; window {v.get('window')}", flush=True)
    print("by field: rounding floor of J (divide by h for the error it allows), then |ratio - 1| by size, free | held")
    for f in judged:
        fr = " ".join("%.1e" % abs(r[f] - 1.0) if r[f] is not None else "-" for r in (w["free_ratio"] for w in rows))
        he = " ".join("%.1e" % abs(r[f] - 1.0) if r[f] is not None else "-" for r in (w["held_ratio"] for w in rows))
        print(f"  {f}: floor {floor[f]:.1e} | {fr} | {he}", flush=True)
    R["verdicts"] = verdicts
    with open(a.out, "w") as fh:
        json.dump(R, fh, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
