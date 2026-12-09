#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The compiled reverse's gradient against centred finite differences of the forward, state block by state block.

The adjoint-test door checks the reverse against the compiled tangent (a dot test). This checks it against the
forward itself: J is the door's sensitivity metric (the mean of theta_m or rho_theta over a region and levels after
the steps). For each state block (rho, rho_theta, rho_u, rho_w, scalars) and for all of them at once, a random
direction d (each word its block's standard deviation times a normal number; moisture only where it is above 1e-5 and
in proportion to it, as adjoint-test), and for each EPS:

    FD = (J(x + EPS d) - J(x - EPS d)) / (2 EPS)        AD = <dJ/dx, d>        ratio = AD / FD

The gradient is the step-checkpointed reverse (``run_dycore_revolve_adjoint``: one step's tape at a time), so a long
window fits the card. The forward is the forecast's own binary32 step, so at a small EPS the difference of J holds
binary32 rounding of the forward; the three EPS show where truncation (large EPS) and rounding (small EPS) part.

    python tools/ad/compiled_reverse_fd_check.py --grid G.grid.nc --init init.nc --out DIR --minutes 15 \
        [--dt 60] [--levels 45] [--dycore-kernels stock|hoisted] [--precision f32] [--grad-prec f32] \
        [--eps 1e-2,1e-3,1e-4] [--metric theta_m] [--circle 40,-100,1500] [--metric-levels 1-10] [--seed 1]

Writes ``fd.json`` in DIR (every number) and prints one line a block and EPS. A size whose perturbed forward the
engine refuses (its validation flag, a FloatingPointError) or whose J is not finite is kept as a refused row with the
engine's words, and the other sizes still run: on some starts the largest default size is past what the forward
survives (on a 120 km start of 2026-12-08, eps 1e-2 on rho left 21,105 non-finite cells within two steps), and the
tool then stopped in a traceback with no fd.json. The global dry dynamical core step of ``--reverse compiled``; a
limited-area mesh is refused as the door refuses it.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

KEYS = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--grid", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--dt", type=float, default=60.0)
    ap.add_argument("--levels", type=int, default=45)
    ap.add_argument("--dycore-kernels", choices=("stock", "hoisted"), default="stock")
    ap.add_argument("--precision", choices=("f32", "f64"), default="f32")
    ap.add_argument("--grad-prec", choices=("f32", "f64"), default="f32")
    ap.add_argument("--eps", default="1e-2,1e-3,1e-4")
    ap.add_argument("--metric", choices=("theta_m", "rho_theta"), default="theta_m")
    ap.add_argument("--circle", default="40,-100,1500")
    ap.add_argument("--metric-levels", default="1-10")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    import numpy as np
    import cupy as cp
    from woof.hex import ad_doors as d
    from woof.hex.ad.compiled import door as cd
    from woof.hex.ad.compiled import engine as E

    t0 = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    found = cd._limited_area(a.grid) or cd._limited_area(a.init)
    if found:
        raise SystemExit(f"{a.grid}: a limited-area mesh; the compiled reverse is the global dry dynamical core step")
    steps = max(1, int(round(a.minutes * 60.0 / a.dt)))
    eps_list = [float(e) for e in a.eps.split(",") if e.strip()]
    ns = argparse.Namespace(grid=a.grid, init=a.init, dt=a.dt, dycore_levels=a.levels, steps=steps)
    dycore, cache, base, dt, levels = cd._build(ns)
    geometry = cd._geometry(dycore, a.grid)
    cells, where = d.select_cells(geometry, None, a.circle)
    levs = d.parse_levels(a.metric_levels, levels)
    mask = np.zeros(base["rho"].shape, dtype=np.float64)
    mask[np.ix_(levs, cells)] = 1.0 / float(len(cells) * len(levs))

    def J_of(snap: dict) -> tuple[float, dict]:
        E.restore_dycore_state(dycore, snap, rebuild_saved=True)
        for _ in range(steps):
            res = dycore.step_device()
            dycore.atmosphere = res.atmosphere
        cp.cuda.Stream.null.synchronize()
        st = dycore.atmosphere.state
        rho = cp.asnumpy(st.rho).astype(np.float64)
        rt = cp.asnumpy(st.rho_theta).astype(np.float64)
        if a.metric == "rho_theta":
            return float(np.sum(mask * rt)), {"rho_theta": mask}
        return float(np.sum(mask * rt / rho)), {"rho_theta": mask / rho, "rho": -mask * rt / (rho * rho)}

    t1 = time.monotonic()
    J0, seed_end = J_of(base)
    t_fwd = time.monotonic() - t1
    seed = {k: np.zeros(base[k].shape, dtype=np.float64) for k in KEYS}
    seed.update(seed_end)
    t1 = time.monotonic()
    grads, info = E.run_dycore_revolve_adjoint(dycore, cache, base, steps, seed, precision=a.precision,
                                               grad_precision=a.grad_prec, use_fast_gather=True,
                                               dycore_kernels=a.dycore_kernels)
    t_ad = time.monotonic() - t1
    n_nan = int(info["n_nan"])

    rng = np.random.default_rng(20261207 + a.seed)
    dirs = {}
    for k in KEYS:
        x = base[k].astype(np.float64)
        if k == "scalars":
            dirs[k] = rng.standard_normal(x.shape) * np.maximum(x, 0.0) * (x > 1e-5)
        else:
            dirs[k] = rng.standard_normal(x.shape) * max(float(np.std(x)), 1e-4)
    blocks = [(k, (k,)) for k in KEYS] + [("all", KEYS)]
    rows = []
    for name, ks in blocks:
        ad = sum(float(np.sum(grads[k] * dirs[k])) for k in ks)
        for eps in eps_list:
            snaps = []
            for sign in (1.0, -1.0):
                s = dict(base)
                for k in ks:
                    s[k] = (base[k].astype(np.float64) + sign * eps * dirs[k]).astype(base[k].dtype)
                snaps.append(s)
            try:
                jp, _ = J_of(snaps[0])
                jm, _ = J_of(snaps[1])
                if not (math.isfinite(jp) and math.isfinite(jm)):
                    raise FloatingPointError(f"J is not finite (J+ {jp!r}, J- {jm!r})")
            except FloatingPointError as error:
                why = str(error)
                rows.append({"block": name, "eps": eps, "refused": why, "ad": ad})
                print(f"  {name:9s} eps {eps:7.0e}: refused by the forward ({why[:160]})", flush=True)
                continue
            fd = (jp - jm) / (2.0 * eps)
            ratio = ad / fd if fd != 0.0 else math.inf
            rel = abs(ad - fd) / max(abs(fd), 1e-300)
            rows.append({"block": name, "eps": eps, "J_plus": jp, "J_minus": jm, "fd": fd, "ad": ad,
                         "ratio": ratio, "rel_err": rel})
            print(f"  {name:9s} eps {eps:7.0e}: FD {fd: .6e}  AD {ad: .6e}  AD/FD {ratio:.6f}  rel {rel:.3e}",
                  flush=True)
    doc = {"tool": "compiled_reverse_fd_check", "grid": a.grid, "init": a.init, "cells": int(dycore.ncells),
           "levels": levels, "dt_s": dt, "steps": steps, "minutes": steps * dt / 60.0,
           "dycore_kernels": a.dycore_kernels, "precision": a.precision, "grad_precision": a.grad_prec,
           "metric": a.metric, "region": where, "metric_levels": [k + 1 for k in levs], "J": J0,
           "n_nan": n_nan, "hoisted_hits": info.get("hoisted_hits", 0),
           "refused_rows": sum(1 for r in rows if "refused" in r), "rows": rows,
           "forward_s": round(t_fwd, 2), "adjoint_s": round(t_ad, 2), "wall_s": round(time.monotonic() - t0, 2),
           "card_peak_pool_bytes": int(cp.get_default_memory_pool().total_bytes())}
    (a.out / "fd.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"fd check: {a.dycore_kernels}, {doc['cells']} cells, {levels} levels, dt {dt:g} s, {steps} steps "
          f"({doc['minutes']:g} min), J = {J0:.10e}, NaN {n_nan}, {doc['refused_rows']} row(s) refused by the "
          f"forward; forward {t_fwd:.1f} s, adjoint {t_ad:.1f} s -> "
          f"{a.out / 'fd.json'}", flush=True)
    return 0 if n_nan == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
