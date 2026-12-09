#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""How far the drag and photochemistry tangents hold for analysis-increment-sized perturbations (binary64).

    python tools/ad/gfsv17_drag_photochem/check_validity.py --deck DECK.npz --dumps DIR --out receipt.json [--dt 360]

Scheme-only column integrations on real 60 km columns, the rest of the model frozen: the state is stepped
x(n+1) = x(n) + dt * tendency(x(n)) by the scheme alone, the tangent by dx(n+1) = dx(n) + dt * TL(x(n)) dx(n),
for one step, 1 h and 3 h at the gfs_v17 60 km step (360 s).  The tangent's evolution is compared, field by field,
with the difference of two nonlinear runs started 1 K, 1 m/s and 1 g/kg apart (q capped at the column's own q;
ozone 10 %): correlation and amplitude ratio |TL| / |NL - NL0|.  A whole-model 1 h / 3 h validity needs the
whole-step tangent (woof.ad.gfs_v17.step); this receipt is the scheme's own share of it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))


def stats(tl, nl):
    import cupy as cp
    a, b = tl.ravel(), nl.ravel()
    na, nb = float(cp.sqrt(cp.sum(a * a))), float(cp.sqrt(cp.sum(b * b)))
    if na == 0.0 or nb == 0.0:
        return {"corr": None, "amp": None, "norm_nl": nb, "norm_tl": na}
    return {"corr": float(cp.sum(a * b)) / (na * nb), "amp": na / nb, "norm_nl": nb}


def drag_validity(deck, dt, seed, *, held_orographic: bool = False):
    import cupy as cp
    from woof.core import ugwpv1_gsldrag as m
    from woof.ad.gfsv17_drag_photochem.drag import GfsV17DragTwin
    z = dict(np.load(deck, allow_pickle=True))
    nc = z["u"].shape[1]
    s = m.GfsV17DragSettings.for_mesh(float(np.sqrt(np.mean(z["area"]))))
    drag = m.GfsV17Drag(z["zu"], s, precision="double", threads=nc)
    twin = GfsV17DragTwin(drag, chunk=1 << 20, held_orographic=held_orographic)
    cols = {k: cp.asarray(z[k]) for k in m.MASS_FIELDS + m.INTERFACE_FIELDS + m.SURFACE_FIELDS + ("kpbl", "vtype")}
    stat = {k: cp.asarray(z[k]) for k in m.STATIC_FIELDS + m.STATIC_PLANES}
    rng = np.random.default_rng(seed)
    q = cols["q"]
    L = q.shape[0]

    def smooth(a, width=4.0):
        # vertically correlated (Gaussian over ~width levels), renormalised to unit standard deviation
        k = np.arange(L)
        K = np.exp(-0.5 * ((k[:, None] - k[None, :]) / width) ** 2)
        b = K @ a
        return b / b.std()
    out = {}
    for kind in ("white", "smooth"):
        for amp in (1.0, 0.1):
            raw = {f: rng.standard_normal(z["u"].shape) for f in ("u", "v", "t", "q")}
            if kind == "smooth":
                raw = {f: smooth(v) for f, v in raw.items()}
            pert = {"u": amp * cp.asarray(raw["u"]), "v": amp * cp.asarray(raw["v"]), "t": amp * cp.asarray(raw["t"]),
                    "q": amp * cp.asarray(raw["q"]) * cp.minimum(1e-3, 0.5 * q)}
            key = f"{kind}_x{amp:g}"
            out[key] = {}
            for label, nsteps in (("one_step", 1), ("1h", int(round(3600 / dt))), ("3h", int(round(10800 / dt)))):
                xb = {k: v.copy() for k, v in cols.items()}
                xp = {k: v.copy() for k, v in cols.items()}
                for k in pert:
                    xp[k] = xp[k] + pert[k]
                dx = {k: v.copy() for k, v in pert.items()}
                comp = {}
                for _ in range(nsteps):
                    ob = drag.run(xb, stat, dtp=dt)
                    op = drag.run(xp, stat, dtp=dt)
                    _, dt_ = twin.tl(xb, stat, dt, dx)
                    for f, tk in (("u", "du"), ("v", "dv"), ("t", "dt")):
                        for part in ("_oro", "_ngw"):
                            c = comp.setdefault(f + part, [0, 0])
                            c[0] = c[0] + dt * dt_[tk + part]
                            c[1] = c[1] + dt * (op[tk + part] - ob[tk + part])
                        xb[f] = xb[f] + dt * (ob[tk + "_oro"] + ob[tk + "_ngw"])
                        xp[f] = xp[f] + dt * (op[tk + "_oro"] + op[tk + "_ngw"])
                        dx[f] = dx[f] + dt * (dt_[tk + "_oro"] + dt_[tk + "_ngw"])
                res = {f: stats(dx[f] - pert[f], (xp[f] - xb[f]) - pert[f]) for f in ("u", "v", "t")}
                res["by_part_accumulated"] = {k: stats(v[0], v[1]) for k, v in comp.items()}
                out[key][label] = {"steps": nsteps, **res}
                print("drag", key, label, json.dumps({f: res[f] for f in ("u", "v", "t")}), flush=True)
                print("   parts", json.dumps({k: (v["corr"], v["amp"]) for k, v in res["by_part_accumulated"].items()}),
                      flush=True)
    return out


def photochem_validity(dumps, dt, seed):
    import cupy as cp
    from tools.gfs_v17_bind.harness import load_nc
    from woof.core import gfs_v17_bind as V
    from woof.core.gfs_photochem import GfsPhotochemistry
    from woof.ad.gfsv17_drag_photochem.photochem import GfsPhotochemTwin
    pool = load_nc(os.path.join(dumps, "00_pool_before_get_prs_fv3.nc"), cp)
    ntoz = int(V.scalar(pool, "index_of_ozone_mixing_ratio_in_tracer_concentration_array")) - 1
    ntqv = int(V.scalar(pool, "index_of_specific_humidity_in_tracer_concentration_array")) - 1
    from woof.core.gfs_v17_bind import start_time_from_iso
    start = start_time_from_iso(cp.asnumpy(cp.asarray(pool["date_and_time_at_model_initialization_in_iso_order"])))
    pc = GfsPhotochemistry(latitude_deg=V.get(pool, "latitude_in_degree"), start_time=start,
                           ozone=True, h2o=True, precision="double")
    twin = GfsPhotochemTwin(pc)
    tr = V.get(pool, "tracer_concentration")
    x0 = {"p": cp.array(V.get(pool, "air_pressure")), "t": cp.array(V.get(pool, "air_temperature")),
          "oz": cp.array(tr[ntoz]), "q": cp.array(tr[ntqv])}
    prsi = V.get(pool, "air_pressure_at_interface")
    x0["dp"] = cp.array(prsi[:-1] - prsi[1:])
    el0 = float(V.scalar(pool, "forecast_time")) * 3600.0
    rng = np.random.default_rng(seed)
    pert = {"t": cp.asarray(rng.standard_normal(x0["t"].shape)),
            "oz": 0.1 * x0["oz"] * cp.asarray(rng.standard_normal(x0["t"].shape)),
            "q": cp.asarray(rng.standard_normal(x0["t"].shape)) * cp.minimum(1e-3, 0.5 * x0["q"])}
    out = {}
    for label, nsteps in (("one_step", 1), ("1h", int(round(3600 / dt))), ("3h", int(round(10800 / dt)))):
        xb = {k: v.copy() for k, v in x0.items()}
        xp = {k: v.copy() for k, v in x0.items()}
        for k in pert:
            xp[k] = xp[k] + pert[k]
        dx = {k: cp.zeros_like(v) for k, v in x0.items()}
        for k in pert:
            dx[k] = pert[k].copy()
        for n in range(nsteps):
            el = el0 + n * dt
            yb, d = twin.tl(xb, dt, el, dx)
            yp, _ = twin.tl(xp, dt, el, {})
            for f, tk in (("oz", "ten_oz"), ("q", "ten_q")):
                xb[f] = xb[f] + dt * yb[tk]
                xp[f] = xp[f] + dt * yp[tk]
                dx[f] = dx[f] + dt * d[tk]
        res = {f: stats(dx[f] - pert[f], (xp[f] - xb[f]) - pert[f]) for f in ("oz", "q")}
        out[label] = {"steps": nsteps, **res}
        print("photochem", label, json.dumps(res), flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", required=True)
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dt", type=float, default=360.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--held-orographic", action="store_true", help="zero GSL orographic drag tangent/adjoint")
    a = ap.parse_args(argv)
    rec = {"dt": a.dt, "held_orographic": bool(a.held_orographic),
           "drag": drag_validity(a.deck, a.dt, a.seed, held_orographic=a.held_orographic),
           "photochem": photochem_validity(a.dumps, a.dt, a.seed)}
    with open(a.out, "w") as fh:
        json.dump(rec, fh, indent=1)


if __name__ == "__main__":
    main()
