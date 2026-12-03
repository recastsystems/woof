#!/usr/bin/env python3
"""How far the GFS v17 Noah-MP tangent-linear holds over real land: 1 step, 1 h and 3 h at 360 s.

    python tools/ad/gfsv17/noahmp_twin_validity.py COLUMNS.nc --out VALIDITY.json [--steps 30]

The land model alone (noahmpdrv_run, strict binary64), forced by the columns file's own atmosphere, radiation and
precipitation held at their values for the window (the land runs as in an offline land analysis: the atmosphere
does not answer back; the coupled step is the whole-step twin's).  Every in-out argument of noahmpdrv_run is
carried call to call as the forward leaves it.

Perturbations of analysis-increment size:
  T    +1 K on every land temperature (tskin, tsurf, soil 1-4, ground, canopy, canopy air, snow layers)
  Q    +1 g/kg on the air's specific humidity q1 (held over the window)
  UV   +1 m/s on the zonal wind u1 (wind speed moved with it; held)
  SM   +0.02 m3/m3 on total and liquid soil moisture, every layer
For each, the difference of two nonlinear runs (x + dx against x) beside the tangent-linear run along the base
trajectory, by field, after 1, 10 and 30 calls: correlation over the land columns and the amplitude ratio
||TL|| / ||NL difference|| (1 is perfect).

Each call, the share of land columns ON A SWITCH for a combined direction (all four perturbations at once, each at
a fraction f of its size): the one-sided finite differences of the forward disagree, the centred ones at f and f/2
disagree, or the tangent-linear is not the same function at x +- f/2 (adjoint guide exact-against-held.md: the
linearisation holds the trajectory's branch; these are the columns where that matters).  f = 1e-4 and 1e-2.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

EPS = np.finfo(np.float64).eps
FIELDS = [("tskin", None), ("stc", 0), ("stc", 1), ("stc", 2), ("stc", 3), ("smc", 0), ("smc", 1), ("smc", 2),
          ("smc", 3), ("slc", 0), ("hflx", None), ("evap", None), ("gflux", None), ("t2mmp", None), ("q2mp", None),
          ("ustar1", None), ("cm", None), ("ch", None), ("tgxy", None), ("tvxy", None), ("weasd", None),
          ("snwdph", None), ("canopy", None), ("ep", None)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("columns")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--report", default="1,10,30")
    ap.add_argument("--held-phase-change", action="store_true",
                    help="opt-in held_phase_change regularization (-DNOAHMP_HELD_PHASE_CHANGE=1)")
    ap.add_argument("--skip-switch-share", action="store_true",
                    help="skip per-call finite-difference switch_share diagnostics")
    a = ap.parse_args()
    import cupy as cp
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("chk", Path(__file__).with_name("noahmp_twin_check.py"))
    chk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chk)
    from woof.core.noahmp_gfs import NoahmpGFS
    from woof.ad.gfsv17.noahmp import NoahmpGFSTwin
    twin = NoahmpGFSTwin(held_phase_change=a.held_phase_change)
    host, sc, n, classes = chk.load_columns([a.columns], twin.layout)
    sc.setdefault("itime", 1)
    for k in ("thsfc_loc", "cpllnd", "cpllnd2atm", "do_mynnsfclay"):
        sc.setdefault(k, k == "thsfc_loc")
    ext = dict(twin.fwd.STATE_FIELDS, albedo_direct_snow_ccpp=2, albedo_diffuse_snow_ccpp=2)
    for f in twin.layout["drv_args"]:
        if f["kind"] == "array" and f["name"] not in host:
            host[f["name"]] = np.zeros((n,) if f["rank"] == 1 else (ext[f["name"]], n), np.float64)
    run = host["dry"].astype(bool) & host["flag_iter"].astype(bool)
    io = [k for k in twin.active_inout if k not in chk.UNDEFINED_OUTPUTS]
    fw = NoahmpGFS("f64")
    report = {int(x) for x in a.report.split(",")}

    def fwd(state):
        fw.bind(state, sc, n)
        fw.launch()
        return state

    def dev(h):
        return {k: cp.asarray(v.copy()) for k, v in h.items()}

    u, v = host["u1"], host["v1"]
    spd = np.maximum(np.sqrt(u * u + v * v), 1e-6)
    temps = ["tskin", "tsurf", "stc", "tgxy", "tvxy", "tahxy", "tsnoxy"]
    pert = {
        "T": {k: np.ones_like(host[k]) for k in temps},
        "Q": {"q1": np.full(n, 1e-3)},
        "UV": {"u1": np.ones(n), "wind": u / spd},
        "SM": {"smc": np.full_like(host["smc"], 0.02), "slc": np.full_like(host["slc"], 0.02)},
    }
    R = {"columns": a.columns, "land_columns": int(run.sum()), "steps": a.steps, "dt": sc["delt"],
         "card": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
         "held_phase_change": bool(a.held_phase_change), "perturbations": {}, "switch_share": []}

    # ---- base trajectory, with the per-call switch share ------------------------------------------------------
    comb = {}
    for p in pert.values():
        comb.update(p)
    rng = np.random.default_rng(7)
    sgn = {k: rng.choice([-1.0, 1.0], size=host[k].shape) for k in comb}
    traj = [dev(host)]
    t0 = time.time()
    for s in range(a.steps):
        x = traj[-1]
        if a.skip_switch_share:
            traj.append(fwd({k: w.copy() for k, w in x.items()}))
            continue
        row = {"call": s + 1}
        for f in (1e-4, 1e-2):
            d = {k: cp.asarray(sgn[k] * comb[k]) for k in comb}

            def moved(sc_):
                y = {k: w.copy() for k, w in x.items()}
                for k, dd in d.items():
                    y[k] += sc_ * f * dd
                return y
            f0 = fwd({k: w.copy() for k, w in x.items()})
            fp, fm = fwd(moved(1.0)), fwd(moved(-1.0))
            fp2, fm2 = fwd(moved(0.5)), fwd(moved(-0.5))
            _, t_ = twin.tangent({k: w.copy() for k, w in x.items()}, d, sc, n)
            _, tp = twin.tangent(moved(0.5), d, sc, n)
            _, tm = twin.tangent(moved(-0.5), d, sc, n)
            sw = cp.zeros(n, bool)
            for y in io:
                dc = (fp[y] - fm[y]) / (2 * f)
                dc2 = (fp2[y] - fm2[y]) / f
                dp, dm = (fp[y] - f0[y]) / f, (f0[y] - fm[y]) / f
                lim = 32 * EPS * cp.maximum(cp.abs(f0[y]), cp.abs(fp[y])) / f + 1e-300
                tl = t_[y]
                bad = (cp.abs(dp - dm) > 1e-3 * (cp.abs(dc) + cp.abs(tl)) + lim) | \
                      (cp.abs(dc - dc2) > 1e-4 * (cp.abs(dc) + cp.abs(tl)) + lim) | \
                      (cp.abs(tp[y] - tl) > 1e-4 * (cp.abs(tl) + cp.abs(dc)) + lim) | \
                      (cp.abs(tm[y] - tl) > 1e-4 * (cp.abs(tl) + cp.abs(dc)) + lim)
                if bad.ndim == 2:
                    bad = bad.any(axis=0)
                sw |= bad
            sw = cp.asnumpy(sw) & run
            row[f"on_switch_f{f:g}"] = float(sw.sum() / run.sum())
            if classes is not None:
                row[f"by_class_f{f:g}"] = {str(c): int((sw & (classes == c)).sum()) for c in np.unique(classes)}
        R["switch_share"].append(row)
        traj.append(fwd({k: w.copy() for k, w in x.items()}))
        print("call", s + 1, {k: v for k, v in row.items() if not k.startswith("by_class")}, flush=True)
    R["base_seconds"] = time.time() - t0

    def take(st, name, lev):
        w = cp.asnumpy(st[name])
        return (w if lev is None else w[lev])[run]

    # ---- column groups: land with snow or frozen soil at the start (phase change within reach) and the rest --------
    soil_ice = ((host["smc"] - host["slc"]) > 1e-3) & (host["stc"] < 273.16)
    snow = (host["snowxy"] < 0) | (host["weasd"] > 0.1)
    frozen = soil_ice.any(axis=0) | snow
    fr = frozen[run]
    groups = {"all_land": np.ones(int(run.sum()), bool), "no_snow_no_frozen_soil": ~fr, "snow_or_frozen_soil": fr}
    R["groups"] = {k: int(v.sum()) for k, v in groups.items()}
    R["groups_rule"] = ("snow_or_frozen_soil: at the start a snow layer or more than 0.1 mm of snow water, or a soil "
                        "layer below 273.16 K holding ice (smc - slc > 1e-3)")

    # ---- perturbed nonlinear runs and the tangent-linear --------------------------------------------------------
    for pname, p in pert.items():
        xs = dev(host)
        for k, dd in p.items():
            xs[k] += cp.asarray(dd)
        tan = {k: cp.asarray(dd) for k, dd in p.items()}
        xt = dev(host)
        out = {}
        for s in range(a.steps):
            xs = fwd(xs)
            vals, dt_ = twin.tangent(xt, tan, sc, n)
            xt = {**xt, **vals}
            tan = {**{k: w for k, w in tan.items() if k not in io}, **dt_}
            if s + 1 in report:
                rows = {}
                for name, lev in FIELDS:
                    nl_all = take(xs, name, lev) - take(traj[s + 1], name, lev)
                    tl_all = take(dt_, name, lev)
                    row = {}
                    for gname, gm in groups.items():
                        nl, tl = nl_all[gm], tl_all[gm]
                        nn, nt = float(np.linalg.norm(nl)), float(np.linalg.norm(tl))
                        if nn == 0 and nt == 0:
                            continue
                        corr = float(np.corrcoef(nl, tl)[0, 1]) if nn > 0 and nt > 0 else None
                        # column by column: the share of columns whose tangent is within 20 % of the real change
                        big = np.abs(nl) > 1e-3 * (np.max(np.abs(nl)) if nl.size else 0)
                        within = float(np.mean(np.abs(tl[big] - nl[big]) <= 0.2 * np.abs(nl[big]))) if big.any() else None
                        row[gname] = {"corr": corr, "amp_ratio": nt / nn if nn > 0 else None,
                                      "rms_nl": nn / np.sqrt(max(nl.size, 1)), "rms_tl": nt / np.sqrt(max(tl.size, 1)),
                                      "share_within_20pct": within, "columns": int(gm.sum())}
                    if row:
                        rows[name if lev is None else f"{name}{lev + 1}"] = row
                out[f"call{s + 1}"] = rows
                for gname in groups:
                    print(pname, s + 1, gname, {k: (round(v[gname]["corr"], 3) if v.get(gname, {}).get("corr") is not None else None,
                                                    round(v[gname]["amp_ratio"], 3) if v.get(gname, {}).get("amp_ratio") is not None else None)
                                                for k, v in rows.items()}, flush=True)
        R["perturbations"][pname] = out
    with open(a.out, "w") as fh:
        json.dump(R, fh, indent=1)


if __name__ == "__main__":
    main()
