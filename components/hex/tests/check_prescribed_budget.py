"""Independent hourly checks on the prescribed cells of a regional forecast.

The specified-zone density tendency comes from the two driving states. The
last scalar stage assigns the interpolated mixing ratios. Integrate the
product analytically with initial geometry, before applying the clamp or
calling microphysics. Do not read the transport target as an external flux.
"""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path

import netCDF4
import numpy as np

from hourly_budgets import load

FIELDS = ("qv", "qc", "qr")
EPS = 2.0**-23


def stamp(ds):
    raw = ds["xtime"][:].tobytes().strip().decode("ascii")
    return datetime.strptime(raw, "%Y-%m-%d_%H:%M:%S")


def selected(ds, key, mask):
    a = ds[key][0][mask].astype("d")
    if not np.isfinite(a).all() or np.max(np.abs(a)) > 1.e12:
        raise ValueError(f"invalid prescribed values for {key}")
    return a


def reference(paths):
    with netCDF4.Dataset(paths[0]) as ds:
        ds.set_auto_maskandscale(False)
        start = stamp(ds)
        cell = ds["bdyMaskCell"][:] > 5
        area = ds["areaCell"][:].astype("d")
        dz = np.diff(ds["zgrid"][:][cell].astype("d"), axis=1)
        if not cell.any() or not np.all(dz > 0) or not np.all(area > 0):
            raise ValueError("no prescribed cells or invalid geometry")
        weight = dz * (area[cell, None] / area.sum())
        initial = selected(ds, "rho", cell)
        # The first assignment can replace real condensate with a dry
        # boundary. Start from the independent initial file in that step.
        init_q = {name: selected(ds, name, cell) for name in FIELDS}
    drives = []
    times = []
    for path in paths[1:]:
        with netCDF4.Dataset(path) as ds:
            ds.set_auto_maskandscale(False)
            times.append(stamp(ds))
            drives.append({k: selected(ds, "lbc_" + k, cell) for k in ("rho", *FIELDS)})
    span = (times[1] - times[0]).total_seconds()
    if span <= 0 or times[0] != start:
        raise ValueError("driving interval must begin with this initialization")
    a, b = drives
    # The native kernel integrates a tendency, retaining any initial offset.
    m0 = weight * initial
    dm = weight * (b["rho"] - a["rho"])
    if min(m0.min(), (m0 + dm).min()) <= 0:
        raise ValueError("nonpositive dry layer mass")
    coef = {"dry": (m0.sum(), dm.sum(), 0.)}
    for field in FIELDS:
        dq = b[field] - a[field]
        coef[field] = ((m0 * a[field]).sum(),
                       (m0 * dq + dm * a[field]).sum(),
                       (dm * dq).sum())
    meta = dict(cells=len(area), specified=int(cell.sum()), levels=dz.shape[1],
                area_m2=float(area.sum()), fraction=float(area[cell].sum() / area.sum()),
                start=start.isoformat(), interval_s=span,
                initial_minus_driving_dry=float((weight * (initial-a["rho"])).sum()))
    meta["initial_tracers"] = {name: float((m0 * q).sum())
                               for name, q in init_q.items()}
    return coef, meta


def records(path):
    return [r for r in load(path) if r["event"] == "step"]


def compare(coef, meta, args):
    dt = args.dt
    if dt <= 0:
        raise ValueError("positive timestep required")
    n = round(3600 / dt)
    if args.hours <= 0 or n <= 0 or n * dt != 3600 or args.hours * 3600 > meta["interval_s"]:
        raise ValueError("case must cover complete hours inside the LBC interval")
    live = records(args.records) if args.records else None
    if live is not None:
        if len(live) != args.hours * n:
            raise ValueError("incomplete or overlapping steps")
        if "specified.area" not in live[0]:
            raise ValueError("need the full specified zone, not inner-ring samples")
        for i, r in enumerate(live, 1):
            if (r["step"] != i or r["n"] != meta["cells"] or r["dt"] != dt
                    or not math.isclose(r["area_m2"], meta["area_m2"], rel_tol=EPS)
                    or not math.isclose(r["specified.area"], meta["fraction"], rel_tol=EPS)):
                raise ValueError(f"record {i} does not match input")
    for field, (c0, c1, c2) in coef.items():
        def storage(i):
            if i == 0 and field != "dry" and not args.omit_startup:
                return meta["initial_tracers"][field]
            f = i * dt / meta["interval_s"]
            return c0 + f * (c1 + f * c2)
        for h in range(1, args.hours + 1):
            lo, hi = (h - 1) * n, h * n
            start, end = storage(lo), storage(hi)
            expected = 0. if args.omit else end - start
            row = dict(**meta, dt=dt, hour=h, field=field, initial=start, final=end,
                       source=expected, omitted=args.omit,
                       omitted_startup=args.omit_startup,
                       startup=(c0 - start if lo == 0 else 0.))
            if live is not None:
                increments, errors, floors = [], [], []
                for i in range(lo, hi):
                    r = live[i]
                    original = r["specified.stock." + field]
                    if field == "dry":
                        change = r["specified.delta.dry"]
                    else:
                        change = r["specified.transport." + field] - original
                    src = 0. if args.omit else storage(i+1) - storage(i)
                    increments.append(change)
                    errors.append(change - src)
                    floors.append(EPS * (abs(original) + abs(change) + abs(src)))
                residual = math.fsum(errors)
                row.update(delta=math.fsum(increments), residual=residual,
                           screen=math.fsum(floors), above=abs(residual)>math.fsum(floors),
                           steps_above=sum(int(abs(e)>f) for e,f in zip(errors,floors)),
                           sum_abs_error=math.fsum(map(abs,errors)), max_step=max(map(abs, errors)),
                           W_m2=None if field=="dry" else residual * 2.5e6/3600.)
            yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("init", type=Path)
    p.add_argument("first", type=Path)
    p.add_argument("last", type=Path)
    p.add_argument("--records", type=Path)
    p.add_argument("--dt", type=float, required=True)
    p.add_argument("--hours", type=int, required=True)
    p.add_argument("--omit", action="store_true", help="negative control with no prescribed forcing")
    p.add_argument("--omit-startup", action="store_true",
                   help="control using the driving rather than initial tracer at step zero")
    args = p.parse_args()
    if args.omit and not args.records:
        p.error("--omit requires --records")
    coef, meta = reference((args.init, args.first, args.last))
    failed = False
    for row in compare(coef, meta, args):
        print(json.dumps(row, allow_nan=False))
        failed |= bool(row.get("above") or row.get("steps_above"))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
