"""Grade woof.core.gfs_mp_post against the unmodified ccpp-physics Fortran on real columns.

Columns come from a forecast's hourly history (the 60 km case): the step's precipitation
amounts are the hour's increments over the steps of that hour (rainc, rainnc, snownc,
graupelnc), the state is the hour's own (pressure, theta, qv and the condensates, 2 m and
10 m fields, skin temperature, land mask).  Verification harness, never a forecast path.

  python -m tools.gfs_mp_post_oracle.check LIB HISTORY_A HISTORY_B --dt 360 --out receipt.json
"""
from __future__ import annotations
import argparse, ctypes, json, sys
from pathlib import Path
import numpy as np


def columns(path_a, path_b, dt, ncols, seed):
    import netCDF4
    a = netCDF4.Dataset(path_a); b = netCDF4.Dataset(path_b)
    g = lambda d, k: np.asarray(d.variables[k][0], dtype=np.float64)
    n = b.dimensions["nCells"].size
    lat = np.degrees(np.asarray(b.variables["latCell"][:], np.float64))
    xland = None
    xice = g(b, "xice")
    ter = np.asarray(b.variables["ter"][:], np.float64) if "ter" in b.variables else np.zeros(n)
    steps = 3600.0 / dt
    inc = lambda k: np.maximum(g(b, k) - g(a, k), 0.0) / steps / 1000.0     # mm per hour -> m per step
    rainc = inc("rainc"); rainnc = inc("rainnc"); snownc = inc("snownc"); grp = inc("graupelnc")
    rng = np.random.default_rng(seed)
    cats = {"rain": np.flatnonzero(rainnc > 0), "convective": np.flatnonzero(rainc > 0),
            "snow": np.flatnonzero(snownc > 0), "graupel": np.flatnonzero(grp > 0),
            "polar_night": np.flatnonzero(lat < -66), "tropics": np.flatnonzero(np.abs(lat) < 20),
            "sea_ice": np.flatnonzero(xice > 0.15), "high_terrain": np.flatnonzero(ter > 2000),
            "random": np.arange(n)}
    pick = []; labels = []
    for k, m in cats.items():
        if len(m):
            c = rng.choice(m, size=min(ncols // len(cats), len(m)), replace=False)
            pick.append(c); labels += [k] * len(c)
    idx = np.concatenate(pick)
    p = g(b, "pressure")[idx].T          # (levs, ncol), level 0 lowest
    psfc = g(b, "surface_pressure")[idx]
    pi = np.empty((p.shape[0] + 1, p.shape[1])); pi[0] = psfc
    pi[1:-1] = 0.5 * (p[:-1] + p[1:]); pi[-1] = np.maximum(2 * p[-1] - pi[-2], 1.0)
    th = g(b, "theta")[idx].T
    t = th * (p / 1.0e5) ** (287.05 / 1004.6)
    qv = g(b, "qv")[idx].T
    q = [qv / (1 + qv)] + [g(b, k)[idx].T / (1 + qv) for k in ("qc", "qi", "qr", "qs", "qg")]
    # hydrostatic geopotential of the layers from the levels (an input to both sides)
    phii = np.zeros_like(pi)
    for k in range(p.shape[0]):
        phii[k + 1] = phii[k] + 287.05 * t[k] * (1 + 0.608 * qv[k]) * np.log(pi[k] / pi[k + 1])
    phil = 0.5 * (phii[:-1] + phii[1:])
    t2 = g(b, "t2")[idx]; q2 = g(b, "q2")[idx]
    e = q2 * psfc / 100.0 / (0.622 + q2)
    td = np.where(e > 1e-6, (243.5 * np.log(np.maximum(e, 1e-6) / 6.112)) / (17.67 - np.log(np.maximum(e, 1e-6) / 6.112)), -80.0) + 273.15
    rain1 = rainnc[idx]
    snow0 = snownc[idx]; graupel0 = grp[idx]; ice0 = 0.1 * snow0
    rain0 = np.maximum(rain1 - snow0 - graupel0 - ice0, 0.0)
    refl = g(b, "refl10cm")[idx].T if "refl10cm" in b.variables else np.full_like(p, -35.0)
    # convective top: highest level with cloud ice or water above 1e-6 in convective columns
    cond = (q[1] + q[2]) > 1e-6
    top = np.where(cond.any(axis=0), p.shape[0] - np.argmax(cond[::-1], axis=0), 0)
    htop = np.where(rainc[idx] > 0, np.maximum(top, 1), 0).astype(np.int32)
    lsmask = np.where(g(b, "xland")[idx] < 1.5, 1.0, 0.0) if "xland" in b.variables else np.where(ter[idx] > 0.5, 1.0, 0.0)
    acc0 = np.abs(rng.normal(0, 1e-3, (14, len(idx))))
    buck0 = np.abs(rng.normal(0, 1e-3, (2, 2, len(idx))))
    mx0 = np.stack([np.full(len(idx), v) for v in (5.0, 3.0, -4.0, 290.0, 280.0, 0.6, 0.4, 1.0)])
    return dict(idx=idx, labels=np.array(labels), dtp=dt, levs=p.shape[0],
                rainc=rainc[idx], rain1=rain1, rain0=rain0, snow0=snow0, ice0=ice0, graupel0=graupel0,
                tsfc=g(b, "tsk")[idx], t2m=t2, dpt2m=td, u10m=g(b, "u10")[idx], v10m=g(b, "v10")[idx],
                lsmask=lsmask, prsl=p, prsi=pi, dell=pi[:-1] - pi[1:], phil=phil, phii=phii, gt0=t, q=q,
                htop=htop, refl=refl, acc0=acc0, buck0=buck0, pgr=psfc, q2m=q2, mx0=mx0)


def oracle(lib, c):
    L = ctypes.CDLL(str(Path(lib).resolve()))
    n = len(c["idx"]); levs = c["levs"]; nncl = len(c["q"]) - 1
    # Copies, never views: the Fortran writes its inout arrays in place, and a view would
    # write into the inputs the GPU side reads next.
    F = lambda a: np.array(a, dtype=np.float64, order="F", copy=True)
    col = lambda a: F(np.asarray(a).T)                      # (levs, n) -> (n, levs)
    gq0 = F(np.stack([x.T for x in c["q"]], axis=2))
    refl = col(c["refl"]); htop = np.asfortranarray(c["htop"], dtype=np.int32)
    out = {k: np.zeros(n, order="F") for k in ("rain", "tprcp", "ice", "snow", "graupel", "srflag", "pwat")}
    prv = np.zeros((n, 10), order="F"); acc = F(c["acc0"].T); buck = F(np.transpose(c["buck0"], (2, 1, 0)))
    p = lambda a: ctypes.c_void_p(a.ctypes.data)
    args = [ctypes.c_int(n), ctypes.c_int(levs), ctypes.c_int(nncl), ctypes.c_int(buck.shape[1]),
            ctypes.c_double(c["dtp"]), ctypes.c_double(9.80665), ctypes.c_double(273.15), ctypes.c_double(1.0e-13)]
    keep = [F(c[k]) for k in ("rainc", "rain1", "rain0", "snow0", "ice0", "graupel0", "tsfc", "t2m", "dpt2m", "u10m", "v10m", "lsmask")]
    keep += [col(c["prsl"]), col(c["prsi"]), col(c["dell"]), col(c["phil"]), col(c["phii"]), col(c["gt0"]), gq0]
    L.mp_post_oracle(*args, *[p(a) for a in keep], p(htop), p(refl),
                     *[p(out[k]) for k in ("rain", "tprcp", "ice", "snow", "graupel", "srflag")],
                     p(prv), p(acc), p(buck), p(out["pwat"]))
    res = dict(out); res["prv"] = prv.T.copy(); res["acc"] = acc.T.copy()
    res["buckets"] = np.transpose(buck, (2, 1, 0)).copy(); res["refl"] = refl.T.copy()
    mx = F(c["mx0"].T)
    gt1 = col(c["gt0"])
    held = [F(c["u10m"]), F(c["v10m"]), F(c["pgr"]), gt1, F(c["t2m"]), F(c["q2m"]), F(out["rain"])]  # alive through the calls
    for reset in (1, 0):
        L.max_hourly_oracle(ctypes.c_int(n), ctypes.c_int(levs), ctypes.c_int(reset), ctypes.c_double(c["dtp"]),
                            *[p(a) for a in held], p(mx))
        res[f"max_reset{reset}"] = mx.T.copy()
    return res


def gpu(c):
    import cupy as cp
    from woof.core import gfs_mp_post as m
    D = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float64))
    refl = D(c["refl"])
    r = m.mp_generic_post_tempo(dtp=c["dtp"], rainc=c["rainc"], rain1=c["rain1"], rain0=c["rain0"], snow0=c["snow0"],
                                ice0=c["ice0"], graupel0=c["graupel0"], tsfc=c["tsfc"], t2m=c["t2m"], dpt2m=c["dpt2m"],
                                u10m=c["u10m"], v10m=c["v10m"], lsmask=c["lsmask"], prsl=D(c["prsl"][0]), dell=D(c["dell"]),
                                q=[D(x) for x in c["q"]], phil=D(c["phil"]), gt0=D(c["gt0"]), htop=c["htop"], refl_10cm=refl,
                                acc=D(c["acc0"]), buckets=D(c["buck0"]))
    res = {k: cp.asnumpy(r[k]) for k in ("rain", "tprcp", "ice", "snow", "graupel", "srflag", "pwat")}
    res["prv"] = np.stack([cp.asnumpy(r[k]) for k in m.PRV]); res["acc"] = cp.asnumpy(r["acc"])
    res["buckets"] = cp.asnumpy(r["buckets"]); res["refl"] = cp.asnumpy(refl)
    mx = D(c["mx0"])
    for reset in (1, 0):
        m.maximum_hourly(dtp=c["dtp"], reset=bool(reset), u10m=c["u10m"], v10m=c["v10m"], pgr=c["pgr"],
                         gt0_lowest=c["gt0"][0], t2m=c["t2m"], q2m=c["q2m"], rain=res["rain"], maxima=mx)
        res[f"max_reset{reset}"] = cp.asnumpy(mx)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lib"); ap.add_argument("history", nargs="+",
                    help="hourly history files, or with --load the column files --save wrote")
    ap.add_argument("--dt", type=float, default=360.0); ap.add_argument("--columns", type=int, default=9000)
    ap.add_argument("--save", default=None, help="write the column sets (CPU only) to this prefix and stop")
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.save:
        for j in range(len(a.history) - 1):
            c = columns(a.history[j], a.history[j + 1], a.dt, a.columns, seed=j)
            flat = {k: v for k, v in c.items() if k != "q"}
            flat.update({f"q{m}": x for m, x in enumerate(c["q"])})
            flat["a"] = np.array(a.history[j]); flat["b"] = np.array(a.history[j + 1])
            np.savez_compressed(f"{a.save}-{j:02d}.npz", **flat)
        return 0
    receipt = {"sets": []}; bad_total = 0; ncol_total = 0
    sets = range(len(a.history) if a.load else len(a.history) - 1)
    for j in sets:
        if a.load:
            z = np.load(a.history[j])
            c = {k: z[k] for k in z.files if not (k.startswith("q") and k[1:].isdigit())}
            c["q"] = [z[f"q{m}"] for m in range(sum(1 for k in z.files if k.startswith("q") and k[1:].isdigit()))]
            c["dtp"] = float(c["dtp"]); c["levs"] = int(c["levs"])
        else:
            c = columns(a.history[j], a.history[j + 1], a.dt, a.columns, seed=j)
        ref = oracle(a.lib, c); got = gpu(c)
        fields = {}
        for k in ref:
            e = np.ascontiguousarray(ref[k]); g = np.ascontiguousarray(got[k])
            diff = int((e.view(np.uint64) != g.view(np.uint64)).sum())
            fields[k] = {"words": int(e.size), "differing_words": diff,
                         "max_abs": float(np.max(np.abs(e - g))) if e.size else 0.0}
            if k != "refl":
                bad_total += diff
        ncol_total += len(c["idx"])
        receipt["sets"].append({"a": str(c.get("a", a.history[j])), "b": str(c.get("b", "")), "columns": len(c["idx"]),
                                "categories": {str(x): int((c["labels"] == x).sum()) for x in np.unique(c["labels"])},
                                "convective_columns": int((c["htop"] > 0).sum()),
                                "freezing_rain_columns": int((ref["acc"][0] != c["acc0"][0]).sum()),
                                "fields": fields})
        print(json.dumps({"set": j, "columns": len(c["idx"]), "differing": {k: v["differing_words"] for k, v in fields.items()}}), flush=True)
    receipt["total"] = {"columns": ncol_total, "differing_words_except_refl": bad_total}
    Path(a.out).write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps(receipt["total"]))
    return 0 if bad_total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
