"""GPU side of the GFS v17 TEMPO referee: our TEMPO kernel driven exactly as ccpp-physics
mp_tempo_run drives TEMPO, compared word for word with that Fortran's output.

  run_gfs_compare.py ENGTREE TABLES COLDIR [--tag strict|fast]

Reads COLDIR/gfs_in.bin (make_gfs_columns.py) and COLDIR/gfs_ref_out.bin (gfs_tempo_driver run),
runs woof.core.tempo_runtime.TempoRuntime (v3.2.5, GFS host constants, not aerosol-aware, not
hail-aware, semi-Lagrangian sedimentation) with the wrapper's own steps:
  ndt = max(nint(dtp/dt_inner), 1); dt = dtp/ndt; dt = dt_inner when dt <= dt_inner;
  qv = spechum/(1-spechum); dz = (phii(k+1)-phii(k))/g; each inner call rho and w from omega;
  precipitation summed in metres per inner call; sr and reflectivity from the last call;
  tendencies (new - old)/dtp, spechum = qv/(1+qv).
Writes COLDIR/compare-<tag>.json.
"""
import json, math, sys, time
import numpy as np

eng, tables, coldir = sys.argv[1:4]
tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "strict"
limiter = sys.argv[sys.argv.index("--limiter") + 1] if "--limiter" in sys.argv else None
ref_name = sys.argv[sys.argv.index("--ref") + 1] if "--ref" in sys.argv else "gfs_ref_out.bin"
semi_flag = int(sys.argv[sys.argv.index("--semi") + 1]) if "--semi" in sys.argv else 1
sys.path.insert(0, eng)
import cupy as cp
from woof.core import tempo_runtime as tr
from woof import numerics

CON_G = 9.80665
GFS = tr.GFS_HOST_CONSTANTS
ROVERRV = GFS["rdry"] / GFS["rv"]
RDRY = GFS["rdry"]
IN_FIELDS = ("tgrs", "prsl", "omega", "spechum", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
OUT3 = ("dspechum", "dqc", "dqr", "dqi", "dqs", "dqg", "dni", "dnr", "ten_t", "refl_10cm")
OUT2 = ("prcp", "rain", "graupel", "ice", "snow", "sr")


def nint(x):
    return int(math.floor(x + 0.5)) if x >= 0 else -int(math.floor(-x + 0.5))


def ulp(a, b):
    ia = a.view(np.int64).astype(np.int64); ib = b.view(np.int64).astype(np.int64)
    ia = np.where(ia < 0, np.int64(-0x8000000000000000) - ia, ia)
    ib = np.where(ib < 0, np.int64(-0x8000000000000000) - ib, ib)
    return np.abs(ia - ib)


def read_sets(path):
    raw = open(path, "rb").read(); o = 0
    def take(dtype, n):
        nonlocal o
        a = np.frombuffer(raw, dtype=dtype, count=n, offset=o); o += a.nbytes; return a
    nsets = int(take("<i8", 1)[0]); sets = []
    for _ in range(nsets):
        ncol, nz, ncalls, warm = (int(x) for x in take("<i8", 4))
        dtp, dti, radar = (float(x) for x in take("<f8", 3))
        f = {k: take("<f8", ncol * nz).reshape(ncol, nz).copy() for k in IN_FIELDS}
        f["phii"] = take("<f8", ncol * (nz + 1)).reshape(ncol, nz + 1).copy()
        sets.append(dict(ncol=ncol, nz=nz, ncalls=ncalls, warm=warm, dtp=dtp, dti=dti, radar=radar, f=f))
    return sets


def read_ref(path, sets):
    raw = np.fromfile(path, dtype="<f8"); o = 0; out = []
    for s in sets:
        ncol, nz = s["ncol"], s["nz"]
        r = {}
        for k in OUT3:
            r[k] = raw[o:o + ncol * nz].reshape(ncol, nz); o += ncol * nz
        for k in OUT2:
            r[k] = raw[o:o + ncol]; o += ncol
        out.append(r)
    assert o == raw.size, (o, raw.size)
    return out


sets = read_sets(f"{coldir}/gfs_in.bin")
refs = read_ref(f"{coldir}/{ref_name}", sets)
nz = sets[0]["nz"]
t0 = time.time()
rt = tr.TempoRuntime(table_dir=tables, hailaware=False, nz_max=nz, version="v3.2.5", host_constants="gfs")
cfg = tr.TempoConfig(aerosolaware=False, hailaware=False, semi_sedi=semi_flag, refl10cm=True,
                     hailhyperaware=False, rain_snow_limiter=limiter)
print(f"runtime ready {time.time()-t0:.1f}s numerics={numerics.mode()} fast_float={rt.fast_float} "
      f"limiter={tr.rain_snow_limiter(cfg.rain_snow_limiter)}", flush=True)
summary = {"tag": tag, "numerics": numerics.mode(), "fast_float": bool(rt.fast_float),
           "limiter": tr.rain_snow_limiter(limiter), "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
           "sets": []}
cat = json.load(open(f"{coldir}/catalog.json"))["columns"]
cats = np.array([c["category"] for c in cat])
for s, ref in zip(sets, refs):
    f, ncol, dtp, dti = s["f"], s["ncol"], s["dtp"], s["dti"]
    ndt = max(nint(dtp / dti), 1)
    dt = dtp / ndt
    if dt <= dti:
        dt = dti
    qv0 = f["spechum"] / (1.0 - f["spechum"])
    dz = (f["phii"][:, 1:] - f["phii"][:, :-1]) / CON_G
    host = {"t": f["tgrs"].copy(), "p": f["prsl"].copy(), "dz": dz, "qv": qv0.copy()}
    for k in ("qc", "qr", "qi", "qs", "qg", "ni", "nr"):
        host[k] = f[k].copy()
    zeros = np.zeros_like(qv0)
    for k in ("nc", "nwfa", "nifa", "ng", "qb"):
        host[k] = zeros.copy()
    acc = {k: np.zeros(ncol) for k in ("prcp", "rain", "graupel", "ice", "snow")}
    times = []
    for it in range(ndt):
        rho = ROVERRV * host["p"] / (RDRY * host["t"] * (host["qv"] + ROVERRV))
        host["w"] = -f["omega"] / (rho * CON_G)
        dev = {k: cp.asarray(np.ascontiguousarray(v.T.reshape(nz, 1, ncol))) for k, v in host.items()}
        rt.first_call = False
        cp.cuda.Device().synchronize(); t1 = time.time()
        out = rt.step(dev, dt, cfg)
        cp.cuda.Device().synchronize(); times.append(time.time() - t1)
        for k in tr.UPDATED_FIELDS:
            host[k] = cp.asnumpy(dev[k]).reshape(nz, ncol).T.copy()
        sfc = {k: cp.asnumpy(v).reshape(ncol) for k, v in out["surface"].items()}
        ice_ = np.maximum(0.0, sfc["ice_liquid_equiv_precip"] / 1000.0)
        acc["ice"] = acc["ice"] + ice_
        acc["snow"] = acc["snow"] + np.maximum(0.0, sfc["snow_liquid_equiv_precip"]) / 1000.0
        acc["graupel"] = acc["graupel"] + np.maximum(0.0, sfc["graupel_liquid_equiv_precip"] / 1000.0)
        acc["rain"] = acc["rain"] + np.maximum(0.0, sfc["rain_precip"] / 1000.0)
        acc["prcp"] = acc["prcp"] + (np.maximum(0.0, sfc["ice_liquid_equiv_precip"])
                                     + np.maximum(0.0, sfc["snow_liquid_equiv_precip"])
                                     + np.maximum(0.0, sfc["graupel_liquid_equiv_precip"])
                                     + np.maximum(0.0, sfc["rain_precip"])) / 1000.0
        last = out
    ours = {}
    new_sh = host["qv"] / (1.0 + host["qv"])
    ours["dspechum"] = (new_sh - f["spechum"]) / dtp
    for k in ("qc", "qr", "qi", "qs", "qg", "ni", "nr"):
        ours["d" + k] = (host[k] - f[k]) / dtp
    ours["ten_t"] = (host["t"] - f["tgrs"]) / dtp
    ours["refl_10cm"] = cp.asnumpy(last["column"]["refl10cm"]).reshape(nz, ncol).T
    ours.update(acc)
    ours["sr"] = cp.asnumpy(last["surface"]["frozen_fraction"]).reshape(ncol)
    rows = {}
    for k in OUT3 + OUT2:
        a, b = ours[k], ref[k]
        u = ulp(np.ascontiguousarray(a, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64))
        d = np.abs(a - b)
        scale = np.max(np.abs(b)) if np.max(np.abs(b)) > 0 else 1.0
        bad_cols = np.unique(np.nonzero(u.reshape(ncol, -1) > 0)[0]) if u.ndim else []
        nz_mask = (np.abs(b) > 0) | (np.abs(a) > 0)
        dd = d[nz_mask] if nz_mask.any() else np.zeros(1)
        rows[k] = {"p50_abs_where_nonzero": float(np.percentile(dd, 50)), "p99_abs_where_nonzero": float(np.percentile(dd, 99)),
                   "sum_ref": float(np.sum(b)), "sum_ours": float(np.sum(a)),
                   "words": int(u.size), "bitwise": int((u == 0).sum()), "max_ulp": int(u.max()),
                   "max_abs": float(d.max()), "max_abs_over_field_max": float(d.max() / scale),
                   "field_max_abs": float(scale),
                   "columns_differing": int(len(bad_cols)),
                   "differing_by_category": {c: int((cats[bad_cols] == c).sum()) for c in np.unique(cats)} if len(bad_cols) else {}}
    allbit = all(r["max_ulp"] == 0 for r in rows.values())
    rec = {"dtp": dtp, "dt_inner": dti, "ndt": ndt, "dt_tempo": dt, "ncol": ncol, "nz": nz,
           "ms_per_call": [1000 * t for t in times], "all_bitwise": allbit, "outputs": rows,
           "precip_mm_max_ref": float(ref["prcp"].max() * 1000), "refl_max_ref": float(ref["refl_10cm"].max())}
    summary["sets"].append(rec)
    worst = max(rows.items(), key=lambda kv: kv[1]["max_ulp"])
    print(f"dtp {dtp:5.0f} ndt {ndt} dt {dt:5.0f}: all bitwise={allbit}; worst {worst[0]} max_ulp {worst[1]['max_ulp']} "
          f"cols {worst[1]['columns_differing']}; call ms {[round(1000*t,1) for t in times]}", flush=True)
json.dump(summary, open(f"{coldir}/compare-{tag}.json", "w"), indent=1)
print("wrote", f"{coldir}/compare-{tag}.json")
