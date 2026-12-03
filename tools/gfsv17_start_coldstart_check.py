"""Noah-MP cold start of the gfs_v17 start door against the ccpp-physics Fortran (GFS_phys_time_vary.fv3.F90 8b1a00854f).

Run with the reference built by ``tools/gfs_v17_start_ref/build.sh`` (the noahmp_init block included verbatim, UFS 64-bit GNU flags):

    python tools/gfsv17_start_coldstart_check.py START.nc REF_EXE NOAHMPTABLE.tbl WORKDIR [MONTH [INIT.nc]]

Every MPAS cell of START.nc is a column (the 60 km case: 163,842, about 47,000 of them land).  Prints, per output,
the max abs difference of the GPU double path (strict, no FMA) and of the float path against the Fortran, by class.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from woof import gfs_v17_start as g  # noqa: E402


def load_inputs(start, init=None):
    from netCDF4 import Dataset
    with Dataset(start) as ds, Dataset(init or start) as mesh:
        f = lambda k: np.asarray(ds[k][:], dtype=np.float64)
        inp = {"landfrac": f("gfs_landfrac"), "tsfcl": f("gfs_tsfcl"), "snowd": f("gfs_snowd"),
               "canopy": f("gfs_canopy"), "weasd": f("gfs_weasd"), "tg3": f("gfs_tg3"),
               "vtype": f("gfs_vtype").astype(np.int32), "stype": f("gfs_stype").astype(np.int32),
               "stc": np.stack([f(f"gfs_stc{i}") for i in range(1, 5)]),
               "smc": np.stack([f(f"gfs_smc{i}") for i in range(1, 5)]),
               "slc": np.stack([f(f"gfs_slc{i}") for i in range(1, 5)])}
        lat = np.degrees(np.asarray(mesh["latCell"][:], np.float64)); ter = np.asarray(mesh["ter"][:], np.float64)
    inp["weasd"] = np.where(inp["landfrac"] >= 1e-4, inp["weasd"], 0.0)
    inp["snowd"] = np.where(inp["landfrac"] >= 1e-4, inp["snowd"], 0.0)
    return inp, lat, ter


def run_fortran(inp, month, exe, table, work):
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    n = inp["landfrac"].size
    with open(work / "cs.in", "wb") as fh:
        np.array([n, month], dtype="<i4").tofile(fh)
        for k in ("landfrac", "tsfcl", "snowd", "canopy", "weasd", "tg3"):
            inp[k].astype("<f8").tofile(fh)
        for k in ("stc", "smc", "slc"):
            inp[k].astype("<f8").tofile(fh)          # (4, n) C order == Fortran (n, 4)
        inp["vtype"].astype("<i4").tofile(fh); inp["stype"].astype("<i4").tofile(fh)
    tbl = work / "noahmptable.tbl"
    if not tbl.exists():
        tbl.write_bytes(Path(table).read_bytes())
    subprocess.run([str(exe), "cs.in", "cs.out"], cwd=work, check=True)
    raw = np.fromfile(work / "cs.out", dtype="<u1")
    errflg = int(raw[:4].view("<i4")[0]); d = raw[4:].view("<f8")
    out, pos = {}, 0
    def take(shape):
        nonlocal pos
        size = int(np.prod(shape)); a = d[pos:pos + size].reshape(shape); pos += size; return a
    s = take((29, n))
    for i, name in enumerate(g.NOAHMP_SCALARS):
        out[name] = s[i]
    for name, m in g.NOAHMP_LAYERED:
        out[name] = take((m, n))
    for name in ("stc", "smc", "slc"):
        out[name] = take((4, n))
    out["weasd"] = take((n,))
    out["errflg"] = errflg
    return out


def compare(ref, gpu, classes):
    rows = {}
    for name in list(g.NOAHMP_SCALARS) + [x for x, _ in g.NOAHMP_LAYERED] + ["stc", "smc", "slc", "weasd"]:
        a, b = np.asarray(ref[name], np.float64), np.asarray(gpu[name], np.float64)
        diff = np.abs(a - b)
        scale = np.maximum(np.abs(a), 1e-30)
        rel = np.where(np.abs(a) > 0, diff / scale, diff)
        row = {"max_abs": float(diff.max()), "max_rel": float(rel.max()),
               "ulp_le_2": float(np.mean(diff <= 2 * np.spacing(np.abs(a)))) if gpu[name].dtype == np.float64 else None}
        for cname, mask in classes.items():
            m = mask if a.ndim == 1 else np.broadcast_to(mask, a.shape)
            row[cname] = float(diff[m].max()) if m.any() else None
        rows[name] = row
    return rows


def main():
    start, exe, table, work = sys.argv[1:5]
    month = int(sys.argv[5]) if len(sys.argv) > 5 else 5
    inp, lat, ter = load_inputs(start, sys.argv[6] if len(sys.argv) > 6 else None)
    land = inp["landfrac"] >= 1e-4
    classes = {"land": land, "high_terrain": land & (ter > 2000), "snow": land & (inp["snowd"] > 0),
               "glacier": land & (inp["vtype"] == 15), "polar_night": land & (lat < -66.5),
               "tropics": land & (np.abs(lat) < 23.5), "sea": ~land}
    counts = {k: int(v.sum()) for k, v in classes.items()}
    tbl = g.read_noahmp_table(table)
    ref = run_fortran(inp, month, exe, table, work)
    gpu64 = g.noahmp_cold_start({k: v.copy() for k, v in inp.items()}, tbl, month, precision="double")
    gpu32 = g.noahmp_cold_start({k: v.copy() for k, v in inp.items()}, tbl, month, precision="float")
    r64 = compare(ref, gpu64, classes)
    r32 = compare(ref, gpu32, classes)
    worst64 = max(v["max_abs"] for v in r64.values())
    report = {"columns": int(land.size), "class_counts": counts, "month": month, "fortran_errflg": ref["errflg"],
              "gpu_errflg": [gpu64["errflg"], gpu32["errflg"]], "strict_double": r64, "fast_float": r32,
              "worst_double_abs": worst64,
              "soil_type_zero_on_land": int((land & (inp["stype"] == 0)).sum())}
    Path(work, "coldstart-compare.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({"columns": report["columns"], "class_counts": counts, "worst_double_abs": worst64,
                      "worst_float_rel": {k: v["max_rel"] for k, v in r32.items()},
                      "double_max_abs": {k: v["max_abs"] for k, v in r64.items()},
                      "soil_type_zero_on_land": report["soil_type_zero_on_land"]}, indent=1))


if __name__ == "__main__":
    main()
