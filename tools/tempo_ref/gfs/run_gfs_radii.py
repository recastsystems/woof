"""GPU tempo_gfs_radii against the Fortran GFS_rrtmg_pre TEMPO sequence (gfs_tempo_driver radii).
  run_gfs_radii.py ENGTREE TABLES COLDIR TAG"""
import json, sys
import numpy as np
eng, tables, coldir, tag = sys.argv[1:5]
sys.path.insert(0, eng)
import cupy as cp
from woof.core import tempo_runtime as tr
from woof import numerics
raw = open(f"{coldir}/gfs_in.bin", "rb").read()
o = 8
ncol, nz, _, _ = np.frombuffer(raw, "<i8", 4, o); o += 32 + 24
ncol, nz = int(ncol), int(nz)
F = {}
for k in ("tgrs", "prsl", "omega", "spechum", "qc", "qr", "qi", "qs", "qg", "ni", "nr"):
    F[k] = np.frombuffer(raw, "<f8", ncol * nz, o).reshape(ncol, nz); o += ncol * nz * 8
land = np.fromfile(f"{coldir}/land.bin", "<f8").astype(np.float32)
ref = np.fromfile(f"{coldir}/gfs_radii_ref.bin", "<f8").reshape(3, ncol, nz)
rt = tr.TempoRuntime(table_dir=tables, hailaware=False, nz_max=nz, version="v3.2.5", host_constants="gfs")
qv = F["spechum"] / (1.0 - F["spechum"])
host = {"t": F["tgrs"], "p": F["prsl"], "qv": qv, "qc": F["qc"], "qr": F["qr"], "qi": F["qi"], "qs": F["qs"],
        "qg": F["qg"], "ni": F["ni"], "nr": F["nr"]}
dev = {}
for name in tr.STATE_FIELDS:
    a = host.get(name, np.zeros((ncol, nz)))
    dev[name] = cp.asarray(np.ascontiguousarray(a.T.reshape(nz, 1, ncol)))
out = cp.zeros((3, nz, 1, ncol), dtype=cp.float64)
rt.gfs_radii(dev, cp.asarray(land.reshape(1, ncol)), out64=out)
ours = cp.asnumpy(out).reshape(3, nz, ncol).transpose(0, 2, 1)
res = {"tag": tag, "numerics": numerics.mode(), "fast_float_runtime": bool(rt.fast_float), "columns": ncol, "levels": nz}
for j, name in enumerate(("effrl", "effri", "effrs")):
    a, b = ours[j], ref[j]
    same = int((a.view(np.int64) == b.view(np.int64)).sum())
    res[name] = {"words": int(a.size), "bitwise": same, "max_abs_um": float(np.abs(a - b).max()),
                 "ref_range_um": [float(b.min()), float(b.max())]}
# what TEMPO's own call hands radiation today, for the same columns (ocean droplet number is the difference)
print(json.dumps(res, indent=1))
json.dump(res, open(f"{coldir}/radii-{tag}.json", "w"), indent=1)
