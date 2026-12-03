# SPDX-License-Identifier: Apache-2.0
"""Real 60 km columns for the TEMPO twin's proofs: the GFS v17 TEMPO referee's column selection
(tools/tempo_ref/gfs/make_gfs_columns.py: deep convection, polar night, sea ice, high terrain, tropics, land,
sea; hours 12 and 24 of the 60 km case x1.163842 L55, GFS 2024-05-21 00Z) written as the TEMPO call's own
inputs (t p w dz qv qc qr qi qs qg ni nr, binary64, (ncol, nz)), as woof.core.tempo.apply hands them.

  make_cols.py HISTDIR INIT OUT.npz [--hours 12,24] [--per 320]
"""
import argparse, json
import numpy as np
import netCDF4 as N

ap = argparse.ArgumentParser()
ap.add_argument("hist"); ap.add_argument("init"); ap.add_argument("out")
ap.add_argument("--hours", default="12,24"); ap.add_argument("--per", type=int, default=320)
a = ap.parse_args()
rng = np.random.default_rng(20261201)
ini = N.Dataset(a.init)
zgrid = np.asarray(ini["zgrid"][:], dtype=np.float64)
land = np.asarray(ini["landmask"][:]).astype(int)
F = {k: [] for k in ("t", "p", "w", "dz", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")}
cat = []
for h in [int(x) for x in a.hours.split(",")]:
    day, hh = (21, h) if h < 24 else (22, h - 24)
    d = N.Dataset(f"{a.hist}/cuda-history.2024-05-{day:02d}_{hh:02d}.00.00.nc")
    lat = np.degrees(np.asarray(d["latCell"][:], dtype=np.float64))
    lon = np.degrees(np.asarray(d["lonCell"][:], dtype=np.float64))
    ter = np.asarray(d["ter"][:], dtype=np.float64)
    xice = np.asarray(d["xice"][0], dtype=np.float64)
    rmax = np.asarray(d["refl10cm_max"][0], dtype=np.float64)
    picks = {}
    def take(name, mask, key=None):
        idx = np.nonzero(mask)[0]
        used = set(np.concatenate([v for v in picks.values()]) if picks else [])
        idx = np.array([i for i in idx if i not in used], dtype=int)
        if key is not None:
            idx = idx[np.argsort(-key[idx])][: a.per]
        elif idx.size > a.per:
            idx = rng.choice(idx, a.per, replace=False)
        picks[name] = idx
    take("deep_convection", rmax >= 35.0, key=rmax)
    take("polar_night", lat < -66.6)
    take("sea_ice", xice > 0.5)
    take("high_terrain", ter > 2500.0)
    take("tropics", np.abs(lat) < 20.0)
    take("land", land == 1)
    take("sea", (land == 0) & (xice < 0.01))
    v = {k: np.asarray(d[k][0], dtype=np.float64) for k in
         ("theta", "pressure", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")}
    w = np.asarray(d["w"][0], dtype=np.float64)
    for name, idx in picks.items():
        for i in idx:
            p = v["pressure"][i]
            F["t"].append(v["theta"][i] * (p / 1.0e5) ** (287.0 / 1003.0))
            F["p"].append(p)
            F["w"].append(w[i][:-1])
            F["dz"].append(zgrid[i][1:] - zgrid[i][:-1])
            F["qv"].append(np.maximum(v["qv"][i], 1.0e-10))
            for k in ("qc", "qr", "qi", "qs", "qg", "ni", "nr"):
                F[k].append(np.maximum(v[k][i], 0.0))
            cat.append({"hour": h, "cell": int(i), "lat": float(lat[i]), "lon": float(lon[i]), "category": name,
                        "ter": float(ter[i]), "refl10cm_max": float(rmax[i])})
    print(f"hour {h}: " + ", ".join(f"{k} {len(v_)}" for k, v_ in picks.items()), flush=True)
out = {k: np.ascontiguousarray(np.array(v_, dtype=np.float64)) for k, v_ in F.items()}
out["category"] = np.array([c["category"] for c in cat])
np.savez(a.out, **out)
json.dump({"columns": cat}, open(a.out.replace(".npz", ".catalog.json"), "w"))
print(f"{len(cat)} columns x {out['t'].shape[1]} levels -> {a.out}")
