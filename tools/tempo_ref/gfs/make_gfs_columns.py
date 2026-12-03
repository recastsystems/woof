"""Real 60 km columns for the GFS v17 TEMPO referee.

  make_gfs_columns.py HISTDIR INIT OUT_DIR [--hours 12,24] [--per 320]

Reads the 60 km case's own state (x1.163842, L55, GFS 2024-05-21 00Z; tempo_edmf history
frames) and the init file's zgrid and land mask, picks columns in seven categories per frame
(deep convection, tropics, polar night, sea ice, high terrain, land, sea), and writes
  gfs_in.bin       the GFS-native inputs mp_tempo_run takes (tgrs prsl omega spechum qc qr qi qs
                   qg ni nr phii), float64, one set per (dtp, dt_inner) pair;
  catalog.json     per column: frame, cell, lat, lon, category.
Only TEMPO's GFS scalar set is carried: nc, nwfa, nifa, ng, volg are not read.
"""
import argparse, json, sys
import numpy as np
import netCDF4 as N

CON_G = 9.80665
ROVERRV = 2.8705e+2 / 4.6150e+2   # TEMPO roverrv after the GFS host constants (rdry / rv)
RDRY = 2.8705e+2
SETS = [(360.0, 300.0), (150.0, 300.0), (720.0, 300.0), (600.0, 300.0)]

ap = argparse.ArgumentParser()
ap.add_argument("hist"); ap.add_argument("init"); ap.add_argument("out")
ap.add_argument("--hours", default="12,24"); ap.add_argument("--per", type=int, default=320)
a = ap.parse_args()
rng = np.random.default_rng(20261201)
ini = N.Dataset(a.init)
zgrid = np.asarray(ini["zgrid"][:], dtype=np.float64)          # (nCells, nz+1)
land = np.asarray(ini["landmask"][:]).astype(int)
ter_i = np.asarray(ini["ter"][:], dtype=np.float64)

cols, cat = [], []
for h in [int(x) for x in a.hours.split(",")]:
    day, hh = (21, h) if h < 24 else (22, h - 24)
    d = N.Dataset(f"{a.hist}/cuda-history.2024-05-{day:02d}_{hh:02d}.00.00.nc")
    lat = np.degrees(np.asarray(d["latCell"][:], dtype=np.float64))
    lon = np.degrees(np.asarray(d["lonCell"][:], dtype=np.float64))
    ter = np.asarray(d["ter"][:], dtype=np.float64)
    assert np.allclose(ter, ter_i, atol=0.5), "history and init meshes differ"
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
            cols.append((h, int(i), v, w))
            cat.append({"hour": h, "cell": int(i), "lat": float(lat[i]), "lon": float(lon[i]),
                        "category": name, "land": int(land[i]), "xice": float(xice[i]),
                        "ter": float(ter[i]), "refl10cm_max": float(rmax[i])})
    print(f"hour {h}: " + ", ".join(f"{k} {len(v_)}" for k, v_ in picks.items()), flush=True)

ncol = len(cols); nz = cols[0][2]["theta"].shape[1]
F = {k: np.empty((ncol, nz)) for k in ("tgrs", "prsl", "omega", "spechum", "qc", "qr", "qi", "qs", "qg", "ni", "nr")}
phii = np.empty((ncol, nz + 1))
for j, (h, i, v, w) in enumerate(cols):
    p = v["pressure"][i]; th = v["theta"][i]
    t = th * (p / 1.0e5) ** (287.0 / 1003.0)
    qv = np.maximum(v["qv"][i], 1.0e-10)
    F["tgrs"][j] = t; F["prsl"][j] = p
    F["spechum"][j] = qv / (1.0 + qv)
    for k in ("qc", "qr", "qi", "qs", "qg", "ni", "nr"):
        F[k][j] = np.maximum(v[k][i], 0.0)
    phii[j] = zgrid[i] * CON_G
    rho = ROVERRV * p / (RDRY * t * (qv + ROVERRV))
    F["omega"][j] = -w[i][:-1] * rho * CON_G      # w at each mass level's bottom face, as hex hands TEMPO
import os
os.makedirs(a.out, exist_ok=True)
with open(f"{a.out}/gfs_in.bin", "wb") as f:
    np.array([len(SETS)], "<i8").tofile(f)
    for dtp, dti in SETS:
        np.array([ncol, nz, 1, 1], "<i8").tofile(f)      # one call, after a warm call (not the first step)
        np.array([dtp, dti, 1.0], "<f8").tofile(f)
        for k in ("tgrs", "prsl", "omega", "spechum", "qc", "qr", "qi", "qs", "qg", "ni", "nr"):
            F[k].astype("<f8").tofile(f)
        phii.astype("<f8").tofile(f)
json.dump({"ncol": ncol, "nz": nz, "sets": SETS, "columns": cat}, open(f"{a.out}/catalog.json", "w"))
print(f"{ncol} columns x {nz} levels, {len(SETS)} sets -> {a.out}")
