"""Pick real columns from the 60 km case and write the radiation-group test input.

Columns come from one hourly history of the 60 km global case (hex 0.7.0 candidate,
GFS 2024-05-21T00 start). The state (p, T, qv, hydrometeors, ni, nc, skin temperature,
sea ice, land mask, terrain) is the model's own. Inputs the history does not carry are
built here and labelled as such in the manifest: interface pressures (log-mean of the
neighbouring layers, surface pressure at the bottom), ozone (RFMIP median profile by
pressure), effective radii (closed-form TEMPO-style stand-ins), surface albedo and
emissivity (simple class values), convective cloud water (synthetic, only in convecting
columns). Both the Fortran reference and the GPU kernel read the same file, so these
stand-ins do not enter the comparison.

Layout (stream, little-endian): int32 header, float64 scalars, float64 arrays in
Fortran order (column fastest), levels bottom-first as GFS orders them.
"""
import json
import sys

import netCDF4
import numpy as np

hist, init, clim, out = sys.argv[1:5]
ncol_want = int(sys.argv[5]) if len(sys.argv) > 5 else 2048
rng = np.random.default_rng(20261201)

h = netCDF4.Dataset(hist)
i0 = netCDF4.Dataset(init)
lat = np.asarray(h["latCell"][:], dtype=np.float64)
lon = np.asarray(h["lonCell"][:], dtype=np.float64)
ter = np.asarray(h["ter"][:], dtype=np.float64)
land = np.asarray(i0["landmask"][:], dtype=np.int32)
albbck = np.asarray(i0["sfc_albbck"][0], dtype=np.float64)
xice = np.asarray(h["xice"][0], dtype=np.float64)
tsk = np.asarray(h["tsk"][0], dtype=np.float64)
psfc = np.asarray(h["surface_pressure"][0], dtype=np.float64)
cuprec = np.asarray(h["cuprec"][0], dtype=np.float64)
xtime = "".join(c.decode() for c in h["xtime"][0].tolist() if c)
yy, mo, dd = int(xtime[0:4]), int(xtime[5:7]), int(xtime[8:10])
hh, mi = int(xtime[11:13]), int(xtime[14:16])

# Cosine of the solar zenith angle, rough, only to pick polar-night columns.
doy = (np.datetime64(f"{yy:04d}-{mo:02d}-{dd:02d}") - np.datetime64(f"{yy:04d}-01-01")).astype(int) + 1
dec = np.deg2rad(23.44) * np.sin(2 * np.pi * (284 + doy) / 365.0)
ha = np.deg2rad((hh + mi / 60.0 - 12.0) * 15.0) + lon
cz = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha)

qc_all = h["qc"][0]
qi_all = h["qi"][0]
colw = np.asarray(qc_all[:, :].sum(axis=1) + qi_all[:, :].sum(axis=1), dtype=np.float64)

sea = np.where((land == 0) & (xice < 0.01))[0]
lowland = np.where((land == 1) & (ter < 1500.0) & (xice < 0.01))[0]
high = np.where((land == 1) & (ter > 2500.0))[0]
ice = np.where(xice > 0.5)[0]
trop = np.where(np.abs(lat) < np.deg2rad(20.0))[0]
deep = trop[np.argsort(-colw[trop])[:4000]]
night = np.where((cz < -0.05) & (lat < np.deg2rad(-66.0)))[0]
groups = [("sea", sea, 400), ("land", lowland, 400), ("high_terrain", high, 250), ("sea_ice", ice, 250),
          ("tropical_deep_convection", deep, 250), ("polar_night", night, 250)]
chosen, labels = [], []
for name, pool, n in groups:
    pool = np.setdiff1d(pool, np.asarray(chosen, dtype=np.int64))
    take = rng.choice(pool, size=min(n, pool.size), replace=False)
    chosen.extend(take.tolist())
    labels.extend([name] * take.size)
rest = np.setdiff1d(np.arange(lat.size), np.asarray(chosen))
take = rng.choice(rest, size=ncol_want - len(chosen), replace=False)
chosen.extend(take.tolist())
labels.extend(["anywhere"] * take.size)
idx = np.asarray(chosen, dtype=np.int64)
order = np.argsort(idx)
idx, labels = idx[order], [labels[k] for k in order]
ncol = idx.size

def lev(name):
    return np.asarray(h[name][0, idx, :], dtype=np.float64)  # (ncol, nlev) bottom-first

p = lev("pressure")
theta = lev("theta")
qv, qc, qi, qr, qs, qg = (lev(v) for v in ("qv", "qc", "qi", "qr", "qs", "qg"))
ni, nc = lev("ni"), lev("nc")
nlev = p.shape[1]
rd_cp = 287.05 / 1004.6
t = theta * (p / 1.0e5) ** rd_cp
qv_spec = qv / (1.0 + qv)  # mixing ratio -> specific humidity, as GFS tracer 1

lp = np.log(p)
plev = np.empty((ncol, nlev + 1))
plev[:, 0] = np.maximum(psfc[idx], p[:, 0] * 1.0001)
plev[:, 1:nlev] = np.exp(0.5 * (lp[:, :-1] + lp[:, 1:]))
plev[:, nlev] = np.exp(lp[:, -1] + 0.5 * (lp[:, -1] - lp[:, -2]))

cj = json.load(open(clim))
pc = np.asarray(cj["pressure_layer_pa"], dtype=np.float64)
oc = np.asarray(cj["ozone_vmr"], dtype=np.float64)
o = np.argsort(pc)
o3_vmr = np.interp(np.log(p), np.log(pc[o]), oc[o])
o3_mmr = o3_vmr * 47.9982 / 28.9644

rho = lev("rho")
# Stand-in radii (microns), TEMPO-style closed forms on the model's own qc/nc, qi/ni, qs.
lam_c = np.cbrt(np.pi * 1000.0 * np.maximum(nc, 1.0e6) / (6.0 * np.maximum(qc * rho, 1.0e-12)))
effc = np.clip(np.where(qc > 1.0e-12, 0.5 * 1.0e6 / lam_c * 1.5, 2.49), 2.49, 50.0)
effi = np.clip(np.where(qi > 1.0e-12, 0.5e6 * np.cbrt(6.0 * qi * rho / (np.pi * 890.0 * np.maximum(ni * rho, 1.0))), 2.49), 2.49, 125.0)
effs = np.clip(np.where(qs > 1.0e-12, 50.0 + 2.0e5 * qs, 25.0), 25.0, 999.0)

cnvw = np.zeros_like(p)
conv = cuprec[idx] > 0.0
prof = 2.0e-5 * np.exp(-(((p - 50000.0) / 20000.0) ** 2))
cnvw[conv, :] = prof[conv, :]

isice = xice[idx] > 0.5
isl = land[idx] == 1
alb = np.where(isice, 0.60, np.where(isl, np.clip(albbck[idx], 0.05, 0.8), 0.06))
alb_dif = np.where(isice, 0.55, np.where(isl, alb, 0.06))
semis = np.where(isice, 0.99, np.where(isl, 0.95, 0.97))
lsmask = np.where(isl, 1.0, np.where(isice, 2.0, 0.0))
dx = np.full(ncol, 60000.0)

sec = float(int(sys.argv[6])) if len(sys.argv) > 6 else 3600.0 * hh  # seconds since the start
dt = 360.0
kdt = int(round((sec + dt) / dt))
with open(out, "wb") as f:
    np.asarray([ncol, nlev, yy, mo, dd, hh, mi, kdt, 2024, 5, 21, 0, lat.size], dtype="<i4").tofile(f)
    np.asarray(idx, dtype="<i4").tofile(f)
    np.asarray([dt, 3600.0, sec], dtype="<f8").tofile(f)
    for a in (lat[idx], lon[idx], tsk[idx], semis, alb, alb_dif, alb, alb_dif, lsmask, dx):
        np.asarray(a, dtype="<f8").tofile(f)
    for a in (p, t, qv_spec, qc, qi, qr, qs, qg, ni, o3_mmr, effc, effi, effs, cnvw):
        np.asarray(a.T, dtype="<f8").tofile(f)  # (nlev, ncol) C-order == Fortran (ncol, nlev)
    np.asarray(plev.T, dtype="<f8").tofile(f)

man = {"history": hist, "valid": xtime, "ncol": int(ncol), "nlev": int(nlev), "cells": idx.tolist(),
       "labels": labels, "counts": {g: labels.count(g) for g in sorted(set(labels))},
       "built_here_not_from_the_model": ["p_lev (log-mean of neighbouring layers; surface pressure at the bottom)",
                                          "ozone (RFMIP median profile by pressure)", "effective radii (closed-form stand-ins)",
                                          "surface albedo and emissivity (class values)", "convective cloud water (synthetic, convecting columns)"],
       "sec_since_start": sec, "kdt": kdt}
json.dump(man, open(out + ".json", "w"), indent=1)
print(json.dumps(man["counts"]), ncol, nlev, xtime, "kdt", kdt)
