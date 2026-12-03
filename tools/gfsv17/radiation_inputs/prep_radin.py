"""Real columns of the 60 km case for the GFS v17 radiation-input reference test.

Columns come from one hourly history of the 60 km global case (hex 0.7.0 candidate, GFS 2024-05-21T00 start)
and its init file. The atmosphere (p, T, qv, hydrometeors, surface pressure, skin temperature, sea ice, snow, land
mask, terrain, orography standard deviation) is the model's own. Inputs neither file carries are built here and
listed in the manifest (interface pressures, roughness, land-model albedo and emissivity, lake fraction, ozone).
The Fortran reference and the GPU kernels read the same file, so the stand-ins do not enter the comparison.

Layout (stream, little-endian): int32 header[16], float64 scalars[3], float64 per-column fields, then
(col, lev) fields in Fortran order (column fastest), levels bottom-first as GFS orders them, then p_lev.
"""
import json
import sys

import netCDF4
import numpy as np

hist, init, out = sys.argv[1:4]
ncol_want = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
fhour = float(sys.argv[5]) if len(sys.argv) > 5 else 24.0
rng = np.random.default_rng(20261201)

h = netCDF4.Dataset(hist)
i0 = netCDF4.Dataset(init)
lat = np.asarray(h["latCell"][:], dtype=np.float64)
lon = np.asarray(h["lonCell"][:], dtype=np.float64)
lon = np.mod(lon, 2.0 * np.pi)   # GFS hands its schemes longitude in [0, 2 pi) (history writes -pi..pi)
ter = np.asarray(h["ter"][:], dtype=np.float64)
land = np.asarray(i0["landmask"][:], dtype=np.int32)
xice = np.asarray(h["xice"][0], dtype=np.float64)
tsk = np.asarray(h["tsk"][0], dtype=np.float64)
t2 = np.asarray(h["t2"][0], dtype=np.float64)
psfc = np.asarray(h["surface_pressure"][0], dtype=np.float64)
snowh = np.asarray(h["snowh"][0], dtype=np.float64)      # m
snow = np.asarray(h["snow"][0], dtype=np.float64)        # kg m-2
cuprec = np.asarray(h["cuprec"][0], dtype=np.float64)
var2d = np.asarray(i0["var2d"][0] if i0["var2d"].ndim > 1 else i0["var2d"][:], dtype=np.float64)
albbck = np.asarray(i0["sfc_albbck"][0], dtype=np.float64)
snowc0 = np.asarray(i0["snowc"][0], dtype=np.float64)
xtime = "".join(c.decode() for c in h["xtime"][0].tolist() if c)
yy, mo, dd = int(xtime[0:4]), int(xtime[5:7]), int(xtime[8:10])
hh, mi = int(xtime[11:13]), int(xtime[14:16])

doy = (np.datetime64(f"{yy:04d}-{mo:02d}-{dd:02d}") - np.datetime64(f"{yy:04d}-01-01")).astype(int) + 1
dec = np.deg2rad(23.44) * np.sin(2 * np.pi * (284 + doy) / 365.0)
ha = np.deg2rad((hh + mi / 60.0 - 12.0) * 15.0) + lon
cz = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha)

colw = np.asarray(h["qc"][0].sum(axis=1) + h["qi"][0].sum(axis=1), dtype=np.float64)
sea = np.where((land == 0) & (xice < 0.01))[0]
lowland = np.where((land == 1) & (ter < 1500.0) & (xice < 0.01))[0]
high = np.where((land == 1) & (ter > 2000.0))[0]
ice = np.where(xice > 0.15)[0]
trop = np.where(np.abs(lat) < np.deg2rad(20.0))[0]
deep = trop[np.argsort(-colw[trop])[:4000]]
night = np.where((cz < -0.05) & (lat < np.deg2rad(-60.0)))[0]
snowland = np.where((land == 1) & (snowh > 0.01))[0]
groups = [("sea", sea, 350), ("land", lowland, 350), ("high_terrain", high, 250), ("sea_ice", ice, 250),
          ("tropical_deep_convection", deep, 250), ("polar_night", night, 250), ("snow_land", snowland, 150)]
chosen, labels = [], []
for name, pool, n in groups:
    pool = np.setdiff1d(pool, np.asarray(chosen, dtype=np.int64))
    take = rng.choice(pool, size=min(n, pool.size), replace=False)
    chosen.extend(take.tolist())
    labels.extend([name] * take.size)
rest = np.setdiff1d(np.arange(lat.size), np.asarray(chosen))
take = rng.choice(rest, size=max(0, ncol_want - len(chosen)), replace=False)
chosen.extend(take.tolist())
labels.extend(["anywhere"] * take.size)
idx = np.asarray(chosen, dtype=np.int64)
if ncol_want < 0:   # a fixed stride of the mesh (same cells in every frame), for time means and maps
    idx = np.arange(0, lat.size, -ncol_want, dtype=np.int64)
    labels = ["stride"] * idx.size
order = np.argsort(idx)
idx, labels = idx[order], [labels[k] for k in order]
ncol = idx.size


def lev(name):
    return np.asarray(h[name][0, idx, :], dtype=np.float64)


p = lev("pressure")
theta = lev("theta")
qv, qc, qi, qr, qs, qg = (lev(v) for v in ("qv", "qc", "qi", "qr", "qs", "qg"))
ni = lev("ni")
nlev = p.shape[1]
t = theta * (p / 1.0e5) ** (287.05 / 1004.6)
q = qv / (1.0 + qv)
lp = np.log(p)
plev = np.empty((ncol, nlev + 1))
plev[:, 0] = np.maximum(psfc[idx], p[:, 0] * 1.0001)
plev[:, 1:nlev] = np.exp(0.5 * (lp[:, :-1] + lp[:, 1:]))
plev[:, nlev] = np.exp(lp[:, -1] + 0.5 * (lp[:, -1] - lp[:, -2]))
o3 = 1.0e-7 + 8.0e-6 * np.exp(-((np.log(p / 1000.0)) ** 2) / 2.0)   # stand-in, mass mixing ratio

isl = land[idx] == 1
fice = np.where(isl, 0.0, np.clip(xice[idx], 0.0, 1.0))
lsmask = np.where(isl, 1.0, np.where(fice >= 0.15, 2.0, 0.0))
landfrac = np.where(isl, 1.0, 0.0)
lakefrac = np.zeros(ncol)
snod = snowh[idx] * 1000.0                                         # mm
snodl = np.where(isl, snod, 0.0)
snodi = np.where(~isl, snod, 0.0)
sncovr = np.where(isl, np.clip(np.where(snow[idx] > 0.0, np.minimum(1.0, snow[idx] / 10.0), snowc0[idx]), 0.0, 1.0), 0.0)
sncovr_ice = np.zeros(ncol)
zorl = np.where(isl, 10.0 + 0.05 * np.clip(ter[idx], 0.0, 2000.0), np.where(fice > 0.0, 1.0, 0.02))   # cm
hprime = np.clip(var2d[idx], 0.0, None)
tisfc = np.where(fice > 0.0, np.minimum(tsk[idx], 271.2 + 0.0), tsk[idx])
ab = np.clip(albbck[idx], 0.05, 0.8)
snowy = sncovr > 0.0
avd = np.where(snowy, ab * (1 - sncovr) + 0.8 * sncovr, ab)
albdvis = avd * 0.95
albdnir = np.minimum(0.99, avd * 1.3)
albivis = avd
albinir = np.minimum(0.99, avd * 1.25)
semis_lnd = np.where(snowy, 0.95 * (1 - sncovr) + 0.99 * sncovr, 0.95 - 0.02 * (ab - 0.05))
semis_ice = np.full(ncol, 0.96)
dx = np.full(ncol, 60000.0)
sec = fhour * 3600.0
dt = 360.0
kdt = int(round((sec + dt) / dt))

with open(out, "wb") as f:
    np.asarray([ncol, nlev, yy, mo, dd, hh, mi, kdt, 2024, 5, 21, 0, lat.size, 0, 0, 0], dtype="<i4").tofile(f)
    np.asarray(idx, dtype="<i4").tofile(f)
    np.asarray([dt, 3600.0, sec], dtype="<f8").tofile(f)
    for a in (lat[idx], lon[idx], tsk[idx], t2[idx], lsmask, landfrac, lakefrac, fice, snodl, snodi, sncovr,
              sncovr_ice, zorl, hprime, tisfc, albdvis, albdnir, albivis, albinir, semis_lnd, semis_ice, dx):
        np.asarray(a, dtype="<f8").tofile(f)
    for a in (p, t, q, qc, qi, qr, qs, qg, ni, o3):
        np.asarray(a.T, dtype="<f8").tofile(f)
    np.asarray(plev.T, dtype="<f8").tofile(f)

man = {"history": hist, "init": init, "valid": xtime.strip(), "fhour": fhour, "ncol": int(ncol), "nlev": int(nlev),
       "cells": idx.tolist(), "labels": labels, "counts": {g: labels.count(g) for g in sorted(set(labels))},
       "built_here_not_from_the_model": [
           "p_lev (log-mean of neighbouring layers; surface pressure at the bottom)",
           "ozone (smooth stand-in profile; the radiation inputs do not read it)",
           "roughness zorl (class values)", "land-model albedos and emissivity (from sfc_albbck and snow cover)",
           "lake fraction 0", "snow cover over land from SWE", "sea-ice skin temperature capped at 271.2 K"],
       "sec_since_start": sec, "kdt": kdt}
json.dump(man, open(out + ".json", "w"), indent=1)
print(json.dumps(man["counts"]), ncol, nlev, xtime.strip(), "kdt", kdt)
