"""Maps for the radiation-input reference: hour-24 AOD (550 nm) and clear-sky surface SW from the GFS v17 radiation
inputs on the 60 km mesh, the aerosol effect on clear-sky surface SW, and the 18-24 h mean clear-sky surface SW
beside the GFS forecast's own (CSDSF, 18-24 h average, gfs.20240521 00Z f024)."""
import os
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run, out = sys.argv[1:3]
grib = run + "/gfs_csdsf_f024.grib2"


def read_sw(path, ncol):
    f = open(path, "rb")
    n, nl = np.fromfile(f, "<i4", 2)
    a = [np.fromfile(f, "<f8", n) for _ in range(5)]
    return a  # aod, sw_aer, sw_noaer, coszen, (coszdg if present)


def cells_latlon(man_path):
    man = json.load(open(man_path))
    return np.asarray(man["cells"])


import netCDF4
h = netCDF4.Dataset(os.environ["GFSV17_FORECAST"] + "/"
                    "cuda-history.2024-05-22_00.00.00.nc")
lat_all = np.rad2deg(np.asarray(h["latCell"][:]))
lon_all = np.rad2deg(np.asarray(h["lonCell"][:]))
stats = {}

# ---- hour 24, full mesh
c24 = cells_latlon(run + "/mesh24.bin.json")
f = open(run + "/mesh24out.bin.sw", "rb")
n, nl = np.fromfile(f, "<i4", 2)
aod, swa, swn, cz = (np.fromfile(f, "<f8", n) for _ in range(4))
lat, lon = lat_all[c24], lon_all[c24]
lon = np.where(lon > 180, lon - 360, lon)
fig, ax = plt.subplots(3, 1, figsize=(12, 15))
s = ax[0].scatter(lon, lat, c=aod, s=1.2, cmap="YlOrBr", vmin=0, vmax=1.0, rasterized=True)
fig.colorbar(s, ax=ax[0], label="AOD 550 nm")
ax[0].set_title("gfs_v17 radiation inputs: MERRA-2 climatology AOD at 550 nm, 2024-05-22 00Z (hour 24), 60 km mesh")
day = cz > 0
s = ax[1].scatter(lon, lat, c=np.where(day, swa, np.nan), s=1.2, cmap="inferno", vmin=0, vmax=1100, rasterized=True)
fig.colorbar(s, ax=ax[1], label="W m-2")
ax[1].set_title("clear-sky downward SW at the surface with these aerosols (RRTMGP g112, radiation call 00Z)")
d = np.where(day, swa - swn, np.nan)
s = ax[2].scatter(lon, lat, c=d, s=1.2, cmap="RdBu_r", vmin=-120, vmax=120, rasterized=True)
fig.colorbar(s, ax=ax[2], label="W m-2")
ax[2].set_title("aerosol effect: clear-sky surface SW with minus without the MERRA-2 aerosols")
for a in ax:
    a.set_xlim(-180, 180); a.set_ylim(-90, 90); a.set_aspect("equal")
fig.tight_layout(); fig.savefig(out + "/aod550-and-clearsky-sw-h24.png", dpi=110)
stats["h24"] = {"aod_global_mean_area_unweighted": float(aod.mean()), "aod_max": float(aod.max()),
                "aod_p99": float(np.percentile(aod, 99)), "daylit_cells": int(day.sum()),
                "sw_effect_mean_daylit": float(np.nanmean(d)), "sw_effect_min": float(np.nanmin(d))}

# ---- 18-24 h mean clear-sky surface SW (hourly radiation calls, hour-mean cos zenith) beside GFS CSDSF
nm = lat_all.size
A = np.zeros(nm); AN = np.zeros(nm); CNT = np.zeros(nm, int)
for hh in (18, 19, 20, 21, 22, 23):
    c = cells_latlon(run + f"/mesh{hh}.bin.json")
    g = open(run + f"/mesh{hh}out.bin.sw", "rb")
    n, nl = np.fromfile(g, "<i4", 2)
    _, sa, sn, czn, czd = (np.fromfile(g, "<f8", n) for _ in range(5))
    ratio = np.where(czn > 0, czd / np.where(czn > 0, czn, 1.0), 0.0)
    A[c] += sa * ratio / 6.0; AN[c] += sn * ratio / 6.0; CNT[c] += 1
cells = np.where(CNT == 6)[0]          # cells sampled at all six radiation calls
acc, accn = A[cells], AN[cells]
sys.path.insert(0, run + "/../../pylib")
import eccodes as ec
gh = ec.codes_grib_new_from_file(open(grib, "rb"))
ni, nj = ec.codes_get(gh, "Ni"), ec.codes_get(gh, "Nj")
gv = ec.codes_get_values(gh).reshape(nj, ni)
glat = ec.codes_get_array(gh, "latitudes").reshape(nj, ni)[:, 0]
lat, lon = lat_all[cells], lon_all[cells] % 360.0
jj = np.abs(glat[None, :] - lat[:, None]).argmin(axis=1)
ii = np.round(lon / (360.0 / ni)).astype(int) % ni
gfs = gv[jj, ii]
lonp = np.where(lon > 180, lon - 360, lon)
fig, ax = plt.subplots(3, 1, figsize=(12, 15))
for a, v, t in ((ax[0], acc, "hex gfs_v17 radiation inputs + RRTMGP: clear-sky surface SW, 18-24 h mean"),
                (ax[1], gfs, "GFS forecast (gfs.20240521 00Z f024 CSDSF, 18-24 h average)")):
    s = a.scatter(lonp, lat, c=v, s=2, cmap="inferno", vmin=0, vmax=700, rasterized=True)
    fig.colorbar(s, ax=a, label="W m-2"); a.set_title(t)
dd = acc - gfs
s = ax[2].scatter(lonp, lat, c=dd, s=2, cmap="RdBu_r", vmin=-60, vmax=60, rasterized=True)
fig.colorbar(s, ax=ax[2], label="W m-2")
ax[2].set_title("hex minus GFS (nearest GFS grid point)")
for a in ax:
    a.set_xlim(-180, 180); a.set_ylim(-90, 90); a.set_aspect("equal")
fig.tight_layout(); fig.savefig(out + "/clearsky-sw-18-24h-vs-gfs.png", dpi=110)
lit = gfs > 5
stats["h18_24"] = {"cells": int(cells.size), "lit_cells": int(lit.sum()),
                   "mean_hex": float(acc[lit].mean()), "mean_gfs": float(gfs[lit].mean()),
                   "mean_diff": float(dd[lit].mean()), "rmsd": float(np.sqrt((dd[lit] ** 2).mean())),
                   "corr": float(np.corrcoef(acc[lit], gfs[lit])[0, 1]),
                   "mean_diff_without_aerosols": float((accn - gfs)[lit].mean())}
json.dump(stats, open(out + "/maps-stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
