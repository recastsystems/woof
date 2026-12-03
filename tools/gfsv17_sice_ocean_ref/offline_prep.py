"""Forcing for a 24 h sea-ice run over every ice cell of the 60 km mesh (CPU).

Lowest-level state, radiation and precipitation every hour from the 60 km 24 h run
tempo-inner/runs/SEMI60-dt360-onecall-turbo32 (GFS 2024-05-21 00Z start); ice start from the GFS analysis
(ICEC, ICETK, ICETMP, WEASD) through gfs_sice_ocean.initial_ice_state; GFS f024 ICETK / ICETMP for the maps.
"""
import os
import sys
import numpy as np
import netCDF4 as nc
import eccodes
sys.path.insert(0, "stage")
from woof.core import gfs_sice_ocean as G

RUN = os.environ["GFSV17_FORECAST"]
INIT = os.environ["GFSV17_PHYSICS_INIT"]


def grib(path):
    out = {}
    with open(path, "rb") as f:
        while True:
            h = eccodes.codes_grib_new_from_file(f)
            if h is None:
                break
            sn = eccodes.codes_get(h, "shortName")
            ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
            v = eccodes.codes_get_values(h).reshape(nj, ni)
            v = np.where(v == eccodes.codes_get(h, "missingValue"), np.nan, v)
            out.setdefault(sn, v)
            eccodes.codes_release(h)
    return out


def near(v, lat, lon):
    j = np.clip(np.rint((90.0 - lat) / 0.25).astype(int), 0, 720)
    i = np.rint(np.mod(lon, 360.0) / 0.25).astype(int) % 1440
    return v[j, i]


s = nc.Dataset(INIT)
lat = np.degrees(np.asarray(s["latCell"][:], float)); lon = np.degrees(np.asarray(s["lonCell"][:], float))
land = np.asarray(s["landmask"][...], float).reshape(-1)
zgrid = np.asarray(s["zgrid"][:], float)
h0 = nc.Dataset(f"{RUN}/cuda-history.2024-05-21_00.00.00.nc")
xice = np.asarray(h0["xice"][0], float)
ice = (land < 0.5) & (xice >= 0.15)
idx = np.flatnonzero(ice)
print("ice cells", idx.size, "arctic", int((lat[idx] > 0).sum()), "antarctic", int((lat[idx] < 0).sum()))
g0 = grib("gfs/gfs.20240521.00z.ice.grib2"); g24 = grib("gfs/gfs.20240521.00z.f024.ice.grib2")
print("grib0", sorted(g0), "grib24", sorted(g24))
st = G.initial_ice_state(xice[idx], near(g0["sithick"], lat[idx], lon[idx]), near(g0["sit"], lat[idx], lon[idx]),
                         near(g0["sdwe"], lat[idx], lon[idx]))
frames = {k: [] for k in ("theta", "qv", "p1", "ps", "u1", "v1", "glw", "swd", "prec", "snow")}
prev = None
for hr in range(0, 25):
    d = nc.Dataset(f"{RUN}/cuda-history.2024-05-21_{hr:02d}.00.00.nc" if hr < 24 else f"{RUN}/cuda-history.2024-05-22_00.00.00.nc")
    acc = np.asarray(d["rainnc"][0], float)[idx] + np.asarray(d["rainc"][0], float)[idx]
    sacc = np.asarray(d["snownc"][0], float)[idx]
    frames["theta"].append(np.asarray(d["theta"][0, :, 0], float)[idx])
    frames["qv"].append(np.asarray(d["qv"][0, :, 0], float)[idx])
    frames["p1"].append(np.asarray(d["pressure"][0, :, 0], float)[idx])
    frames["ps"].append(np.asarray(d["surface_pressure"][0], float)[idx])
    frames["u1"].append(np.asarray(d["u_zonal"][0, :, 0], float)[idx])
    frames["v1"].append(np.asarray(d["v_meridional"][0, :, 0], float)[idx])
    frames["glw"].append(np.asarray(d["glw"][0], float)[idx])
    frames["swd"].append(np.asarray(d["swdown"][0], float)[idx])
    if prev is None:
        frames["prec"].append(np.zeros(idx.size)); frames["snow"].append(np.zeros(idx.size))
    else:
        frames["prec"].append(np.maximum(acc - prev[0], 0.0)); frames["snow"].append(np.maximum(sacc - prev[1], 0.0))
    prev = (acc, sacc)
    d.close()
out = {k: np.array(v) for k, v in frames.items()}
out.update({"idx": idx, "lat": lat[idx], "lon": lon[idx], "z1": 0.5 * (zgrid[idx, 1] - zgrid[idx, 0]),
            "gfs_icetk_f000": near(g0["sithick"], lat[idx], lon[idx]), "gfs_icetmp_f000": near(g0["sit"], lat[idx], lon[idx]),
            "gfs_icetk_f024": near(g24["sithick"], lat[idx], lon[idx]),
            "gfs_icetmp_f024": near(g24["sit"] if "sit" in g24 else g24["unknown"], lat[idx], lon[idx]),
            "gfs_icec_f024": near(g24["ci"], lat[idx], lon[idx])})
out.update({"init_" + k: v for k, v in st.items()})
np.savez_compressed("offline24_forcing.npz", **out)
print("wrote offline24_forcing.npz")
