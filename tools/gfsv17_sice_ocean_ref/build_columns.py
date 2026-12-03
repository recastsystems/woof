"""Build real c55 columns for the sfc_sice / sfc_ocean reference test.

State: the 60 km case's hour-1 history (GFS 2024-05-21 00Z start) for the lowest model level, surface
pressure, radiation and precipitation; static fields from its physics-init file; sea-ice thickness,
ice surface temperature and snow from the GFS analysis GRIB2 (ICETK, ICETMP, WEASD, SNOD, ICEC) of the
same cycle, nearest 0.25 degree point.  Exchange coefficients are a neutral log profile (sfc_diff has its
own reference; these schemes take cm/ch/fm/fm10 as inputs).  Writes X(n, 55) binary64 in the
field order of ref_sio.F90 / woof.core.gfs_sice_ocean.COLUMN_FIELDS.

usage: python build_columns.py OUT.bin [--ncols-per-class ...]
"""
import os
import sys, json
import numpy as np
import netCDF4 as nc
import eccodes

C = os.environ["GFSV17_CASE"]
HIST = f"{C}/forecast/cuda-history.2024-05-21_01.00.00.nc"
INIT = f"{C}/forecast.physics-init.nc"
GRIB = os.environ["GFSV17_ICE_GRIB"]

FIELDS = ["ps", "u1", "v1", "t1", "q1", "prsl1", "prslki", "prsik1", "prslk1", "wind",
          "tsfc_wat", "cm_wat", "ch_wat", "fm_wat", "fm10_wat", "cm_ice", "ch_ice", "semis_ice",
          "dlwflx_ice", "sfcnsw", "sfcdsw", "srflag", "hice", "fice", "tice", "weasd_ice",
          "tprcp_ice", "tiice1", "tiice2", "ep1d_ice", "snowd_ice", "qss_ice", "qss_wat", "snowmt",
          "gflx_ice", "cmm_ice", "chh_ice", "evap_ice", "evap_wat", "hflx_ice", "hflx_wat", "wet",
          "islmsk_cice", "flag_iter", "use_lake_model", "qsurf_wat", "cmm_wat", "chh_wat",
          "gflx_wat", "ep1d_wat", "usfco", "vsfco", "column_class", "lat", "lon"]
assert len(FIELDS) == 55

con_rd, con_cp, con_tice = 2.8705e+2, 1.0046e+3, 2.7120e+2
rocp = con_rd / con_cp
TFW_K = 273.15 - 1.8           # sfc_sice ice-bottom freezing point (tfw = -1.8 C)


def grib_fields(path, wanted):
    out = {}
    with open(path, "rb") as f:
        while True:
            h = eccodes.codes_grib_new_from_file(f)
            if h is None:
                break
            try:
                key = (eccodes.codes_get(h, "shortName"), eccodes.codes_get(h, "typeOfLevel"))
                name = eccodes.codes_get(h, "parameterName") if False else None
                sn = eccodes.codes_get(h, "shortName")
                # pgrb2 short names: ci (ICEC), sithick (ICETK), ist (ICETMP), sdwe (WEASD), sde (SNOD), lsm
                if sn == "unknown":
                    sn = "d%d.%d.%d" % (eccodes.codes_get(h, "discipline"), eccodes.codes_get(h, "parameterCategory"),
                                        eccodes.codes_get(h, "parameterNumber"))
                print("grib message", sn)
                if sn in wanted and eccodes.codes_get(h, "typeOfLevel") == "surface" and sn not in out:
                    ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
                    v = eccodes.codes_get_values(h).reshape(nj, ni)
                    miss = eccodes.codes_get(h, "missingValue")
                    v = np.where(v == miss, np.nan, v)
                    out[sn] = (v, eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees"),
                               eccodes.codes_get(h, "iDirectionIncrementInDegrees"))
            finally:
                eccodes.codes_release(h)
    return out


def nearest(field, lat, lon):
    v, lat0, d = field
    nj, ni = v.shape
    j = np.clip(np.rint((lat0 - lat) / d).astype(int), 0, nj - 1)   # GFS 0.25: north to south
    i = np.rint((np.mod(lon, 360.0)) / d).astype(int) % ni
    return v[j, i]


def main():
    out = sys.argv[1]
    per = {1: 256, 2: 1024, 3: 1024, 4: 512, 5: 1024, 6: 256}
    h = nc.Dataset(HIST); s = nc.Dataset(INIT)
    lat = np.degrees(h["latCell"][:]).astype(float); lon = np.degrees(h["lonCell"][:]).astype(float)
    g = lambda d, k, *ix: np.asarray(d[k][(0,) + ix] if d[k].dimensions[0] == "Time" else d[k][ix], float)
    theta1 = np.asarray(h["theta"][0, :, 0], float); qv1 = np.asarray(h["qv"][0, :, 0], float)
    p1 = np.asarray(h["pressure"][0, :, 0], float); ps = np.asarray(h["surface_pressure"][0], float)
    u1 = np.asarray(h["u_zonal"][0, :, 0], float); v1 = np.asarray(h["v_meridional"][0, :, 0], float)
    xice = np.asarray(h["xice"][0], float); glw = np.asarray(h["glw"][0], float)
    swd = np.asarray(h["swdown"][0], float)
    rainnc = np.asarray(h["rainnc"][0], float); rainc = np.asarray(h["rainc"][0], float)
    snownc = np.asarray(h["snownc"][0], float)
    landmask = np.asarray(s["landmask"][0] if s["landmask"].dimensions[0] == "Time" else s["landmask"][:], float)
    ter = np.asarray(s["ter"][:], float)
    zgrid = np.asarray(s["zgrid"][:], float)
    sst = np.asarray(s["sst"][0], float)
    area = np.asarray(s["areaCell"][:], float)
    gr = grib_fields(GRIB, {"ci", "sithick", "ist", "sdwe", "sde", "icetk", "icetmp", "lsm", "t", "sit"})
    print("grib fields", sorted(gr))
    hice_g = nearest(gr["sithick"], lat, lon)
    tice_g = nearest(gr["sit"], lat, lon)
    weasd_g = nearest(gr["sdwe"], lat, lon)

    # classes (first that fits, harness numbering)
    ocean = landmask < 0.5
    polar_night = lat < -69.8          # 21 May: sun below the horizon all day south of ~69.8 S
    cls = np.zeros(lat.size, int)
    cls[(~ocean) & (ter > 2000.0)] = 6
    cls[(~ocean) & (ter <= 2000.0)] = 1
    icy = ocean & (xice >= 0.15)
    cls[icy] = 3
    cls[icy & (lat < -60.0)] = 5         # Antarctic ice: polar night or its twilight edge
    cls[icy & polar_night] = 5
    deep = ocean & (~icy) & (np.abs(lat) < 20.0) & (rainc > 2.0)
    cls[deep] = 4
    cls[ocean & (~icy) & (~deep)] = 2
    rng = np.random.default_rng(20240521)
    pick = []
    for c, k in per.items():
        idx = np.flatnonzero(cls == c)
        take = rng.choice(idx, size=min(k, idx.size), replace=False)
        pick.append(np.sort(take)); print("class", c, "available", idx.size, "taken", take.size)
    pick = np.concatenate(pick)
    n = pick.size
    X = np.zeros((55, n))
    F = {k: X[i] for i, k in enumerate(FIELDS)}
    P = lambda a: a[pick]
    F["ps"][:] = P(ps); F["prsl1"][:] = P(p1)
    F["t1"][:] = P(theta1) * (P(p1) / 1.0e5) ** rocp
    F["q1"][:] = P(qv1) / (1.0 + P(qv1))
    F["u1"][:] = P(u1); F["v1"][:] = P(v1)
    F["wind"][:] = np.maximum(np.sqrt(P(u1) ** 2 + P(v1) ** 2), 1.0)
    F["prsik1"][:] = (P(ps) / 1.0e5) ** rocp
    F["prslk1"][:] = (P(p1) / 1.0e5) ** rocp
    F["prslki"][:] = F["prsik1"] / F["prslk1"]
    z1 = 0.5 * (zgrid[pick, 1] - zgrid[pick, 0])
    k = 0.4
    for sfx, z0 in (("wat", 2.0e-4), ("ice", 1.0e-3)):
        lm = np.log(z1 / z0); lh = np.log(z1 / (0.1 * z0))
        F["cm_" + sfx][:] = (k / lm) ** 2
        F["ch_" + sfx][:] = k * k / (lm * lh)
        if sfx == "wat":
            F["fm_wat"][:] = lm; F["fm10_wat"][:] = np.log(10.0 / z0)
    fice = np.clip(P(xice), 0.0, 1.0)
    isice = P(cls) == 3
    isice |= P(cls) == 5
    fice = np.where(isice, fice, 0.0)
    F["fice"][:] = fice
    hice = np.where(np.isfinite(P(hice_g)) & (P(hice_g) > 0), P(hice_g), 1.0)
    F["hice"][:] = np.where(isice, hice, 0.0)
    tis = np.where(np.isfinite(P(tice_g)), P(tice_g), np.minimum(P(sst), con_tice))
    tis = np.minimum(tis, 273.15)
    F["tice"][:] = np.where(isice, tis, 0.0)
    # interior ice temperature: steady conduction between the surface and the freezing base, at the
    # layer mid-points hice/4 and 3 hice/4 (GFS pgrb2 carries no tiice)
    F["tiice1"][:] = np.where(isice, tis + 0.25 * (TFW_K - tis), 0.0)
    F["tiice2"][:] = np.where(isice, tis + 0.75 * (TFW_K - tis), 0.0)
    we = np.where(np.isfinite(P(weasd_g)), np.maximum(P(weasd_g), 0.0), 0.0)
    F["weasd_ice"][:] = np.where(isice, we, 0.0)
    F["snowd_ice"][:] = F["weasd_ice"] / 0.33
    open_sst = np.where(P(sst) > 200.0, P(sst), 271.2)
    F["tsfc_wat"][:] = np.where(isice, np.maximum(tis, con_tice), open_sst)
    alb_ice = np.where(F["weasd_ice"] > 0.0, 0.75, 0.6)
    sw = np.maximum(P(swd), 0.0)
    F["sfcdsw"][:] = sw
    F["sfcnsw"][:] = sw * (1.0 - (fice * alb_ice + (1.0 - fice) * 0.06))
    F["semis_ice"][:] = 0.97
    F["dlwflx_ice"][:] = 0.97 * P(glw)
    prec = P(rainnc) + P(rainc)                                  # mm in the first hour
    F["tprcp_ice"][:] = prec * 1.0e-3 / 10.0                     # m in one 360 s step
    F["srflag"][:] = np.where(P(rainnc) > 0.0, np.clip(P(snownc) / np.maximum(P(rainnc), 1e-30), 0, 1), 0.0)
    ocean_p = P(landmask) < 0.5
    F["wet"][:] = (ocean_p & ((~isice) | (fice < 1.0))).astype(float)
    F["islmsk_cice"][:] = np.where(isice, 2.0, np.where(ocean_p, 0.0, 1.0))
    F["flag_iter"][:] = 1.0
    F["column_class"][:] = P(cls); F["lat"][:] = P(lat); F["lon"][:] = P(lon)
    with open(out, "wb") as f:
        np.array([n, 55], dtype="<i8").tofile(f)
        np.ascontiguousarray(X).astype("<f8").tofile(f)   # Fortran X(n,55): field-major
    meta = {"n": int(n), "cells": pick.tolist(), "history": HIST, "init": INIT, "grib": GRIB,
            "classes": {str(c): int((P(cls) == c).sum()) for c in per}}
    json.dump(meta, open(out + ".json", "w"))
    print("wrote", out, n, "columns", meta["classes"])


if __name__ == "__main__":
    main()
