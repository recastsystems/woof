"""Pick real columns from the 60 km case's own hourly history and write the
reference driver's forcing file.

Strata (cell counts): tropical ocean, mid-latitude ocean, high-latitude ocean
(Arctic polar day and Southern Ocean polar night), partly ice-covered water,
deep convection over ocean (heaviest 24 h rain), land and high terrain (the
scheme's skip path).  Lowest-model-level state comes from the history's own
theta, pressure, qv and winds; z1 is the hypsometric height of the lowest
mid-layer above the surface; net surface shortwave over water takes a 0.06
albedo; precipitation is the hourly change in rainc + rainnc.
"""
import argparse, json, struct
from pathlib import Path
import numpy as np
import netCDF4

RD, RV, G, CP = 287.05, 461.50, 9.80665, 1004.6
P0 = 1.0e5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", required=True, type=Path)
    ap.add_argument("--static", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--hours", type=int, default=24)
    ap.add_argument("--dt", type=int, default=360)
    ap.add_argument("--seed", type=int, default=20261201)
    a = ap.parse_args()
    import datetime as _dt
    t0 = _dt.datetime(2024, 5, 21)
    files = [a.history / (t0 + _dt.timedelta(hours=h)).strftime("cuda-history.%Y-%m-%d_%H.00.00.nc") for h in range(a.hours + 1)]
    with netCDF4.Dataset(a.static) as s:
        landmask = np.asarray(s["landmask"][:])
        area = np.asarray(s["areaCell"][:], dtype=np.float64)
    with netCDF4.Dataset(files[0]) as d:
        lat = np.asarray(d["latCell"][:], dtype=np.float64)
        lon = np.asarray(d["lonCell"][:], dtype=np.float64)
        ter = np.asarray(d["ter"][:], dtype=np.float64)
        tsk0 = np.asarray(d["tsk"][0], dtype=np.float64)
        xice0 = np.asarray(d["xice"][0], dtype=np.float64)
    if np.abs(lat).max() > 7:  # degrees
        lat, lon = np.radians(lat), np.radians(lon)
    with netCDF4.Dataset(files[-1]) as d:
        rain24 = np.asarray(d["rainc"][0] + d["rainnc"][0], dtype=np.float64)
    latd = np.degrees(lat)
    rng = np.random.default_rng(a.seed)
    water = landmask == 0
    open_water = water & (xice0 < 0.15)
    partial_ice = water & (xice0 >= 0.15) & (xice0 < 1.0)
    picks = {}
    def take(name, mask, n):
        idx = np.flatnonzero(mask)
        taken = set().union(*picks.values()) if picks else set()
        idx = np.array([i for i in idx if i not in taken])
        picks[name] = rng.choice(idx, size=min(n, idx.size), replace=False) if idx.size else np.array([], int)
    conv = open_water & (np.abs(latd) < 30)
    thr = np.quantile(rain24[conv], 0.97)
    take("deep_convection_ocean", conv & (rain24 >= thr), 320)
    take("tropical_ocean", open_water & (np.abs(latd) < 23.5), 800)
    take("midlatitude_ocean", open_water & (np.abs(latd) >= 23.5) & (np.abs(latd) < 60), 600)
    take("arctic_polar_day_ocean", open_water & (latd >= 60), 180)
    take("southern_polar_night_ocean", open_water & (latd <= -60), 220)
    take("partly_ice_covered_water", partial_ice, 200)
    take("high_terrain_land", (landmask == 1) & (ter > 2500), 120)
    take("land", (landmask == 1) & (ter <= 2500), 180)
    cols = np.concatenate([picks[k] for k in picks]).astype(np.int64)
    ncol = cols.size
    nframe = a.hours + 1
    frames = np.zeros((nframe, 10, ncol))
    rain_prev = None
    for h, f in enumerate(files):
        with netCDF4.Dataset(f) as d:
            th = np.asarray(d["theta"][0, cols, 0], dtype=np.float64)
            p1 = np.asarray(d["pressure"][0, cols, 0], dtype=np.float64)
            qv = np.asarray(d["qv"][0, cols, 0], dtype=np.float64)
            u = np.asarray(d["u_zonal"][0, cols, 0], dtype=np.float64)
            v = np.asarray(d["v_meridional"][0, cols, 0], dtype=np.float64)
            ps = np.asarray(d["surface_pressure"][0, cols], dtype=np.float64)
            sw = np.asarray(d["swdown"][0, cols], dtype=np.float64)
            lw = np.asarray(d["glw"][0, cols], dtype=np.float64)
            rr = np.asarray(d["rainc"][0, cols] + d["rainnc"][0, cols], dtype=np.float64)
        t1 = th * (p1 / P0) ** (RD / CP)
        q1 = qv / (1.0 + qv)
        tv = t1 * (1.0 + (RV / RD - 1.0) * q1)
        z1 = RD * tv / G * np.log(ps / p1)
        frames[h] = [ps, t1, q1, u, v, p1, z1, sw * 0.94, lw, np.zeros(ncol)]
        if rain_prev is not None:
            frames[h - 1, 9] = np.maximum(rr - rain_prev, 0.0) / 3600.0
        rain_prev = rr
    frames[nframe - 1, 9] = frames[nframe - 2, 9]
    wet = (landmask[cols] == 0).astype(np.float64)
    static = np.stack([lat[cols], lon[cols], wet, wet, area[cols], tsk0[cols],
                       np.full(ncol, 0.01)], axis=1)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "columns.bin", "wb") as fh:
        fh.write(struct.pack("<5i", ncol, nframe, a.hours * 3600 // a.dt, a.dt, 0))
        fh.write(np.asfortranarray(static).tobytes(order="F"))
        fh.write(np.ascontiguousarray(frames.transpose(0, 1, 2)).astype("<f8").tobytes())
    meta = {"ncol": int(ncol), "nframe": nframe, "nsteps": a.hours * 3600 // a.dt, "dt": a.dt,
            "cells": cols.tolist(), "strata": {k: int(len(v)) for k, v in picks.items()},
            "history": str(a.history), "static": str(a.static), "seed": a.seed,
            "deep_convection_threshold_mm_24h": float(thr)}
    (a.out / "columns.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("ncol", "nsteps", "strata")}))


if __name__ == "__main__":
    main()
