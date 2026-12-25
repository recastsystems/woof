"""Start the prognostic ozone o3mr (oz_phys_2015) from the GFS analysis: O3MR on its isobaric levels, put on
an MPAS init's cells and levels (experimental; the GFS v17 start door folds this in).

Horizontal: bilinear on the analysis's regular latitude-longitude grid at each cell centre. Vertical: linear in
log pressure at each cell's layer pressures, from the init's own state (MPAS's equation of state: rgas 287,
rv 461.6, cp 1004.5, cv 717.5, p0 1e5), held at the end values outside the analysis levels (0.01 to 1000 hPa), as
GFS's own chgres holds a tracer outside the source levels. GFS O3MR is kg/kg; the tracer is carried as given.
Runs on the card when CuPy is importable, else on the host (same arithmetic).

    python -m woof.hex.ozone_start INIT.nc O3.nc [--levels-pa P1,P2,...] [--out OUT.nc]

``O3.nc`` holds ``o3mr(level, latitude, longitude)`` (or with a leading time) and ``latitude``/``longitude``
(degrees, latitude descending or ascending); ``--levels-pa`` gives the levels in Pa when the file's own level
values are not trustworthy (grib_to_netcdf writes 0.01-0.7 hPa as integer hPa).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

RGAS, RV, CP, CV, P0 = 287.0, 461.6, 1004.5, 717.5, 1.0e5


def _xp():
    try:
        import cupy as cp
        cp.cuda.runtime.getDeviceCount()
        return cp
    except Exception:
        return np


def layer_pressure(xp, theta, rho, qv):
    return P0 * (RGAS * rho * theta * (1.0 + RV / RGAS * qv) / P0) ** (CP / CV)


def ozone_on_cells(xp, lat_deg, lon_deg, p_layer, levels_pa, o3, glat, glon):
    """o3mr (nCells, nVertLevels) from o3 (nlev, nlat, nlon) on levels_pa at the cells' layer pressures."""
    order = np.argsort(levels_pa)
    lp = xp.asarray(np.log(np.asarray(levels_pa, np.float64)[order]))
    o3 = xp.asarray(np.asarray(o3, np.float64)[order])
    glat = np.asarray(glat, np.float64); glon = np.asarray(glon, np.float64)
    if glat[0] < glat[-1]:
        glat = glat[::-1]; o3 = o3[:, ::-1, :]
    dlat = float(glat[0] - glat[1]); dlon = float(glon[1] - glon[0])
    lat = xp.asarray(lat_deg, xp.float64); lon = xp.asarray(lon_deg, xp.float64)
    fy = (float(glat[0]) - lat) / dlat
    fx = xp.mod(lon - float(glon[0]), 360.0) / dlon
    nlat, nlon = o3.shape[1], o3.shape[2]
    y0 = xp.clip(xp.floor(fy).astype(xp.int64), 0, nlat - 2)
    x0 = xp.floor(fx).astype(xp.int64) % nlon
    x1 = (x0 + 1) % nlon
    wy = xp.clip(fy - y0, 0.0, 1.0); wx = fx - xp.floor(fx)
    prof = (((1 - wy) * (1 - wx))[None] * o3[:, y0, x0] + ((1 - wy) * wx)[None] * o3[:, y0, x1]
            + (wy * (1 - wx))[None] * o3[:, y0 + 1, x0] + (wy * wx)[None] * o3[:, y0 + 1, x1])   # (nlev, ncell)
    lpt = xp.log(xp.asarray(p_layer, xp.float64))                                              # (ncell, nz)
    k = xp.clip(xp.searchsorted(lp, lpt.ravel()).reshape(lpt.shape), 1, lp.size - 1)
    lo, hi = lp[k - 1], lp[k]
    w = xp.clip((lpt - lo) / (hi - lo), 0.0, 1.0)
    cells = xp.arange(lpt.shape[0])[:, None]
    out = (1.0 - w) * prof[k - 1, cells] + w * prof[k, cells]
    return xp.maximum(out, 0.0)


def add_ozone(init: Path, o3_path: Path, out: Path | None = None, levels_pa=None) -> Path:
    from netCDF4 import Dataset
    xp = _xp()
    target = Path(out) if out else Path(init)
    if out:
        shutil.copyfile(init, target)
    with Dataset(o3_path) as src:
        src.set_auto_mask(False)
        o3 = np.asarray(src["o3mr"][:], np.float64)
        if o3.ndim == 4:
            o3 = o3[0]
        levels = (np.asarray(levels_pa, np.float64) if levels_pa is not None
                  else np.asarray(src["level"][:], np.float64) * 100.0)
        glat = src["latitude"][:]; glon = src["longitude"][:]
    with Dataset(target, "a") as ds:
        ds.set_auto_mask(False)
        lat = np.degrees(np.asarray(ds["latCell"][:], np.float64))
        lon = np.degrees(np.asarray(ds["lonCell"][:], np.float64))
        theta = xp.asarray(np.asarray(ds["theta"][0], np.float64))
        rho = xp.asarray(np.asarray(ds["rho"][0], np.float64))
        qv = xp.asarray(np.asarray(ds["qv"][0], np.float64))
        p = layer_pressure(xp, theta, rho, qv)
        oz = ozone_on_cells(xp, lat, lon, p, levels, o3, glat, glon)
        oz = (oz.get() if hasattr(oz, "get") else oz).astype(np.float32)
        if "o3mr" not in ds.variables:
            var = ds.createVariable("o3mr", "f4", ("Time", "nCells", "nVertLevels"))
            var.units = "kg kg-1"
            var.long_name = "ozone mass mixing ratio (GFS O3MR analysis, oz_phys_2015 start)"
        ds["o3mr"][0] = oz
        ds.setncattr("o3mr_source", str(o3_path))
    return target


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("init"); ap.add_argument("ozone")
    ap.add_argument("--levels-pa"); ap.add_argument("--out")
    a = ap.parse_args(argv)
    levels = None if not a.levels_pa else [float(v) for v in a.levels_pa.split(",")]
    print(add_ozone(Path(a.init), Path(a.ozone), Path(a.out) if a.out else None, levels))


if __name__ == "__main__":
    main()
