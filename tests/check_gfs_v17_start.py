"""Field-by-field check of a gfs_v17 start against the GFS analysis it came from, plus check maps.

    python check_gfs_v17_start.py START.nc SFCANL.nc O3_MET OUTDIR [INIT.nc]

For every surface field: cells with no value (NaN), and the mean over the mesh cells of its class against the mean of
the analysis over the source points of the same class (cos-latitude weights on the Gaussian grid, cell areas on the
mesh).  For ozone: total column ozone (DU) of the start against the analysis's own column (41 isobaric levels), both
up to the start's top pressure and in full.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "woof"))
import gfs_v17_start as g  # noqa: E402


def main():
    start, sfcanl, o3met, outdir = sys.argv[1:5]
    init = sys.argv[5] if len(sys.argv) > 5 else None
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    from netCDF4 import Dataset
    parts = [Dataset(start)] + ([Dataset(init)] if init else [])
    for part in parts:
        part.set_auto_mask(False)

    class Both:   # the gfs_v17 start file first, then the init beside it (mesh, state)
        def __getitem__(self, name):
            return next(part[name] for part in parts if name in part.variables)
    ds = Both()
    area = np.asarray(ds["areaCell"][:], np.float64)
    lat = np.degrees(np.asarray(ds["latCell"][:], np.float64)); lon = np.degrees(np.asarray(ds["lonCell"][:], np.float64))
    slmsk = np.asarray(ds["gfs_slmsk"][:])
    s = Dataset(sfcanl); s.set_auto_mask(False)
    land_src = np.rint(np.asarray(s["land"][0], np.float64))
    slat = np.asarray(s["lat"][:], np.float64)
    wsrc = np.cos(np.radians(slat))
    cls_src = {"land": land_src == 1, "water": land_src != 1, "sea": land_src == 0, "ice": land_src == 2}
    cls_dst = {"land": slmsk == 1, "water": slmsk != 1, "sea": slmsk == 0, "ice": slmsk == 2}
    rows = []
    for name, var, cls in g.SURFACE_ROWS + g.CATEGORICAL_ROWS:
        dst = np.asarray(ds[name][:], np.float64)
        src = np.asarray(s[var][0], np.float64)
        row = {"field": name, "source": var, "class": cls, "nan_cells": int(np.isnan(dst).sum())}
        if cls in cls_src:
            ms, md = cls_src[cls], cls_dst[cls]
            row["analysis_mean"] = float((src * wsrc)[ms].sum() / wsrc[ms].sum()) if ms.any() else None
            row["start_mean"] = float((dst * area)[md].sum() / area[md].sum()) if md.any() else None
            row["start_cells"] = int(md.sum())
        else:
            row["analysis_mean"] = float((src * wsrc).sum() / wsrc.sum())
            row["start_mean"] = float((dst * area).sum() / area.sum())
        rows.append(row)
    # Noah-MP state presence on land
    land = slmsk == 1
    nmp = {}
    for name in g.NOAHMP_SCALARS:
        v = np.asarray(ds["gfs_" + name][:], np.float64)
        nmp[name] = {"land_cells_set": int((land & (v < 9e20)).sum()), "land_cells": int(land.sum()),
                     "land_mean": float(v[land].mean())}
    # ozone column (DU): start from rho dz; analysis from dp/g on its levels
    o3 = np.asarray(ds["o3mr"][0], np.float64)
    rho = np.asarray(ds["rho"][0], np.float64)
    zg = np.asarray(ds["zgrid"][:], np.float64); dz = np.diff(zg, axis=1)
    du = 1.0 / 2.1415e-5   # kg m-2 of ozone per DU
    col_start = (o3 * rho * dz).sum(axis=1) * du
    plev, slabs, geo = g.read_wps_intermediate(o3met, "O3MR")
    dp = np.abs(np.diff(plev))
    mid = 0.5 * (slabs[1:] + slabs[:-1]).astype(np.float64)
    col_src = (mid * dp[:, None, None]).sum(axis=0) / 9.80665 * du
    lat0, dlat = geo[0], geo[1]; ny = slabs.shape[1]
    w = np.cos(np.radians(lat0 + dlat * np.arange(ny)))[:, None] * np.ones((1, slabs.shape[2]))
    ptop = float(np.min(plev))
    # the analysis column from the start's own top pressure down (what the start's levels can hold)
    theta = np.asarray(ds["theta"][0], np.float64); qv = np.asarray(ds["qv"][0], np.float64)
    thm = theta * (1 + 461.6 / 287.0 * qv); cp_, rg = 3.5 * 287.0, 287.0
    p_top_model = float(np.median(1e5 * (rg * rho[:, -1] * thm[:, -1] / 1e5) ** (cp_ / (cp_ - rg))))
    keep = plev >= p_top_model
    pl = plev[keep]; sl = slabs[keep].astype(np.float64)
    col_src_top = ((0.5 * (sl[1:] + sl[:-1])) * np.abs(np.diff(pl))[:, None, None]).sum(axis=0) / 9.80665 * du
    ozone = {"start_column_du_mean": float((col_start * area).sum() / area.sum()),
             "analysis_column_du_mean_full": float((col_src * w).sum() / w.sum()),
             "analysis_column_du_mean_below_start_top": float((col_src_top * w).sum() / w.sum()),
             "start_top_layer_pressure_pa_median": p_top_model, "analysis_top_pa": ptop,
             "o3mr_min": float(o3.min()), "o3mr_max": float(o3.max()), "nan": int(np.isnan(o3).sum())}
    report = {"start": start, "surface": rows, "noahmp": nmp, "ozone": ozone,
              "cells": int(lat.size), "land": int(land.sum()), "ice": int((slmsk == 2).sum())}
    (out / "check.json").write_text(json.dumps(report, indent=1))
    # maps
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lon = np.where(lon > 180, lon - 360, lon)
    k10 = int(np.argmin(np.abs(np.median(1e5 * (rg * rho * thm / 1e5) ** (cp_ / (cp_ - rg)), axis=0) - 1000.0)))
    maps = [("gfs_tref", None, "NSST reference temperature tref (K)", "turbo"),
            ("gfs_fice", None, "sea-ice concentration fice", "Blues_r"),
            ("gfs_weasd", None, "snow water equivalent weasd (mm), Noah-MP glacier 600", "cubehelix_r"),
            ("gfs_smc1", None, "soil moisture layer 1 smc (m3/m3)", "YlGnBu"),
            ("gfs_xlaixy", None, "Noah-MP cold-start LAI xlaixy (May)", "YlGn"),
            ("o3mr", k10, "ozone o3mr near 10 hPa (ppmv-mass, kg/kg x 1e6)", "viridis"),
            ("ozone_column", None, "total column ozone of the start (DU)", "viridis"),
            ("gfs_vtype", None, "IGBP vegetation type vtype", "tab20")]
    for name, k, title, cmap in maps:
        if name == "ozone_column":
            v = col_start
        elif k is not None:
            v = np.asarray(ds[name][0, :, k], np.float64) * 1e6
        else:
            v = np.asarray(ds[name][:], np.float64)
        m = np.isfinite(v) & (v < 9e20)
        if name in ("gfs_smc1", "gfs_xlaixy", "gfs_vtype", "gfs_weasd"):
            m &= land
        if name in ("gfs_tref",):
            m &= ~land
        if name == "gfs_fice":
            m &= ~land
        fig, ax = plt.subplots(figsize=(14, 7), dpi=110)
        ax.set_facecolor("#d8d8d8")
        sc = ax.scatter(lon[m], lat[m], c=v[m], s=0.6, cmap=cmap, linewidths=0)
        fig.colorbar(sc, ax=ax, shrink=0.8)
        ax.set_xlim(-180, 180); ax.set_ylim(-90, 90); ax.set_aspect("equal")
        ax.set_title(f"gfs_v17 start, {lat.size} cells, 2024-05-21 00Z: {title}")
        fig.savefig(out / f"{name}.png", bbox_inches="tight"); plt.close(fig)
    print(json.dumps({"ozone": ozone, "nan_fields": [r["field"] for r in rows if r["nan_cells"]],
                      "rows": [(r["field"], r.get("analysis_mean"), r.get("start_mean")) for r in rows]}, indent=0))


if __name__ == "__main__":
    main()
