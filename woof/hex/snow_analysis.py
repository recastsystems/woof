# SPDX-License-Identifier: Apache-2.0
"""The observed snow on the ground over the US in a start, at the hour of the start.

woof lays the US national snow analysis (SNODAS, 06Z each day) over its source's snow and carries it to the start with
HRRR's hourly analyses: their warmth melts it, and the snow they gained is added. One table and one reader serve both
engines (``woof.ingest.snow_analysis``). THE BREAKAGE THIS PREVENTS: a hex start kept its source's own snow, and HRRR,
RRFS, GFS and ERA5 have the mountain pack far too light; HRRR has 341 mm of depth where stations above 1,800 m measure 1114.

Runs after ``snow_depth`` and, on the cells it wrote, after ``hrrr_surface_carry``, on land the analysis covers; within
200 km beyond its edge the source's snow takes a fading share of the correction. Water, sea ice and all other land keep their
bytes. A start whose analysis cannot be read says so and keeps its source's snow. Strict numerics, ``WOOF_HEX_SNOW_DEPTH=mpas`` and ``WOOF_HEX_SNOW_ANALYSIS=off`` leave it out.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from .netcdf_lock import NETCDF

ENV = "WOOF_HEX_SNOW_ANALYSIS"
_NEEDED = ("snow", "snowh", "snowc", "landmask", "latCell", "lonCell", "areaCell", "cellsOnCell")


def observed_snow(out: Path, start_time: str, *, cells=None) -> dict[str, Any]:
    """Give the land of the init ``out`` the snow analysis at ``start_time`` (YYYY-MM-DD_HH:MM:SS); a receipt.

    ``cells``: the cells it may write, where a later step put its own snow over an analysis already laid. Beyond the
    analysis's edge the snow is multiplied, so a second pass over a cell that still holds the first would do it twice.
    The depth stays inside RUC's density range, as every other depth of a start does."""
    from datetime import datetime, timezone
    import numpy as np
    from netCDF4 import Dataset
    from . import numerics
    from .snow_depth import COVERED_MM, DENSITY_RANGE, choice

    record: dict[str, Any] = {"schema": "hex.snow-analysis/v1", "applied": False}
    if numerics.is_strict():
        return {**record, "reason": "strict numerics: the source's snow"}
    if os.environ.get(ENV, "").strip().lower() in ("off", "0", "no"):
        return {**record, "reason": f"{ENV}=off: the source's snow"}
    if choice()[0] == "mpas":
        return {**record, "reason": "the snow is MPAS's own (WOOF_HEX_SNOW_DEPTH=mpas)"}
    try:
        from woof.ingest.snow_analysis import snow_on_a_mesh
    except ImportError:
        return {**record, "reason": "the installed woof has no snow analysis for a mesh (3.1 has): the source's snow"}

    with NETCDF, Dataset(out) as ds:
        ds.set_auto_maskandscale(False)
        missing = [name for name in _NEEDED if name not in ds.variables]
        if missing:
            return {**record, "reason": f"the start has no {', '.join(missing)}"}
        flat = {name: np.asarray(ds[name][...]).reshape(-1) for name in _NEEDED[:-1]}
        # MPAS makes the mesh for a sphere of radius 1 and scales it; a cell's width is that of a hexagon of its area.
        width = np.sqrt(flat["areaCell"].astype(np.float64) * 2.0 / np.sqrt(3.0))
        beside = np.asarray(ds["cellsOnCell"][:], dtype=np.int64)
        if "nEdgesOnCell" in ds.variables:
            beyond = np.arange(beside.shape[1])[None, :] >= np.asarray(ds["nEdgesOnCell"][:]).reshape(-1, 1)
            beside = np.where(beyond, 0, beside)
    beside = np.where((beside >= 1) & (beside <= beside.shape[0]), beside - 1, -1)
    when = datetime.strptime(start_time[:19].replace("T", "_"), "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc)
    water, depth, receipt = snow_on_a_mesh(
        np.degrees(flat["latCell"].astype(np.float64)), np.degrees(flat["lonCell"].astype(np.float64)), when,
        spacing_m=width, land=flat["landmask"] == 1, neighbours=beside, water=flat["snow"], depth=flat["snowh"])
    record.update(receipt)
    if water is None:
        return {**record, "reason": receipt["analysis"]}
    old = {"snow": flat["snow"], "snowh": flat["snowh"], "snowc": flat["snowc"]}
    changed = (water != old["snow"]) | (depth != old["snowh"])
    if cells is not None:
        changed &= np.asarray(cells, dtype=bool).reshape(-1)
    light, dense = DENSITY_RANGE
    depth = np.where(water > 0.0, np.clip(depth, water / dense, water / light), 0.0)
    new = {"snow": water, "snowh": depth, "snowc": np.where(changed, water >= COVERED_MM, old["snowc"])}
    with NETCDF, Dataset(out, "r+") as ds:
        ds.set_auto_maskandscale(False)
        for name, values in new.items():
            ds[name][...] = np.where(changed, values, old[name]).astype(old[name].dtype).reshape(ds[name].shape)
    share = lambda field: round(float(np.mean(field[changed] >= COVERED_MM)), 3) if changed.any() else None
    record.update(applied=True, cells_changed=int(changed.sum()),
                  share_snow_covered={"before": share(old["snow"]), "now": share(water)})
    print(f"woof hex init: snow from the US analysis of {receipt['analysis_time']}, carried to the start, on "
          f"{receipt['land_cells_covered']:,} land cells: {receipt['water_mean_before_kg_m2']:.1f} kg/m2 before, "
          f"{receipt['water_mean_after_kg_m2']:.1f} now", file=sys.stderr)
    return record
