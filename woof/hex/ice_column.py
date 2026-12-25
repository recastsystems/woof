"""The source's own temperatures down its sea ice and lake ice, in a start whose source is a RUC model.

THE BREAKAGE THIS PREVENTS (22 Dec 2026): every start's ice held a line from the skin to 271.4 K, spaced by the level's
number and not its depth, over the column HRRR publishes on RUC's nine levels: about 1.5 to 3 K too warm from 1 cm to 1 m
round Lake Ontario (3 February 2026 00Z, 1,825 cells of ice).

The first guess carries the nine levels at every point, and the start program copies them to land alone. A cell of ice
takes the mean of the ice at its four points. A point gives its column where every level is frozen: HRRR keeps small lakes
in another model, and what it publishes there is the ground as it was when they froze, up to 40 C. RUC takes the column at
its own levels; a land model with 3 m of ice in equal layers takes it at the middle of each. GFS's four layers over ice are
the halves of its ice, whatever its thickness, and no depth: they are not taken. Strict numerics takes none. woof's own
starts have the same rule (woof.ingest.ice_snow).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .netcdf_lock import NETCDF
from .soil_handover import RUC_DEPTHS_M, _select, _soil_name, carries_ruc_nodes

MELTING_K, ICE_BOTTOM_K, ICE_DEPTH_M = 273.16, 271.4, 3.0


def source_columns(met):
    """``(grid, kelvin (levels, x, y), points that are frozen ice, why not)`` of a first guess."""
    from .wps_intermediate import WpsIntermediateReader
    if not carries_ruc_nodes(met):
        return None, None, None, "the source gives no temperatures at RUC's levels"
    with WpsIntermediateReader(met) as reader:
        # RUC's own names (SOILT001), or the points kept beside another land model's layers (ST001001).
        names = [pair[0] for pair in _select([f for f in reader.iter_fields(load_values=False) if _soil_name(f.field)])[0]]
    with WpsIntermediateReader(met) as reader:
        found = {field.field: field for field in reader.iter_fields(include={*names, "SEAICE", "LANDSEA"})}
    ice = found.get("SEAICE")
    if ice is None:
        return None, None, None, "the source gives no sea ice"
    where = (ice.projection, ice.nx, ice.ny)
    if ice.projection.name != "latlon" or any((f.projection, f.nx, f.ny) != where for f in found.values()):
        return None, None, None, "the source's ice and soil are not on one latitude-longitude grid"
    kelvin = np.stack([np.asarray(found[name].values, dtype=np.float64) for name in names])
    fraction = np.asarray(ice.values, dtype=np.float64)
    good = (fraction > 0) & (fraction <= 1) & (kelvin >= 170.0).all(axis=0) & (kelvin <= MELTING_K).all(axis=0)
    if "LANDSEA" in found:
        good &= np.asarray(found["LANDSEA"].values) < 0.5
    if not good.any():
        return None, None, None, "the source has no ice that is frozen at every level"
    return (ice.projection, (ice.nx, ice.ny)), kelvin, good, None


def at_depths(columns, depths):
    """``columns`` (RUC's levels, cells) at ``depths`` (m), linear between the levels."""
    upper = np.clip(np.searchsorted(RUC_DEPTHS_M, np.asarray(depths) + 1e-6, side="right"), 1, RUC_DEPTHS_M.size - 1)
    top, bottom = RUC_DEPTHS_M[upper - 1], RUC_DEPTHS_M[upper]
    weight = np.clip((np.asarray(depths) - top) / (bottom - top), 0.0, 1.0)[:, None]
    return (1.0 - weight) * columns[upper - 1] + weight * columns[upper]


def place_column(init, met) -> dict:
    """Write the source's ice temperatures into ``tslb`` of a start's ice cells; the receipt."""
    from netCDF4 import Dataset

    from . import numerics
    from .snow_depth import at_cells
    record = {"schema": "hex.ice-column/v1", "applied": False}
    if numerics.is_strict():
        return {**record, "reason": "strict numerics: the start program's own line from the skin to 271.4 K"}
    with NETCDF, Dataset(init) as data:
        data.set_auto_maskandscale(False)
        ice_name = "seaice" if "seaice" in data.variables else "xice"
        missing = [name for name in (ice_name, "tslb", "latCell", "lonCell") if name not in data.variables]
        if missing:
            return {**record, "reason": f"the start has no {', '.join(missing)}"}
        fraction, lat, lon = (np.asarray(data[name][...]).reshape(-1) for name in (ice_name, "latCell", "lonCell"))
        levels = data["tslb"].shape[-1]
        zs = np.asarray(data["zs"][...], np.float64).reshape(-1, levels)[0] if "zs" in data.variables else None
    cells = np.flatnonzero(fraction > 0)
    if not cells.size:
        return {**record, "reason": "the start has no ice"}
    if levels == RUC_DEPTHS_M.size:
        if zs is not None and np.abs(zs - RUC_DEPTHS_M).max() > 1e-4:
            return {**record, "reason": "the start's nine levels are not RUC's"}
        depths = RUC_DEPTHS_M
    else:
        depths = (np.arange(levels) + 0.5) * (ICE_DEPTH_M / levels)
    grid, kelvin, good, why = source_columns(Path(met))
    if why:
        return {**record, "reason": why}
    where = [np.degrees(angle[cells].astype(np.float64)) for angle in (lat, lon)]
    share, *sums = at_cells(grid, *where, good.astype(np.float64), *np.where(good, kelvin, 0.0))
    known = share > 0
    if not known.any():
        return {**record, "reason": "no ice cell of the start has frozen ice of the source beside it"}
    columns = np.minimum(at_depths(np.stack(sums)[:, known] / share[known], depths), ICE_BOTTOM_K)
    with NETCDF, Dataset(init, "r+") as data:
        data.set_auto_maskandscale(False)
        whole = np.asarray(data["tslb"][...]).reshape(-1, levels).copy()
        before = whole[cells[known]].astype(np.float64).mean(axis=0)
        whole[cells[known]] = columns.T
        data["tslb"][...] = whole.reshape(data["tslb"].shape)
    return {**record, "applied": True, "ice_cells": int(cells.size), "cells_with_the_sources_column": int(known.sum()),
            "depths_m": [round(float(v), 3) for v in depths],
            "mean_k": {"start_program": [round(float(v), 2) for v in before],
                       "source": [round(float(v), 2) for v in columns.mean(axis=1)]}}
