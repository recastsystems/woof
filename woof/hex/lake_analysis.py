# SPDX-License-Identifier: Apache-2.0
"""The Great Lakes' observed ice and water temperature in a start.

woof starts its lakes from NOAA's daily lake analysis (GLSEA: water temperature and ice concentration), read by its one
table and reader (``woof.ingest.lake_state``). THE BREAKAGE THIS PREVENTS: a hex start kept the driving model's lake
ice, so the two engines began one winter day with different ice on the Great Lakes and drew different shoreline
temperatures and lake snow.

The ice is written as the init writes the driving model's: a cell at or above ``ICE_THRESHOLD`` is an ice column, any
other is open water. Cells the analysis does not cover, and every cell outside the lakes, keep their bytes. A start whose
analysis cannot be read says so and keeps the driving model's lakes. Strict numerics and ``WOOF_HEX_LAKE_ANALYSIS=off``
leave it out.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from .netcdf_lock import NETCDF

ENV = "WOOF_HEX_LAKE_ANALYSIS"
#: MPAS's init makes an ice column from this ice fraction up (mpas_init_atm_surface.F, fractional sea ice).
ICE_THRESHOLD = 0.02
FREEZING_K = 273.15
#: The ground under an ice column, K, and the depth over which its temperature falls to it, m (the same routine).
UNDER_ICE_K, ICE_COLUMN_M = 271.4, 3.0
#: Ice columns' soil category, and their snow albedo.
ICE_SOIL, ICE_SNOW_ALBEDO = 16, 0.75
WATER_SOIL = 14


def _ice_and_water_categories(ds) -> tuple[int, int]:
    usgs = "USGS" in str(getattr(ds, "mminlu", "")).upper()
    return (24, 16) if usgs else (15, 17)


def observed_lakes(out: Path, start_time: str) -> dict[str, Any]:
    """Give the Great Lakes of the init ``out`` the analysis nearest ``start_time`` (YYYY-MM-DD_HH:MM:SS); a receipt."""
    from datetime import datetime, timezone
    import numpy as np
    from netCDF4 import Dataset
    from . import numerics

    if numerics.is_strict():
        return {"applied": False, "reason": "strict numerics: the driving model's lakes"}
    if os.environ.get(ENV, "").strip().lower() in ("off", "0", "no"):
        return {"applied": False, "reason": f"{ENV}=off: the driving model's lakes"}
    from woof.ingest import lake_state

    with NETCDF, Dataset(out) as ds:
        ds.set_auto_mask(False)
        land = np.asarray(ds["landmask"][:]).reshape(-1)
        water = np.flatnonzero(land == 0)
        lat = np.degrees(np.asarray(ds["latCell"][:], dtype=np.float64))[water]
        lon = np.degrees(np.asarray(ds["lonCell"][:], dtype=np.float64))[water]
        lon = np.where(lon > 180.0, lon - 360.0, lon)
    inside = np.zeros(water.size, dtype=bool)
    for row in lake_state.source_rows().values():
        if row.get("automatic") and all(key in row for key in ("south", "north", "west", "east")):
            inside |= (lat >= row["south"]) & (lat <= row["north"]) & (lon >= row["west"]) & (lon <= row["east"])
    if not inside.any():
        return {"applied": False, "reason": "no water cell where a lake analysis is taken"}
    water, lat, lon = water[inside], lat[inside], lon[inside]
    when = datetime.strptime(start_time[:19].replace("T", "_"), "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc)
    try:
        values, receipt = lake_state.load_state("auto", when, lat, lon)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        values, receipt = {}, {"status": "forcing_fallback", "errors": [f"{type(error).__name__}: {error}"]}
    temperature = np.asarray(values.get("water_temperature", np.full(water.size, np.nan)), dtype=np.float64)
    ice = np.asarray(values.get("ice_fraction", np.full(water.size, np.nan)), dtype=np.float64)
    seen = np.isfinite(temperature) | np.isfinite(ice)
    record: dict[str, Any] = {"applied": False, "source": receipt.get("source"), "status": receipt.get("status"),
                              "citation": receipt.get("citation"), "errors": receipt.get("errors", []),
                              "analyses": [{key: item.get(key) for key in ("field", "analysis_time", "valid_time", "url")
                                            if item.get(key) is not None} for item in receipt.get("records", [])]}
    if not seen.any():
        why = "; ".join(str(e) for e in record["errors"]) or "the analysis covers none of the region's water"
        if record["errors"]:
            print(f"woof hex init: the Great Lakes keep the driving model's ice and temperature: {why}", file=sys.stderr)
        return {**record, "reason": why}
    record.update(_write(out, water[seen], temperature[seen], ice[seen]), applied=True)
    print(f"woof hex init: Great Lakes from NOAA's lake analysis: {record['cells']} water cells, "
          f"{record['ice_cells_before']} under ice before and {record['ice_cells_after']} now", file=sys.stderr)
    return record


def _write(out: Path, cells, temperature, ice) -> dict[str, Any]:
    """Write the lakes' water temperature (K) and ice fraction, NaN where the analysis has none, into the init."""
    import numpy as np
    from netCDF4 import Dataset

    with NETCDF, Dataset(out, "r+") as ds:
        ds.set_auto_mask(False)
        columns = {}

        def column(name):
            """(cells, levels) of one field; written back by its axes at the end."""
            if name not in columns and name in ds.variables:
                var = ds[name]
                data = np.asarray(var[:])
                axis = var.dimensions.index("nCells")
                columns[name] = [var, data, np.moveaxis(data, axis, 0).reshape(data.shape[axis], -1)]
            return columns[name][2] if name in columns else None

        def put(name, where, value):
            data = column(name)
            if data is not None:
                data[where] = np.asarray(value, dtype=data.dtype).reshape(-1, 1) if np.ndim(value) == 1 else value

        now = np.asarray(column("xice"))[cells, 0].astype(np.float64)
        skin = np.asarray(column("skintemp"))[cells, 0].astype(np.float64)
        ice_kind, water_kind = _ice_and_water_categories(ds)
        fraction = np.where(np.isfinite(ice), np.clip(ice, 0.0, 1.0), now)
        # A start gives the ice class to every water cell with a skin under 271.4 K, whatever its ice share. THE BREAKAGE
        # THIS PREVENTS: such a cell got the observed water temperature and kept the ice's land use, soil and snow (8 cells
        # of Lake Ontario on 3 Feb 2026: 170 W/m2 to the air where the open water beside them gave 62).
        shared = now >= ICE_THRESHOLD
        classed = np.asarray(column("xland"))[cells, 0] < 1.5
        frozen, was = fraction >= ICE_THRESHOLD, shared | classed
        sst = column("sst")
        held = np.maximum(skin if sst is None else sst[cells, 0].astype(np.float64), FREEZING_K)
        liquid = np.where(np.isfinite(temperature), np.maximum(temperature, FREEZING_K), np.where(was, held, np.nan))

        # Open water: one temperature through the column, no snow, and a water cell's land use where ice had stood.
        open_now = ~frozen & np.isfinite(liquid)
        for name in ("skintemp", "sst", "tmn", "tslb"):
            put(name, cells[open_now], liquid[open_now])
        thawed = cells[~frozen & was]
        if thawed.size:
            kind = column("ivgtyp")
            bare = np.flatnonzero((np.asarray(column("xland"))[:, 0] > 1.5) & (np.asarray(column("xice"))[:, 0] <= 0))
            like = {}
            if bare.size:
                from scipy.spatial import cKDTree
                place = np.stack([np.asarray(ds[a][:], dtype=np.float64) for a in ("xCell", "yCell", "zCell")], axis=1)
                like = bare[cKDTree(place[bare]).query(place[thawed])[1]]
            for name, value in (("ivgtyp", water_kind), ("isltyp", WATER_SOIL), ("snoalb", 0.08)):
                data = column(name)
                if data is not None:
                    data[thawed] = data[like] if bare.size else value
            assert kind is not None
            for name, value in (("xland", 2.0), ("xice", 0.0), ("seaice", 0.0), ("snow", 0.0), ("snowh", 0.0),
                                ("snowc", 0.0), ("smois", 1.0), ("sh2o", 1.0)):
                put(name, thawed, value)

        # Ice: the analysis's cover. A cell the driving model had open becomes the init's ice column, its surface at the
        # air's temperature over the ice and the water's over the rest.
        put("xice", cells[frozen], fraction[frozen])
        put("seaice", cells[frozen], 1.0)
        put("sst", cells[frozen & np.isfinite(liquid)], liquid[frozen & np.isfinite(liquid)])
        new = frozen & ~shared
        if new.any():
            at = cells[new]
            air = column("t2m")
            surface = np.minimum(skin[new] if air is None else air[at, 0].astype(np.float64), FREEZING_K)
            wet = np.where(np.isfinite(liquid[new]), liquid[new], FREEZING_K)
            mean = fraction[new] * surface + (1.0 - fraction[new]) * wet
            put("skintemp", at, mean)
            put("tmn", at, UNDER_ICE_K)
            soil = column("tslb")
            if soil is not None:
                levels = soil.shape[1]
                middle = ICE_COLUMN_M / levels * (0.5 + np.arange(levels))
                soil[at] = (((ICE_COLUMN_M - middle) * mean[:, None] + middle * UNDER_ICE_K) / ICE_COLUMN_M).astype(soil.dtype)
            for name, value in (("ivgtyp", ice_kind), ("isltyp", ICE_SOIL), ("snoalb", ICE_SNOW_ALBEDO), ("vegfra", 0.0),
                                ("xland", 1.0), ("smois", 1.0), ("sh2o", 0.0)):
                put(name, at, value)
        for var, data, moved in columns.values():
            axis = var.dimensions.index("nCells")
            shape = (data.shape[axis], *(s for i, s in enumerate(data.shape) if i != axis))
            var[:] = np.moveaxis(moved.reshape(shape), 0, axis)
    warm = open_now & ~was
    return {"cells": int(cells.size), "ice_cells_before": int(was.sum()), "ice_cells_after": int(frozen.sum()),
            "cells_given_ice": int(new.sum()), "cells_opened": int(thawed.size),
            "cells_opened_by_class": int((~frozen & classed & ~shared).sum()),
            "mean_ice_before": round(float(now.mean()), 4), "mean_ice_after": round(float(np.where(frozen, fraction, 0).mean()), 4),
            "open_water_mean_before_k": round(float(skin[warm].mean()), 3) if warm.any() else None,
            "open_water_mean_after_k": round(float(liquid[warm].mean()), 3) if warm.any() else None}
