"""Ground that stands above the source's own: its temperature falls with height as the source's air does, not by a fixed 6.5 K per km.

The start programs, NCAR's and NOAA's word for word, carry a source's skin and soil temperature from its ground to the model's by
6.5 K per km, and hour 0's 2 m temperature took the same rate. That holds in valleys. A ridge stands out of the cold air of a
clear night. THE BREAKAGE (0.25 degree sources, 23 Dec 2026): the
ridges of the Appalachians 250 to 400 m above AIFS's ground began 22 Dec 2026 12Z 4.7 K colder than HRRR at 2 m, and western
ground 600 to 1,500 m above ERA5's 3.6 K colder at 12Z on 10 July 2024.

The rate is made from the source's own air at each of its points: in part what lies between its 2 m temperature and the free
air at 850 hPa, in part the fall from 850 to 500 hPa. It was fitted on 2,245 stations of the whole Earth on a December evening
for starts from AIFS, and holds against HRRR's 3 km points at the dawns of July, August and December.

It is never more than 6.5 K per km, so high ground starts warmer than the start programs have it or the same, never colder. On a hot
afternoon the source's air falls by 7 to 8 K per km, but the 2 m air of slopes does not follow: with 8 allowed, 69 stations of the
Great Basin on 26 July 2026 00Z went from -0.98 (2.84 rms) to -1.40 K (2.92) with GFS; held at 6.5 no western region got worse, with
AIFS or GFS. The winter gain is whole: 420 western stations 50 m and more above AIFS's ground, 19 December 2026 12Z, -3.82 (5.53)
to -2.50 K (4.05). Ground below the source's own keeps 6.5 K per km, which nothing tried has beaten.

The skin takes the whole difference and the soil a part that fades by e in every ``REACH_M`` of depth: at 10 cm HRRR's soil
follows about half of it and at 1 m next to none. Snow and land ice are not warmed above 0 C. Open water, sea ice, a source
without pressure levels (HRRR and RRFS on their own grid) and strict numerics keep the start program's values.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .netcdf_lock import NETCDF

ENV = "WOOF_HEX_RIDGE_TEMPERATURE"
CHOICES = ("air", "fixed")
#: K per m, the rate of the start programs.
LAPSE = 0.0065
#: The rate is held between these, K per m; a negative one is an inversion that reaches the ridge.
LEAST, MOST = -0.004, LAPSE
#: The share of the fall near the ground where 850 hPa is close to it or under it, and where it is 1,000 m or more above.
HIGH, NEAR = 0.5, 0.75
#: Depth (m) in which the change of the skin fades by e.
REACH_M = 0.15
FREEZING_K = 273.15
SURFACE_LEVEL = 200100.0


def choice() -> tuple[str, str]:
    """(air or fixed, who chose it)."""
    from . import numerics
    named = os.environ.get(ENV, "").strip().lower()
    if named and named not in CHOICES:
        raise ValueError(f"{ENV}={named!r} is not one of {', '.join(CHOICES)}")
    if numerics.is_strict():
        return "fixed", "strict numerics"
    return (named, ENV) if named else ("air", "default")


def fall(t2, t850, z850, t500, z500, ground):
    """The fall of temperature with height above the source's ground, K per m, from its own air (K, m)."""
    t2, t850, z850, t500, z500, ground = (np.asarray(v, dtype=np.float64) for v in (t2, t850, z850, t500, z500, ground))
    free = (t850 - t500) / np.maximum(z500 - z850, 3000.0)
    top = np.maximum(z850, ground + 1000.0)
    near = (t2 - t850 + free * (top - z850)) / (top - ground)
    share = HIGH + (NEAR - HIGH) * np.clip((z850 - ground - 300.0) / 700.0, 0.0, 1.0)
    return np.clip(share * near + (1.0 - share) * free, LEAST, MOST)


def above(met, latitude, longitude):
    """``(the fall above the source's ground at the cells in K per m, None)``, or ``(None, why it is 6.5 K per km)``."""
    from .snow_depth import at_cells
    from .wps_intermediate import WpsIntermediateReader
    wanted, chosen_by = choice()
    if wanted == "fixed":
        return None, chosen_by
    names = {("TT", SURFACE_LEVEL): "t2", ("TT", 85000.0): "t850", ("GHT", 85000.0): "z850", ("TT", 50000.0): "t500",
             ("GHT", 50000.0): "z500", ("SOILHGT", SURFACE_LEVEL): "ground"}
    found = {}
    with WpsIntermediateReader(Path(met)) as reader:
        for field in reader.iter_fields(include={"TT", "GHT", "SOILHGT"}):
            if (name := names.get((field.field, float(field.level)))) is not None:
                found[name] = field
    if missing := sorted(set(names.values()) - set(found)):
        return None, f"the source has no {', '.join(missing)}"
    grids = {(f.nx, f.ny, f.projection) for f in found.values()}
    if len(grids) != 1 or found["t2"].projection.name != "latlon":
        return None, "the source's fields are not on one latitude-longitude grid"
    rate = fall(**{name: field.values for name, field in found.items()})
    known = np.isfinite(rate)
    values, share = at_cells((found["t2"].projection, rate.shape), latitude, longitude, np.where(known, rate, 0.0),
                             known.astype(np.float64))
    return np.where(share > 0.999, values, LAPSE), None


def step(source_ground, height, rate):
    """K to add to the source's temperature on ground at ``height`` (m): ``rate`` above the source's ground, 6.5 K per km below."""
    away = np.asarray(source_ground, dtype=np.float64) - height
    return np.where(away < 0.0, LAPSE if rate is None else rate, LAPSE) * away


def carry(init, met) -> dict:
    """Give the skin and the upper soil of ``init`` the rate of the source's own air where they went up; the receipt."""
    from netCDF4 import Dataset

    from .start_two_metre import _ground
    wanted, chosen_by = choice()
    record = {"schema": "hex.ridge-temperature/v1", "applied": False, "choice": wanted, "chosen_by": chosen_by}
    if wanted == "fixed":
        return record
    with NETCDF, Dataset(init, "r+") as data:
        data.set_auto_maskandscale(False)
        missing = [name for name in ("ter", "landmask", "latCell", "lonCell", "skintemp", "tslb", "zs") if name not in data.variables]
        if missing:
            return {**record, "reason": f"the start has no {', '.join(missing)}"}
        flat = lambda name: np.asarray(data[name][...]).reshape(-1)  # noqa: E731
        land = flat("landmask") == 1
        for ice in ("seaice", "xice"):
            if ice in data.variables:
                land &= ~(flat(ice) > 0)
        place = [np.degrees(flat(name).astype(np.float64)) for name in ("latCell", "lonCell")]
        ground, why = _ground(met, *place)
        if ground is None:
            return {**record, "reason": why}
        rate, why = above(met, *place)
        if rate is None:
            return {**record, "reason": f"{why}: 6.5 K per km"}
        height = flat("ter").astype(np.float64)
        change = step(ground, height, rate) - LAPSE * (ground - height)
        cells = np.flatnonzero(land & np.isfinite(change) & (np.abs(change) >= 0.01))
        if not cells.size:
            return {**record, "applied": True, "cells": 0}
        change = change[cells]
        cold = np.zeros(cells.size, dtype=bool)
        if "snow" in data.variables:
            cold |= flat("snow")[cells] > 0
        if "ivgtyp" in data.variables and "isice_lu" in data.variables:
            cold |= flat("ivgtyp")[cells] == int(flat("isice_lu")[0])
        skin = flat("skintemp").copy()
        before = skin[cells].astype(np.float64)
        after = before + change
        after = np.where(cold & (after > FREEZING_K), np.maximum(before, FREEZING_K), after)
        given = after - before                       # what the snow lets through goes into the soil, too
        skin[cells] = after
        data["skintemp"][...] = skin.reshape(data["skintemp"].shape)
        soil = np.asarray(data["tslb"][...])
        columns = soil.reshape(land.size, -1)
        depth = flat("zs").astype(np.float64)[:columns.shape[1]]
        columns[cells] = columns[cells] + given[:, None] * np.exp(-depth / REACH_M)
        data["tslb"][...] = columns.reshape(soil.shape)
    high = (height - ground)[cells] >= 250.0
    return {**record, "applied": True, "cells": int(cells.size), "land_cells": int(land.sum()),
            "fall_k_per_km_mean": round(1000.0 * float(rate[cells].mean()), 2),
            "skin_change_mean_k": round(float(given.mean()), 3), "skin_change_min_k": round(float(given.min()), 2),
            "skin_change_max_k": round(float(given.max()), 2),
            "cells_250_m_above": int(high.sum()),
            "skin_change_250_m_above_k": round(float(given[high].mean()), 3) if high.any() else None}
