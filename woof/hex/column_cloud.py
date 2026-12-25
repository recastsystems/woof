"""A start's cloud and rain from a source that publishes them for the whole column only.

ECMWF's open data gives cloud cover and the column's cloud water and ice, and no cloud by level. The start programs read
cloud by level alone, so a start from IFS had none: 28 July 2026 12Z over Iowa, 68 % cover in IFS and a clear sky in the
start, which then gave its ground a third more sunshine than was measured. This runs on the finished start and puts the
column's amount where the start's own humidity can hold it:

* a cell gets cloud where the source's cover is at least a half;
* it goes into the moistest layers, each at least 80 % saturated and within 15 % of the column's moistest one, the more
  the moister and the more vapour they hold at saturation (by its square root); with cover by height published, each of
  the three height bands is taken by itself;
* those layers are brought to saturation, without which the cloud evaporates in the first steps. Pressure stays;
* rain goes at one mixing ratio into the layers above 0 C from the top of the column's cloud down, snow into the ones
  below 0 C.

Water is liquid above 0 C, ice below -20 C and shared linearly between, as ECMWF's saturation is; where the source names
the two amounts apart, each fills the layers of its kind. The boundary times get the same from the boundary programs
(rw-mpas ``column_cloud``).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .netcdf_lock import NETCDF

ENV = "WOOF_HEX_SOURCE_CLOUD"
COVERED = 0.5
SATURATED, WITHIN = 0.8, 0.15
#: ECMWF's height bands by pressure over surface pressure: low above the first number, high below the second.
BANDS = (0.8, 0.45)
#: Layers looked at: above the lowest 200 m, below the 150 hPa surface.
LOWEST_M, TOP_PA = 200.0, 15000.0
#: kg/kg. A layer takes no more; the rest of a raining column's water is left out.
MOST, LEAST = 5.0e-4, 1.0e-5
#: Number per kg of cloud water (droplets of 9 micrometres) and of cloud ice, as the start program gives GFS's cloud.
DROPLETS, CRYSTALS = 3.3e11, 2.1e9
#: kg/kg. A layer takes no more rain or snow than the first, and none below the second.
MOST_FALLING, LEAST_FALLING = 5.0e-3, 1.0e-6
#: Where the source publishes no cover (ECMWF's runs before 20 November 2025 12Z), a cell gets cloud where its column
#: holds at least this much, kg/m2.
COVERED_AMOUNT = 0.05
_AMOUNT, _APART, _COVER, _BANDS = ("TCW", "TCWV"), ("TCLW", "TCIW"), "TCC", ("LCC", "MCC", "HCC")
_FALLING = {"TCRW": "qr", "TCSW": "qs"}
_BY_LEVEL = {"QC", "QI", "QCLOUD", "QICE"}
NOT_WANTED = "the start takes no cloud from its source"


def switched_off() -> bool:
    """Whether the environment leaves out the cloud a source has for the whole column only."""
    return os.environ.get(ENV, "").strip().lower() in ("off", "0", "no")


def column_only(met) -> bool:
    """Whether a first guess has cloud or rain for the whole column and no cloud by level."""
    from .wps_intermediate import WpsIntermediateReader
    if not Path(met).is_file():
        return False
    with WpsIntermediateReader(met) as reader:
        names = {field.field for field in reader.iter_fields(load_values=False)}
    return not names & _BY_LEVEL and bool(names & set(_FALLING) or set(_APART) <= names or set(_AMOUNT) <= names)


def saturation(temperature, pressure):
    """(saturation mixing ratio, liquid share): over water above 0 C, over ice below -20 C, shared between."""
    liquid = np.clip((temperature - 253.15) / 20.0, 0.0, 1.0)
    water = 611.2 * np.exp(17.67 * (temperature - 273.15) / (temperature - 29.65))
    ice = 611.2 * np.exp(21.8745584 * (temperature - 273.16) / (temperature - 7.66))
    vapour = np.minimum(liquid * water + (1.0 - liquid) * ice, 0.5 * pressure)
    return 0.622 * vapour / (pressure - vapour), liquid


def cloud_by_layer(*, amount, cover, temperature, pressure, qv, mass, height, surface_pressure):
    """(cloud water, cloud ice, vapour) of each layer, (cells, levels), kg/kg.

    ``amount`` is the column's cloud, kg/m2: (cells,) for water and ice together or (2, cells) for each. ``cover`` is
    that of the whole column, (1, cells), or of the low, middle and high band, (3, cells). ``mass`` is the dry air of a
    layer in kg/m2 and ``height`` its middle over the ground in m.
    """
    held, liquid = saturation(temperature, pressure)
    moist = np.where((height > LOWEST_M) & (pressure > TOP_PA), qv / held, 0.0)
    weight = np.zeros_like(moist)
    level = pressure / surface_pressure[:, None]
    bands = [np.ones(moist.shape, bool)] if len(cover) == 1 else [
        level > BANDS[0], (level <= BANDS[0]) & (level > BANDS[1]), level <= BANDS[1]]
    share = np.zeros(moist.shape[0])
    for band, part in zip(bands, cover):
        here = np.where(band & (moist >= SATURATED), moist, 0.0)
        least = np.maximum(here.max(axis=1) - WITHIN, 0.0)[:, None]
        # A layer at -45 C holds a fortieth of the vapour of one at 0 C, and its cloud is as much thinner. THE BREAKAGE
        # THIS FIXES (IFS over Iceland, 10 Feb 2026 00Z, 3 km): by humidity alone most of the column's water hung above
        # 450 hPa as fine ice, and the edges, which take it every hour, showed a ring of 162 W m-2 of outgoing longwave
        # around a region of 198. Given GFS's column amounts alone, over the globe on four dates: the cloud's mean height
        # 580 hPa where GFS's own cloud by level is at 652 to 669, now 656 to 661; its ice above 400 hPa twice GFS's (six
        # times at 50 to 70 N), now within a sixth.
        weight += np.where(here > least, (here - least) ** 2, 0.0) * np.sqrt(held) * mass * (part >= COVERED)[:, None]
        share = np.maximum(share, part)
    spread = lambda part, total: total[:, None] * part / np.maximum(part.sum(axis=1), 1e-30)[:, None] / mass
    amount = np.asarray(amount, dtype=np.float64) / np.maximum(share, COVERED)
    if amount.ndim == 1:
        cloud = spread(weight, amount)
        water, ice = liquid * cloud, (1.0 - liquid) * cloud
    else:
        water, ice = spread(weight * liquid, amount[0]), spread(weight * (1.0 - liquid), amount[1])
    total = water + ice
    keep = np.where(total > LEAST, np.minimum(1.0, MOST / np.maximum(total, LEAST)), 0.0)
    return water * keep, ice * keep, np.where(keep > 0.0, np.maximum(qv, held), qv)


def falling_by_layer(*, path, cloud, falls_here, mass):
    """Rain or snow of each layer, (cells, levels), kg/kg: ``path`` kg/m2 at one mixing ratio in the layers ``falls_here``
    from the top of the column's cloud down, or in all of them where the start could hold no cloud."""
    below_top = np.flip(np.cumsum(np.flip(cloud > 0.0, axis=1), axis=1), axis=1) > 0
    chosen = falls_here & below_top
    chosen = np.where(chosen.any(axis=1)[:, None], chosen, falls_here)
    ratio = (path / np.maximum((mass * chosen).sum(axis=1), 1.0e-30))[:, None]
    return np.where(chosen & (ratio > LEAST_FALLING), np.minimum(ratio, MOST_FALLING), 0.0)


def rain_number(rain, rho):
    """Number per kg of rain drops of a mass per kg, as the start program gives GFS's rain (rw-mpas number_from_mass)."""
    return np.where(rain > 1.0e-12, (rho * np.maximum(rain, 0.0) / (np.pi * 1000.0 * 8.0e6)) ** 0.25 * 8.0e6 / rho, 0.0)


def _column(met, latitude, longitude):
    """(amount, cover, falling, what was read) at the cells, bilinear between the source's points, or (None, None, None,
    why not). ``amount`` is None for a source with rain or snow alone."""
    from .wps_intermediate import WpsIntermediateReader
    wanted = {*_AMOUNT, *_APART, _COVER, *_BANDS, *_FALLING}
    with WpsIntermediateReader(met) as reader:
        fields = {field.field: field for field in reader.iter_fields(include=wanted)}
    amount = _APART if set(_APART) <= set(fields) else _AMOUNT if set(_AMOUNT) <= set(fields) else None
    cover = _BANDS if set(_BANDS) <= set(fields) else (_COVER,) if _COVER in fields else None
    drops = [name for name in _FALLING if name in fields]
    if not amount and not drops:
        return None, None, None, "the first guess has no column cloud amount"
    amount, cover = amount or (), (cover or ()) if amount else ()
    used = [fields[name] for name in (*amount, *cover, *drops)]
    grid, (nx, ny) = used[0].projection, (used[0].nx, used[0].ny)
    if grid.name != "latlon" or any(f.projection != grid or (f.nx, f.ny) != (nx, ny) for f in used):
        return None, None, None, "the source's cloud is not on one regular latitude-longitude grid"
    turn = 360.0 / abs(grid.delta_longitude)
    x = ((longitude - grid.start_longitude) / grid.delta_longitude + grid.start_i - 1) % turn
    y = np.clip((latitude - grid.start_latitude) / grid.delta_latitude + grid.start_j - 1, 0.0, ny - 1.0)
    around = nx >= turn - 0.5
    i, j = np.floor(x).astype(np.int64), np.minimum(np.floor(y).astype(np.int64), ny - 2)
    inside = around | (i < nx - 1)
    i, u, v = np.where(inside, i, 0), x - np.floor(x), y - j
    def at(name):
        values = np.asarray(fields[name].values, dtype=np.float64)
        east = (i + 1) % nx
        return np.where(inside, (1 - v) * ((1 - u) * values[i, j] + u * values[east, j])
                        + v * ((1 - u) * values[i, j + 1] + u * values[east, j + 1]), 0.0)
    column = share = None
    if amount:
        column = (np.maximum(np.stack([at(name) for name in _APART]), 0.0) if amount is _APART
                  else np.maximum(at("TCW") - at("TCWV"), 0.0))
        share = (np.stack([at(name) for name in cover]) if cover
                 else (np.atleast_2d(column).sum(axis=0) >= COVERED_AMOUNT)[None].astype(np.float64))
        if share.max(initial=0.0) > 1.5:  # per cent (DWD, NCEP); ECMWF's is in parts
            share = share / 100.0
    return column, share, {_FALLING[name]: np.maximum(at(name), 0.0) for name in drops}, {
        "amount": list(amount), "cover": list(cover), **({"falling": drops} if drops else {})}


def _level_variable(data, name):
    """The start's variable for a mass or number by layer, made at zero where the start program wrote none."""
    if name not in data.variables:
        like = data["qv"]
        made = data.createVariable(name, like.dtype, like.dimensions)
        made.units, made.long_name = _NAMES[name]
        made[...] = np.zeros(like.shape, dtype=like.dtype)
    return data[name]


_NAMES = {"qc": ("kg kg^{-1}", "Cloud water mixing ratio"), "qr": ("kg kg^{-1}", "Rain water mixing ratio"),
          "qi": ("kg kg^{-1}", "Ice mixing ratio"), "qs": ("kg kg^{-1}", "Snow mixing ratio"),
          "nc": ("nb kg^{-1}", "Cloud water number concentration"), "ni": ("nb kg^{-1}", "Ice number concentration"),
          "nr": ("nb kg^{-1}", "Rain number concentration")}


def place_cloud(init, met, *, wanted=True, block=32768):
    """Give a start without cloud the source's column cloud; the receipt. The file changes only in cells given cloud."""
    from netCDF4 import Dataset

    record = {"schema": "hex.column-cloud/v1", "applied": False}
    if not wanted:
        return {**record, "reason": f"{NOT_WANTED} (strict numerics or a switch)"}
    if switched_off():
        return {**record, "reason": f"{ENV} is off"}
    with NETCDF, Dataset(init, "r+") as data:
        data.set_auto_maskandscale(False)
        needs = ("qv", "rho", "theta", "zgrid", "latCell", "lonCell")
        missing = [name for name in needs if name not in data.variables]
        if missing:
            return {**record, "reason": f"the start has no {', '.join(missing)}"}
        flat = lambda name: np.asarray(data[name][...], dtype=np.float64).reshape(-1)
        amount, cover, drops, read = _column(Path(met), np.degrees(flat("latCell")), np.degrees(flat("lonCell")))
        if drops is None:
            return {**record, "reason": read}
        cells = len(data.dimensions["nCells"])
        part = lambda name, rows: (data[name][0, rows] if data[name].ndim == 3 else data[name][rows])
        if any(np.any(part(name, slice(lo, lo + block)) > 0) for name in ("qc", "qi") if name in data.variables
               for lo in range(0, cells, block)):
            return {**record, "reason": "the start already has cloud by level"}
        # The start program of the MPAS suites writes cloud ice, snow and the numbers only for a source with cloud by
        # level. THE BREAKAGE THIS PREVENTS: an IFS start on those suites was left with a clear sky for want of `qi`.
        for name in (*(("qc", "qi", "nc", "ni") if amount is not None else ()), *drops, *(("nr",) if "qr" in drops else ())):
            _level_variable(data, name)
        if amount is None:
            amount, cover = np.zeros(cells), np.zeros((1, cells))
        sums = dict.fromkeys(("given", "path", "source", "vapour"), 0.0)
        for lo in range(0, cells, block):
            rows = slice(lo, min(lo + block, cells))
            column = np.atleast_2d(amount)[:, rows].sum(axis=0)
            chosen = np.flatnonzero(((cover[:, rows] >= COVERED).any(axis=0) & (column > 0))
                                    | np.any([path[rows] > 0 for path in drops.values()] or [False], axis=0))
            sums["source"] += float(column.sum())
            if not chosen.size:
                continue
            get = lambda name: np.asarray(part(name, rows), dtype=np.float64)[chosen]
            rho, theta, qv, faces = (get(name) for name in ("rho", "theta", "qv", "zgrid"))
            from .init_balance import P0, RD, CP, RV, cold_pressure
            pressure = cold_pressure(rho, theta, qv)
            temperature = theta * (pressure / P0) ** (RD / CP)
            thick = np.diff(faces, axis=1)
            mass = rho * thick
            surface = pressure[:, 0] + 0.5 * thick[:, 0] * rho[:, 0] * 9.80616
            water, ice, vapour = cloud_by_layer(
                amount=amount[..., rows][..., chosen], cover=cover[:, rows][:, chosen], temperature=temperature,
                pressure=pressure, qv=qv, mass=mass, height=0.5 * (faces[:, 1:] + faces[:, :-1]) - faces[:, :1],
                surface_pressure=surface)
            # The same pressure at the same temperature: the added vapour takes the place of dry air.
            dry = rho * (1.0 + RV / RD * qv) / (1.0 + RV / RD * vapour)
            path = ((water + ice) * mass).sum(axis=1)
            sums["given"] += int((path > 0.005).sum())
            sums["path"] += float(path.sum())
            sums["vapour"] += float(((vapour - qv) * mass).sum())
            falls = {name: falling_by_layer(path=drop[rows][chosen], cloud=water + ice, mass=mass,
                                            falls_here=(temperature > 273.15) == (name == "qr"))
                     for name, drop in drops.items()}
            if "qr" in falls:
                falls["nr"] = rain_number(falls["qr"], rho)
            for name, values in (("qc", water), ("qi", ice), ("qv", vapour), ("rho", dry),
                                 ("nc", DROPLETS * water), ("ni", CRYSTALS * ice), *falls.items()):
                if name in data.variables:
                    whole = np.array(part(name, rows))
                    whole[chosen] = values
                    data[name][(0, rows) if data[name].ndim == 3 else rows] = whole
    return {**record, "applied": True, "read": read, "cells": cells, "cells_given_cloud": int(sums["given"]),
            "mean_cover": round(float(cover.max(axis=0).mean()), 3),
            "mean_column_cloud_g_m2": {"source": round(1000 * sums["source"] / cells, 1),
                                       "start": round(1000 * sums["path"] / cells, 1)},
            "mean_vapour_added_g_m2": round(1000 * sums["vapour"] / cells, 1)}
