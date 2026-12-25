"""A start's own 2 m temperature for hour 0, moved from the source's ground to the model's.

A start's 2 m temperature belongs to the ground of the model it came from. Hour 0 of a forecast therefore took the first
physics call's instead (``f000_first_call``), because a 3 km mountain otherwise read the valley's warmth. On calm snow that
first call is far from the analysis: over New York, 3 Feb 2026 00Z, it stood 3.3 C from 89 stations and the start 1.7 C.

The init door keeps, beside the start, the 2 m temperature of every cell, how far it moves with the height between the two
grounds (6.5 K per km on ground below the source's own, the fall of the source's own air above it: ``ridge_temperature``), and the lowest level's potential temperature. A forecast takes the 2 m temperature only while the start still has
that air: a start changed afterwards (an analysis, a cycled state) has no 2 m temperature of its own.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .netcdf_lock import NETCDF

SUFFIX = ".two-metre.npz"
#: K per m, the rate the start programs move skin and soil temperature by.
LAPSE = 0.0065
#: The same air: the forecast rebuilds potential temperature from its own state, a few units in the last place away.
SAME_T2_K, SAME_THETA_K = 0.001, 0.02
SURFACE_LEVEL = 200100.0


def beside(init) -> Path:
    path = Path(init)
    return path.with_name(path.name + SUFFIX)


def _ground(met, latitude, longitude):
    """(height of the source's ground at the cells (m), nan outside the source, None) or (None, why)."""
    from .snow_depth import at_cells
    from .wps_intermediate import WpsIntermediateReader
    with WpsIntermediateReader(met) as reader:
        found = [field for field in reader.iter_fields(include={"SOILHGT"}) if field.field == "SOILHGT"]
    with WpsIntermediateReader(met) as reader:
        if not any(field.field == "TT" and field.level == SURFACE_LEVEL for field in reader.iter_fields(load_values=False)):
            return None, "the source has no 2 m temperature"
    if len(found) != 1:
        return None, f"the first guess has {len(found)} fields of the source's ground height"
    field = found[0]
    if field.projection.name != "latlon":
        return None, "the source's ground height is not on a latitude-longitude grid"
    height = np.asarray(field.values, dtype=np.float64)
    known = np.isfinite(height) & (np.abs(height) < 1.0e4)
    values, share = at_cells((field.projection, (field.nx, field.ny)), latitude, longitude,
                             np.where(known, height, 0.0), known.astype(np.float64))
    return np.where(share > 0.999, values, np.nan), None


def _moved(data, met):
    """(K to add to each cell's 2 m temperature, None) or (None, why). Open sea has no ground and keeps its own."""
    from .ridge_temperature import above, step
    flat = lambda name: np.asarray(data[name][...], dtype=np.float64).reshape(-1)
    place = np.degrees(flat("latCell")), np.degrees(flat("lonCell"))
    ground, why = _ground(met, *place)
    if ground is None:
        return None, why
    height, land = flat("ter"), flat("landmask") == 1
    return np.where(land | (height != 0.0), step(ground, height, above(met, *place)[0]), 0.0), None


def _moved_of(start):
    """``_moved`` of a start that has its record, for whoever has no first guess of it."""
    from netCDF4 import Dataset
    with NETCDF, Dataset(start) as data:
        data.set_auto_maskandscale(False)
        t2, theta = np.asarray(data["t2m"][...]), data["theta"]
        lowest = np.asarray(theta[0, :, 0] if theta.ndim == 3 else theta[:, 0])
    value, why = own(start, t2, lowest)
    return (None, why) if value is None else (np.asarray(read(start)[0]["moved"], dtype=np.float64), None)


def keep(init, met, *, inside=None, outside=None) -> dict:
    """Write the start's 2 m record beside it; the receipt. A start is whole without one, so whatever stops it is the reason
    in the receipt and the start stays.

    ``inside``: (met, weights by cell) of the half a blend puts inside this start's source. ``outside``: the start of the
    other half, for a blend that has no ``met`` of it (a region's start: its first guess belongs to a larger mesh)."""
    beside(init).unlink(missing_ok=True)
    record = {"schema": "hex.start-two-metre/v1", "kept": False}
    try:
        return _keep(init, met, inside, outside, record)
    except Exception as error:
        return {**record, "reason": f"it could not be kept: {error}"}


def _keep(init, met, inside, outside, record) -> dict:
    from netCDF4 import Dataset
    target = beside(init)
    known_move = None if outside is None else _moved_of(outside)
    with NETCDF, Dataset(init) as data:
        data.set_auto_maskandscale(False)
        missing = [name for name in ("t2m", "theta", "ter", "landmask", "latCell", "lonCell") if name not in data.variables]
        if missing:
            return {**record, "reason": f"the start has no {', '.join(missing)}"}
        t2 = np.asarray(data["t2m"][...]).reshape(-1)
        if not (np.isfinite(t2) & (t2 > 100.0) & (t2 < 400.0)).all():
            return {**record, "reason": "the source has no 2 m temperature"}
        moved, why = known_move or _moved(data, Path(met))
        if moved is None:
            return {**record, "reason": why}
        if inside is not None:
            inner, why = _moved(data, Path(inside[0]))
            if inner is None:
                return {**record, "reason": f"the inside half: {why}"}
            weight = np.asarray(inside[1], dtype=np.float64).reshape(-1)
            moved = moved + np.where(weight > 0, weight * (inner - moved), 0.0)
        theta = data["theta"]
        lowest = np.asarray(theta[0, :, 0] if theta.ndim == 3 else theta[:, 0])
    part = target.with_name(f"{target.name}.{os.getpid()}.part.npz")
    try:
        np.savez(part, t2=t2, moved=moved.astype(np.float32), theta=lowest)
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
    known = np.isfinite(moved)
    far = known & (np.abs(moved) >= 0.5 * LAPSE * 100)
    return {**record, "kept": True, "file": target.name, "lapse_c_per_km": 1000 * LAPSE, "cells": int(t2.size),
            "cells_outside_the_source": int((~known).sum()), "cells_moved_over_50_m": int(far.sum()),
            "largest_move_c": round(float(np.abs(moved[known]).max()), 2) if known.any() else None}


def carry(source, target) -> None:
    """A start written again for another suite keeps the record of the one it was made from."""
    if beside(source) != beside(target):
        beside(target).unlink(missing_ok=True)
        if beside(source).is_file():
            beside(target).write_bytes(beside(source).read_bytes())


def move(start, target) -> None:
    """A start that gets another name takes its record along; the one of the start that had the name goes."""
    beside(target).unlink(missing_ok=True)
    if beside(start).is_file():
        beside(start).replace(beside(target))


def cut(parent, child) -> dict | None:
    """A region cut out of a start (``rw_mpas_mesh --cull-parent``) takes its own cells of the start's record; the receipt, or
    None where the parent has none. The cut copies each cell's latitude and longitude, so equal bits are the same cell."""
    beside(child).unlink(missing_ok=True)
    if not beside(parent).is_file():
        return None
    out = {"schema": "hex.start-two-metre/v1", "kept": False}
    try:
        from netCDF4 import Dataset
        record, why = read(parent)
        if record is None:
            return {**out, "reason": why}
        places = []
        for path in (parent, child):
            with NETCDF, Dataset(path) as data:
                data.set_auto_maskandscale(False)
                places.append(np.asarray(data["latCell"][...], np.float64).reshape(-1)
                              + 1j * np.asarray(data["lonCell"][...], np.float64).reshape(-1))
        whole, part = places
        order = np.argsort(whole, kind="stable")
        at = order[np.minimum(np.searchsorted(whole[order], part), whole.size - 1)]
        if record["t2"].size != whole.size or not np.array_equal(whole[at], part):
            return {**out, "reason": "the region's cells are not cells of the start the record belongs to"}
        np.savez(beside(child), **{name: value[at] for name, value in record.items()})
        return {**out, "kept": True, "file": beside(child).name, "cells": int(part.size), "cut_from": str(parent)}
    except Exception as error:
        beside(child).unlink(missing_ok=True)
        return {**out, "reason": f"it could not be cut: {error}"}


def read(init):
    """(the start's 2 m record, None) or (None, why there is none)."""
    path = beside(init)
    if not path.is_file():
        return None, "there is no 2 m record beside the start (made before this release, or by another program)"
    try:
        with np.load(path, allow_pickle=False) as data:
            return {name: data[name] for name in ("t2", "moved", "theta")}, None
    except (OSError, ValueError, KeyError) as error:
        return None, f"the 2 m record beside the start cannot be read: {error}"


def own(init, frame_t2, lowest_theta):
    """(the start's own 2 m temperature at the model's ground (K, nan where unknown), None) or (None, why)."""
    record, why = read(init)
    if record is None:
        return None, why
    t2, theta = (np.asarray(value, dtype=np.float64).reshape(-1) for value in (frame_t2, lowest_theta))
    if record["t2"].size != t2.size:
        return None, f"the 2 m record is for {record['t2'].size:,} cells and the forecast has {t2.size:,}"
    with np.errstate(invalid="ignore"):
        same = (np.abs(record["t2"] - t2) <= SAME_T2_K) & (np.abs(record["theta"] - theta) <= SAME_THETA_K)
    if not same.all():
        return None, (f"the start was changed after it was made: {int((~same).sum()):,} of {t2.size:,} cells have another "
                      "2 m temperature or lowest level")
    return t2 + record["moved"], None
