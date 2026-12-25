"""A start's snow placed by height: the source's four points round each land cell, and the rule of ``snow_by_height``.

The start programs interpolate snow water, skin and soil temperature with a four-point average over the source's land
points, set snow depth and cover from the water, and interpolate the soil in depth. This runs on the finished start, for
sources whose soil is ECMWF's (IFS open data and ERA5), and rebuilds those fields where the rule takes snow away.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

from .netcdf_lock import NETCDF
from .snow_by_height import (BARE_GROUND_C, COVERED_MM, FADE_M, GLACIER_GROUND_C, GLACIER_MM, PART_GLACIER, SAME_GROUND_M,
                             SMALL_GLACIER, WINTER_MM, average_of_points, beside_a_glacier, glacier_marks, ground_by_height,
                             highest_mark, marks_by_height, snow_beside_glaciers, snow_by_height, warm_beside_glaciers)
from .snow_depth import MPAS_DENSITY, source_snow, times_on_land

ENV = "WOOF_HEX_SNOW_BY_HEIGHT"
_FIELDS = ("SNOW", "SOILHGT", "LANDSEA", "SKINTEMP")


def source_points(met, latitude, longitude):
    """(the four source points' values (4, cells) by name, cells inside the grid), or (None, why there are none).

    Soil temperature (C) is under ``soil``, (layers, 4, cells), with the layers (cm) under ``layers_cm``. A point beside
    a glacier mark is replaced by the nearest land point clear of one; ``beside_glacier`` (4, cells) says where, and
    ``mark_height`` (cells) is the height (m) of the highest mark among a cell's own four points. ``point_depth`` (m) is
    there where the source gives snow depth or density. Snow water is what the start ends with: a donated GFS snow, which
    ``snow_depth`` doubles afterwards, is doubled here, and ``times`` says so.
    """
    from .wps_intermediate import WpsIntermediateReader
    with WpsIntermediateReader(met) as reader:
        names = [field.field for field in reader.iter_fields(load_values=False)]
    soil = sorted({name for name in names if re.fullmatch(r"ST\d{6}", name)}, key=lambda name: int(name[5:]))
    missing = [name for name in _FIELDS if name not in names] + ([] if soil and soil[0][2:5] == "000" else ["ST000..."])
    if missing:
        return None, f"the first guess has no {', '.join(missing)}"
    if names.count("SNOW") != 1:
        return None, f"the first guess has {names.count('SNOW')} snow records"
    with WpsIntermediateReader(met) as reader:
        fields = {field.field: field for field in reader.iter_fields(include={*_FIELDS, *soil})}
    grid, shape = fields["SNOW"].projection, (fields["SNOW"].nx, fields["SNOW"].ny)
    if grid.name != "latlon" or any(field.projection != grid or (field.nx, field.ny) != shape for field in fields.values()):
        return None, "the source's snow, height, land and soil are not on one regular latitude-longitude grid"
    nx, ny = shape
    x = (longitude - grid.start_longitude) / grid.delta_longitude + grid.start_i - 1
    y = (latitude - grid.start_latitude) / grid.delta_latitude + grid.start_j - 1
    turn = 360.0 / abs(grid.delta_longitude)
    x %= turn
    around = nx >= turn - 0.5
    i, j = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    inside = (j >= 0) & (j < ny - 1) & (around | (i < nx - 1))
    i, j = np.where(inside, i, 0), np.where(inside, j, 0)
    at = np.stack([i, i + 1, i, i + 1]) % nx, np.stack([j, j, j + 1, j + 1])
    given = source_snow(met)
    times = times_on_land(given)
    whole = lambda name: np.asarray(fields[name].values, dtype=np.float64) * (times if name == "SNOW" else 1.0)
    land = whole("LANDSEA") > 0.5
    height = whole("SOILHGT")
    marks = glacier_marks(whole("SNOW"), land, height, around=around)
    marked = beside_a_glacier(marks, land, around=around)
    beside = marked[at]
    by_height = marks_by_height(marks, whole("SNOW"), land, height, around=around)[at].any(axis=0)
    mark_height = highest_mark(marks[at], height[at])
    if beside.any() and (land & ~marked).any():
        at = _clear_of_glaciers(at, beside, land & ~marked, grid)
    else:
        beside = np.zeros_like(beside)
    value = lambda name: whole(name)[at]
    u, v = x - np.floor(x), y - np.floor(y)
    depth = given["depth"]
    return {"times": times, **({} if depth is None or depth.shape != shape else {"point_depth": depth[at]}),
            "point_snow": value("SNOW"), "point_height": value("SOILHGT"), "point_land": value("LANDSEA") > 0.5,
            "weight": np.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v]),
            "beside_glacier": beside, "mark_height": mark_height, "by_height": by_height, "skin": value("SKINTEMP") - 273.15,
            "soil": np.stack([value(name) for name in soil]) - 273.15,
            "layers_cm": [(int(name[2:5]), int(name[5:])) for name in soil]}, inside


def _clear_of_glaciers(at, beside, clear, grid):
    """The point indices with each one ``beside`` a glacier replaced by the nearest ``clear`` point on the sphere."""
    from scipy.spatial import cKDTree

    def on_sphere(i, j):
        longitude = np.radians(grid.start_longitude + (i + 1 - grid.start_i) * grid.delta_longitude)
        latitude = np.radians(grid.start_latitude + (j + 1 - grid.start_j) * grid.delta_latitude)
        return np.stack([np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude), np.sin(latitude)], -1)

    candidates = np.nonzero(clear)
    wanted, back = np.unique(np.stack([index[beside] for index in at]), axis=1, return_inverse=True)
    nearest = cKDTree(on_sphere(*candidates)).query(on_sphere(*wanted))[1][back.reshape(-1)]
    moved = tuple(index.copy() for index in at)
    for index, candidate in zip(moved, candidates):
        index[beside] = candidate[nearest]
    return moved


def _on_levels(skin, deep, soil, layers_cm, depths, ruc_step):
    """The start's soil temperature levels (levels, cells) from a skin, the source's layers and the 3 m temperature."""
    if len(depths) == 9:
        from .ruc_soil import nine_levels, on_noah_layers
        return nine_levels(skin, deep, *on_noah_layers(soil, soil, layers_cm), step=ruc_step or "corrected")[0]
    at = np.array([0.0, *(0.005 * (top + bottom) for top, bottom in layers_cm), 3.0])
    column = np.concatenate([skin[None], soil, deep[None]])
    upper = np.clip(np.searchsorted(at, depths), 1, at.size - 1)
    share = ((depths - at[upper - 1]) / (at[upper] - at[upper - 1]))[:, None]
    return (1.0 - share) * column[upper - 1] + share * column[upper]


def place_snow(init, met, *, source_model, ruc_step=None, density=None):
    """Lower the snow of a start's land cells by the rule and give them the bare ground's temperatures; the receipt.

    The file changes only in cells whose snow is lowered. ``ruc_step`` names the step that built RUC's nine levels.
    ``density``: a dictionary that gets the snow density (kg/m3) of the cells that lost a glacier's ice, from the points
    their snow now comes from, for ``snow_depth.place_depth``; at the four points round them it is the ice's."""
    from netCDF4 import Dataset
    from .cycle.land_state import read

    record = {"schema": "hex.snow-by-height/v1", "applied": False}
    if source_model != "htessel":
        return {**record, "reason": "the source's snow is not ECMWF's"}
    if os.environ.get(ENV, "").strip().lower() in ("off", "0", "no"):
        return {**record, "reason": f"{ENV} is off"}
    with NETCDF, Dataset(init, "r+") as data:
        data.set_auto_mask(False)
        get = lambda name: np.asarray(read(data[name])).reshape(-1)
        land = (get("landmask") == 1) & (get("seaice") <= 0)
        cells = np.flatnonzero(land & (get("snow") > 0))
        if not cells.size:
            return {**record, "reason": "no land cell has snow"}
        zgrid = data["zgrid"]
        height = np.asarray(zgrid[:, 0] if zgrid.ndim == 2 else zgrid[0, :, 0], dtype=np.float64)[cells]
        points, inside = source_points(Path(met), *(np.degrees(get(name).astype(np.float64))[cells]
                                                    for name in ("latCell", "lonCell")))
        if points is None:
            return {**record, "reason": inside}
        cells, height = cells[inside], height[inside]
        layers, times = points.pop("layers_cm"), points.pop("times")
        points = {name: values[..., inside] for name, values in points.items()}
        ice = get("ivgtyp")[cells] == int(np.asarray(data["isice_lu"][...]).reshape(-1)[0])
        # The rule counts a point as covered from 10 mm. THE BREAKAGE THIS FIXES (23 Dec 2026): GFS's snow lent to an
        # AIFS start was held against it before its doubling, so 20 mm were needed: 12 of 6,910 US cells of 15 October
        # 2026 were covered or bare against the rule, and single cells were 10 to 70 mm off.
        old = get("snow")[cells].astype(np.float64) * times
        beside = points.pop("beside_glacier").any(axis=0)
        warm = warm_beside_glaciers(points["soil"][0], points["point_land"])
        depth = points.pop("point_depth", None)
        clear = snow_beside_glaciers(old, beside=beside, mark_height=points.pop("mark_height"), by_height=points.pop("by_height"),
                                     height=height, land_ice=ice, warm=warm,
                                     **{name: points[name] for name in ("point_snow", "point_land", "weight")})
        iced = clear < old
        if density is not None and iced.any() and depth is not None:
            # A cell that is only kept covered has no clear point's snow to take a density from: the start program's.
            water, deep = (average_of_points(np.where(depth > 0, values, 0.0), point_land=points["point_land"],
                                             weight=points["weight"])[iced] for values in (points["point_snow"], depth))
            density.update(cells=cells[iced], kg_m3=np.where(deep > 0, water / np.maximum(deep, 1e-12), MPAS_DENSITY))
        new = snow_by_height(clear, height=height, land_ice=ice, point_soil_c=points["soil"][0],
                             **{name: points[name] for name in ("point_snow", "point_height", "point_land")})
        lower = new < old
        record.update(applied=True, covered_from_mm=COVERED_MM, fades_over_at_least_m=FADE_M,
                      bare_ground_c=list(BARE_GROUND_C), glacier_mark_mm=GLACIER_MM,
                      part_glacier=list(PART_GLACIER), small_glacier=list(SMALL_GLACIER), same_ground_m=SAME_GROUND_M,
                      glacier_ground_c=list(GLACIER_GROUND_C), winter_mm=WINTER_MM,
                      cells_beside_a_glacier=int((beside & ~ice).sum()), cells_that_lost_ice=int(iced.sum()),
                      cells_with_snow=int(old.size), cells_lowered=int(lower.sum()),
                      cells_no_longer_covered=int(((old >= COVERED_MM) & (new < COVERED_MM)).sum()))
        if not lower.any():
            return record
        # On cold ground the glacier's points are as cold as the clear ones, so the ground stays as it was.
        ground_kept = ((1.0 - warm * (1.0 - clear / old)) * (new / np.maximum(clear, 1e-12)))[lower]
        cells, height, kept, new = cells[lower], height[lower], new[lower] / old[lower], new[lower]
        written = new / times                            # snow_depth.place_depth multiplies it again
        skin, soil = (points.pop(name)[..., lower] for name in ("skin", "soil"))
        points = {name: values[..., lower] for name, values in points.items()}
        # beside a glacier a cell can lose ice although all four points have some snow: its ground then comes from them all
        all_snowy = ~(points["point_land"] & (points["point_snow"] < COVERED_MM)).any(axis=0)
        points["point_snow"] = np.where(all_snowy, 0.0, points["point_snow"])
        ground = lambda source: ground_by_height(point_value=source, height=height, **points) + 273.15
        depths = np.asarray(read(data["zs"]), dtype=np.float64)
        bare_skin = ground(skin)
        bare_soil = _on_levels(bare_skin, get("tmn")[cells], np.stack([ground(layer) for layer in soil]), layers,
                               depths[0] if depths.ndim == 2 else depths, ruc_step)
        old_skin = get("skintemp")[cells].astype(np.float64)
        new_skin = ground_kept * old_skin + (1.0 - ground_kept) * bare_skin
        soil = np.asarray(read(data["tslb"])).copy()
        soil[cells] = ground_kept[:, None] * soil[cells] + (1.0 - ground_kept[:, None]) * bare_soil.T
        for name, values in (("snow", written), ("snowh", get("snowh")[cells] * kept), ("skintemp", new_skin),
                             ("snowc", np.where(new < COVERED_MM, 0.0, get("snowc")[cells]))):
            whole = get(name).copy()
            whole[cells] = values
            data[name][...] = whole.reshape(data[name].shape)
        data["tslb"][...] = soil.reshape(data["tslb"].shape)
    return {**record, "skin_warmed_by_c": {"mean": round(float((new_skin - old_skin).mean()), 2),
                                           "largest": round(float((new_skin - old_skin).max()), 2)}}
