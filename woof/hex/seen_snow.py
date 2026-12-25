# SPDX-License-Identifier: Apache-2.0
"""ERA5's thin snow on high ground, kept only as far as the day's observed snow map sees it.

ECMWF's snow analysis takes the satellite snow map below 1,500 m only, so on the high plateaus ERA5's snow is its model's
own: a few millimetres over most of Tibet, where the map has bare ground. A land model takes 5 mm for a cover of a half,
and its 2 m air for that much colder. THE BREAKAGE THIS PREVENTS (0.7.5; 120 km globe, 27 November 2026 00Z): snow on 89 % of
the land above 3,000 m in Tibet where GFS has 33 %, and 2 m air up to 12 C colder than from GFS after six hours.

The map is NOAA's IMS (4 km, daily, the northern hemisphere, from 2004). A point of the source's grid is changed where it
is land above ``HIGH_M`` with less than ``THIN_MM`` of snow water, and the map sees snow on less than half of the 28 km
round it: its water is multiplied by twice that share, so snow that is not seen goes and half a cover stays whole. Deeper
snow is never touched. Tibet above 3,000 m, by the cover Noah makes of the water, seen / before / after:

    10 February 2026  0.26 / 0.40 / 0.28      5 May 2026  0.40 / 0.50 / 0.39      27 November 2026  0.34 / 0.49 / 0.35

and the mean absolute error of the cover point by point falls from 0.21, 0.24 and 0.26 to 0.09, 0.15 and 0.13. It falls too
between 1,500 and 3,000 m in the rest of the hemisphere (0.14 to 0.11, 0.09 to 0.07 and 0.15 to 0.11). ECMWF's open data
needs none of this: on 20 December 2026 it had snow on 1 % of Tibet where the map had none, ERA5 on 18 to 34 % on those days.

A row of the source table asks for it (``decode.snow_map``). It works on the first guess, so every start program, land
model and the gfs_v17 start gets the same snow. Strict numerics and ``WOOF_HEX_SNOW_MAP=off`` leave the source's snow; so
does a day without a map, with one line that says so.
"""
from __future__ import annotations

import gzip
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ENV = "WOOF_HEX_SNOW_MAP"
#: m: ECMWF's snow analysis takes the satellite map below this height. mm: thinner snow is less than a whole cover.
HIGH_M, THIN_MM = 1500.0, 50.0
#: The share of seen snow from which a point keeps all of its own.
WHOLE_FROM = 0.5
#: The maps a source row may name (decode.snow_map): where each day's file is, and its grid. IMS: polar stereographic on the
#: WGS 84 ellipsoid, true at 60 N, 80 W downward, 6144 x 6144 cells of 4 km, the first row at the bottom.
MAPS = {"ims": {
    "url": "https://noaadata.apps.nsidc.org/NOAA/G02156/4km/{date:%Y}/ims{date:%Y%j}_00UTC_4km_v{version}.asc.gz",
    "first_day": "2004-02-25", "versions": (("2014-12-03", "1.3"), ("2004-02-25", "1.2")), "days_back": 2,
    "cells": 6144, "cell_m": 4000.0, "true_latitude": 60.0, "down_longitude": -80.0,
    "land": 2, "snow": 4, "window_cells": 7,
    # Its lakes: a body of water or ice under 32,000 km2 (Erie is one, Superior and every sea are not). One speaks for the
    # lakes within 200 km that the map does not draw: on ten days of the winter 2025-26, another lake 20 to 40 km away was
    # frozen or open like the lake itself 98 times in 100, 40 to 80 km away 95 times and 80 to 200 km away 92 times.
    "water": 1, "ice": 3, "lake_cells": 2000, "lake_reach_km": 200.0,
    "citation": "U.S. National Ice Center, IMS Daily Northern Hemisphere Snow and Ice Analysis, NSIDC G02156, doi 10.7265/N52R3PMC",
}}
_A, _B = 6378137.0, 6356752.314245


def read_map(raw: bytes, row: dict) -> np.ndarray:
    """The classes of one day, (rows from the bottom, columns)."""
    n = row["cells"]
    lines = [line for line in gzip.decompress(raw).split(b"\n") if len(line.rstrip()) >= n]
    if len(lines) != n:
        raise ValueError(f"the snow map has {len(lines)} rows of {n} cells, not {n}")
    return np.stack([np.frombuffer(line[:n], np.uint8) for line in lines]) - ord("0")


def map_cell(row: dict, latitude, longitude):
    """(row, column) of each place on the map's grid, as whole numbers; outside the grid they lie outside 0 to cells - 1."""
    e = np.sqrt(1.0 - (_B / _A) ** 2)
    t = lambda p: np.tan(np.pi / 4 - p / 2) / ((1 - e * np.sin(p)) / (1 + e * np.sin(p))) ** (e / 2)
    p, at = np.radians(np.maximum(latitude, 0.0)), np.radians(row["true_latitude"])
    distance = _A * np.cos(at) / np.sqrt(1 - (e * np.sin(at)) ** 2) * t(p) / t(at)
    angle = np.radians(np.asarray(longitude) - row["down_longitude"])
    half = row["cells"] * row["cell_m"] / 2
    return (np.floor((half - distance * np.cos(angle)) / row["cell_m"]).astype(np.int64),
            np.floor((half + distance * np.sin(angle)) / row["cell_m"]).astype(np.int64))


def frozen_lakes(classes, row: dict, latitude, longitude, *, nearest_water=None):
    """1 where the map's lake nearest to each place is frozen, 0 where it is open, NaN with no lake within reach.

    ``nearest_water`` marks places that get NaN also where a sea or a great lake is nearer than that lake."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    n = row["cells"]
    j, i = map_cell(row, latitude, longitude)
    reach = int(np.ceil(1000.0 * row["lake_reach_km"] / row["cell_m"]))
    seen = np.full(np.shape(j), np.nan)
    inside = (np.asarray(latitude) > 0) & (j >= 0) & (j < n) & (i >= 0) & (i < n)
    if not inside.any():
        return seen
    rows, columns = (slice(max(int(k[inside].min()) - reach, 0), int(k[inside].max()) + reach + 1) for k in (j, i))
    part = classes[rows, columns]
    body, count = ndimage.label((part == row["water"]) | (part == row["ice"]), np.ones((3, 3), dtype=bool))
    lake = np.bincount(body.ravel(), minlength=count + 1) < row["lake_cells"]
    # A body cut by the edge of the part read may be a sea; its nearest shore is out of reach of nearly every place.
    lake[np.unique(np.concatenate([body[0], body[-1], body[:, 0], body[:, -1]]))] = False
    lake[0] = False
    y, x = np.nonzero(lake[body])
    if y.size:
        far, which = cKDTree(np.stack([y, x], axis=1)).query(
            np.stack([j[inside] - rows.start, i[inside] - columns.start], axis=1), distance_upper_bound=reach)
        found = np.isfinite(far)
        value = np.full(far.shape, np.nan)
        value[found] = part[y[which[found]], x[which[found]]] == row["ice"]
        if nearest_water is not None and np.any(nearest_water):
            great = (body > 0) & ~lake[body]
            y, x = np.nonzero(great & ~ndimage.binary_erosion(great, np.ones((3, 3), dtype=bool), border_value=1))
            if y.size:
                shore = cKDTree(np.stack([y, x], axis=1)).query(
                    np.stack([j[inside] - rows.start, i[inside] - columns.start], axis=1), distance_upper_bound=reach)[0]
                value[np.asarray(nearest_water)[inside] & (shore <= far)] = np.nan
        seen[inside] = value
    return seen


def seen_share(classes, row: dict, latitude, longitude):
    """The share of the map's land round each place that has snow, NaN where the map has no land to speak of."""
    from scipy.ndimage import uniform_filter
    n, wide = row["cells"], row["window_cells"]
    snow = (classes == row["snow"]).astype(np.float32)
    land = uniform_filter(snow + (classes == row["land"]), wide)
    snow = uniform_filter(snow, wide)
    j, i = map_cell(row, latitude, longitude)
    edge = wide // 2
    inside = (np.asarray(latitude) > 0) & (j >= edge) & (j < n - edge) & (i >= edge) & (i < n - edge)
    j, i = np.where(inside, j, 0), np.where(inside, i, 0)
    known = inside & (land[j, i] >= 0.5)
    return np.where(known, snow[j, i] / np.maximum(land[j, i], 1e-6), np.nan)


def kept(water, height, land, share):
    """The factor of each point's snow: 1, but for thin snow on high ground that the map sees on less than half of it."""
    act = land & (height >= HIGH_M) & (water > 0) & (water < THIN_MM) & (share < WHOLE_FROM)
    return np.where(act, np.nan_to_num(share, nan=1.0) / WHOLE_FROM, 1.0)


def _day(name: str) -> datetime:
    return datetime.strptime(name, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def fetch_map(row: dict, valid: datetime) -> tuple[bytes, str]:
    """(the file, its address) of the newest day at or before ``valid``, from the cache or the archive."""
    import urllib.error
    from .assets import user_cache_home
    from .net_retry import read_url
    valid = valid.replace(tzinfo=timezone.utc) if valid.tzinfo is None else valid.astimezone(timezone.utc)
    if valid < _day(row["first_day"]):
        raise ValueError(f"the snow map begins on {row['first_day']}")
    last = None
    for back in range(row["days_back"] + 1):
        date = valid.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=back)
        version = next((v for since, v in row["versions"] if date >= _day(since)), row["versions"][-1][1])
        url = row["url"].format(date=date, version=version)
        file = user_cache_home() / "snow-maps" / url.rsplit("/", 1)[1]
        if file.is_file():
            return file.read_bytes(), url
        if os.environ.get("WOOF_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on"):
            last = OSError("WOOF_OFFLINE=1 forbids fetching the snow map")
            continue
        try:
            raw = read_url(url, timeout=60)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            last = error
            continue
        file.parent.mkdir(parents=True, exist_ok=True)
        part = file.with_name(f"{file.name}.{os.getpid()}.part")
        part.write_bytes(raw)
        os.replace(part, file)
        return raw, url
    raise last


def keep_seen_snow(row: dict, met, valid: datetime, *, fetch=fetch_map) -> dict | None:
    """Lower the thin snow of the first guess ``met`` that the map does not see; the receipt, None for a row that names no
    map."""
    named = row["decode"].get("snow_map")
    if named is None:
        return None
    from . import numerics
    from .snow_depth import scale_snow
    from .wps_intermediate import WpsIntermediateReader
    table = MAPS[named]
    record = {"schema": "hex.seen-snow/v1", "map": named, "applied": False}
    if numerics.is_strict():
        return {**record, "reason": "strict numerics: the source's own snow"}
    if os.environ.get(ENV, "").strip().lower() in ("off", "0", "no"):
        return {**record, "reason": f"{ENV} is off: the source's own snow"}
    wanted = {"SNOW", "SOILHGT", "LANDSEA"}
    with WpsIntermediateReader(met) as reader:
        fields = {field.field: field for field in reader.iter_fields(include=wanted)}
    missing = sorted(wanted - set(fields))
    if missing:
        return {**record, "reason": f"the first guess has no {', '.join(missing)}"}
    snow = fields["SNOW"]
    grid = snow.projection
    if grid.name != "latlon" or any((f.projection, f.nx, f.ny) != (grid, snow.nx, snow.ny) for f in fields.values()):
        return {**record, "reason": "the source's snow, height and land are not on one regular latitude-longitude grid"}
    latitude = grid.start_latitude + grid.delta_latitude * (np.arange(snow.ny) + 1 - grid.start_j)
    longitude = grid.start_longitude + grid.delta_longitude * (np.arange(snow.nx) + 1 - grid.start_i)
    longitude, latitude = np.meshgrid(longitude, latitude, indexing="ij")
    water, height, land = (np.asarray(fields[name].values, np.float64) for name in ("SNOW", "SOILHGT", "LANDSEA"))
    thin = kept(water, height, land > 0.5, np.zeros(water.shape)) < 1
    if not thin.any():
        return {**record, "reason": f"no thin snow on land above {HIGH_M:.0f} m"}
    try:
        raw, url = fetch(table, valid)
        share = seen_share(read_map(raw, table), table, latitude, longitude)
    except (OSError, ValueError, EOFError) as error:
        why = f"no snow map for this start: {error}"
        print(f"woof hex: the source's snow on high ground stays as it is ({why})", file=sys.stderr)
        return {**record, "reason": why}
    factor = kept(water, height, land > 0.5, share)
    lower = factor < 1
    record.update(applied=True, address=url, citation=table["citation"], high_ground_m=HIGH_M, thin_snow_mm=THIN_MM,
                  points_with_thin_snow=int(thin.sum()), points_lowered=int(lower.sum()),
                  points_bare_now=int((lower & (factor == 0)).sum()))
    if lower.any():
        scale_snow(met, factor, ("SNOW", "SNOWH", "SNOD"))
        print(f"woof hex: thin snow above {HIGH_M:,.0f} m kept as far as NOAA's snow map sees it: {record['points_lowered']:,} of "
              f"{record['points_with_thin_snow']:,} points of the source lowered, {record['points_bare_now']:,} to none",
              file=sys.stderr)
    return record
