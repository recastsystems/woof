# SPDX-License-Identifier: Apache-2.0
"""The temperature a start gives open water, from the source's own water and, for a small lake, the soil round it.

Two defects in MPAS-A's case 7 put a wrong temperature on water, and with ``sst_update`` off it is held all run:

* ``SKINTEMP`` is interpolated with no land-sea mask, so water beside land takes part of the land's. On the v8.4.2 route
  the engine's ``--masked-skintemp`` mends it; the RRFS producer's worker (``hrrrv5`` and the other RRFS suites) has no
  such switch. THE BREAKAGE (``hrrrv5`` over the southeast, 10 Dec 2026 18Z, 3 km, hrrr-gfs): 274 open-water cells began
  above 306 K, one beside Andros Island at 313.1 K. ``mask=True`` mends it here, after the worker.
* a lake the source does not resolve takes the nearest water the search finds, an ocean hundreds of km away
  (:func:`inland_water_pass`); a small lake HRRR or RRFS does resolve takes that model's own lake surface, too warm in
  December and too cold in April (:func:`small_lakes`).

And one in every start program: a lake the source says nothing of is ice where the ground beside it is colder than
271.4 K at that hour, so that a cold night freezes it and a mild afternoon thaws it (:func:`small_lake_ice`).

And one in the first guess it is given: a file that has the sea's own temperature beside its skin (``SST``: ERA5, and
files made from it) had it passed over, and the sea began at the skin of that hour (:func:`with_sea_record`).

Land, ice-covered water and every cell the rules do not name keep their bytes. Strict numerics runs none of this.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, NamedTuple

from .netcdf_lock import NETCDF

#: The source's first two soil layers, by the WPS names the case-7 dispatch reads (GFS and GEFS 0-10 and 10-40 cm,
#: ERA5 and IFS 0-7 and 7-28 cm). Their mean, the soil temperature about the 10 cm interface, is the lagged surface
#: temperature a small lake follows (see inland_water_temperature).
INLAND_WATER_SOIL_FIELDS = (("ST000010", "ST010040"), ("ST000007", "ST007028"))
#: A source that publishes soil at points of depth instead (ICON, RUC in HRRR and RRFS) is read at the middles of GFS's
#: first two layers, cm.
INLAND_WATER_NODE_DEPTHS_CM = (5.0, 25.0)
#: Liquid water: below this the source's second soil layer says the ground (and a small lake) is frozen.
INLAND_WATER_FREEZING_K = 273.15
#: A lake that HRRR or RRFS resolves is small under this area.
SMALL_LAKE_KM2 = 1000.0
#: The skin of the nearest source point, in the files made from HRRR and RRFS (``hrrr_intermediate``, and woof's table
#: wps-intermediate-fields). ``SKINTEMP`` is a mean of the points round it, and on a lake of a few points partly land's.
LAKE_SKIN = "LAKESKIN"
#: Water fields of an init that hold one temperature on open water.
WATER_FIELDS = ("skintemp", "sst", "tmn", "tslb")


class SourceWater(NamedTuple):
    projection: Any
    landsea: Any            # 1 land, 0 water, (nx, ny)
    skin: Any
    soil: tuple[Any, Any]   # the first two layers, or the two depths of a node source
    soil_names: tuple[str, ...]
    ruc: bool
    tells_ice: bool = True  # the source publishes SEAICE
    own_sea: Any = None     # the water points where ``skin`` is the file's SST and not its SKINTEMP
    ice: Any = None         # SEAICE, where the source publishes it
    lake_skin: Any = None   # LAKE_SKIN, or SKINTEMP in a file made before it had one


def _latlon_index(projection, nx: int, lat, lon):
    """Fractional 0-based source indices (x along longitude, y along latitude) of a regular lat-lon WPS grid."""
    import numpy as np

    dlon = float(projection.delta_longitude)
    dlat = float(projection.delta_latitude)
    # Longitudes east of the grid's start in [0, 360): MPAS stores lonCell in [0, 2 pi), a WPS grid may start west of 0.
    east = np.mod(np.asarray(lon, dtype=np.float64) - float(projection.start_longitude), 360.0)
    x = east / dlon + (float(projection.start_i) - 1.0)
    y = (np.asarray(lat, dtype=np.float64) - float(projection.start_latitude)) / dlat + (float(projection.start_j) - 1.0)
    return x, y


class _Stencil:
    """The source points about each cell, wrapped round the globe where the source does."""

    def __init__(self, shape, projection, lat_deg, lon_deg):
        import numpy as np

        self.nx, self.ny = shape
        self.wraps = abs(self.nx * float(projection.delta_longitude) - 360.0) < 1e-3
        x, y = _latlon_index(projection, self.nx, lat_deg, lon_deg)
        self.i0, self.j0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        self.fx, self.fy = (x - self.i0).astype(np.float64), (y - self.j0).astype(np.float64)
        self.inside = (y >= 0) & (y <= self.ny - 1)
        if not self.wraps:
            self.inside &= (x >= 0) & (x <= self.nx - 1)

    def index(self, di, dj):
        import numpy as np

        i = self.i0 + di
        return (np.mod(i, self.nx) if self.wraps else np.clip(i, 0, self.nx - 1)), np.clip(self.j0 + dj, 0, self.ny - 1)

    def at(self, field, di, dj):
        return field[self.index(di, dj)]

    def offsets(self, radius: int = 2):
        return [(di, dj) for di in range(1 - radius, radius + 1) for dj in range(1 - radius, radius + 1)]

    def bilinear(self, field):
        fx, fy = self.fx, self.fy
        return ((1 - fx) * (1 - fy) * self.at(field, 0, 0) + fx * (1 - fy) * self.at(field, 1, 0)
                + (1 - fx) * fy * self.at(field, 0, 1) + fx * fy * self.at(field, 1, 1))

    def take(self, chosen):
        out = object.__new__(_Stencil)
        out.nx, out.ny, out.wraps = self.nx, self.ny, self.wraps
        for name in ("i0", "j0", "fx", "fy", "inside"):
            setattr(out, name, getattr(self, name)[chosen])
        return out


def inland_water_temperature(landsea, soil1, soil2, skin, projection, lat_deg, lon_deg, *, radius: int = 2):
    """Which water cells the source does not resolve, and the surface temperature each one takes.

    ``landsea``, ``soil1``, ``soil2`` and ``skin`` are the source's LANDSEA (1 land, 0 water), first- and
    second-layer soil temperature and SKINTEMP slabs, shaped ``(nx, ny)`` as :class:`WpsIntermediateReader` yields
    them, on a regular lat-lon grid.
    A cell is unresolved water when no LANDSEA=0 point lies in the ``2*radius`` square of source points about it
    (radius 2 is the sixteen-point stencil: about 50 km for GFS 0.25 degree). Its temperature is the bilinear mean
    of the first two soil layers at the four source points about it, which are land; where that is below freezing
    the source's own skin there, capped at freezing.  Returns ``(unresolved, value)`` over the given cells.
    """
    import numpy as np

    near = _Stencil(landsea.shape, projection, lat_deg, lon_deg)
    water_near = np.zeros(near.i0.shape, dtype=bool)
    for di, dj in near.offsets(radius):
        water_near |= near.at(landsea, di, dj) < 0.5
    unresolved = near.inside & ~water_near
    lagged = 0.5 * (near.bilinear(soil1.astype(np.float64)) + near.bilinear(soil2.astype(np.float64)))
    frozen = np.minimum(near.bilinear(skin.astype(np.float64)), INLAND_WATER_FREEZING_K)
    value = np.where(lagged >= INLAND_WATER_FREEZING_K, lagged, frozen).astype(np.float32)
    return unresolved, value


def shore_points_with_land_heat(landsea, skin, *, over_k: float = 3.0):
    """The source's water points beside land whose skin stands more than ``over_k`` from the open water near them.

    THE BREAKAGE THIS PREVENTS (GFS 0.25 degree, 10 Dec 2026 12Z, hour 6): GFS's own file is an interpolation of its model
    grid, and 70 of its water points held a skin above 306 K, one 310.9 K; the sea round Andros Island, 299 K, began at
    306.6 K from them even with the land left out."""
    import numpy as np
    from scipy.ndimage import binary_erosion, uniform_filter

    water = landsea < 0.5
    open_water = binary_erosion(water, np.ones((3, 3), dtype=bool), border_value=1)
    count = uniform_filter(open_water.astype(np.float64), 5, mode="nearest")
    total = uniform_filter(np.where(open_water, skin, 0.0).astype(np.float64), 5, mode="nearest")
    known = count > 1e-6
    mean = np.divide(total, count, out=np.zeros_like(total), where=known)
    return water & ~open_water & known & (np.abs(skin - mean) > over_k)


#: K. An SST outside is a gap or a fill value; the sea freezes at 271.3 K.
SEA_RECORD_K = (271.0, 310.0)


def with_sea_record(landsea, skin, sea):
    """``(skin, where)``: the file's ``SST`` in place of its skin at every water point that has one of its own.

    THE BREAKAGE THIS PREVENTS (starts from ERA5 and AIFS, 23 Dec 2026): NOAA's and NCAR's start programs copy ``SKINTEMP``
    into the sea and read an ``SST`` only from a file named by itself. The skin of a 0.25 degree point beside the land is
    part land: on 1,745 sea cells within 10 km of the Gulf coast the sea began 1.0 K too cold at 05Z and 0.7 K too warm at
    17Z against the satellite analysis, with the file's own SST 0.2 and 0.4 K off, and with ``sst_update`` off it stays."""
    import numpy as np

    if sea is None:
        return skin, None
    own = ((landsea < 0.5) & np.isfinite(sea) & (sea >= SEA_RECORD_K[0]) & (sea <= SEA_RECORD_K[1])
           & (np.abs(sea - skin) > 0.01))
    return (np.where(own, sea, skin), own) if own.any() else (skin, None)


def masked_water_temperature(landsea, skin, near: _Stencil, *, resampled: bool = False, only_odd: bool = False,
                             own_sea=None):
    """``(mixed, value)``: the water cells with both land and water among their sixteen source points, and the skin of
    the water points alone: the four points about the cell weighted as before, else all sixteen by distance.

    A water point that holds the land's heat (:func:`shore_points_with_land_heat`) is used only where the cell has no
    other. ``resampled``: the source file is itself an interpolation to a lat-lon box (HRRR, RRFS), so every water point
    beside land is such a point. ``only_odd``: only the cells with such a point near (the engine left the land out).
    ``own_sea``: the points whose ``skin`` is the sea's own temperature. None of them holds land's heat, and a cell near
    one is among ``mixed`` wherever it lies."""
    import numpy as np

    water = landsea < 0.5
    if resampled:
        from scipy.ndimage import binary_erosion
        odd = water & ~binary_erosion(water, np.ones((3, 3), dtype=bool), border_value=1)
    else:
        odd = shore_points_with_land_heat(landsea, skin)
    if own_sea is not None:
        odd &= ~own_sea
    usable = [water & ~odd, water]
    seen_land = np.zeros(near.i0.shape, dtype=bool)
    seen_water = np.zeros(near.i0.shape, dtype=bool)
    for di, dj in near.offsets():
        wet = near.at(water, di, dj)
        seen_water |= wet
        seen_land |= ~wet
    mixed = near.inside & seen_land & seen_water
    if only_odd:
        reached = np.zeros(near.i0.shape, dtype=bool)
        for di, dj in near.offsets():
            reached |= near.at(odd, di, dj)
        mixed &= reached
    if own_sea is not None:
        for di, dj in near.offsets():
            mixed |= near.inside & near.at(own_sea, di, dj)
    part = near.take(mixed)
    value = np.full(part.i0.shape, np.nan)
    skin = skin.astype(np.float64)
    corner = {(0, 0): (1 - part.fx) * (1 - part.fy), (1, 0): part.fx * (1 - part.fy),
              (0, 1): (1 - part.fx) * part.fy, (1, 1): part.fx * part.fy}
    for points in usable:
        for weights in (corner, {o: 1.0 / ((o[0] - part.fx) ** 2 + (o[1] - part.fy) ** 2 + 1e-6) for o in part.offsets()}):
            total, summed = np.zeros(value.shape), np.zeros(value.shape)
            for (di, dj), weight in weights.items():
                w = np.where(part.at(points, di, dj), weight, 0.0)
                total += w
                summed += w * part.at(skin, di, dj)
            fill = np.isnan(value) & (total > 1e-3)
            value[fill] = summed[fill] / total[fill]
    return mixed, value


def small_lakes(source: SourceWater, limit_km2: float):
    """``(lake number of every source point, the temperature of each lake)``: the source's bodies of water under
    ``limit_km2`` that do not touch the file's edge, each half way between its own mean temperature in the source and the
    mean of the two soil depths over the land round it (freezing at the coldest: the source says the water is open).
    Lake 0 is every other point, with NaN.

    Against USGS water-temperature gauges in lakes of 9 to 1,000 km2 that HRRR resolves, 41 gauges and 121 readings at
    five HRRR hours of 2026 (15 April 12Z, 28 July 18Z, 15 October 06Z, 8 December 06Z, 19 December 18Z), the mean
    absolute error is 2.1 K for HRRR's own lakes, 2.2 K for the soil and 1.3 K for their mean. At each hour the mean is
    within 0.5 K of the better of the two or better than both: a lake lags the soil in autumn, and HRRR's lakes are too cold in spring."""
    import numpy as np
    from scipy import ndimage

    water = source.landsea < 0.5
    label, count = ndimage.label(water, structure=np.ones((3, 3), dtype=bool))
    temperature = np.full(count + 1, np.nan)
    if not count:
        return label, temperature
    nx, ny = water.shape
    lat = float(source.projection.start_latitude) + float(source.projection.delta_latitude) * np.arange(ny)
    area = (111.19 ** 2 * abs(float(source.projection.delta_latitude) * float(source.projection.delta_longitude))
            * np.cos(np.radians(lat)))
    size = np.bincount(label.ravel(), weights=np.broadcast_to(area, (nx, ny)).ravel(), minlength=count + 1)
    edge = np.unique(np.concatenate([label[0], label[-1], label[:, 0], label[:, -1]]))
    small = size < limit_km2
    small[edge] = False
    small[0] = False
    lagged = 0.5 * (source.soil[0].astype(np.float64) + source.soil[1].astype(np.float64))
    land = ~water & np.isfinite(lagged)
    boxes = ndimage.find_objects(label)
    for k in np.flatnonzero(small):
        x, y = boxes[k - 1]
        x, y = slice(max(x.start - 1, 0), x.stop + 1), slice(max(y.start - 1, 0), y.stop + 1)
        rim = ndimage.binary_dilation(label[x, y] == k, np.ones((3, 3), dtype=bool)) & land[x, y]
        if rim.any():
            own = float(source.skin[x, y][label[x, y] == k].astype(np.float64).mean())
            temperature[k] = max(0.5 * (own + float(lagged[x, y][rim].mean())), INLAND_WATER_FREEZING_K)
    return label, temperature


def _nearest_lake(near: _Stencil, label):
    """The source's body of water nearest to each cell among the points round it, 0 with none."""
    import numpy as np

    best = np.full(near.i0.shape, np.inf)
    number = np.zeros(near.i0.shape, dtype=np.int64)
    for di, dj in near.offsets():
        here = near.at(label, di, dj)
        away = np.where(here > 0, (di - near.fx) ** 2 + (dj - near.fy) ** 2, np.inf)
        closer = away < best
        best[closer], number[closer] = away[closer], here[closer]
    return number


def _held_lakes(source: SourceWater, near: _Stencil):
    """``(which, ice, skin)``: the cells on a small lake of the source, with the ice and the skin of its nearest point."""
    import numpy as np

    label, lake = small_lakes(source, SMALL_LAKE_KM2)
    number = _nearest_lake(near, label)
    best = np.full(number.shape, np.inf)
    ice, skin = np.zeros(number.shape), np.full(number.shape, np.nan)
    for di, dj in near.offsets():
        away = np.where(near.at(label, di, dj) == number, (di - near.fx) ** 2 + (dj - near.fy) ** 2, np.inf)
        closer = away < best
        best[closer] = away[closer]
        ice[closer], skin[closer] = near.at(source.ice, di, dj)[closer], near.at(source.lake_skin, di, dj)[closer]
    return near.inside & np.isfinite(lake)[number], ice, skin


def _day_ice(when, off: str | None):
    """woof's rule for the lakes a source with a lake model holds cold without ice, with the day's map; ``off``: why
    none is to be read."""
    import os

    from woof.ingest import lake_ice

    if off is None and os.environ.get("WOOF_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on"):
        def refuse(*_, **__):
            raise ConnectionError("WOOF_OFFLINE=1 forbids fetching it")
        seen, tried = lake_ice.acquire_observed_lake_ice(when, opener=refuse)
        if seen is not None:
            return lake_ice.LakeIceProvider(lake_ice.OWN_ICE, seen)
        off = tried[-1]
    if off is not None:
        return lake_ice.LakeIceProvider(lake_ice.OWN_ICE, fallback=off)
    return lake_ice.resolve_lake_ice_provider(lake_ice.OWN_ICE, when, where="this start")


def read_source_water(met: Path) -> tuple[SourceWater | None, str | None]:
    """The source's water, skin and shallow soil from its intermediate, or ``(None, why not)``."""
    import numpy as np

    from .mpasphys.rrfs.cold_start_rrfs import _column_at, _soil_level
    from .wps_intermediate import WpsIntermediateReader

    slabs: dict[str, Any] = {}
    with WpsIntermediateReader(met) as reader:
        wanted = {"LANDSEA", "SKINTEMP", "SEAICE", "SST", LAKE_SKIN, *(name for names in INLAND_WATER_SOIL_FIELDS for name in names),
                  *(f"SOILT{depth:03d}" for depth in range(1000))}
        for field in reader.iter_fields(include=wanted):
            slabs.setdefault(field.field.upper(), field)
    missing = [name for name in ("LANDSEA", "SKINTEMP") if name not in slabs]
    if missing:
        return None, f"the source publishes no {' and no '.join('land mask' if n == 'LANDSEA' else 'surface temperature' for n in missing)}"
    pair = next((names for names in INLAND_WATER_SOIL_FIELDS if all(name in slabs for name in names)), None)
    nodes = sorted((level[1], name) for name in slabs if name.startswith("SOILT") and (level := _soil_level(name)))
    used = [slabs[name] for name in ("LANDSEA", "SKINTEMP", *(pair or [name for _, name in nodes]))]
    if used[0].projection.name != "latlon" or len({(s.nx, s.ny, s.projection) for s in used}) != 1:
        return None, "the source's file is not one regular latitude-longitude grid"
    if pair is None and not nodes:
        return None, "the source publishes no shallow soil temperature"
    landsea = slabs["LANDSEA"].values
    # HRRR's and RRFS's own lakes and shores, whether the file carries RUC's nine nodes or the four layers a Noah start
    # reads.  THE BREAKAGE THIS PREVENTS (woof hex 0.7.15): the rule asked for the nodes, which only the RRFS suites
    # read, so a region on the default suite kept HRRR's lakes as they are (Red Rock Lake, Iowa, 21 May 2024: 284.4 K,
    # against 290.3 K on hrrrv5).
    from .soil_handover import _RUC_SOURCES
    ruc = "SOILT000" in slabs or (slabs["LANDSEA"].map_source or "").strip() in _RUC_SOURCES
    if pair is not None:
        soil, names = tuple(slabs[name].values for name in pair), pair
        if ruc:
            soil = tuple(np.where(landsea >= 0.5, slab, np.nan) for slab in soil)
    else:
        land = landsea >= 0.5
        valid = lambda slab: land & (slab > 150.0) & (slab < 400.0)  # noqa: E731
        values = [slabs[name].values for _, name in nodes]
        soil = tuple(_column_at([depth for depth, _ in nodes], values, target, valid)
                     for target in INLAND_WATER_NODE_DEPTHS_CM)
        soil = tuple(np.where(land & (slab > 150.0), slab, np.nan) for slab in soil)
        names = tuple(name for _, name in nodes)
    sea = slabs.get("SST")
    if sea is not None and (sea.nx, sea.ny, sea.projection) != (used[0].nx, used[0].ny, used[0].projection):
        sea = None
    skin, own_sea = with_sea_record(landsea, slabs["SKINTEMP"].values, None if sea is None else sea.values)
    return SourceWater(used[0].projection, landsea, skin, soil, tuple(names), ruc,
                       "SEAICE" in slabs, own_sea, slabs["SEAICE"].values if "SEAICE" in slabs else None,
                       slabs.get(LAKE_SKIN, slabs["SKINTEMP"]).values), None


def small_lake_ice(out: Path, source: SourceWater, start_time: str, *, fetch=None) -> tuple[dict[str, Any], Any]:
    """Which lakes the source says nothing of are frozen: as the day's snow and ice map sees the nearest lake. Returns the
    record and the cells that were opened.

    THE BREAKAGE THIS PREVENTS (AIFS, 23 Dec 2026 00Z): the start program makes ice of every water cell with a skin under
    271.4 K, and the skin of a lake the source does not hold is the ground's. 4,658 of 6,795 small lakes of HRRR's area
    began as ice, 931 in HRRR. Against the map itself, over the 27,000 lake cells of the northern hemisphere on ten
    days from 28 November 2025 to 20 April 2026, the ground's skin is right for 65 to 89 in 100.

    The map is NOAA's IMS (``seen_snow``: 4 km, daily, the northern hemisphere, 0.4 MB); a start ahead of today takes the
    newest one. Where it has no lake within 200 km, south of the equator, and when it cannot be read, the lake is frozen
    where the mean of the source's first two soil layers is below freezing: right for 69 to 93 in 100 of the same lakes,
    and the same by day and by night.

    A source without SEAICE (AIFS) says nothing of the ice on the lakes it does hold: Mille Lacs, one of its water points
    at 270.6 K, began as ice on 22 Dec 2026 where the map had open water. Such a lake takes the map's word too, unless a
    sea or a great lake is nearer; without the map it keeps what its own skin says.

    HRRR and RRFS have a lake model, and leave some lakes below freezing without a word of ice. Those starts take woof's
    rule (``woof.ingest.lake_ice``, ``decide_cold``), the one WOOF-ArWen starts from, so that a lake begins the same way on both
    engines: a lake keeps the source's ice or open water, but for one that is below freezing without ice, with its skin or
    the air under 271.4 K. The day's map at 1 km decides that one. A lake the source does not hold is as cold as the air.
    Without the map a lake is frozen where the source's own skin is under 271.4 K, or the ground round one it does not hold
    is frozen. THE BREAKAGES THIS PREVENTS: lakes of 250 to 271 K began as water of 273.15 K in air of 245 K (HRRR Alaska,
    20 Dec 2026 12Z, Utqiagvik); 58 lake cells HRRR has above freezing began as ice, their skin mixed with the cold
    land's (HRRR, 10 Dec 2025 14Z, Lake Superior; :data:`LAKE_SKIN`).

    A lake whose state changes is written as the Great Lakes are (``lake_analysis``):
    open water at the freezing point or warmer, or a whole cover of ice."""
    import os
    from datetime import datetime, timezone

    import numpy as np
    from netCDF4 import Dataset

    from .lake_analysis import ICE_THRESHOLD
    from .seen_snow import ENV as MAP_SWITCH, MAPS, fetch_map, frozen_lakes, read_map

    with NETCDF, Dataset(out) as ds:
        ds.set_auto_mask(False)
        land = np.asarray(ds["landmask"][:]).reshape(-1)
        n = land.size
        flat = lambda name: np.asarray(ds[name][:]).reshape(-1)[:n]  # noqa: E731
        share = flat("xice").astype(np.float64)
        classed = flat("xland") < 1.5 if "xland" in ds.variables else share >= ICE_THRESHOLD
        cells = np.flatnonzero(land == 0)
        lat = np.degrees(np.asarray(ds["latCell"][:], dtype=np.float64))[cells]
        lon = np.degrees(np.asarray(ds["lonCell"][:], dtype=np.float64))[cells]
        air = flat("t2m").astype(np.float64)[cells] if "t2m" in ds.variables else None
        spacing_m = float(np.sqrt(np.median(flat("areaCell")[cells]))) if "areaCell" in ds.variables and cells.size else 3000.0
    near = _Stencil(source.landsea.shape, source.projection, lat, lon)
    held = ~near.inside
    for di, dj in near.offsets():
        held |= near.at(source.landsea, di, dj) < 0.5
    asked = ~held if source.tells_ice else near.inside
    lake_model = source.ruc and source.tells_ice
    if lake_model:
        on_lake, ice, skin = _held_lakes(source, near)
        asked |= on_lake
        ice, skin = ice[asked], skin[asked]
        air = None if air is None else air[asked]
    cells, lat, lon, near, held = cells[asked], lat[asked], lon[asked], near.take(asked), held[asked]
    if not cells.size:
        return {"lakes": 0}, cells
    record: dict[str, Any] = {"lakes": int((~held).sum()), "frozen_by_the_ground": int(classed[cells[~held]].sum())}
    seen = np.full(cells.size, np.nan)
    row = MAPS["ims"]
    soil = [_over_land(slab).astype(np.float64) for slab in source.soil]
    ground = 0.5 * (near.bilinear(soil[0]) + near.bilinear(soil[1])) < INLAND_WATER_FREEZING_K
    is_ice = share[cells] >= ICE_THRESHOLD
    when = min(datetime.strptime(start_time[:19].replace("T", "_"), "%Y-%m-%d_%H:%M:%S"),
               datetime.now(timezone.utc).replace(tzinfo=None))
    off = f"{MAP_SWITCH}=off" if os.environ.get(MAP_SWITCH, "").strip().lower() in ("off", "0", "no") else None
    if lake_model:
        from woof.ingest import lake_ice

        if air is None:
            air = near.bilinear(source.skin.astype(np.float64))
        ice, skin = np.where(held, ice, 0.0), np.where(held, skin, air)
        cold, frozen, day = _day_ice(when, off).decide_cold(ice, skin, air, lat=lat, lon=lon, lake_mask=np.ones(cells.size, bool),
                                                            dx_m=spacing_m, skin_from_air=~held)
        if "fallback" in day:
            frozen = np.where(held, frozen, cold & ground)
            day["frozen_cells"] = int(frozen.sum())
        if cold.any():
            lake_ice.announce_cold(day, where="this start", keep="",
                                   unseen=" or the ground round a lake it does not hold is frozen")
        change = (ice < lake_ice.NO_ICE) & ((frozen != is_ice) | (frozen != classed[cells]))
        frozen = np.where(ice < lake_ice.NO_ICE, frozen, is_ice)
        record.update(rule="woof.ingest.lake_ice", day=day)
        return _write_lake_ice(out, record, cells, held, frozen, change)
    if off is not None:
        record["reason"] = off
    elif lat.max() > 0:
        try:
            raw, url = (fetch or fetch_map)(row, when)
            seen = frozen_lakes(read_map(raw, row), row, lat, lon, nearest_water=held)
            record.update(map=url, citation=row["citation"])
        except (OSError, ValueError) as error:
            record["reason"] = f"{type(error).__name__}: {error}"
            print(f"woof hex init: the day's snow and ice map could not be read ({error}); a small lake is frozen where the "
                  "ground round it is", file=sys.stderr)
    frozen = np.where(np.isfinite(seen), seen > 0.5, ground)
    change = (frozen != is_ice) | (frozen != classed[cells])
    change &= ~held | np.isfinite(seen)
    record["seen_on_the_map"] = int(np.isfinite(seen[~held]).sum())
    if held.any():
        record["lakes_the_source_holds"] = {"seen_on_the_map": int(np.isfinite(seen[held]).sum())}
    return _write_lake_ice(out, record, cells, held, frozen, change)


def _write_lake_ice(out: Path, record: dict[str, Any], cells, held, frozen, change) -> tuple[dict[str, Any], Any]:
    """The counts of :func:`small_lake_ice`, and the lakes whose state changes in the init."""
    import numpy as np

    from .lake_analysis import _write

    counts = lambda which: {"frozen": int((frozen & which).sum()), "opened": int((change & ~frozen & which).sum()),  # noqa: E731
                            "given_ice": int((change & frozen & which).sum())}
    record.update(counts(~held))
    if held.any():
        record["lakes_the_source_holds"] = {**record.get("lakes_the_source_holds", {}), "lakes": int(held.sum()), **counts(held)}
    if change.any():
        _write(out, cells[change], np.full(int(change.sum()), np.nan), frozen[change].astype(np.float64))
    return record, cells[change & ~frozen]


def named_sea(sfc_met: Path, lat, lon):
    """Which cells took their water temperature from the surface file of ``--sfc-met``: every cell with a water point of
    that file among its sixteen, or every cell where the file has no land mask on a latitude-longitude grid (the start
    program then reads it as it is). None where the file holds no ``SST`` and no ``SKINTEMP``."""
    import numpy as np

    from .wps_intermediate import WpsIntermediateReader

    with WpsIntermediateReader(sfc_met) as reader:
        found = {field.field.upper(): field for field in reader.iter_fields(include={"SST", "SKINTEMP", "LANDSEA"})}
    if "SST" not in found and "SKINTEMP" not in found:
        return None
    mask = found.get("LANDSEA")
    if mask is None or mask.projection.name != "latlon":
        return np.ones(np.shape(lat), dtype=bool)
    near = _Stencil(mask.values.shape, mask.projection, lat, lon)
    wet = np.zeros(near.i0.shape, dtype=bool)
    for di, dj in near.offsets():
        wet |= near.at(mask.values, di, dj) < 0.5
    return near.inside & wet


def inland_water_pass(out: Path, met: Path, skin_record: dict[str, Any], *, mask: bool = False,
                      start_time: str | None = None, sfc_met: Path | None = None) -> dict[str, Any]:
    """Open water takes a water temperature: a lake value where the source has no water near, its own water elsewhere.

    THE BREAKAGE THIS FIXES (woof hex 0.7.6, convection_permitting zoom globe 96 to 3 km about 35.5N 97.5W, GFS
    2026-12-08 06Z, 10 Dec 2026): ``--masked-skintemp yes`` (the default since 2 Nov 2026, see
    :func:`init_door.masked_skintemp`) gives a water cell only LANDSEA=0 source points, ending in an unbounded search.  GFS 0.25
    degree resolves none of the reservoirs of Texas, Oklahoma and Kansas, so each searched to the nearest GFS water
    point: Possum Kingdom, Arrowhead, Kickapoo and Ray Roberts started at 292.4 K, Lake Meredith at 295.6 K, Texoma
    and the Oklahoma lakes at 284.8-286.6 K, where the land beside them was 273-278 K; 1,087 water cells in the core
    sat 11.2 K over their land neighbours on average. With sst_update off the value held all run: 827 of the 1,093
    core cells whose 2 m temperature stood more than 2 K over their neighbours at 09Z were these lakes (+3.95 K
    mean, the hot dots on the site's WOOF-against-HRRR sheet), and a 96 km Karakoram water cell at 35.6N 76.5E sat
    at 297.0 K under 251 K air (sensible 641, latent 1,290 W/m2 at f006).

    A water cell with no source water within the sixteen-point stencil takes the mean of the source's first two
    soil layers (GFS 0-10 and 10-40 cm), the soil temperature about 10 cm: the lagged surface temperature a small lake
    follows, in the place of WRF's daily-mean air temperature for lakes (metgrid TAVGSFC). Against the five USGS lake
    and reservoir water-temperature gauges of the region that hour (Hubbard Creek TX 286.0 K, Cheney KS 281.6 K,
    Maumelle and Winona AR 285.8 K, Storm Lake IA 277.3 K) it is -0.9 to +0.4 K; the 10-40 cm layer alone is +2.9 to
    +3.1 K and the 0-10 cm layer -2.1 to -4.6 K, and the searched value stood +6.3 and +10.7 K at Hubbard Creek and
    Cheney. Measured on one night start (06Z); the first layer carries part of the day's cycle, so a daytime start
    sits warmer by part of it. Where it is below freezing the cell keeps the
    source's skin there, capped at 273.15 K.

    A source on soil points instead of layers (ICON; RUC's in HRRR and RRFS) is read at 5 and 25 cm, land points only.
    ``mask``: the worker had no land-sea mask of its own (the RRFS producer), so every water cell with land among its
    sixteen source points takes the source's water points alone (:func:`masked_water_temperature`); on the other route
    only a cell near a source water point that holds the land's heat does. A lake HRRR or RRFS
    resolves goes half way to the soil value when it is small (:func:`small_lakes`).
    A source with an ``SST`` beside its skin gives it to every water cell near it, on both routes
    (:func:`with_sea_record`). ``sfc_met``: the surface file the start program read (``--sfc-met``); the water it gave a
    temperature keeps it (:func:`named_sea`). Without that, the first guess's skin went over it along every coast.
    Water the source resolves otherwise, ice-covered water and land are untouched, and so is an init whose skin was
    not masked by choice (strict numerics, native case 7).
    ``start_time`` (both start routes give it): first, which of the lakes the source says nothing of are ice
    (:func:`small_lake_ice`); one that is open then starts at the freezing point or warmer.
    """
    import numpy as np
    from netCDF4 import Dataset

    record: dict[str, Any] = {"applied": False}
    if not (mask or skin_record.get("applied")):
        record["reason"] = "masked skintemp not applied: water cells keep native case 7's unmasked skin"
        return record
    source, why = read_source_water(met)
    if source is None:
        record["reason"] = f"{why}; water keeps the temperature of the nearest water of the source"
        print(f"woof hex init: {why}, so a lake it does not resolve takes the temperature of the nearest water it has",
              file=sys.stderr)
        return record

    opened = np.zeros(0, dtype=np.int64)
    if start_time is not None:
        record["small_lake_ice"], opened = small_lake_ice(out, source, start_time)
    with NETCDF, Dataset(out, "r+") as ds:
        ds.set_auto_mask(False)
        land = np.asarray(ds["landmask"][:]).reshape(-1)
        n = land.size
        flat = lambda name: np.asarray(ds[name][:]).reshape(-1)[:n]  # noqa: E731
        ice = np.zeros(n, dtype=np.float32)
        for name in ("xice", "seaice"):
            if name in ds.variables:
                ice = np.maximum(ice, flat(name))
        water = np.flatnonzero((land == 0) & (ice <= 0))
        lat = np.degrees(np.asarray(ds["latCell"][:], dtype=np.float64))[water]
        lon = np.degrees(np.asarray(ds["lonCell"][:], dtype=np.float64))[water]
        near = _Stencil(source.landsea.shape, source.projection, lat, lon)
        value = np.full(water.size, np.nan)
        counts: dict[str, int] = {}
        mixed, own = masked_water_temperature(source.landsea, source.skin, near, resampled=source.ruc, only_odd=not mask,
                                              own_sea=source.own_sea)
        value[mixed] = own
        if source.own_sea is not None:
            reached = np.zeros(water.size, dtype=bool)
            for di, dj in near.offsets():
                reached |= near.at(source.own_sea, di, dj)
            counts["cells_on_the_sources_sst"] = int((reached & mixed).sum())
        counts["cells_masked"] = int(mixed.sum())
        if source.ruc:
            label, lake = small_lakes(source, SMALL_LAKE_KM2)
            taken = lake[_nearest_lake(near, label)]
            small = near.inside & np.isfinite(taken)
            value[small] = taken[small]
            counts.update(small_lakes=int(np.isfinite(lake).sum()), cells_in_small_lakes=int(small.sum()))
        soil1, soil2 = source.soil
        if source.ruc or source.soil_names not in INLAND_WATER_SOIL_FIELDS:
            soil1, soil2 = _over_land(soil1), _over_land(soil2)
        unresolved, lake_value = inland_water_temperature(source.landsea, soil1, soil2, source.skin, source.projection,
                                                          lat, lon)
        if start_time is not None:
            lake_value = np.maximum(lake_value, np.float32(INLAND_WATER_FREEZING_K))
        value[unresolved] = lake_value[unresolved]
        thawed = np.isin(water, opened)     # the source's own skin there may be the ice's
        value[thawed] = np.maximum(value[thawed], INLAND_WATER_FREEZING_K)
        named = None if sfc_met is None else named_sea(sfc_met, lat, lon)
        if named is not None:
            value[named] = np.nan
            counts["cells_on_the_surface_file"] = int(named.sum())
        chosen = np.isfinite(value)
        cells = water[chosen]
        value = value[chosen].astype(np.float32)
        before = flat("sst" if "sst" in ds.variables else "skintemp")[cells].astype(np.float64)
        for name in WATER_FIELDS:
            if name not in ds.variables:
                continue
            var = ds[name]
            data = np.asarray(var[:])
            axis = var.dimensions.index("nCells")
            index = [slice(None)] * data.ndim
            index[axis] = cells
            shape = [1] * data.ndim
            shape[axis] = cells.size
            data[tuple(index)] = value.reshape(shape)
            var[:] = data
    record.update(applied=True, soil_fields=list(source.soil_names), water_cells=int(water.size),
                  cells_changed=int(cells.size), cells_without_source_water=int(unresolved.sum()), **counts,
                  rule="no LANDSEA=0 source point in the sixteen-point stencil: mean of the first two soil layers, "
                       "or below 273.15 K the source skin capped at 273.15 K",
                  fields=list(WATER_FIELDS))
    if cells.size:
        change = value.astype(np.float64) - before
        record.update(sst_before_mean_k=round(float(before.mean()), 3), sst_after_mean_k=round(float(value.mean()), 3),
                      change_min_k=round(float(change.min()), 3), change_max_k=round(float(change.max()), 3),
                      before_max_k=round(float(before.max()), 3), after_max_k=round(float(value.max()), 3))
    return record


def _over_land(soil):
    """``soil`` with its missing points (the source's water) at the nearest land point's value."""
    import numpy as np
    from scipy.ndimage import distance_transform_edt

    hole = ~np.isfinite(soil)
    if not hole.any() or hole.all():
        return soil
    nearest = distance_transform_edt(hole, return_distances=False, return_indices=True)
    return soil[tuple(nearest)]
