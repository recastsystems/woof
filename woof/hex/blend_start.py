"""A blended start: a regional source's analysis where it exists, a global source's everywhere else.

    woof hex init-source --source hrrr-gfs --cycle 2023-03-31T12 --out-dir INIT \\
        --grid MESH.grid.nc --static MESH.static.nc --vertical-spec tc55-v1.json

THE BREAKAGE THIS CLOSES.  A zoom globe (WOOF's default hex shape: 96 -> 3 km, 400 km core) needs meteorology on
the whole sphere, and HRRR covers CONUS only, so every zoom globe over CONUS started from GFS.  Starting CONUS
cycles from HRRR (2026-10-29) is measured: a GFS cold start builds a sharp low-level-jet edge and a false
squall line within an hour, while a HRRR start matches HRRR.  The HRRR start door (the ``hrrr`` row) initialises a
limited-area cull only, so before this module no global or zoom mesh could start from HRRR anywhere.

THE METHOD, each step an existing door of this tree, nothing re-implemented:

1. **outside**: the outside row's own ``init-source`` on the whole mesh (its acquire, decode, init, cold-soil remap
   and suite species), unchanged -- this is the init a ``--source gfs`` run gets.
2. **the inside region**: a lat-lon box inside the inside source's native grid (the intermediate door's own
   :func:`woof.hex.hrrr_intermediate.clip_to_source`), fitted to the region the start is for (a limited-area
   mesh's interior, a zoom globe's refined core, ``--blend-core``) when that gives the region more of the inside
   source than the largest box over the whole map does (:func:`inscribed_box`), shrunk so that the cull's seven boundary rings, which
   ``rw_mpas_mesh --cull-parent`` adds OUTSIDE the region, stay inside that box too (hop distance on the parent's
   own ``cellsOnCell``).
3. **the cut**: ``rw_mpas_mesh --cull-parent`` cuts the parent's grid, static and vertical artifact by that box,
   the cull door's method, so the cut's terrain and vertical grid ARE the parent's, cell for cell.
4. **inside**: the intermediate door over the cut (``intermediate --grid``), then the init door on the cut with the
   cut vertical artifact, the way the regional HRRR door starts a limited-area region.
5. **blend**: every floating-point field the two inits share becomes ``outside + w * (inside - outside)`` on the
   parent's cells, edges and vertices.  ``w`` is 0 outside the cut and on its boundary rings, and rises as a
   smoothstep over ``taper_km`` of distance from them, so it is 1 well inside the inside source's domain.  An
   edge takes the mean of its two cells' weights, a vertex the mean of its three.  The atmosphere, the soil and
   the hydrometeors take the same weight, so each column's soil and condensate come from the same source as the
   air above it.  Where the two inits agree (terrain, the vertical grid, every static field) nothing is written.

The row is data (``data/init-sources.v1.json``, the ``blend`` block names the two rows and the taper), so another
regional analysis inside another global one is a row, never a code path (the arbitrary acceptance test).
"""

from __future__ import annotations

import argparse
import errno
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .errors import MpasPortError

BLEND_SCHEMA = "gpuwm-hex.blend-start/v1"
EARTH_RADIUS_KM = 6371.229
#: Boundary rings ``rw_mpas_mesh --cull-parent`` adds outside a region (MPAS-Limited-Area v2.2: bdyMask 1..7).
CULL_RINGS = 7
#: Degrees the cut keeps inside the inscribed box: the intermediate door's 16-point stencil (2 points of 0.025
#: degrees) plus its 30 km margin (0.42 degrees of longitude at 50N), so the door's box over the cut lies inside
#: the inscribed box whole and it never has to trim.  THE BREAKAGE (verification host, 2026-10-29): at a 0.2 degree inset the
#: door's box reached south of HRRR's south-west corner and its trim gave up the west side, which had no ground.
BOX_INSET_DEG = 0.6
MESH_DIMS = {"nCells": "Cell", "nEdges": "Edge", "nVertices": "Vertex"}
FALLBACKS = ("refuse", "outside")


class BlendRefusal(MpasPortError):
    """A blended start cannot be built, and the message says why."""


def _log(message: str) -> None:
    print(f"blend-start: {message}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# the row
# ---------------------------------------------------------------------------
def blend_block(row: Mapping[str, Any]) -> dict[str, Any]:
    """The row's ``blend`` declaration, checked: two row ids and a positive taper."""

    block = dict(row.get("blend") or {})
    unknown = set(block) - {"inside", "outside", "taper_km", "lid_taper_m", "about"}
    if unknown:
        raise BlendRefusal(f"source row {row.get('id')!r}: blend keys {sorted(unknown)} are unknown")
    for key in ("inside", "outside"):
        if not str(block.get(key, "")).strip():
            raise BlendRefusal(f"source row {row.get('id')!r}: blend.{key} must name a source row")
    taper = block.get("taper_km")
    if not isinstance(taper, (int, float)) or not taper > 0:
        raise BlendRefusal(f"source row {row.get('id')!r}: blend.taper_km must be a positive distance in km")
    lid = block.get("lid_taper_m")
    if lid is not None and (not isinstance(lid, list) or len(lid) != 2
                            or not all(isinstance(v, (int, float)) for v in lid) or not 0 < lid[0] < lid[1]):
        raise BlendRefusal(f"source row {row.get('id')!r}: blend.lid_taper_m is [bottom, top] in metres, bottom < top")
    return block


def effective_row(table: Mapping[str, Any], row: Mapping[str, Any]) -> Mapping[str, Any]:
    """The row whose cycles, posting, Vtable and forecast horizon a door checks a start against: a blend's outside
    (global) row, which is posted last and runs longest; any other row itself."""

    if not row.get("blend"):
        return row
    from .init_sources import resolve_source

    return resolve_source(dict(table), blend_block(row)["outside"])


def blend_rows(table: Mapping[str, Any], row: Mapping[str, Any], accepted=()) -> tuple[dict, dict]:
    """The outside (global) and inside (limited-area) rows a blend row names."""

    from .init_sources import resolve_source

    block = blend_block(row)
    outside = resolve_source(dict(table), block["outside"], accepted)
    inside = resolve_source(dict(table), block["inside"], accepted, coverage="limited_area")
    if outside.get("blend") or inside.get("blend"):
        raise BlendRefusal(f"source row {row['id']!r}: a blend names two plain rows, not another blend")
    intermediate = str((inside.get("intermediate") or {}).get("row", "")).strip()
    if not intermediate:
        raise BlendRefusal(f"source row {row['id']!r}: inside row {inside['id']!r} names no intermediate row")
    return outside, inside


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
KM_PER_DEGREE = EARTH_RADIUS_KM * math.pi / 180.0
SIDES = ("south", "north", "west", "east")


class _SourceMap:
    """Where a projected source's native grid is, for lat-lon boxes on a ``spacing_deg`` lattice: its 1-degree
    envelope, whether a box lies inside it (the intermediate door's own test on the box's edge points), and the
    door's trim that pulls a box in until it does."""

    def __init__(self, intermediate_row: str, spacing_deg: float):
        from .hrrr_intermediate import _native_positions, _source_window_limits, source_row
        from .packaged_intermediate import handles as has_packaged_intermediate, source_table_row, coverage_window

        self.name, self.spacing = intermediate_row, float(spacing_deg)
        self.packaged = has_packaged_intermediate(intermediate_row)
        if self.packaged:
            window = coverage_window(source_table_row(intermediate_row))
            if window is None or not hasattr(window, "grid"):
                raise BlendRefusal(f"{intermediate_row} declares no projected coverage window")
            self.window = window
            grid, x0, x1, y0, y1 = window.grid(), 0., window.nx - 1.000001, 0., window.ny - 1.000001
        else:
            self.row = source_row(intermediate_row)
            grid, x0, x1, y0, y1 = _source_window_limits(self.row)
        self.grid, self.limits = grid, (x0, x1, y0, y1)
        self._native_positions = _native_positions
        # Where the native grid is: every 1 degree point of the sphere that maps inside it.
        lat, lon = np.meshgrid(np.arange(-89.0, 90.0, 1.0), np.arange(-180.0, 180.0, 1.0), indexing="ij")
        x, y = _native_positions(grid, lat.ravel(), lon.ravel())
        inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        if not inside.any():
            raise BlendRefusal(f"no 1-degree point of the sphere lies inside {intermediate_row}'s native grid")
        la, lo = lat.ravel()[inside], lon.ravel()[inside]
        self.envelope = {"south": float(la.min()) - 1.0, "north": float(la.max()) + 1.0,
                         "west": float(lo.min()) - 1.0, "east": float(lo.max()) + 1.0}
        if self.envelope["east"] - self.envelope["west"] >= 300.0:
            raise BlendRefusal(f"{intermediate_row}'s native grid straddles the antimeridian; this box rule does not")

    def _edge(self, box: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
        spacing = self.spacing
        la = np.arange(box["south"], box["north"] + spacing / 2, spacing)
        lo = np.arange(box["west"], box["east"] + spacing / 2, spacing)
        lat_edge = np.concatenate([la, la, np.full(lo.size, box["south"]), np.full(lo.size, box["north"])])
        lon_edge = np.concatenate([np.full(la.size, box["west"]), np.full(la.size, box["east"]), lo, lo])
        return lat_edge, lon_edge

    def _excess(self, box: Mapping[str, float]) -> dict[str, float]:
        lat_edge, lon_edge = self._edge(box)
        if self.packaged:
            x, y = self.grid.latlon_to_ij(lat_edge, lon_edge)
            return {"west": float((1-x).max()), "east": float((x-self.window.nx+1e-6).max()),
                    "south": float((1-y).max()), "north": float((y-self.window.ny+1e-6).max())}
        x0, x1, y0, y1 = self.limits
        x, y = self._native_positions(self.grid, lat_edge, lon_edge)
        return {"west": float((x0 - x).max()), "east": float((x - x1).max()),
                "south": float((y0 - y).max()), "north": float((y - y1).max())}

    def holds(self, box: Mapping[str, float]) -> bool:
        """Whether every edge point of ``box`` maps inside the native grid (the trim's own stopping test)."""

        return max(self._excess(box).values()) <= 0.0

    def trim(self, box: Mapping[str, float]) -> dict[str, float]:
        """``box`` pulled in, a lattice step at a time from the side that overshoots most, until it lies inside the
        native grid (a native row: :func:`woof.hex.hrrr_intermediate.clip_to_source`, the door's own trim)."""

        from .hrrr_intermediate import LatLonTarget, clip_to_source

        spacing = self.spacing
        south, north, west, east = (float(box[side]) for side in SIDES)
        target = LatLonTarget(south=south, west=west, dlat=spacing, dlon=spacing,
                              nx=int(round((east - west) / spacing)) + 1,
                              ny=int(round((north - south) / spacing)) + 1)
        if self.packaged:
            # Trim geometrical edges using the row's coverage API. No meteorological arrays enter this calculation.
            box = {"south": south, "north": north, "west": west, "east": east}
            for _ in range(4 * (target.nx + target.ny)):
                excess = self._excess(box)
                side = max(excess, key=excess.get)
                if excess[side] <= 0:
                    break
                box[side] += spacing if side in ("south", "west") else -spacing
                if box["south"] >= box["north"] or box["west"] >= box["east"]:
                    raise BlendRefusal(f"{self.name} has no inscribed box")
            else:
                raise BlendRefusal(f"{self.name}'s inscribed box did not settle")
            target = LatLonTarget(south=box["south"], west=box["west"], dlat=spacing, dlon=spacing,
                                  nx=round((box["east"]-box["west"])/spacing)+1,
                                  ny=round((box["north"]-box["south"])/spacing)+1)
        else:
            target, _ = clip_to_source(target, self.row)
        return {"south": target.south, "north": target.north, "west": target.west, "east": target.east}

    def inside(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Which lat-lon points the trim's test keeps (the same bounds as :meth:`_excess`, point by point)."""

        if self.packaged:
            x, y = self.grid.latlon_to_ij(lat, lon)
            return (x >= 1) & (x <= self.window.nx - 1e-6) & (y >= 1) & (y <= self.window.ny - 1e-6)
        x0, x1, y0, y1 = self.limits
        x, y = self._native_positions(self.grid, lat, lon)
        return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)

    def fitted(self, region: "StartRegion", taper_km: float, inset_deg: float) -> dict[str, float] | None:
        """The box on the envelope's lattice, inside the native grid, that gives ``region`` the most blend weight
        (:func:`region_weight` of the box after its inset).  None when no box reaches the region.

        Each pair of south and north sides fixes the longitudes whose whole meridian between them lies inside the map;
        a run of those is a box that fits, and for that pair the whole run is best (weight never falls as a box
        grows).  Every pair on a quarter-degree lattice is scored, then every lattice pair within a quarter degree of
        the best; the result goes through :meth:`trim`, the door's own test, which leaves a box that fits as it is."""

        spacing, envelope = self.spacing, self.envelope
        nlat = int(round((envelope["north"] - envelope["south"]) / spacing)) + 1
        nlon = int(round((envelope["east"] - envelope["west"]) / spacing)) + 1
        lats = envelope["south"] + spacing * np.arange(nlat, dtype=np.float64)
        lons = envelope["west"] + spacing * np.arange(nlon, dtype=np.float64)
        grid_lat, grid_lon = np.meshgrid(lats, lons, indexing="ij")
        inside = self.inside(grid_lat.ravel(), grid_lon.ravel()).reshape(nlat, nlon)
        outside_below = np.concatenate([np.zeros((1, nlon), dtype=np.int32),
                                        np.cumsum(~inside, axis=0, dtype=np.int32)])
        bounds = region.bounds()
        first = max(0, int(math.floor((bounds["south"] - envelope["south"]) / spacing)))
        last = min(nlat - 1, int(math.ceil((bounds["north"] - envelope["south"]) / spacing)))

        def boxes(pairs) -> np.ndarray:
            found = []
            for low, high in pairs:
                fits = (outside_below[high + 1] - outside_below[low]) == 0
                if not fits.any():
                    continue
                edges = np.flatnonzero(np.diff(np.concatenate([[0], fits.astype(np.int8), [0]])))
                for start, stop in zip(edges[::2], edges[1::2]):
                    if stop - 1 - start >= 2:
                        found.append((lats[low], lats[high], lons[start], lons[stop - 1]))
            return np.asarray(found, dtype=np.float64).reshape(-1, 4)

        def best(candidates: np.ndarray) -> tuple[np.ndarray | None, float]:
            if not len(candidates):
                return None, -1.0
            scores = region_weight(candidates + np.array([inset_deg, -inset_deg, inset_deg, -inset_deg]),
                                   region, taper_km)
            pick = int(np.argmax(scores))
            return candidates[pick], float(scores[pick])

        stride = max(1, int(round(0.25 / spacing)))
        coarse = [(low, high) for low in range(0, last + 1, stride) for high in range(max(low + 2, first), nlat, stride)]
        box, _ = best(boxes(coarse))
        if box is None:
            return None
        low = int(round((box[0] - envelope["south"]) / spacing))
        high = int(round((box[1] - envelope["south"]) / spacing))
        fine = [(a, b) for a in range(max(0, low - stride), min(nlat, low + stride + 1))
                for b in range(max(0, high - stride), min(nlat, high + stride + 1)) if b >= a + 2]
        box, _ = best(np.concatenate([boxes(fine), box[None, :]]))
        # No farther than a taper (and the inset) beyond the region on any side: past that a box adds no weight to
        # the region, and on a zoom globe its sides would run through coarse cells, whose rings pull the cut in
        # (plan_cut moves a whole side in to its worst cell).
        cos = math.cos(math.radians(min(89.0, max(abs(bounds["south"]), abs(bounds["north"])))))
        reach_lat = float(taper_km) / KM_PER_DEGREE + inset_deg
        reach_lon = float(taper_km) / (KM_PER_DEGREE * cos) + inset_deg

        def snap(value: float, origin: float, up: bool) -> float:
            steps = (value - origin) / spacing
            return origin + spacing * (math.ceil(steps - 1e-9) if up else math.floor(steps + 1e-9))

        box = (max(box[0], snap(bounds["south"] - reach_lat, envelope["south"], False)),
               min(box[1], snap(bounds["north"] + reach_lat, envelope["south"], True)),
               max(box[2], snap(bounds["west"] - reach_lon, envelope["west"], False)),
               min(box[3], snap(bounds["east"] + reach_lon, envelope["west"], True)))
        try:
            return self.trim({side: round(float(value), 9) for side, value in zip(SIDES, box)})
        except Exception:  # noqa: BLE001 -- the door's trim found no box: the whole-map box stands
            return None


@dataclass(frozen=True)
class StartRegion:
    """The part of the parent mesh a blended start is for, as points the box is scored on: their area weights and
    each one's distance in km to the mesh's own lateral-boundary rings (inf on a globe), which bounds its blend weight
    whatever the box.  ``cells`` are the parent's cells in the region (None for a ``--blend-core`` cap)."""

    kind: str
    lat: np.ndarray
    lon: np.ndarray
    area: np.ndarray
    reach_km: np.ndarray
    cells: np.ndarray | None = None

    def bounds(self) -> dict[str, float]:
        lon = (self.lon + 180.0) % 360.0 - 180.0
        return {"south": float(self.lat.min()), "north": float(self.lat.max()),
                "west": float(lon.min()), "east": float(lon.max())}

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, "points": int(self.lat.size),
                "cells": None if self.cells is None else int(self.cells.size),
                "bounds_deg": {key: round(value, 4) for key, value in self.bounds().items()}}


#: Points a region is scored on: a stride through its cells, or a lattice over a cap.
REGION_POINTS = 4000


def region_weight(boxes: np.ndarray, region: StartRegion, taper_km: float) -> np.ndarray:
    """For each box (rows of south, north, west, east), the area-weighted mean over ``region`` of the blend weight a
    cut by that box gives: the smoothstep of the distance in from the box's nearest side (east-west at the point's own
    latitude), bounded by the point's distance to the mesh's rings, over ``taper_km``."""

    boxes = np.atleast_2d(np.asarray(boxes, dtype=np.float64))
    lat, area = region.lat[None, :], region.area / region.area.sum()
    lon = ((region.lon + 180.0) % 360.0 - 180.0)[None, :]
    cos = np.cos(np.radians(lat))
    scores = np.empty(len(boxes), dtype=np.float64)
    chunk = max(1, 4_000_000 // max(1, lat.size))
    for start in range(0, len(boxes), chunk):
        part = boxes[start:start + chunk]
        south, north, west, east = (part[:, k:k + 1] for k in range(4))
        inward = np.minimum(np.minimum(lat - south, north - lat),
                            np.minimum(lon - west, east - lon) * cos) * KM_PER_DEGREE
        inward = np.minimum(np.maximum(inward, 0.0), region.reach_km[None, :])
        scores[start:start + chunk] = smoothstep(inward / float(taper_km)) @ area
    return scores


def inscribed_box(intermediate_row: str, *, spacing_deg: float = 0.05, inset_deg: float = BOX_INSET_DEG,
                  region: StartRegion | None = None, taper_km: float | None = None) -> dict[str, float]:
    """The lat-lon box (by the intermediate door's own trim) inside a projected source's native grid that a blended
    start cuts by, pulled in by ``inset_deg`` on every side.  Longitudes are degrees east in -180..180.

    With no ``region``: the largest box over the whole map (trimmed in from its 1-degree envelope).  With a
    ``region`` (:func:`start_region`: a limited-area mesh's interior, a zoom globe's refined core, a ``--blend-core``
    cap) and the blend's ``taper_km``: the box fitted to the region (:meth:`_SourceMap.fitted`) when it gives the
    region more blend weight than the whole-map box does, else the whole-map box.

    THE BREAKAGE THIS CLOSES (0.7.6): a Lambert source's map is not a lat-lon box, so the one box inscribed in the
    whole map has its sides where the map's corners pin them.  For RRFS and HRRR that box is 25.0-49.65 N,
    123.1-71.9 W: its west side runs through Puget Sound and the Willamette valley, 7 degrees inside the map's
    north-west edge (134 W at 47.8 N), so a start over Washington and Oregon was cut with the coast, the Olympics
    and the Cascades' west slope outside the cut and the rest inside the taper, and the blend gave it next to no
    RRFS.  The fitted box reaches the map's own edge there.  Where the whole-map box already gives the region as
    much weight (the middle of CONUS) it is kept, so those starts are unchanged."""

    source = _SourceMap(intermediate_row, spacing_deg)
    box = source.trim(source.envelope)

    def inset(value: Mapping[str, float]) -> dict[str, float]:
        return {"south": value["south"] + inset_deg, "north": value["north"] - inset_deg,
                "west": value["west"] + inset_deg, "east": value["east"] - inset_deg}

    if region is not None:
        if not (isinstance(taper_km, (int, float)) and taper_km > 0):
            raise BlendRefusal("a box fitted to a region needs the blend's taper_km")
        whole_weight = float(region_weight(np.array([[inset(box)[side] for side in SIDES]]), region, taper_km)[0])
        fitted = source.fitted(region, float(taper_km), inset_deg)
        fitted_weight = -1.0
        if fitted is not None:
            fitted_weight = float(region_weight(np.array([[inset(fitted)[side] for side in SIDES]]), region,
                                                taper_km)[0])
            # Taken only when it gives the region more weight by more than 0.1 %, so a tie keeps the whole-map box.
            if fitted_weight > whole_weight + 1e-3:
                box = fitted
        _log(f"{intermediate_row} box for the {region.kind} {region.bounds()}: blend weight over it "
             f"{whole_weight:.3f} with the whole map's box, {max(fitted_weight, 0.0):.3f} with the box fitted to it; "
             f"taking the {'fitted' if box is fitted else 'whole map'}'s")
    box = inset(box)
    if not (box["north"] > box["south"] and box["east"] > box["west"]):
        raise BlendRefusal(f"{intermediate_row}'s inscribed box {box} is empty after its {inset_deg} degree inset")
    return {key: round(float(value), 6) for key, value in box.items()}


def choose_cut(grid: Path, intermediate_row: str, region: StartRegion | None, taper_km: float
               ) -> tuple[dict[str, float], dict[str, Any], dict[str, Any] | None]:
    """The box a blended start cuts by and its cut plan (:func:`plan_cut`), with what was weighed.

    The box fitted to the region (:func:`inscribed_box`) is planned beside the whole-map box, and each plan's region
    (the cut, its rings pulled in on the mesh) is scored by :func:`region_weight`; the fitted box is taken only when
    its cut gives the region more weight by more than 0.1 %.  No region, or a fitted box that is the whole-map box:
    the whole-map box's plan, the cut every start had before."""

    whole = inscribed_box(intermediate_row)
    if region is None:
        return whole, plan_cut(grid, whole), None
    fitted = inscribed_box(intermediate_row, region=region, taper_km=taper_km)
    if fitted == whole:
        return whole, plan_cut(grid, whole), {"box": "whole map"}
    plans = {"whole map": (whole, plan_cut(grid, whole)), "fitted": (fitted, plan_cut(grid, fitted))}
    scores = {name: float(region_weight(np.array([[plan["region_box"][side] for side in SIDES]]), region,
                                        taper_km)[0]) for name, (_, plan) in plans.items()}
    name = "fitted" if scores["fitted"] > scores["whole map"] + 1e-3 else "whole map"
    _log(f"{intermediate_row} cut for the {region.kind}: blend weight over it {scores['whole map']:.3f} with the whole "
         f"map's box, {scores['fitted']:.3f} with the box fitted to it, on this mesh's cuts; taking the {name} box")
    box, plan = plans[name]
    return box, plan, {"box": name, "region_weight_by_box": scores,
                       "boxes": {key: value[0] for key, value in plans.items()}}


def cap_region(centre: Sequence[float], radius_km: float, kind: str = "blend core") -> StartRegion:
    """A spherical cap as a region: a lattice of about :data:`REGION_POINTS` points inside it, weighted by area."""

    lat0, lon0 = math.radians(float(centre[0])), math.radians(float(centre[1]))
    delta = float(radius_km) / EARTH_RADIUS_KM
    step = math.degrees(delta) * 2.0 / math.sqrt(REGION_POINTS * 4.0 / math.pi)
    rows = np.arange(-math.degrees(delta), math.degrees(delta) + step / 2, step)
    north, east = np.meshgrid(rows, rows, indexing="ij")
    # Points on the tangent plane, put on the sphere along their great circles from the centre.
    distance = np.radians(np.hypot(north, east)).ravel()
    azimuth = np.arctan2(east, north).ravel()
    keep = distance <= delta
    distance, azimuth = distance[keep], azimuth[keep]
    lat = np.arcsin(np.sin(lat0) * np.cos(distance) + np.cos(lat0) * np.sin(distance) * np.cos(azimuth))
    lon = lon0 + np.arctan2(np.sin(azimuth) * np.sin(distance) * np.cos(lat0),
                            np.cos(distance) - np.sin(lat0) * np.sin(lat))
    lat, lon = np.degrees(lat), (np.degrees(lon) + 180.0) % 360.0 - 180.0
    return StartRegion(kind=kind, lat=lat, lon=lon, area=np.ones_like(lat), reach_km=np.full(lat.size, np.inf))


#: A cell belongs to a variable mesh's refined core when its area is within this factor of the finest cell's
#: (spacing within a factor of two); a mesh whose coarsest cell is within it is uniform and has no core.
CORE_AREA_FACTOR = 4.0


def start_region(grid: Path, core: tuple[Sequence[float], float] | None = None) -> StartRegion | None:
    """The part of the parent mesh a blended start is for: a ``--blend-core`` cap when one is given, else a
    limited-area mesh's interior (its cells off the boundary rings), else a variable globe's refined core (cells
    within :data:`CORE_AREA_FACTOR` of the finest cell's area).  None for a uniform globe: its start is for the whole
    source map, the box it always had."""

    if core:
        return cap_region(core[0], core[1])
    from netCDF4 import Dataset

    with Dataset(str(grid)) as dataset:
        dataset.set_auto_maskandscale(False)
        variables = dataset.variables
        lat = np.degrees(np.asarray(variables["latCell"][:], dtype=np.float64))
        lon = np.degrees(np.asarray(variables["lonCell"][:], dtype=np.float64))
        area = (np.asarray(variables["areaCell"][:], dtype=np.float64) if "areaCell" in variables
                else np.ones_like(lat))
        rings = _parent_rings(dataset, lat.size)
    if rings.any():
        kind, cells = "limited-area interior", np.flatnonzero(~rings)
    elif float(area.max()) > CORE_AREA_FACTOR * float(area.min()):
        kind, cells = "refined core", np.flatnonzero(area <= CORE_AREA_FACTOR * float(area.min()))
    else:
        return None
    if cells.size == 0:
        return None
    sample = cells[np.unique(np.linspace(0, cells.size - 1, min(cells.size, REGION_POINTS)).astype(np.int64))]
    reach = np.full(sample.size, np.inf)
    if rings.any():
        from scipy.spatial import cKDTree

        def unit(index):
            la, lo = np.radians(lat[index]), np.radians(lon[index])
            return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1)

        chord, _ = cKDTree(unit(np.flatnonzero(rings))).query(unit(sample))
        reach = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
    return StartRegion(kind=kind, lat=lat[sample], lon=lon[sample], area=area[sample], reach_km=reach, cells=cells)


def region_share(grid: Path, weights: np.ndarray, region: StartRegion) -> dict[str, Any]:
    """The blend weight the start gave its region, over the region's cells: area-weighted mean, smallest, and the
    share of the region's area at full weight.  This is the inside source's share of the region the door reports."""

    if region.cells is None:
        return {"kind": region.kind}
    from netCDF4 import Dataset

    with Dataset(str(grid)) as dataset:
        dataset.set_auto_maskandscale(False)
        area = (np.asarray(dataset.variables["areaCell"][:], dtype=np.float64)[region.cells]
                if "areaCell" in dataset.variables else np.ones(region.cells.size))
    w = np.asarray(weights, dtype=np.float64)[region.cells]
    return {"kind": region.kind, "cells": int(region.cells.size),
            "mean_weight": float(np.sum(w * area) / np.sum(area)), "min_weight": float(w.min()),
            "full_weight_area_fraction": float(np.sum(area[w >= 1.0]) / np.sum(area)),
            "zero_weight_area_fraction": float(np.sum(area[w <= 0.0]) / np.sum(area))}


def _in_box(lat: np.ndarray, lon: np.ndarray, box: Mapping[str, float]) -> np.ndarray:
    lon = (np.asarray(lon) + 180.0) % 360.0 - 180.0
    return (lat >= box["south"]) & (lat <= box["north"]) & (lon >= box["west"]) & (lon <= box["east"])


def cap_inside_box(centre: Sequence[float], radius_km: float, box: Mapping[str, float]) -> bool:
    """Whether a spherical cap lies inside a lat-lon box (its rim sampled every 2 degrees of azimuth)."""

    lat0, lon0 = math.radians(float(centre[0])), math.radians(float(centre[1]))
    delta = float(radius_km) / EARTH_RADIUS_KM
    azimuth = np.radians(np.arange(0.0, 360.0, 2.0))
    lat = np.arcsin(np.sin(lat0) * np.cos(delta) + np.cos(lat0) * np.sin(delta) * np.cos(azimuth))
    lon = lon0 + np.arctan2(np.sin(azimuth) * np.sin(delta) * np.cos(lat0),
                            np.cos(delta) - np.sin(lat0) * np.sin(lat))
    rim = _in_box(np.degrees(lat), np.degrees(lon), box)
    return bool(rim.all() and _in_box(np.array([float(centre[0])]), np.array([float(centre[1])]), box).all())


def hop_distance(seed: np.ndarray, neighbours: np.ndarray, counts: np.ndarray, limit: int) -> np.ndarray:
    """Fewest ``cellsOnCell`` steps from each cell to a seed cell (0 on seeds), capped at ``limit``.

    ``neighbours`` is zero-based (n, maxEdges); slots past ``counts`` and negative entries are unused."""

    seed = np.asarray(seed, dtype=bool)
    used = np.arange(neighbours.shape[1])[None, :] < np.asarray(counts)[:, None]
    graph = np.where(used & (neighbours >= 0) & (neighbours < seed.size), neighbours, -1)
    distance = np.full(seed.size, limit, dtype=np.int32)
    distance[seed] = 0
    frontier = np.flatnonzero(seed)
    for step in range(1, limit):
        if frontier.size == 0:
            break
        reached = graph[frontier].ravel()
        reached = np.unique(reached[reached >= 0])
        reached = reached[distance[reached] == limit]
        distance[reached] = step
        frontier = reached
    return distance


def cut_box(lat: np.ndarray, lon: np.ndarray, hops: np.ndarray, box: Mapping[str, float],
            need: int) -> dict[str, float]:
    """``box`` with each side moved in until every cell inside it is at least ``need`` hops from the cells
    outside the original box (each offending cell is given to its nearest side)."""

    lon = (np.asarray(lon) + 180.0) % 360.0 - 180.0
    out = dict(box)
    for _ in range(64):
        bad = _in_box(lat, lon, out) & (hops < need)
        if not bad.any():
            return {key: round(float(value), 6) for key, value in out.items()}
        bl, bo = lat[bad], lon[bad]
        cos = np.cos(np.radians(bl))
        gaps = np.stack([bl - out["south"], out["north"] - bl, (bo - out["west"]) * cos,
                         (out["east"] - bo) * cos])
        side = np.argmin(gaps, axis=0)
        eps = 1e-4
        if (side == 0).any():
            out["south"] = float(bl[side == 0].max()) + eps
        if (side == 1).any():
            out["north"] = float(bl[side == 1].min()) - eps
        if (side == 2).any():
            out["west"] = float(bo[side == 2].max()) + eps
        if (side == 3).any():
            out["east"] = float(bo[side == 3].min()) - eps
        if not (out["north"] > out["south"] and out["east"] > out["west"]):
            raise BlendRefusal(f"the box {dict(box)} leaves no cell {need} rings from its edge on this mesh")
    raise BlendRefusal(f"the cut box did not settle inside {dict(box)}")


def _mesh(path: Path) -> dict[str, np.ndarray]:
    from netCDF4 import Dataset

    with Dataset(str(path)) as dataset:
        dataset.set_auto_maskandscale(False)
        variables = dataset.variables
        mesh = {
            "lat": np.degrees(np.asarray(variables["latCell"][:], dtype=np.float64)),
            "lon": np.degrees(np.asarray(variables["lonCell"][:], dtype=np.float64)),
            "cellsOnCell": np.asarray(variables["cellsOnCell"][:], dtype=np.int64) - 1,
            "nEdgesOnCell": np.asarray(variables["nEdgesOnCell"][:], dtype=np.int64),
        }
        mesh["parent_rings"] = _parent_rings(dataset, mesh["lat"].size)
        return mesh


def _parent_rings(dataset, cells: int) -> np.ndarray:
    """The parent mesh's own lateral-boundary rings (``bdyMaskCell`` > 0): none on a global mesh.

    THE BREAKAGE THIS PREVENTS: on a limited-area parent (NOAA's conus3km, whose rings HRRR's grid misses) the
    rings are driven by the outside source's boundary files from the first step.  An inside value left in a ring,
    or a cut whose own rings run off the parent's edge, would put a seam on the lateral boundary at t=0."""

    if "bdyMaskCell" not in dataset.variables:
        return np.zeros(cells, dtype=bool)
    return np.asarray(dataset.variables["bdyMaskCell"][:], dtype=np.int64).reshape(-1)[:cells] > 0


def plan_cut(grid: Path, box: Mapping[str, float], *, guard_rings: int = 1) -> dict[str, Any]:
    """The lat-lon box the cut is made by, so the cut AND its seven rings lie inside ``box`` (and, on a
    limited-area parent, inside the parent's own interior: its boundary rings count as outside the box)."""

    mesh = _mesh(grid)
    source_box = dict(box)
    if mesh["parent_rings"].any():
        # cut_box moves each side toward the cells nearest it, so it needs a box no larger than the mesh:
        # clamp the source's box to the parent's interior cells first (a no-op where the mesh is the larger).
        inner = _in_box(mesh["lat"], mesh["lon"], box) & ~mesh["parent_rings"]
        if not inner.any():
            raise BlendRefusal(f"no interior cell of {grid} lies in the inside source's box {source_box}")
        la, lo = mesh["lat"][inner], (mesh["lon"][inner] + 180.0) % 360.0 - 180.0
        box = {"south": max(box["south"], float(la.min())), "north": min(box["north"], float(la.max())),
               "west": max(box["west"], float(lo.min())), "east": min(box["east"], float(lo.max()))}
    outside = ~_in_box(mesh["lat"], mesh["lon"], box) | mesh["parent_rings"]
    need = CULL_RINGS + guard_rings
    hops = hop_distance(outside, mesh["cellsOnCell"], mesh["nEdgesOnCell"], need + 1)
    region = cut_box(mesh["lat"], mesh["lon"], hops, box, need)
    cells = int(_in_box(mesh["lat"], mesh["lon"], region).sum())
    if cells == 0:
        raise BlendRefusal(f"no cell of {grid} lies in the inside source's box {dict(box)}")
    return {"region": {"kind": "lat_lon_box", "lat_deg": [region["south"], region["north"]],
                       "lon_deg": [region["west"], region["east"]]},
            "box": source_box, "region_box": region, "region_cells": cells, "parent_cells": int(outside.size),
            "parent_ring_cells": int(mesh["parent_rings"].sum())}


def decoder_box_fits(grid: Path, intermediate_row: str) -> bool:
    """Check the actual cut plus the decoder's margin, before static cuts or weather decoding.

    A geometric region and its marked seven rings can extend farther than the graph estimate on
    coarse cells. The native HRRR road clips its box; the packaged road correctly refuses it.
    """
    from .packaged_intermediate import handles, coverage_window, source_table_row
    if not handles(intermediate_row):
        return True  # The existing native source road trims its own decoder window.
    from .hrrr_intermediate import target_from_mesh
    target, _ = target_from_mesh(grid, None)
    window = coverage_window(source_table_row(intermediate_row))
    if window is None:
        return True
    la = target.south + np.arange(target.ny) * target.dlat
    lo = target.west + np.arange(target.nx) * target.dlon
    lat = np.concatenate([la, la, np.full(lo.size, la[0]), np.full(lo.size, la[-1])])
    lon = np.concatenate([np.full(la.size, lo[0]), np.full(la.size, lo[-1]), lo, lo])
    x, y = window.grid().latlon_to_ij(lat, lon)
    return bool(((x >= 1) & (x < window.nx) & (y >= 1) & (y < window.ny)).all())


# ---------------------------------------------------------------------------
# the blend
# ---------------------------------------------------------------------------
def _coordinates(dataset, kind: str) -> np.ndarray:
    return np.ascontiguousarray(np.stack(
        [np.asarray(dataset.variables[f"{axis}{kind}"][:], dtype=np.float64) for axis in "xyz"], axis=1))


def _coordinate_keys(words: np.ndarray) -> np.ndarray:
    """One 64-bit key a row of three float64 coordinate words, mixed from all 192 bits (a hash: equal rows give
    equal keys; rows with equal keys are compared word for word by the caller)."""

    w = words.view(np.uint64).reshape(-1, 3)
    key = w[:, 0] * np.uint64(0x9E3779B97F4A7C15)
    key ^= w[:, 1] * np.uint64(0xC2B2AE3D27D4EB4F)
    key += w[:, 2] * np.uint64(0x165667B19E3779F9)
    key ^= key >> np.uint64(31)
    return key


def _element_index(small: np.ndarray, large: np.ndarray, kind: str) -> np.ndarray:
    """Where each element of a cut sits in its parent: the element with the same three coordinates (a cut copies
    coordinates byte for byte).  Where the parent holds the same coordinates twice, the later element is taken.

    THE COST THIS REMOVES (North America 3 km start, 13.4 M cells, 40.3 M edges, 26.9 M vertices, 30 Nov 2026):
    the match was a Python dict of every parent row's 24 bytes, built and probed one row at a time on one thread
    (80 million rows, several GB of dict).  The rows are now keyed by a 64-bit mix of their three words, the parent's
    keys sorted (stable, so equal keys stay in element order), every cut row looked up by binary search and then
    compared word for word; a row whose key run does not end on an exact match (a key collision, or a repeated
    coordinate) is resolved by scanning its run.  The result is the dict's: the last parent element with the same
    24 bytes, or -1."""

    small = np.ascontiguousarray(small, dtype=np.float64).reshape(-1, 3)
    large = np.ascontiguousarray(large, dtype=np.float64).reshape(-1, 3)
    found = np.full(len(small), -1, dtype=np.int64)
    if len(small) and len(large):
        large_keys = _coordinate_keys(large)
        order = np.argsort(large_keys, kind="stable")
        sorted_keys = large_keys[order]
        small_keys = _coordinate_keys(small)
        last = np.searchsorted(sorted_keys, small_keys, side="right") - 1
        clipped = np.clip(last, 0, len(sorted_keys) - 1)
        candidate = order[clipped]
        small_words, large_words = small.view(np.uint64), large.view(np.uint64)
        exact = (last >= 0) & (sorted_keys[clipped] == small_keys) & \
            np.all(large_words[candidate] == small_words, axis=1)
        found[exact] = candidate[exact]
        for row in np.flatnonzero(~exact & (last >= 0) & (sorted_keys[clipped] == small_keys)):
            first = int(np.searchsorted(sorted_keys, small_keys[row], side="left"))
            for position in range(int(last[row]), first - 1, -1):
                if np.array_equal(large_words[order[position]], small_words[row]):
                    # A stable sort keeps a key's elements in element order: the first match from the run's end
                    # is the latest element, the one the dict kept.
                    found[row] = int(order[position])
                    break
    if np.any(found < 0):
        raise BlendRefusal(f"{int(np.sum(found < 0))} {kind.lower()}s of the inside init are not in the outside "
                           "init's mesh; the inside init is not a cut of this mesh")
    return found


def smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def cell_weights(parent_xyz: np.ndarray, interior: np.ndarray, taper_km: float) -> np.ndarray:
    """0 off the interior, else the smoothstep of the distance to the nearest non-interior cell over ``taper_km``."""

    from scipy.spatial import cKDTree

    weight = np.zeros(interior.size, dtype=np.float64)
    if not interior.any():
        return weight
    unit = parent_xyz / np.linalg.norm(parent_xyz, axis=1)[:, None]
    if interior.all():
        weight[:] = 1.0
        return weight
    # Only distances under the taper change a weight: a cell farther than ``taper_km`` from every non-interior cell
    # weighs 1 either way, so the search stops there (it returns inf, which weighs 1).  THE COST THIS REMOVES (North
    # America 3 km blend, 11.8 M non-interior cells): every interior cell's search ran to its true nearest outside
    # cell, hundreds of kilometres away at the cut's centre.  The bound is a little wide of the taper's chord, so every
    # distance under the taper is found exactly as before.
    half_angle = float(taper_km) / (2.0 * EARTH_RADIUS_KM)
    bound = 2.0 * math.sin(half_angle) * (1.0 + 1e-6) + 1e-12 if half_angle < math.pi / 2 else np.inf
    chord, _ = cKDTree(unit[~interior]).query(unit[interior], distance_upper_bound=bound,
                                              workers=max(1, int(os.environ.get("RAYON_NUM_THREADS", "8"))))
    distance = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
    weight[interior] = smoothstep(distance / float(taper_km))
    return weight


def _grid_geometry(path: Path) -> dict[str, np.ndarray]:
    from netCDF4 import Dataset

    from . import classic_netcdf

    names = [f"{axis}{kind}" for kind in MESH_DIMS.values() for axis in "xyz"]
    optional = ("cellsOnEdge", "cellsOnVertex", "bdyMaskCell")
    table = classic_netcdf.extents(path)
    if table is not None:
        extents, records = table
        present = names + [name for name in optional if name in extents]
        if all(name in extents and classic_netcdf.readable(extents[name], records, extents[name].attributes)
               for name in present):
            # The same words netCDF4 returns (classic_netcdf), read on threads; netCDF-C is never entered here, so
            # this may run beside another thread's netCDF4 use.
            words = classic_netcdf.read_variables(path, present, extents, workers=_blend_workers(None))
            geometry = {kind: np.ascontiguousarray(np.stack(
                [np.asarray(words[f"{axis}{kind}"], dtype=np.float64) for axis in "xyz"], axis=1))
                for kind in MESH_DIMS.values()}
            for name in optional:
                if name in words:
                    geometry[name] = np.asarray(words[name], dtype=np.int64)
            return geometry
    with Dataset(str(path)) as dataset:
        dataset.set_auto_maskandscale(False)
        geometry = {kind: _coordinates(dataset, kind) for kind in MESH_DIMS.values()}
        for name in ("cellsOnEdge", "cellsOnVertex", "bdyMaskCell"):
            if name in dataset.variables:
                geometry[name] = np.asarray(dataset.variables[name][:], dtype=np.int64)
    return geometry


def lid_factor(z: np.ndarray, lid_m: Sequence[float] | None) -> np.ndarray:
    """1 below ``lid_m[0]``, 0 above ``lid_m[1]``, a smoothstep between (metres above sea level)."""

    if lid_m is None:
        return np.ones_like(z, dtype=np.float64)
    bottom, top = float(lid_m[0]), float(lid_m[1])
    return 1.0 - smoothstep((np.asarray(z, dtype=np.float64) - bottom) / (top - bottom))


#: Words a blend block holds per variable (one float64 temporary is 8 MiB; a block keeps about eight).
BLEND_BLOCK_WORDS = 1 << 20
#: Bytes one copy task moves (``copy_file_range``; a reflink where the file system has one).
COPY_PIECE_BYTES = 1 << 30


def _blend_workers(workers: int | None) -> int:
    if workers:
        return max(1, int(workers))
    for name in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS"):
        text = os.environ.get(name, "")
        if text.isdigit() and int(text) > 0:
            return int(text)
    return max(1, os.cpu_count() or 1)


def _copy_file(source: Path, target: Path, workers: int) -> None:
    """``shutil.copyfile(source, target)`` in 1 GiB pieces on ``workers`` threads (``os.copy_file_range``: the kernel
    copies, no user buffer; a reflink on a file system that has them).  The target holds the source's bytes; a
    platform or file system without the call gets ``shutil.copyfile``."""

    size = os.path.getsize(source)
    if not hasattr(os, "copy_file_range") or size < 2 * COPY_PIECE_BYTES or workers < 2:
        shutil.copyfile(source, target)
        return
    try:
        with open(source, "rb") as reader, open(target, "wb") as writer:
            os.ftruncate(writer.fileno(), size)

            def piece(start: int) -> None:
                end, at = min(size, start + COPY_PIECE_BYTES), start
                while at < end:
                    moved = os.copy_file_range(reader.fileno(), writer.fileno(), end - at, at, at)
                    if moved <= 0:
                        raise OSError(f"copy_file_range moved no bytes at {at} of {source}")
                    at += moved

            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="blend-copy-piece") as pool:
                for future in [pool.submit(piece, start) for start in range(0, size, COPY_PIECE_BYTES)]:
                    future.result()
    except OSError as error:
        if getattr(error, "errno", None) not in (errno.EXDEV, errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
            raise
        shutil.copyfile(source, target)


def _classic_pair(outside: Path, inside: Path):
    """Both inits' variable extents when both are classic netCDF and every float variable they share is one the
    classic reader returns netCDF4's words for; else None (the netCDF4 route)."""

    from . import classic_netcdf

    tables = classic_netcdf.extents(outside), classic_netcdf.extents(inside)
    if tables[0] is None or tables[1] is None:
        return None
    (out_table, out_records), (in_table, in_records) = tables
    for name, extent in in_table.items():
        other = out_table.get(name)
        if other is None or extent.dtype not in (">f4", ">f8") or not extent.shape:
            # A scalar (nominalMinDc, cf1..cf3) has no mesh dimension and is never blended.
            continue
        if not (classic_netcdf.readable(extent, in_records, extent.attributes)
                and classic_netcdf.readable(other, out_records, other.attributes)):
            return None
    return out_table, out_records, in_table, in_records


class _BlendField:
    """One variable the classic route blends: where its cut's elements sit in the parent, their weights, and the
    two files' words mapped read-only."""

    def __init__(self, name, kind, outside, inside, out_extent, in_extent, axis, where, weight, factor, level_axis):
        self.name, self.kind, self.axis, self.where, self.weight = name, kind, axis, where, weight
        self.factor, self.level_axis = factor, level_axis
        self.out_extent = out_extent
        self.stored = np.dtype(out_extent.dtype)
        self.native = self.stored.newbyteorder("=")
        self.base_words = np.memmap(outside, dtype=self.stored, mode="r", offset=out_extent.begin,
                                    shape=out_extent.shape)
        self.in_words = np.memmap(inside, dtype=np.dtype(in_extent.dtype), mode="r", offset=in_extent.begin,
                                  shape=in_extent.shape)
        self.ndim = len(out_extent.shape)
        row = int(np.prod(out_extent.shape, dtype=np.int64)) // max(1, out_extent.shape[axis])
        self.step = max(1, BLEND_BLOCK_WORDS // max(1, row))
        self.blocks = [(lo, min(len(where), lo + self.step)) for lo in range(0, len(where), self.step)]

    def _select(self, index) -> tuple:
        return tuple(index if d == self.axis else slice(None) for d in range(self.ndim))

    def _values(self, lo: int, hi: int):
        """The netCDF4 route's base, incoming, difference and full weight, for the cut's elements lo..hi."""

        base = np.take(self.base_words, self.where[lo:hi], axis=self.axis).astype(np.float64)
        incoming = np.asarray(self.in_words[self._select(slice(lo, hi))], dtype=np.float64)
        difference = incoming - base
        shape = [1] * self.ndim
        shape[self.axis] = hi - lo
        full_weight = self.weight[lo:hi].reshape(shape)
        if self.factor is not None:
            factor = self.factor[lo:hi]
            factor_shape = [1] * self.ndim
            factor_shape[self.axis], factor_shape[self.level_axis] = factor.shape
            if self.level_axis < self.axis:
                factor = factor.T
                factor_shape[self.level_axis], factor_shape[self.axis] = factor.shape
            full_weight = full_weight * factor.reshape(factor_shape)
        return base, incoming, difference, full_weight

    def survey(self, lo: int, hi: int) -> tuple[bool, bool, bool, bool, float]:
        base, incoming, difference, full_weight = self._values(lo, hi)
        active = self._select(self.weight[lo:hi] > 0.0)
        changed = bool(np.any(difference[active]))
        finite = bool(np.isfinite(incoming[active]).all())
        whole_base = bool(np.array_equal(base, np.round(base)))
        whole_incoming = bool(np.array_equal(incoming, np.round(incoming)))
        change = float(np.max(np.abs(difference) * (full_weight > 0)))
        return changed, finite, whole_base, whole_incoming, change

    def write(self, target: np.memmap, lo: int, hi: int, switched: bool) -> None:
        base, incoming, difference, full_weight = self._values(lo, hi)
        if switched:
            blended = np.where(full_weight >= 0.5, incoming, base)
        else:
            blended = base + full_weight * difference
        target[self._select(self.where[lo:hi])] = blended.astype(self.native)


def _blend_classic(outside: Path, inside: Path, partial: Path, classic, copying, *, index, cell_w, cells_on_edge,
                   cells_on_vertex, lid_m, parent_geometry, cut_geometry, workers: int, changed, unchanged,
                   only_inside, categorical, step=lambda name: None) -> dict[str, np.ndarray]:
    """The netCDF4 route's checks, weights and per-variable decisions, with the reads and writes at the cut's
    elements only, on ``workers`` threads (see :func:`blend_inits`).  Returns the cell, edge and vertex weights."""

    from netCDF4 import Dataset

    out_table, out_records, in_table, in_records = classic
    fields: list[_BlendField] = []
    with Dataset(str(outside)) as parent, Dataset(str(inside)) as cut:
        parent.set_auto_maskandscale(False)
        cut.set_auto_maskandscale(False)
        for dimension, kind in MESH_DIMS.items():
            if (len(parent.dimensions[dimension]) != len(parent_geometry[kind])
                    or len(cut.dimensions[dimension]) != len(cut_geometry[kind])):
                raise BlendRefusal(f"{dimension} of the inits differs from their grids'; they are not one mesh")
        for name in ("nVertLevels", "nVertLevelsP1"):
            if name in parent.dimensions and (name not in cut.dimensions or
                    len(parent.dimensions[name]) != len(cut.dimensions[name])):
                raise BlendRefusal(f"{name} differs between the whole init and cut init")
        if "zgrid" not in parent.variables or "zgrid" not in cut.variables:
            raise BlendRefusal("both inits must carry zgrid to prove they share the vertical grid")
        zgrid_words = np.memmap(outside, dtype=np.dtype(out_table["zgrid"].dtype), mode="r",
                                offset=out_table["zgrid"].begin, shape=out_table["zgrid"].shape)
        original_z = np.take(zgrid_words, index["Cell"], axis=0).astype(parent.variables["zgrid"].dtype)
        if not np.array_equal(original_z, np.asarray(cut.variables["zgrid"][:])):
            raise BlendRefusal("the cut init changed the whole init's vertical grid; refusing to mix levels")
        del original_z
        vertical: dict[tuple[str, str], np.ndarray] = {}
        if lid_m is not None:
            zgrid = np.asarray(zgrid_words, dtype=np.float64)
            per_cell = {"nVertLevelsP1": lid_factor(zgrid, lid_m),
                        "nVertLevels": lid_factor(0.5 * (zgrid[:, 1:] + zgrid[:, :-1]), lid_m)}
            for level, factor in per_cell.items():
                padded_factor = np.concatenate([factor, np.ones((1, factor.shape[1]))])
                vertical[("Cell", level)] = factor
                vertical[("Edge", level)] = padded_factor[np.where(cells_on_edge >= 0, cells_on_edge, -1)].mean(axis=1)
                vertical[("Vertex", level)] = padded_factor[np.where(cells_on_vertex >= 0, cells_on_vertex,
                                                                     -1)].mean(axis=1)
        del zgrid_words
        padded = np.concatenate([cell_w, [0.0]])
        weights = {
            "Cell": cell_w,
            "Edge": padded[np.where(cells_on_edge >= 0, cells_on_edge, -1)].mean(axis=1),
            "Vertex": padded[np.where(cells_on_vertex >= 0, cells_on_vertex, -1)].mean(axis=1),
        }
        cut_weight: dict[str, np.ndarray] = {}
        cut_factor: dict[tuple[str, str], np.ndarray] = {}
        for name, variable in cut.variables.items():
            if name not in parent.variables:
                only_inside.append(name)
                continue
            target = parent.variables[name]
            kinds = [dim for dim in variable.dimensions if dim in MESH_DIMS]
            if variable.dimensions != target.dimensions or len(kinds) != 1:
                continue
            if not np.issubdtype(target.dtype, np.floating):
                continue
            kind = MESH_DIMS[kinds[0]]
            axis = variable.dimensions.index(kinds[0])
            where = index[kind]
            level = next((dim for dim in ("nVertLevels", "nVertLevelsP1") if dim in variable.dimensions), None)
            factor = level_axis = None
            if level is not None and (kind, level) in vertical:
                if (kind, level) not in cut_factor:
                    cut_factor[(kind, level)] = vertical[(kind, level)][where]
                factor = cut_factor[(kind, level)]
                level_axis = variable.dimensions.index(level)
            if kind not in cut_weight:
                cut_weight[kind] = weights[kind][where]
            fields.append(_BlendField(name, kind, outside, inside, out_table[name], in_table[name], axis, where,
                                      cut_weight[kind], factor, level_axis))
    # A parent element named twice (the same coordinates twice in the parent) is written in the cut's order, one
    # block after another, as the whole-variable write did; distinct elements are written on any thread.
    repeated = {kind for kind, found in index.items() if np.unique(found).size != found.size}
    step("plan")
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="blend-field") as pool:
        surveys = [[pool.submit(field.survey, lo, hi) for lo, hi in field.blocks] for field in fields]
        plans = []
        for field, blocks in zip(fields, surveys):
            results = [block.result() for block in blocks]
            if not any(r[0] for r in results):
                unchanged.append(field.name)
                continue
            if not all(r[1] for r in results):
                raise BlendRefusal(f"the inside init's {field.name} is not finite where it is blended in")
            switched = all(r[2] for r in results) and all(r[3] for r in results)
            if switched:
                categorical.append(field.name)
            changed[field.name] = {"kind": field.kind.lower(),
                                   "max_abs_inside_minus_outside": float(np.max([r[4] for r in results]))}
            plans.append((field, switched))
        step("survey")
        copying.result()
        step("copy_wait")
        writes = []
        for field, switched in plans:
            target = np.memmap(partial, dtype=field.stored, mode="r+", offset=field.out_extent.begin,
                               shape=field.out_extent.shape)
            if field.kind in repeated:
                for lo, hi in field.blocks:
                    field.write(target, lo, hi, switched)
            else:
                writes += [pool.submit(field.write, target, lo, hi, switched) for lo, hi in field.blocks]
        for write in writes:
            write.result()
    return weights


def blend_inits(outside: Path, inside: Path, out: Path, *, taper_km: float, parent_grid: Path,
                cut_grid: Path, lid_m: Sequence[float] | None = None, workers: int | None = None,
                route: str = "auto") -> dict[str, Any]:
    """Write ``out``: ``outside`` with ``w * (inside - outside)`` added on every float field the two share.

    ``inside`` is an init on ``cut_grid``, a cut of ``parent_grid`` (the mesh of ``outside``) whose
    ``bdyMaskCell`` marks the cut's rings.  Elements are matched by their coordinates in the two grid files.

    THE COST THE CLASSIC ROUTE REMOVES (North America 3 km start, 13.4 M cells, a 190 GB outside init, 30 Nov 2026):
    the blend copied the outside init with one ``shutil.copyfile``, then read every blended variable WHOLE through
    netCDF4 and wrote it back whole, all on one thread, to change the 12 % of each variable the cut covers.  When
    both inits are classic netCDF (CDF-1/2/5, every init this tree writes), the copy runs on ``workers`` threads
    (``copy_file_range`` in 1 GiB pieces) beside the mesh match and the reads, and each blended variable is read and
    written only at the cut's elements, from mapped pages, in blocks of about a million words on ``workers``
    threads.  The arithmetic and every decision (unchanged, categorical, non-finite refusal) are the netCDF4 route's,
    word for word, so the file is the same bytes (tests/test_blend_classic_route.py; the conus3km start compared
    whole).  Any other file (netCDF-4/HDF5, an attribute netCDF4 would act on) takes the netCDF4 route unchanged;
    ``route="netcdf4"`` forces it."""

    from netCDF4 import Dataset

    started = time.perf_counter()
    workers = _blend_workers(workers)
    classic = None if route == "netcdf4" else _classic_pair(outside, inside)
    copier = copying = None
    if classic is not None:
        # The output starts as a copy of the outside init, made on its own threads while the mesh is matched and
        # the fields are read (the blend writes into it only after the copy has ended).
        copier = ThreadPoolExecutor(max_workers=1, thread_name_prefix="blend-copy")
        copying = copier.submit(_copy_file, outside, out.with_name(out.name + ".partial"), workers)
    try:
        return _blend_inits(outside, inside, out, taper_km=taper_km, parent_grid=parent_grid, cut_grid=cut_grid,
                            lid_m=lid_m, workers=workers, classic=classic, copying=copying, started=started)
    finally:
        if copier is not None:
            copier.shutdown(wait=True)


def _blend_inits(outside: Path, inside: Path, out: Path, *, taper_km: float, parent_grid: Path, cut_grid: Path,
                 lid_m: Sequence[float] | None, workers: int, classic, copying, started: float) -> dict[str, Any]:
    from netCDF4 import Dataset

    steps: dict[str, float] = {}
    mark = [time.perf_counter()]

    def step(name: str) -> None:
        now = time.perf_counter()
        steps[name] = round(now - mark[0], 3)
        mark[0] = now

    # One after another: a grid that is not classic is read through netCDF-C, which is not thread safe.
    parent_geometry, cut_geometry = _grid_geometry(parent_grid), _grid_geometry(cut_grid)
    step("grids")
    if "bdyMaskCell" not in cut_geometry:
        raise BlendRefusal(f"{cut_grid} carries no bdyMaskCell; the blend weights start from the cut's rings")
    with ThreadPoolExecutor(max_workers=len(MESH_DIMS), thread_name_prefix="blend-index") as pool:
        futures = {kind: pool.submit(_element_index, cut_geometry[kind], parent_geometry[kind], kind)
                   for kind in MESH_DIMS.values()}
        index = {kind: future.result() for kind, future in futures.items()}
    step("element_index")
    interior = np.zeros(len(parent_geometry["Cell"]), dtype=bool)
    interior[index["Cell"][cut_geometry["bdyMaskCell"] == 0]] = True
    if "bdyMaskCell" in parent_geometry:
        # A limited-area parent's own rings stay the outside source's (see _parent_rings), and the taper is
        # measured from them as from the cut's rings.  A global parent has none, so its weights do not move.
        interior &= parent_geometry["bdyMaskCell"].reshape(-1) == 0
    cell_w = cell_weights(parent_geometry["Cell"], interior, taper_km)
    cells_on_edge = parent_geometry["cellsOnEdge"] - 1
    cells_on_vertex = parent_geometry["cellsOnVertex"] - 1
    step("weights")
    partial = out.with_name(out.name + ".partial")
    changed: dict[str, Any] = {}
    unchanged: list[str] = []
    only_inside: list[str] = []
    categorical: list[str] = []
    if classic is None:
        shutil.copyfile(outside, partial)
        with Dataset(str(partial), "r+") as parent, Dataset(str(inside)) as cut:
            parent.set_auto_maskandscale(False)
            cut.set_auto_maskandscale(False)
            for dimension, kind in MESH_DIMS.items():
                if (len(parent.dimensions[dimension]) != len(parent_geometry[kind])
                        or len(cut.dimensions[dimension]) != len(cut_geometry[kind])):
                    raise BlendRefusal(f"{dimension} of the inits differs from their grids'; they are not one mesh")
            # A producer can otherwise silently blend L60 values on two different coordinate surfaces.
            for name in ("nVertLevels", "nVertLevelsP1"):
                if name in parent.dimensions and (name not in cut.dimensions or
                        len(parent.dimensions[name]) != len(cut.dimensions[name])):
                    raise BlendRefusal(f"{name} differs between the whole init and cut init")
            if "zgrid" not in parent.variables or "zgrid" not in cut.variables:
                raise BlendRefusal("both inits must carry zgrid to prove they share the vertical grid")
            original_z = np.asarray(parent.variables["zgrid"][:])[index["Cell"]]
            if not np.array_equal(original_z, np.asarray(cut.variables["zgrid"][:])):
                raise BlendRefusal("the cut init changed the whole init's vertical grid; refusing to mix levels")
            vertical: dict[tuple[str, str], np.ndarray] = {}
            if lid_m is not None:
                # The inside source's top: its analysis is used below lid_m[0] and the outside's above lid_m[1].
                # THE BREAKAGE (verification host, 2026-10-29, default zoom): HRRR's lid is under the 30 km top, so the init
                # extrapolates it there and the top level's theta sat 16 K (mean) from GFS's in full-weight cells.
                if "zgrid" not in parent.variables:
                    raise BlendRefusal(f"{outside} carries no zgrid; the lid taper is by height")
                zgrid = np.asarray(parent.variables["zgrid"][:], dtype=np.float64)
                per_cell = {"nVertLevelsP1": lid_factor(zgrid, lid_m),
                            "nVertLevels": lid_factor(0.5 * (zgrid[:, 1:] + zgrid[:, :-1]), lid_m)}
                for level, factor in per_cell.items():
                    padded_factor = np.concatenate([factor, np.ones((1, factor.shape[1]))])
                    vertical[("Cell", level)] = factor
                    vertical[("Edge", level)] = padded_factor[np.where(cells_on_edge >= 0, cells_on_edge, -1)].mean(axis=1)
                    vertical[("Vertex", level)] = padded_factor[np.where(cells_on_vertex >= 0, cells_on_vertex,
                                                                         -1)].mean(axis=1)
            padded = np.concatenate([cell_w, [0.0]])
            weights = {
                "Cell": cell_w,
                "Edge": padded[np.where(cells_on_edge >= 0, cells_on_edge, -1)].mean(axis=1),
                "Vertex": padded[np.where(cells_on_vertex >= 0, cells_on_vertex, -1)].mean(axis=1),
            }
            for name, variable in cut.variables.items():
                if name not in parent.variables:
                    only_inside.append(name)
                    continue
                target = parent.variables[name]
                kinds = [dim for dim in variable.dimensions if dim in MESH_DIMS]
                if variable.dimensions != target.dimensions or len(kinds) != 1:
                    continue
                if not np.issubdtype(target.dtype, np.floating):
                    # Integer fields are the mesh's own (connectivity, indices, categories from the static): a cut
                    # renumbers connectivity, and a category is never averaged.
                    continue
                kind = MESH_DIMS[kinds[0]]
                axis = variable.dimensions.index(kinds[0])
                where = index[kind]
                weight = weights[kind][where]
                values = np.asarray(target[:])
                selector = [slice(None)] * values.ndim
                selector[axis] = where
                selector = tuple(selector)
                base = values[selector].astype(np.float64)
                incoming = np.asarray(variable[:], dtype=np.float64)
                difference = incoming - base
                active = weight > 0.0
                shape = [1] * values.ndim
                shape[axis] = weight.size
                full_weight = weight.reshape(shape)
                level = next((dim for dim in ("nVertLevels", "nVertLevelsP1") if dim in variable.dimensions), None)
                if level is not None and (kind, level) in vertical:
                    factor = vertical[(kind, level)][where]
                    level_axis = variable.dimensions.index(level)
                    factor_shape = [1] * values.ndim
                    factor_shape[axis], factor_shape[level_axis] = factor.shape
                    if level_axis < axis:
                        factor = factor.T
                        factor_shape[level_axis], factor_shape[axis] = factor.shape
                    full_weight = full_weight * factor.reshape(factor_shape)
                if not np.any(difference[tuple(slice(None) if d != axis else active for d in range(values.ndim))]):
                    unchanged.append(name)
                    continue
                if not np.isfinite(incoming[tuple(slice(None) if d != axis else active for d in range(values.ndim))]).all():
                    raise BlendRefusal(f"the inside init's {name} is not finite where it is blended in")
                if np.array_equal(base, np.round(base)) and np.array_equal(incoming, np.round(incoming)):
                    # A flag held as a float (xland 1/2, snowc 0/1, a 0/1 ice field) is never averaged: each element
                    # takes the source that weighs more.  THE BREAKAGE (verification host, 2026-10-29, default zoom): a linear
                    # blend wrote xland 1.012 on 21 Great Lakes cells where HRRR has ice and GFS has none.
                    blended = np.where(full_weight >= 0.5, incoming, base)
                    categorical.append(name)
                else:
                    blended = base + full_weight * difference
                values[selector] = blended.astype(values.dtype)
                target[:] = values
                change = np.abs(difference) * (full_weight > 0)
                changed[name] = {"kind": kind.lower(), "max_abs_inside_minus_outside": float(change.max())}
    else:
        weights = _blend_classic(outside, inside, partial, classic, copying, index=index, cell_w=cell_w,
                                 cells_on_edge=cells_on_edge, cells_on_vertex=cells_on_vertex, lid_m=lid_m,
                                 parent_geometry=parent_geometry, cut_geometry=cut_geometry,
                                 workers=workers, changed=changed, unchanged=unchanged,
                                 only_inside=only_inside, categorical=categorical, step=step)
    step("fields")
    os.replace(partial, out)
    full = cell_w >= 1.0
    return {
        "taper_km": float(taper_km),
        "lid_taper_m": list(lid_m) if lid_m is not None else None,
        "cells": {"parent": int(cell_w.size), "cut": int(index["Cell"].size),
                  "parent_rings": int((parent_geometry["bdyMaskCell"].reshape(-1) > 0).sum())
                  if "bdyMaskCell" in parent_geometry else 0,
                  "cut_interior": int(interior.sum()), "weight_one": int(full.sum()),
                  "weight_between": int(((cell_w > 0) & ~full).sum()), "weight_zero": int((cell_w <= 0).sum())},
        "edges_blended": int((weights["Edge"] > 0).sum()),
        "vertices_blended": int((weights["Vertex"] > 0).sum()),
        "fields_blended": changed,
        "fields_switched_not_averaged": sorted(categorical),
        "fields_equal": sorted(unchanged),
        "fields_only_inside": sorted(only_inside),
        "seconds": round(time.perf_counter() - started, 3),
        "step_seconds": steps,
        "route": "netcdf4" if classic is None else "classic",
        "_cell_weights": cell_w,
    }


def core_weight(grid: Path, weights: np.ndarray, centre: Sequence[float], radius_km: float) -> dict[str, Any]:
    """The smallest and mean blend weight over the cells within ``radius_km`` of ``centre``."""

    mesh = _mesh(grid)
    lat, lon = np.radians(mesh["lat"]), np.radians(mesh["lon"])
    lat0, lon0 = math.radians(float(centre[0])), math.radians(float(centre[1]))
    cos_arc = np.sin(lat) * math.sin(lat0) + np.cos(lat) * math.cos(lat0) * np.cos(lon - lon0)
    distance = EARTH_RADIUS_KM * np.arccos(np.clip(cos_arc, -1.0, 1.0))
    core = distance <= float(radius_km)
    if not core.any():
        return {"cells": 0}
    return {"centre_deg": [float(centre[0]), float(centre[1])], "radius_km": float(radius_km),
            "cells": int(core.sum()), "min_weight": float(weights[core].min()),
            "mean_weight": float(weights[core].mean())}


# ---------------------------------------------------------------------------
# choosing it: the zoom globe's default
# ---------------------------------------------------------------------------
AUTO = "auto"


def core_cap(spec: Mapping[str, Any]) -> tuple[tuple[float, float] | None, float]:
    """The refined core of a resolution spec as a cap: its finest region's centre and reach (radius plus its
    transition).  A polygon or box core is the cap about its vertices' mean that holds every vertex.
    ``(None, 0)`` for a uniform globe."""

    regions = list(spec.get("regions") or [])
    if not regions:
        return None, 0.0
    finest = min(regions, key=lambda region: float(region["spacing_km"]))
    shape = finest.get("shape") or {}
    transition = float(finest.get("transition_km") or
                       float(finest.get("transition_cells") or 0) * float(finest["spacing_km"]))
    if shape.get("kind") == "cap":
        lat, lon = (float(v) for v in shape["center_deg"])
        return (lat, lon), float(shape["radius_km"]) + transition
    if shape.get("kind") == "lat_lon_box":
        (south, north), (west, east) = shape["lat_deg"], shape["lon_deg"]
        vertices = [(south, west), (south, east), (north, west), (north, east)]
    else:
        vertices = [(float(a), float(b)) for a, b in shape.get("vertices_deg") or ()]
    if not vertices:
        return None, 0.0
    lat = np.radians([v[0] for v in vertices])
    lon = np.radians([v[1] for v in vertices])
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)
    mean = xyz.mean(axis=0)
    mean /= np.linalg.norm(mean)
    reach = float(np.max(np.arccos(np.clip(xyz @ mean, -1.0, 1.0)))) * EARTH_RADIUS_KM
    centre = (math.degrees(math.asin(mean[2])), math.degrees(math.atan2(mean[1], mean[0])))
    return centre, reach + transition


def auto_source(table: Mapping[str, Any], centre: Sequence[float] | None, radius_km: float,
                lead_hours: int = 0) -> tuple[str | None, str]:
    """The start a zoom globe gets when its door names none: the first blend row whose inside source's box holds
    the whole refined core (``centre``, ``radius_km``), else that row's outside (global) source.  ``(None, why)``
    when the table has no blend row."""

    blends = [row for row in table["sources"] if row.get("blend") and row.get("status") != "refused"]
    if not blends:
        return None, "the table has no blend row"
    default = blend_block(blends[0])["outside"]
    if centre is None:
        return default, "the mesh has no refined core, so no regional analysis covers it"
    reasons = []
    for row in blends:
        block = blend_block(row)
        inside = next((r for r in table["sources"] if r["id"] == block["inside"]), None)
        intermediate = str(((inside or {}).get("intermediate") or {}).get("row", "")).strip()
        horizon = ((inside or {}).get("forecast") or {}).get("max_hours")
        if horizon is not None and lead_hours > int(horizon):
            reasons.append(f"{row['id']}: {block['inside']} posts no forecast hour {lead_hours}")
            continue
        try:
            box = inscribed_box(intermediate, region=cap_region(centre, radius_km),
                                taper_km=float(block["taper_km"]))
        except Exception as error:  # an engine without the source's grid: the default stays the global source
            reasons.append(f"{row['id']}: {type(error).__name__}: {error}")
            continue
        if cap_inside_box(centre, radius_km, box):
            return row["id"], (f"the refined core ({radius_km:g} km about {float(centre[0]):g}, "
                               f"{float(centre[1]):g}) lies inside {block['inside']}'s box {box}")
        reasons.append(f"{row['id']}: the core reaches outside {block['inside']}'s box {box}")
    return default, "; ".join(reasons)


# ---------------------------------------------------------------------------
# the door
# ---------------------------------------------------------------------------
def _child_arguments(arguments: argparse.Namespace, **changes: Any) -> argparse.Namespace:
    values = dict(vars(arguments))
    values.update(changes)
    return argparse.Namespace(**values)


def _capsule_of(init: Path) -> Path | None:
    """The vertical artifact the outside init was built from (its provenance's ``--capsule``)."""

    receipt = init.with_name(init.name + ".provenance.json")
    try:
        argv = json.loads(receipt.read_text(encoding="utf-8"))["engine_argv"]
        path = Path(argv[argv.index("--capsule") + 1])
    except (OSError, KeyError, ValueError, IndexError, json.JSONDecodeError):
        return None
    return path if path.is_file() else None


def init_valid_time(init: Path) -> str | None:
    """An MPAS init's valid time from its ``xtime`` record (``YYYY-MM-DD_HH:MM:SS``), None when it has none."""

    from netCDF4 import Dataset

    with Dataset(str(init)) as dataset:
        if "xtime" not in dataset.variables:
            return None
        raw = np.asarray(dataset.variables["xtime"][:])
    row = raw.reshape(-1, raw.shape[-1])[0] if raw.ndim > 1 else raw
    text = b"".join(bytes(c) if isinstance(c, (bytes, np.bytes_)) else str(c).encode() for c in row)
    return text.decode("ascii", "ignore").strip().strip("\x00") or None


def given_outside_init(path: Path | None, valid: datetime) -> dict[str, Any] | None:
    """The ``--outside-init`` of a blend on a limited-area mesh, checked: a file whose valid time is the start's.

    THE BREAKAGE THIS PREVENTS: a conus3km deck's init (made at another hour, or from a stale deck) taken as the
    outside half would put HRRR's 15Z analysis inside a 12Z atmosphere with no error."""

    if path is None:
        return None
    path = Path(path).expanduser().absolute()
    if not path.is_file():
        raise BlendRefusal(f"--outside-init {path} is not a file")
    want = valid.strftime("%Y-%m-%d_%H:%M:%S")
    have = init_valid_time(path)
    if have is not None and have[:19] != want:
        raise BlendRefusal(f"--outside-init {path} is valid at {have[:19]}, not at the start {want}")
    stat = path.stat()
    return {"path": str(path), "bytes": int(stat.st_size), "valid_time": have[:19] if have else None,
            "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def _cli(argv: list[str]) -> int:
    from .cli import main as cli_main

    _log("$ woof hex " + " ".join(str(a) for a in argv))
    return int(cli_main([str(a) for a in argv]))


def _staged_grib(arguments: argparse.Namespace, names: Sequence[str]) -> Path | None:
    for directory in getattr(arguments, "staged", None) or ():
        directory = Path(directory).expanduser().absolute()
        if all((directory / name).is_file() for name in names):
            return directory
    return None


def _prefetch_inside(inside_dir: Path, intermediate: str, cycle: datetime, hour: int, workers: int,
                     arguments: argparse.Namespace) -> dict[str, Any]:
    """The inside source's files for the start hour, fetched while the mesh is built (the intermediate door's
    own fetch, :func:`woof.hex.hrrr_intermediate._ensure_hour`)."""

    from types import SimpleNamespace

    from .hrrr_intermediate import _ensure_hour, source_row

    from .packaged_intermediate import handles as has_packaged_intermediate
    if has_packaged_intermediate(intermediate):
        from .regional_door import _prefetch_source
        started = time.perf_counter()
        grib = inside_dir / "grib"
        rc = _prefetch_source([intermediate, str(grib), cycle.strftime("%Y-%m-%dT%H"),
                               str(inside_dir), str(workers), str(hour)])
        if rc:
            raise BlendRefusal(f"{intermediate} prefetch exited {rc}")
        return {"grib_dir": str(grib), "staged": False, "seconds": round(time.perf_counter()-started, 3)}
    row = source_row(intermediate)
    names = [path.name for step in (0, 1) for path in row.hour_files(Path("."), cycle, hour + step)]
    staged = _staged_grib(arguments, names)
    started = time.perf_counter()
    if staged is not None:
        return {"grib_dir": str(staged), "staged": True, "seconds": 0.0}
    request = SimpleNamespace(source=row, grib_dir=inside_dir / "grib", cycle=cycle, out_dir=inside_dir,
                              workers=workers)
    # The decoder series takes two contiguous hours (hrrr_intermediate: "at least two contiguous hours").
    roots = {hour + step: str(_ensure_hour(request, hour + step, _log)) for step in (0, 1)}
    return {"grib_dirs": roots, "staged": False, "seconds": round(time.perf_counter() - started, 3)}


def run_blend(arguments: argparse.Namespace, table: Mapping[str, Any], row: Mapping[str, Any]) -> int:
    """``init-source`` for a blend row: the outside row's init on the whole mesh, the inside row's on a cut of it,
    blended.  Honours ``--stop-after acquire|decode`` and ``--from-decoded`` the way every row does."""

    from .init_sources import Cycle, admit_cycle, run_init_source_command

    started = time.time()
    accepted = getattr(arguments, "accept_licence", ())
    block = blend_block(row)
    outside_row, inside_row = blend_rows(table, row, accepted)
    intermediate = inside_row["intermediate"]["row"]
    fallback = getattr(arguments, "blend_fallback", None) or "refuse"
    if fallback not in FALLBACKS:
        raise BlendRefusal(f"--blend-fallback {fallback!r} is not one of {FALLBACKS}")
    if getattr(arguments, "member", None) is not None:
        raise BlendRefusal(f"{row['id']} is a deterministic start; --member names an ensemble row's member")
    if getattr(arguments, "case_template", None) is not None:
        raise BlendRefusal(f"{row['id']}: --case-template orders a single row's init; order the blended init.nc")
    source_cycle = Cycle.parse(arguments.cycle)
    lead = int(getattr(arguments, "lead_hours", 0) or 0)
    admit_cycle(inside_row, source_cycle)
    valid = source_cycle.when + timedelta(hours=lead)
    given_outside = given_outside_init(getattr(arguments, "outside_init", None), valid)
    if given_outside is None:
        outside_cycle = Cycle.parse(getattr(arguments, "boundary_cycle", None) or arguments.cycle)
        from .regional_door import admit_boundary_cycle
        admit_boundary_cycle(outside_row, outside_cycle)
        outside_lead = int((valid - outside_cycle.when).total_seconds() // 3600)
        if outside_lead < 0:
            raise BlendRefusal(f"{outside_row['id']} outside cycle {outside_cycle.start_time} is later than the start")
        from .init_sources import template_context
        template_context(outside_cycle, outside_row, None, outside_lead)
    else:
        # The outside half is the limited-area mesh's own init (its producer also wrote the boundaries from the
        # outside source); its cycle is that producer's, recorded in its provenance, not fetched here.
        outside_cycle, outside_lead = source_cycle, None
    out_dir = arguments.out_dir.expanduser().absolute()
    out_dir.mkdir(parents=True, exist_ok=True)
    outside_dir, inside_dir = out_dir / "outside", out_dir / "inside"
    inside_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / "init-source-receipt.json"
    prior = {}
    if getattr(arguments, "from_decoded", False) and receipt_path.is_file():
        prior = json.loads(receipt_path.read_text(encoding="utf-8"))
        if prior.get("source") != row["id"] or prior.get("cycle") != source_cycle.start_time:
            raise BlendRefusal(f"{receipt_path} was written for another request; --from-decoded reads only its own")
    receipt: dict[str, Any] = {
        "schema": "gpuwm-hex.init-source-receipt/v1", "blend_schema": BLEND_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "table": {"path": table["_path"], "sha256": table["_sha256"]},
        "source": row["id"], "member": None, "cycle": source_cycle.start_time,
        "source_cycle": source_cycle.start_time, "lead_hours": lead,
        "valid_time": valid.strftime("%Y-%m-%d_%H:%M:%S"), "row": dict(row),
        "run_switches": table["run_switches"],
        "parallelism": {"workers": int(getattr(arguments, "jobs", None) or 8),
                        "rayon_threads": os.environ.get("RAYON_NUM_THREADS"),
                        "omp_threads": os.environ.get("OMP_NUM_THREADS")},
        "blend": {"outside": outside_row["id"], "inside": inside_row["id"], "taper_km": block["taper_km"],
                  "fallback": fallback, "inside_cycle": source_cycle.start_time,
                  "outside_cycle": None if given_outside else outside_cycle.start_time,
                  "outside_lead_hours": outside_lead},
    }
    if given_outside is not None:
        receipt["blend"]["outside_init_given"] = given_outside
    stages: dict[str, float] = dict(prior.get("stage_seconds") or {})
    if prior.get("blend", {}).get("prefetch"):
        receipt["blend"]["prefetch"] = prior["blend"]["prefetch"]

    def write_receipt() -> None:
        receipt["stage_seconds"] = stages
        receipt["seconds"] = round(time.time() - started, 3)
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n",
                                encoding="utf-8")

    # 1. the outside row, every stage of it, through its own door -- or, on a limited-area mesh, the init its
    #    producer already made with the boundaries (--outside-init).
    t0 = time.time()
    if given_outside is None:
        outside_args = _child_arguments(arguments, source=outside_row["id"], out_dir=outside_dir,
                                        cycle=outside_cycle.when.strftime("%Y-%m-%dT%H"), lead_hours=outside_lead,
                                        blend_fallback=None, boundary_cycle=None, outside_init=None)
        rc = run_init_source_command(outside_args)
        stages["outside" if arguments.stop_after not in ("acquire", "decode") else "outside_decode"] = \
            round(time.time() - t0, 3)
        if rc != 0:
            receipt["failed"] = f"the outside row {outside_row['id']} exited {rc}"
            write_receipt()
            return rc
        outside_receipt = json.loads((outside_dir / "init-source-receipt.json").read_text(encoding="utf-8"))
        receipt["outside"] = {key: outside_receipt.get(key) for key in
                              ("source", "products", "decode", "init", "init_argv", "stage_seconds", "seconds",
                               "effective_first_guess")}
        receipt["first_guess"] = {"outside": outside_receipt.get("effective_first_guess",
                                                                 outside_row["first_guess"])}
    else:
        receipt["outside"] = {"given": given_outside}
        receipt["first_guess"] = {"outside": "given"}
    if arguments.stop_after in ("acquire", "decode"):
        # The inside source's files need no mesh either: they come down beside the mesh and static.
        t0 = time.time()
        try:
            receipt["blend"]["prefetch"] = _prefetch_inside(
                inside_dir, intermediate, source_cycle.when.replace(tzinfo=None), lead, int(arguments.jobs or 8),
                arguments)
        except Exception as error:  # the full stage fetches again and decides there
            receipt["blend"]["prefetch"] = {"failed": f"{type(error).__name__}: {error}"}
            _log(f"the {inside_row['id']} prefetch failed ({error}); the init stage fetches it again")
        stages["inside_prefetch"] = round(time.time() - t0, 3)
        write_receipt()
        return 0

    outside_init = Path(given_outside["path"]) if given_outside else outside_dir / "init.nc"
    init = out_dir / "init.nc"
    if given_outside and outside_init.resolve() == init.resolve():
        raise BlendRefusal(f"--outside-init {outside_init} is the blend's own output; give another --out-dir")
    # The zoom door discovers producer drag beside its final init. Keep that contract when the
    # whole-mesh producer ran in the outside subdirectory, or hrrrv5 loses its GSL statistics.
    drag = outside_dir / "ugwp_oro_data.nc"
    if drag.is_file():
        shutil.copyfile(drag, out_dir / drag.name)
        receipt["drag"] = {"path": str(out_dir / drag.name), "source": str(drag)}
    try:
        result = _build_inside_and_blend(arguments, row, block, inside_row, intermediate, source_cycle, lead,
                                         valid, outside_init, inside_dir, init, receipt, stages)
    except Exception as error:
        receipt["failed"] = f"{type(error).__name__}: {error}"
        if fallback != "outside":
            write_receipt()
            raise
        # Chosen by the zoom door's default (auto), not by name: a run still starts, from the outside row, and
        # says so here, on stderr and in the receipt.
        _log(f"FALLBACK: the {inside_row['id']} half failed ({type(error).__name__}: {error}); this init is "
             f"{outside_row['id']} alone")
        shutil.copyfile(outside_init, init)
        provenance = outside_init.with_name(outside_init.name + ".provenance.json")
        if provenance.is_file():
            shutil.copyfile(provenance, init.with_name(init.name + ".provenance.json"))
        receipt["blend"]["fell_back_to"] = outside_row["id"]
        receipt["land_source"] = f"FALLBACK: {outside_row['id']} alone (the outside init's own land)"
        _log(f"LAND SOURCE: {receipt['land_source']}")
        receipt["init"] = {"path": str(init), "provenance": str(init.with_name(init.name + ".provenance.json"))}
        write_receipt()
        return 0
    receipt["blend"].update(result)
    receipt["init"] = {"path": str(init), "provenance": str(init.with_name(init.name + ".provenance.json"))}
    # HRRR's live land beside its soil (land-start, 21 Nov 2026): cover, canopy water, and snow water with its depth as
    # one pair, on RUC suites, inside HRRR's grid; the start says which land it used (LAND SOURCE line, receipt).
    # THE BREAKAGE: 16 Jan 2024 12Z gdaq, no RRFS land: the init's snow depth (water at 200 kg m-3, half HRRR's) put
    # 2 m temperature +2.2 K over Iowa's snow within the first hour, where HRRR held -0.9 K.  Word
    # WOOF_HEX_HRRR_SURFACE: carry (unset), table (the init's own land), rrfs (RRFS's whole land state; a failure stops).
    from .hrrr_surface_carry import door_carry
    carried = door_carry(init, row_id=inside_row["id"], suite=getattr(arguments, "physics_suite", None),
                         cycle=source_cycle.when.strftime("%Y%m%d%H"), lead=int(lead),
                         word=getattr(arguments, "hrrr_surface", None) or os.environ.get("WOOF_HEX_HRRR_SURFACE", "carry"))
    if carried is not None:
        receipt["hrrr_surface"] = carried
        receipt["land_source"] = carried.get("land_source", carried.get("word"))
    write_receipt()
    print(json.dumps({"source": row["id"], "init": str(init), "seconds": receipt["seconds"],
                      "cells": result["weights"]["cells"]}, indent=2))
    return 0


def inside_hours(intermediate: str, lead: int) -> str:
    """The ``intermediate --hours`` spec for the inside source's start: the start hour, and for a native projected
    row (``hrrr``) the hour after it too.

    THE BREAKAGE THIS CLOSES (hrrr-gfs on NOAA conus3km, 2026-11-12): the native decoder series refuses fewer than
    two contiguous hours ("the decoder series requires at least two contiguous hours"), and this door asked for the
    start hour alone, so every HRRR blend stopped at the intermediate after the whole GFS half had run.  The prefetch
    already fetches both hours; the init still reads only the start hour's file.  A packaged row (``rrfs``) writes
    one file per hour and keeps the single hour."""

    from .packaged_intermediate import handles as has_packaged_intermediate

    return str(lead) if has_packaged_intermediate(intermediate) else f"{lead}-{lead + 1}"


def same_cut(done: Mapping[str, Any], parent: Path, out: Path) -> dict[str, Any] | None:
    """When ``parent`` is the file ``done`` already cut (same file, and every other argument of the two cuts is the
    same: region, provenance grid, mark parent), ``out`` is made that cut's file (a hard link, or a copy across
    file systems) and its row returned; else None, and the caller cuts.

    THE COST THIS REMOVES (North America 3 km start, 30 Nov 2026): on a producer suite (hrrrv5) the blend cut the
    outside init twice, once as the static and once as the vertical artifact, with the same arguments; the conus3km
    dry pass shows both outputs with one sha256 (5b6ee921...).  At 13.4 M cells each cut read a 190 GB start."""

    if Path(done["parent"]).resolve() != Path(parent).resolve():
        return None
    started = time.perf_counter()
    first = Path(done["out"])
    out = Path(out)
    if out.exists() or out.is_symlink():
        out.unlink()
    try:
        os.link(first, out)
    except OSError:
        shutil.copyfile(first, out)
    row = {key: value for key, value in done.items() if key not in ("out", "seconds")}
    row.update({"out": str(out), "seconds": time.perf_counter() - started, "same_cut_as": str(first)})
    return row


def _build_inside_and_blend(arguments, row, block, inside_row, intermediate, source_cycle, lead, valid,
                            outside_init: Path, inside_dir: Path, init: Path, receipt, stages) -> dict[str, Any]:
    from .cull_door import carry_lineage, cull_one, resolve_mesh_engine

    result: dict[str, Any] = {}
    grid = Path(arguments.grid).expanduser().absolute()
    static = Path(arguments.static).expanduser().absolute()
    # 2. the box the inside source covers about the region this start is for, and the cut that keeps its rings
    #    inside it.
    t0 = time.time()
    region = start_region(grid, getattr(arguments, "blend_core", None))
    box, plan, choice = choose_cut(grid, intermediate, region, float(block["taper_km"]))
    result["region"] = None if region is None else {**region.describe(), "choice": choice}
    region_path = inside_dir / "cut-region.json"
    region_path.write_text(json.dumps(plan["region"], indent=2) + "\n", encoding="utf-8")
    result["cut_plan"] = plan
    stages["inside_plan"] = round(time.time() - t0, 3)
    # 3. the cut: grid, static and vertical artifact, all by the same region of the same mesh.
    t0 = time.time()
    from .physics_default import init_producer
    suite = getattr(arguments, "physics_suite", None)
    producer = init_producer(suite) if suite else None
    capsule = outside_init if producer else _capsule_of(outside_init)
    if capsule is None:
        capsule = outside_init
        _log(f"the outside init names no vertical artifact on disk; the cut takes its vertical grid from {capsule}")
    engine = resolve_mesh_engine(None)
    cut_grid, cut_static, cut_vertical = (inside_dir / "cut.grid.nc", inside_dir / "cut.static.nc",
                                          inside_dir / "cut.vertical.nc")
    attempts = []
    for guard in (1, 3, 5, 7):
        if guard != 1:
            plan = plan_cut(grid, box, guard_rings=guard)
            region_path.write_text(json.dumps(plan["region"], indent=2) + "\n", encoding="utf-8")
        cut = cull_one(engine, grid, region_path, cut_grid, clobber=True)
        fits = decoder_box_fits(cut_grid, intermediate)
        attempts.append({"guard_rings": guard, "decoder_box_fits": fits, "seconds": cut.get("seconds"),
                         "bytes": cut_grid.stat().st_size})
        if fits:
            break
    else:
        raise BlendRefusal(f"{inside_row['id']}'s cut and decoder margin do not fit inside its source map")
    result["cut_plan"] = plan
    result["cut_attempts"] = attempts
    cuts = {"grid": cut}
    cuts["grid"]["lineage"] = carry_lineage(grid, cut_grid, drives_boundaries=False)
    static_parent = outside_init if producer else static
    cuts["static"] = cull_one(engine, static_parent, region_path, cut_static, clobber=True, provenance_grid=cut_grid,
                              mark_parent=grid)
    cuts["vertical"] = same_cut(cuts["static"], capsule, cut_vertical) or cull_one(
        engine, capsule, region_path, cut_vertical, clobber=True, provenance_grid=cut_grid, mark_parent=grid)
    result["cut"] = {name: {key: value for key, value in item.items() if key in ("out", "seconds", "receipt",
                                                                                 "same_cut_as")}
                     for name, item in cuts.items()}
    result["cut"]["vertical_parent"] = str(capsule)
    stages["inside_cut"] = round(time.time() - t0, 3)
    # 4. the inside source on the cut: its intermediate, then its init with the cut's vertical grid.
    t0 = time.time()
    met_dir = inside_dir / "met"
    prefetch = (receipt["blend"].get("prefetch") or {})
    grib_dir = inside_dir / "grib"
    if prefetch.get("grib_dir"):
        grib_dir = Path(prefetch["grib_dir"])
    elif prefetch.get("grib_dirs"):
        # The prefetch fetched each hour into its own folder; the door reads one: link them side by side.
        from .hrrr_intermediate import source_row

        grib_dir.mkdir(parents=True, exist_ok=True)
        for hour, folder in prefetch["grib_dirs"].items():
            for path in source_row(intermediate).hour_files(Path(folder), source_cycle.when.replace(tzinfo=None),
                                                            int(hour)):
                if path.is_file() and not (grib_dir / path.name).exists():
                    os.link(path, grib_dir / path.name)
    # The decoder series takes two contiguous hours; the init reads the start hour's file.
    argv = ["intermediate", "--source", intermediate, "--grid", cut_grid, "--grib-dir", grib_dir,
            "--cycle", source_cycle.when.strftime("%Y-%m-%dT%H"), "--hours", inside_hours(intermediate, lead),
            "--out-dir", met_dir,
            "--workers", str(min(13, int(getattr(arguments, "jobs", None) or 8)))]
    if getattr(arguments, "physics_suite", None):
        argv += ["--physics-suite", arguments.physics_suite]
    if _cli(argv) != 0:
        raise BlendRefusal(f"the intermediate door refused {inside_row['id']} over the cut ({met_dir})")
    stages["inside_intermediate"] = round(time.time() - t0, 3)
    t0 = time.time()
    intermediate_receipt = json.loads((met_dir / "intermediate-receipt.json").read_text(encoding="utf-8"))
    stamp = valid.strftime("%Y-%m-%d_%H")
    mets = [Path(item["path"]) for item in intermediate_receipt["files"] if Path(item["path"]).name.endswith(stamp)]
    if len(mets) != 1:
        raise BlendRefusal(f"the intermediate door wrote no single file valid at {stamp} in {met_dir}")
    guess = dict(inside_row["first_guess"])
    measured = intermediate_receipt.get("levels") or {}
    if measured.get("count"):
        guess["nfglevels"] = int(measured["count"])
    if (measured.get("init_switches") or {}).get("--nfgsoillevels"):
        guess["nfgsoillevels"] = int(measured["init_switches"]["--nfgsoillevels"])
    receipt.setdefault("first_guess", {})["inside"] = guess
    switches = receipt["run_switches"]
    inside_init = inside_dir / "init.nc"
    argv = ["init", "--met", mets[0], "--static", cut_static, "--capsule", cut_vertical, "--reference",
            cut_vertical, "--out", inside_init, "--start-time", valid.strftime("%Y-%m-%d_%H:%M:%S"),
            "--nfglevels", str(guess["nfglevels"]), "--nfgsoillevels", str(guess["nfgsoillevels"]),
            "--use-spechumd", guess["use_spechumd"],
            "--extrap-airtemp", switches["extrap_airtemp"],
            "--theta-adv-order", str(switches["theta_adv_order"]),
            "--coef-3rd-order", repr(float(switches["coef_3rd_order"])),
            "--virtual-factor", switches["virtual_factor"],
            "--deep-soil-moisture", switches["deep_soil_moisture"],
            "--landuse-table", switches["landuse_table"],
            "--frac-seaice", switches["frac_seaice"],
            "--tsk-seaice-threshold", repr(float(switches["tsk_seaice_threshold"])),
            "--oned-underflow", switches["oned_underflow"]]
    for name in ("physics_suite", "physics_profile"):
        if getattr(arguments, name, None):
            argv += ["--" + name.replace("_", "-"), getattr(arguments, name)]
    if producer:
        from .mpasphys.rrfs.cold_start_rrfs import init_on_template
        result["inside_producer"] = init_on_template(
            suite=suite, template=cut_vertical, met=mets[0], out=inside_init,
            start_time=valid.strftime("%Y-%m-%d_%H:%M:%S"),
            nfglevels=int(guess["nfglevels"]), nfgsoillevels=int(guess["nfgsoillevels"]))
    else:
        if _cli(argv) != 0:
            raise BlendRefusal(f"the init door refused {inside_row['id']} on the cut ({inside_init})")
        result["inside_init_argv"] = [str(a) for a in argv]
    stages["inside_init"] = round(time.time() - t0, 3)
    # 5. the blend.
    t0 = time.time()
    provenance = outside_init.with_name(outside_init.name + ".provenance.json")
    # The inside init's digest (for the provenance below) is read on its own thread while the blend runs.
    digests = ThreadPoolExecutor(max_workers=1, thread_name_prefix="blend-digest")
    try:
        if provenance.is_file():
            from .init_door import _described

            inside_described = digests.submit(_described, inside_init)
        weights = blend_inits(outside_init, inside_init, init, taper_km=float(block["taper_km"]), parent_grid=grid,
                              cut_grid=cut_grid, lid_m=block.get("lid_taper_m"),
                              workers=getattr(arguments, "jobs", None))
    finally:
        digests.shutdown(wait=True)
    cell_w = weights.pop("_cell_weights")
    result["weights"] = weights
    core = getattr(arguments, "blend_core", None)
    if core:
        result["core"] = core_weight(grid, cell_w, core[0], core[1])
    if region is not None and region.cells is not None:
        result["region_share"] = region_share(grid, cell_w, region)
        share = result["region_share"]
        _log(f"{inside_row['id']} share of the {region.kind}: {100 * share['mean_weight']:.1f} % of its area by "
             f"weight, {100 * share['full_weight_area_fraction']:.1f} % at full weight, "
             f"{100 * share['zero_weight_area_fraction']:.1f} % {receipt['blend']['outside']} alone")
    np.save(inside_dir / "cell-weights.npy", cell_w.astype(np.float32))
    if provenance.is_file():
        document = json.loads(provenance.read_text(encoding="utf-8"))

        document["blend"] = {"schema": BLEND_SCHEMA, "outside_init": document.get("output"),
                             "inside_init": inside_described.result(), "taper_km": float(block["taper_km"]),
                             "cells": weights["cells"]}
        document["output"] = _described(init)
        init.with_name(init.name + ".provenance.json").write_text(
            json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    stages["blend"] = round(time.time() - t0, 3)
    # The door's caller removes spent inputs after its figures and numerical receipt are recorded. A given outside
    # init is the caller's own file (the deck links it), so it is never listed as spent.
    result["spent_inputs"] = ([] if getattr(arguments, "outside_init", None) else [str(outside_init)]) + \
        [str(inside_init), str(cut_vertical), str(met_dir)]
    _log(f"blended {weights['cells']['weight_one']:,} cells at full {inside_row['id']} weight, "
         f"{weights['cells']['weight_between']:,} in the {block['taper_km']:g} km taper, "
         f"{weights['cells']['weight_zero']:,} {receipt['blend']['outside']} alone")
    return result
