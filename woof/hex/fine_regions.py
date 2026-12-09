"""The separate fine regions of a variable-resolution mesh, each as a window the converter takes.

A mesh drawn with two or more fine regions far apart (Singapore and Sabah; the Western Cape and the Southern
Ocean; north-west Spitsbergen and the Barents Sea; Everest and Lhasa) has one refined region in the converter's
sense (``rw_mpas_convert --window mesh``: every cell within twice the finest spacing), and that window is one box
over all of them and the coarse sea between.

THE BREAKAGE THIS PREVENTS (render-anywhere item 4, hex 0.6.2, 22 Nov 2026, four places of five): the products
door's default "Core zoom" was a 1,900 x 1,100 km box of 20-32 km sea between Singapore and Sabah drawn at 3 km,
its only default sounding ("Refined core centre", 3.17 N 109.72 E) was in that sea on 26 km cells, and
``export --window mesh`` (the site's 3D pack) was 729 x 355 columns of the same. At the Cape the Core zoom was a
169 x 471-point strip over 800 km of ocean. No view, point or pack showed either fine region on its own.

Here the mesh's finest cells (its plateau: within CORE_FACTOR of the finest spacing) are split into the regions they
form on the mesh (cells joined through ``cellsOnCell``), regions whose boxes sit within MERGE_GAP_KM are kept as one
(two islands 50 km apart over Fiji are framed well by one box), and each region that is left is a
``region:CLAT,CLON,WIDTH_KM,HEIGHT_KM`` window with a MARGIN_FRACTION margin. The plateau, not the converter's
twice-the-finest rule, separates them: at Svalbard and in the Himalaya the transitions of two regions 115-130 km
apart meet at 6 km. A mesh with one region gives ``None`` everywhere here, and its windows are unchanged.
"""

from __future__ import annotations

import math
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

#: A cell is on a region's plateau when its spacing is within this factor of the mesh's finest (3.0-3.75 km on a
#: 3 km mesh; a generated mesh's spacing over its fine polygons varies by a few per cent).
CORE_FACTOR = 1.25
#: Margin added to each half-extent of a region's plateau: the transition ring that still feeds it.
MARGIN_FRACTION = 0.15
#: Two regions are framed as one when their boxes' edges sit within this distance: Fiji's two polygons, 50 km apart,
#: are one core; Everest and the Lhasa valley, 115 km apart, are two. (A box-area rule kept the Cape and the Southern
#: Ocean, 800 km apart but one above the other, as one 169 x 471-point strip: distance alone decides.)
MERGE_GAP_KM = 75.0
#: A refined patch smaller than this share of the refined cells, and of fewer than MIN_REGION_CELLS, is a stray
#: cell of the transition, not a region of its own.
MIN_REGION_SHARE = 0.02
MIN_REGION_CELLS = 40
#: A mesh whose coarsest cell is within this factor of its finest is quasi-uniform: it has no fine region, and every
#: cell is one region (the whole globe). The quasi-uniform x1 meshes run 1.23 (x1.40962, 120 km), 1.26 (x1.163842,
#: 60 km), 1.30 (x1.655362, 30 km) and 1.35 (x1.2621442, 15 km) from their pentagons to their coarsest cells; a
#: refined mesh is at least 2.
#:
#: THE BREAKAGE THIS PREVENTS (hex 0.7.6, 8 Dec 2026, gfs_v17 at 60 km): the plateau rule (CORE_FACTOR of the finest)
#: split the 60 km globe's cells near its 12 pentagons into 12 "fine regions", so a plain `woof hex render` (window
#: `mesh`) rendered a 6,700 km North Pacific box in place of the globe, and whole-globe maps were centred on 175 W; the
#: 120 km globe, at 1.23, rendered the whole sphere.
UNIFORM_FACTOR = 1.5
_EARTH_KM = 6371.229


def _unit(lat, lon):
    import numpy as np

    return np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)


def _tangent_km(xyz, lat0: float, lon0: float):
    """East and north (km) of unit vectors on the plane tangent at (lat0, lon0): the orthographic projection."""
    import numpy as np

    east = np.array((-math.sin(lon0), math.cos(lon0), 0.0))
    north = np.array((-math.sin(lat0) * math.cos(lon0), -math.sin(lat0) * math.sin(lon0), math.cos(lat0)))
    return xyz @ east * _EARTH_KM, xyz @ north * _EARTH_KM


def _from_tangent(e_km: float, n_km: float, lat0: float, lon0: float) -> tuple[float, float]:
    """The point (radians) at east/north (km) on the plane tangent at (lat0, lon0), back on the sphere."""
    centre = _unit(lat0, lon0)
    import numpy as np

    east = np.array((-math.sin(lon0), math.cos(lon0), 0.0))
    north = np.array((-math.sin(lat0) * math.cos(lon0), -math.sin(lat0) * math.sin(lon0), math.cos(lat0)))
    x, y = e_km / _EARTH_KM, n_km / _EARTH_KM
    z = math.sqrt(max(0.0, 1.0 - x * x - y * y))
    point = centre * z + east * x + north * y
    return math.asin(max(-1.0, min(1.0, float(point[2])))), math.atan2(float(point[1]), float(point[0]))


def _box(xyz, spacing_km) -> dict[str, float]:
    """The tangent-plane box over unit vectors ``xyz``: its centre (degrees) and its width and height (km)."""
    import numpy as np

    mean = xyz.mean(axis=0)
    mean = mean / max(float(np.linalg.norm(mean)), 1e-12)
    lat0, lon0 = math.asin(max(-1.0, min(1.0, float(mean[2])))), math.atan2(float(mean[1]), float(mean[0]))
    for _ in range(2):  # centre the box on its own extent, not on the cells' mean
        e, n = _tangent_km(xyz, lat0, lon0)
        lat0, lon0 = _from_tangent(0.5 * (float(e.max()) + float(e.min())),
                                   0.5 * (float(n.max()) + float(n.min())), lat0, lon0)
    e, n = _tangent_km(xyz, lat0, lon0)
    pad = float(np.max(spacing_km)) if np.size(spacing_km) else 0.0
    width = 2.0 * float(np.abs(e).max()) + pad
    height = 2.0 * float(np.abs(n).max()) + pad
    return {"lat": math.degrees(lat0), "lon": (math.degrees(lon0) + 540.0) % 360.0 - 180.0,
            "width_km": width, "height_km": height}


def _components(refined, cells_on_cell, n_edges):
    """Labels of the refined cells' connected regions (cells joined through cellsOnCell), -1 elsewhere: each region is
    labelled by its lowest cell index.

    THE COST THIS REMOVES (North America 3 km, 13.4 M cells, products door, 30 Nov 2026): the labels were found by
    passing each cell's lowest label to its neighbours over the whole mesh until nothing moved, one numpy pass of
    13.4 M x 10 gathers per step, as many passes as the refined region is cells across: the door sat over 6 minutes
    on one core before its converter started. scipy's connected components (one linear pass in C) gives the same
    regions; each is then named by its lowest cell, as before, so every window, view and point is unchanged.
    """
    import numpy as np

    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components
    except ImportError:
        return _components_by_passes(refined, cells_on_cell, n_edges)
    refined = np.asarray(refined, dtype=bool)
    count = refined.size
    neighbours = np.asarray(cells_on_cell, dtype=np.int64) - 1
    slots = np.arange(neighbours.shape[1])[None, :] < np.asarray(n_edges)[:, None]
    joined = slots & (neighbours >= 0) & (neighbours < count) & refined[:, None]
    joined &= refined[np.where(joined, neighbours, 0)]
    rows = np.broadcast_to(np.arange(count, dtype=np.int64)[:, None], neighbours.shape)[joined]
    graph = csr_matrix((np.ones(rows.size, dtype=np.int8), (rows, neighbours[joined])), shape=(count, count))
    _, component = connected_components(graph, directed=True, connection='weak')
    # np.unique's first index of each component is its lowest cell.
    _, lowest = np.unique(component, return_index=True)
    return np.where(refined, lowest[component], -1)


def _components_by_passes(refined, cells_on_cell, n_edges):
    """``_components`` without scipy: lowest labels passed between neighbours until nothing moves."""
    import numpy as np

    count = refined.size
    labels = np.where(refined, np.arange(count), count)
    neighbours = np.asarray(cells_on_cell, dtype=np.int64) - 1
    slots = np.arange(neighbours.shape[1])[None, :] < np.asarray(n_edges)[:, None]
    neighbours = np.where(slots & (neighbours >= 0) & (neighbours < count), neighbours, count)
    padded = np.append(labels, count)
    while True:
        padded[:count] = labels
        lowest = np.minimum(labels, padded[neighbours].min(axis=1))
        lowest = np.where(refined, lowest, count)
        # pointer jumping: each label takes its own label's label, so long regions settle in few passes
        for _ in range(4):
            lowest = np.where(refined, lowest[np.minimum(lowest, count - 1)], count)
        if np.array_equal(lowest, labels):
            break
        labels = lowest
    return np.where(refined, labels, -1)


def regions_from_arrays(lat, lon, spacing_km, cells_on_cell, n_edges) -> list[dict[str, Any]]:
    """The fine regions of a mesh given its cells (radians), spacings (km) and connectivity: largest first.

    One entry when the refined cells form one region (or regions close enough to frame as one)."""
    import numpy as np

    spacing_km = np.asarray(spacing_km, dtype=np.float64)
    finest = float(spacing_km.min())
    if float(spacing_km.max()) <= UNIFORM_FACTOR * finest:
        refined = np.ones(spacing_km.shape, dtype=bool)  # quasi-uniform: one region, the whole mesh
    else:
        refined = spacing_km <= CORE_FACTOR * finest
    labels = _components(refined, cells_on_cell, n_edges)
    xyz = _unit(np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64))
    total = int(refined.sum())
    groups = []
    # Each region's cells in ascending order, regions by label: one stable sort, not a scan of the mesh per region.
    inside = np.flatnonzero(labels >= 0)
    order = inside[np.argsort(labels[inside], kind='stable')]
    _, starts = np.unique(labels[order], return_index=True)
    for members in np.split(order, starts[1:]) if order.size else ():
        if members.size < max(MIN_REGION_CELLS, MIN_REGION_SHARE * total) and members.size != total:
            continue
        groups.append(members)
    if not groups:
        groups = [np.flatnonzero(refined)]

    def boxed(members):
        return _box(xyz[members], spacing_km[members])

    def gap_km(a, b):
        """The distance between two boxes' edges, on the plane at their mean latitude."""
        mid = math.radians(0.5 * (a["lat"] + b["lat"]))
        dx = abs((b["lon"] - a["lon"] + 540.0) % 360.0 - 180.0) * math.cos(mid) * _EARTH_KM * math.pi / 180.0
        dy = abs(b["lat"] - a["lat"]) * _EARTH_KM * math.pi / 180.0
        return math.hypot(max(0.0, dx - 0.5 * (a["width_km"] + b["width_km"])),
                          max(0.0, dy - 0.5 * (a["height_km"] + b["height_km"])))

    # Join the closest pair while their edges sit within MERGE_GAP_KM of each other.
    while len(groups) > 1:
        best = None
        boxes = [boxed(g) for g in groups]
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                gap = gap_km(boxes[i], boxes[j])
                if gap <= MERGE_GAP_KM and (best is None or gap < best[0]):
                    best = (gap, i, j)
        if best is None:
            break
        _, i, j = best
        groups[i] = np.concatenate((groups[i], groups[j]))
        del groups[j]
    regions = []
    for members in sorted(groups, key=lambda g: -g.size):
        box = _box(xyz[members], spacing_km[members])
        width = box["width_km"] * (1.0 + 2.0 * MARGIN_FRACTION)
        height = box["height_km"] * (1.0 + 2.0 * MARGIN_FRACTION)
        # The finest cell nearest the box centre: a default point that is on the region's own cells.
        centre = _unit(math.radians(box["lat"]), math.radians(box["lon"]))
        finest_members = members[spacing_km[members] <= 1.25 * float(spacing_km[members].min())]
        nearest = int(finest_members[int(np.argmax(xyz[finest_members] @ centre))])
        regions.append({
            "lat": round(box["lat"], 4), "lon": round(box["lon"], 4),
            "width_km": round(width, 1), "height_km": round(height, 1),
            "cells": int(members.size), "share": round(members.size / max(1, spacing_km.size), 4),
            "finest_km": round(float(spacing_km[members].min()), 3),
            "window": f"region:{box['lat']:.4f},{box['lon']:.4f},{width:.1f},{height:.1f}",
            "centre_cell": {"lat": round(math.degrees(float(lat[nearest])), 4),
                            "lon": round((math.degrees(float(lon[nearest])) + 540.0) % 360.0 - 180.0, 4)},
        })
    return regions


_REGIONS_LOCK = threading.Lock()


@lru_cache(maxsize=8)
def _regions_cached(path: str, size: int, mtime_ns: int) -> tuple:
    import numpy as np
    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF

    with NETCDF, Dataset(path) as grid:
        lat = np.asarray(grid["latCell"][:], dtype=np.float64)
        lon = np.asarray(grid["lonCell"][:], dtype=np.float64)
        area = np.asarray(grid["areaCell"][:], dtype=np.float64)
        cells_on_cell = np.asarray(grid["cellsOnCell"][:])
        n_edges = np.asarray(grid["nEdgesOnCell"][:])
        try:
            radius = float(grid.getncattr("sphere_radius"))
        except AttributeError:
            radius = 1.0
    if not (radius > 0.0):
        radius = 1.0
    spacing_km = np.sqrt(2.0 * (area / (radius * radius)) / math.sqrt(3.0)) * _EARTH_KM
    return tuple(regions_from_arrays(lat, lon, spacing_km, cells_on_cell, n_edges))


#: The resolution spec ``mesh-plan --generate`` writes beside the grid it built.
SPEC_BESIDE_GRID = "resolution-spec.json"


def _shape_centre(shape: dict[str, Any]) -> tuple[float, float] | None:
    """A spec shape's centre (degrees), for matching a mesh region to the spec region that asked for it."""
    kind = shape.get("kind")
    if "center_deg" in shape:
        lat, lon = shape["center_deg"]
        return float(lat), float(lon)
    if kind == "polygon" and shape.get("vertices_deg"):
        xyz = [(math.cos(math.radians(a)) * math.cos(math.radians(b)), math.cos(math.radians(a)) * math.sin(
            math.radians(b)), math.sin(math.radians(a))) for a, b in shape["vertices_deg"]]
        x, y, z = (sum(p[i] for p in xyz) for i in range(3))
        return math.degrees(math.atan2(z, math.hypot(x, y))), math.degrees(math.atan2(y, x))
    if kind == "lat_lon_box":
        try:
            south, north, west, east = (float(shape[k]) for k in ("south_deg", "north_deg", "west_deg", "east_deg"))
        except (KeyError, TypeError, ValueError):
            return None
        east = east + 360.0 if east < west else east
        return 0.5 * (south + north), (0.5 * (west + east) + 540.0) % 360.0 - 180.0
    return None


def _arc_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    a, b = math.radians(lat1), math.radians(lat2)
    c = (math.sin(a) * math.sin(b) + math.cos(a) * math.cos(b) * math.cos(math.radians(lon2 - lon1)))
    return _EARTH_KM * math.acos(max(-1.0, min(1.0, c)))


def spec_order(regions: list[dict[str, Any]], spec: dict[str, Any] | None) -> list[dict[str, Any]]:
    """``regions`` in the order the resolution spec lists the fine zones that asked for them, each with that zone's
    ``name`` when the spec gives one; largest first where there is no spec (or a region no zone matches).

    THE BREAKAGE THIS PREVENTS (render-anywhere item 41, the Cape mesh, 22 Nov 2026): the first and main zoom map of a
    Cape run ("Core zoom", the 3D pack's ``mesh``) was the Southern Ocean box, because it had more cells, and the
    Western Cape the user listed first came second as "Core zoom 2". The order a user lists places in is the
    order they want them; a mesh with no spec beside it keeps the old order."""
    zones = []
    for index, zone in enumerate((spec or {}).get("regions") or []):
        if not isinstance(zone, dict) or not isinstance(zone.get("shape"), dict):
            continue
        centre = _shape_centre(zone["shape"])
        if centre is not None and zone.get("spacing_km") is not None:
            zones.append((index, float(zone["spacing_km"]), centre, zone.get("name")))
    if not zones:
        return regions
    finest = min(z[1] for z in zones)
    fine = [z for z in zones if z[1] <= CORE_FACTOR * finest]

    def matched(region):
        best = min(fine, key=lambda z: _arc_km(region["lat"], region["lon"], *z[2]))
        reach = _arc_km(region["lat"], region["lon"], *best[2])
        return best if reach <= max(region["width_km"], region["height_km"]) else None

    keyed = []
    for rank, region in enumerate(regions):
        zone = matched(region)
        out = dict(region)
        if zone is not None and zone[3]:
            out["name"] = str(zone[3])
        keyed.append(((zone[0] if zone is not None else len(zones) + rank, rank), out))
    return [region for _, region in sorted(keyed, key=lambda item: item[0])]


def mesh_regions(mesh: str | Path | None) -> list[dict[str, Any]] | None:
    """The fine regions of ``mesh``, or None when the mesh cannot be read (the converter decides). They come in the
    order the resolution spec beside the grid lists them (``spec_order``), else largest first."""
    if mesh is None:
        return None
    try:
        stat = os.stat(mesh)
        # Views drawn side by side ask at once: one computes, the rest take its cached answer.
        with _REGIONS_LOCK:
            regions = [dict(r) for r in _regions_cached(str(Path(mesh).resolve()), stat.st_size, stat.st_mtime_ns)]
    except (OSError, KeyError, IndexError, ValueError, ImportError, RuntimeError):
        return None
    spec_path = Path(mesh).resolve().parent / SPEC_BESIDE_GRID
    try:
        import json

        spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.is_file() else None
    except (OSError, ValueError):
        spec = None
    return spec_order(regions, spec if isinstance(spec, dict) else None)


def separate_regions(mesh: str | Path | None) -> list[dict[str, Any]] | None:
    """The fine regions of ``mesh`` when it has two or more far apart (largest first), else None.

    None means the converter's own ``mesh`` window frames the mesh's refinement well (one region, a uniform mesh,
    or a file that cannot be read), and every door keeps it."""
    regions = mesh_regions(mesh)
    return regions if regions is not None and len(regions) > 1 else None


def mesh_window(mesh: str | Path | None) -> tuple[str, str | None]:
    """The converter window the door window ``mesh`` asks for on ``mesh``, with the reason when it is not ``mesh``.

    A mesh with separate fine regions frames its largest; the others are views of their own (products door)."""
    regions = separate_regions(mesh)
    if regions is None:
        return "mesh", None
    first = regions[0]
    return first["window"], (
        f"the mesh has {len(regions)} separate fine regions; 'mesh' frames the first its spec lists, else the "
        f"largest ({first.get('name') + ', ' if first.get('name') else ''}{first['cells']} cells, "
        f"{first['width_km']:.0f} x {first['height_km']:.0f} km at {first['lat']:.2f}, {first['lon']:.2f}), "
        f"not one box over all of them and the coarse cells between")
