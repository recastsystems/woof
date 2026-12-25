"""The kept store of a hex run: the record every map and layer of it is redrawn from.

A hex run writes its fields on the mesh's own cells, and every picture of it is a resample of those cells onto a
grid. The store keeps that resample, hour by hour, so any map, any layer and any bare globe frame can be drawn again
after the raw history files are gone, with no model re-run (``woof hex redraw``).

Layout, under the delivered tree (``<out>/<case>/store/``; plain files, nothing hidden but the per-call work folder):

``index.json``
    the run's index (``gpuwm-hex.store-index/v1``): the run, the mesh, the converter and renderer that wrote the
    store (paths and sha256), every view with its window, grid, spacing, box and the part of the box it holds, the
    hours stored for each view, the planes and pressure-level volumes each view holds, and what was not kept.
``receipts/<view>.jsonl``
    one line an hour and view: the history it came from, the seconds and bytes, the planes written, refusals.
``<view>/``
    a plain rw-store root, as the renderer writes it: ``<model>/<run>/run.json``, ``grid.rwg`` and one ``fNNN.rws``
    an hour, plus ``import.json`` (the renderer's saved import, which ``rw_wrfbatch --from-import`` draws from) and
    ``overlays.json`` (the map's latitude-longitude graticule).

The views come from the mesh, never from a hand list (:func:`plan_views`): the whole globe at the mesh's background
spacing, and one regular latitude-longitude grid per spacing tier of the mesh, each over the cells at or below that
tier's spacing at the spacing of the finest cells it adds, with a margin of four points. Fields reach every view by
the converter's cells remap (``--remap cells``: every grid point holds the value of the mesh cell it falls in, as the
model wrote it, but for the model-level winds, which come in linear on the mesh's own triangles so that the
vorticity taken from them is smooth), with the converter's ``record`` field set: every row the ``full`` render frame
writes, plus every other plane the history and its diag stream carry, as itself. ``mesh-cells.bin`` beside the index
holds the mesh's cell centres and spacings, so a map or a data tile can be drawn cell for cell from the store alone
(``woof hex tiles``).

THE BREAKAGE THE CELLS REMAP PREVENTS (18Z live cycle, 24 Nov 2026): the store was kept with the interpolating
``product`` remap, so a 2.25 km cell's value was blended with its neighbours' on the 1.86 km grids before anything
was drawn, and no map or tile made from the store could show the mesh's cells again. A store kept before this keeps
the remap its index names, so its hours stay alike.

THE BREAKAGE THIS PREVENTS (store-is-the-record ground, 23 Nov 2026): every route from a hex run to its pictures
either wrote the store in a scratch folder and deleted it once the maps were drawn (the product door) or never wrote
one; a 2.25 km run's 18Z live cycle and its California 7-day run had no store at all, so every new view of them
needed the raw files on a machine that was about to be ended.

The ECAPE family and the other heavy products are not imported (they about double an hour's import); ``--heavy``
asks for them by name.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import forecast_area, render_door, step_watch

SCHEMA = "gpuwm-hex.store-index/v1"
RECEIPT_SCHEMA = "gpuwm-hex.store-receipt/v1"
STORE_FOLDER = "store"
#: Points of margin round every tier grid: the renderer differences neighbours (vorticity, shear, gradients) and
#: takes a one-sided difference on a grid's outer row, so a grid reaches this far past the cells it holds.
MARGIN_POINTS = 4
#: A tier is the cells at or below this factor times the tier before it, starting from the mesh's finest plateau.
TIER_STEP = 2.0
#: The finest tier's plateau: within this factor of the mesh's finest spacing (as woof.hex.fine_regions).
CORE_FACTOR = 1.25
#: The converter's ceiling on a latitude-longitude window's side (rw-mpas window.rs MESH_FOCUS_MAX_POINTS_PER_SIDE).
SIDE_LIMIT = 2000
#: The store's ceiling on one grid (rustwx-core MAX_GRID_CELLS).
POINT_LIMIT = 25_000_000
#: A connected patch of a tier smaller than this is a stray cell of a transition, not a region of its own.
MIN_TIER_CELLS = 40
_EARTH_KM = 6371.229
_KM_PER_DEG = _EARTH_KM * math.pi / 180.0
#: The run key of every hour of one store (rw_wrfbatch RUSTWX_INCREMENTAL_RUN): one rw-store run per view.
RUN_KEY = "record"
INCREMENTAL_ENV = "RUSTWX_INCREMENTAL_IMPORT"
INCREMENTAL_RUN_ENV = "RUSTWX_INCREMENTAL_RUN"
#: How a new store's views take the mesh's fields (rw_mpas_convert --remap): each cell's own value.
STORE_REMAP = "cells"
#: The remaps a new store may be started with: ``cells`` unless ``product`` (the interpolating one) is asked for by name.
STORE_REMAPS = ("cells", "product")
#: The mesh's cell-centre file for the globe, kept with every store (woof.hex.mesh_centres).
CELL_FILE = "cells.wcc"
#: The mesh's cell centres and spacings, beside the index (read by rw-wxtiles texmap.rs MeshCells::load).
MESH_CELLS_FILE = "mesh-cells.bin"
MESH_CELLS_MAGIC = b"RWCELLS1"
_VIEW_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
#: What a store keeps of each hour (rw_wrfbatch ``--keep-profile``, one row each of the importer's keep-profile
#: table): ``globe`` is every plane the globe's tiles, its soundings and the product recipes it draws read, plus the
#: model's own planes; ``all`` is every plane the importer can make (every store before 27 Nov 2026). Neither holds
#: the ECAPE family: only ``--heavy`` imports it. ``--record-all`` keeps ``all``.
KEEP_PROFILES = ("globe", "all")
#: The default profile, where the importer can keep it (``--keep-profile globe`` and ``--keep-planes``, the importer
#: of the globe-keep close build); an importer that cannot is kept with ``all``, said in one line and in the index.
#: THE BREAKAGE THE FALL-BACK PREVENTS (globe-keep values check, 27 Nov 2026): the release's pinned importer
#: (engine-bridges.json, 5bf7ed8c) predates keep profiles, so a default that refused it kept no store and made no globe
#: on an installed hex. ``all`` holds every plane ``globe`` holds, value for value, so the globe is the same; only the
#: keep is slower. Asked for by name (``--keep-profile globe`` in a caller), the profile is still refused by name.
DEFAULT_KEEP_PROFILE = "globe"
#: How a view-hour is kept. ``views-all`` (the default): every view of an hour is converted by one
#: ``rw_mpas_convert --views`` call from one read of the history, and each view imports its own frame. ``frame``: each
#: view's own CDF5 frame is converted by a call of its own (the route every store before 27 Nov 2026 was kept by, a
#: proof mode for one release). The two give the same frames variable for variable and the same store bytes (globe-keep
#: BUILD-A.md). ``keep`` (``rw_wrfbatch keep-hour``, no work frame) is refused by name until the engine carries it.
KEEP_ROUTES = ("frame", "views-all", "keep")
#: The default route, where the converter takes ``--views`` (else ``frame``, said in one line: the same frames and the
#: same store bytes, one converter call a view). The same breakage as the profile's fall-back: the release's pinned
#: converter (f717cd5e) predates ``--views``. ``--keep-route views-all`` asked by name is refused on such a converter.
DEFAULT_KEEP_ROUTE = "views-all"
#: The file naming a store work folder's keep (host and pid), so a later keep removes the folder once that keep is gone.
WORK_OWNER = "owner.json"
_SPEAKS: dict[tuple[str, str], bool] = {}
_SPEAKS_LOCK = threading.Lock()
#: A view's import is started only while the host keeps this much memory free beside every import already running
#: (WOOF_HEX_KEEP_HEADROOM_GIB). An import's peak is taken as its own last peak in this keep, or before its first
#: one as IMPORT_BYTES_PER_POINT a grid point (60 km globe view, 405,900 points: 6.0 GB; the variable mesh's 9.3 km
#: tier, 604,955 points: 10.2 GB; globe keep profile, 27 Nov 2026) plus IMPORT_BYTES_BASE.
KEEP_HEADROOM_BYTES = int(float(os.environ.get("WOOF_HEX_KEEP_HEADROOM_GIB") or 8) * 2**30)
IMPORT_BYTES_PER_POINT = 17_000
IMPORT_BYTES_BASE = 512 * 2**20


class StoreError(RuntimeError):
    """A store request refused, in one line that names what is missing."""


def importer_takes(renderer_exe: Path, flag: str, value: str) -> bool:
    """Whether ``renderer_exe`` (rw_wrfbatch) takes ``flag value``: it parses its options in order and answers
    ``--abi`` with its contract line (exit 0) once every option before it was understood, and stops at an option it
    does not know (exit 2, "unknown option"). Asked once per build."""

    exe = Path(renderer_exe)
    with _SPEAKS_LOCK:
        return _importer_takes(exe, flag, value)


def _importer_takes(exe: Path, flag: str, value: str) -> bool:
    key = (str(exe), f"{flag} {value} {render_door.sha256_file(exe) if exe.is_file() else ''}")
    if key not in _SPEAKS:
        try:
            done = subprocess.run([str(exe), flag, value, "--abi"], capture_output=True, text=True, errors="replace",
                                  timeout=60)
            _SPEAKS[key] = done.returncode == 0 and done.stdout.startswith("gpuwm-rw-wrfbatch")
        except (OSError, subprocess.SubprocessError):
            _SPEAKS[key] = False
    return _SPEAKS[key]


def importer_keeps_globe(renderer_exe: Path) -> bool:
    """Whether ``renderer_exe`` keeps the ``globe`` profile with hex's own reader planes beside it
    (``--keep-profile globe`` and ``--keep-planes``): an importer with the profile alone would drop the planes of
    hex's own ``var:`` maps (:func:`reader_planes`)."""

    return (importer_takes(renderer_exe, "--keep-profile", "globe")
            and importer_takes(renderer_exe, "--keep-planes", "wrf_snow_level_ft"))


def reader_planes(forecast_dir: Path | None = None) -> list[str]:
    """The planes hex's own doors draw from a store that the renderer's catalog does not name: the products door's
    ``var:`` maps (the default lists' precipitation type, and ``REGIME_PRODUCTS``: the snow level on high ground, sea
    ice, the sea surface) and a chemistry run's
    species planes (``chem_transport.product_slugs``). The importer keeps them beside the ``globe`` profile
    (``--keep-planes``); read from those tables, so a ``var:`` map added to either is kept with no edit here. None of
    the heavy family, ever.

    THE BREAKAGE THIS PREVENTS (globe-keep values check, 27 Nov 2026): the ``globe`` profile alone left out
    ``wrf_snow_level_ft``, and ``woof hex redraw`` refused the high-ground ``var:wrf_snow_level_ft`` map the products
    door offers ("the store's global view holds no plane wrf_snow_level_ft")."""

    from . import products_door

    slugs = [slug for _why, _test, maps in products_door.REGIME_PRODUCTS for slug in maps]
    slugs += [slug for products in products_door.view_product_lists(()) for slug in products]
    if forecast_dir is not None:
        try:
            from . import chem_transport

            slugs += list(chem_transport.product_slugs(forecast_dir))
        except (ImportError, OSError, ValueError, TypeError, KeyError):
            pass  # a run with no readable chemistry receipt has no species maps to keep
    return sorted({slug[4:] for slug in slugs if slug.startswith("var:") and not is_heavy_plane(slug[4:])})


def converter_takes_views(convert_exe: Path) -> bool:
    """Whether ``convert_exe`` (rw_mpas_convert) converts a store plan's views from one read of the history: its
    ``--abi`` line lists ``--views`` and ``--plan``. Asked once per build."""

    exe = Path(convert_exe)
    with _SPEAKS_LOCK:
        return _converter_takes_views(exe)


def _converter_takes_views(exe: Path) -> bool:
    key = (str(exe), f"--views {render_door.sha256_file(exe) if exe.is_file() else ''}")
    if key not in _SPEAKS:
        try:
            done = subprocess.run([str(exe), "--abi"], capture_output=True, text=True, errors="replace", timeout=60)
            _SPEAKS[key] = (done.returncode == 0 and "\t--views all" in done.stdout
                            and "\t--plan FILE" in done.stdout)
        except (OSError, subprocess.SubprocessError):
            _SPEAKS[key] = False
    return _SPEAKS[key]


# --------------------------------------------------------------------------------------------------- the views


#: Grid spacings are whole numbers of this many degrees, so every window bound is an exact short decimal and the
#: converter's check that a spacing partitions its bounds (to 1e-9 degrees) holds.
_UNIT = 1e-4
#: The globe's spacings: each divides 180 and 360 into whole numbers of points.
_GLOBE_SPACINGS = (1.0, 0.9, 0.75, 0.72, 0.6, 0.5, 0.45, 0.4, 0.375, 0.36, 0.3, 0.25, 0.24, 0.2, 0.18, 0.15, 0.125,
                   0.12, 0.1, 0.09, 0.08, 0.075, 0.072, 0.06, 0.05, 0.045, 0.04, 0.036, 0.03, 0.025, 0.024, 0.02)


def _units(km: float) -> int:
    """A spacing of ``km`` as whole units of :data:`_UNIT` degrees, rounded down (finer, never coarser)."""

    return max(1, int(math.floor(km / _KM_PER_DEG / _UNIT + 1e-9)))


def _spacing_text(km: float) -> str:
    """``2p3km``: the spacing as a view name takes it."""

    text = f"{km:.1f}" if km < 10 else f"{km:.0f}"
    return text.replace(".", "p") + "km"


def _lon_interval(lon_deg) -> tuple[float, float]:
    """The shortest longitude interval that holds every value (west, east with east > west, east - west < 360)."""

    import numpy as np

    values = np.sort(np.mod(np.asarray(lon_deg, dtype=np.float64) + 180.0, 360.0) - 180.0)
    if values.size == 1:
        return float(values[0]), float(values[0])
    gaps = np.diff(np.concatenate((values, values[:1] + 360.0)))
    widest = int(np.argmax(gaps))
    west = float(values[(widest + 1) % values.size])
    east = float(values[widest])
    if east < west:
        east += 360.0
    return west, east


def _grid_window(south: float, north: float, west: float, east: float, units: int) -> dict:
    """A latitude-longitude window that holds the box, its bounds whole multiples of a spacing of ``units`` x
    :data:`_UNIT` degrees, as the converter takes it (``latlon:S,N,W,E,D``), with its point counts."""

    step = units * _UNIT
    k_south = max(int(math.ceil(-90.0 / step - 1e-9)), int(math.floor(south / step + 1e-9)))
    k_north = min(int(math.floor(90.0 / step + 1e-9)), int(math.ceil(north / step - 1e-9)))
    k_north = max(k_north, k_south + 1)
    k_west = int(math.floor(west / step + 1e-9))
    k_east = max(int(math.ceil(east / step - 1e-9)), k_west + 1)
    whole = int(round(360.0 / step))
    if k_east - k_west >= whole:
        k_east = k_west + whole - 1

    def deg(k: int) -> float:
        return round(k * units * _UNIT, 4)  # an exact short decimal

    south, north, west, east = deg(k_south), deg(k_north), deg(k_west), deg(k_east)
    nx, ny = k_east - k_west + 1, k_north - k_south + 1
    return {"south": south, "north": north, "west": west, "east": east, "spacing_deg": round(step, 4),
            "units": units, "nx": nx, "ny": ny, "points": nx * ny,
            "window": f"latlon:{south:.4f},{north:.4f},{west:.4f},{east:.4f},{step:.4f}"}


def _view_points_cap() -> int | None:
    """WOOF_HEX_KEEP_VIEW_POINTS: the most points one view's window may hold (a whole number of 10,000 or more), or
    None (unset: windows are cut only at the converter's side limit)."""

    text = os.environ.get("WOOF_HEX_KEEP_VIEW_POINTS", "").strip()
    if not text:
        return None
    try:
        value = int(text.replace(",", "").replace("_", ""))
    except ValueError as error:
        raise StoreError(f"WOOF_HEX_KEEP_VIEW_POINTS={text!r} is not a whole number") from error
    if value < 10_000:
        raise StoreError(f"WOOF_HEX_KEEP_VIEW_POINTS={value} is under 10,000 points a view")
    return value


def _tiles(grid: dict, margin_deg: float) -> list[dict]:
    """``grid`` cut into windows the converter takes (at most SIDE_LIMIT points a side), each overlapping the next by
    the margin; one tile when it fits."""

    units = grid["units"]
    nx, ny = grid["nx"], grid["ny"]
    cols = max(1, math.ceil(nx / (SIDE_LIMIT - 2 * MARGIN_POINTS)))
    rows = max(1, math.ceil(ny / (SIDE_LIMIT - 2 * MARGIN_POINTS)))
    # WOOF_HEX_KEEP_VIEW_POINTS: cut further until each window holds at most this many points (unset: no cap, as
    # before). THE BREAKAGE THIS PREVENTS (20 km L127 globe, 27 Nov 2026): one 1449 x 1441 window x 127 levels took
    # its import past 40 GB and was ended by memory; the import's memory goes with the window's points.
    cap = _view_points_cap()
    while cap and math.ceil(nx / cols) * math.ceil(ny / rows) > cap:
        if math.ceil(nx / cols) >= math.ceil(ny / rows):
            cols += 1
        else:
            rows += 1
    if cols == 1 and rows == 1:
        return [dict(grid, inside=[grid["west"], grid["east"], grid["south"], grid["north"]])]
    out = []
    width = (grid["east"] - grid["west"]) / cols
    height = (grid["north"] - grid["south"]) / rows
    for r in range(rows):
        for c in range(cols):
            w0 = grid["west"] + c * width
            s0 = grid["south"] + r * height
            tile = _grid_window(max(-90.0, s0 - margin_deg), min(90.0, s0 + height + margin_deg),
                                w0 - margin_deg, w0 + width + margin_deg, units)
            tile["inside"] = [round(w0, 6), round(w0 + width, 6), round(s0, 6), round(s0 + height, 6)]
            out.append(tile)
    return out


def plan_from_arrays(lat_rad, lon_rad, spacing_km, cells_on_cell, n_edges, *, limited_area: bool = False) -> dict:
    """The store's views of a mesh given its cells (radians), spacings (km) and connectivity.

    Returns ``{"views": [...], "finest_km", "background_km", "tiers": [...], "notes": [...]}``; each view names its
    converter window, its grid and the part of its box it holds (``inside``, W,E,S,N), coarsest first, so a reader
    takes a point from the last view whose ``inside`` holds it."""

    import numpy as np

    from .fine_regions import _components

    spacing_km = np.asarray(spacing_km, dtype=np.float64)
    lat_deg = np.degrees(np.asarray(lat_rad, dtype=np.float64))
    lon_deg = np.mod(np.degrees(np.asarray(lon_rad, dtype=np.float64)) + 180.0, 360.0) - 180.0
    finest = float(spacing_km.min())
    background = float(np.percentile(spacing_km, 99.0))
    notes: list[str] = []
    views: list[dict] = []
    tiers: list[dict] = []

    def add(name: str, grid: dict, role: str, **extra) -> None:
        margin_deg = MARGIN_POINTS * grid["spacing_deg"]
        cut = _tiles(grid, margin_deg)
        for index, tile in enumerate(cut, start=1):
            view = name if len(cut) == 1 else f"{name}-{index}"
            if tile["points"] > POINT_LIMIT:
                raise StoreError(f"view {view} would hold {tile['points']:,} points, over the store's "
                                 f"{POINT_LIMIT:,} a grid")
            views.append({"name": view, "role": role, "spacing_km": round(grid["spacing_deg"] * _KM_PER_DEG, 3),
                          "margin_points": MARGIN_POINTS, **tile, **extra})
        if len(cut) > 1:
            notes.append(f"{name}: {grid['nx']} x {grid['ny']} points is over the converter's {SIDE_LIMIT} a side, "
                         f"so it is kept as {len(cut)} overlapping tiles")

    if not limited_area:
        # The whole globe at the background spacing or finer, on a spacing that divides 180 and 360.
        d = next((x for x in _GLOBE_SPACINGS if x <= background / _KM_PER_DEG + 1e-9), _GLOBE_SPACINGS[-1])
        units = int(round(d / _UNIT))
        globe = _grid_window(-90.0, 90.0, -180.0, 180.0 - d, units)
        add("global", globe, "globe", wraps=True)
    if limited_area:
        west, east = _lon_interval(lon_deg)
        units = _units(finest)
        pad = MARGIN_POINTS * units * _UNIT
        grid = _grid_window(float(lat_deg.min()) - pad, float(lat_deg.max()) + pad, west - pad, east + pad, units)
        add("domain", grid, "domain", cells=int(spacing_km.size), finest_km=round(finest, 3))
        return {"views": views, "finest_km": round(finest, 3), "background_km": round(background, 3),
                "tiers": tiers, "notes": notes}
    if background / finest < CORE_FACTOR * 1.2:
        notes.append(f"uniform mesh ({finest:.1f}-{background:.1f} km): the globe is its only view")
        _cover_every_cell(views, lat_deg, lon_deg, spacing_km, cells_on_cell, n_edges, notes, add)
        views.sort(key=lambda v: -v["spacing_deg"])
        return {"views": views, "finest_km": round(finest, 3), "background_km": round(background, 3),
                "tiers": tiers, "notes": notes, "coverage": _coverage(views, lat_deg, lon_deg, spacing_km)}
    thresholds = []
    t = CORE_FACTOR * finest
    while t < background / CORE_FACTOR:
        thresholds.append(t)
        t *= TIER_STEP
    previous = 0.0
    for threshold in thresholds:
        held = spacing_km <= threshold
        band = held & (spacing_km > previous)
        labels = _components(held, cells_on_cell, n_edges)
        groups = []
        for label in np.unique(labels[labels >= 0]):
            members = np.flatnonzero(labels == label)
            if members.size >= MIN_TIER_CELLS or members.size == int(held.sum()):
                groups.append(members)
        # The tier's grid samples the finest cells it adds (its band) at their own spacing.
        for number, members in enumerate(sorted(groups, key=lambda g: -g.size), start=1):
            in_band = members[band[members]]
            grid_km = float(spacing_km[in_band].min()) if in_band.size else float(spacing_km[members].min())
            units = _units(grid_km)
            pad = MARGIN_POINTS * units * _UNIT + float(spacing_km[members].max()) / _KM_PER_DEG
            west, east = _lon_interval(lon_deg[members])
            grid = _grid_window(float(lat_deg[members].min()) - pad, float(lat_deg[members].max()) + pad,
                                west - pad, east + pad, units)
            name = f"tier-{_spacing_text(grid_km)}" + (f"-{number}" if len(groups) > 1 else "")
            if any(v["window"] == grid["window"] for v in views):
                continue
            tiers.append({"name": name, "cells_at_or_below_km": round(threshold, 3), "cells": int(members.size),
                          "grid_km": round(grid_km, 3)})
            add(name, grid, "tier", cells=int(members.size), cells_at_or_below_km=round(threshold, 3))
        previous = threshold
    _cover_every_cell(views, lat_deg, lon_deg, spacing_km, cells_on_cell, n_edges, notes, add)
    # Coarsest first: a reader takes a point from the last view whose box holds it, the finest.
    views.sort(key=lambda v: -v["spacing_deg"])
    return {"views": views, "finest_km": round(finest, 3), "background_km": round(background, 3),
            "tiers": tiers, "notes": notes, "coverage": _coverage(views, lat_deg, lon_deg, spacing_km)}


#: A cell is read at its own resolution when the view it is read from (the reader rule: the finest view whose box
#: holds it) is at most this factor coarser than the cell.
COVER_FACTOR = 1.1
#: More fill views than this and the globe itself is made finer instead.
MAX_FILL_VIEWS = 12
#: When more than this share of the cells is read too coarsely (a nearly uniform mesh), the globe is made finer.
REFINE_GLOBE_SHARE = 0.25


def _held_by(view: dict, lat_deg, lon_deg):
    import numpy as np

    w, e, s, n = view["inside"]
    if e - w >= 359.0:
        return (lat_deg >= s) & (lat_deg <= n)
    return (lat_deg >= s) & (lat_deg <= n) & (w + np.mod(lon_deg - w, 360.0) <= e)


def _read_spacing(views: list[dict], lat_deg, lon_deg):
    """The spacing (km, along the meridian: a latitude-longitude grid is coarsest that way) each cell is read at by
    the reader rule; NaN where no view holds it."""

    import numpy as np

    out = np.full(lat_deg.shape, np.nan)
    for view in sorted(views, key=lambda v: v["spacing_deg"]):  # finest first: the first that holds a cell reads it
        free = np.isnan(out) & _held_by(view, lat_deg, lon_deg)
        out[free] = view["spacing_deg"] * _KM_PER_DEG
    return out


def _coverage(views: list[dict], lat_deg, lon_deg, spacing_km) -> dict:
    import numpy as np

    ratio = _read_spacing(views, lat_deg, lon_deg) / spacing_km
    held = np.isfinite(ratio)
    worst = float(np.nanmax(ratio)) if held.any() else None
    return {"cells": int(ratio.size), "cells_held": int(held.sum()),
            "cells_read_coarser_than_factor": int((ratio > COVER_FACTOR).sum()), "factor": COVER_FACTOR,
            "worst_ratio": round(worst, 3) if worst is not None else None}


def _cover_every_cell(views, lat_deg, lon_deg, spacing_km, cells_on_cell, n_edges, notes, add) -> None:
    """Add views until every cell is read at its own resolution (:data:`COVER_FACTOR`): a fill view for each
    connected patch of cells the tiers leave to a coarser grid (a patch too small to be a tier, the transition rings
    between tiers, the cells near a pole on the globe's grid), at the spacing of its finest cell; or, when that would
    take more than :data:`MAX_FILL_VIEWS` views or most of the mesh is read too coarsely, a finer globe.

    THE BREAKAGE THIS PREVENTS (store-is-the-record proof, 24 Nov 2026): 2,759 cells of the 18Z live mesh (up to 2.24x,
    a 49.7 km cell at 89.9 N read from the 111 km globe) and 1,814 of the California mesh (up to 1.47x) were kept only
    on a grid coarser than the cells, so the store lost what the mesh had there."""

    import numpy as np

    from .fine_regions import _components

    for _round in range(4):
        ratio = _read_spacing(views, lat_deg, lon_deg) / spacing_km
        coarse = ~(ratio <= COVER_FACTOR)  # NaN (held by no view) counts as coarse
        if not coarse.any():
            return
        globes = [v for v in views if v.get("role") == "globe"]
        labels = _components(coarse, cells_on_cell, n_edges)
        groups = [np.flatnonzero(labels == label) for label in np.unique(labels[labels >= 0])]
        # Thousands of stray patches are a globe question, not a views question (and would take long to join).
        boxes = (_merged_boxes(groups, lat_deg, lon_deg, spacing_km) if len(groups) <= 20 * MAX_FILL_VIEWS
                 else groups)
        want = float(spacing_km[coarse].min()) / _KM_PER_DEG
        d = next((x for x in _GLOBE_SPACINGS if x <= want + 1e-9), _GLOBE_SPACINGS[-1])
        refine_cost = (round(360.0 / d) * (round(180.0 / d) + 1) - sum(v["points"] for v in globes)) if globes else None
        fill_cost = sum(_fill_points(members, lat_deg, lon_deg, spacing_km) + FILL_VIEW_OVERHEAD_POINTS
                        for members in boxes) if len(boxes) <= MAX_FILL_VIEWS else None
        # The cheaper of a finer globe and the fill views, counting each view's fixed cost an hour (a converter and an
        # import start): on a quasi-uniform 120 km mesh seven 12 x 12 fill views cost more than a 0.9-degree globe.
        if globes and (fill_cost is None or coarse.mean() > REFINE_GLOBE_SHARE or refine_cost <= fill_cost):
            if d >= min(v["spacing_deg"] for v in globes):
                break
            for old in globes:
                views.remove(old)
            units = int(round(d / _UNIT))
            add("global", _grid_window(-90.0, 90.0, -180.0, 180.0 - d, units), "globe", wraps=True)
            notes.append(f"the globe is kept at {d} degrees, not at the mesh's background spacing: "
                         f"{int(coarse.sum()):,} cells in {len(boxes)} patches outside the tiers are finer than that")
            continue
        for number, members in enumerate(boxes, start=1):
            grid_km = float(spacing_km[members].min())
            units = _units(grid_km)
            if float(np.abs(lat_deg[members]).max()) > 90.0 - 2.0 * units * _UNIT:
                # A grid's rows are whole steps from the equator, so a pole is a row only for a step that divides 90:
                # a patch at the pole takes the globe's spacings (89.9 N was beyond a 0.4465-degree grid's last row).
                d = next((x for x in _GLOBE_SPACINGS if x <= grid_km / _KM_PER_DEG + 1e-9), _GLOBE_SPACINGS[-1])
                units = int(round(d / _UNIT))
            pad = MARGIN_POINTS * units * _UNIT + float(spacing_km[members].max()) / _KM_PER_DEG
            west, east = _lon_interval(lon_deg[members])
            if east - west > 300.0:  # a patch round a pole: every longitude
                west, east = -180.0, 180.0 - units * _UNIT
            grid = _grid_window(float(lat_deg[members].min()) - pad, float(lat_deg[members].max()) + pad,
                                west - pad, east + pad, units)
            name = f"fill-{_spacing_text(grid_km)}-{_round + 1}-{number}"
            add(name, grid, "fill", cells=int(members.size))
        notes.append(f"{len(boxes)} fill views for {int(coarse.sum()):,} cells the tiers left to a coarser grid")
    ratio = _read_spacing(views, lat_deg, lon_deg) / spacing_km
    left = int((~(ratio <= COVER_FACTOR)).sum())
    if left:
        notes.append(f"{left:,} cells are still read from a grid more than {COVER_FACTOR}x coarser than they are "
                     f"(worst {float(np.nanmax(ratio)):.2f}x)")


#: What one more view costs an hour beyond its points (a converter and an import start), in grid points.
FILL_VIEW_OVERHEAD_POINTS = 250_000


def _fill_points(members, lat_deg, lon_deg, spacing_km) -> int:
    """The points of the fill view a patch would get (its box at its finest cell's spacing, with the margin)."""

    step = _units(float(spacing_km[members].min())) * _UNIT
    pad = MARGIN_POINTS * step + float(spacing_km[members].max()) / _KM_PER_DEG
    west, east = _lon_interval(lon_deg[members])
    if east - west > 300.0:
        west, east = -180.0, 180.0
    rows = (min(90.0, float(lat_deg[members].max()) + pad) - max(-90.0, float(lat_deg[members].min()) - pad)) / step
    return int((rows + 1) * ((east - west + 2 * pad) / step + 1))


def _merged_boxes(groups, lat_deg, lon_deg, spacing_km) -> list:
    """The patches, joined while their boxes (padded by their coarsest cell) overlap: one view a cluster."""

    import numpy as np

    items = []
    for members in groups:
        pad = float(spacing_km[members].max()) / _KM_PER_DEG * 2.0
        west, east = _lon_interval(lon_deg[members])
        items.append([members, float(lat_deg[members].min()) - pad, float(lat_deg[members].max()) + pad,
                      west - pad, east + pad])
    merged = True
    while merged and len(items) > 1:
        merged = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                if a[2] < b[1] or b[2] < a[1]:
                    continue
                if not _overlaps([a[3], a[4], a[1], a[2]], [b[3], b[4], b[1], b[2]]):
                    continue
                members = np.concatenate((a[0], b[0]))
                pad = float(spacing_km[members].max()) / _KM_PER_DEG * 2.0
                west, east = _lon_interval(lon_deg[members])
                items[i] = [members, float(lat_deg[members].min()) - pad, float(lat_deg[members].max()) + pad,
                            west - pad, east + pad]
                del items[j]
                merged = True
                break
            if merged:
                break
    return [item[0] for item in items]


def plan_views(mesh: Path, *, limited_area: bool | None = None) -> dict:
    """The store's views of ``mesh`` (:func:`plan_from_arrays`), read from its grid file."""

    import numpy as np
    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF

    with NETCDF, Dataset(str(mesh)) as grid:
        lat = np.asarray(grid["latCell"][:], dtype=np.float64)
        lon = np.asarray(grid["lonCell"][:], dtype=np.float64)
        area = np.asarray(grid["areaCell"][:], dtype=np.float64)
        cells_on_cell = np.asarray(grid["cellsOnCell"][:])
        n_edges = np.asarray(grid["nEdgesOnCell"][:])
        try:
            radius = float(grid.getncattr("sphere_radius"))
        except AttributeError:
            radius = 1.0
        if limited_area is None:
            limited_area = "bdyMaskCell" in grid.variables and bool(np.asarray(grid["bdyMaskCell"][:]).any())
    if not (radius > 0.0):
        radius = 1.0
    spacing_km = np.sqrt(2.0 * (area / (radius * radius)) / math.sqrt(3.0)) * _EARTH_KM
    plan = plan_from_arrays(lat, lon, spacing_km, cells_on_cell, n_edges, limited_area=limited_area)
    plan["cells"] = int(lat.size)
    return plan


def mesh_cells_bytes(lat_deg, lon_deg, spacing_km) -> bytes:
    """``mesh-cells.bin``: ``RWCELLS1``, the cell count (u64), the latitudes then the longitudes (f64 degrees), the
    spacings (f32 km), little endian (rw-wxtiles texmap.rs ``MESH_CELLS_MAGIC``)."""

    import numpy as np

    lat = np.ascontiguousarray(lat_deg, dtype="<f8")
    lon = np.ascontiguousarray(lon_deg, dtype="<f8")
    spacing = np.ascontiguousarray(spacing_km, dtype="<f4")
    if not (lat.shape == lon.shape == spacing.shape and lat.ndim == 1):
        raise StoreError("mesh cells: latitude, longitude and spacing differ in length")
    return MESH_CELLS_MAGIC + np.array([lat.size], dtype="<u8").tobytes() + lat.tobytes() + lon.tobytes() + spacing.tobytes()


def write_mesh_cells(mesh: Path, path: Path) -> Path:
    """The mesh's cell centres (degrees) and spacings (km, as :func:`plan_views` takes them) into ``path``, whole or
    not at all: about 20 bytes a cell (14 MB for the 706k-cell live mesh)."""

    import numpy as np
    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF

    with NETCDF, Dataset(str(mesh)) as grid:
        lat = np.degrees(np.asarray(grid["latCell"][:], dtype=np.float64))
        lon = np.mod(np.degrees(np.asarray(grid["lonCell"][:], dtype=np.float64)) + 180.0, 360.0) - 180.0
        area = np.asarray(grid["areaCell"][:], dtype=np.float64)
        try:
            radius = float(grid.getncattr("sphere_radius"))
        except AttributeError:
            radius = 1.0
    if not (radius > 0.0):
        radius = 1.0
    spacing_km = np.sqrt(2.0 * (area / (radius * radius)) / math.sqrt(3.0)) * _EARTH_KM
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(mesh_cells_bytes(lat, lon, spacing_km))
    os.replace(tmp, path)
    return path


# --------------------------------------------------------------------------------------------- the store files


def store_root(out_case: Path) -> Path:
    return Path(out_case) / STORE_FOLDER


def plain_views(path: Path) -> list[Path]:
    """The views of a plain store folder (no index.json): each sub-folder that is an rw-store root holding one run."""

    path = Path(path)
    if not path.is_dir():
        return []
    return sorted(child for child in path.iterdir()
                  if child.is_dir() and not child.name.startswith(".") and any(child.glob("*/*/run.json")))


def plain_index(path: Path) -> dict:
    """An index for a plain store folder written by another route (a folder of rw-store roots, one a view, with no
    index.json): its views, hours and planes from each run's own run.json. Bare frames need a view's box, which such a
    store does not record, so only maps are drawn from it."""

    views = []
    rows = {}
    for view_root in plain_views(path):
        contents = view_contents(view_root)
        views.append({"name": view_root.name, "role": "plain", "window": None, "inside": None,
                      "nx": contents.get("nx"), "ny": contents.get("ny"), "spacing_km": None})
        rows[view_root.name] = contents
    if not views:
        raise StoreError(f"{path} holds no rw-store run (no <view>/<model>/<run>/run.json)")
    # The run start is in every local run's name (local_YYYYMMDDHHMMSS_...), as the renderer names it.
    start = None
    for row in rows.values():
        match = re.match(r"local_(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})_", str(row.get("run") or ""))
        if match:
            y, mo, d, h, mi, se = match.groups()
            start = f"{y}-{mo}-{d}_{h}:{mi}:{se}"
            break
    return {"schema": SCHEMA, "case": path.name, "simulation_start": start, "label": "hex", "plan": {"views": views},
            "renderer": {}, "views": rows, "not_kept": [], "plain": True,
            "bytes": sum(int(r.get("bytes") or 0) for r in rows.values())}


def _saved_import_for(view_root: Path, work: Path) -> Path:
    """The view's saved import (rw_wrfbatch --from-import): its own import.json, or for a plain store one made from
    its run.json in ``work`` (the store itself is not written)."""

    own = Path(view_root) / "import.json"
    if own.is_file():
        return own
    found = _run_manifest(view_root)
    if found is None:
        raise StoreError(f"{view_root} holds no rw-store run")
    _, run = found
    slots = sorted(int(h) for h in run.get("hours") or {})
    doc = {"schema": "rw-wrfbatch.saved-import.v1", "writer": "woof hex redraw (from run.json)",
           "model": run.get("model"), "run": run.get("run"), "stored_slots": slots, "frame_sources": [],
           # The model names itself as the door's maps do; the view's name heads its maps.
           "run_context": {"disclosure": None, "disclosure_recorded": True, "model_label": "hex"},
           "grid": {"domain": "d01", "spacing_m": None, "label": Path(view_root).name[:32], "name": None},
           "refc_note": None}
    work.mkdir(parents=True, exist_ok=True)
    made = work / f"import-{Path(view_root).name}.json"
    _write_json(made, doc)
    return made


def find_store(path: Path) -> Path:
    """The store a path names: the store folder itself, a delivered case folder, a products tree with one case, or a
    forecast folder whose products tree has one; refused by name when there is none or more than one. A folder of
    plain rw-store roots with no index.json (another route's kept store) is a store too."""

    path = Path(path)
    candidates = [path, path / STORE_FOLDER]
    for base in (path, path / "products"):
        if base.is_dir():
            candidates.extend(sorted(base.glob(f"*/{STORE_FOLDER}")))
    found = []
    for candidate in candidates:
        if (candidate / "index.json").is_file() and candidate.resolve() not in [f.resolve() for f in found]:
            found.append(candidate)
    if not found and plain_views(path):
        return path
    if not found:
        raise StoreError(f"no kept store at {path}: looked for index.json in {', '.join(str(c) for c in candidates[:4])}"
                         f"{' and the case folders under it' if len(candidates) > 4 else ''}")
    if len(found) > 1:
        raise StoreError(f"{path} holds {len(found)} kept stores ({', '.join(str(f) for f in found)}); name one")
    return found[0]


def read_index(store: Path) -> dict:
    if not (Path(store) / "index.json").is_file() and plain_views(store):
        return plain_index(store)
    try:
        index = json.loads((Path(store) / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise StoreError(f"{store}/index.json cannot be read: {error}") from None
    if index.get("schema") != SCHEMA:
        raise StoreError(f"{store}/index.json is not a {SCHEMA} index (schema {index.get('schema')!r})")
    return index


def _run_manifest(view_root: Path) -> tuple[Path, dict] | None:
    """The one rw-store run under a view (``<model>/<run>/run.json``)."""

    found = sorted(Path(view_root).glob("*/*/run.json"))
    if not found:
        return None
    path = found[-1]
    try:
        return path, json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def view_contents(view_root: Path) -> dict:
    """What a view's store holds: hours, planes and pressure volumes, bytes, from its own run.json."""

    found = _run_manifest(view_root)
    if found is None:
        return {"hours": [], "planes": [], "bytes": 0}
    path, run = found
    hours = sorted(int(h) for h in (run.get("hours") or {}))
    names: set[str] = set()
    for row in (run.get("hours") or {}).values():
        names.update(row.get("variables") or [])
    size = sum(p.stat().st_size for p in path.parent.glob("*") if p.is_file())
    return {"model": run.get("model"), "run": run.get("run"), "nx": run.get("nx"), "ny": run.get("ny"),
            "hours": hours, "planes": sorted(names), "bytes": size,
            "run_json": str(path.relative_to(view_root)).replace(os.sep, "/")}


def _write_json(path: Path, doc: dict) -> None:
    render_door.atomic_write_text(path, json.dumps(doc, indent=2, sort_keys=True, default=str) + "\n")


# ------------------------------------------------------------------------------------------------- keeping hours


def _hour_of(history: Path, start: str) -> tuple[int, str]:
    hour, stamp = whole_hour(history, start)
    if hour is None:
        raise StoreError(f"{history}: valid {stamp} is not a whole hour after the run start {start}; the store keeps "
                         "whole forecast hours")
    return hour, stamp


def whole_hour(history: Path, start: str) -> tuple[int | None, str]:
    """The forecast hour a history is valid at, or ``None`` for a frame between whole hours (a run written every 30
    minutes): the store keeps one frame a forecast hour (``fNNN.rws``), and the frames between are left as frames.

    THE BREAKAGE THIS PREVENTS (store-is-the-record proof, 24 Nov 2026): the quickstart as printed writes history every
    30 minutes; the store refused its F000:30 frame and stopped there, so the run kept F000 only, and the products
    log still ended "failed_views=none"."""

    from .products_door import _parse_stamp, frame_stamp

    stamp = frame_stamp(Path(history))
    if stamp is None:
        raise StoreError(f"{history}: its name carries no valid time (history.YYYY-MM-DD_HH.MM.SS.nc)")
    lead = (_parse_stamp(stamp) - _parse_stamp(start)).total_seconds()
    if lead < 0:
        raise StoreError(f"{history}: valid {stamp} is before the run start {start}")
    if lead % 3600:
        return None, stamp
    return int(lead // 3600), stamp


def split_whole_hours(histories: list[Path], start: str) -> tuple[list[Path], list[Path]]:
    """``histories`` as (whole forecast hours, frames between them), each in time order."""

    whole, between = [], []
    for history in sorted(histories, key=lambda p: p.name):
        (whole if whole_hour(history, start)[0] is not None else between).append(history)
    return whole, between


def between_hours_line(between: list[Path]) -> str:
    """The one line a store says of the frames it keeps as no hour."""

    return (f"{len(between)} {BETWEEN_HOURS_MARK} (from {between[0].name}): the store keeps one frame a "
            "forecast hour (fNNN.rws); these stay history frames only")


BETWEEN_HOURS_MARK = "frames between whole forecast hours"


@contextlib.contextmanager
def _held_lock(path: Path, *, one_time: bool = False):
    """An exclusive POSIX lock on ``path`` held for a whole view-hour (minutes): unlike render_door.folder_lock it takes
    no process-wide lock, so the views of one hour still keep side by side. Without fcntl (Windows tests), none.
    ``one_time``: the file goes with the lock (a file an hour would fill the folder)."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:
        yield
        return
    while True:
        handle = open(path, "a+b")
        with step_watch.waiting():      # the forecast door's follower may hold it
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:                            # the holder before may have taken the file away while this one waited on it
            if not one_time or os.path.samestat(os.fstat(handle.fileno()), os.stat(path)):
                break
        except OSError:
            pass
        handle.close()
    with handle:
        try:
            yield
        finally:
            if one_time:
                path.unlink(missing_ok=True)
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _source_key(history: Path) -> dict:
    stat = Path(history).stat()
    return {"name": Path(history).name, "bytes": stat.st_size, "modified_ns": stat.st_mtime_ns}


def host_available_bytes(meminfo: Path = Path("/proc/meminfo")) -> int | None:
    """MemAvailable, in bytes; None where the kernel does not say (the memory gate is then open)."""

    if sys.platform == "win32":
        from .windows_host import host_memory
        return host_memory()[1]
    try:
        for line in meminfo.read_text(encoding="ascii", errors="replace").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


class MemoryGate:
    """Imports started only while the host has room for them: an import waits until the memory available, less what
    the imports already running may still take (their estimates), holds its own estimate and the headroom. One import
    always runs (the gate never stops a keep that has nothing else running, it only stops it from piling on).

    THE BREAKAGE THIS PREVENTS (globe-keep fold, 27 Nov 2026): the view pipeline started the ten variable-mesh views'
    imports at once (about 10 GB each for the large tiers), and on a shared node both the base keep and the fold keep
    were ended by memory (free memory 6.5 and 5.5 GiB) before an hour was kept; the target is 24 GB a mesh hour."""

    def __init__(self, headroom: int = KEEP_HEADROOM_BYTES, available=host_available_bytes):
        self.cond = threading.Condition()
        self.headroom, self.available = headroom, available
        self.held: dict[int, int] = {}
        self.peaks: dict[str, int] = {}
        self.waited: dict[str, float] = {}

    def estimate(self, view: dict) -> int:
        return self.peaks.get(view["name"]) or (int(view.get("points") or 0) * IMPORT_BYTES_PER_POINT
                                                + IMPORT_BYTES_BASE)

    @contextlib.contextmanager
    def admit(self, view: dict):
        need = self.estimate(view)
        started = time.monotonic()
        with self.cond:
            while self.held:
                free = self.available()
                if free is None or free - sum(self.held.values()) >= need + self.headroom:
                    break
                self.cond.wait(timeout=1.0)
            token = id(threading.current_thread()) ^ int(started * 1e6)
            self.held[token] = need
        self.waited[view["name"]] = round(time.monotonic() - started, 2)
        try:
            yield need
        finally:
            with self.cond:
                self.held.pop(token, None)
                self.cond.notify_all()

    def measured(self, view: dict, max_rss_mb: float | None) -> None:
        if max_rss_mb:
            self.peaks[view["name"]] = int(max_rss_mb * 2**20 * 1.1)


def _run_measured(command: list[str], env: dict) -> tuple[subprocess.CompletedProcess, dict]:
    """``subprocess.run(command, capture_output=True, text=True)`` and the child's own CPU seconds and peak memory
    (``wait4``), so a view-hour's receipt says how many cores its convert and its import used (CPU / wall). Without
    ``wait4`` (Windows tests) the measures are left out."""
    if not hasattr(os, "wait4"):
        result = subprocess.run(command, capture_output=True, text=True, errors="replace", env=env)
        return result, {}
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
                               env=env)
    out: dict[str, str] = {}

    def drain(name, stream):
        out[name] = stream.read()
        stream.close()
    readers = [threading.Thread(target=drain, args=("stdout", process.stdout), daemon=True),
               threading.Thread(target=drain, args=("stderr", process.stderr), daemon=True)]
    for reader in readers:
        reader.start()
    began = time.monotonic()
    with step_watch.guard(process.pid) as watch:
        _, status, usage = os.wait4(process.pid, 0)
    wall = time.monotonic() - began
    process.returncode = os.waitstatus_to_exitcode(status)
    for reader in readers:
        reader.join()
    if watch.stalled is not None:       # the step's refusal quotes the child's last line
        out["stderr"] = out.get("stderr", "") + "\n" + step_watch.stalled_words(Path(command[0]).name, watch.stalled)
    cpu = usage.ru_utime + usage.ru_stime
    measures = {"cpu_seconds": round(cpu, 2), "cores": round(cpu / wall, 2) if wall > 0 else None,
                "max_rss_mb": round(usage.ru_maxrss / 1024, 1)}
    return subprocess.CompletedProcess(command, process.returncode, out.get("stdout", ""), out.get("stderr", "")), \
        measures


class Record:
    """One run's kept store: its views, and the hours put into it (:meth:`keep_hour`)."""

    def __init__(self, out_case: Path, *, mesh: Path, init: Path | None, start: str, case: str,
                 convert_exe: Path, renderer_exe: Path, model_label: str = render_door.DEFAULT_MODEL_LABEL,
                 heavy: bool = False, cpu_threads: int | None = None, cpu_threads_ended: int | None = None,
                 views: list[dict] | None = None,
                 limited_area: bool | None = None, label: str | None = None, remap: str = STORE_REMAP,
                 keep_profile: str | None = None, keep_route: str | None = None,
                 keep_planes: list[str] | None = None):
        # None is the default: the fastest the bridges in hand can keep (DEFAULT_KEEP_PROFILE, DEFAULT_KEEP_ROUTE).
        # Each default the bridges could not keep, said once (keep_chosen, printed and written to the index).
        self.keep_chosen: dict[str, str] = {}
        if keep_profile is None:
            keep_profile = DEFAULT_KEEP_PROFILE
            if not importer_keeps_globe(Path(renderer_exe)):
                keep_profile = "all"
                self.keep_chosen["keep_profile"] = (
                    f"{renderer_exe} takes no --keep-profile globe with --keep-planes (it predates the globe-keep "
                    "close build), so this store keeps every plane (the 'all' profile): the globe and the maps are "
                    "the same, the keep is slower")
        if keep_route is None:
            keep_route = DEFAULT_KEEP_ROUTE
            if not converter_takes_views(Path(convert_exe)):
                keep_route = "frame"
                self.keep_chosen["keep_route"] = (
                    f"{convert_exe} takes no --views (it predates the one-read converter), so each view is converted "
                    "by a call of its own (the frame route): the same frames, one read of the hour a view")
        if keep_profile not in KEEP_PROFILES:
            raise StoreError(f"keep profile {keep_profile!r}: one of {', '.join(KEEP_PROFILES)}")
        if keep_route not in KEEP_ROUTES:
            raise StoreError(f"keep route {keep_route!r}: one of {', '.join(KEEP_ROUTES)}")
        self.keep_planes = sorted(set(reader_planes() if keep_planes is None else keep_planes))
        if keep_route == "keep":
            # THE BREAKAGE THIS PREVENTS: a store kept by a route this hex cannot run, quietly kept by another.
            raise StoreError("--keep-route keep needs rw_wrfbatch keep-hour (every view of an hour in one process, "
                             "from one read, no work frame); this hex keeps by the views-all or frame route until the "
                             "engine build it runs with carries it (globe-keep plan, stage 2); keep with "
                             "--keep-route views-all (the default) or frame")
        self.out_case = Path(out_case)
        self.root = store_root(out_case)
        self.mesh, self.init, self.start, self.case = Path(mesh), (Path(init) if init else None), start, case
        self.convert_exe, self.renderer_exe = Path(convert_exe), Path(renderer_exe)
        self.model_label, self.heavy = model_label, heavy
        self.remap = remap
        self.keep_profile, self.keep_route = keep_profile, keep_route
        # views-all: each hour's one converter call, shared by the views keeping that hour (_views_all_frame).
        self._frames: dict[tuple[int, str], dict] = {}
        self._frames_lock = threading.Lock()
        self._listed: dict[str, int] = {}    # how many hours the list of products in the index was made from, by view
        self._convert_peak = 0      # the converter's own peak memory, from its last call
        self.memory = MemoryGate()
        self.cpu_threads = int(cpu_threads or len(os.sched_getaffinity(0)))
        self.cpu_threads_ended = int(cpu_threads_ended or self.cpu_threads)
        self.label = label or f"hex_{case}"
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "receipts").mkdir(exist_ok=True)
        self.renderer_sha = render_door.sha256_file(self.renderer_exe)
        self.convert_sha = render_door.sha256_file(self.convert_exe)
        with render_door.folder_lock(self.root, "index"):
            index = self._index_or_none()
            if index is not None and not self._holds_an_hour(index):
                # A store that holds no hour (its first keep was refused: an old importer, a converter without
                # --views) protects nothing: it is stamped again with this build and kept (its plan, remap and profile
                # stay as it was started).
                # THE BREAKAGE THIS PREVENTS (globe-keep values check, 27 Nov 2026): a keep refused for its bridge left
                # an empty store stamped with that bridge, and every later keep with the right one was refused ("one
                # store holds one build's hours"), so that run could never be kept again.
                index["renderer"] = dict(index.get("renderer") or {}, path=str(self.renderer_exe),
                                         sha256=self.renderer_sha, heavy=self.heavy)
                index["converter"] = dict(index.get("converter") or {}, path=str(self.convert_exe),
                                          sha256=self.convert_sha)
                index["not_kept"] = []
                self._write_index(index)
            if index is not None:
                written = (index.get("renderer") or {}).get("sha256")
                if written and written != self.renderer_sha:
                    raise StoreError(
                        f"{self.root} was written by the renderer {written[:12]} and this one is "
                        f"{self.renderer_sha[:12]}; one store holds one build's hours (a later hour of another "
                        "build would not match the earlier ones byte for byte). Keep it with the renderer that "
                        "wrote it, or start a new store elsewhere (--store-out)")
                self.plan = index["plan"]
                # A store keeps the remap it was started with (one written before the cells remap says product), so
                # every hour of it is alike.
                self.remap = (index.get("converter") or {}).get("remap") or "product"
                # And the profile: one store's hours hold the same planes (a store kept before profiles holds all).
                self.keep_profile = (index.get("renderer") or {}).get("keep_profile") or "all"
                if self.keep_profile != "all":
                    self.keep_chosen.pop("keep_profile", None)
            else:
                self.plan_from = "given" if views is not None else "python"
                planned = None
                if views is None:
                    planned = self._plan_in_rust(limited_area)
                if planned is not None:
                    self.plan, self._planned_drawing = planned
                    self.plan_from = "rw_mpas_keepplan"
                else:
                    self.plan = {"views": views} if views is not None else plan_views(self.mesh,
                                                                                       limited_area=limited_area)
                self._write_index(self._new_index())
            if not (self.root / MESH_CELLS_FILE).is_file() and self.mesh.is_file():
                try:
                    write_mesh_cells(self.mesh, self.root / MESH_CELLS_FILE)
                except (OSError, KeyError, IndexError, ValueError, RuntimeError, StoreError) as error:
                    print(f"STORE {MESH_CELLS_FILE} not written ({type(error).__name__}: {error}): tiles of this store "
                          "are drawn from the mesh the index names", flush=True)
            # The cell-centre file the globe draws each cell to its outline from: kept with every store, so the tile
            # folder of any run has it without a hand step (THE BREAKAGE THIS PREVENTS: 18Z, 24 Nov 2026, the file
            # and the manifest's run.cells were put beside one cycle's tiles by hand).
            # A file an older writer made (a lower version than the writer makes from this mesh: version 2 before the
            # dual triangles) is written again, so the tiles of this store get the current one.
            from . import mesh_centres
            held = mesh_centres.file_version(self.root / CELL_FILE) if (self.root / CELL_FILE).is_file() else None
            try:
                older = (held is not None and self.mesh.is_file()
                         and held < mesh_centres.writer_version(self.mesh))
            except Exception:  # noqa: BLE001 -- an unreadable mesh: the file held is kept as it is
                older = False
            if (held is None or older) and self.mesh.is_file():
                try:
                    written = mesh_centres.write_centres(self.mesh, self.root / CELL_FILE)
                    if older:
                        print(f"STORE {CELL_FILE} version {held} rewritten as version {written.get('version')} "
                              f"(the writer's own for this mesh)", flush=True)
                except (OSError, KeyError, IndexError, ValueError, RuntimeError) as error:
                    print(f"STORE {CELL_FILE} not written ({type(error).__name__}: {error}): the tiles of this store "
                          "take it from the mesh the index names", flush=True)
        self.views = self.plan["views"]
        self.drawing = (index or {}).get("drawing") or self._first_drawing()
        for line in self.keep_chosen.values():
            print(f"STORE default keep: {line}", flush=True)
        self._remove_abandoned_work()

    def _holds_an_hour(self, index: dict) -> bool:
        """Whether any view of the store holds an hour: in its index, or on disk (an hour written by an import that
        was killed before the index was written again)."""

        listed = index.get("views") or {}
        if any((row or {}).get("hours") for row in listed.values()):
            return True
        names = [v.get("name") for v in (index.get("plan") or {}).get("views") or ()] or list(listed)
        for name in names:
            try:
                if name and (self.root / name).is_dir() and view_contents(self.root / name).get("hours"):
                    return True
            except (OSError, ValueError, KeyError):
                return True  # a view that cannot be read is not known to be empty
        return False

    def _remove_abandoned_work(self) -> None:
        """Work folders under ``<store>/.work`` whose keep has gone (killed mid-hour): each names its process in
        ``owner.json`` (host and pid), or in its own name before that file was written (``...-<pid>-<id>``).
        THE BREAKAGE THIS PREVENTS (globe-keep values check, 27 Nov 2026): a keep killed mid-hour left its 612 MB work
        frame at 60 km (about 13 GB at 15 km, arithmetic) under ``.work`` for good: a later keep only removed ``.work``
        when it was empty."""

        work = self.root / ".work"
        if not work.is_dir():
            return
        host = socket.gethostname()
        for folder in work.iterdir():
            if not folder.is_dir():
                continue
            try:
                owner = json.loads((folder / WORK_OWNER).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                owner = None
            if owner is not None:
                gone = owner.get("host") == host and not _alive(owner.get("pid"))
            else:
                named = re.search(r"-(\d+)-\d+$", folder.name)
                gone = named is not None and not _alive(int(named.group(1)))
            if gone:
                shutil.rmtree(folder, ignore_errors=True)
                print(f"STORE removed {folder.name}: the work of a keep that has gone", flush=True)
        try:
            work.rmdir()
        except OSError:
            pass

    def _work_folder(self, name: str) -> Path:
        """A new work folder under ``<store>/.work``, named by this process (:meth:`_remove_abandoned_work`)."""

        work = self.root / ".work" / name
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        (work / WORK_OWNER).write_text(json.dumps({"host": socket.gethostname(), "pid": os.getpid()}),
                                       encoding="utf-8")
        return work

    def _first_drawing(self) -> dict:
        """The mesh's drawing, read from the mesh once per Record (a new store read it twice: 16.9 s each on the
        variable mesh; profile, 27 Nov 2026)."""

        if getattr(self, "_planned_drawing", None) is None:
            self._planned_drawing = _drawing(self.mesh)
        return self._planned_drawing

    def _plan_in_rust(self, limited_area: bool | None) -> tuple[dict, dict] | None:
        """The store's start-up by ``rw_mpas_keepplan`` (engine, beside the converter): the view plan, the drawing
        and ``cells.wcc`` in one Rust call, and the store's maps written once (``<store>/maps``), instead of the
        Python planner on one core (112.7 s on the variable mesh, 134 s at 15 km; profile, 27 Nov 2026). ``None``
        when no keepplan sits beside the converter (this build plans in Python, and the index says which planned it).
        One that is there and fails stops the store, named: it is never passed over for the other planner."""

        exe = self.convert_exe.with_name("rw_mpas_keepplan")
        if not exe.is_file() or not self.mesh.is_file():
            return None
        maps = self.root / "maps"
        # mesh-cells.bin and cells.wcc straight into the store, where the tiles read them (so neither is made again
        # in Python below).
        command = [str(exe), "--mesh", str(self.mesh), "--out", str(maps), "--cells-out", str(self.root),
                   "--threads", str(self.cpu_threads),
                   "--limited-area", {None: "auto", True: "yes", False: "no"}[limited_area]]
        if self.init is not None:
            command += ["--init", str(self.init)]
        started = time.monotonic()
        result, _ = _run_measured(command, dict(os.environ, RAYON_NUM_THREADS=str(self.cpu_threads)))
        if result.returncode != 0:
            tail = [line for line in (result.stderr or result.stdout or "").splitlines() if line.strip()]
            raise StoreError(f"{exe} exited {result.returncode}: {tail[-1] if tail else 'no output'}")
        try:
            plan = json.loads((maps / "views.json").read_text(encoding="utf-8"))
            drawing = json.loads((maps / "drawing.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise StoreError(f"{exe} wrote no readable views.json / drawing.json in {maps}: {error}") from None
        if (maps / CELL_FILE).is_file() and not (self.root / CELL_FILE).is_file():
            shutil.copyfile(maps / CELL_FILE, self.root / CELL_FILE)
        print(f"STORE start-up by {exe.name}: {len(plan.get('views') or [])} views in "
              f"{time.monotonic() - started:.1f} s", flush=True)
        return plan, drawing

    # The index ---------------------------------------------------------------------------------------------
    def _index_or_none(self) -> dict | None:
        path = self.root / "index.json"
        if not path.is_file():
            return None
        return read_index(self.root)

    def _new_index(self) -> dict:
        return {
            "schema": SCHEMA, "case": self.case, "simulation_start": self.start, "label": self.label,
            "model_label": self.model_label,
            "mesh": {"path": str(self.mesh), "cells": self.plan.get("cells"),
                     "finest_km": self.plan.get("finest_km"), "background_km": self.plan.get("background_km")},
            "init": str(self.init) if self.init else None,
            "converter": {"path": str(self.convert_exe), "sha256": self.convert_sha, "field_set": "record",
                          "remap": self.remap},
            "mesh_cells": MESH_CELLS_FILE,
            "cell_file": CELL_FILE,
            "renderer": {"path": str(self.renderer_exe), "sha256": self.renderer_sha, "heavy": self.heavy,
                         "keep_profile": self.keep_profile},
            # A default the bridges could not keep, and why (Record: the profile and the route fall back by name).
            "keep_chosen": dict(self.keep_chosen),
            "plan": self.plan,
            # How the run's maps are drawn, read from the mesh as the product door reads it, so a redraw draws as the
            # door did: the place's units, and the globe's central meridian (render_door.units_place,
            # globe_central_meridian). Read once: the start-up's own when rw_mpas_keepplan made it.
            "drawing": self._first_drawing(),
            "plan_from": getattr(self, "plan_from", None),
            "layout": "<view>/ is a plain rw-store root (<model>/<run>/run.json, grid.rwg, fNNN.rws) with import.json "
                      "(rw_wrfbatch --from-import) and overlays.json; receipts/<view>.jsonl one line an hour",
            "reader_rule": "views are listed coarsest first; a point is read from the last view whose 'inside' box "
                           "(W,E,S,N degrees) holds it",
            "views": {v["name"]: {"hours": [], "planes": [], "bytes": 0} for v in self.plan["views"]},
            "not_kept": [],
            "updated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        }

    def _write_index(self, index: dict) -> None:
        index["updated_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        _write_json(self.root / "index.json", index)

    def refresh_index(self, not_kept: list[str] | None = None, catalogs: dict | None = None,
                      forecast: dict | None = None, heavy_catalogs: dict | None = None) -> dict:
        with render_door.folder_lock(self.root, "index"):
            index = self._index_or_none() or self._new_index()
            if forecast is not None:
                index["forecast"] = forecast
            if "drawing" not in index:
                index["drawing"] = self._first_drawing()
            for view in self.views:
                row = index["views"].setdefault(view["name"], {})
                row.update(view_contents(self.root / view["name"]))
                if catalogs and view["name"] in catalogs:
                    row["products_renderable"] = catalogs[view["name"]]
                if heavy_catalogs and view["name"] in heavy_catalogs:
                    row["products_heavy"] = heavy_catalogs[view["name"]]
            for line in not_kept or ():
                if BETWEEN_HOURS_MARK in line:
                    # The count grows as a forecast runs: the newest line stands for every earlier one.
                    index["not_kept"] = [old for old in index["not_kept"] if BETWEEN_HOURS_MARK not in old]
                if line not in index["not_kept"]:
                    index["not_kept"].append(line)
            index["bytes"] = sum(int(r.get("bytes") or 0) for r in index["views"].values())
            hour_sets = [set(r.get("hours") or ()) for r in index["views"].values()]
            index["hours_in_every_view"] = sorted(set.intersection(*hour_sets)) if hour_sets else []
            self._write_index(index)
            return index

    # One hour ----------------------------------------------------------------------------------------------
    def held(self, view: str, hour: int, source: dict) -> bool:
        """Whether ``view`` already holds ``hour`` from this same history file (its receipt says so)."""

        path = self.root / "receipts" / f"{view}.jsonl"
        if not path.is_file() or hour not in view_contents(self.root / view)["hours"]:
            return False
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("hour") == hour and row.get("source") == source and row.get("ok"):
                return True
        return False

    def _keep_view_hour_locked(self, view: dict, history: Path, hour: int, source: dict, threads: int) -> dict | None:
        """:meth:`_keep_view_hour` under this view-hour's lock, asked again inside it: ``None`` when another process
        kept this hour from this same file meanwhile. Two hours of one view may be imported at once: the importer
        writes under the run's own lock, one hour after the other.

        THE BREAKAGE THIS PREVENTS: the forecast door's follower keeps each hour while the forecast runs, and the
        product door keeps the store again when the forecast ends; the two could import the last hour into one view's
        rw-store run at once (one incremental run, two writers)."""

        try:
            with _held_lock(self.root / "receipts" / f".keep-{view['name']}-f{hour:03d}.lock", one_time=True):
                if self.held(view["name"], hour, source):
                    return None
                return self._keep_view_hour(view, history, hour, threads)
        finally:
            self._release_frames(view["name"], history, hour)

    def _views_all_frame(self, name: str, history: Path, hour: int, source: dict) -> tuple[dict, dict]:
        """``name``'s frame of ``hour`` from the hour's one ``rw_mpas_convert --views`` call (its convert.json frame
        row, and the call's measured cost): the first view to ask runs the call, on every core of the keep, for every
        view that does not hold the hour yet; the others wait for it and take their own frame. The frames are deleted
        once the last of those views is done with the hour (:meth:`_release_frames`).

        THE COST THIS REMOVES (globe-keep profile and BUILD-A.md, 27 Nov 2026): one converter call a view read the
        mesh, built its maps and read and hashed the whole history once a view: on the variable mesh ten reads of the
        hour, 156.8 s and 501 CPU s against 35.4 s and 199 CPU s from one read."""

        if not converter_takes_views(self.convert_exe):
            raise StoreError(f"{self.convert_exe} takes no --views (it predates the one-read converter), so it cannot "
                             "keep by the views-all route: keep with --keep-route frame, or with a converter from the "
                             "globe-keep fold")
        key = (hour, str(history))
        with self._frames_lock:
            job = self._frames.get(key)
            if job is None:
                todo = [v["name"] for v in self.views if not self.held(v["name"], hour, source)]
                if name not in todo:
                    todo.append(name)
                job = {"lock": threading.Lock(), "views": todo, "left": set(todo), "reports": None, "error": None,
                       "measured": {}, "work": None}
                self._frames[key] = job
            elif name not in job["views"]:
                raise StoreError(f"view {name} asked for f{hour:03d} after the hour's converter call was made for "
                                 f"{', '.join(job['views'])}")
        with job["lock"]:
            if job["reports"] is None and job["error"] is None:
                work = self._work_folder(f"views-f{hour:03d}-{os.getpid()}-{id(job)}")
                job["work"] = work
                threads = self.cpu_threads
                env = dict(os.environ, RAYON_NUM_THREADS=str(threads), GPUWM_HISTORY_COMPRESSION_THREADS=str(threads))
                command = [str(self.convert_exe), "--views", ",".join(job["views"]),
                           "--plan", str(self.root / "index.json"), "--history", str(history),
                           "--mesh", str(self.mesh), "--out-dir", str(work), "--field-set", "record",
                           "--remap", self.remap, "--simulation-start", self.start, "--format", "cdf5",
                           "--json", str(work / "convert-views.json"), "--model-label", self.model_label]
                if self.init is not None:
                    command += ["--init", str(self.init)]
                result, measured = _run_measured(command, env)
                job["measured"] = dict(measured, shared_by=len(job["views"]))
                if measured.get("max_rss_mb"):
                    self._convert_peak = int(measured["max_rss_mb"] * 2**20 * 1.1)
                if result.returncode != 0:
                    tail = [l for l in (result.stderr or result.stdout or "").splitlines() if l.strip()]
                    job["error"] = (f"rw_mpas_convert --views exited {result.returncode}: "
                                    f"{tail[-1] if tail else 'no output'}")
                else:
                    try:
                        job["reports"] = {v: json.loads((work / v / "convert.json").read_text(encoding="utf-8"))
                                          for v in job["views"]}
                    except (OSError, ValueError) as error:
                        job["error"] = f"rw_mpas_convert --views wrote no readable convert.json: {error}"
        if job["error"]:
            raise StoreError(job["error"])
        return (job["reports"][name].get("frames") or [{}])[0], job["measured"]

    def converted(self, history: Path, hour: int) -> bool:
        """Whether the hour's one converter call has ended (views-all; :meth:`_views_all_frame`)."""

        with self._frames_lock:
            job = self._frames.get((hour, str(history)))
        return job is not None and (job["reports"] is not None or job["error"] is not None)

    def converts_ahead(self) -> bool:
        """Whether the next hour may be converted while this one is imported: the one-call route, on a host whose free
        memory holds the converter's last peak beside the imports under way."""

        if self.keep_route != "views-all" or not self._convert_peak:
            return False
        free = self.memory.available()
        return free is None or free - sum(list(self.memory.held.values())) >= self._convert_peak + self.memory.headroom

    def convert_ahead(self, history: Path, hour: int, source: dict) -> None:
        todo = [v["name"] for v in self.views if not self.held(v["name"], hour, source)]
        if todo:
            with contextlib.suppress(StoreError):   # kept with the hour's call and raised to the views that ask for it
                self._views_all_frame(todo[0], history, hour, source)

    def drop_frames(self) -> None:
        """Frames converted ahead for hours the keep will not reach (it was stopped)."""

        with self._frames_lock:
            jobs = list(self._frames.values())
            self._frames.clear()
        for job in jobs:
            if job["work"] is not None:
                shutil.rmtree(job["work"], ignore_errors=True)

    def _release_frames(self, name: str, history: Path, hour: int) -> None:
        """``name`` is done with ``hour`` (kept, refused, or held already): the hour's views-all frames are deleted
        when no view still needs them."""

        key = (hour, str(history))
        with self._frames_lock:
            job = self._frames.get(key)
            if job is None or name not in job["left"]:
                return
            job["left"].discard(name)
            if job["left"]:
                return
            del self._frames[key]
        if job["work"] is not None:
            shutil.rmtree(job["work"], ignore_errors=True)

    def _keep_view_hour(self, view: dict, history: Path, hour: int, threads: int) -> dict:
        name = view["name"]
        view_root = self.root / name
        view_root.mkdir(parents=True, exist_ok=True)
        work = self._work_folder(f"{name}-f{hour:03d}-{os.getpid()}-{threading.get_ident()}")
        started = time.monotonic()
        row = {"schema": RECEIPT_SCHEMA, "view": name, "hour": hour, "history": str(history),
               "source": _source_key(history), "ok": False, "threads": threads}
        marker = Path(history).with_name(Path(history).name + DURABLE_SUFFIX)
        try:
            # How long after the frame went durable this view started on it (T8: 5 s or less).
            row["started_after_durable_seconds"] = round(time.time() - marker.stat().st_mtime, 2)
        except OSError:
            pass
        env = dict(os.environ, RAYON_NUM_THREADS=str(threads), GPUWM_HISTORY_COMPRESSION_THREADS=str(threads))
        try:
            # Before any work: an importer that cannot keep this store's profile stops the hour here.
            self.profile_flags()
            row["keep_route"] = self.keep_route
            if self.keep_route == "views-all":
                # One converter call for every view of the hour (its cost is the call's, shared_by views).
                frame_meta, measured = self._views_all_frame(name, history, hour, row["source"])
                row.update({f"convert_{key}": value for key, value in measured.items()})
            else:
                command = [str(self.convert_exe), "--history", str(history), "--mesh", str(self.mesh),
                           "--out-dir", str(work), "--window", view["window"], "--field-set", "record",
                           "--remap", self.remap, "--simulation-start", self.start, "--format", "cdf5",
                           "--json", str(work / "convert.json"), "--model-label", self.model_label,
                           "--grid-label", _grid_label(view)]
                if self.init is not None:
                    command += ["--init", str(self.init)]
                result, measured = _run_measured(command, env)
                row.update({f"convert_{key}": value for key, value in measured.items()})
                if result.returncode != 0:
                    tail = [l for l in (result.stderr or result.stdout or "").splitlines() if l.strip()]
                    raise StoreError(f"rw_mpas_convert exited {result.returncode}: "
                                     f"{tail[-1] if tail else 'no output'}")
                report = json.loads((work / "convert.json").read_text(encoding="utf-8"))
                frame_meta = (report.get("frames") or [{}])[0]
            frame = Path(frame_meta["output"])
            row["convert_seconds"] = round(time.monotonic() - started, 2)
            row["frame_bytes"] = frame_meta.get("output_bytes")
            row["not_kept"] = list(frame_meta.get("planes_not_kept") or [])
            row["absent_wrf_fields"] = list(frame_meta.get("absent_wrf_fields") or [])
            row["record_planes"] = frame_meta.get("record_planes")
            if "record_planes" not in frame_meta:
                raise StoreError(f"{self.convert_exe} wrote no record planes: it predates the converter's "
                                 "'--field-set record', so the store would keep the product list's fields only")
            overlays = view_root / "overlays.json"
            if not overlays.is_file():
                meridian = self.drawing.get("globe_central_meridian") if view.get("role") == "globe" else None
                path, _ = render_door.write_graticule_overlays(frame, work, central_meridian=meridian)
                area = forecast_area.overlay(self.mesh, [history])
                if area is not None:  # a redrawn map shades what the products pass shades
                    area_file = work / "forecast-area.json"
                    area_file.write_text(json.dumps({"areas": [area]}) + "\n", encoding="utf-8")
                    path = render_door.merge_overlays(path, area_file, work)
                if path is not None:
                    shutil.copyfile(path, work / "overlays.tmp")
                    os.replace(work / "overlays.tmp", overlays)
            imported = time.monotonic()
            command = self.import_command(view_root, work, frame)
            row["keep_profile"] = self.keep_profile
            with self.memory.admit(view) as need:
                row["import_admitted_gb"] = round(need / 1e9, 2)
                row["import_waited_for_memory_seconds"] = self.memory.waited.get(name)
                imported = time.monotonic()
                result, measured = _run_measured(command, dict(env, **{INCREMENTAL_ENV: "1",
                                                                         INCREMENTAL_RUN_ENV: RUN_KEY}))
            self.memory.measured(view, measured.get("max_rss_mb"))
            row.update({f"import_{key}": value for key, value in measured.items()})
            if result.returncode != 0:
                tail = [l for l in (result.stderr or "").splitlines() if l.strip()]
                raise StoreError(f"rw_wrfbatch import exited {result.returncode}: {tail[-1] if tail else 'no stderr'}")
            listed = [line.split("\t") for line in result.stdout.splitlines()
                      if line.startswith("PRODUCT\t") and len(line.split("\t")) > 3
                      and line.split("\t")[3] == "renderable"]
            # The heavy family is listed apart: the store's product list (redraw --list) never counts it as a
            # default product, even when the store was kept with --heavy.
            renderable = sorted(p[1] for p in listed if not _is_heavy_row(p[1], p[2]))
            heavy_listed = sorted(p[1] for p in listed if _is_heavy_row(p[1], p[2]))
            if heavy_listed:
                row["products_heavy"] = heavy_listed
            row["import_seconds"] = round(time.monotonic() - imported, 2)
            row["products_renderable"] = len(renderable)
            for line in result.stdout.splitlines():
                if "KEPT-STORE not imported:" in line:
                    row["not_kept"].append("products " + line.split("KEPT-STORE not imported:", 1)[1].strip())
            for line in (result.stderr or "").splitlines():
                if line.strip() and not line.startswith(("PROCESS", "IMPORTED")):
                    row.setdefault("import_notes", []).append(line.strip())
            row["listed_from_hours"] = self._merge_import(view_root, work / "import.json", hour, history)
            contents = view_contents(view_root)
            run_json = view_root / contents.get("run_json", "")
            hour_file = run_json.parent / f"f{hour:03d}.rws"
            row["hour_bytes"] = hour_file.stat().st_size if hour_file.is_file() else None
            row["planes_in_hour"] = len(_hour_variables(run_json, hour))
            row["ok"] = True
            row["products"] = renderable
        except (StoreError, OSError, ValueError, KeyError, IndexError) as error:
            row["refusal"] = str(error)
        finally:
            shutil.rmtree(work, ignore_errors=True)
            self._release_frames(name, history, hour)
        row["seconds"] = round(time.monotonic() - started, 2)
        with render_door.folder_lock(self.root / "receipts", name):
            with open(self.root / "receipts" / f"{name}.jsonl", "a", encoding="utf-8") as stream:
                stream.write(json.dumps({k: v for k, v in row.items() if k != "products"}, sort_keys=True) + "\n")
        return row

    def import_command(self, view_root: Path, work: Path, frame: Path) -> list[str]:
        """The importer's command for one view-hour. The profile ``all`` is the importer's own default and passes no
        flag (every build keeps it); any other profile is passed by name, and an importer that does not take it
        stops the keep, named (it would keep everything instead, not what was asked). ECAPE only with --heavy.

        THE BREAKAGE THE NO-HEAVY DEFAULT PREVENTS: the ECAPE family takes an hour's import from 36 s to 98 s at
        60 km (858 against 173 CPU s, 27 Nov 2026 profile); no default keep may carry --heavy."""

        command = [str(self.renderer_exe), "--store-root", str(view_root), "--out-dir", str(work),
                   "--list-products", "--products", "all", "--save-import", str(work / "import.json")]
        command += self.profile_flags()
        if self.heavy:
            command.append("--heavy")
        return command + [str(frame)]

    def profile_flags(self) -> list[str]:
        if self.keep_profile == "all":
            return []
        if not importer_takes(self.renderer_exe, "--keep-profile", self.keep_profile):
            raise StoreError(f"{self.renderer_exe} takes no --keep-profile (it predates the importer's keep profiles), "
                             f"so it cannot keep the '{self.keep_profile}' profile: keep with --record-all (every "
                             "plane, as this importer keeps), or with a renderer from the globe-keep close build")
        flags = ["--keep-profile", self.keep_profile]
        if self.keep_planes:
            # Hex's own var: maps (reader_planes): without them the profile would drop a map the products door offers.
            if not importer_takes(self.renderer_exe, "--keep-planes", self.keep_planes[0]):
                raise StoreError(f"{self.renderer_exe} takes no --keep-planes, so the '{self.keep_profile}' profile "
                                 f"would drop the planes hex's own maps read ({', '.join(self.keep_planes)}): keep "
                                 "with --record-all, or with a renderer from the globe-keep close build")
            flags += ["--keep-planes", ",".join(self.keep_planes)]
        return flags

    def _merge_import(self, view_root: Path, new: Path, hour: int, history: Path) -> int:
        """The view's import.json: the renderer's newest saved import (it lists every stored hour, from run.json),
        with each hour's source named by its history file rather than the deleted frame. The hours this import listed."""

        with render_door.folder_lock(view_root, "import"):
            doc = json.loads(new.read_text(encoding="utf-8"))
            listed = len(doc.get("stored_slots") or ())
            target = view_root / "import.json"
            sources: dict[int, str] = {}
            if target.is_file():
                try:
                    before = json.loads(target.read_text(encoding="utf-8"))
                    for slot, name in before.get("frame_sources") or []:
                        sources[int(slot)] = name
                    # Of two hours imported at once, the one that ends last may have listed the store before the other
                    # was in it: a run's hours are only ever added.
                    if doc.get("stored_slots") and before.get("run") == doc.get("run"):
                        doc["stored_slots"] = sorted({*doc["stored_slots"], *(before.get("stored_slots") or ())})
                except (ValueError, TypeError, AttributeError):
                    pass
            sources[hour] = Path(history).name
            doc["frame_sources"] = [[slot, sources[slot]] for slot in sorted(sources)]
            _write_json(target, doc)
        return listed

    def keep_hour(self, history: Path) -> list[dict]:
        """Put one history hour into every view (side by side, the cores shared between them); a view that holds
        this hour from this same file already is left as it is."""

        hour, _ = whole_hour(history, self.start)
        if hour is None:
            return []  # a frame between whole hours: keep_histories and follow name these once
        source = _source_key(history)
        todo = [v for v in self.views if not self.held(v["name"], hour, source)]
        if not todo:
            return []
        # The cores are shared by the views' sizes: the globe and the wide tiers take most of an hour's work.
        # WOOF_HEX_KEEP_VIEWS_AT_ONCE caps how many views are kept side by side (default: all of them). THE BREAKAGE
        # THIS PREVENTS (20 km L127 globe, 27 Nov 2026): two 2.09 M-point globe views x 127 levels imported side by
        # side need about twice one import's memory, more than a shared 123 GB node has free; one at a time fits.
        at_once = _views_at_once(len(todo))
        if at_once >= len(todo):
            total = sum(int(v.get("points") or 1) for v in todo)
            threads = {v["name"]: max(2, round(self.cpu_threads * int(v.get("points") or 1) / total)) for v in todo}
        else:
            threads = {v["name"]: max(2, self.cpu_threads // at_once) for v in todo}
        with ThreadPoolExecutor(max_workers=at_once, thread_name_prefix="store", **step_watch.pool_words()) as pool:
            rows = list(pool.map(lambda v: self._keep_view_hour_locked(v, history, hour, source, threads[v["name"]]),
                                 todo))
        return self._hour_done(hour, [row for row in rows if row is not None])

    def hours_at_once(self, threads: int) -> int:
        """How many hours a view with ``threads`` cores keeps side by side while hours wait:
        WOOF_HEX_KEEP_HOURS_AT_ONCE (a whole number, 1 or more), else one for every :data:`CORES_AN_HOUR` cores."""

        text = os.environ.get("WOOF_HEX_KEEP_HOURS_AT_ONCE", "").strip()
        if text and not (text.isdigit() and int(text) > 0):
            raise StoreError(f"WOOF_HEX_KEEP_HOURS_AT_ONCE={text!r} is not a whole number of 1 or more")
        return max(1, min(int(text) if text else threads // CORES_AN_HOUR, MOST_HOURS_AT_ONCE))

    def pipeline(self) -> "KeepPipeline":
        """Hours kept view by view as they come (:class:`KeepPipeline`); the caller closes it."""

        return KeepPipeline(self)

    def _hour_done(self, hour: int, rows: list[dict]) -> list[dict]:
        """One hour kept in every view that did not hold it: its lines, then the index."""

        if not rows:
            return []
        for row in rows:
            state = "kept" if row["ok"] else f"NOT KEPT: {row.get('refusal')}"
            cores = {key: f" on {row[f'{key}_cores']} cores" if row.get(f"{key}_cores") is not None else ""
                     for key in ("convert", "import")}
            print(f"STORE {row['view']} f{hour:03d} {state} ({row['seconds']} s"
                  + (f": convert {row.get('convert_seconds')} s{cores['convert']}, "
                     f"import {row.get('import_seconds')} s{cores['import']}, "
                     f"{(row.get('hour_bytes') or 0) / 1e6:.1f} MB, {row.get('planes_in_hour')} planes, "
                     f"{row.get('products_renderable')} products" if row["ok"] else "") + ")", flush=True)
        # What the history carries and no view can hold is the same for every view: said once an hour.
        for line in dict.fromkeys(line for row in rows for line in row.get("not_kept") or ()):
            print(f"STORE f{hour:03d} not kept: {line}", flush=True)
        # Of hours kept at once, an earlier one may have been listed later: the list of an import that saw fewer hours
        # lacks the products over several of them (a run's rain, its highest wind) and never replaces a fuller one.
        newest = [row for row in rows if (row.get("listed_from_hours") or 0) >= self._listed.get(row["view"], 0)]
        self._listed.update({row["view"]: row.get("listed_from_hours") or 0 for row in newest if row.get("products")})
        self.refresh_index(not_kept=sorted({line for row in rows for line in row.get("not_kept") or ()}),
                           catalogs={row["view"]: row.get("products") for row in newest if row.get("products")},
                           heavy_catalogs={row["view"]: row["products_heavy"] for row in newest
                                           if row.get("products_heavy")})
        try:
            (self.root / ".work").rmdir()  # only when no other view is mid-hour
        except OSError:
            pass
        return rows


#: An hour's import runs on 4 to 6 cores and leaves the rest idle, so a view with hours waiting keeps one more beside
#: it for every so many of its cores, up to this many (:meth:`Record.hours_at_once`).
CORES_AN_HOUR = 4
MOST_HOURS_AT_ONCE = 6


class KeepPipeline:
    """The hours of a store kept view by view, as they come: each view starts its next hour as soon as it has finished
    one, without waiting for the other views. At each start a view takes its share of ``cpu_threads`` among the views
    that still have work (queued or running), so the cores of a view with nothing left go to the views still keeping.
    A view with hours waiting keeps several at once where its share has the cores (:meth:`Record.hours_at_once`), once
    it holds its first (which makes the store's grid). An hour is done (its lines printed, the index written,
    :meth:`take` hands it back) when its last view has kept it, and hours are handed back in order.

    THE BREAKAGE SEVERAL HOURS AT ONCE PREVENTS (60 km globe, 0.7.13): an import leaves most cores idle, so a store that
    kept one hour after the other took 18 s an hour of a forecast the card stepped in 5 to 8 and ended long after it.

    THE BREAKAGE THIS PREVENTS (profile, 27 Nov 2026): an hour ended when its slowest view ended, and only then did
    the next hour start: on the variable mesh the finished views' cores sat idle while the 9.3 km view ran 267 s, and a
    keep near the model's step time fell further behind each hour."""

    def __init__(self, record: Record):
        import collections

        self.record = record
        self.cond = threading.Condition()
        self.queues: dict[str, list[int]] = {v["name"]: [] for v in record.views}
        self.running: dict[str, set[int]] = {v["name"]: set() for v in record.views}     # the hours a view keeps now
        self.first: set[str] = set()          # views that hold an hour
        self.jobs: dict[int, dict] = {}
        self.told = threading.Lock()
        self.finished = collections.deque()
        self.closed = False
        self.at_once = getattr(record, "hours_at_once", lambda threads: 1)
        self.threads = [threading.Thread(target=self._work, args=(v,), daemon=True, name=f"store-{v['name']}-{n}")
                        for v in record.views for n in range(MOST_HOURS_AT_ONCE if hasattr(record, "hours_at_once") else 1)]
        if hasattr(record, "convert_ahead"):
            self.threads.append(threading.Thread(target=self._ahead, daemon=True, name="store-ahead"))
        for thread in self.threads:
            thread.start()

    def submit(self, history: Path) -> int | None:
        """Queue ``history``'s hour in every view that does not hold it yet; its hour (None between whole hours)."""

        hour, _ = whole_hour(history, self.record.start)
        if hour is None:
            return None
        with self.cond:
            if hour in self.jobs:
                return hour
        source = _source_key(history)
        todo = [v["name"] for v in self.record.views if not self.record.held(v["name"], hour, source)]
        with self.cond:
            if hour in self.jobs:
                return hour
            if not todo:
                self.finished.append((Path(history), hour, []))
            else:
                self.jobs[hour] = {"history": Path(history), "source": source, "left": set(todo), "rows": []}
                for name in todo:
                    self.queues[name].append(hour)
                    self.queues[name].sort()
            self.cond.notify_all()
        return hour

    def _next_to_convert(self) -> int | None:
        """The next hour no view has started, once the hours under way are converted; one hour ahead at most."""

        running = set().union(*self.running.values())
        waiting = [hour for hour in sorted(self.jobs) if hour not in running and self.jobs[hour]["left"]]
        under_way = [hour for hour in self.jobs if hour in running]
        done = lambda hour: self.record.converted(self.jobs[hour]["history"], hour)   # noqa: E731
        if not waiting or not under_way or not all(done(hour) for hour in under_way) or any(done(h) for h in waiting):
            return None
        return waiting[0] if self.record.converts_ahead() else None

    def _ahead(self) -> None:
        """Convert the next hour while this one is imported.

        THE BREAKAGE THIS PREVENTS (60 km globe, 27 Nov 2026: 18.2 s to keep and tile an hour the card stepped in 5 to
        8): the converter waited for the import before it, though the two share nothing, so a store that fell behind the
        forecast stayed behind by both."""

        while True:
            with self.cond:
                hour = self._next_to_convert()
                while hour is None and not self.closed:
                    self.cond.wait(0.25 if self.jobs else None)
                    hour = self._next_to_convert()
                if self.closed:
                    return
                job = self.jobs[hour]
            self.record.convert_ahead(job["history"], hour, job["source"])

    def _share(self, view: dict) -> int:
        busy = {v["name"]: v for v in self.record.views if self.queues[v["name"]] or self.running[v["name"]]}
        busy[view["name"]] = view
        total = sum(int(v.get("points") or 1) for v in busy.values())
        return max(2, round(self.record.cpu_threads * int(view.get("points") or 1) / total))

    def _may_start(self, view: dict) -> bool:
        """Whether the view starts its next hour now: nothing of it is under way, or its cores hold one more beside."""

        name = view["name"]
        beside = len(self.running[name])
        return bool(self.queues[name]) and (not beside or (name in self.first and
                                                           beside < self.at_once(self._share(view))))

    def _work(self, view: dict) -> None:
        name = view["name"]
        while True:
            with self.cond:
                while not self._may_start(view) and not (self.closed and not self.queues[name]):
                    self.cond.wait()
                if not self.queues[name]:
                    return
                share = self._share(view)
                hours = min(self.at_once(share) if name in self.first else 1,
                            len(self.running[name]) + len(self.queues[name]))
                threads = max(2, share // max(1, hours))
                hour = self.queues[name].pop(0)
                self.running[name].add(hour)
                job = self.jobs[hour]
            try:
                row = self.record._keep_view_hour_locked(view, job["history"], hour, job["source"], threads)
            except Exception as error:  # noqa: BLE001 -- said in the hour's rows, never lost with the thread
                row = {"view": name, "hour": hour, "ok": False, "refusal": f"{type(error).__name__}: {error}"}
            with self.cond:
                self.running[name].discard(hour)
                if row is None or row.get("ok"):
                    self.first.add(name)
                if row is not None:
                    job["rows"].append(row)
                job["left"].discard(name)
                self.cond.notify_all()
            self._tell()

    def _tell(self) -> None:
        """Hand back every hour kept in all its views, up to the first that is not."""

        with self.told:
            while True:
                with self.cond:
                    hour = min(self.jobs, default=None)
                    if hour is None or self.jobs[hour]["left"]:
                        return
                    job = self.jobs[hour]
                try:
                    rows = self.record._hour_done(hour, job["rows"])
                except Exception as error:  # noqa: BLE001
                    rows = job["rows"] + [{"view": "index", "hour": hour, "ok": False,
                                           "refusal": f"the index was not written: {type(error).__name__}: {error}"}]
                with self.cond:
                    del self.jobs[hour]
                    self.finished.append((job["history"], hour, rows))
                    self.cond.notify_all()

    def take(self, timeout: float = 0.0) -> list[tuple[Path, int, list[dict]]]:
        """The hours done since the last call, as (history, hour, rows); waits up to ``timeout`` for one."""

        with self.cond:
            if not self.finished and timeout > 0:
                self.cond.wait(timeout)
            out = list(self.finished)
            self.finished.clear()
            return out

    def busy(self) -> bool:
        with self.cond:
            return bool(self.jobs) or bool(self.finished)

    def close(self) -> None:
        """Queued hours are dropped; a view-hour under way is finished (never cut half-written)."""

        with self.cond:
            self.closed = True
            for queue in self.queues.values():
                queue.clear()
            self.cond.notify_all()
        for thread in self.threads:
            thread.join()
        if hasattr(self.record, "drop_frames"):
            self.record.drop_frames()


def _drawing(mesh: Path) -> dict:
    """The place's units and the globe's central meridian of a mesh, as the product door draws its maps."""

    out: dict = {}
    try:
        place = render_door.units_place(mesh)
        if place is not None:
            out["units_place"] = place
        meridian = render_door.globe_central_meridian(mesh)
        if meridian is not None:
            out["globe_central_meridian"] = meridian[0]
    except Exception as error:  # noqa: BLE001 -- the maps still draw, in the renderer's own defaults
        out["note"] = f"not read from the mesh: {type(error).__name__}: {error}"
    return out


def _grid_label(view: dict) -> str:
    """The headline a view's maps carry: ``Globe 54 km``, ``Tier 2.3 km``."""

    km = view.get("spacing_km") or 0.0
    text = f"{km:.1f}" if km < 10 else f"{km:.0f}"
    kind = {"globe": "Globe", "domain": "Domain"}.get(view.get("role"), "Tier")
    return f"{kind} {text} km"[:32]


def _hour_variables(run_json: Path, hour: int) -> list[str]:
    try:
        run = json.loads(Path(run_json).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return list(((run.get("hours") or {}).get(str(hour)) or {}).get("variables") or [])


def keep_histories(record: Record, histories: list[Path]) -> dict:
    """Every hour of ``histories`` into ``record``, in time order; ``{kept, refused, seconds}``."""

    started = time.monotonic()
    kept = refused = 0
    whole, between = split_whole_hours(histories, record.start)
    if between:
        line = between_hours_line(between)
        print(f"STORE {line}", flush=True)
        record.refresh_index(not_kept=[line])
    if hasattr(record, "pipeline"):
        # Every hour queued at once: each view starts the next as soon as its cores are free.
        pipe = record.pipeline()
        try:
            wanted = {h for h in (pipe.submit(history) for history in whole) if h is not None}
            while wanted:
                for _, hour, rows in pipe.take(timeout=5.0):
                    wanted.discard(hour)
                    for row in rows:
                        kept += bool(row["ok"])
                        refused += not row["ok"]
        finally:
            pipe.close()
        whole = []
    for history in whole:
        for row in record.keep_hour(history):
            kept += bool(row["ok"])
            refused += not row["ok"]
    return {"kept": kept, "refused": refused, "between_hours": len(between),
            "seconds": round(time.monotonic() - started, 1)}


def _alive(pid: int | None) -> bool:
    if not pid:
        return True
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


FORECAST_ENDED = "store-forecast-ended.json"
NATIVE_RECEIPT = "native-physics-receipt.json"
DURABLE_SUFFIX = ".durable.json"
# Tries of one hour once the forecast has ended, before the hour is named as not kept and the follow stops.
ENDED_TRIES = 2


def forecast_outcome(forecast_dir: Path, done_file: Path | None, *, forecast_pid: int | None,
                     assume_ended: bool = False) -> dict:
    """What the forecast did: ``{"state": running|completed|died, "rc", "why"}``. Read from the forecast's own
    end mark (``done_file``: the forecast door's JSON, or a live cycle's ``rc N`` line), else its receipts (the
    WOOF-ArWen route's forecast-receipt.json; the MPAS route's native-physics-receipt.json ``completed``), else its
    process: gone with no receipt saying it completed is a forecast that died."""

    from .products_door import FORECAST_RECEIPT

    forecast_dir = Path(forecast_dir)
    if done_file is not None and done_file.exists():
        try:
            text = done_file.read_text(encoding="utf-8").strip()
        except OSError:
            text = ""
        rc = None
        state = None
        why = None
        try:
            doc = json.loads(text) if text.startswith("{") else None
        except ValueError:
            doc = None
        if isinstance(doc, dict):
            rc, state, why = doc.get("rc"), doc.get("state"), doc.get("why")
        else:
            match = re.search(r"-?\d+", text)
            rc = int(match.group(0)) if match else None
        if state not in ("completed", "died"):
            state = "completed" if rc == 0 else "died"
        return {"state": state, "rc": rc, "why": why or (f"forecast exit status {rc}" if rc is not None
                                                          else f"{done_file.name} written")}
    receipt = forecast_dir / FORECAST_RECEIPT
    if receipt.is_file():
        try:
            status = str(json.loads(receipt.read_text(encoding="utf-8")).get("status") or "")
        except (OSError, ValueError):
            status = ""
        died = bool(status) and status not in ("passed", "completed", "ok")
        return {"state": "died" if died else "completed", "rc": None, "why": f"{FORECAST_RECEIPT} status {status!r}"}
    if forecast_pid and _alive(forecast_pid):
        return {"state": "running", "rc": None, "why": None}
    # From here the forecast's process is gone (or, with assume_ended, the caller knows it is not running).
    gone = bool(forecast_pid) or assume_ended
    native = forecast_dir / NATIVE_RECEIPT
    if native.is_file():
        try:
            completed = bool(json.loads(native.read_text(encoding="utf-8")).get("completed"))
        except (OSError, ValueError):
            completed = False
        if completed:
            return {"state": "completed", "rc": None, "why": f"{NATIVE_RECEIPT} completed"}
        if gone:
            return {"state": "died", "rc": None, "why": f"it ended and {NATIVE_RECEIPT} says completed: false"}
    if gone:
        return {"state": "died", "rc": None, "why": "it ended with no receipt saying it completed"}
    return {"state": "running", "rc": None, "why": None}


def _views_at_once(views: int) -> int:
    """How many views an hour keeps side by side: WOOF_HEX_KEEP_VIEWS_AT_ONCE (a whole number, 1 or more), else all."""

    text = os.environ.get("WOOF_HEX_KEEP_VIEWS_AT_ONCE", "").strip()
    if not text:
        return max(1, views)
    try:
        value = int(text)
    except ValueError as error:
        raise StoreError(f"WOOF_HEX_KEEP_VIEWS_AT_ONCE={text!r} is not a whole number") from error
    if value < 1:
        raise StoreError(f"WOOF_HEX_KEEP_VIEWS_AT_ONCE={value} keeps no view; give 1 or more")
    return max(1, min(value, views))


def _durable_marks(forecast_dir: Path) -> bool:
    """Whether this forecast writes a ``<history>.durable.json`` beside each history once it is whole."""

    return any(Path(forecast_dir).glob("*history.*.nc" + DURABLE_SUFFIX))


#: Expected schema string written into ``<history>.durable.json`` by ``history_writer``.
DURABLE_MARKER_SCHEMA = "gpuwm.hex-history-durable/v1"


def _marker_status(history: Path) -> tuple[bool, str | None]:
    """Validate ``history`` and its ``.durable.json`` marker without coercive type casts.

    Returns ``(True, None)`` when admissible, else ``(False, reason)`` distinguishing missing file,
    missing marker, malformed marker, and mismatched file identity.  Any marker declaring ``schema``
    must match ``DURABLE_MARKER_SCHEMA`` and carry valid ``file``, integer ``bytes``, and integer
    ``mtime_ns`` matching ``history`` on disk; minimal schema-less markers (such as ``{}`` in
    ``test_store_record.py:test_an_hour_is_kept_as_soon_as_its_durable_mark_appears``) still require
    a real file on disk and exact non-coerced validation of every declared field.
    """
    try:
        if not history.is_file():
            return False, f"{history.name} is missing on disk"
        stat = history.stat()
    except OSError as error:
        return False, f"{history.name} could not be stat'd ({error})"
    marker = history.with_name(history.name + DURABLE_SUFFIX)
    if not marker.is_file():
        return False, f"{history.name} has no {DURABLE_SUFFIX} mark: the forecast was writing it when it ended"
    try:
        receipt = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return False, f"{history.name} has a malformed {DURABLE_SUFFIX} mark ({error})"
    if not isinstance(receipt, dict):
        return False, f"{history.name} has a malformed {DURABLE_SUFFIX} mark (not a JSON object)"
    if "schema" in receipt:
        if receipt.get("schema") != DURABLE_MARKER_SCHEMA:
            return False, f"{history.name} {DURABLE_SUFFIX} mark has unexpected schema {receipt.get('schema')!r}"
        for req in ("file", "bytes", "mtime_ns"):
            if req not in receipt:
                return False, f"{history.name} {DURABLE_SUFFIX} mark is missing required field {req!r}"
    if "file" in receipt:
        val = receipt["file"]
        if not isinstance(val, str) or val != history.name:
            return False, f"{history.name} {DURABLE_SUFFIX} mark names {val!r}"
    if "bytes" in receipt:
        val = receipt["bytes"]
        if type(val) is not int or val < 0:
            return False, f"{history.name} {DURABLE_SUFFIX} mark has non-integer bytes {val!r}"
        if val != stat.st_size:
            return False, f"{history.name} size {stat.st_size} != {DURABLE_SUFFIX} bytes {val}"
    if "mtime_ns" in receipt:
        val = receipt["mtime_ns"]
        if type(val) is not int or val < 0:
            return False, f"{history.name} {DURABLE_SUFFIX} mark has non-integer mtime_ns {val!r}"
        if val != stat.st_mtime_ns:
            return False, f"{history.name} mtime_ns {stat.st_mtime_ns} != {DURABLE_SUFFIX} mtime_ns {val}"
    return True, None


def _whole_file(history: Path, durable: bool) -> bool:
    if not durable:
        return history.is_file()
    ok, _reason = _marker_status(history)
    return ok


#: How often a follow looks for new durable marks once the forecast writes them (seconds).
MARK_POLL_SECONDS = 2.0
#: The folder mark a writer that publishes ``.durable.json`` marks puts down before its first frame
#: (``history_writer.atomic_write``).
DURABLE_PROTOCOL = ".history-durable-v1"


def _marks_in_use(forecast_dir: Path) -> bool:
    """Whether this forecast publishes a durable mark per history (its folder mark, or any mark already there)."""
    return (Path(forecast_dir) / DURABLE_PROTOCOL).is_file() or _durable_marks(forecast_dir)


def record_forecast(record: Record, forecast_dir: Path, outcome: dict, *, failed: dict) -> dict:
    """The forecast block of the store's index: what the forecast did, the whole hours it left on disk, the hours the
    store holds in every view, and each hour on disk it does not hold with why. THE BREAKAGE THIS PREVENTS
    (store-is-the-record proof, 24 Nov 2026): a forecast killed part-way left a store with no word of what happened."""

    from .products_door import discover_histories

    try:
        histories = sorted(discover_histories(forecast_dir), key=lambda p: p.name)
    except Exception:  # noqa: BLE001 -- no history on disk at all
        histories = []
    whole, _between = split_whole_hours(histories, record.start)
    durable = _marks_in_use(forecast_dir)
    index = record.refresh_index()
    kept = set(index.get("hours_in_every_view") or [])
    on_disk: list[int] = []
    not_kept: dict[str, str] = {}
    for history in whole:
        hour = whole_hour(history, record.start)[0]
        on_disk.append(hour)
        if durable:
            ok, reason = _marker_status(history)
            if not ok:
                # Never certify an unmarked/corrupted/replaced file in hours_kept even if an earlier version was kept.
                kept.discard(hour)
                not_kept[str(hour)] = reason or (
                    f"{history.name} has no {DURABLE_SUFFIX} mark: the forecast was writing it when it ended, "
                    "so it is not a whole hour"
                )
                continue
        if hour in kept:
            continue
        not_kept[str(hour)] = failed.get(history.name) or "not kept in every view (see the receipts)"
    block = {**outcome, "hours_on_disk": sorted(on_disk), "hours_kept": sorted(h for h in on_disk if h in kept),
             "not_kept": not_kept,
             "recorded_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    record.refresh_index(forecast=block)
    return block


def follow(record: Record, forecast_dir: Path, *, poll_seconds: float = 30.0, settle_seconds: float = 60.0,
           until_hour: int | None = None, stop_after_idle_seconds: float = 6 * 3600.0,
           forecast_pid: int | None = None, done_file: Path | None = None) -> dict:
    """Keep each history of a running forecast as it finishes: a history is finished when a later one exists, the
    forecast's receipt is written, the forecast process (``forecast_pid``) has ended, or it has not changed for
    ``settle_seconds``. Returns when the hour ``until_hour`` (or, without it, the last history once the forecast has
    ended: its receipt written or its process gone) is kept.

    Started before the forecast has written anything, it waits: for the forecast folder, then for its first history.
    THE BREAKAGE THIS PREVENTS (store-is-the-record proof, 24 Nov 2026): `store --follow` started with the forecast
    exited 2 ("holds no cuda-history.*.nc or history.*.nc frame"), so a live cycle, which starts its keeper on an
    empty forecast folder, would have kept no hour at all."""

    from .products_door import FORECAST_RECEIPT, discover_histories

    started = time.monotonic()
    last_change = time.monotonic()
    done: set[str] = set()
    between_named: set[str] = set()
    hours: list[int] = []
    waiting_said = False
    # Once the forecast has ended: each hour's tries, and the hours given up on with why (named in the index).
    tries: dict[str, int] = {}
    failed: dict[str, str] = {}
    outcome = {"state": "running"}
    ended = False
    # Hours go to the store's pipeline as they become whole and come back once every view holds them, so a view
    # starts hour N+1 as soon as it has finished N (a stand-in record without one keeps hour by hour).
    pipe = record.pipeline() if hasattr(record, "pipeline") else None
    in_flight: set[str] = set()

    def settle(history: Path, rows: list[dict]) -> None:
        nonlocal last_change
        if all(row["ok"] for row in rows):
            done.add(history.name)
            last_change = time.monotonic()
        elif ended:
            tries[history.name] = tries.get(history.name, 0) + 1
            if tries[history.name] >= ENDED_TRIES:
                failed[history.name] = "; ".join(sorted({str(r.get("refusal")) for r in rows if not r["ok"]}))
                print(f"STORE {history.name} not kept after {ENDED_TRIES} tries: {failed[history.name]}",
                      flush=True)

    def collect(timeout: float) -> None:
        for history, _hour, rows in pipe.take(timeout=timeout):
            in_flight.discard(history.name)
            settle(history, rows)

    try:
        ended_rescanned = False
        while True:
            outcome = forecast_outcome(forecast_dir, done_file, forecast_pid=forecast_pid)
            ended = outcome["state"] != "running" or (Path(forecast_dir) / FORECAST_RECEIPT).is_file()
            if ended and getattr(record, "cpu_threads_ended", 0) > getattr(record, "cpu_threads", 0):
                record.cpu_threads = record.cpu_threads_ended     # the forecast's host side needs its cores no more
            try:
                histories = sorted(discover_histories(forecast_dir), key=lambda p: p.name)
            except Exception:  # noqa: BLE001 -- a forecast folder that does not exist yet, or holds no history yet
                histories = []
            if not histories and not waiting_said:
                print(f"STORE follow: waiting for the first history in {forecast_dir}", flush=True)
                waiting_said = True
            # When the folder advertises the durable-marker protocol (.history-durable-v1) or already holds any
            # .durable.json mark, EVERY history (including F000 and terminal scans) is whole ONLY when its own
            # matching .durable.json marker is present and valid. Legacy unmarked folders retain age/later heuristics.
            marks = _marks_in_use(forecast_dir)
            whole, between = split_whole_hours(histories, record.start)
            fresh = [h for h in between if h.name not in between_named]
            if fresh:
                between_named.update(h.name for h in fresh)
                line = between_hours_line(sorted((h for h in between), key=lambda p: p.name))
                print(f"STORE {line}", flush=True)
            for position, history in enumerate(whole):
                if history.name in done or history.name in failed or history.name in in_flight:
                    continue
                if marks:
                    ok, reason = _marker_status(history)
                    if not ok:
                        if ended and ended_rescanned:
                            failed[history.name] = reason or (
                                f"no {DURABLE_SUFFIX} mark: the forecast was writing it when it ended"
                            )
                            print(f"STORE {history.name} not kept: {failed[history.name]}", flush=True)
                        continue
                else:
                    later = position + 1 < len(whole) or any(b.name > history.name for b in between)
                    try:
                        age = time.time() - history.stat().st_mtime
                    except OSError:
                        continue  # file vanished or replaced mid-scan; retry on next poll
                    if not (later or ended or age >= settle_seconds):
                        continue
                if pipe is not None:
                    pipe.submit(history)
                    in_flight.add(history.name)
                else:
                    settle(history, record.keep_hour(history))
            if pipe is not None:
                collect(0.0)
            hours = sorted(whole_hour(h, record.start)[0] for h in whole if h.name in done)
            if until_hour is not None and until_hour in hours:
                break
            if ended and not ended_rescanned:
                # Re-scan once after observing terminal status so a final history/marker written concurrently
                # with FORECAST_ENDED is never missed.
                ended_rescanned = True
                continue
            if ended and not in_flight and all(h.name in done or h.name in failed for h in whole):
                if until_hour is not None and until_hour not in hours:
                    print(f"STORE follow: the forecast ended before F{until_hour:03d}; kept {_hours_text(hours)}",
                          flush=True)
                break
            if not in_flight and time.monotonic() - last_change > stop_after_idle_seconds:
                print(f"STORE follow: no new history for {stop_after_idle_seconds / 3600:.1f} h; stopping",
                      flush=True)
                break
            # Marks make a short look cheap and exact: a kept hour then starts within MARK_POLL_SECONDS of its
            # mark. With hours under way, a finished one wakes the look at once.
            wait = min(poll_seconds, MARK_POLL_SECONDS) if _marks_in_use(forecast_dir) else poll_seconds
            if pipe is not None and in_flight:
                collect(wait)
            else:
                time.sleep(wait)
    finally:
        if pipe is not None:
            pipe.close()
    if between_named:
        record.refresh_index(not_kept=[between_hours_line(sorted(
            (Path(forecast_dir) / name for name in between_named), key=lambda p: p.name))])
    summary = {"kept_hours": hours, "between_hours": len(between_named),
               "seconds": round(time.monotonic() - started, 1)}
    if outcome["state"] != "running":
        summary["forecast"] = record_forecast(record, forecast_dir, outcome, failed=failed)
    return summary


# ------------------------------------------------------------------------------------------------------ redraw


def _parse_hours(text: str, stored: list[int]) -> list[int]:
    if text in ("all", "", None):
        return list(stored)
    hours: list[int] = []
    for part in str(text).split(","):
        part = part.strip().lower().lstrip("f")
        if not part:
            continue
        first, sep, last = part.partition("-")
        try:
            a = int(first)
            b = int(last.lstrip("f")) if sep else a
        except ValueError:
            raise StoreError(f"--hours {text!r}: '{part}' is not an hour or a range (0-6, f006, all)") from None
        hours.extend(range(a, b + 1))
    missing = [h for h in hours if h not in stored]
    if missing:
        raise StoreError(f"the store holds hours {_hours_text(stored)}; it has no F{missing[0]:03d}"
                         + (f" (nor {len(missing) - 1} more asked for)" if len(missing) > 1 else ""))
    return sorted(dict.fromkeys(hours))


def _hours_text(hours: list[int]) -> str:
    if not hours:
        return "none"
    runs, start = [], hours[0]
    for a, b in zip(hours, hours[1:] + [None]):
        if b != a + 1:
            runs.append(f"F{start:03d}" if start == a else f"F{start:03d}-F{a:03d}")
            start = b
    return ", ".join(runs)


def catalog(renderer_exe: Path, view_root: Path, work: Path, *, heavy: bool, env: dict,
            saved_import: Path | None = None, bare_frame: str | None = None) -> dict:
    """The renderer's catalog of a view's store, read from the store alone (``--from-import``): slug -> (kind,
    status, detail). Asked with the bare frame's box, it lists as excluded what has no bare frame (a composed canvas
    of several panels), so ``all`` leaves it out and a named one is refused before anything is drawn."""

    work.mkdir(parents=True, exist_ok=True)
    command = [str(renderer_exe), "--store-root", str(view_root), "--out-dir", str(work),
               "--from-import", str(saved_import or view_root / "import.json"), "--list-products"]
    if heavy:
        command.append("--heavy")
    if bare_frame is not None:
        command += ["--bare-frame", bare_frame]
    result = subprocess.run(command, capture_output=True, text=True, errors="replace", env=env)
    if result.returncode != 0:
        tail = [l for l in (result.stderr or "").splitlines() if l.strip()]
        raise StoreError(f"rw_wrfbatch could not list the products of {view_root}: {tail[-1] if tail else 'no stderr'}")
    rows = {}
    for line in result.stdout.splitlines():
        parts = line.split("\t")
        if parts[0] == "PRODUCT" and len(parts) >= 5:
            kind = parts[2]
            # A row whose code starts "opt-in" (the renderer's ensemble families and its new rows drawn only when
            # named, rw-wrfbatch NAMED_ONLY_CODE) is drawn when named and never by ``all``: its kind says so here.
            if len(parts) >= 6 and parts[5].startswith("opt-in") and kind != "heavy":
                kind = OPT_IN_KIND
            rows[parts[1]] = (kind, parts[3], parts[4])
    if not rows:
        raise StoreError(f"rw_wrfbatch listed no products from {view_root}")
    return rows


#: The kind of a catalog row drawn only when it is named (its code starts "opt-in"): ``all`` leaves it out. THE
#: BREAKAGE THIS PREVENTS (globe chart rows, 27 Nov 2026): five new rows joined every default tile run, +10.4 % bytes
#: on the 60 km table run, where new capabilities ship opt-in.
OPT_IN_KIND = "opt-in"

HEAVY_PLANE_NAMES = frozenset({"ncape", "sbncape", "mlncape", "muncape"})


def is_heavy_plane(name: str) -> bool:
    """A plane or product of the heavy family (the ECAPE family and its kin), by the renderer's own rule
    (rw-wrfbatch ``is_heavy_wrf_diagnostic``: any name holding "ecape", and the normalized CAPE solves), with or
    without the store's ``wrf_`` prefix and ``var:``. Off by default everywhere (owner's rule, 23 Nov 2026)."""

    key = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    key = key[4:] if key.startswith("var_") else key
    base = key[4:] if key.startswith("wrf_") else key
    return "ecape" in key or base in HEAVY_PLANE_NAMES


def _is_heavy_row(slug: str, kind: str) -> bool:
    return kind == "heavy" or (slug.startswith("var:") and is_heavy_plane(slug[4:]))


def checked_products(products: str, rows: dict, planes: set[str], view: str, *, heavy: bool,
                     skipped: list[str] | None = None) -> list[str]:
    """The slugs to draw: ``all`` is every product the store can draw (no heavy one without ``heavy``); a named one
    the store cannot draw is refused with the plane it lacks. Given ``skipped`` (``--only-drawable``), a named one
    the store cannot draw is put there, with its reason, instead of stopping the redraw: a caller drawing a long list
    on several views (the globe feed) gets every one a view can draw."""

    asked = [p.strip() for p in str(products).split(",") if p.strip()]
    if not asked:
        raise StoreError("--products names nothing; give a slug from the renderer's list or 'all'")
    if skipped is not None:
        out: list[str] = []
        for slug in asked:
            try:
                out.extend(checked_products(slug, rows, planes, view, heavy=heavy))
            except StoreError as error:
                skipped.append(f"{view} {error}")
        return list(dict.fromkeys(out))
    out = []
    for slug in asked:
        if slug == "all":
            # Nothing of the heavy family without --heavy: neither its products nor its raw planes (var:). THE BREAKAGE
            # THIS PREVENTS (store-is-the-record proof 2, 24 Nov 2026): from a store kept with --heavy, `all` rendered
            # var:ecape_el, var:ecape_lfc and var:wrf_ecape_cape, since only rows of kind "heavy" were left out.
            out.extend(s for s, (kind, status, _d) in sorted(rows.items())
                       if status == "renderable" and kind != OPT_IN_KIND and (heavy or not _is_heavy_row(s, kind)))
            continue
        if slug.startswith("var:") and is_heavy_plane(slug[4:]) and not heavy:
            raise StoreError(f"{slug}: a plane of the heavy family (the ECAPE family and its kin, off by default); "
                             "ask for it with --heavy")
        if slug.startswith("var:"):
            name = slug[4:]
            stored = name if name in planes else f"wrf_{name}" if f"wrf_{name}" in planes else None
            if stored is None:
                also = "" if name.startswith("wrf_") else f" (nor wrf_{name})"
                raise StoreError(f"{slug}: the store's {view} view holds no plane {name}{also}; "
                                 f"its {len(planes)} planes are listed under views.{view}.planes in index.json")
            out.append(slug)
            continue
        row = rows.get(slug)
        if row is None:
            raise StoreError(f"{slug}: not in the renderer's product list; `woof hex redraw RUN --list` lists what "
                             "this store can draw")
        kind, status, detail = row
        if kind == "heavy" and not heavy:
            raise StoreError(f"{slug}: a heavy product (the ECAPE family and its kin about double the work); "
                             "ask for it with --heavy")
        if status != "renderable":
            raise StoreError(f"{slug}: the store's {view} view cannot draw it: {status} -- {detail}")
        out.append(slug)
    return list(dict.fromkeys(out))


def _views_for(index: dict, asked: str, bare_box: list[float] | None) -> list[dict]:
    views = index["plan"]["views"]
    names = [v["name"] for v in views]
    if asked in ("all",):
        return views
    if asked == "auto" or (asked is None and bare_box is not None):
        if bare_box is None:
            raise StoreError("--view auto picks the views a --bare-frame box needs; name a view for a map "
                             f"({', '.join(names)})")
        return [v for v in views if _overlaps(v["inside"], bare_box)] or views[:1]
    if asked is None:
        raise StoreError(f"name a view: {', '.join(names)} (or all)")
    picked = [v for v in views if v["name"] in [a.strip() for a in asked.split(",")]]
    unknown = sorted(set(a.strip() for a in asked.split(",")) - {v["name"] for v in picked})
    if unknown:
        raise StoreError(f"--view {unknown[0]}: this store's views are {', '.join(names)}")
    return picked


def _overlaps(inside: list[float], box: list[float]) -> bool:
    w, e, s, n = inside
    bw, be, bs, bn = box
    if n < bs or s > bn:
        return False
    if e - w >= 359.0 or be - bw >= 359.0:
        return True
    for shift in (-360.0, 0.0, 360.0):
        if w + shift <= be and e + shift >= bw:
            return True
    return False


def redraw(store: Path, *, products: str, hours: str = "all", view: str | None = None, out: Path,
           size: str | None = None, bare_frame: str | None = None, heavy: bool = False,
           renderer_exe: str | None = None, basemap_dir: str | None = None,
           source_label: str | None = None, check_renderer: bool = True, only_drawable: bool = False) -> dict:
    """Draw ``products`` for ``hours`` of the kept store ``store`` into ``out``, from the store alone.

    Maps file as the product door files them (``<out>/<view>/<product>/<valid-day>/<label>_<view>_<product>_fNNN.png``).
    With ``bare_frame`` (``W,E,S,N``) each product is one bare equirectangular frame of that box an hour,
    ``<out>/bare/<product>/fNNN.png``, composed from every view the box touches, finest over coarsest."""

    store = Path(store)
    index = read_index(store)
    written_path = (index.get("renderer") or {}).get("path")
    exe = render_door.resolve_renderer_exe(
        renderer_exe or (written_path if written_path and Path(written_path).is_file() else None))
    written_sha = (index.get("renderer") or {}).get("sha256")
    this_sha = render_door.sha256_file(exe)
    if check_renderer and written_sha and written_sha != this_sha:
        print(f"REDRAW renderer {this_sha[:12]} is not the {written_sha[:12]} that wrote this store: the maps are "
              "drawn, but byte parity with the run's own maps holds only with that build", flush=True)
    box = None
    if bare_frame is not None:
        try:
            box = [float(x) for x in bare_frame.split(",")]
            assert len(box) == 4
        except (ValueError, AssertionError):
            raise StoreError(f"--bare-frame {bare_frame!r} is not W,E,S,N degrees") from None
    if box is not None and index.get("plain"):
        raise StoreError(f"{store} is a plain store (no index.json): it records no view's box, so no bare frame can be "
                         "laid from it; draw maps, or keep the run through the product door")
    views = _views_for(index, view, box)
    if size is None:
        size = "2048x1024" if box is not None else "1400x1000"
    try:
        width, height = (int(x) for x in size.lower().split("x"))
    except ValueError:
        raise StoreError(f"--size {size!r} is not WIDTHxHEIGHT") from None
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    work_root = out / f".redraw-work-{os.getpid()}"
    basemap = render_door.resolve_basemap_dir(exe, basemap_dir)
    env = render_door.renderer_environment(basemap)
    drawing = index.get("drawing") or {}
    if drawing.get("units_place") and render_door.UNITS_PLACE_ENV not in os.environ:
        env[render_door.UNITS_PLACE_ENV] = drawing["units_place"]
    if render_door.engine_accepts(exe, "--source-label") and source_label is None:
        source_label = "Hex forecast"
    # ``all`` leaves out the heat stress and wind chill maps with nothing to show; one named beside it is drawn.
    asked = {p.strip() for p in str(products).split(",")}
    waits = render_door.when_shown_arguments(
        exe, [p for p in render_door.HEAT_AND_COLD_PRODUCTS if p not in asked]) if "all" in asked else []
    started = time.monotonic()
    drawn: list[str] = []
    refused: list[str] = []
    skipped: list[str] = []
    not_drawable: list[str] = []
    plan: list[tuple[dict, list[str], list[int], list[int]]] = []
    try:
        # Everything is checked before anything is drawn: a product the store cannot draw stops the redraw by name.
        for v in views:
            view_root = store / v["name"]
            if not (view_root / "import.json").is_file() and not index.get("plain"):
                raise StoreError(f"the store's {v['name']} view holds no hour yet ({view_root}/import.json is absent)")
            saved_path = _saved_import_for(view_root, work_root)
            v = dict(v, saved_import=str(saved_path))
            saved = json.loads(saved_path.read_text(encoding="utf-8"))
            stored = [int(s) for s in saved.get("stored_slots") or []]
            wanted = _parse_hours(hours, stored)
            contents = view_contents(view_root)
            rows = catalog(exe, view_root, work_root / f"catalog-{v['name']}", heavy=heavy, env=env,
                           saved_import=saved_path, bare_frame=bare_frame)
            slugs = checked_products(products, rows, set(contents["planes"]), v["name"], heavy=heavy,
                                     skipped=not_drawable if only_drawable else None)
            plan.append((v, slugs, wanted, stored))
        if only_drawable and not any(slugs for _v, slugs, _w, _s in plan):
            raise StoreError("no view of the store can draw any of --products: " + "; ".join(not_drawable[:6]))
        layer_under: Path | None = None
        bare_slugs: dict[str, str] = {}
        for position, (v, slugs, wanted, stored) in enumerate(plan):
            view_root = store / v["name"]
            raw = work_root / f"raw-{v['name']}"
            saved_import = v["saved_import"]
            if box is not None:
                # A layer finds the frame below it by file name, and the renderer names a file by its grid's label:
                # every view's frames are drawn under one label (no bare frame shows it), so they share their names.
                doc = json.loads(Path(saved_import).read_text(encoding="utf-8"))
                doc["grid"] = dict(doc.get("grid") or {}, label="bare frame", name=None)
                saved_import = str(work_root / f"bare-import-{v['name']}.json")
                _write_json(Path(saved_import), doc)
            # Every stored hour is one renderer start; a few hours are one start each.
            passes = ([None] if wanted == stored else wanted) if slugs else []
            raw.mkdir(parents=True, exist_ok=True)
            for hour in passes:
                command = [str(exe), "--store-root", str(view_root), "--from-import", saved_import,
                           "--out-dir", str(raw), "--products", ",".join(slugs), "--frames",
                           "all" if hour is None else str(stored.index(hour)), "--width", str(width),
                           "--height", str(height)]
                tag = "all hours" if hour is None else f"F{hour:03d}"
                if heavy:
                    command.append("--heavy")
                command += waits
                if source_label is not None:
                    command += ["--source-label", source_label]
                if box is not None:
                    command += ["--bare-frame", bare_frame]
                    if position > 0 and layer_under is not None:
                        inside = v["inside"]
                        command += ["--bare-inside", ",".join(f"{x:.6f}" for x in inside),
                                    "--bare-under", str(layer_under)]
                elif (view_root / "overlays.json").is_file():
                    command += ["--overlays", str(view_root / "overlays.json")]
                raw.mkdir(parents=True, exist_ok=True)
                view_env = env
                if v.get("role") == "globe" and drawing.get("globe_central_meridian") is not None:
                    view_env = {**env, render_door.GLOBE_CENTRAL_MERIDIAN_ENV: f"{drawing['globe_central_meridian']:.2f}"}
                # Every hour asked is a renderer start of its own: they share the colour scales the run's maps hold
                # (beside the store, in the same delivered tree), else ones of this redraw's own folder.
                held = store.parent if (store.parent / render_door.SCALE_HOLD_FOLDER).is_dir() else out
                view_env = {**view_env, **render_door.scale_environment(
                    held, index.get("simulation_start"), env=view_env)}
                result = subprocess.run(command, capture_output=True, text=True, errors="replace", env=view_env)
                for line in result.stdout.splitlines():
                    if line.startswith("SKIPPED "):
                        skipped.append(f"{v['name']} {tag} {line[8:]}")
                for line in (result.stderr or "").splitlines():
                    if line.startswith("FAILED "):
                        refused.append(f"{v['name']} {tag} {line[7:]}")
                if result.returncode != 0 and not any(r.startswith(f"{v['name']} {tag}") for r in refused):
                    tail = [l for l in (result.stderr or "").splitlines() if l.strip()]
                    refused.append(f"{v['name']} {tag} rw_wrfbatch exited {result.returncode}: "
                                   f"{tail[-1] if tail else 'no stderr'}")
                for line in result.stdout.splitlines():
                    if not line.startswith("RENDERED "):
                        continue
                    slug, _, path = line[len("RENDERED "):].partition(" ")
                    png = Path(path)
                    if box is not None:
                        bare_slugs[png.name] = slug
                        continue  # bare frames stay in the layer folder until the finest view is drawn
                    match = re.search(r"_f(\d{3,})_", png.name)
                    lead_hour = int(match.group(1)) if match else (hour or 0)
                    lead = f"f{lead_hour:03d}"
                    start = index.get("simulation_start")
                    valid = None
                    if start:
                        from .products_door import _parse_stamp
                        valid = (_parse_stamp(start) + _dt.timedelta(hours=lead_hour)).isoformat()
                    name = render_door.product_file_name(index.get("label") or "hex", v["name"], slug, lead)
                    destination = render_door.place_path(out, v["name"], slug, render_door.valid_day(valid), name)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(png), str(destination))
                    drawn.append(str(destination.relative_to(out)).replace(os.sep, "/"))
            if box is not None:
                # A frame this view did not draw (a product it cannot draw, an hour its renderer skipped) is carried
                # up from the layer below, so the finest layer holds every frame. THE BREAKAGE THIS PREVENTS: only
                # the last layer's folder is filed, so a product a finer view could not draw lost its whole frame.
                if layer_under is not None:
                    for png in layer_under.glob("*.png"):
                        if not (raw / png.name).exists():
                            shutil.move(str(png), str(raw / png.name))
                layer_under = raw
        if box is not None and layer_under is not None:
            # The last layer holds every view below it: file it as <out>/bare/<product>/fNNN.png.
            for png in sorted(layer_under.glob("*.png")):
                match = re.search(r"_f(\d{3,})(?:_|\.png$)", png.name)
                slug = bare_slugs.get(png.name, png.stem)
                lead = int(match.group(1)) if match else None
                destination = out / "bare" / slug / (f"f{lead:03d}.png" if lead is not None else png.name)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(png), str(destination))
                drawn.append(str(destination.relative_to(out)).replace(os.sep, "/"))
    finally:
        shutil.rmtree(work_root, ignore_errors=True)
    summary = {"store": str(store), "views": [v["name"] for v, *_ in plan], "drawn": len(drawn),
               "refused": refused, "skipped": skipped, "not_drawable": not_drawable, "files": drawn,
               "seconds": round(time.monotonic() - started, 2),
               "renderer_sha256": this_sha, "store_renderer_sha256": written_sha}
    return summary


# --------------------------------------------------------------------------------------------------- the doors


def run_store(args) -> int:
    """``woof hex store``: keep (or extend) a run's store from its histories, hour by hour; ``--follow`` keeps each
    hour of a running forecast as it finishes."""

    from . import products_door as pd

    forecast_dir = Path(args.forecast_dir) if args.forecast_dir else None
    if args.follow and forecast_dir is None:
        raise StoreError("--follow watches a forecast folder; name it")
    if args.history:
        histories = [Path(p) for p in args.history]
    elif forecast_dir is not None:
        histories = pd.discover_histories(forecast_dir) if not args.follow else []
    else:
        raise StoreError("give the forecast folder, or --history FILE...")
    if not args.out:
        if forecast_dir is None:
            raise StoreError("--out names the delivered tree the store goes under (<out>/<case>/store)")
        args.out = str(forecast_dir / "products")
    if args.follow:
        # Nothing is written before the forecast's first history exists: the forecast door's driver creates its own
        # output folder and refuses one that is already there, and the run start and mesh may come from that folder.
        done_file = Path(args.forecast_done) if getattr(args, "forecast_done", None) else None
        waited = _wait_for_first_history(forecast_dir, forecast_pid=args.forecast_pid, done_file=done_file)
        if waited is None:
            print(f"STORE follow: the forecast ended with no history in {forecast_dir}; nothing to keep", flush=True)
            return 1
        if args.log:
            # The log goes beside the frames, in a folder that exists only now.
            stream = open(args.log, "a", encoding="utf-8", buffering=1)  # noqa: SIM115 -- the process's own output
            sys.stdout = sys.stderr = stream
    probe = histories or (pd.discover_histories(forecast_dir) if forecast_dir else [])
    if not args.simulation_start and forecast_dir is not None:
        # An MPAS suite run's maps count from its init (the request's initial_time), as the product door's do, not
        # from a resumed segment's first frame.
        request = pd.native_request(forecast_dir) or {}
        if isinstance(request.get("initial_time"), str) and request["initial_time"]:
            args.simulation_start = request["initial_time"]
    if not probe and not args.simulation_start:
        raise StoreError("no history yet to read the run start from; give --simulation-start")
    start = pd.simulation_start(args.simulation_start, forecast_dir, probe)
    receipt = pd.forecast_receipt(forecast_dir)
    mesh_text = args.mesh or pd.receipt_text(receipt, "mesh", "grid")
    if not mesh_text:
        raise StoreError("no mesh: give --mesh GRID.nc (or a forecast folder whose receipt names it)")
    case = pd.case_token(args.case, Path(mesh_text), start,
                         pd.receipt_text(receipt, "mesh_binding", "mesh") or pd.receipt_text(receipt, "admission", "mesh"))
    # The converter's zgrid: --init, else the receipt's init while it is there, else the run's own meta/zgrid.nc
    # (woof.hex.run_vertical: a run folder kept without its init keeps its height products).
    from .run_vertical import missing_line as _no_vertical, resolve_init
    init, init_from = resolve_init(args.init, pd.receipt_text(receipt, "init", "path"), forecast_dir, probe)
    if init is None:
        print(f"STORE {_no_vertical(forecast_dir)}", flush=True)
    elif init_from != "--init":
        print(f"STORE zgrid from {init_from}: {init}", flush=True)
    out_case = Path(args.store_out) if args.store_out else Path(args.out) / case
    record = Record(out_case, mesh=Path(mesh_text), init=init, start=start,
                    case=case, convert_exe=render_door.resolve_convert_exe(args.convert_exe),
                    renderer_exe=render_door.resolve_renderer_exe(args.renderer_exe), model_label=args.model_label,
                    heavy=args.heavy, cpu_threads=args.cpu_threads,
                    cpu_threads_ended=getattr(args, "cpu_threads_ended", None),
                    remap=getattr(args, "remap", None) or STORE_REMAP, keep_profile=keep_profile_of(args),
                    keep_route=getattr(args, "keep_route", None), keep_planes=reader_planes(forecast_dir))
    if getattr(args, "remap", None) and record.remap != args.remap:
        print(f"STORE {record.root} was started with --remap {record.remap} and keeps it (one store, one remap); "
              f"--remap {args.remap} starts a new store elsewhere (--store-out)", flush=True)
    if keep_profile_of(args) is not None and record.keep_profile != keep_profile_of(args):
        print(f"STORE {record.root} was started with the '{record.keep_profile}' keep profile and keeps it (one store, "
              f"one set of planes an hour); the '{keep_profile_of(args)}' profile starts a new store elsewhere "
              "(--store-out)", flush=True)
    print(f"STORE {record.root}: {len(record.views)} views: " + "; ".join(
        f"{v['name']} {v['nx']}x{v['ny']} at {v['spacing_km']} km" for v in record.views), flush=True)
    if args.follow:
        summary = follow(record, forecast_dir, until_hour=args.until_hour, forecast_pid=args.forecast_pid,
                         poll_seconds=args.poll_seconds,
                         done_file=Path(args.forecast_done) if getattr(args, "forecast_done", None) else None)
    else:
        outcome = {"state": "running"}
        if forecast_dir is not None:
            done_file = forecast_dir / FORECAST_ENDED
            outcome = forecast_outcome(forecast_dir, done_file if done_file.is_file() else None, forecast_pid=None,
                                       assume_ended=bool(getattr(args, "after_forecast", False)))
            if _marks_in_use(forecast_dir):
                # Under the durable-marker protocol, keep ONLY histories with a valid matching .durable.json mark.
                histories = [h for h in histories if _whole_file(h, True)]
        else:
            # Explicit --history list without forecast_dir: still honour any parent folder's durable-marker protocol.
            histories = [h for h in histories if not _marks_in_use(h.parent) or _whole_file(h, True)]
        summary = keep_histories(record, histories)
        if outcome["state"] != "running":
            # Kept after the fact (a forecast that died with its keeper): the index says what the forecast did.
            summary["forecast"] = record_forecast(record, forecast_dir, outcome, failed={})
    index = record.refresh_index()
    forecast = summary.get("forecast")
    if forecast and forecast.get("state") != "completed":
        print(f"STORE the forecast {forecast['state'].upper()} ({forecast.get('why')}): hours on disk "
              f"{_hours_text(forecast['hours_on_disk'])}; kept {_hours_text(forecast['hours_kept']) or 'none'}"
              + "".join(f"; F{int(h):03d} not kept: {why}" for h, why in sorted(forecast["not_kept"].items())),
              flush=True)
    print(f"STORE done {json.dumps(summary)} bytes={index.get('bytes')} hours={_hours_text(index['hours_in_every_view'])} "
          f"index={record.root / 'index.json'}", flush=True)
    if forecast and forecast.get("not_kept"):
        return 1
    return 0 if not summary.get("refused") else 1


def keep_profile_of(args) -> str | None:
    """The keep profile a command asks for: ``all`` with --record-all, else ``None``, the default (``globe`` where the
    importer keeps it, :class:`Record`)."""

    return "all" if getattr(args, "record_all", False) else None


def add_keep_arguments(parser) -> None:
    """The keep's own options, on every command that keeps a store (store, globe; the forecast door passes them on)."""

    parser.add_argument("--record-all", action="store_true",
                        help="keep every plane the importer can make (the 'all' keep profile, every store's set before "
                             "27 Nov 2026); default: the 'globe' profile, every plane the globe's tiles, soundings, "
                             "product recipes and hex's own var: maps read plus the model's own planes ('all' when the "
                             "importer predates keep profiles, said in the log). Neither imports the ECAPE family: only "
                             "--heavy does")
    parser.add_argument("--keep-route", default=None, choices=KEEP_ROUTES,
                        help=f"how each view-hour is kept (default {DEFAULT_KEEP_ROUTE}: one converter call an hour "
                             "for every view, from one read of the history, then an import a view; frame where the "
                             "converter predates --views, said in the log; frame: a converter call and an import a "
                             "view, the route before 27 Nov 2026, a proof mode). keep (no work frame) is refused by "
                             "name until the engine build carries it")


def _wait_for_first_history(forecast_dir: Path, *, forecast_pid: int | None, poll_seconds: float = 10.0,
                            give_up_seconds: float = 6 * 3600.0, done_file: Path | None = None) -> Path | None:
    """The forecast's first history, once it is on disk; ``None`` when the forecast ended (its process gone, or its
    receipt written) or nothing came for ``give_up_seconds``."""

    from .products_door import FORECAST_RECEIPT, discover_histories

    started = time.monotonic()
    said = False
    while True:
        try:
            found = discover_histories(forecast_dir)
        except Exception:  # noqa: BLE001 -- no folder or no history yet
            found = []
        if found:
            return sorted(found, key=lambda p: p.name)[0]
        if ((Path(forecast_dir) / FORECAST_RECEIPT).is_file() or not _alive(forecast_pid)
                or (done_file is not None and done_file.exists())):
            return None
        if time.monotonic() - started > give_up_seconds:
            return None
        if not said:
            print(f"STORE follow: waiting for the first history in {forecast_dir}", flush=True)
            said = True
        time.sleep(poll_seconds)


def run_redraw(args) -> int:
    store = find_store(Path(args.run))
    if args.list:
        index = read_index(store)
        print(f"STORE {store}  case {index.get('case')}  start {index.get('simulation_start')}  "
              f"{(index.get('bytes') or 0) / 1e9:.2f} GB")
        for v in index["plan"]["views"]:
            row = index["views"].get(v["name"]) or {}
            # A plain store (another route's) records no product list: saying "0 products" of a view that draws
            # hundreds misled the proof's reader.
            listed = row.get("products_renderable")
            if listed is not None:
                # A store kept with --heavy before the heavy family was listed apart: its rows are left out here too.
                plain = [p for p in listed if not is_heavy_plane(p)]
                held_heavy = len(set(row.get("products_heavy") or ()) | (set(listed) - set(plain)))
                products = f"{len(plain)} products" + (
                    f" (and {held_heavy} of the heavy family, drawn only with --heavy)" if held_heavy else "")
            else:
                products = "products not recorded (a plain store; --products all draws each it can)"
            print(f"  {v['name']:<16} {v['nx']}x{v['ny']} at {v['spacing_km']} km, holds W,E,S,N {v['inside']}; "
                  f"hours {_hours_text(row.get('hours') or [])}; {len(row.get('planes') or [])} planes; {products}")
        coverage = (index.get("plan") or {}).get("coverage")
        if coverage:
            print(f"  coverage: {coverage['cells_read_coarser_than_factor']:,} of {coverage['cells']:,} cells read "
                  f"from a grid more than {coverage['factor']}x coarser than the cell (worst {coverage['worst_ratio']}x)")
        forecast = index.get("forecast") or {}
        if forecast.get("state") and forecast["state"] != "completed":
            print(f"  the forecast {forecast['state'].upper()} ({forecast.get('why')}): it left "
                  f"{_hours_text(forecast.get('hours_on_disk') or [])}; the store holds "
                  f"{_hours_text(forecast.get('hours_kept') or []) or 'none'}")
            for hour, why in sorted((forecast.get("not_kept") or {}).items(), key=lambda kv: int(kv[0])):
                print(f"  F{int(hour):03d} not kept: {why}")
        for line in index.get("not_kept") or ():
            print(f"  not kept: {line}")
        return 0
    if getattr(args, "tiles", False):
        # The globe's data tiles, from the same store: woof.hex.store_tiles (woof hex tiles).
        if not args.out:
            raise StoreError("--out names the tile folder")
        from . import store_tiles
        return store_tiles.run_tiles(argparse.Namespace(
            run=str(store), out=args.out, products=None if args.products in (None, "all") else args.products,
            hours=args.hours, heavy=args.heavy, renderer_exe=args.renderer_exe, tiles_exe=args.tiles_exe,
            basemap_dir=args.basemap_dir, cpu_threads=args.cpu_threads, no_cells=args.no_cells, run_id=args.run_id,
            run_name=args.run_name, keep_work=args.keep_work, again=args.again, follow=False,
            no_cell_centres=args.no_cell_centres, centre_read=args.centre_read,
            default_layer=getattr(args, "default_layer", None), profile=getattr(args, "profile", None)))
    if not args.products:
        raise StoreError("--products names what to draw: a slug from the renderer's list, var:PLANE, or all")
    if not args.out:
        raise StoreError("--out names the folder the pictures go to")
    summary = redraw(store, products=args.products, hours=args.hours, view=args.view, out=Path(args.out),
                     size=args.size, bare_frame=args.bare_frame, heavy=args.heavy, renderer_exe=args.renderer_exe,
                     basemap_dir=args.basemap_dir, only_drawable=args.only_drawable)
    for line in summary["not_drawable"]:
        print(f"REDRAW not drawable here: {line}", flush=True)
    for line in summary["skipped"]:
        print(f"REDRAW skipped by the renderer: {line}", flush=True)
    for line in summary["refused"]:
        print(f"REDRAW not drawn: {line}", flush=True)
    print(f"REDRAW drawn={summary['drawn']} views={','.join(summary['views'])} seconds={summary['seconds']} "
          f"out={args.out}", flush=True)
    receipt = Path(args.out) / "redraw-receipt.json"
    _write_json(receipt, summary)
    return 0 if summary["drawn"] and not summary["refused"] else 1


def _guarded(handler):
    def run(args) -> int:
        try:
            return handler(args)
        except StoreError as error:
            print(f"woof hex {getattr(args, 'command', None) or 'store'}: {error}", file=sys.stderr)
            return 2
    return run


def add_store_parsers(commands) -> None:
    redraw_parser = commands.add_parser(
        "redraw",
        help="draw any product, hour and view of a kept run again from its store alone (no model files needed)")
    redraw_parser.add_argument("run", metavar="RUN",
                               help="the kept run: its store folder, its delivered case folder, or the forecast "
                                    "folder whose products tree holds it")
    redraw_parser.add_argument("--products", default=None,
                               help="comma-separated slugs from the renderer's product list, var:PLANE for any "
                                    "stored plane, or all (every product the store can draw; no heavy one without "
                                    "--heavy)")
    redraw_parser.add_argument("--hours", default="all", help="hours: all, 6, 0-12, f006,f012 (default all)")
    redraw_parser.add_argument("--view", default=None,
                               help="the store view(s) to draw: a name from --list, comma-separated, or all; "
                                    "with --bare-frame, auto (default) takes every view the box touches")
    redraw_parser.add_argument("--out", default=None, metavar="DIR", help="where the pictures go")
    redraw_parser.add_argument("--size", default=None, metavar="WxH",
                               help="picture size (default 1400x1000; 2048x1024 for a bare frame)")
    redraw_parser.add_argument("--bare-frame", default=None, metavar="W,E,S,N",
                               help="draw bare equirectangular frames of this box (degrees; the order of the "
                                    "renderer's --bounds): the filled field alone, transparent where the product "
                                    "draws nothing, row 0 north, every view the box touches laid finest over "
                                    "coarsest; filed as <out>/bare/<product>/fNNN.png. -180,180,-90,90 is the globe")
    redraw_parser.add_argument("--heavy", action="store_true",
                               help="allow the heavy products (the ECAPE family; they about double the work)")
    # A box west of Greenwich starts with a minus sign (-180,180,-90,90). argparse takes a word that starts with '-'
    # for an option unless it looks like a negative number; a W,E,S,N list is one. THE BREAKAGE THIS PREVENTS:
    # `--bare-frame -180,180,-90,90` was refused with "expected one argument".
    redraw_parser._negative_number_matcher = re.compile(r"^-\d[\d.]*(,-?\d[\d.]*)*$")
    redraw_parser.add_argument("--list", action="store_true", help="list the store's views, hours and products")
    redraw_parser.add_argument("--only-drawable", action="store_true",
                               help="draw each named product on the views that can draw it, and list the rest by "
                                    "name (REDRAW not drawable here: ...) instead of stopping before anything is "
                                    "drawn (for a caller drawing a long list, such as the globe feed)")
    redraw_parser.add_argument("--renderer-exe", default=None, metavar="FILE",
                               help="rw_wrfbatch (default: the one that wrote the store, else the door's)")
    redraw_parser.add_argument("--basemap-dir", default=None, metavar="DIR")
    redraw_parser.add_argument("--tiles", action="store_true",
                               help="draw the globe's data tiles into --out instead of maps (woof hex tiles): every "
                                    "product of the renderer's table (or --products) for --hours, cell for cell on a "
                                    "hex mesh")
    from . import store_tiles
    store_tiles.add_tile_arguments(redraw_parser)
    redraw_parser.set_defaults(handler=_guarded(run_redraw))
    store_tiles.add_tiles_parser(commands)
    store_tiles.add_globe_parser(commands)
    from . import globe_check
    globe_check.add_globe_check_parser(commands)

    store_parser = commands.add_parser(
        "store",
        help="keep a run's store (every plane, every view of its mesh) from its history files, hour by hour")
    store_parser.add_argument("forecast_dir", nargs="?", default=None, metavar="RUN_DIR",
                              help="the forecast door's --out folder")
    store_parser.add_argument("--history", nargs="+", default=None, metavar="FILE")
    store_parser.add_argument("--mesh", default=None, metavar="FILE")
    store_parser.add_argument("--init", default=None, metavar="FILE")
    store_parser.add_argument("--out", default=None, metavar="DIR",
                              help="the delivered tree: the store goes to <out>/<case>/store (default <RUN_DIR>/products)")
    store_parser.add_argument("--store-out", default=None, metavar="DIR",
                              help="the case folder to put store/ in, in place of <out>/<case>")
    store_parser.add_argument("--case", default=None)
    store_parser.add_argument("--simulation-start", default=None, metavar="YYYY-MM-DD_HH:MM:SS")
    store_parser.add_argument("--model-label", default=render_door.DEFAULT_MODEL_LABEL)
    store_parser.add_argument("--follow", action="store_true",
                              help="keep each history of a running forecast as it finishes, until the forecast's "
                                   "receipt is written (or --until-hour)")
    store_parser.add_argument("--until-hour", type=int, default=None)
    store_parser.add_argument("--forecast-pid", type=int, default=None, metavar="PID",
                              help="with --follow: the forecast's process; once it has ended, the last history is "
                                   "kept and the follow stops (the forecast door passes its own)")
    store_parser.add_argument("--forecast-done", default=None, metavar="FILE",
                              help="with --follow: the forecast has ended once FILE exists (the forecast door writes "
                                   "<out>/" + FORECAST_ENDED + " with its exit status; a live cycle names its own "
                                   "mark): every hour on disk is then kept, the follow stops, and the index records "
                                   "whether the forecast completed or died and which hours were kept")
    store_parser.add_argument("--after-forecast", action="store_true",
                              help="without --follow: the forecast is not running any more (it died, or its keeper "
                                   "was stopped with it): keep every whole hour it left and record in the index "
                                   "whether it completed or died and which hours are kept")
    store_parser.add_argument("--poll-seconds", type=float, default=30.0, help=argparse.SUPPRESS)
    store_parser.add_argument("--log", default=None, metavar="FILE",
                              help="with --follow: write this command's lines to FILE once the first history exists "
                                   "(the forecast door names <out>/store.log)")
    store_parser.add_argument("--heavy", action="store_true",
                              help="also import the heavy products (the ECAPE family; about doubles an hour's import)")
    add_keep_arguments(store_parser)
    store_parser.add_argument("--cpu-threads", type=int, default=None)
    store_parser.add_argument("--cpu-threads-ended", type=int, default=None, help=argparse.SUPPRESS)
    store_parser.add_argument("--remap", default=None, choices=STORE_REMAPS,
                              help="how a new store's views take the mesh's fields: cells (the default: every grid "
                                   "point holds the value of the mesh cell it falls in, so maps and tiles drawn from "
                                   "the store show each cell as itself) or product (the interpolating remap: linear "
                                   "on the mesh's triangles, as stores were kept before). A store keeps the remap it "
                                   "was started with")
    store_parser.add_argument("--convert-exe", default=None, metavar="FILE")
    store_parser.add_argument("--renderer-exe", default=None, metavar="FILE")
    store_parser.set_defaults(handler=_guarded(run_store))
