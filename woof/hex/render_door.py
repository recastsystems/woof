"""The MPAS render door: history files in, product PNGs out, Rust path only.

``mpas-port render`` is the user-reachable command over two Rust binaries:

* ``rw_mpas_convert`` (woof ``tools/rustwx/crates/rw-mpas``) resamples one or
  more MPAS history frames onto a named render window and writes
  wrfout-shaped netCDF frames, with a JSON receipt carrying the mesh,
  weights and per-frame output digests.
* ``rw_wrfbatch`` (woof ``tools/rustwx/crates/rw-wrfbatch``) imports each
  frame and draws the product PNGs.  Product availability is proven by the
  renderer's own ``--list-products`` catalog against the stored fields,
  never guessed from filenames.

This module is deliberately subprocess-and-stdlib only: every byte of field
data is decoded, resampled and drawn in Rust.  Python here is orchestration --
resolving executables, sequencing the two engines, filing the finished PNGs
into the ruled ``<domain>/<product>/<valid-day>/`` layout and writing the
manifest.  There is no fallback plotter behind it.

Native resolution and names (2026-10-10).  Every picture is drawn at the
spacing of the MESH, never a fixed grid: ``--window global`` is the whole
sphere at the mesh's own median spacing and ``--window region:...`` takes
its dx from the mesh cells inside it, both derived by the converter.  Each
PNG is filed as ``<view>/<product>/<valid-day>/<mesh>_<view>_<product>_<lead>.png``
-- ``hex15km_global_500mb_height_winds_f006.png`` -- where ``<mesh>`` is the
grid label the converter read off the mesh.  THE BREAKAGE THIS PREVENTS,
MEASURED: the live global hex gallery rendered a 15 km mesh on 20 km and 28 km
grids, headlined every map ``(d01 20 km)`` and named every file
``rustwx_wrf_20261010_0z_f000_d01-20km_<product>.png`` -- the renderer's
generic WRF template, which says neither which model nor which mesh.

Scratch discipline: conversion frames, per-frame render stores and the raw
engine output live in a scratch directory that is a SIBLING of ``--out``,
never inside it.  A ``.rwstore-*`` scratch tree inside a delivered png tree
is a shipped defect this door refuses to repeat; an explicit ``--scratch``
inside ``--out`` is refused by name.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass, field
import datetime as _dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import engines
from . import step_watch
from .errors import MpasPortError


class RenderDoorError(MpasPortError):
    """A named render-door refusal: what breaks, and the remedy."""


class ConverterRefusal(RenderDoorError):
    """rw_mpas_convert refused the window by name (exit 1, its own ``rw_mpas_convert: ...`` line), not a crash or
    a signal: this view cannot be drawn, and the products door draws the others (products_door.VIEW_REFUSED_RC)."""


class HostBudgetRefusal(RenderDoorError):
    """The host-memory budget (first_look.ImportGate) did not run a step: its measured need is more than the host can
    give one step, or it outgrew its need with the host nearly out of memory and was stopped. Named, with the figures;
    the products door keeps drawing the rest (products_door.BUDGET_REFUSED_RC)."""


class HostBudgetDeferral(HostBudgetRefusal):
    """A live draw's step the host budget did not run beside the running forecast (first_look.StepDeferred): the
    products pass draws it after the forecast (products_door.BUDGET_DEFERRED_RC). Named, with the figures."""


#: Environment variables naming the two engine binaries.  The renderer also
#: honors woof's own spelling so a box with a woof install needs no second
#: variable pointed at the same file.
# The preferred spellings carry the distribution's own name.  The
# MPAS_PORT_* pair came from the import package's ORIGINAL name -- the
# package was `mpas_port` through 0.1.1 and is `woof.hex` from 0.2.0 -- and it
# predates the decision that the brand and the spellings a user types never
# carry the MPAS token.  They are kept AHEAD of nothing and BEHIND the new
# names, never removed: an install line that already works must not be
# invalidated by a rename, and a variable that silently stops being read is
# the worst possible way to learn about one.  That rule is why the 0.2.0
# package rename did not touch this pair either: these two strings are the
# one place the retired name is still load-bearing for a user.
#
# The spellings are stated here and CONSUMED by :mod:`woof.hex.engines`,
# which owns the one resolution ladder every door in this distribution
# uses.  Both halves matter: the names live beside the door that
# documents them, and the search itself is not reimplemented per door --
# which is how this door came to read three variables and PATH while the
# init door read one variable and PATH, and neither read the directory
# `woof fetch-bridges` actually stages into.
CONVERT_ENV = "WOOF_HEX_RW_MPAS_CONVERT"
CONVERT_ENV_LEGACY = "MPAS_PORT_RW_MPAS_CONVERT"
RENDERER_ENV = "WOOF_HEX_RW_WRFBATCH"
RENDERER_ENV_LEGACY = "MPAS_PORT_RW_WRFBATCH"
RENDERER_ENV_GPUWM = "WOOF_RW_WRFBATCH"

# The ladder reads them in this order, preferred first, legacy behind,
# woof's own spelling last of the three.  A test binds these tuples to
# the constants above so a rename cannot drop a variable from the search.
assert engines.CONVERT.env_names == (CONVERT_ENV, CONVERT_ENV_LEGACY)
assert engines.RENDERER.env_names == (RENDERER_ENV, RENDERER_ENV_LEGACY)
assert engines.RENDERER.gpuwm_env == RENDERER_ENV_GPUWM

#: The renderer reads its basemap root from this variable first, ahead of
#: everything it can find beside itself.  The door always sets it.
BASEMAP_ENV = "RUSTWX_BASEMAP_DIR"
BASEMAP_ASSETS_ENV = "RUSTWX_ASSETS_DIR"

#: What makes a directory a basemap root: one of the Natural Earth sets the
#: renderer draws coastlines, borders and state lines from.
BASEMAP_MARKERS = (
    ("natural_earth_10m", "ne_10m_coastline.shp"),
    ("natural_earth_110m", "ne_110m_coastline.shp"),
)

#: The manifest schema written beside the delivered tree.
MANIFEST_SCHEMA = "mpas-port.render-door-manifest/v1"

#: Layout tokens for a frame whose facts could not be read (same spellings
#: as woof.render_layout, so a reader of either tree learns one vocabulary).
NATIVE_GRID = "native_grid"
UNDATED = "undated"
UNCLASSIFIED = "unclassified"

#: ``--products`` tokens the renderer expands itself; they name groups, not
#: single catalog rows, so per-slug coverage refusal does not apply to them.
_GROUP_KEYWORDS = frozenset({"all", "direct", "derived", "heavy", "windowed",
                             "variables"})

#: Maps whose name in the renderer changed: old name -> name. gpuwm 3.1.0 names the grid-scale snow total for what it
#: shows; its catalog lists that name only, so ``nc`` was "not in the renderer catalog" while the renderer draws it.
RENAMED_PRODUCTS = {"nc": "snow_accumulation_liquid"}


def current_products(products: str) -> str:
    """A comma list of maps in the renderer's present names, each once."""
    tokens = (token.strip() for token in products.split(","))
    return ",".join(dict.fromkeys(RENAMED_PRODUCTS.get(token, token) for token in tokens if token))

#: The door's window names and the converter window each one asks for.
#: ``global`` is the whole sphere AT THE MESH'S OWN SPACING
#: (``global-mesh``): the frozen 0.25 degree overview rendered a 15 km mesh on a
#: 27.8 km grid, so it is no longer what a bare ``--window global`` means.
#: It stays reachable, unchanged, as ``global-0.25`` -- its weights digests
#: are recorded in evidence and its geometry does not move.
WINDOW_TO_CONVERTER = {
    "mesh": "mesh",
    "focus": "focus",
    "global": "global-mesh",
    "global-0.25": "global",
    "composite": "composite",
}

#: Window specifications passed to the converter as written: ``region:``
#: (ground extent, dx from the mesh), ``lambert:`` (an explicit grid) and
#: ``latlon:`` (an explicit lat-lon grid: the products door's globe of a
#: variable-resolution mesh, at its picture's pixels).
WINDOW_SPEC_PREFIXES = ("region:", "region-latlon:", "lambert:", "latlon:")

#: ``--remap`` vocabulary (see :func:`resolve_remap`).
REMAP_AUTO = "auto"
REMAP_CHOICES = (REMAP_AUTO, "product", "nearest")


def resolve_remap(requested: str, composite: bool) -> str:
    """The converter remap for this render.

    ``auto`` is ``product`` -- linear state, conservative precipitation --
    for a single run, the door default because a nearest-cell map steps at
    every cell edge and carries no accumulation budget; and ``nearest`` for
    a composite, which switches source point by point and has no single mesh
    to interpolate across.  An explicit ``product`` with ``--compose`` is
    refused by that name rather than quietly downgraded."""

    requested = str(requested or REMAP_AUTO)
    if requested not in REMAP_CHOICES:
        raise RenderDoorError(
            f"--remap {requested!r} is not one of {', '.join(REMAP_CHOICES)}")
    if requested == REMAP_AUTO:
        return "nearest" if composite else "product"
    if requested == "product" and composite:
        raise RenderDoorError(
            "--remap product interpolates across one mesh, and a --compose "
            "frame takes each point from whichever run covers it, so there "
            "is no single mesh to interpolate across; use --remap nearest "
            "(or auto) for a composite")
    return requested


#: Regional tiles (``--tiles``).  A window wider than its picture puts several grid points into each
#: pixel, so a 3 km domain the size of the CONUS (RRFS v2's 1800 x 1060 grid) shows none of its own
#: detail on one map.  NOAA's HRRR and RRFS graphics answer that with the whole domain plus regional
#: cuts; this door draws the same set: ``full`` and six cuts, three columns by two rows of the window's
#: own grid points, overlapping so a feature on a seam is whole in at least one of them.  They are
#: product subfolders (render folder law): ``<view>/<product>/<tile>/<valid-day>/``.  Every cut is an
#: exact sub-grid of the full window (same projection, spacing and grid points), converted from the
#: history by the same Rust remap.
TILE_FULL = "full"
#: name -> ((west, east) column fractions, (south, north) row fractions) of the full window.
TILE_CUTS = {
    "nw": ((0.0, 0.4), (0.45, 1.0)),
    "nc": ((0.3, 0.7), (0.45, 1.0)),
    "ne": ((0.6, 1.0), (0.45, 1.0)),
    "sw": ((0.0, 0.4), (0.0, 0.55)),
    "sc": ((0.3, 0.7), (0.0, 0.55)),
    "se": ((0.6, 1.0), (0.0, 0.55)),
}
TILE_NAMES = (TILE_FULL, *TILE_CUTS)
#: ``none`` draws the window whole (the layout with no tile segment); ``regional`` always adds the
#: six cuts; ``auto`` adds them when a Lambert window has more grid points across than its picture
#: has pixels.
TILE_MODES = ("none", "auto", "regional")

_WRF_EARTH_RADIUS_M = 6_370_000.0


def _lambert_cone(truelat1: float, truelat2: float) -> float:
    rad = math.pi / 180.0
    if abs(truelat1 - truelat2) > 0.1:
        return ((math.log10(math.cos(truelat1 * rad)) - math.log10(math.cos(truelat2 * rad)))
                / (math.log10(math.tan((45.0 - abs(truelat1) / 2.0) * rad))
                   - math.log10(math.tan((45.0 - abs(truelat2) / 2.0) * rad))))
    return math.sin(abs(truelat1) * rad)


def lambert_ijll(spec: dict, i: float, j: float) -> tuple[float, float]:
    """Latitude and longitude of grid point ``(i, j)`` (1-based) of a converter Lambert window.

    WRF ``set_lc`` / ``ijll_lc`` as ``rw_mpas::window::LambertProjection`` transcribes them, with
    the window's known point at its centre ``((nx+1)/2, (ny+1)/2)``.  Used only to name the centre
    of a tile cut; the converter lays down every grid point itself."""

    rad, deg = math.pi / 180.0, 180.0 / math.pi
    t1, t2 = float(spec["truelat1"]), float(spec["truelat2"])
    stand_lon = float(spec["stand_lon"])
    radius_m = float(spec.get("earth_radius_m", _WRF_EARTH_RADIUS_M))
    cone = _lambert_cone(t1, t2)
    hemi = 1.0 if t1 >= 0.0 else -1.0
    rebydx = radius_m / float(spec["dx_metres"])
    known_lat, known_lon = float(spec["centre_lat"]), float(spec["centre_lon"])
    known_i, known_j = 0.5 * (int(spec["nx"]) + 1.0), 0.5 * (int(spec["ny"]) + 1.0)
    delta_lon = known_lon - stand_lon
    if delta_lon > 180.0:
        delta_lon -= 360.0
    if delta_lon < -180.0:
        delta_lon += 360.0
    ctl1r = math.cos(t1 * rad)
    rsw = rebydx * ctl1r / cone * (math.tan((90.0 * hemi - known_lat) * rad / 2.0)
                                   / math.tan((90.0 * hemi - t1) * rad / 2.0)) ** cone
    arg = cone * (delta_lon * rad)
    polei = hemi * known_i - hemi * rsw * math.sin(arg)
    polej = hemi * known_j + rsw * math.cos(arg)
    chi1 = (90.0 - hemi * t1) * rad
    chi2 = (90.0 - hemi * t2) * rad
    xx = hemi * i - polei
    yy = polej - hemi * j
    radius_squared = xx * xx + yy * yy
    radius = math.sqrt(radius_squared) / rebydx
    longitude = (stand_lon + deg * math.atan2(hemi * xx, yy) / cone + 360.0) % 360.0
    if abs(chi1 - chi2) < 1.0e-12:
        chi = 2.0 * math.atan((radius / math.tan(chi1)) ** (1.0 / cone) * math.tan(chi1 * 0.5))
    else:
        chi = 2.0 * math.atan((radius * cone / math.sin(chi1)) ** (1.0 / cone) * math.tan(chi1 * 0.5))
    latitude = (90.0 - chi * deg) * hemi
    if radius_squared == 0.0:
        latitude, longitude = hemi * 90.0, stand_lon
    if longitude > 180.0:
        longitude -= 360.0
    elif longitude < -180.0:
        longitude += 360.0
    return latitude, longitude


def _cut(points: int, fractions: tuple[float, float]) -> tuple[int, int]:
    """1-based first and last grid point of a fraction range of ``points`` points."""

    first = 1 + int(math.floor(fractions[0] * (points - 1) + 1e-9))
    last = 1 + int(math.ceil(fractions[1] * (points - 1) - 1e-9))
    return first, max(last, first + 1)


def plan_tiles(window_spec, mode: str, width: int, height: int) -> tuple[list[dict], str]:
    """The regional cuts of a converted window: ``([{name, window, i, j}, ...], why)``.

    ``window`` is the converter window spec of the cut (``lambert:`` or ``latlon:``), an exact
    sub-grid of the full window; ``i``/``j`` are its 1-based point ranges in the full grid.  An
    empty list means the window is drawn whole, and ``why`` says why."""

    if mode not in TILE_MODES:
        raise RenderDoorError(f"--tiles {mode!r} is not one of {', '.join(TILE_MODES)}")
    if mode == "none":
        return [], "tiles off"
    spec = window_spec
    if isinstance(spec, str):
        try:
            spec = json.loads(spec)
        except ValueError:
            spec = None
    if not isinstance(spec, dict) or spec.get("kind") not in ("lambert", "latlon"):
        if mode == "regional":
            raise RenderDoorError(
                "--tiles regional cuts the tiles from the converter's window grid (Lambert or "
                "lat-lon), and this converter's receipt names none, so no tile could be placed on "
                "the full window's grid points; use --tiles none")
        return [], "the converter named no window grid"
    kind = spec["kind"]
    if mode == "auto" and kind != "lambert":
        return [], "a lat-lon (global or region-latlon) window is tiled only with --tiles regional"
    try:
        if kind == "lambert":
            nx, ny = int(spec["nx"]), int(spec["ny"])
            spacing = None
            lambert_ijll(spec, 1.0, 1.0)
        else:
            spacing = float(spec["spacing_degrees"])
            nx = int(round((float(spec["east"]) - float(spec["west"])) / spacing)) + 1
            ny = int(round((float(spec["north"]) - float(spec["south"])) / spacing)) + 1
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        if mode == "regional":
            raise RenderDoorError(
                f"--tiles regional cuts the tiles from the converter's window grid, and its receipt's "
                f"{kind} window spec is incomplete ({type(error).__name__}: {error}), so no tile could "
                f"be placed on the full window's grid points; use --tiles none") from None
        return [], f"the converter's {kind} window spec is incomplete"
    if mode == "auto":
        if nx <= width and ny <= height:
            return [], f"the {nx} x {ny} window fits its {width} x {height} picture"
    plan = []
    for name, (columns, rows) in TILE_CUTS.items():
        i0, i1 = _cut(nx, columns)
        j0, j1 = _cut(ny, rows)
        if kind == "lambert":
            lat, lon = lambert_ijll(spec, 0.5 * (i0 + i1), 0.5 * (j0 + j1))
            window = (f"lambert:{lat!r},{lon!r},{float(spec['dx_metres'])!r},{i1 - i0 + 1},{j1 - j0 + 1},"
                      f"{float(spec['truelat1'])!r},{float(spec['truelat2'])!r},{float(spec['stand_lon'])!r}")
        else:
            south, west = float(spec["south"]), float(spec["west"])
            window = (f"latlon:{south + (j0 - 1) * spacing!r},{south + (j1 - 1) * spacing!r},"
                      f"{west + (i0 - 1) * spacing!r},{west + (i1 - 1) * spacing!r},{spacing!r}")
        plan.append({"name": name, "window": window, "i": [i0, i1], "j": [j0, j1]})
    why = f"{nx} x {ny} window" + ("" if mode == "regional" else f" wider than its {width} x {height} picture")
    return plan, why


def tile_workers(count: int, histories: list[Path] | None, frame_jobs: int) -> tuple[int, int]:
    """``(tile passes at a time, frames each pass converts at a time)``.

    The cuts are independent passes, so they run side by side on the host's cores.  Every pass
    reads whole histories, so how many run at once is also bounded by memory (half of what is
    available, three history files per pass in flight), and the frames-at-a-time the caller sized
    for one pass are shared among the passes, never multiplied."""

    cpus = os.cpu_count() or 1
    workers = max(1, min(count, cpus // 8 or 1))
    from .products_door import available_memory_bytes
    available = available_memory_bytes()
    size = 0
    for item in histories or []:
        try:
            size = max(size, Path(item).stat().st_size)
        except OSError:
            pass
    if available is not None and size > 0:
        workers = max(1, min(workers, int(0.5 * available // (3 * size))))
    return workers, max(1, int(frame_jobs) // workers)


#: carry_georef reads, merges and rewrites one file per view; tile passes run side by side.
_GEOREF_LOCK = threading.Lock()


#: The model this door renders.  Every history it reads was written by
#: woof hex, so its plots say ``hex`` where the wrfout-shaped frames would
#: otherwise import as ``WRF``.
DEFAULT_MODEL_LABEL = "hex"

#: The longest model name the converter writes into a frame, in characters
#: (rw_mpas_convert --model-label; rustwx-products MODEL_LABEL_MAX_CHARS):
#: the metadata row also carries the init time, lead, valid time and grid
#: spacing.  A longer name is refused by the converter, so the door fits it.
MODEL_LABEL_MAX_CHARS = 32

#: The longest headline grid name the converter writes (rw_mpas_convert
#: --grid-label; rw_wrfbatch ignores a longer GPUWM_GRID_LABEL).
GRID_LABEL_MAX_CHARS = 32

#: The token the converter replaces with the spacing of the mesh cells a
#: picture samples (rw_mpas_convert --grid-label 'Core zoom {spacing}').
GRID_LABEL_SPACING_TOKEN = "{spacing}"

#: Converters already said to predate --grid-label, so the door says it once.
_GRID_LABEL_UNSUPPORTED: set[str] = set()
_GRID_LABEL_LOCK = threading.Lock()


def drawn_grid_label(convert_exe: Path, label: str | None) -> str | None:
    """The view label this converter can draw (``--grid-label``), or ``None``.

    THE BREAKAGE THIS PREVENTS (2026-10-30): every hex picture was
    headlined by the WHOLE mesh's range and the picture grid's spacing, so
    the core picture of one run read ``(hex 133-6.9 km) ...
    Δx 8.063 km`` under the site's ``Core zoom · 8 → 38 km``, and the view
    around the core of another ``Δx 6.08 km`` under ``Around the
    core · 6 → 96 km``.  A converter built before ``--grid-label`` refuses
    the flag, so it is asked first; such a build keeps the mesh's headline,
    said once per converter rather than failing the view."""

    if not label:
        return None
    if engine_accepts(convert_exe, "--grid-label"):
        return label
    with _GRID_LABEL_LOCK:
        if str(convert_exe) not in _GRID_LABEL_UNSUPPORTED:
            _GRID_LABEL_UNSUPPORTED.add(str(convert_exe))
            print(f"GRID-LABEL {convert_exe} predates --grid-label; its maps keep the mesh's "
                  f"own headline instead of {label!r}", flush=True)
    return None


def fitted_model_label(label: str | None) -> str | None:
    """The model name as the metadata row draws it: runs of whitespace made
    one space, and a name longer than :data:`MODEL_LABEL_MAX_CHARS` shortened
    to its longest run of whole words that fits with ``...`` after it.

    THE BREAKAGE THIS PREVENTS (hex 0.4.10 gate maps, 2026-10-29): the name
    was sliced at 32 characters mid-word with no word said, so every map of a
    run named 'hex 0.4.10 RC HB18 bec7ce68: RRFS ...' read '... bec7ce68: RRF'
    and the MPAS-physics route's read 'MPAS physics (d'."""

    if label is None:
        return None
    text = " ".join(str(label).split())
    if len(text) <= MODEL_LABEL_MAX_CHARS:
        return text
    room = MODEL_LABEL_MAX_CHARS - 3
    head = ""
    for word in text.split(" "):
        candidate = f"{head} {word}" if head else word
        if len(candidate) > room:
            break
        head = candidate
    # A first word longer than the row is cut inside itself; a kept run ends
    # on its last whole word, without a dangling separator before the dots.
    head = (head or text[:room]).rstrip(" :;,-/(")
    return f"{head or text[:room]}..."


#: A view name: the layout's domain folder and the filename's second token.
_VIEW = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")

#: The renderer's output filename, as rustwx-products formats it::
#:
#:     rustwx_<model>_<YYYYMMDD>_<H>z_f<NNN>_<domain-slug>_<product-slug>.png
_LEAD_SEGMENT = re.compile(r"^f\d{3}$")

#: ``YYYY-MM-DD`` at the head of an ISO instant or WRF Times stamp.
_DAY = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[T_ ]|$)")


@dataclass
class FrameResult:
    """What one history frame became."""

    history: str
    wrfout: str
    valid_time: str
    valid_day: str
    output_sha256: str
    absent_wrf_fields: list[str]
    rendered: list[str] = field(default_factory=list)
    preserved: list[str] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    placed: list[str] = field(default_factory=list)
    # Composed frames only: how far the runs disagree where the composite
    # changes source, per surface field.  Empty for a single-run render,
    # which has no seam to measure.
    seam: list[dict] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(spec: engines.EngineSpec, explicit: str | None) -> Path:
    """Drive the shared ladder, re-raising as this door's own refusal type.

    The refusal TEXT is the ladder's, unedited: it already names every
    rung it searched and both commands that supply the binary, and a
    second paraphrase here would be a second thing to keep true.  Only
    the exception CLASS changes, so a caller catching
    :class:`RenderDoorError` still catches it.
    """

    try:
        return engines.resolve(spec, explicit)
    except engines.EngineRefusal as error:
        raise RenderDoorError(str(error)) from None


def resolve_convert_exe(explicit: str | None = None) -> Path:
    """The ``rw_mpas_convert`` binary, or a named refusal.

    Reads ``--convert-exe``, ``$CONVERT_ENV``, ``$CONVERT_ENV_LEGACY``,
    woof's ``$WOOF_RW_MPAS_CONVERT`` and its bridge directories, then
    ``PATH``.
    """

    return _resolve(engines.CONVERT, explicit)


def resolve_renderer_exe(explicit: str | None = None) -> Path:
    """The ``rw_wrfbatch`` binary, or a named refusal.

    Reads ``--renderer-exe``, ``$RENDERER_ENV``, ``$RENDERER_ENV_LEGACY``,
    ``$RENDERER_ENV_GPUWM`` and woof's bridge directories, then ``PATH``.
    """

    return _resolve(engines.RENDERER, explicit)


def is_basemap_root(path: Path) -> bool:
    """Whether ``path`` holds a Natural Earth set the renderer can draw."""

    return any((Path(path) / folder / shapefile).is_file()
               for folder, shapefile in BASEMAP_MARKERS)


def basemap_candidates(renderer_exe: Path,
                       explicit: str | None = None) -> list[Path]:
    """Where the door looks for the renderer's map geometry, best first.

    1. ``--basemap-dir``;
    2. ``$RUSTWX_BASEMAP_DIR`` and ``$RUSTWX_ASSETS_DIR/basemap`` -- the
       renderer's own variables, which stay the user's to set;
    3. ``assets/basemap`` above the renderer binary, which is where a
       renderer built in a woof checkout already finds it;
    4. woof's own ladder (``woof.rustwx.wrapper_basemap_candidates``:
       the checkout's assets, the ``recast-woof-data`` companion every install
       pulls, the ones ``woof fetch-bridges`` staged) when woof imports;
    5. ``~/.woof/bridges/assets/basemap``, which needs no woof import.
    """

    found: list[Path] = []

    def push(path) -> None:
        path = Path(path)
        if path not in found:
            found.append(path)

    if explicit:
        push(explicit)
    if os.environ.get(BASEMAP_ENV):
        push(os.environ[BASEMAP_ENV])
    if os.environ.get(BASEMAP_ASSETS_ENV):
        push(Path(os.environ[BASEMAP_ASSETS_ENV]) / "basemap")
    try:
        parent = Path(renderer_exe).resolve().parent
    except OSError:
        parent = Path(renderer_exe).parent
    for ancestor in (parent, *parent.parents)[:8]:
        push(ancestor / "assets" / "basemap")
    try:
        from woof import rustwx  # noqa: PLC0415 - lazy on purpose
        for path in rustwx.wrapper_basemap_candidates():
            push(path)
    except Exception:  # noqa: BLE001 - woof absent, or older than the ladder
        pass
    push(engines.USER_BRIDGE_DIR / "assets" / "basemap")
    return found


def resolve_basemap_dir(renderer_exe: Path,
                        explicit: str | None = None) -> Path:
    """The basemap root every renderer call of this door is given.

    THE BREAKAGE THIS PREVENTS, MEASURED (2026-10-11): the renderer finds
    its coastlines, borders and state lines beside its own build tree, and
    the door launched it bare.  A renderer binary copied to another folder
    therefore found none, rendered every field with no geography under it,
    exited 0 and reported every product RENDERED: 59 delivered maps had no
    basemap.  The regional path never had this because it launches the
    same binary through ``woof.rustwx``, which pins the root.  So the door
    resolves the root itself, hands it to the renderer by name, and refuses
    before converting anything when there is none.
    """

    candidates = basemap_candidates(renderer_exe, explicit)
    if explicit and not is_basemap_root(Path(explicit)):
        raise RenderDoorError(
            f"--basemap-dir {explicit} holds no Natural Earth set "
            f"(natural_earth_10m/ne_10m_coastline.shp or "
            f"natural_earth_110m/ne_110m_coastline.shp), so every map would "
            f"be drawn without coastlines, borders or state lines. Point it "
            f"at a woof checkout's tools/rustwx/assets/basemap."
        )
    for candidate in candidates:
        if is_basemap_root(candidate):
            return candidate
    searched = ", ".join(str(path) for path in candidates)
    raise RenderDoorError(
        f"no basemap geometry was found for the renderer {renderer_exe}, so "
        f"every map would be drawn without coastlines, borders or state "
        f"lines; nothing is rendered. Searched: {searched}. Pass "
        f"--basemap-dir (or set ${BASEMAP_ENV}) to a directory holding "
        f"natural_earth_10m/ or natural_earth_110m/ -- a woof checkout's "
        f"tools/rustwx/assets/basemap -- or install recast-woof-data, which "
        f"carries them."
    )


#: The credit the start data's licence asks for on every map, named by the host: WOOF sets it for ECMWF's CC BY 4.0
#: open data ("© 2026 ECMWF, CC BY 4.0, modified") and ECCC's Datamart. Each map's source line ends with it, composed
#: here per map so the map keeps its own line (an ensemble member's number) and fitted to the canvas so nothing is
#: cut. Unset (every run whose data asks for no credit), no theme is written and every map is drawn as before.
#: THE BREAKAGE THIS PREVENTS (WOOF, 2026-10-29): a host could print the credit only through one render theme for the
#: whole run, whose source line replaced every map's own, so each hex ensemble member's maps lost their member number;
#: and a line longer than the renderer's source slot (at most half the subtitle row) was cut with "...".
from .start_credit import SOURCE_CREDIT_ENV, for_maps  # noqa: E402 - beside the words it fits

#: The longest source line, in characters, that leaves both halves of the subtitle row whole on a fixed canvas of this
#: size (rw_wrfbatch 2.9.9, measured 2026-10-29 with the ECMWF and ECCC credit lines; at 1200 x 900 a 42-character
#: line already cuts the left half, the run's own provenance). Any other size takes width / 30.
SOURCE_LINE_FITS = {(1800, 1000): 69, (1400, 1000): 56, (1200, 900): 40}


def source_line_budget(width: int, height: int) -> int:
    """How many characters of source line a ``width`` x ``height`` map draws whole (SOURCE_LINE_FITS)."""

    return SOURCE_LINE_FITS.get((int(width), int(height)), max(16, int(width) // 30))


def default_source_label() -> str:
    """(WOOF 1.1.7) "WOOF-HEX-A 1.1.7": the MPAS engine's product name and the version that is executing, as the
    WRF engine's maps say "WOOF-ArWen 1.1.7" (woof.render.default_source_label). It was "Hex forecast", which
    named neither the product nor the build that drew the map."""
    from woof.provenance import UNKNOWN_VERSION
    from woof.provenance_gate import executing_version
    try:
        version = executing_version()
    except Exception:                                   # noqa: BLE001
        return "WOOF-HEX-A"
    return "WOOF-HEX-A" if not version or version == UNKNOWN_VERSION else f"WOOF-HEX-A {version}"


def credited_source_line(label: str | None, credit: str, width: int, height: int) -> str:
    """The map's own source line with the credit after it, in the longest form the canvas draws whole: the whole line
    (``source: Hex forecast, member mem003 of 36 · <credit>``), then shorter forms of the map's own part (``source: Hex
    mem003 of 36``, ``Hex mem003 of 36``, ``mem003``), then the credit alone. The credit, a licence's words, is never
    shortened."""

    own = " ".join(str(label or default_source_label()).split())
    member = re.fullmatch(r"(?P<model>.*?)(?: forecast)?,? member (?P<id>\S+)(?P<of> of \d+)?", own)
    if member:
        short = " ".join(x for x in (member["model"], member["id"]) if x) + (member["of"] or "")
        heads = (f"source: {own}", f"source: {short}", short, member["id"])
    else:
        short = re.sub(r" forecast\b", "", own).strip() or own
        plain = re.sub(r" \d+(\.\d+)+\S*$", "", short)   # (WOOF) the product's name without its version
        heads = (f"source: {own}", f"source: {short}", short, f"source: {plain}", plain)
    budget = source_line_budget(width, height)
    for head in dict.fromkeys(heads):
        line = f"{head} · {credit}"
        if len(line) <= budget:
            return line
    return credit


#: The bars the host asks each map to draw, as JSON {product: band edges}: the renderer theme's colormaps.levels
#: (the palette is kept and spread over the edges). WOOF sends its rain bands, so 1 h, 6 h and total rain each
#: get a bar that fits the window. Unset or unreadable, no bar changes.
THEME_LEVELS_ENV = "WOOF_HEX_THEME_LEVELS"


def theme_levels() -> dict:
    """The host's bars ($WOOF_HEX_THEME_LEVELS): {product: increasing edges}; {} when unset or not that shape."""

    try:
        levels = json.loads(os.environ.get(THEME_LEVELS_ENV) or "{}")
    except ValueError:
        return {}
    if not isinstance(levels, dict):
        return {}
    return {str(k): [float(x) for x in v] for k, v in levels.items()
            if isinstance(v, list) and len(v) >= 2 and all(isinstance(x, (int, float)) for x in v)
            and all(a < b for a, b in zip(v, v[1:]))}


#: The host's own theme laid under each map's: a theme file this door names as the ``extends`` of every map theme it
#: writes (source_credit_theme), and as ``$RUSTWX_THEME`` of every renderer it starts where it writes none
#: (renderer_environment). WOOF names a theme of the wind alone there (``{"wind": {"arrows": "curved-quivers"}}``, no
#: ``extends``), so a run asked with curved wind arrows draws them on every wind map, from every door that draws its maps
#: inside itself (global, regional, country, mesh-plan, moving), while each map keeps its own credited source line and
#: rain bars. Unset, or naming no file, every map is drawn as before.
#: THE BREAKAGE THIS PREVENTS (WOOF curved arrows, 18 Dec 2026, carried on 0.7.8 by a site row): a host could add a theme
#: key only through ``$RUSTWX_THEME``, and with it set this door writes no map theme, so every map would lose its
#: credited line and its rain bars; the arrow flags (--curved-quivers) reach only the products and render commands.
THEME_BASE_ENV = "WOOF_HEX_THEME_BASE"


def host_base_theme() -> str | None:
    """The host's base theme (``$WOOF_HEX_THEME_BASE``) as an absolute path when it names a file; else None."""

    value = os.environ.get(THEME_BASE_ENV, "").strip()
    if not value or not Path(value).is_file():
        return None
    return str(Path(value).resolve())


def source_credit_theme(scratch: Path, label: str | None, width: int, height: int,
                        credit: str | None = None) -> str | None:
    """The render theme carrying this map's credited source line (credited_source_line), written in ``scratch``; None
    when the run needs no credit or the host names a theme of its own (``$RUSTWX_THEME``). ``credit`` is the run's line
    (woof.hex.start_credit.for_maps), else the line set for this command (``$WOOF_HEX_SOURCE_CREDIT``). The
    theme names no ``extends`` but the host's base theme (THEME_BASE_ENV): the renderer keeps its plain look and only
    the source line changes."""

    credit = for_maps() if credit is None else credit
    levels = theme_levels()
    if not (credit or levels) or os.environ.get("RUSTWX_THEME"):
        return None
    theme: dict = {}
    base = host_base_theme()
    if base:
        theme["extends"] = base
    if credit:
        theme["text"] = {"source_label": credited_source_line(label, credit, width, height)}
    if levels:
        theme["colormaps"] = {"levels": levels}
    path = Path(scratch) / "source-credit-theme.json"
    path.write_text(json.dumps(theme) + "\n", encoding="utf-8")
    return str(path)


def renderer_environment(basemap_dir: Path) -> dict[str, str]:
    """The renderer's environment: this process's, with the basemap root
    named.  The explicit root outranks ``$RUSTWX_ASSETS_DIR`` inside the
    renderer, so one resolved answer is the one that is drawn."""

    env = dict(os.environ)
    env[BASEMAP_ENV] = str(basemap_dir)
    base = host_base_theme()
    if base and not env.get("RUSTWX_THEME"):
        env["RUSTWX_THEME"] = base
    return env


def valid_day(stamp: str | None) -> str:
    """``YYYY-MM-DD`` from an ISO instant, or :data:`UNDATED` -- a wrong
    date is worse than an honest ``undated`` because a reader believes it."""

    if not stamp:
        return UNDATED
    match = _DAY.match(str(stamp).strip())
    if match is None:
        return UNDATED
    try:
        _dt.date.fromisoformat(match.group(1))
    except ValueError:
        return UNDATED
    return match.group(1)


def split_engine_name(filename: str, slug: str) -> tuple[str, str]:
    """``(domain_token, product_dir)`` for one engine output filename.

    The RENDERED event names the product ``slug``, but the FILENAME spells
    it the engine's filesystem-safe way: a generic ``var:wrf_psfc`` event
    becomes ``..._var_wrf_psfc_<hash>.png`` on disk (colon to underscore,
    plus a content-hash suffix).  The product directory uses that safe
    spelling too -- a ``var:`` directory is unrepresentable on Windows and
    would strand the delivered tree on the render node.  The domain token
    is what sits between the ``fNNN`` lead segment and the slug's first
    appearance.  A name that does not parse files under
    (:data:`NATIVE_GRID`, safe slug) -- somewhere nameable, never dropped.
    """

    safe_slug = slug.replace(":", "_")
    stem = Path(filename).stem
    parts = stem.split("_")
    for index, part in enumerate(parts):
        if _LEAD_SEGMENT.match(part):
            tail = "_".join(parts[index + 1 :])
            marker = tail.find(f"_{safe_slug}")
            if marker > 0:
                return tail[:marker], safe_slug
            return NATIVE_GRID, safe_slug
    return NATIVE_GRID, safe_slug


#: The engine's own filename head: ``rustwx_<model>_<YYYYMMDD>_<H>z_f<NNN>_``.
_ENGINE_HEAD = re.compile(r"^rustwx_[^_]+_(?P<day>\d{8})_(?P<hour>\d{1,2})z_f(?P<fhr>\d{3})_")
#: The engine's lead suffix: ``..._lead_<HHH>h<MM>m<SS>s``.
_LEAD_SUFFIX = re.compile(r"_lead_(?P<h>\d+)h(?P<m>\d{2})m(?P<s>\d{2})s$")


def default_label(mesh: Path | None) -> str:
    """``hex_<mesh>`` from the mesh file name: ``x1.2621442.static.nc`` ->
    ``hex_x1.2621442``.  The role tokens (``ordered``, ``static``, ``grid``,
    ``nc``) are dropped; a name that is nothing but role tokens falls back to
    its directory's name, so a label is never empty."""

    if mesh is None:
        return "hex"
    roles = {"ordered", "static", "grid", "nc", "init"}
    tokens = [token for token in Path(mesh).name.split(".") if token and token not in roles]
    stem = ".".join(tokens) or Path(mesh).parent.name
    return f"hex_{stem}" if stem else "hex"


def legacy_product_file_name(label: str, engine_name: str, product: str) -> str:
    """``<label>_<YYYYMMDD>_<HH>z_f<lead>_<product>.png`` for one engine PNG.

    THE BREAKAGE THIS PREVENTS:
    the engine names every frame it imports from a wrfout-shaped file
    ``rustwx_wrf_<date>_<H>z_f<NNN>_d01-<dx>km_...``, so a hex global
    forecast's maps were filed under another model's name and a resolution
    token.  The delivered name says the model and mesh (``label``), the
    cycle, the lead and the product.  A sub-hour lead keeps its minutes
    (``f000h30m``) so two frames in one hour never share a name.  An engine
    name that does not parse is kept as it is rather than guessed at.
    """

    stem = Path(engine_name).stem
    head = _ENGINE_HEAD.match(stem)
    if head is None:
        return engine_name
    lead = f"f{head['fhr']}"
    tail = _LEAD_SUFFIX.search(stem)
    if tail is not None:
        hours, minutes, seconds = int(tail["h"]), int(tail["m"]), int(tail["s"])
        lead = f"f{hours:03d}" + (f"h{minutes:02d}m" if minutes or seconds else "")
        if seconds:
            lead += f"{seconds:02d}s"
    return f"{label}_{head['day']}_{int(head['hour']):02d}z_{lead}_{product}.png"
def window_argument(text: str) -> str:
    """argparse ``type`` for ``--window``: a door window name or a spec."""

    import argparse

    value = str(text).strip()
    if value in WINDOW_TO_CONVERTER or value.startswith(WINDOW_SPEC_PREFIXES):
        return value
    raise argparse.ArgumentTypeError(
        f"unknown window {value!r}: choose {', '.join(WINDOW_TO_CONVERTER)}, "
        f"or region:CLAT,CLON,WIDTH_KM,HEIGHT_KM[,TRUELAT1,TRUELAT2] (dx from "
        f"the mesh), region-latlon:CLAT,CLON,WIDTH_KM,HEIGHT_KM (the same box on a "
        f"regular lat-lon grid: what a WOOF-ArWen domain reads as its parent), or "
        f"lambert:CLAT,CLON,DX_M,NX,NY,TRUELAT1,TRUELAT2,STAND_LON")


def converter_window(window: str) -> str:
    """The converter window a door window asks for (specs pass through)."""

    if window.startswith(WINDOW_SPEC_PREFIXES):
        return window
    try:
        return WINDOW_TO_CONVERTER[window]
    except KeyError:
        raise RenderDoorError(
            f"--window {window!r} is not a render window this door knows; "
            f"choose {', '.join(WINDOW_TO_CONVERTER)} or a region:/lambert: "
            f"spec.") from None


#: The most grid columns the ``global`` window's picture grid carries: the converter's own ceiling for an explicit
#: lat-lon window (rw_mpas_convert refuses more: "explicit latlon exceeds 2000 points per side").
PICTURE_GRID_MAX_COLUMNS = 2000
#: The coarsest whole-globe picture grid, degrees.  The renderer takes a grid for the whole globe from 359 degrees of
#: longitude, padding included, which a step above 1.1 does not reach.
GLOBE_COARSEST_STEP_DEG = 1.0
#: MPAS's sphere: rw_mpas_convert's per-cell spacing is sqrt(2 * areaCell / sqrt(3)) on the unit sphere times this.
_MPAS_EARTH_RADIUS_M = 6_371_229.0
#: The lat-lon window's sphere (rw-mpas WRF_EARTH_RADIUS_M): global-mesh's columns are pi * this / spacing, times 2.
#: Its own name, not the tile planner's _WRF_EARTH_RADIUS_M, so this block stands in a render door without tiles
#: (woof hex 0.4.9 carries it as a hotfix row; its render door has no such name: NameError on a
#: canary run).
_GLOBAL_WINDOW_RADIUS_M = 6_370_000.0


def mesh_median_spacing_m(mesh: Path) -> float | None:
    """The median per-cell spacing of a mesh in metres, the figure ``global-mesh`` is sized from (rw-mpas
    ``read_mesh_cell_spacing``: ``sqrt(2 * areaCell / sqrt(3))`` on the unit sphere, MPAS's radius), read through woof's
    Rust NetCDF decoder. None when the mesh states no ``areaCell`` or ``sphere_radius``: the converter then decides."""

    try:
        import numpy as np
        from woof.netcdf_bridge import open_dataset

        grid = open_dataset(Path(mesh))
        radius = float(grid.getncattr("sphere_radius"))
        area = np.asarray(grid.variables["areaCell"][:], dtype=np.float64).ravel()
    except Exception as error:  # noqa: BLE001 - an unreadable mesh is the converter's to name
        print(f"GLOBAL mesh spacing not read ({type(error).__name__}: {error}); the converter's global-mesh window",
              flush=True)
        return None
    if not (radius > 0.0) or area.size == 0 or not np.all(np.isfinite(area)) or np.any(area <= 0.0):
        return None
    spacing = np.sqrt(2.0 * (area / (radius * radius)) / math.sqrt(3.0)) * _MPAS_EARTH_RADIUS_M
    return float(np.median(spacing))


def _mesh_terrain(path: Path) -> tuple[int | None, bool | None]:
    """(nCells, whether the file carries ``ter``) of an MPAS netCDF, or (None, None) when it cannot be read."""

    import netCDF4

    from .netcdf_lock import NETCDF

    try:
        with NETCDF, netCDF4.Dataset(str(path)) as dataset:
            cells = len(dataset.dimensions["nCells"]) if "nCells" in dataset.dimensions else None
            return cells, "ter" in dataset.variables
    except OSError:
        return None, None


def terrain_mesh(mesh: Path, init: Path | None) -> Path | None:
    """The run's static beside a ``--mesh`` grid file, when the converter would otherwise find no terrain.

    The converter takes each frame's ``HGT`` from the history, else from ``--init``'s ``ter``, else from the
    ``--mesh`` file's ``ter``.  An MPAS grid file (``x1.40962.grid.nc``) has none, so with the grid as ``--mesh``
    and no ``--init`` the frames had no terrain: sea-level pressure was not drawn and the column store was refused
    ("column store not written: variable not found in WRF file: HGT", woof hex 0.6.2's README render on its own
    120 km global run).  A static of the same mesh beside the grid carries the grid and ``ter`` (the global door
    keeps ``<mesh>.native.static.nc`` there; MPAS's own name is ``<mesh>.static.nc``), so the converter reads that.
    None when ``--init`` is given, the mesh carries ``ter`` itself, or no static of the same cell count is beside it.
    """

    if init is not None:
        return None
    cells, has_terrain = _mesh_terrain(mesh)
    if has_terrain is not False or cells is None:
        return None
    stem = mesh.name
    for suffix in (".grid.nc", ".nc"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    named = [mesh.with_name(f"{stem}.static.nc"), mesh.with_name(f"{stem}.native.static.nc")]
    others = sorted(path for path in mesh.parent.glob(f"{stem}.*static.nc") if path not in named)
    for candidate in named + others:
        if candidate.is_file() and _mesh_terrain(candidate) == (cells, True):
            return candidate
    return None


def global_picture_window(mesh: Path | None, width: int) -> tuple[str, str] | None:
    """The converter window of the ``global`` door window when the mesh is finer than its picture can show, with the
    reason, or None (the mesh's own spacing, ``global-mesh``, as before).

    The picture's grid is the whole sphere on a lat-lon grid with one column per pixel of the picture's width, at
    most :data:`PICTURE_GRID_MAX_COLUMNS`: an 1800-pixel picture is 0.2 degrees (22.2 km), 1800 x 901 = 1.62 M points,
    whatever the mesh and however long the run. A mesh coarser than that (60 and 120 km globes) keeps its own spacing,
    and its picture is unchanged; its subtitle names the render grid either way.

    A mesh whose own spacing is more than 1.1 degrees is drawn at 1 degree (:data:`GLOBE_COARSEST_STEP_DEG`).  THE
    BREAKAGE THIS PREVENTS (the 240 km row's first whole run, 20 Dec 2026): on its 2.143-degree grid the renderer did not
    see a whole globe, centred the map on 179 E and broke every isobar along a white line there, and its smoothing,
    which counts grid points, hid a 964 hPa low from the L marks while a weaker one was marked.

    THE BREAKAGE THIS PREVENTS, MEASURED (a canary run, 48 h 96 -> 3 km Arizona zoom globe on
    one RTX PRO 6000 box, 2026-10-30): ``global-mesh`` takes the mesh's MEDIAN cell spacing, three cells in four of that
    mesh are its 3 km core, so the global view was the whole sphere at 9.4 km, 4240 x 2121 = 9.0 M points, for a
    picture 1800 pixels across. The renderer's import holds about 10 KB per grid point per frame (RTX 5090 host, real hex
    frames: 15-17 GB for one 1.62 M-point frame, rising and falling frame by frame, not with the run's length), so
    the global view's renderer needed 85-96 GB, was killed for host memory 21 times, and the products stage exited 1
    after a 3 h forecast (its live passes listed failed_views=global too). The same rule asked 3.6 M points of a
    uniform 15 km globe for the same picture."""

    if mesh is None or width <= 0:
        return None
    columns = min(int(width), PICTURE_GRID_MAX_COLUMNS) // 2 * 2
    median = mesh_median_spacing_m(mesh) if columns >= 4 else None
    if median is None or median <= 0.0:
        return None
    mesh_columns = 2 * math.ceil(math.pi * _GLOBAL_WINDOW_RADIUS_M / median)
    if 360.0 / mesh_columns > 1.1 * GLOBE_COARSEST_STEP_DEG and columns >= round(360.0 / GLOBE_COARSEST_STEP_DEG):
        step = GLOBE_COARSEST_STEP_DEG
        return f"latlon:-90,90,-180,{180.0 - step!r},{step!r}", (
            f"the mesh's median spacing {median / 1000.0:.0f} km is coarser than a whole globe is drawn at; drawn at {step:g} "
            f"degree ({round(360.0 / step)} x {round(180.0 / step) + 1})")
    if mesh_columns <= columns:
        return None
    step = 180.0 / (columns // 2)
    why = (f"the mesh's median spacing {median / 1000.0:.3f} km asks {mesh_columns} columns for a picture "
           f"{width} pixels across; drawn at {step:g} degrees ({columns} x {columns // 2 + 1})")
    return f"latlon:-90,90,-180,{180.0 - step!r},{step!r}", why


#: The share of a mesh's cells at or finer than its far field: the far field's spacing is the spacing this share of
#: cells does not exceed (a zoom globe's background, where most of the sphere's area lies).
FAR_FIELD_PERCENTILE = 90.0


def whole_sphere_window(window: str) -> bool:
    """Whether a door window is the whole globe: ``global``, or the lat-lon window over every latitude and longitude
    the products door hands its global view on a variable-resolution mesh (products_door.global_window)."""
    if window == "global":
        return True
    match = re.fullmatch(r"latlon:([-0-9.e]+),([-0-9.e]+),([-0-9.e]+),([-0-9.e]+),([-0-9.e]+)", str(window))
    if match is None:
        return False
    south, north, west, east, step = (float(v) for v in match.groups())
    return south <= -89.9 and north >= 89.9 and east - west + step >= 359.9


def global_column_window(mesh: Path | None, picture_window: str) -> tuple[str, str] | None:
    """The lat-lon window the whole globe's click-anywhere column store is written on, with why, or None (the
    picture's own grid serves: a uniform mesh, or a far field no coarser than the picture).

    THE BREAKAGE THIS PREVENTS (render-anywhere item 17, the Cape, hex 0.6.2, 22 Nov 2026): the global view's store
    was written on the picture's 0.2-degree grid (1800 x 901 columns) over a mesh whose background is 120 km, about
    450 MB an hour, 76 GB for a 7-day hourly run, mostly the same coarse cell repeated 30 times. It is now written at
    the far field's own spacing (the 90th-percentile cell spacing, about 1 degree for a 100-120 km background): a
    sounding still answers any click on the globe, from the cells the model has there, and the fine regions keep
    their full 3 km columns in their own views' stores (refined-core, refined-core-2 ...), which a click inside them
    reads."""
    # The converter's own whole-sphere window is spelt "global-mesh" (converter_window("global")); the door's word is
    # "global". THE BREAKAGE THIS PREVENTS (render-anywhere item 17, reopened twice, verify-2 and engine-again,
    # 22 Nov 2026): the products door's global view converts at "global-mesh", which this test did not know, so the
    # Cape's global store was still 1,422,887,835 B for 4 frames on the products door's own path.
    whole_mesh = str(picture_window) in ("global", "global-mesh")
    if mesh is None or not (str(picture_window).startswith("latlon:") or whole_mesh):
        return None
    try:
        # the picture's lat-lon step, or for the converter's own global window the mesh's median spacing
        picture_step = (float(str(picture_window).split(",")[4]) if not whole_mesh else None)
    except (IndexError, ValueError):
        return None
    try:
        import numpy as np
        from woof.netcdf_bridge import open_dataset

        grid = open_dataset(Path(mesh))
        radius = float(grid.getncattr("sphere_radius"))
        area = np.asarray(grid.variables["areaCell"][:], dtype=np.float64).ravel()
    except Exception:  # noqa: BLE001 - an unreadable mesh keeps the picture grid's store
        return None
    if not (radius > 0.0) or area.size == 0 or not np.all(np.isfinite(area)):
        return None
    spacing = np.sqrt(2.0 * (area / (radius * radius)) / math.sqrt(3.0)) * _MPAS_EARTH_RADIUS_M
    far = float(np.percentile(spacing, FAR_FIELD_PERCENTILE))
    degree_m = math.pi * _GLOBAL_WINDOW_RADIUS_M / 180.0
    if picture_step is None:
        picture_step = float(np.median(spacing)) / degree_m
    step = far / degree_m
    # whole steps that divide 180 degrees evenly, never finer than the picture's
    step = 180.0 / max(2, math.floor(180.0 / max(step, picture_step)) // 2 * 2)
    if step < 1.5 * picture_step:
        return None
    columns, rows = int(round(360.0 / step)), int(round(180.0 / step)) + 1
    why = (f"the far field's spacing is {far / 1000.0:.0f} km (90th percentile of the cells): the whole globe's "
           f"store is written at {step:g} degrees ({columns} x {rows} columns), not on the picture's "
           f"{picture_step:g}-degree grid; the fine regions' columns are in their own views' stores")
    return f"latlon:-90,90,-180,{180.0 - step!r},{step!r}", why


#: The renderer's word for a whole-globe map's central meridian (rustwx-products, engine-patches/renderer.patch). A renderer
#: without the patch ignores it and draws about 0, as before.
GLOBE_CENTRAL_MERIDIAN_ENV = "RUSTWX_GLOBE_CENTRAL_MERIDIAN"
#: A mesh whose finest plateau holds more than this share of its cells is a uniform globe: no place to centre on.
GLOBE_CENTRE_MAX_SHARE = 0.5


def globe_central_meridian(mesh: Path | None) -> tuple[float, str] | None:
    """(longitude, why) a variable-resolution mesh's whole-globe maps are drawn about: its largest fine region's.

    THE BREAKAGE THIS PREVENTS (render-anywhere item 24, Fiji, hex 0.6.2, 22 Nov 2026): every whole-globe map was
    Robinson about 0, so a fine region on the date line sat half at the right edge (Viti Levu, 178 E) and half at the
    left (Taveuni and Lau, 179 W), and the 999.8 hPa low near Samoa was split the same way. None for a uniform mesh
    or one that cannot be read (drawn about 0, as before)."""

    from .fine_regions import mesh_regions

    regions = mesh_regions(mesh)
    if not regions or regions[0].get("share", 1.0) > GLOBE_CENTRE_MAX_SHARE:
        return None
    first = regions[0]
    return first["lon"], (f"the mesh's {'largest ' if len(regions) > 1 else ''}fine region "
                          f"({first['finest_km']:g} km at {first['lat']:.2f}, {first['lon']:.2f}) is in the "
                          f"middle of the globe")


#: The renderer's place for units by place (rustwx-products ``plot_design::UnitSystem``): metric outside the US, US
#: units inside it, unless ``RUSTWX_UNITS`` says which.
UNITS_PLACE_ENV = "RUSTWX_UNITS_PLACE"


#: The folder a run's maps keep their colour scales in, one file per product and grid (rustwx-products
#: ``plot_design::ScaleHold``): the first frame drawn chooses the scale and every later frame reads it, in any process.
SCALE_HOLD_ENV = "RUSTWX_SCALE_HOLD"

#: A product's scale by name, ``product=MIN:MAX[:STEP]`` or ``product=standard``, ``;`` between them (rustwx-products
#: ``plot_design::parse_user_scales``).
SCALES_ENV = "RUSTWX_SCALES"

#: The folder of a delivered tree that :data:`SCALE_HOLD_ENV` names, one folder in it per run start.
SCALE_HOLD_FOLDER = ".colour-scales"


def scale_environment(root: Path, start: str | None, *, env: dict | None = None) -> dict[str, str]:
    """The renderer's words that keep one colour scale per product and view for a whole run.

    THE BREAKAGE THIS PREVENTS (a 120 km globe, 19 Dec 2026): every hour is drawn by a renderer start of its own, and
    each chose its scale from its own field. The 2 m temperature of the whole globe ran -60 to 120 F at hours 0 and 1,
    and about 13 and 16 F lower at hours 2 and 3, because more of Antarctica had passed -60 F: the same warm sea changed
    from dark red to pink in the loop. The hours now share the scale the first one drawn set. A field beyond a fixed
    scale's ends adds bands there and moves no colour, so two runs compare. A value the caller has set is kept.

    THE BREAKAGE THIS PREVENTS (0.7.13, a 60 km globe, 22 May 2024 12Z): this door held a globe's 2 m temperature to
    -60 to 120 F by name, so all of Antarctica below -60 F was one colour, while the renderer had the bands."""

    env = dict(os.environ) if env is None else env
    if env.get(SCALE_HOLD_ENV):
        return {}
    return {SCALE_HOLD_ENV: str(Path(root).resolve() / SCALE_HOLD_FOLDER / (re.sub(r"\D", "", str(start or "")) or "run"))}


#: The maps that say something only in heat or in cold (rustwx-products ``heat_and_cold::HEAT_AND_COLD_MAPS``). A door's
#: own list draws each from the first frame of the run with something to show on it; a map asked for by name is always drawn.
HEAT_AND_COLD_PRODUCTS = ("heat_index_2m", "wbgt_2m", "wind_chill_2m")
#: How the renderer's reason for such a map begins (``heat_and_cold::NOTHING_TO_SHOW``).
NOTHING_TO_SHOW = "nothing to show yet: "


def when_shown_arguments(renderer_exe: Path, products) -> list[str]:
    """The renderer's words for the maps of ``products`` a door's own list names; none for a renderer without them."""
    if not products or not engine_accepts(renderer_exe, "--when-shown"):
        return []
    return ["--when-shown", ",".join(products)]


def without_undue(skipped: list[dict[str, str]]) -> tuple[list[dict[str, str]], dict[str, str]]:
    """``skipped`` less the maps that had nothing to show, and those with their reasons.

    THE BREAKAGE THIS PREVENTS (0.7.13, a January snowstorm at 3 km): the default set drew a wet bulb globe temperature
    map every hour, a single dark blue because every value lay below the scale. Such a map is not due: it is neither a
    skipped map of its frame nor a failure, and it is named once, with the reason, in ``products_unavailable``."""
    undue = {item["product"]: item["reason"][item["reason"].index(NOTHING_TO_SHOW):]
             for item in skipped if NOTHING_TO_SHOW in item["reason"]}
    return [item for item in skipped if NOTHING_TO_SHOW not in item["reason"]], undue


def units_place(mesh: Path | None) -> str | None:
    """``lat,lon`` of a variable-resolution mesh's largest fine region: every map of one run is drawn in the units
    of the place the run was made for (render-anywhere item 11, 22 Nov 2026: Singapore, Fiji, Cape Town, Svalbard and
    Lhasa runs were drawn in degrees F and inches). None for a uniform mesh, or one that cannot be read; the renderer
    then judges each map by its own centre."""

    if mesh is None:
        return None
    try:
        from .fine_regions import mesh_regions

        regions = mesh_regions(mesh)
    except Exception:  # noqa: BLE001 - a mesh that cannot be read leaves the renderer's own rule
        return None
    if not regions or regions[0].get("share", 1.0) > GLOBE_CENTRE_MAX_SHARE:
        return None
    return f"{regions[0]['lat']:.3f},{regions[0]['lon']:.3f}"


#: A limited-area run's core maps keep the converter's own window (``--window mesh``) while its grid is within this
#: factor of the region's core spacing; past it, limited_area_window names the same frame at the core's spacing.
LIMITED_AREA_DETAIL_TOLERANCE = 1.10
#: rw-mpas window.rs constants the converter's limited-area frame is built with (Window::window_over_selected_cells).
_WINDOW_MARGIN = 0.10
_WINDOW_MAX_POINTS = 2000
_WINDOW_MIN_LAMBERT_LAT = 10.0
_WINDOW_TRUELAT_HALF_SPAN = 5.0
_WRF_RADIUS_M = 6_370_000.0
_MPAS_RADIUS_M = 6_371_229.0


def limited_area_window(mesh) -> tuple[str, str | None]:
    """The refined-core window of a LIMITED-AREA mesh, and why when it is not the converter's own ``mesh``.

    ``--window mesh`` on a limited-area mesh (rw-mpas Window::regional_focus) frames every cell at the MEDIAN spacing
    of every cell. A large region's cells are mostly its core, so that median is the core's; a small region's are
    mostly its boundary rings and transition. THE BREAKAGE THIS PREVENTS: a 45 km region with a 3 km core from an
    RRFS start (30 Nov 2026) was drawn on the median of all its cells, not its core: on the 0.4.14 mesh (1,221 cells
    from 2.94 to 6.35 km) a 6.006 km grid labelled "Core zoom 5.1-6.1 km"; on the 0.7.6 mesh (geometry 2, 2,297
    cells from 2.63 to 4.82 km) a 3.344 km grid for a 3.029 km core. The run's own detail is its core's median spacing
    (the cells within min(2, sqrt(max/min)) of the finest: Window::refined_region, the rule the converter's own
    mesh_focus uses for a zoom globe's core). When the converter's median is within LIMITED_AREA_DETAIL_TOLERANCE of
    it (a uniform mesh's always is), its own window is kept and nothing changes. Otherwise the same frame the converter
    derives (every cell, the unit-vector centre, a 10 % margin, a Lambert cone bracketing the centre or lat-lon within
    10 degrees of the equator, at most 2,000 points a side) is named explicitly at the core's spacing. Retires when
    the converter's regional_focus sizes its grid from the core."""

    try:
        import numpy as np
        from netCDF4 import Dataset

        from .netcdf_lock import NETCDF
        with NETCDF, Dataset(mesh) as grid:
            lat = np.degrees(np.asarray(grid["latCell"][:], dtype=np.float64))
            lon = np.degrees(np.asarray(grid["lonCell"][:], dtype=np.float64))
            area = np.asarray(grid["areaCell"][:], dtype=np.float64)
            radius = float(grid.getncattr("sphere_radius"))
    except Exception:  # noqa: BLE001 - an unreadable mesh keeps the converter's own window, which names its error
        return "mesh", None
    if area.size == 0 or not radius > 0.0 or not np.all(np.isfinite(area)) or np.any(area <= 0.0):
        return "mesh", None
    # rw-mpas read_mesh_cell_spacing: sqrt(2 * areaCell / sqrt(3)) on the unit sphere, times MPAS's radius
    return limited_area_frame(lat, lon, np.sqrt(2.0 * (area / (radius * radius)) / math.sqrt(3.0)) * _MPAS_RADIUS_M)


def limited_area_frame(lat, lon, spacing) -> tuple[str, str | None]:
    """limited_area_window over a mesh's cells (numpy arrays: latitude and longitude in degrees, spacing in metres)."""

    import numpy as np

    finest, coarsest = float(spacing.min()), float(spacing.max())
    whole = float(np.partition(spacing, spacing.size // 2)[spacing.size // 2])
    core_cells = spacing[spacing <= min(2.0, math.sqrt(coarsest / finest)) * finest]
    core = float(np.partition(core_cells, core_cells.size // 2)[core_cells.size // 2])
    if whole <= core * LIMITED_AREA_DETAIL_TOLERANCE:
        return "mesh", None
    why = (f"the converter's limited-area grid is the median of every cell, {whole / 1000.0:.3f} km, "
           f"{whole / core:.2f} x the core's {core / 1000.0:.3f} km ({core_cells.size} of {spacing.size} cells); "
           f"the same frame at the core's spacing")
    rad = math.pi / 180.0
    x = np.cos(lat * rad) * np.cos(lon * rad)
    y = np.cos(lat * rad) * np.sin(lon * rad)
    z = np.sin(lat * rad)
    mean = np.array([x.mean(), y.mean(), z.mean()])
    norm = float(np.linalg.norm(mean))
    if not norm > 1.0e-6:
        return "mesh", None
    clat = math.degrees(math.asin(max(-1.0, min(1.0, mean[2] / norm))))
    clon = math.degrees(math.atan2(mean[1], mean[0]))
    span = _WINDOW_MAX_POINTS - 1
    if abs(clat) < _WINDOW_MIN_LAMBERT_LAT:
        half_lat = float(np.abs(lat - clat).max())
        half_lon = float(np.abs((lon - clon + 180.0) % 360.0 - 180.0).max())
        step = core / (rad * _WRF_RADIUS_M)
        half_lat, half_lon = max(half_lat * (1.0 + _WINDOW_MARGIN), step), max(half_lon * (1.0 + _WINDOW_MARGIN), step)
        step = max(step, 2.0 * half_lat / span, 2.0 * half_lon / span)
        nx = max(2, min(_WINDOW_MAX_POINTS, math.ceil(2.0 * half_lon / step) + 1))
        ny = max(2, min(_WINDOW_MAX_POINTS, math.ceil(2.0 * half_lat / step) + 1))
        south = clat - 0.5 * (ny - 1) * step
        west = clon - 0.5 * (nx - 1) * step
        return f"latlon:{south!r},{south + (ny - 1) * step!r},{west!r},{west + (nx - 1) * step!r},{step!r}", why
    hemi = 1.0 if clat >= 0.0 else -1.0
    half_span = min(_WINDOW_TRUELAT_HALF_SPAN, 0.5 * abs(clat))
    t1 = hemi * (abs(clat) - half_span)
    t2 = hemi * min(abs(clat) + half_span, 89.0)
    if abs(t1 - t2) > 0.1:
        cone = ((math.log10(math.cos(t1 * rad)) - math.log10(math.cos(t2 * rad)))
                / (math.log10(math.tan((45.0 - abs(t1) / 2.0) * rad)) - math.log10(math.tan((45.0 - abs(t2) / 2.0) * rad))))
    else:
        cone = math.sin(abs(t1) * rad)

    def plane(la, lo):  # WRF llij_lc in metres, origin at the pole (rw-mpas LambertProjection)
        dlon = (lo - clon + 180.0) % 360.0 - 180.0
        rm = (_WRF_RADIUS_M * math.cos(t1 * rad) / cone
              * (np.tan((90.0 * hemi - la) * rad / 2.0) / math.tan((90.0 * hemi - t1) * rad / 2.0)) ** cone)
        return hemi * rm * np.sin(cone * dlon * rad), -rm * np.cos(cone * dlon * rad)

    px, py = plane(lat, lon)
    cx, cy = plane(np.array([clat]), np.array([clon]))
    half_w = max(float(np.abs(px - cx[0]).max()) * (1.0 + _WINDOW_MARGIN), core)
    half_h = max(float(np.abs(py - cy[0]).max()) * (1.0 + _WINDOW_MARGIN), core)
    dx = max(core, 2.0 * half_w / span * (1.0 + 1.0e-12), 2.0 * half_h / span * (1.0 + 1.0e-12))
    nx = max(2, min(_WINDOW_MAX_POINTS, math.ceil(2.0 * half_w / dx) + 1))
    ny = max(2, min(_WINDOW_MAX_POINTS, math.ceil(2.0 * half_h / dx) + 1))
    return f"lambert:{clat!r},{clon!r},{dx!r},{nx},{ny},{t1!r},{t2!r},{clon!r}", why


def default_view(window: str) -> str:
    """The view name a window files under when ``--view`` is not given."""

    if window.startswith(WINDOW_SPEC_PREFIXES):
        return "region"
    return "global" if window.startswith("global") else window


def checked_view(view: str) -> str:
    if not _VIEW.match(view or ""):
        raise RenderDoorError(
            f"--view {view!r} must be lower-case letters, digits and '-', "
            f"starting with a letter or digit (at most 40): it becomes a "
            f"folder and part of every filename, so a space or a slash would "
            f"split one picture's name into a path.")
    return view


def grid_token(grid_label: str | None, engine_domain: str) -> str:
    """``hex 15 km`` -> ``hex15km``; the engine's own domain token when the
    converter named no grid (an older engine), so a name is never empty."""

    if grid_label:
        token = "".join(ch for ch in str(grid_label).lower()
                        if ch.isascii() and (ch.isalnum() or ch in "-."))
        if token:
            return token
    return engine_domain or NATIVE_GRID


def lead_token(lead_seconds, filename: str) -> str:
    """``f006`` for a whole-hour lead, ``f000h30m`` for a sub-hourly one.

    Read from the converter's own ``lead_seconds`` when it reported one;
    otherwise the engine filename's ``fNNN`` segment (whole hours only)."""

    try:
        seconds = int(lead_seconds)
    except (TypeError, ValueError):
        seconds = None
    if seconds is not None and seconds >= 0:
        hours, rest = divmod(seconds, 3600)
        minutes, seconds = divmod(rest, 60)
        lead = f"f{hours:03d}"
        if minutes or seconds:
            lead += f"h{minutes:02d}m"
        if seconds:
            lead += f"{seconds:02d}s"
        return lead
    for part in Path(filename).stem.split("_"):
        if _LEAD_SEGMENT.match(part):
            return part
    return "f-unknown"


def product_file_name(token: str, view: str, product: str, lead: str | None = None) -> str:
    """``hex15km_global_500mb_height_winds_f006.png``: model and mesh,
    view, product, lead."""

    if lead is None:
        return legacy_product_file_name(token, view, product)
    return f"{token}_{view}_{product}_{lead}.png"


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``path`` whole or not at all: a temporary file beside it, then a rename over it.

    Live draws run as several door processes at once into one tree (first_look.py), and a host (the WOOF
    worker) reads these files while they draw; a reader never sees half a JSON file or half a page."""

    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


@contextlib.contextmanager
def folder_lock(folder: Path, name: str):
    """An exclusive lock between door processes on one file of a view folder (POSIX ``flock``; on a host
    without it, the in-process lock only). Held only around a read-merge-write."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with _GEOREF_LOCK:
        try:
            import fcntl
        except ImportError:  # Windows: live draws run on the Linux run boxes; tests run in one process
            yield
            return
        with open(folder / f".{name}.lock", "a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def write_new_json(folder: Path, stem: str, doc: dict) -> Path:
    """``<folder>/<stem>.json``, or ``<stem>-<UTC stamp>.json`` when that name is taken, created exclusively.

    A second render into the same tree keeps the first one's receipt; two door processes drawing one view
    at once (live draws) can no longer both find the plain name free and write over each other."""

    folder = Path(folder)
    text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    temporary = folder / f".{stem}.{os.getpid()}.{threading.get_ident()}.tmp"
    temporary.write_text(text, encoding="utf-8")
    try:
        candidates = [folder / f"{stem}.json"]
        while True:
            for target in candidates:
                try:
                    os.link(temporary, target)  # atomic and exclusive: fails when the name exists
                    return target
                except FileExistsError:
                    continue
                except OSError:  # a filesystem without hard links: an exclusive create, then the write
                    try:
                        with open(target, "x", encoding="utf-8") as stream:
                            stream.write(text)
                        return target
                    except FileExistsError:
                        continue
            stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            candidates = [folder / f"{stem}-{stamp}.json"]
    finally:
        temporary.unlink(missing_ok=True)


def carry_georef(raw_out: Path, moved: dict[str, str], folder: Path) -> int:
    """Re-key the renderer's ``render-georef.json`` to the filed names.

    The renderer writes one georeference per picture, keyed by the name it
    gave the picture inside its own output folder.  Those names are gone
    once the door files the pictures, so the records are carried to
    ``<folder>/render-georef.json`` (the view's folder) keyed by paths
    relative to that folder, the renderer's own convention; without this
    every delivered picture lost the transform that puts a latitude and
    longitude on its pixels.  Returns the records carried."""

    source = Path(raw_out) / "render-georef.json"
    if not moved or not source.is_file():
        return 0
    try:
        held = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    target = Path(folder) / "render-georef.json"
    # Read, merge and write under one lock: tile passes run side by side in this process, and live draws
    # (first_look.py) run as several door processes into the same view folder.
    with folder_lock(folder, "render-georef"):
        try:
            merged = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            merged = {key: value for key, value in held.items()
                      if key not in ("panels", "without_georeference")}
            merged["panels"] = {}
            merged["without_georeference"] = []
        merged.setdefault("panels", {})
        merged.setdefault("without_georeference", [])
        carried = 0
        for key, record in (held.get("panels") or {}).items():
            new = moved.get(Path(key).as_posix())
            if new is not None:
                merged["panels"][new] = record
                carried += 1
        for absence in held.get("without_georeference") or []:
            new = moved.get(Path(str(absence.get("path", ""))).as_posix())
            if new is not None:
                merged["without_georeference"].append(dict(absence, path=new))
                carried += 1
        for key in ("generated_utc", "schema"):
            if key in held:
                merged[key] = held[key]
        atomic_write_text(target, json.dumps(merged, indent=2, sort_keys=True) + "\n")
    return carried


def place_path(out_root: Path, domain: str, product: str, day: str,
               filename: str, tile: str | None = None) -> Path:
    """``<out>/<domain>/<product>/<valid-day>/<filename>`` -- the ruled
    layout, and the only one this door writes.  Nothing may invert it back
    to flat.  A tiled render (``--tiles``) files each picture one segment
    deeper, under its tile: ``<out>/<domain>/<product>/<tile>/<valid-day>/``."""

    product_dir = Path(out_root) / (domain or NATIVE_GRID) / (product or UNCLASSIFIED)
    if tile:
        product_dir = product_dir / tile
    return product_dir / (day or UNDATED) / filename


def default_scratch(out_root: Path) -> Path:
    """A scratch sibling of ``--out``: same parent, never inside the tree."""

    out_root = Path(out_root)
    return out_root.parent / (out_root.name + ".render-scratch")


def refuse_scratch_inside_out(scratch: Path, out_root: Path) -> None:
    scratch_abs = Path(os.path.abspath(scratch))
    out_abs = Path(os.path.abspath(out_root))
    if scratch_abs == out_abs or out_abs in scratch_abs.parents:
        raise RenderDoorError(
            f"--scratch {scratch} is inside the delivered png tree "
            f"{out_root}. Renderer scratch inside a delivered tree is a "
            f"shipped defect (readers publish half-finished temporaries as "
            f"products); give --scratch a directory outside --out, or omit "
            f"it for the sibling default."
        )


def _require_file(path: Path, flag: str, remedy: str) -> Path:
    path = Path(path)
    if not path.is_file():
        raise RenderDoorError(
            f"{flag} names a missing file: {path}. {remedy}"
        )
    return path


def _run(command: list[str], *, log_prefix: str,
         env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    printable = " ".join(str(part) for part in command)
    print(f"{log_prefix} $ {printable}", flush=True)
    # Every view's converters, imports and renders (the core's first) wait at the host budget (first_look.ImportGate,
    # named in WOOF_HEX_IMPORT_GATE by the first look for the live draws and by the products door for its pass), so
    # steps reach their memory peaks together only where the host's memory holds them, and a step the host cannot
    # hold is refused by name (HostBudgetRefusal), never started.
    gate_dir = os.environ.get("WOOF_HEX_IMPORT_GATE")
    if gate_dir and log_prefix in ("CONVERT", "CATALOG", "RENDER"):
        from woof.hex import first_look

        if first_look.gated_view(command) is not None:
            try:
                return first_look.run_gated(command, gate_dir=gate_dir, log_prefix=log_prefix, env=env)
            except first_look.StepDeferred as deferred:
                raise HostBudgetDeferral(str(deferred)) from None
            except first_look.StepRefused as refused:
                raise HostBudgetRefusal(str(refused)) from None
    from . import first_look

    view = first_look.gated_view(command)
    return step_watch.run_watched(command, what=log_prefix if view is None else f"view {view}: {log_prefix}", env=env)


#: Renderer passes (rw_wrfbatch) this process may run at once; ``None`` sets no bound (one render command).
#: The products door sets it for its views (``renderer_slots``).  THE BREAKAGE THIS PREVENTS (hex 0.7.6 walk,
#: test host, 31 GB host, 8 Dec 2026): rw_wrfbatch plans on three quarters of the host's available memory per
#: process (its frame budget takes no flag), and the products stage ran three views' renderers side by side, so
#: together they planned on 2.25 times the host; the kernel killed two (9.6 and 11.7 GB anonymous) and the stage
#: exited 1 with the europe view failed.  The conversions are bounded separately (auto_frame_jobs) and stay parallel.
_RENDERER_GATE: threading.BoundedSemaphore | None = None


@contextlib.contextmanager
def renderer_slots(count: int):
    """At most ``count`` renderer passes at once in this process while the block runs (the views' threads share it)."""

    global _RENDERER_GATE
    previous = _RENDERER_GATE
    _RENDERER_GATE = threading.BoundedSemaphore(max(1, int(count)))
    try:
        yield
    finally:
        _RENDERER_GATE = previous


#: The renderer's last line when it drew nothing it was asked for and failed at nothing.
_NOTHING_DUE = re.compile(r"batch render incomplete: (?:pass \S+ )?rendered=0 skipped=\d+ failed=0$")


def nothing_was_due(rendered, skipped, products: str, stderr: str | None) -> bool:
    """Whether a renderer that exited non-zero failed at nothing: it drew no map, gave a reason for every map it was
    asked for, and its own last line counts no failure.

    THE BREAKAGE THIS PREVENTS (0.7.6 to 0.7.13, a zoom globe with maps every 15 minutes): the windowed maps close at
    whole forecast hours, so a quarter-hour frame asked for them alone draws none, the renderer calls that incomplete,
    and a run with every one of its maps ended as a failed products step."""
    asked = {name.strip() for name in products.split(",") if name.strip()}
    lines = [line.strip() for line in (stderr or "").splitlines() if line.strip()]
    return (not rendered and bool(asked) and asked <= {item["product"] for item in skipped} and bool(lines)
            and _NOTHING_DUE.search(lines[-1]) is not None)


def window_is_due(lead_seconds: int, minimum_hours: int) -> bool:
    """Whether a map that needs ``minimum_hours`` of run (0: a frame's own map) can close at this lead. A windowed map
    closes at a whole forecast hour, so none is due at a frame between two."""
    return lead_seconds >= minimum_hours * 3600 and not (minimum_hours and lead_seconds % 3600)


def exit_words(returncode: int, stderr: str | None = None) -> str:
    """A failed child's exit in words: a signal by name (SIGKILL named as the out-of-memory killer's signal), with the
    child's last stderr line.  THE BREAKAGE THIS PREVENTS (hex 0.7.6 walk, 8 Dec 2026): a renderer killed for memory
    was reported by the last line it had written ("raster fills on selected GPU device 0 ... RUSTWX_RASTER_DEVICE=cpu
    keeps them on the CPU"), which pointed the user at the GPU raster path instead of the host's memory."""

    tail = [line for line in (stderr or "").splitlines() if line.strip()]
    last = f"; its last line: {tail[-1].strip()}" if tail else ""
    if returncode < 0:
        try:
            name = signal.Signals(-returncode).name
        except ValueError:
            name = f"signal {-returncode}"
        if name == "SIGKILL":
            return (f"killed by SIGKILL: the host most likely ran out of memory (the kernel's out-of-memory killer "
                    f"sends SIGKILL); draw fewer views side by side (--jobs 1) or free host memory{last}")
        return f"killed by {name}{last}"
    return tail[-1] if tail else f"exit {returncode}"


def _run_renderer(command: list[str], *, log_prefix: str,
                  env: dict[str, str] | None) -> subprocess.CompletedProcess:
    """A renderer call.  ``env`` carries the basemap root; ``None`` (a
    caller that resolved none, as the unit tests of one stage do) leaves
    the renderer to its own search.  Inside ``renderer_slots`` it waits for
    a slot."""

    gate = _RENDERER_GATE
    with (gate if gate is not None else contextlib.nullcontext()):
        if env is None:
            return _run(command, log_prefix=log_prefix)
        return _run(command, log_prefix=log_prefix, env=env)


def door_run_start(histories: list[Path], given: str | None) -> str | None:
    """The run start the door renders with: ``--simulation-start`` when given; else the histories' own.

    Several frames need it (histories_run_start refuses when they cannot give one).  One frame takes the start it
    carries when it carries one, and is filed at lead 0 as before when it carries none.  THE BREAKAGE THIS PREVENTS
    (0.6.2, 20 Nov 2026, a 3 h hrrrv5 run from an installed wheel): ``render --history
    history.2026-11-19_15.00.00.nc`` of a run started at 12Z was labelled "Init 11/19 15Z | F000 | Valid 11/19 15Z": the
    picture named a start the run never had, and the file was named f000.

    A frame that carries no start of its own takes the one its run folder's forecast receipt names. THE BREAKAGE THIS
    PREVENTS (woof hex 0.7.8, 17 Dec 2026, a 60 km gfs_v17 global run from 12Z): the WOOF-ArWen route's
    ``cuda-history.2026-12-16_13.00.00.nc`` carried no config_start_time, so its render was titled
    "Init 12/16 13Z | F000 | Valid 12/16 13Z"; the run's cuda-v841-forecast-receipt.json beside it named 12Z."""
    if given:
        return given
    if len(histories) > 1:
        return histories_run_start(histories)
    import netCDF4

    from .netcdf_lock import NETCDF

    try:
        with NETCDF, netCDF4.Dataset(str(histories[0])) as dataset:
            value = str(dataset.getncattr("config_start_time")).strip() if "config_start_time" in dataset.ncattrs() else ""
    except OSError:
        return None     # not a netCDF file the door can read here: the converter names what it cannot read
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}:\d{2}:\d{2}", value):
        return value
    return _folder_run_start(histories)


def _folder_run_start(histories: list[Path]) -> str | None:
    """The run start the forecast receipt beside the frames names, when every frame lies in that one folder."""
    folders = {Path(history).resolve().parent for history in histories}
    if len(folders) != 1:
        return None
    from .products_door import receipt_run_start

    return receipt_run_start(next(iter(folders)))


def histories_run_start(histories: list[Path]) -> str | None:
    """The run start every history names in ``config_start_time``, as ``YYYY-MM-DD_HH:MM:SS``.

    THE BREAKAGE THIS PREVENTS (0.6.1, reproduced on the transport products page's render): given several
    history frames and no ``--simulation-start``, the converter filed every frame as lead 0, so each frame's
    pictures overwrote the one before and the door still ended ``failed=0``. An MPAS history carries its run's
    start (``config_start_time``), so the door reads it there. Histories that name two starts, or a history
    that names none, are refused: the door cannot tell the leads apart and says which flag does."""
    import netCDF4

    from .netcdf_lock import NETCDF

    starts: dict[str, list[str]] = {}
    for history in histories:
        with NETCDF, netCDF4.Dataset(str(history)) as dataset:
            value = str(dataset.getncattr("config_start_time")).strip() if "config_start_time" in dataset.ncattrs() else ""
        starts.setdefault(value, []).append(Path(history).name)
    if set(starts) == {""}:
        # No frame carries a start (an ArWen-route run's cuda-history frames before 0.7.12): the run folder's own
        # forecast receipt names it.
        value = _folder_run_start(histories)
        if value:
            return value
    if "" in starts:
        raise RenderDoorError(
            f"{len(histories)} history frames and no --simulation-start, and {starts[''][0]} names no run start "
            "(config_start_time): without one every frame is filed as lead 0 and each overwrites the last. "
            "Give the run start: --simulation-start YYYY-MM-DD_HH:MM:SS")
    if len(starts) > 1:
        named = "; ".join(f"{value} ({names[0]})" for value, names in sorted(starts.items()))
        raise RenderDoorError(
            f"the history frames name {len(starts)} run starts ({named}): render one run at a time, or give "
            "--simulation-start YYYY-MM-DD_HH:MM:SS")
    value = next(iter(starts))
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}:\d{2}:\d{2}", value):
        raise RenderDoorError(
            f"the histories' run start {value!r} is not YYYY-MM-DD_HH:MM:SS: give --simulation-start")
    return value


#: The formats a converted frame can be written in: compressed netCDF-4 (what every netCDF 4 reader opens), and the two
#: uncompressed classic ones for a reader that has nothing newer (CDF-5 holds a variable over 4 GiB, CDF-2 does not).
NC_FORMATS = ("netcdf4", "cdf5", "cdf2")
#: The converter's own words: ``none`` has it write the classic format named by ``--format``, else it writes netCDF-4.
COMPRESSION_ENV = "GPUWM_HISTORY_COMPRESSION"
COMPRESSION_ENV_LEGACY = "GPUWM_RENDER_NETCDF4_DEFLATE"


def written_format(path) -> str | None:
    """The format a netCDF file is in, from its first bytes; None for a file that cannot be read or is not one."""

    try:
        with open(path, "rb") as stream:
            head = stream.read(4)
    except (OSError, TypeError):
        return None
    if head == b"\x89HDF":
        return "netcdf4"
    return {b"CDF\x01": "cdf1", b"CDF\x02": "cdf2", b"CDF\x05": "cdf5"}.get(head)


def asked_format(nc_format: str) -> str:
    """The format ``--nc-format`` writes here: the one asked for, but CDF-5 for netCDF-4 on a host whose own setting
    (``GPUWM_HISTORY_COMPRESSION=none``) turns compression off."""

    return "cdf5" if nc_format == "netcdf4" and os.environ.get(COMPRESSION_ENV, "").strip().lower() == "none" else nc_format


def format_environment(nc_format: str, env: dict[str, str] | None) -> dict[str, str] | None:
    """The converter's environment for ``nc_format``: a classic format asked for by name is written, uncompressed.

    THE BREAKAGE THIS PREVENTS (0.7.13): ``export --nc-format cdf2`` and ``cdf5`` both wrote compressed netCDF-4, and the
    receipt said cdf2 or cdf5, so a program that reads classic netCDF alone could not open what it was promised."""

    if nc_format not in ("cdf2", "cdf5"):
        return env
    out = {**(os.environ if env is None else env), COMPRESSION_ENV: "none"}
    out.pop(COMPRESSION_ENV_LEGACY, None)
    return out


def convert_frames(convert_exe: Path, *, histories: list[Path] | None,
                   mesh: Path | None, scratch: Path, window: str,
                   field_set: str, simulation_start: str | None,
                   nc_format: str, compose: Path | None = None,
                   compose_base_only: bool = False,
                   init: Path | None = None,
                   diagnostics: Path | None = None,
                   model_label: str | None = None,
                   remap: str = "nearest",
                   jobs: int = 1,
                   explicit_jobs: bool = False,
                   grid_label: str | None = None,
                   env: dict[str, str] | None = None) -> tuple[dict, list[str]]:
    """Run ``rw_mpas_convert`` once over the whole series.

    Returns ``(report, invocation)`` where ``report`` is the converter's own
    JSON receipt (mesh/weights digests, per-frame output digests and absent
    WRF fields).  A converter refusal is relayed verbatim -- it already
    names the file and the field.

    With ``compose``, the source list in that file owns the meshes and the
    histories and ``histories``/``mesh`` are not passed: two source lists
    that can disagree about which run is the base is a worse failure than
    one flag being unavailable, so the converter refuses the pair and this
    door does not construct it."""

    pairing = None
    legacy_diagnostics = False
    if diagnostics is not None:
        if compose is not None or len(histories or []) != 1:
            raise RenderDoorError("--diagnostics requires one history and no --compose: it names the "
                                  "diag stream file of that one history's valid time")
        # A converter that names --diagnostics-sha256 in its usage reads the file through that flag
        # (the 2026-10-14 split-history reader); the converter woof ships reads a history's diag
        # stream file of the same time from beside the history (history.T.nc -> diag.T.nc) and has no
        # such flag.  THE BREAKAGE THIS PREVENTS: the door passed --diagnostics to that converter and
        # every `woof hex render --diagnostics` exited 2 ("unknown flag --diagnostics", RRFS bigmesh
        # maps, 2026-10-28).  The named file is now paired with the history under the names the
        # converter pairs on, and the converter's receipt must name it back (checked below).
        legacy_diagnostics = engine_accepts(convert_exe, "--diagnostics-sha256")
        if legacy_diagnostics:
            if init is None:
                raise RenderDoorError(
                    "--diagnostics requires one history, --init, and no --compose: this converter "
                    "reads a named diagnostics file only beside a pinned --init")
        else:
            pairing = pair_diagnostics(Path(histories[0]), Path(diagnostics), Path(scratch))
            histories = [pairing["history"]]
    frames_dir = Path(scratch) / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(scratch) / "convert-report.json"
    command: list[str] = [str(convert_exe)]
    if compose is not None:
        command.extend(("--compose", str(compose)))
        if compose_base_only:
            command.append("--compose-base-only")
    else:
        command.extend(("--history", *[str(item) for item in histories or []]))
        command.extend(("--mesh", str(mesh)))
        if init is not None:
            # The converter sources PHB (g * zgrid) from the run's init file
            # and nothing else: a history frame carries no zgrid, so without
            # this every pressure-level product (500 hPa height and winds,
            # 850 hPa) is refused as missing-fields on every run.
            command.extend(("--init", str(init)))
        if diagnostics is not None and legacy_diagnostics:
            command.extend(("--diagnostics", str(diagnostics),
                            "--diagnostics-sha256", sha256_file(diagnostics),
                            "--init-sha256", sha256_file(init)))
    command.extend((
        "--out-dir", str(frames_dir),
        "--window", window,
        "--field-set", field_set,
        "--format", "cdf5" if nc_format == "netcdf4" else nc_format,
        "--clobber",
        "--json", str(report_path),
    ))
    if simulation_start:
        command.extend(("--simulation-start", simulation_start))
    drawn_label = fitted_model_label(model_label)
    if drawn_label:
        # The plot's metadata row names this model instead of the generic
        # WRF identity every wrfout-shaped frame imports under, fitted to
        # the converter's limit (fitted_model_label) and said so when cut.
        if drawn_label != " ".join(str(model_label).split()):
            print(f"LABEL model label shortened to the metadata row's {MODEL_LABEL_MAX_CHARS} "
                  f"characters: {model_label!r} -> {drawn_label!r}", flush=True)
        command.extend(("--model-label", drawn_label))
    if grid_label:
        # The picture's own headline name (drawn_grid_label): passed only to a
        # converter that takes it, which also keeps the mesh's label in its
        # receipt as mesh_grid_label for the delivered file names.
        command.extend(("--grid-label", grid_label))
    if remap != "nearest":
        # Linear state, conservative accumulations, nearest categories
        # (rw_mpas_convert --help).  Passed only when asked so an older
        # converter that predates the flag still runs a nearest render.
        command.extend(("--remap", remap))
    if (jobs > 1 or explicit_jobs) and compose is None:
        # Frames are independent, so the converter takes several at a time;
        # passed only when asked, so an older converter still runs.  A tile
        # pass passes it even at 1: left to itself the converter sizes its
        # frames in flight against the host's whole free memory, which the
        # tile passes beside it are using too.
        command.extend(("--jobs", str(jobs)))
    # A conversion the host budget cannot hold in one call is split into calls of fewer frames: frames are
    # independent, so each call writes the frames the whole one would, into a folder of its own, and the receipt is
    # the calls' frames in order. A one-frame call that still does not fit is refused by the budget by name.
    gate_dir = os.environ.get("WOOF_HEX_IMPORT_GATE")
    if gate_dir and compose is None and diagnostics is None and len(histories or []) > 1:
        from woof.hex import first_look

        kind = first_look.step_kind(command, "CONVERT")
        each = first_look.ImportGate(gate_dir).frames_per_call(kind[0], len(histories)) if kind else len(histories)
        if each < len(histories):
            calls = [list(histories[i:i + each]) for i in range(0, len(histories), each)]
            print(f"HOST-BUDGET split {kind[0]} of {len(histories)} frames into {len(calls)} calls of at most {each}: "
                  f"its measured need over all of them is more than the host can give one step", flush=True)
            parts, invocation = [], None
            for number, chunk in enumerate(calls):
                part, made = convert_frames(
                    convert_exe, histories=chunk, mesh=mesh, scratch=Path(scratch) / f"part-{number:03d}",
                    window=window, field_set=field_set, simulation_start=simulation_start, nc_format=nc_format,
                    init=init, model_label=model_label, remap=remap, jobs=jobs, explicit_jobs=explicit_jobs,
                    grid_label=grid_label, env=env)
                parts.append(part)
                invocation = invocation or made
            return {**parts[0], "frames": [frame for part in parts for frame in part.get("frames") or []]}, invocation
    result = _run(command, log_prefix="CONVERT", env=format_environment(nc_format, env))
    for line in (result.stdout or "").splitlines():
        if line.startswith(("WINDOW\t", "WEIGHTS\t", "CONVERTED\t",
                            "COMPOSITE\t", "SEAM\t", "FINISHED\t",
                            "REMAP\t", "BUDGET\t")):
            print(f"CONVERT {line}", flush=True)
    # A composite drops any hour a source does not carry, and says so on
    # stderr.  Relayed rather than swallowed: a frame silently missing from
    # a delivered series reads as a gap in the weather.
    for line in (result.stderr or "").splitlines():
        if "dropping" in line:
            print(f"CONVERT {line.strip()}", flush=True)
    if result.returncode != 0:
        tail = [line for line in (result.stderr or "").splitlines()
                if line.strip()]
        named = result.returncode == 1 and bool(tail) and tail[-1].strip().startswith("rw_mpas_convert: ")
        raise (ConverterRefusal if named else RenderDoorError)(
            f"rw_mpas_convert exited {result.returncode}: "
            f"{tail[-1] if tail else 'no stderr'}"
        )
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RenderDoorError(
            f"rw_mpas_convert exited 0 but its JSON receipt at "
            f"{report_path} is unreadable ({error}); the receipt is the "
            f"digest evidence, so the render does not proceed without it."
        ) from error
    if pairing is not None:
        report["diagnostics"] = checked_diagnostics_pairing(report, pairing)
    return report, [str(part) for part in command]


#: Free space a frame cache leaves on its disk: at least this much and this share of the disk, so the forecast still
#: writing its frames beside it never runs short (a frame the cache does not keep is converted again, never lost).
FRAME_CACHE_FREE_MARGIN = 20 * 1024 ** 3
FRAME_CACHE_FREE_SHARE = 0.10


def _frame_cache_key(convert_exe: Path, **inputs) -> str:
    """The cache folder of one converter setting: the converter's bytes and every input that shapes its frames."""

    parts = [sha256_file(convert_exe)]
    for name in sorted(inputs):
        value = inputs[name]
        if isinstance(value, Path):
            try:
                st = value.stat()
                value = f"{value.resolve()}:{st.st_size}:{st.st_mtime_ns}"
            except OSError:
                value = str(value)
        parts.append(f"{name}={value}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:24]


def _history_token(history: Path) -> str | None:
    try:
        st = Path(history).stat()
    except OSError:
        return None
    return f"{Path(history).name}.{st.st_size}.{st.st_mtime_ns}"


#: What the windowed maps of a moving run read from the hours before its last move: every plane, and the columns the
#: snowfall's ratio and the soundings are worked out from. The full set's number concentrations, turbulence and smoke
#: are read by no windowed map.
WINDOW_FIELD_SET = "surface"


def convert_moving_frames(cache: Path | None, convert_exe: Path, *, histories: list[Path],
                          sources: dict, joins: dict | None = None, **kwargs) -> tuple[dict, list[list[str]]]:
    """Convert each segment on its own mesh onto the current segment's exact map grid.

    Array indices on two moving meshes are not geographic locations. Derive the
    target window from the current mesh once, then give that explicit grid to
    every earlier source before the renderer differences rain or takes maxima.

    ``joins`` (products_door.moving_window) names the older mesh's frame at each move; with it the run totals of the
    frames after a move continue the ones before it, cell of the map by cell of the map (:mod:`woof.hex.moving_totals`).

    The earlier meshes' frames are read for the windowed maps alone (:data:`WINDOW_FIELD_SET`) and by this pass alone,
    so they stay out of the frame cache and take the joined totals where they are.
    """
    current = (Path(kwargs['mesh']).resolve(), Path(kwargs['init']).resolve() if kwargs.get('init') else None)
    groups = {}
    for history in histories:
        mesh, init = sources[str(history)]
        key = (Path(mesh).resolve(), Path(init).resolve() if init else None)
        groups.setdefault(key, []).append(history)
    if current not in groups:
        raise RenderDoorError('moving window has no frames on the current segment mesh')
    current_frames = groups.pop(current)
    report, invocation = convert_frames_cached(cache, convert_exe, histories=current_frames, **kwargs)
    if len(report.get('frames', ())) != len(current_frames):
        raise RenderDoorError('moving window did not convert every current segment frame')
    if not groups:
        return report, [invocation]
    spec = report.get('window_spec')
    if isinstance(spec, str):
        spec = json.loads(spec)
    try:
        if spec['kind'] == 'lambert':
            explicit = 'lambert:' + ','.join(str(spec[k]) for k in
                ('centre_lat', 'centre_lon', 'dx_metres', 'nx', 'ny', 'truelat1', 'truelat2', 'stand_lon'))
        elif spec['kind'] == 'latlon':
            explicit = 'latlon:' + ','.join(str(spec[k]) for k in
                ('south', 'north', 'west', 'east', 'spacing_degrees'))
        else:
            raise KeyError('kind')
    except (KeyError, TypeError) as error:
        raise RenderDoorError(f'moving window needs the converter target grid, got {spec!r}') from error
    frames = dict(zip(map(str, current_frames), report['frames']))
    invocations = [invocation]
    provenance, own = [], []
    earlier = {**kwargs, 'window': explicit}
    if kwargs.get('field_set') == 'full':
        earlier['field_set'] = WINDOW_FIELD_SET
    for index, ((mesh, init), frames_here) in enumerate(groups.items()):
        options = {**earlier, 'mesh': mesh, 'init': init,
                   'scratch': Path(kwargs['scratch']) / f'moving-source-{index:03d}'}
        converted, command = convert_frames_cached(None, convert_exe, histories=frames_here, **options)
        if len(converted.get('frames', ())) != len(frames_here):
            raise RenderDoorError(f'moving window source {mesh} did not convert every requested frame')
        frames.update(zip(map(str, frames_here), converted['frames']))
        own += [Path(frame['output']) for frame in converted['frames']]
        invocations.append(command)
        provenance.append({'mesh': str(mesh), 'init': str(init) if init else None,
                           'histories': list(map(str, frames_here)), 'window': explicit,
                           'mesh_sha256': converted.get('mesh_sha256'),
                           'weights_sha256': converted.get('weights_sha256')})
    if len(frames) != len(histories):
        raise RenderDoorError('moving window conversion did not cover every history frame')
    crossed = {}
    for index, (stamp, (history, mesh, init)) in enumerate(sorted((joins or {}).items())):
        options = {**earlier, 'mesh': mesh, 'init': init,
                   'scratch': Path(kwargs['scratch']) / f'moving-join-{index:03d}'}
        converted, command = convert_frames_cached(None, convert_exe, histories=[history], **options)
        invocations.append(command)
        crossed[stamp] = Path(converted['frames'][0]['output'])
    from .moving_totals import join_frames
    from .products_door import frame_stamp
    joined = join_frames([(frame_stamp(h), Path(frames[str(h)]['output'])) for h in histories], crossed,
                         Path(kwargs['scratch']) / 'moving-totals', own)
    for index in range(len(crossed)):
        shutil.rmtree(Path(kwargs['scratch']) / f'moving-join-{index:03d}', ignore_errors=True)     # read by the join
    for history, path in zip(histories, joined):
        frames[str(history)] = {**frames[str(history)], 'output': str(path)}
    return {**report, 'frames': [frames[str(h)] for h in histories], 'moving_sources': provenance}, invocations


def convert_frames_cached(cache: Path | None, convert_exe: Path, *, histories: list[Path], **kwargs) -> tuple[dict, list[str]]:
    """:func:`convert_frames`, reusing the frames this run's live draws already converted for the same view.

    THE BREAKAGE THIS PREVENTS (an Arizona zoom globe, 8 x RTX PRO 6000, woof hex 0.4.10, 2026-10-30, and the
    RTX 5090 replay of the same door): the whole-run maps (qpf_1h, the run's maximum wind, ...) need every frame in one
    renderer store, so after the forecast each view converted every frame again, the ones its live draws had just
    converted included; on an RTX 5090 that second conversion was 70 of the pass's 110 s. A live draw links each frame it
    converts into ``cache`` (``<products>.frame-cache-scratch/<case>/<view>/<key>/``, the key being the converter's bytes and
    every input that shapes a frame), and a later pass of the same view converts only the frames not there. The bytes
    are the converter's own from the same inputs, so the pictures are the same. The full pass removes the cache."""

    window = kwargs.get("window")
    if cache is None or not histories or kwargs.get("compose") is not None or kwargs.get("diagnostics") is not None:
        return convert_frames(convert_exe, histories=histories, **kwargs)
    key = _frame_cache_key(convert_exe, mesh=kwargs.get("mesh"), init=kwargs.get("init"), window=window,
                           field_set=kwargs.get("field_set"), simulation_start=kwargs.get("simulation_start"),
                           nc_format=kwargs.get("nc_format"), model_label=kwargs.get("model_label"),
                           remap=kwargs.get("remap"), grid_label=kwargs.get("grid_label"))
    folder = Path(cache) / key
    found: list[dict | None] = []
    for history in histories:
        token = _history_token(history)
        record = None
        if token is not None:
            try:
                record = json.loads((folder / token / "frame.json").read_text(encoding="utf-8"))
                if not Path(record["output"]).is_file():
                    record = None
            except (OSError, ValueError, KeyError, TypeError):
                record = None
        found.append(record)
    head = None
    try:
        head = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        head = None
    missing = [h for h, r in zip(histories, found) if r is None]
    invocation: list[str] = ["frame-cache", str(folder)]
    if missing or head is None:
        if head is None:
            missing, found = list(histories), [None] * len(histories)
        report, invocation = convert_frames(convert_exe, histories=missing, **kwargs)
        new = list(report.get("frames") or [])
        if len(new) != len(missing):
            return report if len(missing) == len(histories) else convert_frames(
                convert_exe, histories=histories, **kwargs)
        head = {k: v for k, v in report.items() if k != "frames"}
        try:
            folder.mkdir(parents=True, exist_ok=True)
            atomic_write_text(folder / "report.json", json.dumps(head, sort_keys=True) + "\n")
        except OSError:
            pass
        made = iter(new)
        for index, (history, record) in enumerate(zip(histories, found)):
            if record is not None:
                continue
            meta = dict(next(made))
            found[index] = meta
            token = _history_token(history)
            output = Path(meta.get("output", ""))
            try:
                size = output.stat().st_size
                disk = shutil.disk_usage(folder)
                if token is None or disk.free - size < max(FRAME_CACHE_FREE_MARGIN, FRAME_CACHE_FREE_SHARE * disk.total):
                    continue
                target = folder / token / output.name
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(output, target)
                except FileExistsError:
                    pass
                atomic_write_text(folder / token / "frame.json", json.dumps({**meta, "output": str(target)}) + "\n")
            except OSError:
                continue  # a disk that takes no hard link (or is short of room): this frame is converted again
    reused = len(histories) - len(missing)
    if reused:
        print(f"FRAME-CACHE {reused} of {len(histories)} frames reused from this run's earlier draws "
              f"({folder.name}); {len(missing)} converted now", flush=True)
    return {**head, "frames": found}, invocation


#: The valid-time stamp MPAS stream file names carry (``history.2023-03-31_18.00.00.nc``).
_STREAM_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}[.:]\d{2}[.:]\d{2}")


def pair_diagnostics(history: Path, diagnostics: Path, scratch: Path) -> dict:
    """Put ``diagnostics`` where the converter reads a history's diag stream file.

    ``rw_mpas_convert`` completes a history from the file whose name is the history's with its last
    ``history`` token replaced by ``diag``, in the same directory (``history.T.nc`` ->
    ``diag.T.nc``, the template MPAS-A and the RRFS fork both write).  When the named file already
    is that file the history is converted where it is; otherwise both are linked (hard link, else
    symbolic link, else copied) into ``<scratch>/diagnostics-pair/`` under those names.  Returns
    ``{history, diag, given, sha256, how}``."""

    name = history.name
    at = name.rfind("history")
    if at < 0:
        raise RenderDoorError(
            f"--diagnostics pairs the diag file with its history by name (history.T.nc beside "
            f"diag.T.nc), and {name} carries no 'history' token to pair on, so the converter "
            f"could not find it; rename the history file to the MPAS template or drop --diagnostics")
    companion = name[:at] + "diag" + name[at + len("history"):]
    # The converter checks a diag file's cells and levels, not its time: the pairing by name is
    # what makes it the same valid time.  A named file whose own name carries another time is
    # refused, so the maps never mix two times.
    stamps = [_STREAM_STAMP.search(text) for text in (name, Path(diagnostics).name)]
    if all(stamps) and stamps[0].group(0) != stamps[1].group(0):
        raise RenderDoorError(
            f"--diagnostics {Path(diagnostics).name} is the diag stream of {stamps[1].group(0)}, and "
            f"--history {name} is {stamps[0].group(0)}; a frame completed from it would draw two "
            f"valid times as one")
    record = {"given": str(diagnostics), "sha256": sha256_file(diagnostics)}
    beside = history.with_name(companion)
    try:
        if beside.exists() and os.path.samefile(beside, diagnostics):
            return {**record, "history": history, "diag": beside, "how": "beside"}
    except OSError:
        pass
    pair = Path(scratch) / "diagnostics-pair"
    pair.mkdir(parents=True, exist_ok=True)
    hows = []
    for source, target in ((history, pair / name), (diagnostics, pair / companion)):
        if target.is_symlink() or target.exists():
            target.unlink()
        try:
            os.link(source, target)
            hows.append("hard link")
        except OSError:
            try:
                os.symlink(Path(source).resolve(), target)
                hows.append("symbolic link")
            except OSError:
                shutil.copyfile(source, target)
                hows.append("copy")
    print(f"DIAGNOSTICS paired {diagnostics} with {history.name} as {companion} "
          f"({', '.join(sorted(set(hows)))})", flush=True)
    return {**record, "history": pair / name, "diag": pair / companion, "how": ", ".join(hows)}


def checked_diagnostics_pairing(report: dict, pairing: dict) -> dict:
    """The converter's receipt must name the paired diag file (by path, and by digest where it
    records one); a frame it completed from another file is refused, never drawn."""

    frames = report.get("frames") or []
    meta = frames[0] if frames else {}
    named = None
    named_sha = None
    fields: list = []
    for key in ("split_streams", "diag_stream"):
        block = meta.get(key) if isinstance(meta, dict) else None
        if isinstance(block, dict) and block.get("diag"):
            named = block.get("diag")
            named_sha = block.get("diag_sha256")
            fields = list(block.get("diag_fields") or [])
            break
    record = {"file": pairing["given"], "sha256": pairing["sha256"], "paired_as": str(pairing["diag"]),
              "how": pairing["how"], "history": str(pairing["history"]), "read": named is not None,
              "fields": fields}
    if named is None:
        print("DIAGNOSTICS not read: the history carries every field the converter maps", flush=True)
        return record
    try:
        same = os.path.samefile(named, pairing["diag"])
    except OSError:
        same = Path(named) == Path(pairing["diag"])
    if not same or (named_sha and named_sha != pairing["sha256"]):
        raise RenderDoorError(
            f"rw_mpas_convert completed {pairing['history']} from {named} (sha256 {named_sha}), not "
            f"the --diagnostics file {pairing['given']} (sha256 {pairing['sha256']}); the frame is "
            f"not drawn from fields of another file")
    print(f"DIAGNOSTICS read {len(fields)} field(s) from {pairing['given']}: {', '.join(fields)}", flush=True)
    return record


class RendererLacksProduct(RenderDoorError):
    """The installed renderer has no recipe of this slug (``rw_wrfbatch`` refused it by name before reading input).

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.6 known-issue folds, 8 Dec 2026): the products door adds the 600 hPa
    map to a view whose ground reaches 3,000 m (REGIME_PRODUCTS, render-anywhere item 29), and every global view
    qualifies, but the engine's own renderer through 3.0.13 had no ``600mb_temperature_height_winds`` recipe (3.0.14
    draws it): the catalog step exited on "unknown product" and a plain gfs_v17 global run lost its global maps.  A standard set names such
    a member unavailable, as it names one the history cannot draw; a slug the user asked for by name still refuses.
    """

    def __init__(self, slug: str):
        self.slug = slug
        super().__init__(f"the installed renderer has no {slug!r} product (rw_wrfbatch: unknown product)")


def list_catalog(renderer_exe: Path, wrfout: Path | list[Path], *, scratch: Path,
                 heavy: bool, store: Path | None = None,
                 products: str | None = None, env: dict[str, str] | None = None,
                 import_jobs: int = 1, saved_import: Path | None = None
                 ) -> tuple[dict[str, tuple[str, str, str]], str, list[str]]:
    """The renderer's own product catalog for one converted frame, or for
    a whole series imported into one store (a list of frames): only a
    store that holds several frames can close an accumulation window, so
    only the series listing can prove ``qpf_6h`` and its kin.

    Returns ``(rows, summary, invocation)``; ``rows`` maps slug ->
    (kind, status, detail).  Statuses are proven against the real stored
    import, never guessed.

    With ``store`` and ``products`` the listing imports the frame into the
    store its render will use, exactly as that render imports it, so the
    render finds the import there and does not repeat it.  MEASURED (8-card RTX PRO 6000 host,
    2026-10-10, one 15 km global frame at native spacing): the import is
    about two minutes of the render and drawing ten products 1.3 s, and the
    door imported every frame twice -- once in full into a catalog store,
    once for the render."""

    store = Path(store) if store is not None else Path(scratch) / "catalog-store"
    store.mkdir(parents=True, exist_ok=True)
    command = [
        str(renderer_exe),
        "--store-root", str(store),
        "--out-dir", str(store),
        "--list-products",
    ]
    if saved_import is not None:
        command.extend(("--save-import", str(saved_import)))
    if products is not None:
        command.extend(("--products", products))
    if heavy:
        command.append("--heavy")
    if import_jobs > 1:
        command.extend(("--import-jobs", str(import_jobs)))
    if isinstance(wrfout, (list, tuple)):
        command.extend(str(item) for item in wrfout)
        wrfout = wrfout[0]
    else:
        command.append(str(wrfout))
    result = _run_renderer(command, log_prefix="CATALOG", env=env)
    if result.returncode != 0:
        unknown = re.search(r"unknown product '([^']+)'", (result.stderr or "") + (result.stdout or ""))
        if unknown is not None:
            raise RendererLacksProduct(unknown.group(1))
        tail = [line for line in (result.stderr or "").splitlines()
                if line.strip()]
        raise RenderDoorError(
            f"rw_wrfbatch --list-products exited {result.returncode} on "
            f"{wrfout}: {exit_words(result.returncode, result.stderr) if result.returncode < 0 or tail else 'no stderr'}"
        )
    rows: dict[str, tuple[str, str, str]] = {}
    summary = ""
    for line in (result.stdout or "").splitlines():
        if line.startswith("PRODUCT\t"):
            # Five fields or more, never exactly five. The renderer's row
            # grew a sixth field (a machine reason code) in gpuwm 2.8.0; a
            # parser that demanded exactly five dropped every row of that
            # build and refused every render with "no catalog rows".
            parts = line.split("\t")
            if len(parts) >= 5:
                rows[parts[1]] = (parts[2], parts[3], parts[4])
        elif line.startswith("CATALOG "):
            summary = line[len("CATALOG "):]
    if not rows:
        raise RenderDoorError(
            f"rw_wrfbatch produced no catalog rows for {wrfout}; the import "
            f"failed silently, so product availability cannot be proven and "
            f"the render does not proceed."
        )
    return rows, summary, [str(part) for part in command]


def refuse_uncovered_products(products: str, rows: dict, history: Path,
                              absent: list[str]) -> None:
    """Refuse, by product name, when a requested product cannot be drawn.

    Group keywords (``all``, ``derived``, ...) expand to whatever IS
    renderable, so they never refuse; an explicitly named product that the
    catalog marks non-renderable stops the run before anything is drawn,
    so a partial gallery cannot pass as the requested one."""

    requested = [token.strip() for token in products.split(",")
                 if token.strip()]
    for token in requested:
        if token in _GROUP_KEYWORDS:
            continue
        row = rows.get(token)
        if row is None:
            known = ", ".join(sorted(slug for slug, (_k, status, _d)
                                     in rows.items()
                                     if status == "renderable"))
            raise RenderDoorError(
                f"product '{token}' is not in the renderer catalog for "
                f"{history}; nothing by that name can be drawn. Renderable "
                f"products from this history: {known}."
            )
        kind, status, detail = row
        if status != "renderable":
            hint = (f" (fields absent from the source history: "
                    f"{', '.join(absent)})" if absent else "")
            if kind == "windowed":
                # The absent-field list alone read as the cause of a window
                # refusal (RRFS hrrrv5 qpf_1h, 2026-10-28: "RAINC" named,
                # while one frame per store was the cause); say what a
                # window needs first.
                hint = (" (a window is the difference of stored frames of "
                        "one run: give --history two or more frames with "
                        "distinct leads, every hour for an hourly window"
                        + (f"; fields absent from the source history: "
                           f"{', '.join(absent)}" if absent else "") + ")")
            raise RenderDoorError(
                f"product '{token}' is not renderable from {history}: "
                f"{status} -- {detail}{hint}. The render stops before "
                f"drawing anything so a partial gallery cannot pass as the "
                f"requested one; drop the product from --products or rerun "
                f"the model with the fields it needs."
            )


#: The one store and raw folder a series render uses (:func:`run_render`).
SERIES_TAG = "series"


#: Graticule spacings, degrees, smallest first.
GRATICULE_STEPS = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0)
#: Most lines across a regional window's longer side.
GRATICULE_MAX_LINES = 6
#: Most meridians across a regional window: near a pole the meridians of a small window converge and crowd.
GRATICULE_MAX_MERIDIANS = 2 * GRATICULE_MAX_LINES
GRATICULE_LINE_COLOUR = "#4a525c80"


def _wrap180(value):
    return ((value + 180.0) % 360.0) - 180.0


def _degree_text(value: float, step: float, positive: str, negative: str) -> str:
    number = f"{abs(value):.0f}" if step >= 1.0 else f"{abs(value):g}"
    if abs(value) < 1e-9 or abs(abs(value) - 180.0) < 1e-9:
        return f"{number}°"
    return f"{number}°{positive if value > 0 else negative}"


def _graticule_frame_labels(lat, lon, parallels, meridians, step, lon_step):
    """One label per graticule line, just inside the frame where the line leaves the map.

    THE BREAKAGE THIS PREVENTS (render-anywhere item 27, NW Spitsbergen at 79 N, and the Arctic view that contains
    the pole, hex 0.6.2): longitude labels were put on one grid row 5 per cent above the foot of the map, so near a
    pole, where meridians fan out and leave through the sides, they sat in a row of white boxes across the field, and
    a meridian that never crossed that row went unlabelled. Now each line is followed to the frame: meridians are
    labelled where they leave through the foot (else the top, the left or the right side), parallels where they
    leave through the left side (else the right, the foot or the top), a few pixels inside the frame. A crossing
    within 4 per cent of a corner is passed over for the next side, so two labels do not stack in a corner. The
    same rule holds at any latitude and longitude, across 180 and around a pole."""

    import numpy as np

    ny, nx = lat.shape
    inset_j = min(ny // 2, max(1, ny // 60))
    inset_i = min(nx // 2, max(1, nx // 60))
    # Each side as (lat, lon) along the edge itself and (lat, lon) of the label row/column just inside it.
    sides = {
        "foot": (lat[0, :], lon[0, :], lat[inset_j, :], lon[inset_j, :]),
        "top": (lat[-1, :], lon[-1, :], lat[ny - 1 - inset_j, :], lon[ny - 1 - inset_j, :]),
        "left": (lat[:, 0], lon[:, 0], lat[:, inset_i], lon[:, inset_i]),
        "right": (lat[:, -1], lon[:, -1], lat[:, nx - 1 - inset_i], lon[:, nx - 1 - inset_i]),
    }

    def crossing(values, target, wrap):
        difference = np.asarray(values, dtype=float) - target
        if wrap:
            difference = ((difference + 180.0) % 360.0) - 180.0
        n = difference.size
        margin = max(1, int(round(0.04 * n)))
        for k in range(margin, n - 1 - margin):
            a, b = difference[k], difference[k + 1]
            if a == 0.0 or a * b < 0.0:
                if wrap and abs(a - b) > 90.0:
                    continue  # the jump at the antimeridian of the offset, not a crossing
                return k if abs(a) <= abs(b) else k + 1
        return None

    labels = []
    for value in meridians:
        for side in ("foot", "top", "left", "right"):
            edge_lat, edge_lon, in_lat, _ = sides[side]
            k = crossing(edge_lon, value, True)
            if k is None:
                continue
            labels.append({"lat": float(in_lat[k]), "lon": _wrap180(value),
                           "text": _degree_text(_wrap180(value), lon_step, "E", "W")})
            break
    for value in parallels:
        for side in ("left", "right", "foot", "top"):
            edge_lat, edge_lon, _, in_lon = sides[side]
            k = crossing(edge_lat, value, False)
            if k is None:
                continue
            labels.append({"lat": value, "lon": float(in_lon[k]),
                           "text": _degree_text(value, step, "N", "S")})
            break
    return labels


def graticule_overlays(lat, lon, *, central_meridian: float | None = None) -> dict | None:
    """Latitude/longitude lines and their labels for one converted frame,
    in the renderer's ``--overlays`` schema (degrees).

    THE BREAKAGE THIS PREVENTS (hex storm-following AL10, GFS 2026-10-22
    18Z, f012): a 3 km moving region over open ocean was drawn as
    reflectivity on ocean fill with no line of geography at all, so a
    reader could not tell where the storm was.  The renderer draws
    coastlines and borders, but a window with no land in it had nothing
    else; every hex map now carries a labelled graticule.  ``lat``/``lon``
    are the frame's XLAT/XLONG (2-D, south row first)."""

    import numpy as np

    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    if lat.ndim != 2 or lat.shape != lon.shape or min(lat.shape) < 4:
        return None
    ny, nx = lat.shape
    centre = float(lon[ny // 2, nx // 2])
    offset = _wrap180(lon - centre)
    if not (np.isfinite(lat).all() and np.isfinite(offset).all()):
        return None
    south, north = float(lat.min()), float(lat.max())
    west, east = float(offset.min()), float(offset.max())
    # A window that contains a pole spans every longitude without being a globe (render-anywhere, the Arctic view
    # region:80.0,20.0,4000,3600, 22 Nov 2026): it was taken for a whole globe, so its labels were placed at 45 S and
    # beside a far meridian and the map carried none.
    pole_view = east - west > 300.0 and north - south < 150.0
    whole_globe = east - west > 300.0 and not pole_view
    if whole_globe:
        step = 30.0
    else:
        mid = math.radians(0.5 * (south + north))
        span = (north - south) if pole_view else max(north - south, (east - west) * max(0.2, math.cos(mid)))
        step = next((s for s in GRATICULE_STEPS if span / s <= GRATICULE_MAX_LINES),
                    GRATICULE_STEPS[-1])
    # Meridians take their own step once the parallels' would draw more than GRATICULE_MAX_MERIDIANS of them.
    # THE BREAKAGE THIS PREVENTS (render-anywhere item 27, NW Spitsbergen 260 km window at 79 N, hex 0.6.2): one step
    # for both, chosen from the span with cos(79 N) floored at 0.2, placed a meridian every 0.5 degrees, about 10 km
    # apart, so 22 grey lines fanned across the map, denser than its wind barbs. Mid-latitude windows (California's
    # bay-sierra, 1-degree lines) draw fewer than that cap and keep one step. A view around a pole draws a
    # meridian every 30 degrees, like a globe.
    lon_step = step if whole_globe else 30.0 if pole_view else next(
        (s for s in GRATICULE_STEPS if s >= step and (east - west) / s <= GRATICULE_MAX_MERIDIANS),
        GRATICULE_STEPS[-1])
    edge = 1e-3
    west, east = west + edge, east - edge
    parallels = [k * step for k in range(math.ceil(south / step), math.floor(north / step) + 1)
                 if south < k * step < north and abs(k * step) < 90.0]
    if pole_view:
        meridians = [k * lon_step for k in range(-int(180 // lon_step), int(180 // lon_step))]
        west, east = -180.0, 180.0
    else:
        meridians = [k * lon_step for k in range(math.ceil((centre + west) / lon_step),
                                                 math.floor((centre + east) / lon_step) + 1)
                     if west < k * lon_step - centre < east]
    densify = 2.0 if whole_globe else min(step / 10.0, 1.0) if pole_view else step / 10.0
    lines, labels = [], []
    for value in parallels:
        count = max(2, int(math.ceil((east - west) / densify)) + 1)
        points = [(value, _wrap180(centre + west + (east - west) * i / (count - 1)))
                  for i in range(count)]
        lines.append({"points": points, "color": GRATICULE_LINE_COLOUR, "width": 1})
    for value in meridians:
        top = 90.0 if pole_view and north > 0 else north
        bottom = -90.0 if pole_view and north <= 0 else south
        count = max(2, int(math.ceil((top - bottom) / densify)) + 1)
        points = [(bottom + (top - bottom) * i / (count - 1), _wrap180(value))
                  for i in range(count)]
        lines.append({"points": points, "color": GRATICULE_LINE_COLOUR, "width": 1})
    if whole_globe:
        # Labels between the first two meridians and two parallels; the map's own centre when the globe is drawn
        # about the run's fine region (globe_central_meridian).
        label_lon = _wrap180((centre if central_meridian is None else central_meridian) - 165.0)
        label_lat = -45.0
        for value in parallels:
            labels.append({"lat": value, "lon": label_lon,
                           "text": _degree_text(value, step, "N", "S")})
        for value in meridians:
            labels.append({"lat": label_lat, "lon": _wrap180(value),
                           "text": _degree_text(_wrap180(value), lon_step, "E", "W")})
    else:
        labels = _graticule_frame_labels(lat, lon, parallels, meridians, step, lon_step)
    if not lines:
        return None
    out = {"lines": lines, "labels": labels, "step_deg": step}
    if lon_step != step:
        out["meridian_step_deg"] = lon_step
    return out


def merge_overlays(graticule: Path | None, extra: Path, scratch: Path) -> Path:
    """The caller's ``--overlays`` (points, lines, labels: report rings, city names) drawn with the graticule.

    THE BREAKAGE THIS PREVENTS: a hail map for a partner names the towns and rings the reports it is judged
    against; the door put only its own graticule on them, so those maps went around it (the CF route, no state product
    path).  The caller's file is the renderer's own ``--overlays`` schema; its entries are drawn over the graticule.
    """
    # rings (radii in km about a point) are the renderer's own entry too: a tropical cyclone's wind radii
    # (woof.hex.tc_products, render-anywhere item 25).
    # areas shade the map outside a limited-area forecast (woof.hex.forecast_area).
    merged = {"lines": [], "labels": [], "points": [], "rings": [], "areas": []}
    for path in (graticule, extra):
        if path is None:
            continue
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise RenderDoorError(f"--overlays {path}: a JSON object with lines, labels, points, rings and areas")
        for key, value in doc.items():
            if key not in merged or not isinstance(value, list):
                raise RenderDoorError(f"--overlays {path}: unknown entry {key!r} (lines, labels, points, rings and "
                                      "areas only)")
            merged[key].extend(value)
    out = Path(scratch) / "overlays.json"
    out.write_text(json.dumps({k: v for k, v in merged.items() if v}) + "\n", encoding="utf-8")
    print(f"OVERLAYS {extra}: {sum(len(v) for v in merged.values())} entries with the graticule", flush=True)
    return out


def write_graticule_overlays(frame: Path, scratch: Path, *,
                             central_meridian: float | None = None) -> tuple[Path | None, dict | None]:
    """Write :func:`graticule_overlays` for ``frame`` (a converted
    wrfout-shaped file) into ``scratch``; ``(None, None)`` when the frame
    carries no usable XLAT/XLONG."""

    import netCDF4

    from .netcdf_lock import NETCDF

    try:
        with NETCDF, netCDF4.Dataset(str(frame)) as dataset:
            if "XLAT" not in dataset.variables or "XLONG" not in dataset.variables:
                return None, None
            lat = dataset.variables["XLAT"][:]
            lon = dataset.variables["XLONG"][:]
    except OSError as error:
        # The renderer reads the same file and names its own failure.
        print(f"GRATICULE unreadable frame {frame}: {error}", flush=True)
        return None, None
    while getattr(lat, "ndim", 0) > 2:
        lat, lon = lat[0], lon[0]
    overlays = graticule_overlays(lat, lon, central_meridian=central_meridian)
    if overlays is None:
        return None, None
    step = overlays.pop("step_deg")
    meridian_step = overlays.pop("meridian_step_deg", None)
    path = Path(scratch) / "graticule-overlays.json"
    path.write_text(json.dumps(overlays) + "\n", encoding="utf-8")
    summary = {"step_deg": step, "lines": len(overlays["lines"]), "labels": len(overlays["labels"])}
    if meridian_step is not None:
        summary["meridian_step_deg"] = meridian_step
    return path, summary


#: The renderer's word for a time-invariant product it draws only at the first frame of one call.
STATIC_SKIP = "static field: does not vary with forecast time"


def static_each_frame(rendered: list, skipped: list, failed: list, series_outputs: list, frames_meta: list, args,
                      invocations: list, render_at, placed) -> tuple[list, list, list]:
    """A series call's skipped static maps (STATIC_SKIP), drawn at their own frames: ``render_at(index, slugs)`` is one
    renderer call for those products at that frame of the same series store (``--frames <index>``, which the renderer
    draws as the call's first frame) and returns render_frame's four lists; ``placed(index, slug)`` says the tree already
    holds that map (a live draw's), which is then left as it is. Returns the series call's lists with the new pictures
    added and their skips removed.

    THE BREAKAGE THIS PREVENTS (resume check, 10 Dec 2026): the end pass draws a view's frames in
    one call, so terrain_height was drawn only at that call's first frame, and the hours the live draws had not reached
    (a resumed run's restored hours) had no terrain map: 47 of 97 hours, against 97 on an unbroken run."""

    if str(getattr(args, "frames", "all")) != "all" or len(series_outputs) < 2:
        return rendered, skipped, failed
    names = sorted(((str(path), index) for index, path in enumerate(series_outputs)), key=lambda item: -len(item[0]))
    output_leads = getattr(args, "output_leads", None)
    wanted: dict[int, list[str]] = {}
    kept: list = []
    for item in skipped:
        reason = str(item.get("reason", ""))
        index = next((i for name, i in names if name in reason), None) if STATIC_SKIP in reason else None
        if (index is None or (output_leads is not None and frames_meta[index].get("lead_seconds") not in output_leads)
                or placed(index, item["product"])):
            kept.append(item)
            continue
        wanted.setdefault(index, []).append(item["product"])
    if not wanted:
        return rendered, skipped, failed
    rendered, failed = list(rendered), list(failed)
    for index, slugs in sorted(wanted.items()):
        r, sk, f, invocation = render_at(index, slugs)
        invocations.append(invocation)
        rendered.extend(r)
        kept.extend(sk)
        failed.extend(f)
    print(f"STATIC {','.join(sorted({s for v in wanted.values() for s in v}))} drawn at {len(wanted)} more frame(s) "
          f"of the series, one call each", flush=True)
    return rendered, kept, failed


def render_frame(renderer_exe: Path, wrfout: Path | list[Path], *, scratch: Path,
                 index: int, products: str, frames: str, width: int,
                 height: int, heavy: bool,
                 env: dict[str, str] | None = None,
                 tag: str | None = None,
                 import_jobs: int = 1,
                 source_label: str | None = None,
                 overlays: Path | None = None, saved_import: Path | None = None,
                 wind_arrows: list[str] | tuple[str, ...] = ()
                 ) -> tuple[list[tuple[str, Path]], list[dict[str, str]],
                            list[str], list[str]]:
    """One renderer invocation over one store: a per-frame store (campaign
    convention), or with ``tag`` and a list of frames the series store.

    Returns ``(rendered, skipped, failed, invocation)`` where ``rendered``
    is ``[(slug, png_path), ...]``.  Only FAILED is a failure; an honest
    SKIPPED is relayed, never hidden."""

    tag = tag or f"{index:03d}"
    store = Path(scratch) / f"store-{tag}"
    raw_out = Path(scratch) / f"raw-{tag}"
    store.mkdir(parents=True, exist_ok=True)
    raw_out.mkdir(parents=True, exist_ok=True)
    command = [
        str(renderer_exe),
        "--store-root", str(store),
        "--out-dir", str(raw_out),
        "--products", products,
        "--frames", frames,
        "--width", str(width),
        "--height", str(height),
    ]
    if saved_import is not None:
        command.extend(("--from-import", str(saved_import)))
    if heavy:
        command.append("--heavy")
    if import_jobs > 1:
        command.extend(("--import-jobs", str(import_jobs)))
    if source_label is not None:
        command.extend(("--source-label", source_label))
    command.extend(wind_arrows)
    if overlays is not None:
        command.extend(("--overlays", str(overlays)))
    if isinstance(wrfout, (list, tuple)):
        command.extend(str(item) for item in wrfout)
    else:
        command.append(str(wrfout))
    result = _run_renderer(command, log_prefix="RENDER", env=env)
    rendered: list[tuple[str, Path]] = []
    skipped: list[dict[str, str]] = []
    failed: list[str] = []
    for line in (result.stdout or "").splitlines():
        if line.startswith("RENDERED "):
            slug, _, path = line[len("RENDERED "):].partition(" ")
            if path:
                rendered.append((slug, Path(path)))
        elif line.startswith("SKIPPED "):
            slug, _, reason = line[len("SKIPPED "):].partition(" ")
            skipped.append({"product": slug,
                            "reason": reason or "no reason given"})
    for line in (result.stderr or "").splitlines():
        if line.startswith("FAILED "):
            failed.append(line[len("FAILED "):])
    if result.returncode < 0 or (result.returncode != 0 and not failed
                                 and not nothing_was_due(rendered, skipped, products, result.stderr)):
        failed.append(exit_words(result.returncode, result.stderr))
    return rendered, skipped, failed, [str(part) for part in command]


def engine_lead_seconds(filename: str) -> int | None:
    """The lead one engine PNG is valid at, from its own name: the
    ``_lead_HHHhMMmSSs`` suffix a sub-hourly frame carries, else the
    ``fNNN`` segment.  ``None`` when the name is not the engine's."""

    stem = Path(filename).stem
    tail = _LEAD_SUFFIX.search(stem)
    if tail is not None:
        return int(tail["h"]) * 3600 + int(tail["m"]) * 60 + int(tail["s"])
    head = _ENGINE_HEAD.match(stem)
    if head is not None:
        return int(head["fhr"]) * 3600
    return None


def series_leads(frames_meta: list[dict]) -> list[int] | None:
    """Each frame's lead in seconds when a series can share one store:
    every frame reports a lead and no two frames share one.  ``None``
    otherwise, and the render falls back to a store per frame -- a picture
    is attributed to its frame by its lead, so two frames at one lead (or a
    converter that reported none) cannot be told apart in a shared store."""

    leads: list[int] = []
    for meta in frames_meta:
        try:
            lead = int(meta.get("lead_seconds"))
        except (TypeError, ValueError):
            return None
        if lead < 0 or lead in leads:
            return None
        leads.append(lead)
    return leads if len(leads) > 1 else None


def engine_accepts(exe: Path, flag: str) -> bool:
    """Whether an engine binary's own usage text names ``flag``.

    The frame-parallel flags (``rw_mpas_convert --jobs``, ``rw_wrfbatch
    --import-jobs``) arrived with the product door; an engine built before
    them refuses an unknown flag, so the door asks the binary instead of
    assuming, and runs one frame at a time on a build that does not say
    yes."""

    try:
        result = subprocess.run([str(exe), "--help"], capture_output=True,
                                text=True, errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return flag in (result.stdout or "") + (result.stderr or "")


#: Wind arrows a map can draw at its barb points in place of barbs, by the renderer's own flag: straight, or bent along
#: the flow through each point. Off unless asked for.
WIND_ARROW_STYLES = ("quivers", "curved-quivers")


def arrow_key_knots(text: str) -> float:
    """``--quiver-reference``: the key arrow's speed, a positive number of knots."""
    try:
        speed = float(text)
    except ValueError:
        speed = 0.0
    if not 0.0 < speed < float("inf"):
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive speed in knots")
    return speed


#: The renderer's own word for the unit system (rustwx-products ``plot_design::UnitSystem``).
UNITS_ENV = "RUSTWX_UNITS"
UNIT_SYSTEMS = ("auto", "us", "metric")


def add_units_argument(parser) -> None:
    parser.add_argument("--units", default=None, choices=UNIT_SYSTEMS,
                        help="the units of every map, sounding and meteogram: us (F, inches), metric (C, mm), or auto "
                             "(default): US units inside the United States and metric elsewhere, by the place the run "
                             f"was made for, one system a view. Default: {UNITS_ENV}, else auto")


def set_units(args) -> None:
    """``--units`` for every renderer this command starts, the point pictures' included."""

    units = getattr(args, "units", None)
    if units == "auto":
        os.environ.pop(UNITS_ENV, None)
    elif units:
        os.environ[UNITS_ENV] = units


def add_wind_arrow_arguments(parser) -> None:
    """``--quivers``, ``--curved-quivers`` and ``--quiver-reference``, as ``woof render`` has them."""
    style = parser.add_mutually_exclusive_group()
    style.add_argument("--quivers", dest="wind_arrows", action="store_const", const="quivers", default=None,
                       help="draw the wind as straight arrows scaled by speed, with a key, in place of barbs")
    style.add_argument("--curved-quivers", dest="wind_arrows", action="store_const", const="curved-quivers",
                       help="the same arrows bent along the flow through each point")
    parser.add_argument("--quiver-reference", type=arrow_key_knots, default=None, metavar="KT",
                        help="the key arrow's speed in knots; default: one speed a level, the same at every hour")


def wind_arrow_arguments(args, renderer_exe: Path) -> list[str]:
    """The renderer flags for the wind arrows asked for, ``[]`` for barbs; a renderer without them is refused by name."""
    style, reference = getattr(args, "wind_arrows", None), getattr(args, "quiver_reference", None)
    if style is None:
        if reference is not None:
            raise RenderDoorError("--quiver-reference sets the key of --quivers or --curved-quivers; name one of them")
        return []
    if style not in WIND_ARROW_STYLES:
        raise RenderDoorError(f"wind arrows {style!r} are not one of {', '.join(WIND_ARROW_STYLES)}")
    if not engine_accepts(renderer_exe, f"--{style}"):
        raise RenderDoorError(f"{renderer_exe} draws no wind arrows (--{style}); leave the option out for barbs")
    return [f"--{style}"] + ([] if reference is None else ["--quiver-reference", f"{reference:g}"])


def checked_frame_jobs(value) -> int:
    try:
        jobs = int(value)
    except (TypeError, ValueError):
        jobs = 0
    if not 1 <= jobs <= 64:
        raise RenderDoorError(
            f"--frame-jobs {value!r} must be a whole number from 1 to 64: it "
            f"is how many frames are converted and imported at a time")
    return jobs


def run_render(args) -> int:
    """The ``mpas-port render`` handler.  Returns the process exit code."""

    set_units(args)
    view = getattr(args, "view", None) or default_view(str(getattr(args, "window", None) or "global"))
    with step_watch.watching("RENDER"), step_watch.step(f"view {view}"):
        return _run_render(args)[0]


def _run_tiles(args, plan: list[dict], *, view: str, scratch: Path, histories: list[Path] | None,
               frame_jobs: int, why: str) -> dict:
    """Draw every cut of ``plan`` (see :func:`plan_tiles`), side by side, each its own pass."""

    import argparse

    workers, per_tile = tile_workers(len(plan), histories, frame_jobs)
    total_threads = int(getattr(args, "cpu_threads", 0) or os.environ.get("RAYON_NUM_THREADS", "0")
                        or len(os.sched_getaffinity(0)))
    per_threads = max(1, (total_threads - max(1, total_threads // 3)) // workers)
    print(f"TILES {len(plan)} cuts ({why}); {workers} at a time, {per_tile} frame(s) each", flush=True)
    started = time.monotonic()

    def one(cut: dict) -> dict:
        tile_args = argparse.Namespace(**vars(args))
        tile_args.frame_jobs = per_tile
        tile_args.cpu_threads = per_threads
        tile_args.scratch = str(Path(scratch) / f"tile-{cut['name']}")
        tile_args.keep_scratch = bool(getattr(args, "keep_scratch", False))
        if histories is not None:
            tile_args.history = [str(item) for item in histories]
        # The full pass already paired and checked the diagnostics file; the cut converts the paired
        # history, whose diag file the converter finds beside it.
        tile_args.diagnostics = None
        cut_started = time.monotonic()
        record = {"name": cut["name"], "window": cut["window"], "i": cut["i"], "j": cut["j"]}
        try:
            rc, manifest = _run_render(tile_args, tile={**cut, "view": view})
        except HostBudgetDeferral:
            raise   # a live draw's cut deferred beside the forecast: the view is the products pass's to draw
        except (MpasPortError, OSError, ValueError) as error:
            print(f"TILE {cut['name']} refused: {error}", flush=True)
            record.update(rc=2, refusal=str(error), counts={"rendered": 0, "skipped": 0, "failed": 1})
        else:
            record.update(rc=rc, counts=manifest.get("counts"),
                          window_description=(manifest.get("convert") or {}).get("window_description"),
                          products_drawn=manifest.get("products_drawn"),
                          products_unavailable=manifest.get("products_unavailable"),
                          frames=manifest.get("frames"), invocations=manifest.get("invocations"))
        record["elapsed_seconds"] = round(time.monotonic() - cut_started, 3)
        return record

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tile", **step_watch.pool_words()) as pool:
        cuts = list(pool.map(one, plan))
    return {"why": why, "workers": workers, "frame_jobs_each": per_tile, "cuts": cuts,
            "elapsed_seconds": round(time.monotonic() - started, 3)}


def _run_render(args, tile: dict | None = None) -> tuple[int, dict]:
    # The context joins cuts on errors too, before the caller can remove scratch.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="whole-and-cuts", **step_watch.pool_words()) as overlap:
        return _run_render_inner(args, tile, overlap)


def _run_render_inner(args, tile, overlap) -> tuple[int, dict]:
    """One render pass: ``(exit code, manifest)``.

    ``tile`` (internal) is one cut of a tiled render, ``{name, window, view, ...}``: the pass
    converts the cut's own window, files its pictures under the tile folder, and leaves the
    manifest file, the column store and the further cuts to the full pass that called it."""

    started = time.monotonic()
    if getattr(args, "products", None):
        args.products = current_products(args.products)
    out_root = Path(args.out)
    scratch = Path(args.scratch) if args.scratch else default_scratch(out_root)
    refuse_scratch_inside_out(scratch, out_root)

    # Argument coherence FIRST, before any binary is looked for: an
    # incoherent command is incoherent whether or not an engine is
    # installed, and making the user install one to be told so wastes
    # their time and hides the real complaint behind a second one.
    compose = getattr(args, "compose", None)
    compose_base_only = bool(getattr(args, "compose_base_only", False))
    if compose is not None:
        if args.history or args.mesh:
            raise RenderDoorError(
                "--compose owns the mesh and history list; passing --mesh "
                "or --history as well would leave two source lists that "
                "can disagree about which run is the base. Put every run "
                "in the compose file."
            )
    else:
        if compose_base_only:
            raise RenderDoorError(
                "--compose-base-only describes what to leave OUT of a "
                "composite, and there is no composite without --compose. "
                "A single-source render is already the base alone."
            )
        if args.window == "composite":
            raise RenderDoorError(
                "--window composite is sized to the fine regions named in "
                "--compose, and no source list was given, so there is no "
                "fine region to frame. Use --window mesh for one run's own "
                "refined core, or add --compose."
            )
        if not args.mesh or not args.history:
            raise RenderDoorError(
                "--history and --mesh are required unless --compose names "
                "them instead."
            )

    remap = resolve_remap(getattr(args, "remap", REMAP_AUTO), compose is not None)
    frame_jobs = checked_frame_jobs(getattr(args, "frame_jobs", 1) or 1)
    tiles_mode = str(getattr(args, "tiles", None) or "none")
    if tiles_mode not in TILE_MODES:
        raise RenderDoorError(f"--tiles {tiles_mode!r} is not one of {', '.join(TILE_MODES)}")
    if compose is not None and tiles_mode == "regional":
        raise RenderDoorError(
            "--tiles regional cuts tiles out of one run's converted window, and a --compose frame "
            "takes its window from the source list, which the converter frames itself, so there is "
            "no window grid the cuts could be placed on; draw the composite with --tiles none")

    convert_exe = resolve_convert_exe(args.convert_exe)
    renderer_exe = resolve_renderer_exe(args.renderer_exe)
    source_label = getattr(args, "source_label", None)
    # These are hex forecast fields. The renderer's generic local-file
    # default names the WOOF engine version, not this forecast's source.
    # Default the credit only where the renderer takes --source-label: a
    # renderer that predates it keeps its own credit instead of refusing
    # every default render. A label the caller names still refuses there.
    if source_label is None and engine_accepts(renderer_exe, "--source-label"):
        source_label = default_source_label()
    if source_label is not None:
        if not source_label or len(source_label) > 160 or any(
                ord(c) < 32 or ord(c) > 126 for c in source_label):
            raise RenderDoorError("--source-label needs 1-160 printable ASCII characters")
        if not engine_accepts(renderer_exe, "--source-label"):
            raise RenderDoorError(f"{renderer_exe} does not support --source-label")
    when_shown = tuple(getattr(args, "when_shown", None) or ())
    wind_arrows = wind_arrow_arguments(args, renderer_exe) + when_shown_arguments(renderer_exe, when_shown)
    grid_label_asked = getattr(args, "grid_label", None)
    if grid_label_asked and compose is not None:
        raise RenderDoorError(
            "--grid-label names one run's picture, and a --compose frame switches between "
            "several meshes point by point, so the converter writes it no grid label; draw "
            "the composite without --grid-label")
    convert_grid_label = drawn_grid_label(convert_exe, grid_label_asked)
    convert_jobs = import_jobs = 1
    if frame_jobs > 1:
        if engine_accepts(convert_exe, "--jobs"):
            convert_jobs = frame_jobs
        else:
            print(f"FRAME-JOBS {convert_exe} predates --jobs; it converts one "
                  f"frame at a time", flush=True)
        if engine_accepts(renderer_exe, "--import-jobs"):
            import_jobs = frame_jobs
        else:
            # rw_wrfbatch takes no --import-jobs: since gpuwm 18506efc96 (2.9.4; this package needs 2.9.10) it
            # imports a series' frames on lanes it sizes itself from the host's threads and memory. THE BREAKAGE
            # THIS PREVENTS (an Arizona zoom globe, 8 x RTX PRO 6000, woof hex 0.4.10, 2026-10-30): the door
            # printed "predates --import-jobs; it imports one frame at a time" on every view, which named a stale
            # renderer as the cause of a slow products tail when the renderer was current and parallel.
            print(f"FRAME-JOBS {renderer_exe} takes no --import-jobs; it sets its own import lanes from the "
                  f"host's threads and memory", flush=True)
    # Before the converter runs: a render with no map geometry is refused
    # here, by name, not discovered after minutes of resampling.
    basemap_dir = resolve_basemap_dir(
        renderer_exe, getattr(args, "basemap_dir", None))
    renderer_env = renderer_environment(basemap_dir)
    cpu_threads = int(getattr(args, "cpu_threads", 0) or os.environ.get("RAYON_NUM_THREADS", "0")
                      or len(os.sched_getaffinity(0)))
    renderer_env["RAYON_NUM_THREADS"] = str(cpu_threads)
    renderer_env["GPUWM_HISTORY_COMPRESSION_THREADS"] = str(cpu_threads)
    # The import writes the parcel planes it computes (sbcape, sbcin, mlcape, mucape) beside each converted frame, and
    # the column store written from the same frame takes them instead of lifting every column's parcels again (rw-wrfbatch
    # write_parcel_sidecar, rw-soundings parcel_sidecar; a renderer or writer without them ignores the switch).
    renderer_env.setdefault("RW_PARCEL_SIDECAR", "1")
    print(f"BASEMAP {basemap_dir}", flush=True)
    if compose is not None:
        compose = _require_file(
            Path(compose), "--compose",
            "Give a JSON file with a 'base' entry and an 'overlays' list, "
            "each carrying 'label', 'mesh' and 'history'.")
        mesh, histories = None, None
    else:
        mesh = _require_file(
            Path(args.mesh), "--mesh",
            "The converter cannot place Voronoi cells on the render grid "
            "without the mesh's cell coordinates; point --mesh at the run's "
            "grid/static netCDF (the file the run was initialized on).")
        histories = [
            _require_file(
                Path(item), "--history",
                "Give the run's history.*.nc output files; diag files do "
                "not carry the 3-D state the converter reads.")
            for item in args.history
        ]
        if not getattr(args, "simulation_start", None):
            # The frames' leads and the pictures' init time come from the run start the histories carry.
            args.simulation_start = door_run_start(histories, None)
            if args.simulation_start and tile is None:
                print(f"START run start {args.simulation_start} read from the histories (config_start_time); "
                      "--simulation-start names another", flush=True)
    init = None
    if getattr(args, "init", None):
        if compose is not None:
            raise RenderDoorError(
                "--init belongs to a single-source render; a compose file "
                "names each run's own files.")
        init = _require_file(
            Path(args.init), "--init",
            "Point --init at the init netCDF the run started from; the "
            "converter reads zgrid from it and from nothing else.")

    diagnostics = None
    if getattr(args, "diagnostics", None):
        diagnostics = _require_file(Path(args.diagnostics), "--diagnostics",
                                    "Give the native diagnostics file at this history valid time.")

    label = getattr(args, "label", None) or default_label(mesh)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", label):
        raise RenderDoorError(
            f"--label {label!r} must be letters, digits, '.', '_' or '-' so it "
            "can lead a filename on every platform the tree is copied to")
    window = str(getattr(args, "window", "mesh") or "mesh")
    convert_window = tile["window"] if tile else converter_window(window)
    if tile is None and compose is None and window == "mesh":
        # A mesh with separate fine regions: 'mesh' frames the largest, not one box over all of them and the sea
        # between (woof.hex.fine_regions; render-anywhere item 4).
        from .fine_regions import mesh_window

        convert_window, regions_why = mesh_window(mesh)
        if regions_why:
            print(f"WINDOW mesh -> {convert_window}: {regions_why}", flush=True)
    view = checked_view(tile["view"] if tile else (getattr(args, "view", None) or default_view(window)))
    # The plot names the model from --model-label alone: --label is the
    # filenames' leading token (hex_x1.2621442), not a model name.
    model_label = getattr(args, "model_label", None) or DEFAULT_MODEL_LABEL

    try:
        width_text, height_text = str(args.size).lower().split("x", 1)
        width, height = int(width_text), int(height_text)
    except ValueError:
        raise RenderDoorError(
            f"--size must be WIDTHxHEIGHT (e.g. 1200x900), got {args.size!r}"
        ) from None
    if compose is not None or tile is not None:
        beside = None
    else:
        beside = terrain_mesh(mesh, init)
    if beside is not None:
        print(f"TERRAIN {beside}: --mesh {mesh.name} carries no terrain (ter), so the converter reads the grid and "
              "the terrain from the static beside it", flush=True)
        mesh = beside
        # The tiled cuts convert from the same file, and file their pictures under the grid's label.
        args.mesh, args.label = str(beside), label
    if tile is None and window == "global" and compose is None:
        # The whole sphere at no more grid columns than its picture has pixels (global_picture_window).
        picture = global_picture_window(mesh, width)
        if picture is not None:
            convert_window = picture[0]
            print(f"GLOBAL picture grid {convert_window}: {picture[1]}", flush=True)
    globe_meridian = (globe_central_meridian(mesh)
                      if tile is None and compose is None and window.startswith("global") else None)
    if globe_meridian is not None:
        renderer_env = {**renderer_env, GLOBE_CENTRAL_MERIDIAN_ENV: f"{globe_meridian[0]:.2f}"}
        print(f"GLOBAL centred on {globe_meridian[0]:.2f}: {globe_meridian[1]}", flush=True)
    place = units_place(mesh) if UNITS_PLACE_ENV not in os.environ else None
    if place is not None:
        renderer_env = {**renderer_env, UNITS_PLACE_ENV: place}
    renderer_env = {**renderer_env, **scale_environment(out_root, getattr(args, "simulation_start", None),
                                                        env=renderer_env)}

    scratch.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)
    invocations: list[list[str]] = []
    # The start data's credit after this map's own source line, fitted to this canvas (SOURCE_CREDIT_ENV).
    credit = for_maps(init, histories or ())
    credit_theme = source_credit_theme(scratch, source_label, width, height, credit)
    if credit_theme is not None:
        renderer_env = {**renderer_env, "RUSTWX_THEME": credit_theme}

    # The cache key includes each sub-area window, so final maps reuse its live frames.
    frame_cache = getattr(args, "frame_cache", None)
    history_sources = getattr(args, 'history_sources', None)
    convert = convert_moving_frames if history_sources else convert_frames_cached
    moving_options = {'sources': history_sources, 'joins': getattr(args, 'history_joins', None)
                      } if history_sources else {}
    report, convert_invocation = convert(
        Path(frame_cache) / view if frame_cache else None,
        convert_exe, histories=histories, mesh=mesh, scratch=scratch,
        window=convert_window, field_set=args.field_set,
        simulation_start=args.simulation_start, nc_format=args.nc_format,
        compose=compose, compose_base_only=compose_base_only, init=init, diagnostics=diagnostics,
        model_label=model_label, remap=remap, jobs=convert_jobs,
        explicit_jobs=tile is not None and engine_accepts(convert_exe, "--jobs"),
        grid_label=convert_grid_label, env=renderer_env, **moving_options)
    grid_label = report.get("grid_label")
    # The delivered file names keep the MESH's token (hex128-8km) whatever the
    # headline says: the WOOF worker and every tree already delivered file
    # pictures by it.  A converter given --grid-label reports the mesh's own
    # label as mesh_grid_label; without it the two are the same label.
    file_grid_label = report["mesh_grid_label"] if "mesh_grid_label" in report else grid_label
    invocations.extend(convert_invocation if history_sources else [convert_invocation])
    # Regional tiles: decided on the window the converter actually laid down (a derived window's
    # size is known only now), so a render files whole or tiled from its first picture on.
    tile_plan: list[dict] = []
    tile_why = ""
    if tile is None:
        tile_plan, tile_why = plan_tiles(report.get("window_spec"),
                                         "none" if compose is not None else tiles_mode, width, height)
        if tiles_mode != "none":
            print(f"TILES {','.join(cut['name'] for cut in tile_plan) or 'none'} ({tile_why})", flush=True)
    tile_folder = tile["name"] if tile else (TILE_FULL if tile_plan else None)
    file_view = view if tile is None else f"{view}-{tile['name']}"

    tile_future = None
    if tile_plan:
        # Conversion of the whole window used the full budget. Its import
        # now shares that budget with the independent cuts, rather than
        # leaving every cut waiting for the whole window's last picture.
        renderer_env["RAYON_NUM_THREADS"] = str(max(1, cpu_threads // 3))
        renderer_env["GPUWM_HISTORY_COMPRESSION_THREADS"] = str(max(1, cpu_threads // 3))
        tile_future = overlap.submit(_run_tiles, args, tile_plan, view=view, scratch=scratch,
            histories=([Path((report.get("diagnostics") or {}).get("history"))]
                       if report.get("diagnostics") else histories if compose is None else None),
            frame_jobs=frame_jobs, why=tile_why)

    if frame_cache and getattr(args, "incremental_import", False):
        shared = (Path(frame_cache) / view / "import-store").resolve()
        shared.mkdir(parents=True, exist_ok=True)
        for tag in ("000", SERIES_TAG):
            link = scratch / f"store-{tag}"
            if not link.exists():
                link.symlink_to(shared, target_is_directory=True)
        renderer_env["RUSTWX_INCREMENTAL_IMPORT"] = "1"

    frames_meta = report.get("frames", [])
    if compose is not None:
        # A composite converts only the hours EVERY source carries, so its
        # frame count is an intersection and cannot be checked against one
        # history list.  What still has to hold is that it produced
        # something: an empty series would otherwise reach the renderer as
        # a clean run that delivered no images.
        if not frames_meta:
            raise RenderDoorError(
                f"rw_mpas_convert composed no frames from {compose}; no "
                f"valid time is carried by every source in the list, so "
                f"there is nothing to render."
            )
        histories = [Path(meta["output"]) for meta in frames_meta]
    elif len(frames_meta) != len(histories):
        raise RenderDoorError(
            f"rw_mpas_convert reported {len(frames_meta)} frames for "
            f"{len(histories)} history files; the receipt does not cover "
            f"the request, so the render does not proceed."
        )

    # The any-point column store (column_store.py) is written from the converted frames once the view's catalog
    # import has ended (its parcel planes are then beside each frame, RW_PARCEL_SIDECAR), beside the render, not after
    # it. THE COST THIS REMOVES (woof hex 0.7.6, 96 -> 3 km zoom globe, 9 Dec 2026): the 953 x 1360 context
    # view's store took 30-58 s after its last picture, at the end of every hour's draw and of the run's last, and
    # lifted the same parcels its import had lifted.
    def write_column_store() -> tuple[dict, list]:
        from .column_store import column_frames, write as write_columns
        written: list = []
        # The converted frames this pass rendered, wherever they are (its scratch, or the run's frame cache). A
        # column needs the ground and the heights, so a frame without them (no --init: the converter takes the
        # base geopotential from the init's zgrid alone) is not offered; with none left the store is not attempted
        # and nothing is said, and the receipt names what would make one.
        columned = column_frames(frames_meta)
        column_grid = (global_column_window(mesh, convert_window)
                       if columned and tile is None and whole_sphere_window(window) else None)
        if column_grid is not None:
            from .column_store import chosen, stored
            if all(stored(Path(meta["output"]), out_root / view / "columns") is not None
                   for meta in columned if Path(meta["output"]) in chosen([Path(m["output"]) for m in columned])):
                # Every hour's store of the globe is written already (the live draws wrote them): the far-field grid
                # is not converted again only to be kept. THE COST THIS REMOVES (woof hex 0.7.6 zoom globe, 9 Dec
                # 2026): the products pass converted all 7 hours on the 0.88 degree grid, 6 s and 32 CPU s at the
                # run's end, and kept every file.
                column_grid = None
        if column_grid is not None:
            # The whole globe's store on the far field's own spacing (global_column_window, render-anywhere item 17).
            print(f"COLUMNS global grid {column_grid[0]}: {column_grid[1]}", flush=True)
            try:
                coarse, coarse_invocation = convert_frames(
                    convert_exe, histories=histories, mesh=mesh, scratch=Path(scratch) / "columns-grid",
                    window=column_grid[0], field_set="full", simulation_start=args.simulation_start,
                    nc_format=args.nc_format, init=init, model_label=model_label, remap=remap,
                    jobs=convert_jobs, env=renderer_env)
                written.append(coarse_invocation)
                columned = column_frames(coarse.get("frames", [])) or columned
            except HostBudgetDeferral:
                raise   # deferred beside the forecast: the products pass writes this store as it always would
            except (MpasPortError, OSError, ValueError) as error:
                column_grid = (column_grid[0], f"not converted ({error}); the picture grid's store instead")
                print(f"COLUMNS global grid {column_grid[1]}", flush=True)
        if columned:
            receipt = write_columns(sorted({Path(meta["output"]) for meta in columned}, key=lambda path: path.name),
                                    out_root / view / "columns", field_set=args.field_set)
            if column_grid is not None:
                receipt["grid"] = {"window": column_grid[0], "why": column_grid[1]}
        else:
            receipt = {"files": 0, "skipped": "the frames carry no column heights (HGT, PHB): the "
                                              "column store is written when --init is given"}
        return receipt, written

    column_future = None

    # Coverage gate: one real catalog per distinct absent-field signature.
    # Frames from one converter run differ only when the histories
    # themselves carry different fields.
    catalogs: dict[tuple[str, ...], dict] = {}
    catalog_summary = ""
    # One store for the whole series (--series): the frames are imported
    # once, side by side, which is the only arrangement in which the
    # renderer can close an accumulation window (qpf_6h is the stored total
    # at f012 minus the one at f006) and which costs one renderer start per
    # view, not two per frame.  THE BREAKAGE THIS PREVENTS, MEASURED
    # (2026-10-12): with a store per frame every windowed product listed as
    # "windowed accumulations need more than one stored whole-hour frame",
    # so a 48 h run could draw precipitation since init and nothing else.
    leads = None
    if getattr(args, "series", False) and compose is None:
        leads = series_leads(frames_meta)
        if leads is None:
            print("SERIES off: the frames do not carry distinct leads (or "
                  "there is one frame); one store per frame, so no windowed "
                  "product", flush=True)
    elif compose is None and not getattr(args, "standard_set", False):
        # A windowed product NAMED in --products turns the series store on
        # by itself when the frames can close a window (two or more frames,
        # distinct leads); the renderer catalog's own kind column says which
        # products are windowed (49 today, qpf_1h among them).
        # THE BREAKAGE THIS PREVENTS (RRFS hrrrv5 conus3km, 2026-10-28):
        # `woof hex render --history <three hours> --products qpf_1h`
        # refused every run with "excluded -- windowed accumulations need
        # more than one stored whole-hour frame (fields absent from the
        # source history: ... RAINC ...)", because without --series each
        # frame had its own store; the absent-field hint read as the cause,
        # the conus3km gallery's 1 h QPF was drawn by hand without a
        # basemap, and the box kit's QPF pass exited 2 on every run.
        named = [token.strip() for token in (args.products or "").split(",")
                 if token.strip() and token.strip() not in _GROUP_KEYWORDS]
        possible = series_leads(frames_meta) if named else None
        if possible is not None:
            first = frames_meta[0]
            signature = tuple(first.get("absent_wrf_fields", []))
            rows, catalog_summary, catalog_invocation = list_catalog(
                renderer_exe, Path(first["output"]), scratch=scratch,
                heavy=args.heavy, store=Path(scratch) / "store-000",
                products=args.products, env=renderer_env)
            catalogs[signature] = rows
            invocations.append(catalog_invocation)
            windowed = [token for token in named
                        if rows.get(token, ("",))[0] == "windowed"]
            if windowed:
                leads = possible
                print(f"SERIES on: {', '.join(windowed)} named; a window is "
                      f"the difference of stored frames, so the "
                      f"{len(frames_meta)} frames share one store", flush=True)
    if (leads is None and len(frames_meta) == 1 and getattr(args, "series", False)
            and (getattr(args, "draw_latest", False) or getattr(args, "preserve_leads", None) is not None)):
        leads = [int(frames_meta[0].get("lead_seconds") or 0)]
    series_outputs = [Path(meta["output"]) for meta in frames_meta]
    saved_import = (Path(scratch) / "series-import.json"
                    if leads is not None and engine_accepts(renderer_exe, "--save-import") else None)
    # Every map carries a labelled latitude/longitude graticule (see
    # graticule_overlays).  One window per render, so the first frame's
    # coordinates hold for the series.
    overlays_path, graticule = None, None
    if frames_meta and engine_accepts(renderer_exe, "--overlays"):
        overlays_path, graticule = write_graticule_overlays(
            Path(frames_meta[0]["output"]), scratch,
            central_meridian=globe_meridian[0] if globe_meridian else None)
    print(f"GRATICULE {graticule if graticule else 'none'}", flush=True)
    if frames_meta and engine_accepts(renderer_exe, "--overlays"):
        from . import forecast_area

        area = forecast_area.overlay(mesh, histories)
        if area is not None:
            area_file = Path(scratch) / "forecast-area.json"
            area_file.write_text(json.dumps({"areas": [area]}) + "\n", encoding="utf-8")
            overlays_path = merge_overlays(overlays_path, area_file, Path(scratch))
            print(f"FORECAST AREA outlined: {sum(len(ring) for ring in area['rings'])} points, the map outside it "
                  "shaded", flush=True)
    if getattr(args, "overlays", None):
        overlays_path = merge_overlays(overlays_path, Path(args.overlays), Path(scratch))
    not_offered: dict[str, str] = {}

    def offered_catalog(*a, **k):
        # A standard set drops a member the installed renderer does not know and asks again (RendererLacksProduct).
        while True:
            try:
                return list_catalog(*a, **{**k, "products": args.products})
            except RendererLacksProduct as lack:
                asked = [t.strip() for t in (args.products or "").split(",") if t.strip()]
                if not getattr(args, "standard_set", False) or lack.slug not in asked or len(asked) < 2:
                    raise
                not_offered[lack.slug] = "not in this renderer's product list (the installed woof draws no such map)"
                args.products = ",".join(t for t in asked if t != lack.slug)

    if leads is not None:
        rows, catalog_summary, catalog_invocation = offered_catalog(
            renderer_exe, series_outputs, scratch=scratch, heavy=args.heavy,
            store=Path(scratch) / f"store-{SERIES_TAG}",
            products=args.products, env=renderer_env, import_jobs=import_jobs, saved_import=saved_import)
        catalogs[(SERIES_TAG,)] = rows
        invocations.append(catalog_invocation)
        if not getattr(args, "standard_set", False):
            absent = sorted({name for meta in frames_meta
                             for name in meta.get("absent_wrf_fields", [])})
            refuse_uncovered_products(args.products, rows, histories[0], absent)
    # A frame's catalog call saves its import (--save-import) and that frame's render draws from it (--from-import).
    # THE COST THIS REMOVES (woof hex 0.7.6, 96 -> 3 km zoom globe, 9 Dec 2026): the catalog imports the
    # frame scoped to its product list, the render asks for that list less the products the catalog found unavailable
    # (snowfall_window, the 2-5 km UH maps, 10m_wind_run_max), so its scope did not match the stored import and every
    # render imported its frame a second time: 172-258 CPU s of a 1.3-1.6 M-point view's 175-275, about 2,200 CPU s
    # of the run's live draws on 8 cores. Drawn from the saved import the render takes 10-17 CPU s, and every picture
    # is the same bytes (core, context and global views of the zoom's f003, test host).
    frame_imports: dict[int, Path | None] = {}
    saves_import = engine_accepts(renderer_exe, "--save-import")
    for index, (meta, history) in enumerate(zip(frames_meta, histories)):
        if leads is not None:
            break
        signature = tuple(meta.get("absent_wrf_fields", []))
        if signature not in catalogs:
            frame_imports[index] = Path(scratch) / f"frame-import-{index:03d}.json" if saves_import else None
            rows, catalog_summary, catalog_invocation = offered_catalog(
                renderer_exe, Path(meta["output"]), scratch=scratch,
                heavy=args.heavy, store=Path(scratch) / f"store-{index:03d}",
                products=args.products, env=renderer_env, saved_import=frame_imports[index])
            catalogs[signature] = rows
            invocations.append(catalog_invocation)
        if not getattr(args, "standard_set", False):
            refuse_uncovered_products(
                args.products, catalogs[signature], history,
                list(meta.get("absent_wrf_fields", [])))

    if compose is None and tile is None and getattr(args, "columns", True):
        column_future = ThreadPoolExecutor(max_workers=1, thread_name_prefix="columns",
                                           **step_watch.pool_words()).submit(write_column_store)
    unavailable: dict[str, str] = {}
    products_effective = args.products
    for token, reason in not_offered.items():
        unavailable[token] = reason
        print(f"UNAVAILABLE {token} {reason}", flush=True)
    if getattr(args, "standard_set", False):
        # A standard set is a GROUP the door owns, like the renderer's own
        # 'all': it expands to the members this history can draw, and every
        # member it cannot is named with the catalog's own reason in stdout
        # and the manifest -- never silently dropped.
        keep: list[str] = []
        for token in [t.strip() for t in args.products.split(",") if t.strip()]:
            statuses = [rows.get(token) for rows in catalogs.values()]
            if all(row is not None and row[1] == "renderable" for row in statuses):
                keep.append(token)
            else:
                row = next((r for r in statuses if r is not None and r[1] != "renderable"), None)
                unavailable[token] = (f"{row[1]}: {row[2]}" if row is not None
                                      else "not in the renderer catalog")
                print(f"UNAVAILABLE {token} {unavailable[token]}", flush=True)
        if not keep:
            raise RenderDoorError(
                f"none of the standard products can be drawn from this "
                f"history: {'; '.join(f'{k} ({v})' for k, v in unavailable.items())}")
        products_effective = ",".join(keep)

    results: list[FrameResult] = []
    undue: dict[str, str] = {}
    total_rendered = total_skipped = total_failed = 0
    series_parts: dict[int, tuple[list, list, list]] = {}
    preserved_by_lead = {}
    if leads is not None:
        # One renderer start draws every frame; each picture, skip and
        # failure is then handed to the frame it belongs to: a picture by
        # the lead in its own name, a skip or failure by the frame file the
        # renderer names in it (the last frame when it names none).
        selected = (getattr(args, "draw_latest", False)
                    or getattr(args, "preserve_leads", None) is not None)
        preserved_by_lead = {}
        if selected:
            rendered, skipped, failed = [], [], []
            indices = [len(leads) - 1] if getattr(args, "draw_latest", False) else range(len(leads))
            for index in indices:
                meta = frames_meta[index]
                lead = lead_token(meta.get("lead_seconds"), str(meta["output"]))
                pending = []
                for slug in products_effective.split(","):
                    if not window_is_due(leads[index], getattr(args, "minimum_window_hours", {}).get(slug, 0)):
                        continue
                    name = product_file_name(label if getattr(args, "label", None) else grid_token(file_grid_label, ""),
                                             file_view, slug, lead)
                    destination = place_path(out_root, view, slug, valid_day(meta.get("valid_time")),
                                             name, tile=tile_folder)
                    if lead in (getattr(args, "preserve_leads", None) or ()) and destination.is_file() and destination.stat().st_size:
                        preserved_by_lead.setdefault(leads[index], []).append(slug)
                        print(f"PRESERVED {slug} {destination}", flush=True)
                    else:
                        pending.append(slug)
                if preserved_by_lead.get(leads[index]):
                    # The draw during the run left these out of this frame: no renderer start to be told so again.
                    undue.update({slug: f"{NOTHING_TO_SHOW}no frame drawn during the run reached its scale; name the "
                                        "map to draw it all the same" for slug in pending if slug in when_shown})
                    pending = [slug for slug in pending if slug not in when_shown]
                if pending:
                    r, sk, f, invocation = render_frame(renderer_exe, series_outputs, scratch=scratch, index=0,
                        products=",".join(pending), frames=str(index), width=width, height=height,
                        heavy=args.heavy, env=renderer_env, tag=SERIES_TAG, import_jobs=import_jobs,
                        source_label=source_label, overlays=overlays_path, saved_import=saved_import,
                        wind_arrows=wind_arrows)
                    rendered.extend(r); skipped.extend(sk); failed.extend(f)
                    invocations.append(invocation)
        else:
            rendered, skipped, failed, invocation = render_frame(
                renderer_exe, series_outputs, scratch=scratch, index=0,
                products=products_effective, frames=args.frames, width=width,
                height=height, heavy=args.heavy, env=renderer_env, tag=SERIES_TAG,
                import_jobs=import_jobs, source_label=source_label,
                overlays=overlays_path, saved_import=saved_import, wind_arrows=wind_arrows)
            invocations.append(invocation)
            # The static maps the series call made only at its first frame, at every frame (static_each_frame).
            rendered, skipped, failed = static_each_frame(
                rendered, skipped, failed, series_outputs, frames_meta, args, invocations,
                lambda index, slugs: render_frame(
                    renderer_exe, series_outputs, scratch=scratch, index=0, products=",".join(slugs),
                    frames=str(index), width=width, height=height, heavy=args.heavy, env=renderer_env,
                    tag=SERIES_TAG, import_jobs=import_jobs, source_label=source_label,
                    overlays=overlays_path, saved_import=saved_import, wind_arrows=wind_arrows),
                lambda index, slug: place_path(
                    out_root, view, slug, valid_day(frames_meta[index].get("valid_time")),
                    product_file_name(label if getattr(args, "label", None) else grid_token(file_grid_label, ""),
                                      file_view, slug,
                                      lead_token(frames_meta[index].get("lead_seconds"),
                                                 str(frames_meta[index]["output"]))),
                    tile=tile_folder).is_file())
        by_lead = {lead: index for index, lead in enumerate(leads)}
        names = sorted(((str(path), index) for index, path in enumerate(series_outputs)),
                       key=lambda item: -len(item[0]))
        last = len(leads) - 1
        series_parts = {index: ([], [], []) for index in range(len(leads))}

        def owner(text: str) -> int:
            for name, index in names:
                if name in text:
                    return index
            return last

        for slug, png in rendered:
            index = by_lead.get(engine_lead_seconds(png.name))
            if index is None:
                # A picture no frame owns is a failure, said by name: filed
                # under a guessed frame it would carry a wrong valid day.
                series_parts[last][2].append(
                    f"{slug} {png.name}: its lead matches no frame of the series")
                continue
            series_parts[index][0].append((slug, png))
        for item in skipped:
            series_parts[owner(item["reason"])][1].append(item)
        for item in failed:
            series_parts[owner(item)][2].append(item)
    for index, (meta, history) in enumerate(zip(frames_meta, histories)):
        output_leads = getattr(args, 'output_leads', None)
        if output_leads is not None and meta.get('lead_seconds') not in output_leads:
            continue  # earlier frames supply the window, but keep their original segment's maps
        frame = FrameResult(
            history=str(history),
            wrfout=str(meta["output"]),
            valid_time=str(meta.get("valid_time", "")),
            valid_day=valid_day(meta.get("valid_time")),
            output_sha256=str(meta.get("output_sha256", "")),
            absent_wrf_fields=list(meta.get("absent_wrf_fields", [])),
            seam=list(meta.get("seam", [])),
        )
        if leads is not None:
            rendered, skipped, failed = series_parts[index]
            raw_out = Path(scratch) / f"raw-{SERIES_TAG}"
        else:
            rendered, skipped, failed, invocation = render_frame(
                renderer_exe, Path(meta["output"]), scratch=scratch, index=index,
                products=products_effective, frames=args.frames, width=width,
                height=height, heavy=args.heavy, env=renderer_env,
                source_label=source_label, overlays=overlays_path, wind_arrows=wind_arrows,
                saved_import=frame_imports.get(index) if frame_imports.get(index) and frame_imports[index].is_file()
                else None)
            invocations.append(invocation)
            raw_out = Path(scratch) / f"raw-{index:03d}"
        if leads is not None:
            frame.preserved = preserved_by_lead.get(leads[index], [])
        skipped, undue_here = without_undue(skipped)
        undue.update(undue_here)
        frame.skipped = skipped
        frame.failed = failed
        moved: dict[str, str] = {}
        lead = None
        for slug, png in rendered:
            domain, product = split_engine_name(png.name, slug)
            lead = lead_token(meta.get("lead_seconds"), png.name)
            name = product_file_name((getattr(args, "label", None) or grid_token(file_grid_label, domain)), file_view,
                                     product, lead)
            destination = place_path(out_root, view, product,
                                     frame.valid_day, name, tile=tile_folder)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(png), str(destination))
            # The renderer's small JPEG of this map (rustwx-render RUSTWX_THUMBS, experimental, off by default) goes with
            # it under the map's placed name, <name>.thumb.jpg; the worker names it on the map's manifest image. None
            # drawn: nothing here.
            thumb = png.with_name(png.name[:-len(".png")] + ".thumb.jpg")
            if png.name.endswith(".png") and destination.name.endswith(".png") and thumb.is_file():
                shutil.move(str(thumb), str(destination.with_name(destination.name[:-len(".png")] + ".thumb.jpg")))
            placed = str(destination.relative_to(out_root)).replace(os.sep, "/")
            in_view = destination.relative_to(out_root / view).as_posix()
            try:
                moved[png.relative_to(raw_out).as_posix()] = in_view
            except ValueError:
                moved[png.name] = in_view
            frame.rendered.append(slug)
            frame.placed.append(placed)
        carry_georef(raw_out, moved, out_root / view)
        results.append(frame)
        total_rendered += len(frame.rendered)
        total_skipped += len(skipped)
        total_failed += len(failed)
        print(f"FRAME {frame.valid_time} rendered={len(frame.rendered)} "
              f"skipped={len(skipped)} failed={len(failed)}", flush=True)
        for item in skipped:
            print(f"  SKIPPED {item['product']} {item['reason']}",
                  flush=True)
        for item in failed:
            print(f"  FAILED {item}", flush=True)
    with_pictures = {slug for frame in results for slug in (*frame.rendered, *frame.preserved)}
    undue = {slug: reason for slug, reason in undue.items() if slug not in with_pictures}
    for slug, reason in undue.items():
        unavailable[slug] = reason
        print(f"UNAVAILABLE {slug} {reason}", flush=True)
    products_effective = ",".join(slug for slug in products_effective.split(",") if slug not in undue)

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "engine": {
            "convert_exe": str(convert_exe),
            "convert_exe_sha256": sha256_file(convert_exe),
            "renderer_exe": str(renderer_exe),
            "renderer_exe_sha256": sha256_file(renderer_exe),
            "basemap_dir": str(basemap_dir),
        },
        "view": view,
        "window": window,
        "model_label": model_label,
        "model_label_drawn": fitted_model_label(model_label),
        "source_label": source_label,
        "wind_arrows": wind_arrows or None,
        "source_credit": credit or None,
        "grid_label": grid_label,
        "mesh_grid_label": file_grid_label,
        "graticule": graticule,
        "convert": {
            "schema": report.get("schema"),
            "engine": report.get("engine"),
            "window": report.get("window"),
            "window_spec": report.get("window_spec"),
            "window_description": report.get("window_description"),
            "mesh_spacing_km": report.get("mesh_spacing_km"),
            "mesh": str(mesh) if mesh is not None else None,
            "mesh_sha256": report.get("mesh_sha256"),
            "weights_sha256": report.get("weights_sha256"),
            "resample_method": report.get("resample_method"),
            "remap": remap,
            "product_remap": report.get("product_remap"),
            "precipitation_budget": [frame.get("precipitation_budget")
                                     for frame in frames_meta],
            "field_set": report.get("field_set"),
            # Present only on a composed render: which runs went in, how
            # many grid points each won, and how wide the seam is.  A
            # composite whose manifest did not say which runs it came from
            # would be indistinguishable from a single-run render.
            "compose_spec": str(compose) if compose is not None else None,
            "compose_base_only": compose_base_only,
            "composite": report.get("composite"),
            "diagnostics": report.get("diagnostics"),
            "moving_sources": report.get("moving_sources"),
        },
        "tile": tile_folder,
        "catalog_summary": catalog_summary,
        "label": label,
        "products_requested": args.products,
        "products_drawn": products_effective,
        "series_store": leads is not None,
        "frame_jobs": {"requested": frame_jobs, "convert": convert_jobs,
                       "import": import_jobs if leads is not None else 1},
        "products_unavailable": unavailable,
        "frames_requested": args.frames,
        "size": f"{width}x{height}",
        "counts": {"rendered": total_rendered, "skipped": total_skipped,
                   "failed": total_failed},
        "frames": [vars(frame) for frame in results],
        "invocations": invocations,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    total_preserved = sum(len(frame.preserved) for frame in results)
    manifest["counts"]["preserved"] = total_preserved
    # The any-point column store, every output hour (column_store.py), from the converted frames before the
    # scratch they sit in is cleared. A composite blends several runs, so it is no run's own column: none.
    if tile is not None:
        # A cut of a tiled render: its pictures are filed; the full pass keeps the receipt, the
        # column store (the full window's) and the scratch it sits in.
        ok = total_failed == 0 and (total_rendered + total_preserved > 0 or (undue and not total_skipped))
        if ok and not args.keep_scratch:
            shutil.rmtree(scratch, ignore_errors=True)
        print(f"TILE {tile['name']} rendered={total_rendered} skipped={total_skipped} "
              f"failed={total_failed}", flush=True)
        return (0 if ok else 1), manifest
    if tile_future is not None:
        tiles = tile_future.result()
        manifest["tiles"] = tiles
        for cut in tiles["cuts"]:
            for key in ("rendered", "skipped", "failed"):
                manifest["counts"][key] += int((cut.get("counts") or {}).get(key) or 0)
        total_preserved += sum(int((cut.get("counts") or {}).get("preserved") or 0) for cut in tiles["cuts"])
        manifest["counts"]["preserved"] = total_preserved
        total_rendered = manifest["counts"]["rendered"]
        total_skipped = manifest["counts"]["skipped"]
        total_failed = manifest["counts"]["failed"]
        manifest["elapsed_seconds"] = round(time.monotonic() - started, 3)
    if column_future is not None:
        # Started beside the import (write_column_store); its receipt and the coarse globe's conversion land here.
        manifest["columns"], written = column_future.result()
        invocations.extend(written)
    # A second run into the same delivered tree is legitimate (one full
    # catalog pass plus a restricted pass is the proof shape); its receipt
    # must not overwrite the first run's.  Each view keeps its receipts in
    # its own folder, so views of one run rendered side by side never race
    # for one file.
    receipt_dir = out_root / view
    receipt_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = write_new_json(receipt_dir, "render-manifest", manifest)
    print(f"MANIFEST {manifest_path}", flush=True)

    # Every map asked for was one with nothing to show: none was due, and none failed.
    # Nor was one due where the renderer drew them all at hours another segment of the run holds: it closes a window on
    # whole hours only. THE BREAKAGE THIS PREVENTS (a moving gfs_v17 run, 22 Dec 2026): a last segment of half an hour
    # drew its 290 maps and then reported every view as not drawn, for the 1 h rain and the run's strongest wind.
    parts = series_parts.values() if getattr(args, "output_leads", None) is not None else ()
    elsewhere = any(part[0] for part in parts) and not any(part[2] for part in parts)
    none_due = (bool(undue) or elsewhere) and total_rendered + total_preserved + total_skipped + total_failed == 0
    ok = total_failed == 0 and (total_rendered + total_preserved > 0 or none_due)
    if ok and not args.keep_scratch:
        shutil.rmtree(scratch, ignore_errors=True)
        print(f"SCRATCH cleared {scratch}", flush=True)
    else:
        print(f"SCRATCH kept {scratch}", flush=True)
    print(f"DOOR rendered={total_rendered} skipped={total_skipped} "
          f"failed={total_failed} out={out_root}", flush=True)
    from .column_store import missing_line
    missing = missing_line(manifest.get("columns"))
    if missing:
        # The maps are filed; the hours without a sounding fail the door, named (column_store.write).
        print(f"DOOR {missing}", flush=True)
        return 1, manifest
    if none_due:
        print("DOOR no map was due: each of them " + ("had nothing to show" if undue else
              "is drawn on whole hours, and this part of the run has none"), flush=True)
        return 0, manifest
    if total_rendered + total_preserved == 0:
        print("DOOR nothing rendered: every requested product was skipped "
              "or failed; see the manifest's frames[] for each reason",
              flush=True)
        return 1, manifest
    return (0 if total_failed == 0 else 1), manifest


def add_render_arguments(parser) -> None:
    """Wire the ``render`` subcommand's arguments onto ``parser``."""

    parser.add_argument(
        "--history", nargs="+", default=None, metavar="FILE",
        help="MPAS history netCDF file(s), one frame each. Required unless "
             "--compose names them instead")
    parser.add_argument(
        "--mesh", default=None, metavar="FILE",
        help="the run's grid/static netCDF with cell coordinates. Required "
             "unless --compose names it instead. Given a grid file (no ter) and no "
             "--init, the door reads the grid and terrain from the static beside it "
             "(<mesh>.static.nc or <mesh>.native.static.nc), for sea-level pressure "
             "and the column store")
    parser.add_argument(
        "--init", default=None, metavar="FILE",
        help="the run's init netCDF (the file the forecast started from). "
             "Optional: it is the converter's only source of zgrid, so the "
             "pressure-level products (500mb_height_winds, "
             "850mb_temperature_height_winds) render only when it is given")
    parser.add_argument(
        "--diagnostics", default=None, metavar="FILE",
        help="the diag stream file (diag.T.nc) of exactly one --history's valid time, when it is "
             "not already beside the history under that name: the door pairs the two where the "
             "converter reads a history's diag stream, and refuses a frame the converter completed "
             "from any other file (its SHA-256 is in the manifest)")
    parser.add_argument(
        "--tiles", default="none", choices=TILE_MODES,
        help="regional tiles: the whole window plus six cuts of it (nw, nc, ne, sw, sc, se: three "
             "columns by two rows, overlapping), each an exact sub-grid of the window, filed as "
             "<view>/<product>/<tile>/<valid-day>/ with 'full' for the whole window. 'regional' "
             "always draws them; 'auto' draws them when a Lambert window has more grid points "
             "across than the picture has pixels (a 3 km CONUS domain), and the window whole "
             "otherwise; 'none' (default) draws the window whole, unfiled by tile")
    parser.add_argument(
        "--compose", default=None, metavar="FILE",
        help="compose SEVERAL runs of the same hours into one frame: the "
             "coarse run everywhere, each fine run inside the ground that "
             "fine run actually resolves. The file lists a base and any "
             "number of overlays, each with its own mesh and history "
             "files. Pair it with --window composite, which frames all the "
             "fine regions at once. THE BREAKAGE THIS PREVENTS, MEASURED "
             "(2026-08-26): a cascade produces a coarse global forecast and "
             "one fine forecast per placed grid, and the only way to look "
             "at both was two separate images at two different scales. "
             "Compositing them as PICTURES would need every pixel's "
             "geographic transform and would still leave two projections "
             "and two colour scales to reconcile; compositing the DATA is "
             "one resample onto one grid and one render, so no seam can "
             "come from the drawing")
    parser.add_argument(
        "--compose-base-only", action="store_true",
        help="with --compose, frame the same window from the same sources "
             "but convert the BASE alone. The coarse counterpart to a "
             "composite, over identical ground, so a comparison between "
             "them cannot be confounded by a different map")
    parser.add_argument(
        "--out", required=True, metavar="DIR",
        help="delivered PNG tree root (<domain>/<product>/<valid-day>/)")
    parser.add_argument(
        "--products", default="all",
        help="renderer product selection: all|direct|derived|heavy|windowed "
             "or comma-separated slugs (default: all)")
    parser.add_argument(
        "--frames", default="all",
        help="renderer frame selection within each store (default: all)")
    parser.add_argument(
        "--window", default="mesh", type=window_argument,
        help="render window. 'mesh' is DERIVED from the mesh you "
             "pass: the cells within 2x the minimum spacing are its refined "
             "region, and the window is centred on them at their median "
             "spacing. 'global' is the whole sphere at the MESH'S OWN "
             "spacing (a 15 km mesh draws at 15 km, a 60 km mesh at 60 km). "
             "'region:CLAT,CLON,WIDTH_KM,HEIGHT_KM[,TRUELAT1,TRUELAT2]' is a "
             "Lambert zoom of that ground whose dx is the spacing of the mesh "
             "cells inside it; 'lambert:...' is an explicit WRF-style grid. "
             "'focus' is a fixed 22 km Lambert box over the CONUS and "
             "'global-0.25' the old fixed 0.25 degree overview; both are "
             "frozen geometry whose weights digests are recorded in evidence. "
             "THE BREAKAGE 'mesh' PREVENTS, MEASURED (2026-08-26): a mesh "
             "this project PLACED had its refined 4.5 km core in the "
             "tropical Atlantic, and the only windows that existed were a "
             "CONUS box 5,000 km away -- which samples nothing but 75 km "
             "background cells -- and a 0.25 degree (about 28 km) global "
             "grid, which cannot resolve a 4.5 km core at all. There was no "
             "way to render the run's own fine region, and every future "
             "placement would have needed another hardcoded box. "
             "'composite' needs --compose and frames every fine region in "
             "the source list at once (default: mesh)")
    parser.add_argument(
        "--view", default=None, metavar="NAME",
        help="what the window shows, as the folder and filename token "
             "(north-america, polar, ...); lower case, digits and '-'. "
             "Default: 'global' for the global windows, 'region' for a "
             "region:/lambert: spec, else the window name")
    parser.add_argument(
        "--model-label", default=DEFAULT_MODEL_LABEL, metavar="NAME",
        help="the model the plots name (metadata row and headline grid "
             "label, e.g. 'hex 15 km'), at most 32 characters, the metadata "
             "row's limit; a longer name is shortened to its whole words "
             "that fit, with '...', and the door says so; default: hex")
    parser.add_argument(
        "--source-label", default=None, metavar="TEXT",
        help="source credit printed on each picture (1-160 printable ASCII "
             "characters); default: WOOF-HEX-A and the version, where the renderer supports it")
    add_wind_arrow_arguments(parser)
    add_units_argument(parser)
    parser.add_argument(
        "--grid-label", default=None, metavar="TEXT",
        help="the picture's headline grid name in place of the mesh's (e.g. "
             "'Core zoom {spacing}'; '{spacing}' becomes the spacing of the mesh "
             "cells the picture samples, finest first: 'Core zoom 8-38 km'), at "
             "most 32 characters. Needs a converter that takes rw_mpas_convert "
             "--grid-label; an older one keeps the mesh's headline and the door "
             "says so. File names keep the mesh's token. Not with --compose")
    parser.add_argument(
        "--field-set", default="full", choices=("full", "surface", "record"),
        help="converter field set (default: full). record also carries every other 2-D plane of the history "
             "under its own name (MPAS_<NAME>), drawn as var:wrf_mpas_<name>: the GFS v17 history stream "
             "(gfs-sfcf.*.nc, woof.hex.gfs_history) is drawn this way")
    parser.add_argument(
        "--remap", default=REMAP_AUTO, choices=REMAP_CHOICES,
        help="how mesh fields reach the render grid. 'product' (the "
             "default for a single run): linear barycentric on the mesh's "
             "own Delaunay triangles for state, first-order area-conservative "
             "for accumulated precipitation (the frame records the window "
             "integral against the mesh's), nearest cell for categories and "
             "soil. 'nearest': every field the value of the nearest cell. "
             "'auto' is product for a single run and nearest for --compose, "
             "which switches source point by point and has no single mesh to "
             "interpolate across")
    parser.add_argument(
        "--series", action="store_true",
        help="import every frame into ONE store and draw the series with one "
             "renderer start. Needed for the windowed products (qpf_1h, "
             "qpf_6h, qpf_24h, 2m_temp_0_24h_max, ...): an accumulation "
             "window is the difference of two stored frames, and a store "
             "per frame holds one. Off by default so an existing render "
             "keeps its per-frame stores; the product door turns it on. "
             "Frames without distinct leads fall back to a store per frame")
    parser.add_argument(
        "--frame-jobs", type=int, default=1, metavar="N",
        help="frames converted at a time and, with --series, imported at a "
             "time (rw_mpas_convert --jobs, rw_wrfbatch --import-jobs). The "
             "pictures are the same for every N; each frame in flight holds "
             "its fields in memory, so the default is 1 and the product "
             "door sizes N from the host's free memory. An engine built "
             "before these flags runs one frame at a time and the door says "
             "so")
    parser.add_argument(
        "--label", default=None, metavar="MODEL_MESH",
        help="leading token of every delivered filename, which reads "
             "<label>_<YYYYMMDD>_<HH>z_f<lead>_<product>.png (default: hex_ "
             "plus the mesh file's name without its role tokens, e.g. "
             "hex_x1.2621442); the plots name the model from --model-label")
    parser.add_argument(
        "--simulation-start", default=None, metavar="YYYY-MM-DD_HH:MM:SS",
        help="run start, for true lead hours in filenames")
    parser.add_argument(
        "--size", default="1200x900",
        help="output pixels as WIDTHxHEIGHT (default: 1200x900)")
    parser.add_argument(
        "--heavy", action="store_true",
        help="include the heavy product family (off by default)")
    parser.add_argument(
        "--nc-format", default="netcdf4", choices=NC_FORMATS,
        help="format of the converted frames kept with --keep-scratch: netcdf4 (default, compressed), or cdf5 or cdf2, "
             "the uncompressed classic formats")
    parser.add_argument(
        "--scratch", default=None, metavar="DIR",
        help="conversion/render scratch dir OUTSIDE --out "
             "(default: sibling <out>.render-scratch)")
    parser.add_argument(
        "--keep-scratch", action="store_true",
        help="keep the scratch dir after a clean run")
    parser.add_argument(
        "--overlays", default=None, metavar="FILE.json",
        help="points, lines and labels drawn on every map over the graticule (the renderer's --overlays "
             "schema: report rings, city names)")
    parser.add_argument(
        "--basemap-dir", default=None, metavar="DIR",
        help=f"the renderer's map geometry (natural_earth_10m/, "
             f"natural_earth_110m/, us_counties_5m/). Default: "
             f"${BASEMAP_ENV}, then assets/basemap above the renderer, then "
             f"woof's own assets. A render with none is refused: it would "
             f"draw every map without coastlines, borders or state lines")
    parser.add_argument(
        "--convert-exe", default=None, metavar="FILE",
        help=f"rw_mpas_convert binary (else ${CONVERT_ENV}, then PATH)")
    parser.add_argument(
        "--renderer-exe", default=None, metavar="FILE",
        help=f"rw_wrfbatch binary (else ${RENDERER_ENV}, "
             f"${RENDERER_ENV_GPUWM}, then PATH)")
