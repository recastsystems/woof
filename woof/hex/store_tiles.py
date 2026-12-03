"""Data tiles of a kept hex run, drawn cell for cell from its store alone, hour by hour (``woof hex tiles RUN``,
``woof hex globe RUN``).

One command tiles a whole kept cycle: every product of the renderer's own table that every view of the store can
draw (what ``redraw --products all`` draws, less the generic ``var:`` planes and the heavy family), every stored hour,
each view-hour one renderer start with the tile writer on (``RW_OUTPUTS=tiles``), side by side over the cores; each
hour is then joined by ``rw_wxtiles pack`` and put into the tile folder as the globe site reads it. Windowed products
(rain over 6 h, run maxima) go through the same path: an hour the renderer cannot draw yet (its window not closed) is
simply not drawn on any view and is not packed.

A hex mesh's tiles are drawn from the mesh's own cells (``RW_TILES_CELLS``, the store's ``mesh-cells.bin``): wherever
a cell is larger than a texel, the texel takes the value of the store's grid point that cell owns, as it is, so the
tiles change value only at cell edges; and each fine area (the views of the mesh's finest tier) is written deeper,
down to the level whose texel is a sixth of the smallest cell there, so close in every cell is its own flat hexagon.
The manifest says ``run.meshCells: true`` (the page then reads texels as they are and draws the cell outlines),
``run.cellValues`` (``cells`` for a store kept with ``--remap cells``, each cell's own value; ``interpolated`` for an
older store kept with ``--remap product``) and ``run.cells``: the mesh's cell centres, put beside the manifest as
``cells.wcc`` (woof.hex.mesh_centres; the store's own file, or made from the mesh its index names). A page that holds
them colours each pixel with the tile's value at the centre of the cell the pixel falls in, so a cell's colour ends
exactly on its edge at any zoom. With that read a cell needs one texel at its centre, not six across it:
``--centre-read`` (experimental, off by default) writes each fine area only down to the level whose texel is under
0.707 of its smallest cell.

**An hour appears only when it is whole.** Each hour is drawn in a lane of its own under the folder's private state
(``.tiles/``, a dot name the site's file route never serves), joined there, and only then moved into the folder file
by file (each by rename); then its marker ``hours/NNN.json`` is written, and last the manifest, which lists exactly
the hours that have a marker (``hours`` and ``hoursWhole``). A reader of the manifest therefore never sees an hour
some of whose planes are missing. An hour being drawn is claimed (``.tiles/claims/fNNN``), so two workers on one
folder never draw the same hour at once; a view-hour that failed is drawn once more before the hour is given up.

**A folder made by an older writer is made again by itself.** Each hour's marker names what it was drawn with besides
the store hour, products and renderer (``format``: the tile format, the mesh-cells format, the cell file's version and
the packer). When the cell file the writer makes from the mesh is of a higher version than the folder's (or the
store's) ``cells.wcc``, or an hour was drawn in an older tile format or by another packer, the next ``tiles`` or
``globe`` command, with ``--follow`` too, writes ``cells.wcc`` again and draws every hour the folder holds again, each
whole before it is listed, and says so in one line. A folder already current is left alone.

THE BREAKAGE THIS PREVENTS (18Z live cycle, 24 Nov 2026): the cycle's tiles were drawn from a store kept with the
interpolating remap onto 1.86 km grids and read bilinearly; every 2.25 km cell showed about five values and the value
changed inside cells far more often than at their edges; the manifest lacked ``run.meshCells`` and ``run.cells``
until they were added by hand, so the page blended again and hid the mesh outline; two workers were drawing one hour at once
in one folder and both lost it; and hours were listed while some of their planes were still on their way.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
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

from . import mesh_centres
from . import render_door
from . import store_record as sr

MANIFEST_SCHEMA = "woof-wxtiles/1"
MANIFEST_RUN_SCHEMA = "gpuwm-hex.tiles-run/v1"
HOUR_SCHEMA = "gpuwm-hex.tiles-hour/v1"
RECEIPT_SCHEMA = "gpuwm-hex.tiles-receipt/v2"
#: The markers: one file an hour, written once every file of the hour is in place.
HOURS_FOLDER = "hours"
#: The folder's private state (lanes, claims, texel maps, logs, the receipt): a dot name, which the site's file route
#: refuses, so nothing that names a machine or a path is ever served.
STATE_FOLDER = ".tiles"
RECEIPT_FILE = "TILES.json"
CELL_FILE = mesh_centres.CENTRES_FILE
#: A fine area is written down to the level whose texel is no larger than its smallest cell over this: six texels
#: across a cell draw it as a hexagon (the California hex set's core, 0.004-degree windows over 1.93 km cells, gave
#: about five; three, the 18Z cycle's 0.6 km texels over 2.25 km cells, gave blocks that ignore the cell edges).
TEXELS_PER_CELL = 6
#: With the cell centres beside the manifest the page reads a cell's value at its centre. The texel that holds a
#: cell's centre has its own centre inside that cell whenever half its diagonal is under the cell's inradius (half
#: the spacing): a texel under 1/sqrt(2) of the cell. ``--centre-read`` writes a fine area no deeper than that.
CENTRE_READ_CELLS_PER_TEXEL = math.sqrt(2.0)
#: The cube's texel at level 0, km (rw-wxtiles cube.rs texel_km: a quarter circle over 256 texels).
TEXEL0_KM = (math.pi / 2.0) / 256 * sr._EARTH_KM
MAX_LEVEL = 10
#: Threads one renderer start takes; the starts run side by side over the rest of the cores.
THREADS_PER_DRAW = 4
#: A claim older than this is a worker that died on another machine: the hour is taken over.
CLAIM_STALE_SECONDS = 2 * 3600.0
#: Tries of one hour while following a run, before it is named as not drawn and the follow moves on.
FOLLOW_HOUR_TRIES = 3
#: The layout of the files this module puts in a tile folder. Raised whenever a change makes a folder written before it
#: wrong to serve; every hour of a folder of a lower format is then drawn again by the next command, without being
#: asked. An hour's marker names the format it was drawn in, with the cell file's version and the packer beside it
#: (a marker written before the stamp is read as format 1, beside the cell file the folder held then).
TILES_FORMAT = 1
_PYRAMID = {"scheme": "cube-equiangular", "tile": 256, "faces": "x+ x- y+ y- z+ z-; right x up = normal; see cube.rs"}


def texel_km(level: int) -> float:
    return TEXEL0_KM / (1 << level)


def base_level(spacing_km: float) -> int:
    """The pyramid level a view of this spacing writes: the level whose texel is nearest half the spacing."""

    return max(0, min(MAX_LEVEL, round(math.log2(2.0 * TEXEL0_KM / max(spacing_km, 1e-3)))))


def cell_level(smallest_km: float) -> int:
    """The level a fine area is written down to: the first whose texel is no larger than a sixth of its smallest
    cell."""

    for level in range(MAX_LEVEL + 1):
        if texel_km(level) <= smallest_km / TEXELS_PER_CELL:
            return level
    return MAX_LEVEL


def centre_level(smallest_km: float) -> int:
    """The level a fine area is written down to for a page that reads each cell at its centre (``--centre-read``): the
    first whose texel is under 0.707 of its smallest cell, so the texel at a cell's centre is that cell's."""

    for level in range(MAX_LEVEL + 1):
        if texel_km(level) * CENTRE_READ_CELLS_PER_TEXEL <= smallest_km:
            return level
    return MAX_LEVEL


def fine_views(plan: dict) -> set[str]:
    """The views of the mesh's finest tier: the cells within the plan's core factor of its finest spacing."""

    finest = float(plan.get("finest_km") or 0.0)
    if not finest:
        return set()
    # The index keeps both numbers to the metre (1.862 km, 2.328 km): a hair over the product is the same tier.
    limit = sr.CORE_FACTOR * finest * (1.0 + 2e-3)
    return {v["name"] for v in plan["views"] if v.get("role") in ("tier", "domain")
            and float(v.get("cells_at_or_below_km") or (finest if v.get("role") == "domain" else 1e9)) <= limit}


def plan_levels(plan: dict, cells: dict | None, *, centre_read: bool = False) -> dict[str, tuple[int, int]]:
    """Each view's pyramid levels (first, last). Every view writes the level nearest half its spacing; the globe
    stays at level 0 (the first view small). With the mesh's cells, each fine area is written on down to
    :func:`cell_level` of the smallest cell inside its box, or with ``centre_read`` only to :func:`centre_level`
    of it (often no deeper than the view's own level)."""

    import numpy as np

    out: dict[str, tuple[int, int]] = {}
    fine = fine_views(plan) if cells is not None else set()
    # A uniform mesh: every view is the globe (one window, or several when the globe is cut at the converter's side
    # limit). THE BREAKAGE THIS PREVENTS (20 km L127 globe, 27 Nov 2026): a globe cut into windows was taken for the
    # coarse background of a variable mesh and written at level 0 only, a 39 km texel over 14 km cells.
    uniform = bool(plan["views"]) and all(v.get("role") == "globe" for v in plan["views"])
    for view in plan["views"]:
        first = 0 if view.get("role") == "globe" else base_level(float(view["spacing_km"]))
        last = first
        if view.get("role") == "globe" and uniform:
            last = base_level(float(view["spacing_km"]))  # a uniform mesh: the globe is every level it has
        if view["name"] in fine:
            held = sr._held_by(view, cells["lat"], cells["lon"])
            if held.any():
                smallest = float(np.min(cells["spacing_km"][held]))
                last = max(first, centre_level(smallest) if centre_read else cell_level(smallest))
        out[view["name"]] = (first, last)
    return out


# --------------------------------------------------------------------------------------------- the mesh's cells


def read_mesh_cells(path: Path) -> dict:
    """``mesh-cells.bin`` (rw-wxtiles texmap.rs ``MESH_CELLS_MAGIC``): latitudes, longitudes (degrees), spacings (km)."""

    import numpy as np

    raw = Path(path).read_bytes()
    if raw[:8] != sr.MESH_CELLS_MAGIC:
        raise sr.StoreError(f"{path} is not a mesh-cells file")
    n = int(np.frombuffer(raw, "<u8", 1, 8)[0])
    if len(raw) != 16 + 20 * n:
        raise sr.StoreError(f"{path}: {len(raw)} bytes, not the {16 + 20 * n} of {n} cells")
    lat = np.frombuffer(raw, "<f8", n, 16)
    lon = np.frombuffer(raw, "<f8", n, 16 + 8 * n)
    spacing = np.frombuffer(raw, "<f4", n, 16 + 16 * n).astype(np.float64)
    return {"lat": lat, "lon": lon, "spacing_km": spacing, "n": n, "path": str(path)}


def cells_for(store: Path, index: dict, work: Path) -> tuple[Path | None, str]:
    """The store's mesh cells and where they came from: its own ``mesh-cells.bin``, or (an older store) one made
    from the mesh its index names into ``work``; ``None`` when neither is there."""

    own = Path(store) / sr.MESH_CELLS_FILE
    older = own.is_file() and not _mesh_cells_current(own)
    if own.is_file() and not older:
        return own, "the store's own"
    mesh = (index.get("mesh") or {}).get("path")
    if mesh and Path(mesh).is_file():
        made = Path(work) / sr.MESH_CELLS_FILE
        sr.write_mesh_cells(Path(mesh), made)
        return made, (f"made from the mesh the index names ({mesh})"
                      + (f"; the store's own {sr.MESH_CELLS_FILE} is of an older format" if older else ""))
    if older:
        return None, (f"the store's {sr.MESH_CELLS_FILE} is of an older format than the tile writer reads, and its index "
                      "names no mesh on this machine")
    return None, "the store holds no mesh-cells.bin and its index names no mesh on this machine"


def _mesh_cells_current(path: Path) -> bool:
    """Whether a ``mesh-cells.bin`` is in the format the tile writer reads now (its magic)."""

    try:
        with open(path, "rb") as handle:
            return handle.read(len(sr.MESH_CELLS_MAGIC)) == sr.MESH_CELLS_MAGIC
    except OSError:
        return False


def _writer_version(mesh: Path | None) -> int | None:
    """The cell-file version the writer makes from ``mesh``, or ``None`` when the mesh cannot be read here."""

    if mesh is None:
        return None
    try:
        return mesh_centres.writer_version(mesh)
    except Exception:  # noqa: BLE001 -- an unreadable mesh: whatever file is held is taken as it is
        return None


def _centres_whole(path: Path, cells: int | None) -> bool:
    """Whether ``path`` is already a whole cell-centre file (of ``cells`` cells, when the index gives the count)."""

    return mesh_centres.file_version(path, cells) is not None


# ------------------------------------------------------------------------------------------------- the products


def table_products(rows_by_view: dict[str, dict], planes_by_view: dict[str, set], *, heavy: bool) -> list[str]:
    """The renderer's own table, as every view of the store can draw it: ``redraw --products all`` on each view,
    less the generic ``var:`` planes (a plain fill of every stored plane, 231 of them on the 18Z store, tiled only
    when asked), kept where every view draws it."""

    common: set[str] | None = None
    for name, rows in rows_by_view.items():
        slugs = {s for s in sr.checked_products("all", rows, planes_by_view[name], name, heavy=heavy)
                 if not s.startswith("var:")}
        common = slugs if common is None else common & slugs
    return sorted(common or ())


#: The named globe product profiles (``--profile NAME``): each row a product list and the layer a page opens the run
#: on, as data over the one tile path. THE BREAKAGE THIS PREVENTS (20 km, 127-level globe demo, 27 Nov 2026): the
#: published set lived in a hand-kept text file beside four hand scripts, so a later run could not draw the same
#: layers without copying them.
GLOBE_PROFILES_TABLE = Path(__file__).resolve().parent / "data" / "globe-profiles.v1.json"
GLOBE_PROFILES_SCHEMA = "gpuwm-hex.globe-profiles/v1"


def globe_profiles(table: Path | None = None) -> dict[str, dict]:
    """Every row of the profile table, each checked: a non-empty list of distinct slugs (never ``all`` or ``table``:
    a profile names what it draws), a default layer among them, and nothing both drawn and left out."""

    path = Path(table) if table is not None else GLOBE_PROFILES_TABLE
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != GLOBE_PROFILES_SCHEMA:
        raise sr.StoreError(f"{path.name}: schema {doc.get('schema')!r}, not {GLOBE_PROFILES_SCHEMA}")
    rows = doc.get("profiles") or {}
    for name, row in rows.items():
        products = row.get("products")
        if not isinstance(products, list) or not products or not all(isinstance(s, str) and s.strip() for s in products):
            raise sr.StoreError(f"globe profile {name}: its products are not a list of slugs")
        twice = sorted({s for s in products if products.count(s) > 1})
        if twice:
            raise sr.StoreError(f"globe profile {name} names {', '.join(twice)} twice")
        word = [s for s in products if s in ("all", "table") or "," in s]
        if word:
            raise sr.StoreError(f"globe profile {name} names {word[0]!r}: a profile names each product it draws")
        layer = row.get("default_layer")
        if layer is not None and layer not in products:
            raise sr.StoreError(f"globe profile {name}: its default layer {layer} is not one of its products")
        both = sorted(set(products) & set(row.get("left_out") or {}))
        if both:
            raise sr.StoreError(f"globe profile {name} both draws and leaves out {', '.join(both)}")
    return rows


def globe_profile(name: str, table: Path | None = None) -> dict:
    """One row of the profile table by name; an unknown name is refused with the names there are."""

    rows = globe_profiles(table)
    if name not in rows:
        raise sr.StoreError(f"no globe profile {name!r}: the profiles are {', '.join(sorted(rows)) or 'none'} "
                            f"({GLOBE_PROFILES_TABLE.name})")
    return dict(rows[name], name=name)


def tiles_exe_for(renderer: Path, explicit: str | None) -> Path:
    """``rw_wxtiles``: as given, else beside the renderer (the renderer build writes both, and the wheel ships them
    together), else by the engine ladder (``woof.hex.engines.TILES``: its environment variables, woof's, PATH)."""

    from . import engines

    beside = Path(renderer).with_name("rw_wxtiles")
    if not explicit and beside.is_file():
        return beside
    try:
        # A named one is checked too (THE BREAKAGE THIS PREVENTS, globe-keep values check, 27 Nov 2026: a packer that
        # was not there was found only when the first hour was packed, as a raw "[Errno 2]").
        return render_door._resolve(engines.TILES, explicit)
    except Exception as error:  # noqa: BLE001 -- the ladder's own refusal names every rung it tried
        raise sr.StoreError(f"no rw_wxtiles {'at ' + str(explicit) if explicit else 'beside ' + str(renderer)}: "
                            f"{error}") from None


#: The view's own headline in a map title (rustwx TitleProvenance: "<title> (<grid label>)", the label
#: store_record._grid_label writes: "Globe 33 km", "Tier 2.3 km", "Domain 3.0 km").
_VIEW_LABEL = re.compile(r" \((?:Globe|Tier|Domain) \d+(?:\.\d+)? km\)")


def _without_view_label(text):
    return _VIEW_LABEL.sub("", text) if isinstance(text, str) else text


def one_title_for_every_view(lane: Path, lane_manifest: dict) -> None:
    """A multi-view folder's titles name no view: each product and plane is drawn from every view of the store, so its
    title (the product row's, a member's, and the fill style's title and label) is the map's title without a view's
    "(Tier 19 km)". A single-view folder keeps its titles as drawn.

    THE BREAKAGE THIS PREVENTS (globe-keep values check, 27 Nov 2026): every view's draw writes the hour's style and
    product rows, and the first to write won, so on the 7-view California mesh the page's layer names said "Tier
    19 km", "Tier 4.8 km" or "Globe 33 km" from one run to the next, for the same planes."""

    style = lane / "style"
    for path in sorted(style.glob("*.json")) if style.is_dir() else []:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        new = {key: (_without_view_label(value) if key in ("title", "label") else value) for key, value in doc.items()}
        if new != doc:
            path.write_text(json.dumps(new, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    for row in lane_manifest.get("products") or ():
        if not isinstance(row, dict):
            continue
        if "title" in row:
            row["title"] = _without_view_label(row["title"])
        for member in ((row.get("planes") or {}).get("members") or ()) if isinstance(row.get("planes"), dict) else ():
            if isinstance(member, dict) and "title" in member:
                member["title"] = _without_view_label(member["title"])


def accepts_tiles(renderer: Path) -> bool:
    """Whether the renderer carries the tile writer (rw-wxtiles): its binary names the environment it reads."""

    try:
        return b"RW_TILES_DIR" in Path(renderer).read_bytes()
    except OSError:
        return False


def _ladder(style: Path) -> tuple:
    """A fill style's band ladder and code space (what its tiles' codes mean); () for a style that has none."""

    try:
        doc = json.loads(Path(style).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    if doc.get("kind") != "fill":
        return ()
    return (json.dumps(doc.get("edges")), json.dumps(doc.get("coding"), sort_keys=True))


def _ladder_text(style: Path) -> str:
    try:
        edges = json.loads(Path(style).read_text(encoding="utf-8")).get("edges") or []
    except (OSError, ValueError):
        edges = []
    return f"{edges[0]}..{edges[-1]}" if edges else "none"


def levels_pointer(out: Path) -> dict:
    """The manifest's one key for the native levels: ``{"levels": "levels/index.json"}`` when the folder holds a levels
    index (woof.hex.store_levels), else nothing, so a folder without levels has the manifest it always had."""

    out = Path(out)
    if not (out / "levels" / "index.json").is_file():
        return {}
    keys = {"levels": "levels/index.json"}
    # Beside the levels (woof.hex.store_columns, rw_hexpath neighbours): the column companion that cross sections and
    # native soundings read, and the mesh's neighbour file that a path walks; each named only where it stands.
    if (out / "columns" / "index.json").is_file():
        keys["columns"] = "columns/index.json"
    if (out / "cells.wcn").is_file():
        keys["cellsNeighbours"] = "cells.wcn"
    return keys


def refresh_levels_pointer(out: Path) -> bool:
    """Name the folder's levels and columns in its ``manifest.json`` once they are written after the tiles; True when
    the manifest changed. A folder with no manifest, or whose manifest already names them, is left as it is.

    THE BREAKAGE THIS PREVENTS (hex 0.7.0 candidate, ``globe RUN --levels all --columns`` on a new folder): the
    manifest was written while tiling, before the levels and columns existed, so it named neither and the globe page,
    which finds them by those keys, offered no levels, sections or soundings for the run."""

    path = Path(out) / "manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    keys = levels_pointer(out)
    if not isinstance(manifest, dict) or all(manifest.get(k) == v for k, v in keys.items()):
        return False
    manifest.update(keys)
    render_door.atomic_write_text(path, json.dumps(manifest))
    return True


def _same_file(a: Path, b: Path) -> bool:
    try:
        if a.stat().st_size != b.stat().st_size:
            return False
    except OSError:
        return False
    return render_door.sha256_file(a) == render_door.sha256_file(b)


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------------------------------- one folder

#: The store's own reader rule (store_record writes it into index.json as ``reader_rule``), as the packer applies it.
READER_RULE = "views are listed coarsest first; a point is read from the last view whose 'inside' box (W,E,S,N degrees) holds it"

_INSIDE_SPEAKS: dict[str, bool] = {}


def packer_reads_inside(packer: Path) -> bool:
    """Whether ``packer`` (rw_wxtiles) knows ``pack --inside``. A packer built before it ignores the flag without a
    word (its options are read by name), so its own bytes are asked: the build that reads the boxes names the flag in
    its usage text. Asked once per build (keyed by the file's sha256).
    THE BREAKAGE THIS PREVENTS (chart rows fold, 27 Nov 2026): the bundled packer of engine-bridges v0.7.0 predates
    --inside, so handing it the boxes would have been silently ignored and the seam fix reported as applied."""

    exe = Path(packer)
    try:
        data = exe.read_bytes()
    except OSError:
        return False
    key = hashlib.sha256(data).hexdigest()
    if key not in _INSIDE_SPEAKS:
        _INSIDE_SPEAKS[key] = b"--inside" in data
    return _INSIDE_SPEAKS[key]


class TileJob:
    """One kept store being tiled into one folder: what does not change from hour to hour (the views, their levels,
    the mesh's cells, the products), and :meth:`tile_hour`, which makes one hour whole."""

    def __init__(self, store: Path, *, out: Path, products: str | None = None, heavy: bool = False,
                 renderer_exe: str | None = None, tiles_exe: str | None = None, basemap_dir: str | None = None,
                 cpu_threads: int | None = None, threads_per_draw: int = THREADS_PER_DRAW, cells: bool = True,
                 run_id: str | None = None, run_name: str | None = None, keep_work: bool = False,
                 default_layer: str | None = None,
                 cell_centres: bool = True, centre_read: bool = False, profile: str | None = None):
        # A named profile is its products and its default layer, drawn as if named with --products.
        self.profile = globe_profile(profile) if profile else None
        if self.profile is not None:
            if products not in (None, ""):
                raise sr.StoreError(f"--profile {profile} names the products it draws; give --profile or --products, "
                                    "not both")
            products = ",".join(self.profile["products"])
            default_layer = default_layer or self.profile.get("default_layer")
        self.leave_out_blank = bool(self.profile and self.profile.get("leave_out_blank_fills"))
        self.store = sr.find_store(Path(store))
        self.index = sr.read_index(self.store)
        if self.index.get("plain"):
            raise sr.StoreError(f"{self.store} is a plain store (no index.json): it records no view's box or mesh; "
                                "keep the run through the product door first")
        written = (self.index.get("renderer") or {}).get("path")
        self.exe = render_door.resolve_renderer_exe(
            renderer_exe or (written if written and Path(written).is_file() else None))
        if not accepts_tiles(self.exe):
            raise sr.StoreError(f"{self.exe} carries no tile writer (rw-wxtiles); give --renderer-exe a build that does")
        self.packer = tiles_exe_for(self.exe, tiles_exe)
        self._inside_told = False
        self.renderer_sha = render_door.sha256_file(self.exe)
        self.packer_sha = render_door.sha256_file(self.packer) if Path(self.packer).is_file() else None
        self.out = Path(out)
        self.run_id, self.run_name = run_id, run_name
        self.default_layer = default_layer
        self._refuse_another_runs_folder()
        self.state = self.out / STATE_FOLDER
        for sub in ("claims", "log", "maps", "lanes"):
            (self.state / sub).mkdir(parents=True, exist_ok=True)
        self.views = list(self.index["plan"]["views"])
        self.names = [v["name"] for v in self.views]
        self.heavy, self.products_asked = heavy, products
        self.keep_work = keep_work
        self.cells_path, self.cells_from = (cells_for(self.store, self.index, self.state) if cells
                                            else (None, "not asked (--no-cells)"))
        mesh_cells = read_mesh_cells(self.cells_path) if self.cells_path else None
        self.centre_read = bool(centre_read)
        # The cell centres: the store's own file, else made from the mesh the index names; a store with neither on
        # this machine is tiled without them, and the receipt says so (the page then draws its texels as they are).
        self.centres: dict = {"file": None, "why": self._centres_why(cell_centres)}
        if self.centre_read and self.centres["why"]:
            raise sr.StoreError(f"--centre-read writes the fine areas only as deep as a page reading each cell at its "
                                f"centre needs, and that page needs the cell centres: {self.centres['why']}")
        self.levels = plan_levels(self.index["plan"], mesh_cells, centre_read=self.centre_read)
        self.remap = (self.index.get("converter") or {}).get("remap") or "product"
        basemap = render_door.resolve_basemap_dir(self.exe, basemap_dir)
        env = render_door.renderer_environment(basemap)
        drawing = self.index.get("drawing") or {}
        if drawing.get("units_place") and render_door.UNITS_PLACE_ENV not in os.environ:
            env[render_door.UNITS_PLACE_ENV] = drawing["units_place"]
        env.update(CUDA_VISIBLE_DEVICES="", RUSTWX_RASTER_DEVICE="cpu", RW_OUTPUTS="tiles")
        if self.cells_path is not None:
            env["RW_TILES_CELLS"] = str(self.cells_path)
        else:
            env.pop("RW_TILES_CELLS", None)
        self.env = env
        self.cores = int(cpu_threads or len(os.sched_getaffinity(0)))
        self.threads = max(1, min(threads_per_draw, self.cores))
        self.workers = max(1, self.cores // self.threads)
        self.slugs: list[str] | None = None
        self.complete = False
        # The cell file the folder held before this command: the hours a marker without a stamp names were drawn
        # beside it.
        self.cell_file_before = mesh_centres.file_version(self.out / CELL_FILE)
        if self.centres["why"] is None:
            self._install_centres()
        self.format = {"tiles": TILES_FORMAT,
                       "meshCells": sr.MESH_CELLS_MAGIC.decode("ascii") if self.cells_path is not None else None,
                       "cellFile": self.centres.get("version") if self.centres.get("file") else None,
                       "packer": self.packer_sha}
        self.drawn_again_for: dict[int, str] = {}
        self._draws = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="tiles")
        self._manifest_lock = threading.Lock()
        self._rows_lock = threading.Lock()
        self.started = time.monotonic()

    def _refuse_another_runs_folder(self) -> None:
        """A tile folder holds one run. THE BREAKAGE THIS PREVENTS: `--tiles-root` names a folder by the run's start
        hour, so a second run started at the same hour (a 60 km global and a 3 km region, both from 00 UTC) would be
        drawn into the first one's folder, hour by hour over its files, and the globe would show a mix of the two."""

        self._held_name = None
        try:
            held = json.loads((self.out / "manifest.json").read_text(encoding="utf-8")).get("run") or {}
        except (OSError, ValueError):
            return
        mine = self.run_id or f"hex-{self.index.get('case')}"
        start = str(self.index.get("simulation_start") or "").replace("_", "T")
        if held.get("id") not in (None, mine) or (held.get("start") and start and held["start"] != start + "Z"):
            raise sr.StoreError(
                f"{self.out} holds the tiles of another run ({held.get('id')}, start {held.get('start')}); this one is "
                f"{mine}, start {start}Z. One folder holds one run: name another with --out")
        # The same run again: it keeps the name it was given (a second command without --run-name once renamed it).
        self._held_name = held.get("name")

    def close(self) -> None:
        # Each hour's lane went when its hour ended; another worker's lanes on this folder are its own.
        self._draws.shutdown(wait=True)

    # The mesh's cell centres ------------------------------------------------------------------------------------
    def _centres_why(self, asked: bool) -> str | None:
        """Why this folder gets no cell centres, or ``None`` when it does."""

        if self.cells_path is None:
            return "the tiles are not drawn from the mesh's cells"
        if not asked:
            return "not asked (--no-cell-centres)"
        if (self.store / CELL_FILE).is_file():
            return None
        mesh_path = (self.index.get("mesh") or {}).get("path")
        if not (mesh_path and Path(mesh_path).is_file()):
            return f"the store holds no {CELL_FILE} and the mesh the index names is not on this machine ({mesh_path})"
        return None

    def _install_centres(self) -> None:
        """``cells.wcc`` beside the manifest, whole or not at all: the store's own file, else made from the mesh the
        index names; left alone when the folder already holds it in the version the writer makes from that mesh (one
        of a lower version, the store's or the folder's, is written again from the mesh). One that cannot be written leaves the tiles whole
        (the receipt names the cause), except under ``--centre-read``, whose tiles are not deep enough without it."""

        target = self.out / CELL_FILE
        own = self.store / CELL_FILE
        mesh = self.index.get("mesh") or {}
        mesh_path = Path(mesh["path"]) if mesh.get("path") and Path(mesh["path"]).is_file() else None
        t0 = time.monotonic()
        try:
            # The version the writer makes from this mesh now (none known without the mesh): a file of a lower one,
            # the store's own or the folder's, was written by an older writer and is written again from the mesh.
            # THE BREAKAGE THIS PREVENTS (18Z cycle, 26 Nov 2026): the cell file gained the dual triangles (version 3)
            # and a folder tiled before kept its version 2 file, and the tiles drawn beside it, until someone
            # remembered to retile it by hand.
            want = _writer_version(mesh_path)
            own_version = mesh_centres.file_version(own) if own.is_file() else None
            held = mesh_centres.file_version(target, mesh.get("cells"))
            if own.is_file() and (want is None or (own_version or 0) >= want):
                if not _same_file(own, target):
                    tmp = self.out / f".{CELL_FILE}.{os.getpid()}.{threading.get_ident()}.tmp"
                    shutil.copyfile(own, tmp)
                    os.replace(tmp, target)
                centres = {"file": str(target), "from": "the store's own", "bytes": target.stat().st_size}
            elif held is not None and (want is None or held >= want):
                centres = {"file": str(target), "from": "already in the folder", "bytes": target.stat().st_size}
            else:
                centres = dict(mesh_centres.write_centres(mesh_path, target))
                centres["from"] = "made from the mesh the index names" + (
                    f" (the store's own is version {own_version}; the writer makes {want})" if own.is_file() else "")
            centres["version"] = mesh_centres.file_version(target)
        except Exception as error:  # noqa: BLE001 -- the tiles are whole without it; the receipt names the cause
            if self.centre_read:
                raise sr.StoreError(f"the cell centres could not be written ({type(error).__name__}: {error}), and "
                                    "--centre-read tiles are not deep enough to be drawn without them") from None
            self.centres = {"file": None, "why": f"{type(error).__name__}: {error}"}
            return
        centres["seconds"] = round(time.monotonic() - t0, 1)
        self.centres = centres

    # What the store holds --------------------------------------------------------------------------------------
    def _slots(self, name: str) -> list[int]:
        try:
            saved = json.loads((self.store / name / "import.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return [int(s) for s in saved.get("stored_slots") or []]

    def stored_hours(self) -> list[int]:
        """The hours every view of the store holds, as each view's saved import says now."""

        sets = [set(self._slots(name)) for name in self.names]
        return sorted(set.intersection(*sets)) if sets else []

    def prepare(self, *, again: bool = False) -> list[str]:
        """The products to tile, checked on every view before anything is drawn. ``again`` asks the renderer anew: a
        run that is still arriving gains products as their windows close (1 h rain at F001, 6 h rain at F006), and
        each hour is drawn with what the store can draw when it arrives, as a finished run's hours are.
        THE BREAKAGE THIS PREVENTS (60 km and 3 km live replays, 25 Nov 2026): the list was taken once, at the first
        hour, and a followed run never got its windowed products (57 products against the finished run's 63)."""

        if self.slugs is not None and not again:
            return self.slugs
        rows_by_view: dict[str, dict] = {}
        planes_by_view: dict[str, set] = {}
        for name in self.names:
            root = self.store / name
            if not (root / "import.json").is_file():
                raise sr.StoreError(f"the store's {name} view holds no hour yet ({root}/import.json is absent)")
            work = self.state / f"catalog-{os.getpid()}-{threading.get_ident()}-{name}"
            try:
                # The renderer with its tile writer on wants its tile folder named even to list its products.
                rows_by_view[name] = sr.catalog(self.exe, root, work, heavy=self.heavy,
                                                env=dict(self.env, RW_TILES_DIR=str(work)))
            finally:
                shutil.rmtree(work, ignore_errors=True)
            planes_by_view[name] = set(sr.view_contents(root)["planes"])
        if self.products_asked in (None, "", "table"):
            slugs = table_products(rows_by_view, planes_by_view, heavy=self.heavy)
        else:
            slugs = []
            for name in self.names:
                try:
                    slugs.extend(sr.checked_products(self.products_asked, rows_by_view[name], planes_by_view[name],
                                                     name, heavy=self.heavy))
                except sr.StoreError as error:
                    if self.profile is None:
                        raise
                    # The profile's row names a product this renderer cannot draw here: refused by its name and the
                    # profile's, before anything is drawn.
                    raise sr.StoreError(f"globe profile {self.profile['name']}: {error}"
                                        + (f" (the profile needs {self.profile['needs']})"
                                           if self.profile.get("needs") else "")) from None
            slugs = list(dict.fromkeys(slugs))
        if not slugs:
            raise sr.StoreError("no product is drawable on every view of the store")
        self.slugs = slugs
        return slugs

    def hour_key(self, hour: int) -> str:
        """What an hour's tiles are drawn from, as one word: the renderer, the products, the cells and levels, and
        each view's stored hour (its file's size and time). An hour whose marker carries this word is not drawn
        again."""

        stored = {}
        for name in self.names:
            found = sr._run_manifest(self.store / name)
            frame = found[0].parent / f"f{hour:03d}.rws" if found else None
            if frame is not None and frame.is_file():
                stat = frame.stat()
                stored[name] = [stat.st_size, stat.st_mtime_ns]
        # The products as they were asked for, not as the renderer listed them that day: an hour drawn while the run
        # was arriving, with the products drawable then, is the same hour a finished run's command would draw.
        doc = {"renderer": self.renderer_sha, "products": self.products_asked or "table", "heavy": self.heavy,
               "cells": self.cells_path is not None, "remap": self.remap,
               "levels": {k: list(v) for k, v in self.levels.items()}, "store_hour": stored}
        if self.leave_out_blank:
            # Only a profile that leaves blank fills out changes the word: every other folder's hours stay current.
            doc["leave_out_blank_fills"] = True
        return hashlib.sha256(json.dumps(doc, sort_keys=True).encode("utf-8")).hexdigest()[:24]

    def older_writer(self, marker: dict) -> str | None:
        """Why an hour whose marker this is was made by an older writer than this command's, or ``None``: an older
        tile format, an older mesh-cells format, a cell file of another version than the folder now holds, or another
        packer. A marker written before the stamp is read as format 1, beside the cell file the folder held when this
        command started, by an unknown packer (not counted). THE BREAKAGE THIS PREVENTS (18Z cycle, 26 Nov 2026): when
        the cell file format changed, nothing redrew a folder's hours, and a retile had to be remembered."""

        # An unstamped hour in a folder that held no cell file when this command started was drawn by another worker
        # of the older code while this one runs (or before any cell file existed): nothing says it is older, and the
        # tiles do not read the cell file, so it is taken as current. THE BREAKAGE THIS PREVENTS (18Z retile, 26 Nov
        # 2026): a follow started on an empty folder redrew every hour a finished-run command of the older code had
        # drawn beside it, for nothing.
        before = self.cell_file_before if self.cell_file_before is not None else self.format["cellFile"]
        held = {"tiles": 1, "meshCells": self.format["meshCells"], "cellFile": before, "packer": None}
        held.update(marker.get("format") or {})
        why = []
        if held["tiles"] != TILES_FORMAT:
            why.append(f"tile format {held['tiles']}, the writer's is {TILES_FORMAT}")
        if held["meshCells"] != self.format["meshCells"]:
            why.append(f"mesh cells {held['meshCells']}, the writer reads {self.format['meshCells']}")
        if self.format["cellFile"] is not None and held["cellFile"] != self.format["cellFile"]:
            why.append(f"{CELL_FILE} version {held['cellFile'] or 'none'}, the writer makes {self.format['cellFile']}")
        if held["packer"] is not None and self.format["packer"] is not None and held["packer"] != self.format["packer"]:
            why.append("another rw_wxtiles packed it")
        return "; ".join(why) or None

    def is_current(self, hour: int, marker: dict | None) -> bool:
        """Whether the hour this marker names is whole from the same store hour, products, renderer and writer."""

        return (marker is not None and marker.get("key") == self.hour_key(hour)
                and self.older_writer(marker) is None)

    def note_older_writer(self, hours: list[int]) -> str | None:
        """The one line that says this folder was made by an older writer and is being made again, or ``None``; the
        hours it names are drawn again (and named in the receipt)."""

        whole = self.whole()
        older = {h: why for h in hours if h in whole and (why := self.older_writer(whole[h]))}
        rewritten = (self.centres.get("file") and self.cell_file_before is not None
                     and self.cell_file_before != self.centres.get("version"))
        if not older and not rewritten:
            return None
        self.drawn_again_for.update(older)
        parts = []
        if rewritten:
            parts.append(f"{CELL_FILE} version {self.cell_file_before} rewritten as version {self.centres['version']}")
        if older:
            reasons = sorted(set(older.values()))
            parts.append(f"{len(older)} hours made by an older writer ({reasons[0]}"
                         + (f", and {len(reasons) - 1} other reasons" if len(reasons) > 1 else "")
                         + ") drawn again, each hour whole before it is listed")
        line = f"TILES {self.out}: " + "; ".join(parts)
        print(line, flush=True)
        return line

    # The hours that are whole ----------------------------------------------------------------------------------
    def whole(self) -> dict[int, dict]:
        """Every hour that has a marker, with it."""

        out: dict[int, dict] = {}
        folder = self.out / HOURS_FOLDER
        for path in sorted(folder.glob("[0-9][0-9][0-9]*.json")) if folder.is_dir() else []:
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if doc.get("schema") == HOUR_SCHEMA and isinstance(doc.get("hour"), int) and doc.get("whole") is True:
                out[doc["hour"]] = doc
        return out

    def run_complete(self, given_up=()) -> bool:
        """Whether this folder holds the whole run: every hour the store holds is whole here, none was given up, and
        every hour the forecast wrote (the index's ``forecast.hours_on_disk``, when the keep recorded it) is in the
        store. THE BREAKAGE THIS PREVENTS (globe-keep values check, 27 Nov 2026): a keep killed at 3 of 7 hours, then
        ``woof hex globe``, wrote ``complete=true`` over 3 hours of a 7-hour run."""

        stored = set(self.stored_hours())
        if given_up or not stored <= set(self.whole()):
            return False
        on_disk = {int(h) for h in (self.index.get("forecast") or {}).get("hours_on_disk") or ()}
        return on_disk <= stored

    def run_block(self) -> dict:
        index = self.index
        start = index.get("simulation_start") or ""
        mesh = index.get("mesh") or {}
        run = {"schema": MANIFEST_RUN_SCHEMA, "id": self.run_id or f"hex-{index.get('case')}",
               "name": self.run_name or self._held_name or index.get("label") or index.get("case"),
               "start": start.replace("_", "T") + "Z" if start else None, "route": "hex", "routeName": "Hex mesh",
               "meshCells": self.cells_path is not None,
               "cellValues": ("cells" if self.remap == "cells" else "interpolated") if self.cells_path is not None
               else None}
        if self.centres.get("file"):
            run["cells"] = CELL_FILE
        if mesh.get("cells"):
            run["mesh"] = {"cells": int(mesh["cells"]),
                           "finestKm": round(float(mesh["finest_km"]), 3) if mesh.get("finest_km") else None,
                           "backgroundKm": round(float(mesh["background_km"]), 3) if mesh.get("background_km")
                           else None}
        forecast = index.get("forecast") or {}
        if forecast.get("hours_on_disk"):
            run["forecastHours"] = int(max(forecast["hours_on_disk"]))
        if self.default_layer:
            # The layer a page opens this run on (a product slug); a page that does not read it opens as before.
            run["defaultLayer"] = self.default_layer
        run["complete"] = bool(self.complete)
        return run

    def write_manifest(self) -> dict | None:
        """The manifest, from the markers: exactly the hours that are whole. Written last, by rename, and only when
        it would differ, so a page reads it again only when something arrived."""

        with self._manifest_lock, sr._held_lock(self.state / "manifest.lock"):
            whole = self.whole()
            path = self.out / "manifest.json"
            if not whole and not path.is_file():
                return None
            planes: dict[str, dict] = {}
            products: dict[str, dict] = {}
            pyramid = None
            total = 0
            for hour in sorted(whole):
                doc = whole[hour]
                pyramid = doc.get("pyramid") or pyramid
                for plane, row in (doc.get("planes") or {}).items():
                    into = planes.setdefault(plane, {"levels": set(), "bgEnd": {}, "bytes": {}, "marks": False})
                    for key in ("kind", "blend", "delta", "style"):
                        into[key] = row.get(key)
                    into["levels"].update(row.get("levels") or [])
                    into["bgEnd"][str(hour)] = row.get("bgEnd")
                    into["bytes"][str(hour)] = row.get("bytes")
                    into["marks"] = into["marks"] or bool(row.get("marks"))
                    total += int(row.get("bytes") or 0)
                for row in doc.get("products") or []:
                    if isinstance(row, dict) and row.get("slug"):
                        products[row["slug"]] = row
            hours = sorted(h for h, doc in whole.items() if doc.get("planes"))
            manifest = {
                "schema": MANIFEST_SCHEMA, "run": self.run_block(), "hours": hours,
                # The marker a page honours: with it, an hour is shown only when it is listed here.
                "hoursWhole": hours,
                "pyramid": pyramid or _PYRAMID,
                "planes": {plane: {"kind": row.get("kind"), "blend": row.get("blend"), "delta": row.get("delta"),
                                   "style": row.get("style"), "levels": sorted(row["levels"]), "bgEnd": row["bgEnd"],
                                   "bytes": row["bytes"], "marks": row["marks"]}
                           for plane, row in sorted(planes.items())},
                "products": [products[k] for k in sorted(products)],
                "bytes": total,
                # The native levels (woof hex levels, --levels), only when the folder holds their index.
                **levels_pointer(self.out),
            }
            text = json.dumps(manifest)
            try:
                same = path.read_text(encoding="utf-8") == text
            except OSError:
                same = False
            if not same:
                render_door.atomic_write_text(path, text)
            return manifest

    # One hour ----------------------------------------------------------------------------------------------------
    def _stale(self, claim: Path) -> bool:
        try:
            owner = json.loads((claim / "owner.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # A claim is given its owner at once: one without it for a minute was left by a worker that died there.
            try:
                return time.time() - claim.stat().st_mtime > 60.0
            except OSError:
                return True
        if owner.get("host") == socket.gethostname() and not sr._alive(owner.get("pid")):
            return True
        return time.time() - float(owner.get("started") or 0.0) > CLAIM_STALE_SECONDS

    def _claim(self, hour: int) -> bool:
        """This hour for this worker alone (a folder made by ``mkdir``, which one worker only can make). A claim left
        by a worker that is gone is taken over."""

        claim = self.state / "claims" / f"f{hour:03d}"
        for _ in range(2):
            try:
                claim.mkdir()
            except FileExistsError:
                if not self._stale(claim):
                    return False
                gone = claim.with_name(f"{claim.name}.stale-{os.getpid()}-{time.monotonic_ns()}")
                try:
                    os.replace(claim, gone)
                except OSError:
                    return False
                shutil.rmtree(gone, ignore_errors=True)
                continue
            (claim / "owner.json").write_text(json.dumps({"host": socket.gethostname(), "pid": os.getpid(),
                                                          "started": time.time()}), encoding="utf-8")
            return True
        return False

    def _release(self, hour: int) -> None:
        shutil.rmtree(self.state / "claims" / f"f{hour:03d}", ignore_errors=True)

    def reader_boxes(self) -> dict | None:
        """The store's reader rule for the packer (``rw_wxtiles pack --inside``): the views of the store's first level
        (the windows a globe or a box is cut into), each with the box it is read in, coarsest first. A texel two of
        them wrote takes the code of the view that reads its place (the last whose box holds it), not the later one's
        margin. ``None`` for a store of one such view, or one whose views name no boxes.
        THE BREAKAGE THIS PREVENTS (values check of the globe chart rows, 27 Nov 2026): the 20 km globe's eight views
        each hold four points of margin, made with one-sided stencils; packed later over earlier, 0.35 degree strips
        along every seam showed them (sea-level pressure 6.3 hPa off, 500 hPa vorticity 21e-5 s-1 off)."""

        first = self.levels[self.names[0]]
        views = [{"name": v["name"], "inside": [float(x) for x in v["inside"]]} for v in self.views
                 if self.levels[v["name"]] == first and len(v.get("inside") or ()) == 4]
        return {"rule": READER_RULE, "views": views} if len(views) >= 2 else None

    def _draw_view(self, view: dict, hour: int, lane: Path) -> dict:
        name = view["name"]
        first, last = self.levels[name]
        root = self.store / name
        raw = lane / "raw" / name
        slots = self._slots(name)
        t0 = time.monotonic()
        row = {"view": name, "hour": hour, "levels": [first, last], "rc": None, "failed": [], "skipped": []}
        if hour not in slots:
            row["failed"] = [f"the store's {name} view does not hold F{hour:03d}"]
            row["seconds"] = 0.0
            return row
        command = [str(self.exe), "--store-root", str(root), "--from-import", str(root / "import.json"),
                   "--out-dir", str(raw), "--products", ",".join(self.slugs or ()),
                   "--frames", str(slots.index(hour)), "--width", "1400", "--height", "1000"]
        if self.heavy:
            command.append("--heavy")
        run_env = dict(self.env, RW_TILES_DIR=str(lane), RW_TILES_DOMAIN=f"{name}:{first}-{last}",
                       RW_TILES_SLUGS=",".join(self.slugs or ()), RAYON_NUM_THREADS=str(self.threads))
        result = subprocess.run(command, capture_output=True, text=True, errors="replace", env=run_env)
        (self.state / "log" / f"{name}-f{hour:03d}.log").write_text((result.stdout or "") + (result.stderr or ""),
                                                                    encoding="utf-8")
        shutil.rmtree(raw, ignore_errors=True)
        row["rc"] = result.returncode
        row["failed"] = [line[7:] for line in (result.stderr or "").splitlines() if line.startswith("FAILED")]
        row["skipped"] = [line[8:] for line in (result.stdout or "").splitlines() if line.startswith("SKIPPED ")]
        # A fill this view coded in another colour ladder than the plane's style (rw-wxtiles sink.rs
        # say_another_ladder): the page reads its tiles in the style's ladder. Named in the receipt, never silent.
        row["ladder_differs"] = [line.split("\t", 1)[1].replace("\t", " ") for line in (result.stderr or "").splitlines()
                                 if line.startswith("WXTILES_LADDER\t")]
        cell_lines = [json.loads(line.split("\t", 1)[1]) for line in (result.stderr or "").splitlines()
                      if line.startswith("WXTILES_CELLS\t")]
        if cell_lines:
            row["cells"] = cell_lines[0]["cells"]
        if result.returncode != 0 and not row["failed"]:
            tail = [line for line in (result.stderr or "").splitlines() if line.strip()]
            row["failed"] = [f"rw_wrfbatch exited {result.returncode}: {tail[-1] if tail else 'no stderr'}"]
        row["seconds"] = round(time.monotonic() - t0, 2)
        return row

    def _log_rows(self, rows: list[dict]) -> None:
        with self._rows_lock, open(self.state / "draws.jsonl", "a", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True) + "\n")

    def tile_hour(self, hour: int, *, again: bool = False) -> dict:
        """Make one hour whole in the folder: claim it, draw every view (a view that failed once more), join them,
        move its files in, write its marker, then the manifest. ``state`` is ``whole``, ``failed`` (nothing of the
        hour is in the folder or the manifest), ``claimed`` (another worker has it) or ``held`` (it is whole already,
        from this same store hour, products and renderer, and ``again`` was not asked)."""

        if not self._claim(hour):
            return {"hour": hour, "state": "claimed"}
        try:
            return self._tile_claimed(hour, again)
        finally:
            self._release(hour)

    def _tile_claimed(self, hour: int, again: bool) -> dict:
        started = time.monotonic()
        hhh = f"{hour:03d}"
        marker_path = self.out / HOURS_FOLDER / f"{hhh}.json"
        before = self.whole().get(hour)
        if before is not None and not again and self.is_current(hour, before):
            # Another worker made it whole between this one's look and its claim.
            return {"hour": hour, "state": "held"}
        drawn_before = marker_path.is_file()
        if before is not None:
            # An hour drawn again leaves the manifest before any file of it is touched: its marker first says it is
            # not whole (from then on no worker lists it), then the manifest is written without it. Its files stay
            # as they are until the new ones are joined, so a reader of either manifest finds whole files.
            render_door.atomic_write_text(marker_path, json.dumps(
                dict(before, whole=False, drawing_again_since_utc=_utc_now()), sort_keys=True))
            self.write_manifest()

        def give_back() -> None:
            # Nothing of the new drawing entered the folder: the hour as it was is whole, and is listed again.
            if before is not None:
                render_door.atomic_write_text(marker_path, json.dumps(before, sort_keys=True))
                self.write_manifest()
        lane = self.state / "lanes" / f"f{hhh}"
        shutil.rmtree(lane, ignore_errors=True)
        lane.mkdir(parents=True)
        try:
            # Every hour reads the texel maps the first one built (rw-wxtiles keeps them under <lane>/_maps).
            os.symlink(self.state / "maps", lane / "_maps", target_is_directory=True)
        except OSError:
            pass  # a host without links: this hour builds its own maps
        rows = list(self._draws.map(lambda view: self._draw_view(view, hour, lane), self.views))
        redrawn = []
        for k, row in enumerate(rows):
            if row["failed"]:
                again = self._draw_view(self.views[k], hour, lane)
                again["first_try"] = row["failed"]
                rows[k] = again
                redrawn.append(row["view"])
        draw_s = round(time.monotonic() - started, 2)
        self._log_rows(rows)
        result = {"hour": hour, "state": "failed", "redrawn": redrawn, "draw_seconds": draw_s,
                  "cells_per_view": {r["view"]: r["cells"] for r in rows if r.get("cells")},
                  "skipped": sorted({line for r in rows for line in r["skipped"]}),
                  "ladder_differs": sorted({line for r in rows for line in r.get("ladder_differs") or ()})}
        bad = [r for r in rows if r["failed"]]
        if bad:
            result["failed"] = [f"{r['view']} f{hhh}: {'; '.join(r['failed'])}" for r in bad]
            result["seconds"] = round(time.monotonic() - started, 2)
            if not self.keep_work:
                shutil.rmtree(lane, ignore_errors=True)
            give_back()
            return result
        # A plane-hour the coarsest view (the whole Earth, or the whole domain) did not write is not packed, and is
        # named. One a finer view did not write is packed from the views that did, and named: the renderer writes no
        # part where a plane has no value anywhere on a view, and the views beneath it hold "no value" there too.
        # Every view's draw has succeeded by here, so a part is never missing because it was lost. (A windowed
        # product before its window closes writes on no view, so there is nothing of it to pack.)
        # THE BREAKAGE THIS PREVENTS (Colorado 3 km run, 25 Nov 2026): ten 850 hPa products left the whole globe at
        # every hour because 850 hPa is under the ground everywhere on the 2.7 km view over the Rockies.
        not_packed: list[str] = []
        partial: list[str] = []
        parts = lane / "parts"
        for plane_dir in sorted(parts.iterdir()) if parts.is_dir() else []:
            for hour_dir in sorted(plane_dir.iterdir()):
                missing = [n for n in self.names if not (hour_dir / f"{n}.part").is_file()]
                if self.names[0] in missing:
                    not_packed.append(f"{plane_dir.name} f{hour_dir.name}: not written on {', '.join(missing)}")
                    shutil.rmtree(hour_dir)
                elif missing:
                    partial.append(f"{plane_dir.name} f{hour_dir.name}: no value on {', '.join(missing)}")
            if not any(plane_dir.iterdir()):
                plane_dir.rmdir()
        lane_manifest: dict = {"planes": {}, "products": [], "pyramid": _PYRAMID}
        t_pack = time.monotonic()
        if parts.is_dir() and any(parts.iterdir()):
            (lane / "run.json").write_text(json.dumps(self.run_block()), encoding="utf-8")
            # The packer's own rule: every plane-hour needs the first view's part; a view named with "?" may lack it.
            grids = ",".join([self.names[0], *(f"{name}?" for name in self.names[1:])])
            # Every core this job may use: the packer packs the hour's plane-hours side by side (one rw_wxtiles pack
            # on one core took a 10-view hour 44 s, more than its ten draws together; profile, 27 Nov 2026).
            inside = self.reader_boxes()
            extra: list[str] = []
            if inside is not None and packer_reads_inside(self.packer):
                (lane / "inside.json").write_text(json.dumps(inside), encoding="utf-8")
                extra = ["--inside", str(lane / "inside.json")]
            elif inside is not None and not self._inside_told:
                self._inside_told = True
                print(f"woof hex tiles: {self.packer} predates the reading-view pack (rw_wxtiles pack --inside), so "
                      f"where two of this store's {len(inside['views'])} views overlap the later view's margin is "
                      "packed; seam strips along the windows' edges are possible", flush=True)
            packed = subprocess.run([str(self.packer), "pack", "--root", str(lane), "--grids", grids,
                                     "--run-json", str(lane / "run.json"), *extra], capture_output=True, text=True,
                                    errors="replace", env=dict(os.environ, RAYON_NUM_THREADS=str(self.cores)))
            (self.state / "log" / f"pack-f{hhh}.log").write_text((packed.stdout or "") + (packed.stderr or ""),
                                                                encoding="utf-8")
            if packed.returncode != 0:
                tail = [line for line in (packed.stderr or packed.stdout or "").splitlines() if line.strip()]
                result["failed"] = [f"f{hhh}: rw_wxtiles pack exited {packed.returncode}: "
                                    f"{tail[-1] if tail else 'no output'}"]
                result["seconds"] = round(time.monotonic() - started, 2)
                if not self.keep_work:
                    shutil.rmtree(lane, ignore_errors=True)
                give_back()
                return result
            lane_manifest = json.loads((lane / "manifest.json").read_text(encoding="utf-8"))
        left_blank = self._leave_out_blank_fills(lane, hour, lane_manifest) if self.leave_out_blank else []
        result["left_out_blank"] = left_blank
        if len(self.names) > 1:
            one_title_for_every_view(lane, lane_manifest)
        pack_s = round(time.monotonic() - t_pack, 2)
        # This hour's rows of the lane's manifest (the packer keys an hour as its number).
        planes = {}
        for plane, row in (lane_manifest.get("planes") or {}).items():
            size = (row.get("bytes") or {}).get(str(hour))
            if size is None:
                continue
            planes[plane] = {"kind": row.get("kind"), "blend": row.get("blend"), "delta": row.get("delta"),
                             "style": row.get("style"), "levels": row.get("levels") or [],
                             "bgEnd": (row.get("bgEnd") or {}).get(str(hour)), "bytes": size,
                             "marks": bool(row.get("marks"))}
        across_hours: list[str] = []
        files = self._install(lane, hhh, replace_style=drawn_before, ladders=across_hours)
        result["ladder_differs"] = result.get("ladder_differs", []) + across_hours
        for plane in sorted(set((before or {}).get("planes") or ()) - set(planes)):
            # A plane this hour had and has no more is taken away with its marks.
            for path in (self.out / "planes" / plane / f"{hhh}.wpk", self.out / "marks" / plane / f"{hhh}.json",
                         self.out / "marks" / plane / f"{hhh}.json.gz"):
                path.unlink(missing_ok=True)
        marker = {"schema": HOUR_SCHEMA, "hour": hour, "whole": True, "key": self.hour_key(hour),
                  "format": dict(self.format), "planes": planes,
                  "products": lane_manifest.get("products") or [], "pyramid": lane_manifest.get("pyramid") or _PYRAMID,
                  "bytes": sum(int(row["bytes"]) for row in planes.values()), "files": files, "views": self.names,
                  "redrawn": redrawn, "not_packed": not_packed, "packed_without_a_view": partial,
                  **({"left_out_blank": left_blank} if left_blank else {}),
                  "draw_seconds": draw_s, "pack_seconds": pack_s,
                  "seconds": round(time.monotonic() - started, 2), "written_utc": _utc_now()}
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        render_door.atomic_write_text(marker_path, json.dumps(marker, sort_keys=True))
        self.write_manifest()
        if not self.keep_work:
            shutil.rmtree(lane, ignore_errors=True)
        result.update(state="whole", planes=len(planes), bytes=marker["bytes"], files=files, not_packed=not_packed,
                      pack_seconds=pack_s, seconds=marker["seconds"])
        return result

    def _leave_out_blank_fills(self, lane: Path, hour: int, lane_manifest: dict) -> list[str]:
        """A product whose fill is one code over the whole Earth at this hour (reflectivity and rain at a cold start's
        first hour: nothing above the threshold anywhere) is left out of the hour, with the planes no other product of
        the hour draws; the product starts at its first hour with a value. Only for a profile that asks
        (``leave_out_blank_fills``); named in the hour's marker and the receipt. THE BREAKAGE THIS PREVENTS (20 km
        globe demo, 27 Nov 2026): the hour-0 reflectivity and rain planes were packed as one code everywhere, and the
        publish gate (and the hand check before it) refuses a blank listed fill, so hour 0 was drawn again by hand
        without them."""

        from . import globe_check

        planes = lane_manifest.get("planes") or {}
        products = lane_manifest.get("products") or []
        blank: dict[str, str] = {}
        for row in products:
            fill = (row.get("planes") or {}).get("fill")
            path = lane / "planes" / str(fill) / f"{hour:03d}.wpk"
            if not fill or str(hour) not in ((planes.get(fill) or {}).get("bytes") or {}) or not path.is_file():
                continue
            decoded = globe_check.decode_plane(str(path), planes[fill].get("delta") or "word", level0_only=True)
            if decoded.get("ok") and decoded["distinct0"] < 2:
                blank[row["slug"]] = fill
        if not blank:
            return []

        def named(row: dict) -> set[str]:
            p = row.get("planes") or {}
            return {x for x in [p.get("fill"), p.get("wind"), *(p.get("contours") or [])] if x}

        kept = [row for row in products if row.get("slug") not in blank]
        still = set().union(*(named(row) for row in kept)) if kept else set()
        gone = set().union(*(named(row) for row in products if row.get("slug") in blank)) - still
        for plane in gone:
            (planes.get(plane) or {}).get("bytes", {}).pop(str(hour), None)
            for path in (lane / "planes" / plane / f"{hour:03d}.wpk", lane / "marks" / plane / f"{hour:03d}.json",
                         lane / "marks" / plane / f"{hour:03d}.json.gz"):
                path.unlink(missing_ok=True)
        lane_manifest["products"] = kept
        return [f"{slug} f{hour:03d}: its fill {fill} is one code over the whole Earth (no value at this hour)"
                for slug, fill in sorted(blank.items())]

    def _install(self, lane: Path, hhh: str, *, replace_style: bool, ladders: list | None = None) -> int:
        """The lane's files of this hour into the folder, each by rename (a reader sees a file whole or not at all).
        A plane's style is put there once; an hour drawn again brings its own."""

        moved = 0
        style = lane / "style"
        ladders = [] if ladders is None else ladders
        for source in sorted(style.glob("*.json")) if style.is_dir() else []:
            target = self.out / "style" / source.name
            if replace_style or not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(source, target)
            elif _ladder(source) != _ladder(target):
                # This hour's fill was coded in another ladder than the style the folder serves for every hour.
                ladders.append(f"{source.stem} f{hhh}: coded {_ladder_text(source)}, the folder's style "
                               f"{_ladder_text(target)}")
        for sub, names in (("marks", (f"{hhh}.json", f"{hhh}.json.gz")), ("planes", (f"{hhh}.wpk",))):
            base = lane / sub
            for plane_dir in sorted(base.iterdir()) if base.is_dir() else []:
                for name in names:
                    source = plane_dir / name
                    if source.is_file():
                        target = self.out / sub / plane_dir.name / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(source, target)
                        moved += 1
        receipts = lane / "receipts"
        for source in sorted(receipts.glob("*.jsonl")) if receipts.is_dir() else []:
            with open(self.state / f"writer-{source.name}", "a", encoding="utf-8") as stream:
                stream.write(source.read_text(encoding="utf-8", errors="replace"))
        return moved

    def tile_hours(self, wanted: list[int], *, again: bool = False) -> tuple[dict[int, dict], list[int]]:
        """Make ``wanted`` whole: an hour whose marker says it was drawn from the same store hour, products and
        renderer is left as it is (unless ``again``). Returns each drawn hour's result, and the hours left."""

        whole = self.whole()
        todo = [h for h in wanted if again or not self.is_current(h, whole.get(h))]
        left = [h for h in wanted if h not in todo]
        results: dict[int, dict] = {}
        if todo:
            # The first hour alone: it builds each view's texel map once (kept under .tiles/maps); every later hour
            # reads it.
            results[todo[0]] = self.tile_hour(todo[0], again=again)
            rest = todo[1:]
            if rest:
                at_once = max(1, min(len(rest), -(-self.workers // max(1, len(self.views)))))
                with ThreadPoolExecutor(max_workers=at_once, thread_name_prefix="tile-hours") as pool:
                    for hour, result in zip(rest, pool.map(lambda h: self.tile_hour(h, again=again), rest)):
                        results[hour] = result
        left += sorted(h for h, result in results.items() if result["state"] == "held")
        return results, sorted(left)

    def receipt(self, wanted: list[int], results: dict[int, dict], left: list[int], extra: dict | None = None) -> dict:
        manifest = self.write_manifest() or {}
        whole = self.whole()
        failed = [line for h in sorted(results) for line in results[h].get("failed") or ()
                  if results[h]["state"] == "failed"]
        per_hour = [{"hour": h, "bytes": whole[h].get("bytes"), "files": whole[h].get("files"),
                     "planes": len(whole[h].get("planes") or {}), "seconds": whole[h].get("seconds"),
                     "draw_seconds": whole[h].get("draw_seconds"), "pack_seconds": whole[h].get("pack_seconds"),
                     "redrawn": whole[h].get("redrawn") or []} for h in sorted(whole)]
        cells_per_view: dict[str, dict] = {}
        for result in results.values():
            cells_per_view.update(result.get("cells_per_view") or {})
        summary = {
            "schema": RECEIPT_SCHEMA, "store": str(self.store), "out": str(self.out), "run": manifest.get("run"),
            "cells": {"file": str(self.cells_path) if self.cells_path else None, "from": self.cells_from,
                      "store_remap": self.remap},
            "cell_centres": self.centres, "centre_read": self.centre_read,
            "cell_file_before": self.cell_file_before, "format": self.format,
            "drawn_again_older_writer": {str(h): why for h, why in sorted(self.drawn_again_for.items())},
            "levels": {k: list(v) for k, v in self.levels.items()},
            "fine_views": sorted(fine_views(self.index["plan"])),
            "products": self.slugs or [], "hours": wanted,
            "hours_whole": sorted(whole), "hours_drawn": sorted(h for h, r in results.items() if r["state"] == "whole"),
            "hours_left_as_they_were": left,
            "hours_claimed_elsewhere": sorted(h for h, r in results.items() if r["state"] == "claimed"),
            "view_hours": len(results) * len(self.views), "failed": failed,
            "redrawn": [f"{view} f{h:03d}" for h in sorted(results) for view in results[h].get("redrawn") or ()],
            "not_packed": [line for h in sorted(whole) for line in whole[h].get("not_packed") or ()],
            "packed_without_a_view": [line for h in sorted(whole)
                                      for line in whole[h].get("packed_without_a_view") or ()],
            "skipped": sorted({line for r in results.values() for line in r.get("skipped") or ()}),
            "left_out_blank": [line for h in sorted(whole) for line in whole[h].get("left_out_blank") or ()],
            "ladder_differs": sorted({line for r in results.values() for line in r.get("ladder_differs") or ()}),
            "planes": len(manifest.get("planes") or {}), "bytes": manifest.get("bytes"),
            "per_hour": per_hour,
            "draw_seconds": round(sum(float(r.get("draw_seconds") or 0.0) for r in results.values()), 1),
            "pack_seconds": round(sum(float(r.get("pack_seconds") or 0.0) for r in results.values()), 1),
            "seconds": round(time.monotonic() - self.started, 1),
            "workers": self.workers, "threads_per_draw": self.threads, "cells_per_view": cells_per_view,
            "renderer": str(self.exe), "renderer_sha256": self.renderer_sha, "tiles_exe": str(self.packer),
            "done_utc": _utc_now(),
        }
        if extra:
            summary.update(extra)
        sr._write_json(self.state / RECEIPT_FILE, summary)
        return summary


# ------------------------------------------------------------------------------------------------- the commands


def tile_store(store: Path, *, out: Path, products: str | None = None, hours: str = "all", heavy: bool = False,
               renderer_exe: str | None = None, tiles_exe: str | None = None, basemap_dir: str | None = None,
               cpu_threads: int | None = None, threads_per_draw: int = THREADS_PER_DRAW, cells: bool = True,
               run_id: str | None = None, run_name: str | None = None, keep_work: bool = False,
                 default_layer: str | None = None,
               again: bool = False, cell_centres: bool = True, centre_read: bool = False,
               profile: str | None = None) -> dict:
    """Tile ``products`` (default: the renderer's table, see :func:`table_products`) for ``hours`` of the kept store
    into ``out`` (``manifest.json``, ``style/``, ``planes/``, ``marks/``, ``hours/``, and for a hex mesh ``cells.wcc``,
    the cell centres the page draws exact cell edges with; the receipt is ``.tiles/TILES.json``). An hour already
    whole there from the same store hour is left as it is. ``centre_read`` (experimental) writes the fine areas only
    as deep as a page reading each cell at its centre needs."""

    job = TileJob(store, out=out, products=products, heavy=heavy, renderer_exe=renderer_exe, tiles_exe=tiles_exe,
                  basemap_dir=basemap_dir, cpu_threads=cpu_threads, threads_per_draw=threads_per_draw, cells=cells,
                  run_id=run_id, run_name=run_name, keep_work=keep_work, cell_centres=cell_centres, default_layer=default_layer,
                  centre_read=centre_read, profile=profile)
    try:
        job.prepare()
        stored = job.stored_hours()
        wanted = sr._parse_hours(hours, stored)
        # A folder made by an older writer (cell file, mesh cells, tile format, packer) is made again, every hour it
        # holds, without being asked; one already current is left alone.
        job.note_older_writer(sorted(set(job.whole()) | set(wanted)))
        held_older = [h for h in job.drawn_again_for if h not in wanted and h in stored]
        if held_older:
            wanted = sorted(set(wanted) | set(held_older))
        results, left = job.tile_hours(wanted, again=again)
        # Every hour the store holds is whole here, and the store holds every hour the forecast wrote.
        job.complete = job.run_complete()
        return job.receipt(wanted, results, left)
    finally:
        job.close()


#: How often a tile follow looks at the store's index for a new hour (seconds): the keeper writes the index the moment
#: an hour is in every view, so a new hour is drawn within this of it.
STORE_LOOK_SECONDS = 2.0


def _index_stamp(store: Path) -> tuple | None:
    try:
        st = (Path(store) / "index.json").stat()
        return (st.st_mtime_ns, st.st_size, st.st_ino)
    except OSError:
        return None


def wait_for_store(store: Path, longest: float, *, keeper=None) -> bool:
    """Until the store's index changes (the keeper wrote an hour, or the forecast's end), the keeper ends, or
    ``longest`` seconds pass; whether the index changed. THE BREAKAGE THIS PREVENTS (profile, 27 Nov 2026): the tile
    follow slept a fixed 30 s between looks, so an hour kept just after a look waited up to 30 s (15 s on average) to
    be drawn, every hour of a live run."""

    before = _index_stamp(store)
    until = time.monotonic() + max(0.0, longest)
    while True:
        left = until - time.monotonic()
        if left <= 0:
            return False
        time.sleep(min(STORE_LOOK_SECONDS, left))
        if _index_stamp(store) != before:
            return True
        if keeper is not None and keeper.poll() is not None:
            return False


def follow_store(store: Path, *, out: Path, products: str | None = None, heavy: bool = False,
                 renderer_exe: str | None = None, tiles_exe: str | None = None, basemap_dir: str | None = None,
                 cpu_threads: int | None = None, threads_per_draw: int = THREADS_PER_DRAW, cells: bool = True,
                 run_id: str | None = None, run_name: str | None = None, keep_work: bool = False,
                 default_layer: str | None = None,
                 poll_seconds: float = 30.0, until_hour: int | None = None,
                 stop_after_idle_seconds: float = 6 * 3600.0, keeper=None, cell_centres: bool = True,
                 centre_read: bool = False, profile: str | None = None) -> dict:
    """Tile each hour of a store that is still being kept, as it arrives: an hour is drawn once every view of the
    store holds it, and appears in the manifest once it is whole. Ends when the store's index says the forecast has
    ended (or ``keeper``, the process keeping the store, has ended) and every hour the store holds is whole here or
    named as not drawn; at ``until_hour``; or when no hour has come for ``stop_after_idle_seconds``."""

    job = TileJob(store, out=out, products=products, heavy=heavy, renderer_exe=renderer_exe, tiles_exe=tiles_exe,
                  basemap_dir=basemap_dir, cpu_threads=cpu_threads, threads_per_draw=threads_per_draw, cells=cells,
                  run_id=run_id, run_name=run_name, keep_work=keep_work, cell_centres=cell_centres, default_layer=default_layer,
                  centre_read=centre_read, profile=profile)
    results: dict[int, dict] = {}
    tries: dict[int, int] = {}
    given_up: dict[int, str] = {}
    last_change = time.monotonic()
    waiting_said = False
    why = "the forecast ended"
    try:
        # A folder made by an older writer is made again as its hours are reached, the same as a finished run's.
        job.note_older_writer(sorted(job.whole()))
        while True:
            # Whether the store is still growing is read before its hours: once it has ended, the hours read next are
            # all of them.
            keeper_ended = keeper is not None and keeper.poll() is not None
            try:
                job.index = sr.read_index(job.store)
            except sr.StoreError:
                pass  # the keeper is writing it: the last one read stands
            ended = keeper_ended or (job.index.get("forecast") or {}).get("state") in ("completed", "died")
            stored = job.stored_hours()
            if not stored and not waiting_said:
                print(f"TILES follow: waiting for the first hour every view of {job.store} holds", flush=True)
                waiting_said = True
            whole = job.whole()
            todo = [h for h in stored if (h not in whole or job.older_writer(whole[h])) and h not in given_up
                    and (until_hour is None or h <= until_hour)]
            if todo:
                job.prepare(again=True)
            for hour in todo:
                result = job.tile_hour(hour)
                results[hour] = result
                if result["state"] == "whole":
                    last_change = time.monotonic()
                    print(f"TILES F{hour:03d} whole: planes={result['planes']} bytes={result['bytes']} "
                          f"seconds={result['seconds']}" + (f" redrawn={','.join(result['redrawn'])}"
                                                            if result["redrawn"] else ""), flush=True)
                elif result["state"] == "failed":
                    tries[hour] = tries.get(hour, 0) + 1
                    if tries[hour] >= FOLLOW_HOUR_TRIES:
                        given_up[hour] = "; ".join(result.get("failed") or ()) or "not drawn"
                        print(f"TILES F{hour:03d} not drawn after {FOLLOW_HOUR_TRIES} tries: {given_up[hour]}",
                              flush=True)
            whole = job.whole()
            if until_hour is not None and until_hour in whole:
                why = f"F{until_hour:03d} is whole"
                break
            if ended and all(h in whole or h in given_up for h in stored):
                break
            if time.monotonic() - last_change > stop_after_idle_seconds:
                why = f"no new hour for {stop_after_idle_seconds / 3600:.1f} h"
                print(f"TILES follow: {why}; stopping", flush=True)
                break
            wait_for_store(job.store, poll_seconds, keeper=keeper)
        # A follow stopped at --until-hour is the whole run too when that hour was the forecast's last: the index is
        # read once more for the forecast's end. THE BREAKAGE THIS PREVENTS (globe-keep values check, 27 Nov 2026):
        # `--follow --until-hour 6` on a 6-hour run wrote complete=false.
        try:
            job.index = sr.read_index(job.store)
        except sr.StoreError:
            pass
        forecast_over = (why == "the forecast ended"
                         or (job.index.get("forecast") or {}).get("state") in ("completed", "died")
                         or (keeper is not None and keeper.poll() is not None))
        job.complete = forecast_over and job.run_complete(given_up)
        stored = job.stored_hours()
        return job.receipt(stored, results, [h for h in stored if h not in results],
                           extra={"followed": True, "ended_because": why,
                                  "given_up": {str(h): reason for h, reason in sorted(given_up.items())}})
    finally:
        job.close()


def _print_summary(summary: dict) -> None:
    for line in summary["failed"]:
        print(f"TILES not drawn: {line}", flush=True)
    for line in summary["not_packed"]:
        print(f"TILES not packed: {line}", flush=True)
    if summary["packed_without_a_view"]:
        planes = sorted({line.split(" f", 1)[0] for line in summary["packed_without_a_view"]})
        print(f"TILES {len(summary['packed_without_a_view'])} plane-hours of {len(planes)} planes packed from the views "
              f"that hold a value (a finer view holds none): {', '.join(planes[:6])}"
              + (f" and {len(planes) - 6} more" if len(planes) > 6 else "") + "; listed in the receipt", flush=True)
    for line in summary["redrawn"]:
        print(f"TILES drawn twice (the first try failed): {line}", flush=True)
    for line in summary.get("left_out_blank") or ():
        print(f"TILES left out (the profile leaves blank fills out): {line}", flush=True)
    if summary.get("ladder_differs"):
        planes = sorted({line.split()[0] for line in summary["ladder_differs"]})
        print(f"TILES {len(summary['ladder_differs'])} fills coded in another colour ladder than the style the page "
              f"reads them in (the renderer fits these ladders to each grid's field): {', '.join(planes[:6])}"
              + (f" and {len(planes) - 6} more" if len(planes) > 6 else "") + "; listed in the receipt", flush=True)
    run = summary["run"] or {}
    drawn = [row for row in summary["per_hour"] if row["hour"] in summary["hours_drawn"]]
    per_hour = ""
    if drawn:
        per_hour = (f" bytes_per_hour={round(sum(int(r['bytes'] or 0) for r in drawn) / len(drawn))}"
                    f" seconds_per_hour={round(sum(float(r['seconds'] or 0.0) for r in drawn) / len(drawn), 1)}")
    print(f"TILES products={len(summary['products'])} hours_whole={sr._hours_text(summary['hours_whole'])} "
          f"drawn={len(summary['hours_drawn'])} left_as_they_were={len(summary['hours_left_as_they_were'])} "
          f"planes={summary['planes']} bytes={summary['bytes']}{per_hour} meshCells={str(run.get('meshCells')).lower()} "
          f"cellValues={run.get('cellValues')} cellCentres={run.get('cells') or 'none'} "
          f"complete={str(run.get('complete')).lower()} "
          f"levels={json.dumps(summary['levels'])} seconds={summary['seconds']} out={summary['out']}", flush=True)
    if run.get("meshCells") and not run.get("cells"):
        print(f"TILES no {CELL_FILE}: {summary['cell_centres'].get('why')}; the page draws texels, not cells to their "
              "outlines", flush=True)


def _job_kwargs(args) -> dict:
    return {"products": getattr(args, "products", None), "heavy": getattr(args, "heavy", False),
            "renderer_exe": getattr(args, "renderer_exe", None), "tiles_exe": getattr(args, "tiles_exe", None),
            "basemap_dir": getattr(args, "basemap_dir", None), "cpu_threads": getattr(args, "cpu_threads", None),
            "cells": not getattr(args, "no_cells", False), "run_id": getattr(args, "run_id", None),
            "run_name": getattr(args, "run_name", None), "keep_work": getattr(args, "keep_work", False),
            "default_layer": getattr(args, "default_layer", None),
            "cell_centres": not getattr(args, "no_cell_centres", False),
            "centre_read": bool(getattr(args, "centre_read", False)),
            "profile": getattr(args, "profile", None)}


def _ok(summary: dict) -> bool:
    """Every hour asked for is whole in the folder, whichever worker made it so."""

    return (not summary["failed"] and not summary.get("given_up")
            and set(summary["hours"]) <= set(summary["hours_whole"]))


def run_tiles(args) -> int:
    if getattr(args, "follow", False):
        summary = follow_store(Path(args.run), out=Path(args.out), until_hour=getattr(args, "until_hour", None),
                               poll_seconds=getattr(args, "poll_seconds", 30.0),
                               stop_after_idle_seconds=getattr(args, "idle_minutes", 360.0) * 60.0,
                               **_job_kwargs(args))
    else:
        summary = tile_store(Path(args.run), out=Path(args.out), hours=args.hours,
                             again=getattr(args, "again", False), **_job_kwargs(args))
    _print_summary(summary)
    from . import store_levels

    levels = store_levels.after_tiles(args, Path(args.out))
    return 0 if _ok(summary) and levels == 0 else 1


# ---------------------------------------------------------------------------------- a run to a globe, one command


def _store_arguments(argv: list[str]):
    """``woof hex store``'s own arguments, parsed by its own parser."""

    parser = argparse.ArgumentParser(prog="woof hex")
    commands = parser.add_subparsers(dest="command")
    sr.add_store_parsers(commands)
    return parser.parse_args(["store", *argv])


def _keeper_argv(args) -> list[str]:
    argv = [str(args.run)]
    for flag, value in (("--mesh", args.mesh), ("--init", args.init), ("--case", args.case),
                        ("--simulation-start", args.simulation_start), ("--store-out", args.store_out),
                        ("--remap", args.remap), ("--convert-exe", args.convert_exe),
                        ("--renderer-exe", args.renderer_exe), ("--cpu-threads", args.cpu_threads)):
        if value is not None:
            argv += [flag, str(value)]
    if args.heavy:
        argv.append("--heavy")
    if getattr(args, "record_all", False):
        argv.append("--record-all")
    if getattr(args, "keep_route", None):
        argv += ["--keep-route", args.keep_route]
    return argv


def forecast_folder(run: Path) -> Path:
    """The folder that holds a run's frames: ``run`` itself, or ``run/forecast`` when ``run`` is the run folder a door
    wrote (``woof hex global`` puts the frames, and ``meta/zgrid.nc``, under ``forecast/``).
    THE BREAKAGE THIS PREVENTS (60 km run from a wheel install, 27 Nov 2026): ``woof hex globe RUN`` on the run
    folder refused "holds no ... history.*.nc frame" while the frames sat one folder down."""

    if not _has_histories(run) and _has_histories(run / "forecast"):
        return run / "forecast"
    return run


def _has_histories(run: Path) -> bool:
    """Whether ``run`` is a forecast folder with history frames on disk (a store or case folder has none)."""

    from . import products_door as pd

    try:
        return bool(pd.discover_histories(Path(run)))
    except Exception:  # noqa: BLE001 -- a folder the door cannot read as a forecast is not one
        return False


def _out_folder(args, store: Path) -> Path:
    """The tile folder: ``--out``, or under ``--tiles-root`` the run's start as YYYYMMDDHH (the name the globe site
    lists a run by)."""

    if args.out:
        return Path(args.out)
    start = str(sr.read_index(store).get("simulation_start") or "")
    digits = "".join(ch for ch in start if ch.isdigit())[:10]
    if len(digits) != 10:
        raise sr.StoreError(f"--tiles-root names a run's folder by its start (YYYYMMDDHH) and the store's index gives "
                            f"{start!r}; name the folder with --out")
    return Path(args.tiles_root) / digits


def run_globe(args) -> int:
    """``woof hex globe RUN``: a hex run to a tile folder the globe site reads, in one command. A finished run: its
    store is kept if it has none yet, then every hour is tiled. ``--follow``: the store is kept and tiled hour by
    hour while the forecast runs."""

    if not args.out and not args.tiles_root:
        raise sr.StoreError("--out names the tile folder (or --tiles-root the folder of tile folders)")
    if getattr(args, "profile", None):
        # A profile that does not exist, or a row that is not whole, is refused before the keep, not after it.
        globe_profile(args.profile)
        if args.products:
            raise sr.StoreError(f"--profile {args.profile} names the products it draws; give --profile or "
                                "--products, not both")
    run = forecast_folder(Path(args.run))
    if run != Path(args.run):
        print(f"GLOBE {args.run} is a run folder: its frames are in {run}", flush=True)
        args.run = str(run)
    store_at = Path(args.store_out) if args.store_out else run
    # Every tool the globe needs is found before any work: the renderer and, beside it or on the ladder, the packer.
    # THE BREAKAGE THIS PREVENTS (globe-keep values check, 27 Nov 2026): a missing rw_wxtiles was found only after the
    # whole keep had run (24 s at 60 km), as a raw "[Errno 2] No such file or directory".

    def kept() -> Path | None:
        try:
            return sr.find_store(store_at)
        except sr.StoreError:
            return None

    renderer = None
    if not args.renderer_exe and kept() is not None:
        # The tiles draw with the renderer that wrote the store, as TileJob does.
        try:
            written = (sr.read_index(kept()).get("renderer") or {}).get("path")
        except sr.StoreError:
            written = None
        renderer = Path(written) if written and Path(written).is_file() else None
    if renderer is None:
        try:
            renderer = render_door.resolve_renderer_exe(args.renderer_exe)
        except render_door.RenderDoorError as error:
            raise sr.StoreError(str(error)) from None
    tiles_exe_for(renderer, getattr(args, "tiles_exe", None))

    started = time.monotonic()
    keep_s = None
    if not args.follow:
        store = kept()
        # The keep runs whenever the run has histories, a store or not: an hour already kept costs nothing (7 kept
        # hours, 0.9 s at 60 km), and a store a killed keep left short is finished. THE BREAKAGE THIS PREVENTS
        # (globe-keep values check, 27 Nov 2026): after a keep killed at 3 of 7 hours, `globe` saw a store, kept
        # nothing, tiled 3 hours and called the run complete.
        if store is None or _has_histories(run):
            print(f"GLOBE {run} holds no kept store: keeping it first" if store is None else
                  f"GLOBE keeping the hours of {run} its store does not hold yet", flush=True)
            keep = _store_arguments([*_keeper_argv(args), "--after-forecast"])
            try:
                status = sr.run_store(keep)
            except sr.StoreError as error:
                if store is None:
                    raise
                # A store of another build (its hours are kept as they are): it is tiled as it stands.
                print(f"GLOBE the store was not kept further ({error}); tiling what it holds", flush=True)
                status = 2
            store = kept()
            if store is None:
                raise sr.StoreError(f"woof hex store kept nothing from {run} (exit status {status})")
            if status != 0:
                print(f"GLOBE the store was kept with hours missing (exit status {status}); tiling what it holds",
                      flush=True)
            keep_s = round(time.monotonic() - started, 1)
        summary = tile_store(store, out=_out_folder(args, store), hours=args.hours, again=args.again,
                             **_job_kwargs(args))
    else:
        keeper = None
        # A run through the forecast door has its own keeper (it writes <RUN>/store.log); one started here beside it
        # would only do the same hours again.
        if not args.no_keep and not (run / "store.log").is_file():
            command = [sys.executable, "-m", "woof.hex.cli", "store", *_keeper_argv(args), "--follow"]
            for flag, value in (("--until-hour", args.until_hour), ("--forecast-pid", args.forecast_pid),
                                ("--forecast-done", args.forecast_done), ("--poll-seconds", args.poll_seconds)):
                if value is not None:
                    command += [flag, str(value)]
            keeper = subprocess.Popen(command)  # noqa: S603 -- this package's own door
            print(f"GLOBE keeping the store as hours arrive (process {keeper.pid})", flush=True)
        try:
            store = kept()
            waited = time.monotonic()
            while store is None:
                if keeper is not None and keeper.poll() is not None:
                    raise sr.StoreError(f"the store keeper ended (exit status {keeper.returncode}) with no store "
                                        f"under {store_at}")
                if keeper is None and time.monotonic() - waited > args.idle_minutes * 60.0:
                    raise sr.StoreError(f"no kept store appeared under {store_at} in {args.idle_minutes:g} minutes")
                time.sleep(min(10.0, args.poll_seconds))
                store = kept()
            summary = follow_store(store, out=_out_folder(args, store), until_hour=args.until_hour,
                                   poll_seconds=args.poll_seconds, stop_after_idle_seconds=args.idle_minutes * 60.0,
                                   keeper=keeper, **_job_kwargs(args))
        finally:
            if keeper is not None and keeper.poll() is None:
                # The tiles stopped first (--until-hour, or an error): the keeper started here ends with them.
                keeper.terminate()
                try:
                    keeper.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    keeper.kill()
    _print_summary(summary)
    run_block = summary["run"] or {}
    print(f"GLOBE {summary['out']}: {len(summary['hours_whole'])} hours whole, start {run_block.get('start')}, "
          f"{summary['bytes']} bytes" + (f", store kept in {keep_s} s" if keep_s is not None else "")
          + f", tiles in {summary['seconds']} s; the globe site lists it when the folder is <its tile folder>/"
          "<YYYYMMDDHH>", flush=True)
    from . import store_levels

    levels = store_levels.after_tiles(args, Path(summary["out"]))
    return 0 if _ok(summary) and levels == 0 else 1


def add_tile_arguments(parser) -> None:
    parser.add_argument("--tiles-exe", default=None, metavar="FILE",
                        help="rw_wxtiles (default: beside the renderer)")
    parser.add_argument("--cpu-threads", type=int, default=None,
                        help="cores to draw on (default: all this process may use); one renderer start takes "
                             f"{THREADS_PER_DRAW}")
    parser.add_argument("--no-cells", action="store_true",
                        help="draw a hex store's tiles bilinearly from its grids, as before (not cell for cell), "
                             f"with no {CELL_FILE}")
    parser.add_argument("--no-cell-centres", action="store_true",
                        help="do not write cells.wcc (the mesh's cell centres, named in the manifest as run.cells: "
                             "the page draws each cell to its own edge with it)")
    parser.add_argument("--centre-read", action="store_true",
                        help="experimental: write each fine area only down to the level whose texel is under 0.707 "
                             "of its smallest cell, which is all a page that reads each cell at its centre "
                             "(run.cells) needs; smaller tiles (about 40 %% of an hour's bytes saved on a mesh with "
                             "2 km areas), and blocks instead of hexagons on a page that does not read cells.wcc")
    parser.add_argument("--run-id", default=None, help="the manifest's run id (default hex-<case>)")
    parser.add_argument("--run-name", default=None, help="the manifest's run name (default the store's label)")
    parser.add_argument("--default-layer", default=None, metavar="SLUG",
                        help="the product a page opens this run on (the manifest's run.defaultLayer; default none, or "
                             "the profile's)")
    parser.add_argument("--profile", default=None, metavar="NAME",
                        help="a named globe product profile (data/globe-profiles.v1.json): draw exactly its products "
                             "and open the run on its default layer; globe-demo is the published 20 km demo set. "
                             "Default: none (the renderer's table, or --products)")
    parser.add_argument("--again", action="store_true",
                        help="draw again the hours that are already whole in the folder (default: an hour drawn from "
                             "the same store hour, products and renderer is left as it is)")
    parser.add_argument("--keep-work", action="store_true", help=argparse.SUPPRESS)


def _add_follow_arguments(parser) -> None:
    parser.add_argument("--until-hour", type=int, default=None, help="with --follow: stop once this hour is whole")
    parser.add_argument("--idle-minutes", type=float, default=360.0,
                        help="with --follow: stop when no new hour has come for this long (default 360)")
    parser.add_argument("--poll-seconds", type=float, default=30.0, help=argparse.SUPPRESS)


def add_tiles_parser(commands) -> None:
    parser = commands.add_parser(
        "tiles",
        help="draw a kept run's data tiles for the globe from its store alone, every product and hour, cell for "
             "cell on a hex mesh, each hour listed only once it is whole")
    parser.add_argument("run", metavar="RUN", help="the kept run: its store folder, case folder or forecast folder")
    parser.add_argument("--out", required=True, metavar="DIR",
                        help=f"the tile folder (manifest.json, {CELL_FILE}, style/, planes/, marks/, hours/), as the "
                             "site reads it")
    parser.add_argument("--products", default=None,
                        help="comma-separated slugs (default: every product of the renderer's table every view "
                             "draws; var:PLANE for a stored plane)")
    parser.add_argument("--hours", default="all", help="hours: all, 6, 0-12, f006,f012 (default all)")
    parser.add_argument("--follow", action="store_true",
                        help="tile each hour as the store gets it (a run whose store is still being kept), until the "
                             "store's index says the forecast ended")
    parser.add_argument("--heavy", action="store_true", help="allow the heavy products (the ECAPE family)")
    parser.add_argument("--renderer-exe", default=None, metavar="FILE",
                        help="rw_wrfbatch with the tile writer (default: the one that wrote the store)")
    parser.add_argument("--basemap-dir", default=None, metavar="DIR")
    add_tile_arguments(parser)
    _add_follow_arguments(parser)
    from . import store_levels

    store_levels.add_levels_arguments(parser)
    parser.set_defaults(handler=sr._guarded(run_tiles))


def add_globe_parser(commands) -> None:
    parser = commands.add_parser(
        "globe",
        help="a hex run to a globe in one command: keep its store if it has none, then draw its data tiles (cell for "
             "cell, with the mesh's cell file); --follow does both hour by hour while the forecast runs")
    parser.add_argument("run", metavar="RUN",
                        help="the forecast folder (the forecast door's --out), or a kept run: its store or case folder")
    parser.add_argument("--out", default=None, metavar="DIR", help="the tile folder, as the site reads it")
    parser.add_argument("--tiles-root", default=None, metavar="DIR",
                        help="in place of --out: the site's folder of tile folders; the run goes to DIR/<YYYYMMDDHH of "
                             "its start>, the name the site lists it by")
    parser.add_argument("--follow", action="store_true",
                        help="the forecast is still running: keep and tile each hour as it is written; an hour "
                             "appears on the globe once it is whole")
    parser.add_argument("--no-keep", action="store_true",
                        help="with --follow: the store is being kept by another process (the forecast door's own "
                             "keeper); only tile it")
    parser.add_argument("--mesh", default=None, metavar="FILE", help="the mesh's grid file, when the run's receipt "
                                                                      "does not name it")
    parser.add_argument("--init", default=None, metavar="FILE")
    parser.add_argument("--case", default=None)
    parser.add_argument("--simulation-start", default=None, metavar="YYYY-MM-DD_HH:MM:SS")
    parser.add_argument("--store-out", default=None, metavar="DIR",
                        help="the case folder to keep store/ in (default <RUN>/products/<case>)")
    parser.add_argument("--remap", default=None, choices=sr.STORE_REMAPS,
                        help="how a new store takes the mesh's fields: cells (the default: each cell's own value) or "
                             "product (interpolated)")
    parser.add_argument("--products", default=None,
                        help="comma-separated slugs (default: every product of the renderer's table every view draws)")
    parser.add_argument("--hours", default="all", help="without --follow: hours to tile (default all)")
    parser.add_argument("--heavy", action="store_true", help="allow the heavy products (the ECAPE family)")
    sr.add_keep_arguments(parser)
    parser.add_argument("--convert-exe", default=None, metavar="FILE")
    parser.add_argument("--renderer-exe", default=None, metavar="FILE")
    parser.add_argument("--basemap-dir", default=None, metavar="DIR")
    parser.add_argument("--forecast-pid", type=int, default=None, metavar="PID",
                        help="with --follow: the forecast's process; the follow ends once it has ended and its last "
                             "hour is whole")
    parser.add_argument("--forecast-done", default=None, metavar="FILE",
                        help="with --follow: the forecast has ended once FILE exists")
    add_tile_arguments(parser)
    _add_follow_arguments(parser)
    from . import store_levels

    store_levels.add_levels_arguments(parser)
    parser.set_defaults(handler=sr._guarded(run_globe))
