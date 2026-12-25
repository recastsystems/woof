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
   source than the largest box over the whole map does (:func:`inscribed_box`), or whichever of the two the
   source's map holds the real cut of (:func:`cut_for_source`), shrunk so that the cull's seven boundary rings, which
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
from .netcdf_lock import NETCDF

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
    unknown = set(block) - {"inside", "outside", "taper_km", "lid_taper_m", "keep_outside", "water_from", "about"}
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
    keep = block.get("keep_outside")
    if keep is not None and (not isinstance(keep, list) or not keep
                             or not all(isinstance(v, str) and v.strip() for v in keep)):
        raise BlendRefusal(f"source row {row.get('id')!r}: blend.keep_outside lists init field names (strings)")
    if block.get("water_from", "outside") not in WATER_FROM:
        raise BlendRefusal(f"source row {row.get('id')!r}: blend.water_from is 'outside' (default), 'inside' "
                           "or 'outside_all'")
    return block


#: The open-water surface an init carries: what a water cell's surface layer reads all run (sst_update off).
WATER_SURFACE_FIELDS = ("sst", "skintemp", "tmn", "tslb")
#: ``blend.water_from``: ``outside`` (default) gives INLAND open water the outside init's surface and leaves the ocean
#: blended; ``inside`` blends all water like every other field; ``outside_all`` gives every open-water cell, ocean
#: included, the outside init's surface (the 0.7.6 post-fix behaviour of 71279938, kept by name only).
WATER_FROM = ("outside", "inside", "outside_all")
#: The ground of a cell that only one half gives ice: it is taken whole from one half (:func:`ice_from_one_half`).
#: With its vegetation and soil types: an init gives ice its own (15 and 16), and the field blend leaves integers alone.
ICE_GROUND_FIELDS = WATER_SURFACE_FIELDS + (
    "xice", "seaice", "ice_thickness", "xland", "ivgtyp", "isltyp", "snow", "snowh", "snowc", "smois", "sh2o", "snoalb",
    "sfc_albbck", "vegfra")


def ocean_cells(water: np.ndarray, cells_on_edge: np.ndarray,
                open_boundary: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Which of the mesh's ``water`` cells are the ocean, told from inland water by connectivity.

    Water bodies are the connected components of the water cells, two cells joined when an edge of the mesh lies
    between them (``cellsOnEdge``, zero-based, the same adjacency as ``cellsOnCell``).  The ocean is the largest body
    on the mesh (on a global mesh the world ocean: the Gulf, the Atlantic and the Pacific are one body), and on a
    limited-area parent also every body that reaches the parent's own boundary rings (``open_boundary``): the
    Pacific and the Atlantic do not meet inside conus3km, and both go on past its edge.  Every other body (a lake, a
    reservoir, the Great Lakes, the Caspian, a lagoon the mesh shuts off from the sea) is inland.  Ice-covered water
    counts as water here, so sea ice never cuts the ocean in two."""

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    water = np.asarray(water, dtype=bool).reshape(-1)
    n = water.size
    pairs = np.asarray(cells_on_edge, dtype=np.int64).reshape(-1, 2)
    a, b = pairs[:, 0], pairs[:, 1]
    real = (a >= 0) & (b >= 0) & (a < n) & (b < n)
    a, b = a[real], b[real]
    wet = water[a] & water[b]
    a, b = a[wet], b[wet]
    graph = coo_matrix((np.ones(a.size, dtype=np.int8), (a, b)), shape=(n, n)).tocsr()
    _, label = connected_components(graph, directed=False)
    sizes = np.bincount(label[water], minlength=int(label.max()) + 1 if n else 0)
    bodies = np.flatnonzero(sizes)
    ocean_labels: set[int] = set()
    if bodies.size:
        ocean_labels.add(int(np.argmax(sizes)))
    if open_boundary is not None:
        edge = np.asarray(open_boundary, dtype=bool).reshape(-1)[:n] & water
        ocean_labels.update(int(v) for v in np.unique(label[edge]))
    ocean = water & np.isin(label, sorted(ocean_labels))
    return ocean, {"water_bodies": int(bodies.size), "ocean_bodies": len(ocean_labels),
                   "largest_body_cells": int(sizes.max()) if bodies.size else 0,
                   "water_cells": int(water.sum()), "ocean_cells": int(ocean.sum())}


def water_from_outside(outside: Path, target: Path, *, cells_on_edge: np.ndarray | None = None,
                       open_boundary: np.ndarray | None = None, mode: str = "outside") -> dict[str, Any]:
    """In place on ``target`` (a blend of ``outside``): inland open water takes ``outside``'s water surface.

    Open water: ``landmask`` 0 and no ice (``xice`` and ``seaice`` 0) in both files.  The fields are
    :data:`WATER_SURFACE_FIELDS`, on every level of each; land, ice and every other field keep the blend.
    ``mode="outside"`` (the default): only INLAND open water moves; the ocean (:func:`ocean_cells` over the parent's
    ``cells_on_edge``) keeps the blend, ``outside + w * (inside - outside)``, like every other field.
    ``mode="outside_all"``: every open-water cell moves, the ocean included.

    THE BREAKAGE THE OCEAN RULE FIXES (a coastal zoom globe 96 to 3 km, 600 km core,
    hrrr-gfs 2026-11-18 06Z): moving every open-water cell replaced the ocean too, so the start's sea surface was
    GFS's to 0.000 K in every weight bin, 0.38 K under HRRR where HRRR's weight is 1; NDBC 41010 read 26.80 C
    against 26.33 C in the start (HRRR 26.83) and 41113 23.10 C against 22.55 C (HRRR 23.09).  HRRR's ocean is
    its analysis of the sea; only its lake model was the defect below.

    THE BREAKAGE IT FIXES (hex-t2-night, zoom 96 to 3 km about 35.5N 97.5W, hrrr-gfs start 2026-12-08 06Z,
    convection_permitting): with HRRR's weight 1 over the core the blend took HRRR's lake surfaces, from HRRR's own
    lake model where HRRR resolves the lake (Tawakoni 293.8 K, Richland-Chambers 294.0, McGee Creek 293.0, Grand Lake
    290.6, Lewisville 290.9, where the region's streams ran 11-14 C) and, through the inside init's masked-skintemp
    search, from the nearest of those where it does not. The blend's core lakes reached 293.9 K, and against the
    USGS reservoir gauges at 06Z it stood +4.2 K at Hubbard Creek TX, +2.3 K at Cheney KS and +1.2 K at Maumelle AR,
    where the outside init from the fixed door (init_door.inland_water_pass) stood -1.0, -0.9 and -0.3 K.
    The outside init's water is the global source's own sea surface where it resolves the water and the lake value
    of the init door where it does not.  ``blend.water_from: inside`` in a row keeps the old blend.
    """
    from netCDF4 import Dataset

    if mode not in ("outside", "outside_all"):
        raise BlendRefusal(f"water_from_outside mode is 'outside' or 'outside_all', not {mode!r}")
    if mode == "outside" and cells_on_edge is None:
        raise BlendRefusal("inland water is told from the ocean on the parent mesh: pass its cells_on_edge")
    record: dict[str, Any] = {"water_from": mode, "applied": False}
    with NETCDF, Dataset(str(outside)) as source, Dataset(str(target), "r+") as out:
        source.set_auto_maskandscale(False)
        out.set_auto_maskandscale(False)
        if "landmask" not in out.variables or "landmask" not in source.variables:
            record["reason"] = "the inits carry no landmask"
            return record
        n = len(out.dimensions["nCells"])
        flat = lambda ds, name: np.asarray(ds[name][:]).reshape(-1)[:n]  # noqa: E731
        any_water = (flat(out, "landmask") == 0) & (flat(source, "landmask") == 0)
        water = any_water.copy()
        for ds in (source, out):
            for name in ("xice", "seaice"):
                if name in ds.variables:
                    water &= flat(ds, name) <= 0
        open_water = int(water.sum())
        if mode == "outside":
            ocean, bodies = ocean_cells(any_water, cells_on_edge, open_boundary)
            record.update(rule="inland open water takes the outside init's surface; the ocean keeps the blend",
                          ocean_cells_kept_blended=int((water & ocean).sum()), inland_cells=int((water & ~ocean).sum()),
                          **bodies)
            water &= ~ocean
        else:
            record.update(rule="every open-water cell, the ocean included, takes the outside init's surface")
        cells = np.flatnonzero(water)
        moved_any = np.zeros(cells.size, dtype=bool)
        moved: dict[str, Any] = {}
        for name in WATER_SURFACE_FIELDS:
            if name not in out.variables or name not in source.variables:
                continue
            var = out.variables[name]
            if var.dimensions != source.variables[name].dimensions or "nCells" not in var.dimensions:
                continue
            axis = var.dimensions.index("nCells")
            data = np.asarray(var[:])
            keep = np.asarray(source.variables[name][:])
            index = [slice(None)] * data.ndim
            index[axis] = cells
            index = tuple(index)
            change = np.abs(data[index].astype(np.float64) - keep[index])
            if not np.any(change):
                continue
            per_cell = np.moveaxis(change, axis, 0).reshape(cells.size, -1).max(axis=1)
            moved_any |= per_cell > 0
            moved[name] = {"cells": int(np.count_nonzero(per_cell)), "max_abs_change": float(change.max())}
            data[index] = keep[index]
            var[:] = data
    record.update(applied=True, open_water_cells=open_water, cells_moved=int(moved_any.sum()), fields_moved=moved)
    return record


def ice_from_one_half(outside: Path, inside: Path, target: Path, *, where: np.ndarray, weight: np.ndarray,
                      kept_outside=frozenset()) -> dict[str, Any]:
    """In place on ``target`` (the blend of the two): a cell that only one half gives ice takes its whole ground
    (:data:`ICE_GROUND_FIELDS`) from the half that weighs more, as its ``xland`` does already.

    THE BREAKAGE (12 km region round 42.5N 88W, hrrr-gfs 2026-12-20 18Z, rrfs_v2_dev): HRRR had ice on Lake Winnebago,
    GFS had none, and HRRR weighed less than half there. The blend averaged the ice fraction to 0.05 and 0.11 and left
    ``xland`` at water, and the forecast refused the start ("2 sea-ice column(s) carry xland 2"). Averaged, the lake's
    skin was a mix of ice and water too. ``where``: the parent's cell of each cell of the cut; ``weight``: the
    parent's cell weights."""
    from netCDF4 import Dataset

    record: dict[str, Any] = {"cells": 0}
    with NETCDF, Dataset(str(outside)) as first, Dataset(str(inside)) as second, Dataset(str(target), "r+") as out:
        for dataset in (first, second, out):
            dataset.set_auto_maskandscale(False)
        if "xland" not in first.variables or "xland" not in second.variables:
            return record
        flat = lambda dataset: np.asarray(dataset["xland"][:]).reshape(-1)  # noqa: E731
        part = np.flatnonzero((flat(first)[where] != flat(second)) & (weight[where] > 0.0))
        if not part.size:
            return record
        cells = np.asarray(where)[part]
        from_inside = weight[cells] >= 0.5
        moved = []
        for name in ICE_GROUND_FIELDS:
            if name in kept_outside or not all(name in dataset.variables for dataset in (first, second, out)):
                continue
            var = out.variables[name]
            if var.dimensions != second.variables[name].dimensions or "nCells" not in var.dimensions:
                continue
            axis = var.dimensions.index("nCells")
            data = np.moveaxis(np.asarray(var[:]), axis, 0)
            data[cells] = np.moveaxis(np.asarray(first.variables[name][:]), axis, 0)[cells]
            data[cells[from_inside]] = np.moveaxis(np.asarray(second.variables[name][:]), axis, 0)[part[from_inside]]
            var[:] = np.moveaxis(data, 0, axis)
            moved.append(name)
    record.update(cells=int(cells.size), from_inside=int(from_inside.sum()), fields=moved)
    return record


def ice_thickness_from_one_half(outside: Path, inside: Path, target: Path, *, where: np.ndarray, weight: np.ndarray,
                                kept_outside=frozenset()) -> int:
    """In place on ``target``: ice in both halves whose thickness only one half knows keeps that thickness; the cells.

    ``ice_thickness`` 0 on ice means the source has none (HRRR, RRFS), not thin ice. THE BREAKAGE: averaged in, GFS's
    0.5 m became 0.1 m at HRRR weight 0.8, and woof's sea ice started from it."""
    from netCDF4 import Dataset

    with NETCDF, Dataset(str(outside)) as first, Dataset(str(inside)) as second, Dataset(str(target), "r+") as out:
        for dataset in (first, second, out):
            dataset.set_auto_maskandscale(False)
        if "ice_thickness" in kept_outside or not all(name in dataset.variables for dataset in (first, second, out)
                                                      for name in ("ice_thickness", "xice")):
            return 0
        flat = lambda dataset, name: np.asarray(dataset[name][:]).reshape(-1)  # noqa: E731
        one, other = flat(first, "ice_thickness")[where], flat(second, "ice_thickness")
        part = np.flatnonzero((flat(first, "xice")[where] > 0) & (flat(second, "xice") > 0) & (weight[where] > 0.0)
                              & ((one > 0) != (other > 0)))
        if part.size:
            values = np.asarray(out["ice_thickness"][:])
            values.reshape(-1)[np.asarray(where)[part]] = np.maximum(one, other)[part]
            out["ice_thickness"][:] = values
    return int(part.size)


#: Cloud and precipitation a start program writes only when its source has them.  Absent means none in the air.
CLOUD_FIELDS = ("qc", "qr", "qi", "qs", "qg", "qh", "nc", "nr", "ni", "ns", "ng", "nh", "volg", "volh", "qir", "qib")
#: Rain drops per kg of rain when a start gives rain and no number: the 1.0 mm median volume size Thompson's scheme takes
#: at its entry, 3672**3 / (pi x 1000).
DROPS_PER_KG_OF_RAIN = 1.576e7


def cloud_only_inside(outside: Path, inside: Path, target: Path, names: Sequence[str], *, where: np.ndarray,
                      weight: np.ndarray, lid_m: Sequence[float] | None = None) -> dict[str, float]:
    """In place on ``target`` (the blend of the two): each of ``names`` (:data:`CLOUD_FIELDS`) that only the inside half
    holds comes in at the weight of every other field, against none in the outside half; its largest value by name.

    THE BREAKAGE (hrrr-gefs, 3 km over Oklahoma and Arkansas, 2026-12-23 06Z): GEFS posts cloud water alone, so its
    start holds no snow, graupel or ice, and the blend left out HRRR's: the storms started with 1.7 of 11.9 mm of cloud
    and rain, and 28 instead of 62 thousand km2 of echo over 20 dBZ, while the head of this file promises them.  A
    number the outside lacks is none there too: the forecast starts an absent field at zero, and its scheme sizes the
    drops itself.  Only in the taper the outside's rain brings that number along; the inside's few drops alone would make
    the mixed rain 2.5 mm large.  ``where``: the parent's cell of each cell of the cut; ``weight``: its cell weights."""
    from netCDF4 import Dataset

    record: dict[str, float] = {}
    with NETCDF, Dataset(str(outside)) as first, Dataset(str(inside)) as second, Dataset(str(target), "r+") as out:
        for dataset in (first, second, out):
            dataset.set_auto_maskandscale(False)
        take = [name for name in CLOUD_FIELDS if name in names and name not in out.variables
                and second.variables[name].dimensions[-2:] == ("nCells", "nVertLevels")]
        if not take:
            return record
        made = {}
        for name in take:       # every definition before the first value: a classic file is moved once, not per field
            source = second.variables[name]
            made[name] = out.createVariable(name, source.dtype, source.dimensions)
            made[name].setncatts({key: source.getncattr(key) for key in source.ncattrs() if key != "_FillValue"})
        share = weight[where][:, None]
        if lid_m is not None:
            zgrid = np.asarray(first.variables["zgrid"][:], dtype=np.float64)[where]
            share = share * lid_factor(0.5 * (zgrid[:, 1:] + zgrid[:, :-1]), lid_m)
        cells = len(out.dimensions["nCells"])
        for name in take:
            incoming = np.asarray(second.variables[name][:], dtype=np.float64)
            if not np.isfinite(incoming[..., weight[where] > 0.0, :]).all():
                raise BlendRefusal(f"the inside init's {name} is not finite where it is blended in")
            values = np.zeros((*incoming.shape[:-2], cells, incoming.shape[-1]), dtype=made[name].dtype)
            mixed = share * np.where(share > 0.0, incoming, 0.0)
            if name == "nr" and "qr" in first.variables:
                rain = np.maximum(np.asarray(first.variables["qr"][:], dtype=np.float64)[..., where, :], 0.0)
                mixed += np.where(share > 0.0, (1.0 - share) * rain * DROPS_PER_KG_OF_RAIN, 0.0)
            values[..., where, :] = mixed
            made[name][:] = values
            record[name] = float(np.max(np.abs(values))) if values.size else 0.0
    return record


#: The seam's wind change is solved until this share of the false flow is left.
SEAM_LEFT = 1e-3
#: The wind change grows from nothing at the outer rim of the blend to its full size where the weight reaches this.
SEAM_RIM = 0.1


def _solve_flat(points: np.ndarray, a: np.ndarray, b: np.ndarray, k: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """``x`` with ``sum over the edges of k (x_a - x_b) = rhs`` in every cell, to :data:`SEAM_LEFT` of ``rhs``, whose sum
    over each connected part is zero.  Conjugate gradients behind a multigrid cycle on ever larger cubes of cells
    (``points``, km), so the steps do not grow with the mesh."""
    from scipy.sparse import coo_matrix, csr_matrix

    n = len(rhs)
    matrix = coo_matrix((np.concatenate([k, k, -k, -k]), (np.concatenate([a, b, a, b]), np.concatenate([a, b, b, a]))),
                        shape=(n, n)).tocsr()

    def damping(of) -> np.ndarray:      # none for a cell, or a cube holding a whole part, that no edge leaves
        diagonal = of.diagonal()
        return 0.6 / np.where(diagonal > 1e-9 * diagonal.max(), diagonal, np.inf)

    levels, size = [], 2.0 * float(np.min(np.linalg.norm(points[a] - points[b], axis=1)))
    while matrix.shape[0] > 400:
        boxes = np.floor(points / size).astype(np.int64)
        _, first, group = np.unique(boxes, axis=0, return_index=True, return_inverse=True)
        size *= 2.0
        if len(first) > 0.7 * len(points):
            if size > 4.0e4:
                break
            continue
        up = csr_matrix((np.ones(len(points)), (np.arange(len(points)), group.reshape(-1))),
                        shape=(len(points), len(first)))
        levels.append((matrix, damping(matrix), up))
        matrix, points = (up.T @ matrix @ up).tocsr(), points[first]
    bottom = np.linalg.pinv(matrix.toarray(), hermitian=True) if matrix.shape[0] <= 4000 else None
    last = damping(matrix) if bottom is None else None

    def cycle(depth: int, right: np.ndarray) -> np.ndarray:
        if depth == len(levels):
            return bottom @ right if bottom is not None else last * right
        fine, damp, up = levels[depth]
        x = damp * right
        x += damp * (right - fine @ x)
        for _ in range(2 if depth else 1):       # twice on the smaller ones: cubes of cells alone converge slowly
            x += up @ cycle(depth + 1, up.T @ (right - fine @ x))
        x += damp * (right - fine @ x)
        return x + damp * (right - fine @ x)

    fine = levels[0][0] if levels else matrix
    x, residual, target = np.zeros(n), rhs.copy(), SEAM_LEFT * float(np.linalg.norm(rhs))
    direction, before = None, 1.0
    for _ in range(500):
        if np.linalg.norm(residual) <= target:
            break
        step = cycle(0, residual)
        now = float(residual @ step)
        direction = step if direction is None else step + (now / before) * direction
        pushed = fine @ direction
        length = now / float(direction @ pushed)
        x += length * direction
        residual -= length * pushed
        before = now
    return x


def still_the_seam(outside: Path, inside: Path, target: Path, *, cell_index: np.ndarray, edge_index: np.ndarray,
                   weight: np.ndarray, cells_on_edge: np.ndarray, lid_m: Sequence[float] | None = None) -> dict[str, Any]:
    """In place on ``target`` (the blend of the two): a small change of the wind where the blend has weight, so that
    each column of the seam gains or loses air as the two halves' own columns do, in the blend's shares.

    THE BREAKAGE (hrrr-gefs, 3 km over Oklahoma and Arkansas, 2026-12-23 06Z, run on the forecast's own dynamics): two
    winds mixed with a weight that slopes blow air together, 18 hPa an hour over 100 km where either half has 6.  That
    made a pressure wave of 1.3 hPa in the seam after 10 minutes and 1.0 hPa in the fine area after 15, 3.5 at most:
    as large as what two members differ by, for half an hour.

    The change is the slope of one flat field, so it adds no turning, the same at every height under the lid; no edge
    of a cell without weight is touched.  Over the outermost strip (:data:`SEAM_RIM`) it is eased in.  THE BREAKAGE THAT
    PREVENTS (the same start): the full slope up to the rim ended there in a step of up to 1.9 m/s from one cell to the
    next, a ring of false turning of up to 2.6e-4 per second, where the start's own wind turns 1.0e-4 (square mean).
    ``cell_index``/``edge_index``: the parent's element of each of the cut's."""
    from netCDF4 import Dataset
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    a, b = cells_on_edge[:, 0], cells_on_edge[:, 1]
    seam = (weight > 0.0) & (weight < 1.0)
    inner = (a >= 0) & (b >= 0)
    near = np.flatnonzero(inner & (seam[a] | seam[b]))              # every edge of a cell of the seam
    free = np.flatnonzero(inner & (weight[a] > 0.0) & (weight[b] > 0.0))
    if not near.size or not free.size:
        return {"applied": False, "reason": "the blend has no seam"}
    block = 200_000

    def rows(dataset, name, wanted):
        """The rows ``wanted`` (ascending) of a field, read block by block."""
        variable = dataset.variables[name]
        lead = (0,) if variable.dimensions[0] == "Time" else ()
        parts = []
        for start in range(0, variable.shape[len(lead)], block):
            low, high = np.searchsorted(wanted, [start, start + block])
            if high > low:
                parts.append(np.asarray(variable[(*lead, slice(start, start + block))])[wanted[low:high] - start])
        return np.concatenate(parts).astype(np.float64)

    def air(dataset, wanted):
        thick = np.diff(rows(dataset, "zgrid", wanted), axis=1)
        return rows(dataset, "rho", wanted) * (1.0 + rows(dataset, "qv", wanted)) * thick

    with NETCDF, Dataset(str(outside)) as first, Dataset(str(inside)) as second, Dataset(str(target), "r+") as out:
        for dataset in (first, second, out):
            dataset.set_auto_maskandscale(False)
        missing = [name for name in ("zgrid", "rho", "qv", "u") if name not in second.variables] + [
            name for name in ("zgrid", "rho", "qv", "u", "dvEdge", "dcEdge", "areaCell") if name not in first.variables]
        if missing:
            return {"applied": False, "reason": f"no {', '.join(sorted(set(missing)))} in the starts"}
        dv, dc, area = (np.asarray(first.variables[name][:], dtype=np.float64) for name in ("dvEdge", "dcEdge", "areaCell"))
        cells = np.unique(np.concatenate([a[near], b[near]]))
        ia, ib = np.searchsorted(cells, a[near]), np.searchsorted(cells, b[near])
        zgrid = rows(first, "zgrid", cells)
        share = weight[cells][:, None] * lid_factor(0.5 * (zgrid[:, 1:] + zgrid[:, :-1]), lid_m)
        cut_cell, cut_edge = np.full(len(weight), -1, dtype=np.int64), np.full(len(a), -1, dtype=np.int64)
        cut_cell[cell_index], cut_edge[edge_index] = np.arange(len(cell_index)), np.arange(len(edge_index))

        def gained(dataset, own_cells, own_edges):
            """Air into each of ``cells`` through the edges ``near``, by level, kg/s; none where the file has no cell."""
            has_cell, has_edge = own_cells >= 0, own_edges >= 0
            mass, wind = np.zeros(share.shape), np.zeros((len(near), share.shape[1]))
            order = np.argsort(own_cells[has_cell])
            mass[np.flatnonzero(has_cell)[order]] = air(dataset, own_cells[has_cell][order])
            order = np.argsort(own_edges[has_edge])
            wind[np.flatnonzero(has_edge)[order]] = rows(dataset, "u", own_edges[has_edge][order])
            flow = 0.5 * (mass[ia] + mass[ib]) * wind * dv[near][:, None]
            spread = coo_matrix((np.concatenate([np.full(len(near), -1.0), np.ones(len(near))]),
                                 (np.concatenate([ia, ib]), np.tile(np.arange(len(near)), 2))),
                                shape=(len(cells), len(near))).tocsr()
            return spread @ flow

        false = np.zeros(len(weight))
        false[cells] = (gained(out, cells, near) - share * gained(second, cut_cell[cells], cut_edge[near])
                        - (1.0 - share) * gained(first, cells, near)).sum(axis=1)
        false[~seam] = 0.0
        # One field for the whole height: how much air the change moves at each edge.
        column = np.zeros(len(weight))
        for start in range(0, len(weight), block):
            some = np.arange(start, min(start + block, len(weight)))
            if (weight[some] > 0.0).any():
                heights = np.asarray(first.variables["zgrid"][start:start + block], dtype=np.float64)
                column[some] = (air(out, some) * lid_factor(0.5 * (heights[:, 1:] + heights[:, :-1]), lid_m)).sum(axis=1)
        active = np.flatnonzero(weight > 0.0)
        ja, jb = np.searchsorted(active, a[free]), np.searchsorted(active, b[free])
        count, part = connected_components(coo_matrix((np.ones(len(free)), (ja, jb)), shape=(len(active),) * 2),
                                           directed=False)
        # Air is neither made nor lost by the change: what is left over in all is spread over the seam.
        spare = (area * weight * (1.0 - weight))[active]
        total = np.bincount(part, spare, count)
        left = np.bincount(part, false[active], count) / np.where(total > 0.0, total, 1.0)
        right = -(false[active] - spare * left[part])
        if not np.any(right):
            return {"applied": False, "reason": "the two halves blow alike in the seam"}
        points = _coordinates(first, "Cell")[active]
        points = points / np.linalg.norm(points, axis=1)[:, None] * EARTH_RADIUS_KM
        eased = np.clip(weight / SEAM_RIM, 0.0, 1.0)
        eased = np.maximum(0.5 * (eased[a[free]] + eased[b[free]]), 1e-6)
        push = eased * 0.5 * (column[a[free]] + column[b[free]]) * dv[free] / dc[free]
        x = _solve_flat(points, ja, jb, push, right)
        change = np.zeros(len(a))
        change[free] = eased * (x[jb] - x[ja]) / dc[free]
        after = false[active] + (np.bincount(ja, push * (x[ja] - x[jb]), len(active))
                                 + np.bincount(jb, push * (x[jb] - x[ja]), len(active)))
        wind = out.variables["u"]
        lead = (0,) if wind.dimensions[0] == "Time" else ()
        for start in range(0, len(a), block):
            some = np.arange(start, min(start + block, len(a)))
            touched = change[some] != 0.0
            if not touched.any():
                continue
            values = np.asarray(wind[(*lead, slice(start, start + block))])
            one = some[touched]
            factor = np.ones((1, 1))
            if lid_m is not None:
                ends = np.unique(np.concatenate([a[one], b[one]]))
                heights = rows(first, "zgrid", ends)
                factor = lid_factor(0.5 * (heights[:, 1:] + heights[:, :-1]), lid_m)
                factor = 0.5 * (factor[np.searchsorted(ends, a[one])] + factor[np.searchsorted(ends, b[one])])
            values[touched] = (values[touched].astype(np.float64) + change[one][:, None] * factor).astype(values.dtype)
            wind[(*lead, slice(start, start + block))] = values

    def rate(flow):         # hPa an hour, square mean over the seam
        here = seam[active]
        return round(float(np.sqrt(np.sum(flow[here] ** 2 / area[active][here]) / area[active][here].sum())
                           * 9.80616 * 36.0), 3)

    changed = change[free]
    return {"applied": True, "added_hpa_per_hour": rate(false[active]), "left_hpa_per_hour": rate(after),
            "wind_change_ms": {"largest": round(float(np.abs(changed).max()), 3),
                               "seam_rms": round(float(np.sqrt(np.mean(change[near] ** 2))), 3),
                               "full_weight_rms": round(float(np.sqrt(np.mean(
                                   change[free[(weight[a[free]] >= 1.0) & (weight[b[free]] >= 1.0)]] ** 2)))
                                   if ((weight[a[free]] >= 1.0) & (weight[b[free]] >= 1.0)).any() else 0.0, 3)}}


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

    def fitted(self, region: "StartRegion", taper_km: float, inset_deg: float,
               pull: Mapping[str, float] | None = None) -> dict[str, float] | None:
        """The box on the envelope's lattice, inside the native grid, that gives ``region`` the most blend weight
        (:func:`region_weight` of the box after its inset, and after ``pull``: degrees each side of the cut is
        expected to come in by for its rings, :func:`plan_cut` on the mesh).  None when no box reaches the region.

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
        pull = {side: float((pull or {}).get(side, 0.0)) for side in SIDES}
        shrink = np.array([inset_deg + pull["south"], -inset_deg - pull["north"],
                           inset_deg + pull["west"], -inset_deg - pull["east"]])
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
            scores = region_weight(candidates + shrink, region, taper_km)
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
        # (plan_cut moves a whole side in to its worst cell); with ``pull``, that much farther on each side.
        cos = math.cos(math.radians(min(89.0, max(abs(bounds["south"]), abs(bounds["north"])))))
        reach_lat = float(taper_km) / KM_PER_DEGREE + inset_deg
        reach_lon = float(taper_km) / (KM_PER_DEGREE * cos) + inset_deg

        def snap(value: float, origin: float, up: bool) -> float:
            steps = (value - origin) / spacing
            return origin + spacing * (math.ceil(steps - 1e-9) if up else math.floor(steps + 1e-9))

        box = (max(box[0], snap(bounds["south"] - reach_lat - pull["south"], envelope["south"], False)),
               min(box[1], snap(bounds["north"] + reach_lat + pull["north"], envelope["south"], True)),
               max(box[2], snap(bounds["west"] - reach_lon - pull["west"], envelope["west"], False)),
               min(box[3], snap(bounds["east"] + reach_lon + pull["east"], envelope["west"], True)))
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


def fitted_box(intermediate_row: str, region: StartRegion, taper_km: float, *, spacing_deg: float = 0.05,
               inset_deg: float = BOX_INSET_DEG, pull: Mapping[str, float] | None = None) -> dict[str, float] | None:
    """The box fitted to ``region`` (:meth:`_SourceMap.fitted`, after its inset, reaching ``pull`` farther on each
    side) whatever the whole-map box gives it; None when no box inside the map reaches the region.
    :func:`inscribed_box` takes the box with no pull only when it is better than the whole map's."""

    box = _SourceMap(intermediate_row, spacing_deg).fitted(region, float(taper_km), inset_deg, pull)
    if box is None:
        return None
    box = {"south": box["south"] + inset_deg, "north": box["north"] - inset_deg,
           "west": box["west"] + inset_deg, "east": box["east"] - inset_deg}
    if not (box["north"] > box["south"] and box["east"] > box["west"]):
        return None
    return {key: round(float(value), 6) for key, value in box.items()}


def _plan_weight(plan: Mapping[str, Any], region: StartRegion, taper_km: float) -> float:
    return float(region_weight(np.array([[plan["region_box"][side] for side in SIDES]]), region, taper_km)[0])


#: Times the fitted box is grown by its cut's ring pull-in before the door takes what it has.
FIT_ROUNDS = 6


def grown_fit(grid: Path, intermediate_row: str, region: StartRegion, taper_km: float,
              box: Mapping[str, float]) -> tuple[dict[str, float], dict[str, Any]]:
    """The fitted ``box`` and its plan, grown on this mesh until its cut gives ``region`` full weight, the map stops
    it, or it gives no more: each round the box reaches out by what :func:`plan_cut` pulled each side in by.

    THE BREAKAGE THIS CLOSES (the site's 96 -> 3 km zoom globe, 400 km core at 35.5N 97.5W, hrrr-gfs): the fitted box
    reached one taper (300 km) and its inset beyond the core, and the cut's seven rings and guard ring on the
    transition cells pulled each side in by 1.3 to 1.4 degrees, so the cut's south side sat 153 km from the core and
    the core's rim was inside the taper: 0.945 of the core's area-weighted blend weight on the box score, where a box
    set by hand (26-45N, 110-85W) gave the whole core full HRRR weight."""

    box = dict(box)
    plan = plan_cut(grid, box)
    weight = _plan_weight(plan, region, taper_km)
    for _ in range(FIT_ROUNDS):
        if weight >= 1.0 - 1e-9:
            break
        pull = {side: abs(float(box[side]) - float(plan["region_box"][side])) for side in SIDES}
        grown = fitted_box(intermediate_row, region, taper_km, pull=pull)
        if grown is None or grown == box:
            break
        try:
            grown_plan = plan_cut(grid, grown)
        except BlendRefusal:
            break
        grown_weight = _plan_weight(grown_plan, region, taper_km)
        if grown_weight <= weight + 1e-6:
            break
        box, plan, weight = grown, grown_plan, grown_weight
    return box, plan


def choose_cut(grid: Path, intermediate_row: str, region: StartRegion | None, taper_km: float
               ) -> tuple[dict[str, float], dict[str, Any], dict[str, Any] | None]:
    """The box a blended start cuts by and its cut plan (:func:`plan_cut`), with what was weighed.

    The box fitted to the region (:func:`inscribed_box`, grown on this mesh by :func:`grown_fit`) is planned beside
    the whole-map box, and each plan's region (the cut, its rings pulled in on the mesh) is scored by
    :func:`region_weight`; the fitted box is taken only when its cut gives the region more weight by more than 0.1 %.
    No region, or a fitted box that ties with the whole-map box: the whole-map box's plan, the cut every start had
    before, with the fitted box named beside it.  The door then cuts by the chosen box, or by the other one when the
    source's map does not hold the chosen box's real cut (:func:`cut_for_source`)."""

    whole = inscribed_box(intermediate_row)
    if region is None:
        return whole, plan_cut(grid, whole), None
    fitted = inscribed_box(intermediate_row, region=region, taper_km=taper_km)
    if fitted == whole:
        # A tie keeps the whole-map box; the fitted box stays beside it for the door, whose map may not hold the
        # whole-map box's cut (a zoom globe's coarse outer cells reach past the map's corner: cut_for_source).
        choice: dict[str, Any] = {"box": "whole map"}
        # It is grown on the mesh (grown_fit) only if the door comes to it.
        other = fitted_box(intermediate_row, region, taper_km)
        if other is not None and other != whole:
            choice["boxes"] = {"whole map": whole, "fitted": other}
        return whole, plan_cut(grid, whole), choice
    plans = {"whole map": (whole, plan_cut(grid, whole)),
             "fitted": grown_fit(grid, intermediate_row, region, taper_km, fitted)}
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

    with NETCDF, Dataset(str(grid)) as dataset:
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

    with NETCDF, Dataset(str(grid)) as dataset:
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


def _restore_sides(lat: np.ndarray, lon: np.ndarray, hops: np.ndarray, need: int, eps: float,
                   box: Mapping[str, float], out: dict[str, float]) -> None:
    # A corner can set the south limit even though moving the west
    # side also excludes it. Reconsider each moved side against the
    # other three, in sequence so two extensions cannot admit a bad
    # corner together. Preserve the old bounds if no cell is gained.
    for side, coord, sign in (("south", lat, 1), ("north", lat, -1),
                              ("west", lon, 1), ("east", lon, -1)):
        if out[side] == box[side]:
            continue
        strip = _in_box(lat, lon, {**out, side: box[side]}) & (sign * coord < sign * out[side])
        blocked = strip & (hops < need)
        limit = sign * box[side]
        if blocked.any():
            limit = float((sign * coord[blocked]).max()) + eps
        if np.any(sign * coord[strip] >= limit):
            out[side] = sign * limit


def cut_box(lat: np.ndarray, lon: np.ndarray, hops: np.ndarray, box: Mapping[str, float],
            need: int, *, recover_corners: bool = True) -> dict[str, float]:
    """``box`` with each side moved in until every cell inside it is at least ``need`` hops from the cells
    outside the original box. After the nearest-side cut, recover cells lost to redundant corner cuts."""

    lon = (np.asarray(lon) + 180.0) % 360.0 - 180.0
    out = dict(box)
    eps = 1e-4
    for _ in range(64):
        bad = _in_box(lat, lon, out) & (hops < need)
        if not bad.any():
            if recover_corners:
                _restore_sides(lat, lon, hops, need, eps, box, out)
            return {key: round(float(value), 6) for key, value in out.items()}
        bl, bo = lat[bad], lon[bad]
        cos = np.cos(np.radians(bl))
        gaps = np.stack([bl - out["south"], out["north"] - bl, (bo - out["west"]) * cos,
                         (out["east"] - bo) * cos])
        side = np.argmin(gaps, axis=0)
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

    with NETCDF, Dataset(str(path)) as dataset:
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


def plan_cut(grid: Path, box: Mapping[str, float], *, guard_rings: int = 1,
             recover_corners: bool = False) -> dict[str, Any]:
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
    region = cut_box(mesh["lat"], mesh["lon"], hops, box, need, recover_corners=recover_corners)
    cells = int(_in_box(mesh["lat"], mesh["lon"], region).sum())
    if cells == 0:
        raise BlendRefusal(f"no cell of {grid} lies in the inside source's box {dict(box)}")
    return {"region": {"kind": "lat_lon_box", "lat_deg": [region["south"], region["north"]],
                       "lon_deg": [region["west"], region["east"]]},
            "box": source_box, "region_box": region, "region_cells": cells, "parent_cells": int(outside.size),
            "parent_ring_cells": int(mesh["parent_rings"].sum())}


def decoder_box_fits(grid: Path, intermediate_row: str) -> bool:
    """Whether the intermediate door takes the cut ``grid``: the box it draws over the cut's cells and edges, with
    the decoder's stencil, lies inside the inside source's map.  Checked on the real cut, before static cuts or
    weather decoding, by each road's own rule.

    A geometric region and its marked seven rings can extend farther than the graph estimate on coarse cells.  The
    native road (HRRR) trims its box's margin where the source has no ground and refuses when the cut's own cells
    and edges leave the map; the packaged road (RRFS) refuses a box, margin included, outside the row's window.

    THE BREAKAGE THIS CLOSES (published 0.7.6, the site's 96 -> 3 km zoom globe, 400 km core at 35.5N 97.5W,
    hrrr-gfs 2026-12-08 06Z): the native road returned True here without checking, so the cut of the whole-map box
    went to the intermediate door, whose box over the cut's coarse outer cells and edges (24.5-50.7 N, 124.45-70.50
    W) leaves HRRR's grid past its south-east corner: rc 2 after the cut ("leaves hrrr's native grid on its east
    side and has no ground left to give there"), with no other box or guard ring tried.  Now the native road runs
    the door's own box, :func:`woof.hex.hrrr_intermediate.target_from_mesh`, on the cut.
    """
    from .packaged_intermediate import handles, coverage_window, source_table_row
    if not handles(intermediate_row):
        from .hrrr_intermediate import IntermediateRefusal, source_row, target_from_mesh

        try:
            target_from_mesh(grid, source_row(intermediate_row))
        except IntermediateRefusal:
            return False
        return True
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


#: Guard rings a cut is made with, the first and then the retries, when the door's box over it leaves the map.
GUARD_RINGS = (1, 3, 5, 7)


def cut_for_source(grid: Path, box: Mapping[str, float], plan: Mapping[str, Any], choice: Mapping[str, Any] | None,
                   intermediate_row: str, region_path: Path, cut_grid: Path, cull, *,
                   region: "StartRegion | None" = None, taper_km: float | None = None) -> dict[str, Any]:
    """The cut the inside source's intermediate door takes: the box :func:`choose_cut` chose, else the other box it
    weighed (a fitted box grown on the mesh first, :func:`grown_fit`, when ``region`` and ``taper_km`` are given),
    each first with one guard ring and then with more, until :func:`decoder_box_fits` passes on the real cut.
    ``cull(region_path)`` makes the cut at ``cut_grid`` and returns the cull's record.

    THE BREAKAGE THIS CLOSES (published 0.7.6, the site's 96 -> 3 km zoom globe, 400 km core at 35.5N 97.5W): the
    whole-map box and the box fitted to the core gave the core the same weight (1.000), the tie kept the whole-map
    box, and the cut of it reached HRRR's south-east corner on the coarse outer cells, so the door refused the start.
    The box fitted to the core lies well inside HRRR; the box the native grid holds is taken, the other is not tried
    with more guard rings first.  Where the chosen box's first cut fits (every start that built before), it is the
    only cut made, as before."""

    taken = (choice or {}).get("box", "whole map")
    candidates = [[taken, dict(box)]] + [[name, dict(other)] for name, other in
                                         ((choice or {}).get("boxes") or {}).items() if name != taken]
    attempts: list[dict[str, Any]] = []
    for guard in GUARD_RINGS:
        for entry in candidates:
            name = entry[0]
            if name == taken and guard == 1:
                candidate, here = entry[1], dict(plan)
            else:
                if guard == 1 and name == "fitted" and region is not None and taper_km:
                    # Reached only when the chosen box's cut does not fit: grow the fitted box on the mesh now.
                    entry[1], _ = grown_fit(grid, intermediate_row, region, float(taper_km), entry[1])
                candidate = entry[1]
                try:
                    here = plan_cut(grid, candidate, guard_rings=guard)
                except BlendRefusal as refusal:
                    attempts.append({"box": name, "guard_rings": guard, "refused": str(refusal)})
                    continue
            region_path.write_text(json.dumps(here["region"], indent=2) + "\n", encoding="utf-8")
            cut = cull(region_path)
            fits = decoder_box_fits(cut_grid, intermediate_row)
            attempts.append({"box": name, "guard_rings": guard, "decoder_box_fits": fits,
                             "seconds": cut.get("seconds"), "bytes": cut_grid.stat().st_size})
            if fits:
                if name != taken:
                    _log(f"the {taken} box's cut leaves {intermediate_row}'s map (the intermediate door's own box over "
                         f"its cells and edges); taking the {name} box, whose cut {intermediate_row} holds")
                return {"name": name, "box": candidate, "plan": here, "cut": cut, "attempts": attempts}
    raise BlendRefusal(f"{intermediate_row}'s map holds no cut of the {' or '.join(e[0] for e in candidates)} box with "
                       f"its decoder margin ({len(attempts)} cuts tried, guard rings {GUARD_RINGS})")


#: Blend weight below which a region gets none of the inside source: its start would be the outside source's alone.
NO_INSIDE_WEIGHT = 1e-3


def region_outside_refusal(region: StartRegion | None, grid: Path, intermediate_row: str, taper_km: float,
                           row_id: str, inside_id: str, outside_id: str) -> str | None:
    """Why a blend cannot start ``region`` (:func:`start_region` of ``grid``) from the inside source, read before
    anything is cut or fetched: no box inside the source's map gives the region any blend weight.  None when some
    box does, or when the mesh has no region (a uniform globe takes the whole-map box).

    THE BREAKAGE THIS PREVENTS: a zoom globe whose core lies outside HRRR's grid, started ``--source hrrr-gfs`` by
    name, was cut by the whole-map box far from its core; the door either refused on the cut's geometry (an edge of
    HRRR's grid, saying nothing about the core) or built a "blend" whose core is GFS alone."""

    if region is None:
        return None
    box = inscribed_box(intermediate_row, region=region, taper_km=taper_km)
    weight = float(region_weight(np.array([[box[side] for side in SIDES]]), region, taper_km)[0])
    if weight > NO_INSIDE_WEIGHT:
        return None
    bounds = {key: round(value, 2) for key, value in region.bounds().items()}
    return (f"{row_id}: the {region.kind} of {grid} ({bounds}) lies outside {inside_id}'s map ({intermediate_row}'s "
            f"native grid): the best box inside that map, {box}, gives it a blend weight of {weight:.3f}, so "
            f"the start would be {outside_id} alone there. Start it from {outside_id} by name, or put the core inside "
            f"{inside_id}'s map")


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
    with NETCDF, Dataset(str(path)) as dataset:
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
                   only_inside, categorical, keep_outside=frozenset(), kept_outside=None,
                   step=lambda name: None) -> dict[str, np.ndarray]:
    """The netCDF4 route's checks, weights and per-variable decisions, with the reads and writes at the cut's
    elements only, on ``workers`` threads (see :func:`blend_inits`).  Returns the cell, edge and vertex weights."""

    from netCDF4 import Dataset

    out_table, out_records, in_table, in_records = classic
    kept_outside = [] if kept_outside is None else kept_outside
    fields: list[_BlendField] = []
    with NETCDF, Dataset(str(outside)) as parent, Dataset(str(inside)) as cut:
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
            if name in keep_outside:
                kept_outside.append(name)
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
                route: str = "auto", keep_outside: Sequence[str] = (), water_from: str = "inside") -> dict[str, Any]:
    """Write ``out``: ``outside`` with ``w * (inside - outside)`` added on every float field the two share.

    ``water_from="outside"`` then gives inland open water the outside init's water surface and leaves the ocean
    blended (:func:`water_from_outside`, receipt ``water``); ``"outside_all"`` gives every open-water cell the
    outside's; the door passes the row's ``blend.water_from``, default outside.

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
    ``route="netcdf4"`` forces it.

    ``keep_outside`` names fields the inside init does not change (the row's ``blend.keep_outside``): they stay the
    outside init's on every element, listed in the receipt as ``fields_kept_outside``.  THE BREAKAGE IT CLOSES
    (hex-t2-night, zoom 96 to 3 km over Oklahoma, 2026-12-08 06Z, convection_permitting): hrrr-gfs gave
    the zoom core HRRR's RUC soil on Noah's layers, 6.5 K colder than the Oklahoma Mesonet under sod at 5 cm and
    6.1 K at 10 cm (GFS 2.6 and 2.0 K), while HRRR's air removed GFS's +3 K warm start at the stations."""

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
        if water_from not in WATER_FROM:
            raise BlendRefusal(f"water_from is one of {', '.join(WATER_FROM)}, not {water_from!r}")
        return _blend_inits(outside, inside, out, taper_km=taper_km, parent_grid=parent_grid, cut_grid=cut_grid,
                            lid_m=lid_m, workers=workers, classic=classic, copying=copying, started=started,
                            keep_outside=frozenset(keep_outside or ()), water_from=water_from)
    finally:
        if copier is not None:
            copier.shutdown(wait=True)


def _blend_inits(outside: Path, inside: Path, out: Path, *, taper_km: float, parent_grid: Path, cut_grid: Path,
                 lid_m: Sequence[float] | None, workers: int, classic, copying, started: float,
                 keep_outside: frozenset = frozenset(), water_from: str = "inside") -> dict[str, Any]:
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
    kept_outside: list[str] = []
    categorical: list[str] = []
    if classic is None:
        shutil.copyfile(outside, partial)
        with NETCDF, Dataset(str(partial), "r+") as parent, Dataset(str(inside)) as cut:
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
                if name in keep_outside:
                    kept_outside.append(name)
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
                                 only_inside=only_inside, categorical=categorical,
                                 keep_outside=keep_outside, kept_outside=kept_outside, step=step)
    step("fields")
    brought = cloud_only_inside(outside, inside, partial, only_inside, where=index["Cell"], weight=cell_w, lid_m=lid_m)
    only_inside = [name for name in only_inside if name not in brought]
    step("cloud_only_inside")
    seam_wind = ({"applied": False, "reason": "the wind is not blended"} if "u" not in changed else still_the_seam(
        outside, inside, partial, cell_index=index["Cell"], edge_index=index["Edge"], weight=cell_w,
        cells_on_edge=cells_on_edge, lid_m=lid_m))
    step("seam_wind")
    one_half_ice = ice_from_one_half(outside, inside, partial, where=index["Cell"], weight=cell_w,
                                     kept_outside=frozenset(keep_outside))
    one_half_ice["thickness_cells"] = ice_thickness_from_one_half(
        outside, inside, partial, where=index["Cell"], weight=cell_w, kept_outside=frozenset(keep_outside))
    if water_from == "inside":
        water = {"water_from": "inside"}
    else:
        rings = parent_geometry.get("bdyMaskCell")
        water = water_from_outside(outside, partial, cells_on_edge=cells_on_edge, mode=water_from,
                                   open_boundary=None if rings is None else np.asarray(rings).reshape(-1) > 0)
    step("water")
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
        # Cloud and precipitation the outside half has none of, blended against zero; every other field only the inside
        # half holds is left out.
        "cloud_only_inside": brought,
        "fields_only_inside": sorted(only_inside),
        "seam_wind": seam_wind,
        "fields_kept_outside": sorted(kept_outside),
        "ice_from_one_half": one_half_ice,
        "water": water,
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
                lead_hours: int = 0, *, cycle: str | None = None,
                boundary_cycle: str | None = None) -> tuple[str | None, str]:
    """The start a zoom globe gets when its door names none: the first blend row whose inside source's box holds
    the whole refined core (``centre``, ``radius_km``), else that row's outside (global) source.  ``(None, why)``
    when the table has no blend row.  With ``cycle`` (and ``boundary_cycle``, the outside half's), a row whose
    inside source does not post that cycle, or whose outside source has not posted its own, is passed over with the
    reason, so the automatic choice is a start that can be built."""

    # A blend over an ensemble row needs a member the automatic start cannot choose (refs-gfs, hrrr-gefs), so it is
    # never the automatic start.
    members = {row["id"] for row in table["sources"] if row.get("members") is not None}
    blends = [row for row in table["sources"] if row.get("blend") and row.get("status") != "refused"
              and not {blend_block(row)["inside"], blend_block(row)["outside"]} & members]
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
        if cycle is not None:
            try:
                from .init_sources import Cycle, admit_cycle, resolve_source
                from .regional_door import admit_boundary_cycle

                admit_cycle(resolve_source(dict(table), block["inside"], coverage="limited_area"),
                            Cycle.parse(cycle))
                admit_boundary_cycle(resolve_source(dict(table), block["outside"]),
                                     Cycle.parse(boundary_cycle or cycle))
            except Exception as error:  # a cycle either half lacks: this row cannot start the run
                reasons.append(f"{row['id']}: {error}")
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


def _declared_members(row: Mapping[str, Any]) -> str:
    members = row["members"]
    control = members.get("control")
    return ((f"control is {control['number']}, " if control else "no control member is published, ")
            + f"perturbed {members['perturbed']['first']}..{members['perturbed']['last']}")


def _admit_member(row: Mapping[str, Any], member: int, flag: str) -> None:
    members = row["members"]
    control = members.get("control")
    if control is not None and int(member) == int(control["number"]):
        return
    if int(members["perturbed"]["first"]) <= int(member) <= int(members["perturbed"]["last"]):
        return
    raise BlendRefusal(f"{flag} {member} is outside {row['id']}'s declared members ({_declared_members(row)})")


def blend_members(row: Mapping[str, Any], inside_row: Mapping[str, Any], outside_row: Mapping[str, Any],
                  arguments: Any, *, outside_given: bool = False) -> dict[str, int | None]:
    """The member each half of a blend starts from (experimental): ``--member`` names the inside row's member
    (a REFS member, ``rrfs-ens`` m001..m005), ``--outside-member`` the outside row's (a GEFS member, 0..30).

    Each is admitted against its own row before any byte moves. THE BREAKAGE THIS PREVENTS: one ``--member`` read
    by both halves would start the outside GFS as "member 3" (a row with no members) or fetch GEFS member 3 when the
    caller meant REFS m003; and a half that needs a member and was given none would fail after the other half's whole
    download.  With ``--outside-init`` the outside half is the caller's file, so its member is optional (named only for
    the receipt).  ``--start-condensate companion`` needs an inside row whose intermediate declares a companion; unset, a
    REFS inside half takes its companion's cloud and precipitation (packaged_intermediate.resolved_condensate)."""

    inside = getattr(arguments, "member", None)
    outside = getattr(arguments, "outside_member", None)
    if inside is not None:
        if inside_row.get("members") is None:
            hint = (f"; a member of the outside row {outside_row['id']} is --outside-member"
                    if outside_row.get("members") is not None else "")
            raise BlendRefusal(f"{row['id']}: --member {inside} names the inside row's member, and "
                               f"{inside_row['id']} declares no members{hint}")
        _admit_member(inside_row, inside, "--member")
    elif inside_row.get("members") is not None:
        raise BlendRefusal(f"{row['id']}: the inside row {inside_row['id']} is an ensemble; pass --member "
                           f"({_declared_members(inside_row)}) so the receipt names the state it starts from")
    if outside is not None:
        if outside_row.get("members") is None:
            raise BlendRefusal(f"{row['id']}: --outside-member {outside}: the outside row {outside_row['id']} "
                               "declares no members")
        _admit_member(outside_row, outside, "--outside-member")
    elif outside_row.get("members") is not None and not outside_given:
        control = outside_row["members"].get("control")
        if not (outside_row.get("generation") and control is not None):
            raise BlendRefusal(f"{row['id']}: the outside row {outside_row['id']} is an ensemble; pass "
                               f"--outside-member ({_declared_members(outside_row)})")
    condensate = getattr(arguments, "start_condensate", None) or "auto"
    if condensate == "companion":
        from .packaged_intermediate import condensate_profile, handles

        intermediate = str((inside_row.get("intermediate") or {}).get("row", ""))
        if not handles(intermediate):
            raise BlendRefusal(f"{row['id']}: --start-condensate {condensate}: the inside row {inside_row['id']} "
                               "has no companion that carries cloud and precipitation")
        try:
            condensate_profile(dict(inside_row), condensate)
        except Exception as error:  # IntermediateRefusal or ValueError, in the blend's words
            raise BlendRefusal(f"{row['id']}: {error}") from None
    return {"inside": None if inside is None else int(inside), "outside": None if outside is None else int(outside)}


def inside_words(arguments: Any, *, prefetch: bool = False) -> list[str]:
    """The inside half's member, condensate and fetch-cache words for the intermediate door (``--member N``) or its
    background prefetch (``--member=N``); none when none was given, so a deterministic blend's argv is unchanged."""

    words: list[tuple[str, str]] = []
    if getattr(arguments, "member", None) is not None:
        words.append(("--member", str(int(arguments.member))))
    if (getattr(arguments, "start_condensate", None) or "auto") != "auto":
        words.append(("--start-condensate", str(arguments.start_condensate)))
    if getattr(arguments, "source_cache", None) is not None:
        words.append(("--source-cache", str(Path(arguments.source_cache).expanduser().absolute())))
    if prefetch:
        return [f"{flag}={value}" for flag, value in words]
    return [item for pair in words for item in pair]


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

    with NETCDF, Dataset(str(init)) as dataset:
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


def surface_grib_path(inside_dir: Path, cycle: datetime, hour: int) -> Path:
    """Where the blend keeps HRRR's land records (cover, canopy water, snow) for the inside half's surface carry."""
    return Path(inside_dir) / f"hrrr-surface-{cycle:%Y%m%d%H}-f{int(hour):02d}.grib2"


def _carry_applies(inside_row: Mapping[str, Any], arguments: argparse.Namespace) -> bool:
    from .hrrr_surface_carry import HRRR_ROWS, _ruc_suite
    word = getattr(arguments, "hrrr_surface", None) or os.environ.get("WOOF_HEX_HRRR_SURFACE", "carry")
    return inside_row["id"] in HRRR_ROWS and _ruc_suite(getattr(arguments, "physics_suite", None)) and word == "carry"


def prefetch_inside_timed(inside_dir: Path, intermediate: str, cycle: datetime, hour: int, workers: int,
                          arguments: argparse.Namespace, inside_row: Mapping[str, Any]) -> dict[str, Any]:
    """The inside half's downloads, run on their own thread from the decode stage's first second, beside the outside
    half's fetch and decode and beside the door's mesh and static: the source's files for the start (and the hour the
    decoder series pairs with it), and on an RUC suite HRRR's land records for the surface carry.

    THE COST THIS REMOVES (hex-t2-night proof, 8 Dec 2026 06Z zoom on test host): the 106.7 s HRRR prefetch ran only
    after the 80.5 s GFS fetch and decode, so the decode stage took 187 s against the GFS start's 59 s."""

    started = time.perf_counter()
    try:
        got = _prefetch_inside(inside_dir, intermediate, cycle, hour, workers, arguments)
    except Exception as error:  # the full stage fetches again and decides there
        _log(f"the {inside_row['id']} prefetch failed ({error}); the init stage fetches it again")
        got = {"failed": f"{type(error).__name__}: {error}"}
    if _carry_applies(inside_row, arguments):
        from .hrrr_surface_carry import fetch_records
        began = time.perf_counter()
        try:
            path = fetch_records(cycle.strftime("%Y%m%d%H"), int(hour), surface_grib_path(inside_dir, cycle, hour))
            got["surface_grib"] = {"path": str(path), "bytes": path.stat().st_size,
                                   "seconds": round(time.perf_counter() - began, 3)}
        except Exception as error:  # the carry fetches again, and says so if it cannot
            got["surface_grib"] = {"failed": f"{type(error).__name__}: {error}"}
    got["wall_seconds"] = round(time.perf_counter() - started, 3)
    return got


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
                               str(inside_dir), str(workers), str(hour), *inside_words(arguments, prefetch=True)])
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


def physics_words(arguments: Any) -> list[str]:
    """The run's physics for the inside half's init: the words the outside half's init takes, so both halves carry the
    same species and soil levels.

    THE BREAKAGE THIS PREVENTS (read 19 Dec 2026): the inside init took the suite without the run's single scheme
    choices (``--physics config_microp_scheme=mp_nssl2m``), so a blend ordered with a picked microphysics held the
    outside source's own values of that scheme's species over the inside source's region."""

    words: list[str] = []
    for name in ("physics_suite", "physics_profile"):
        if getattr(arguments, name, None):
            words += ["--" + name.replace("_", "-"), getattr(arguments, name)]
    for override in getattr(arguments, "physics", None) or ():
        words += ["--physics", str(override)]
    return words


#: What the inside half's land may start from (--hrrr-surface, WOOF_HEX_HRRR_SURFACE): hrrr_surface_carry.door_carry.
from .hrrr_surface_carry import WORDS as SURFACE_WORDS  # noqa: E402


def check_halves(arguments: Any, table: Mapping[str, Any], inside_row: Mapping[str, Any], outside_row: Mapping[str, Any],
                 outside_args: Any, source_cycle: Any, lead: int, inside_member: int | None, *, building: bool) -> None:
    """Everything either half of a blend can refuse without moving a byte, before either half fetches.

    The two halves run side by side, so a refusal one of them made of its own options came after the other had begun
    its download, and the init stage's came after both.  THE BREAKAGE THIS PREVENTS: init_sources.check_init_options
    names the two starts that fetched GFS and HRRR whole before they were refused.

    ``outside_args``: the outside half's own command, None when its init is given (--outside-init)."""

    from .init_sources import InitSourceRefusal, check_before_fetch, check_init_options, template_context
    from .packaged_intermediate import engine_minimum_refusal, handles

    intermediate = str(inside_row["intermediate"]["row"])
    too_old = engine_minimum_refusal(dict(inside_row))
    if too_old:
        raise BlendRefusal(too_old)
    # The inside source's posted leads; a native projected row is decoded with the hour after the start too.
    leads = [lead] if handles(intermediate) else [lead, lead + 1]
    for number, hour in enumerate(leads):
        try:
            template_context(source_cycle, dict(inside_row), inside_member, hour)
        except InitSourceRefusal as error:
            why = f" (a start at lead {lead} is decoded with the hour after it)" if number else ""
            raise BlendRefusal(f"the inside half cannot start there: {error}{why}") from None
    word = getattr(arguments, "hrrr_surface", None) or os.environ.get("WOOF_HEX_HRRR_SURFACE") or "carry"
    if word not in SURFACE_WORDS:
        raise BlendRefusal(f"WOOF_HEX_HRRR_SURFACE={word!r} is not one of {', '.join(SURFACE_WORDS)}")
    check_init_options(arguments, table, building=building, vertical=outside_args is not None)
    if outside_args is not None:
        # A copy: the outside half makes these checks again in its own command, and records what it settled.
        check_before_fetch(_child_arguments(outside_args), table, outside_row)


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
    if getattr(arguments, "case_template", None) is not None:
        raise BlendRefusal(f"{row['id']}: --case-template orders a single row's init; order the blended init.nc")
    source_cycle = Cycle.parse(arguments.cycle)
    lead = int(getattr(arguments, "lead_hours", 0) or 0)
    admit_cycle(inside_row, source_cycle)
    members = blend_members(row, inside_row, outside_row, arguments,
                            outside_given=getattr(arguments, "outside_init", None) is not None)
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
        template_context(outside_cycle, outside_row, members["outside"], outside_lead)
    else:
        # The outside half is the limited-area mesh's own init (its producer also wrote the boundaries from the
        # outside source); its cycle is that producer's, recorded in its provenance, not fetched here.
        outside_cycle, outside_lead = source_cycle, None
    grid = Path(getattr(arguments, "grid", None) or "").expanduser().absolute()
    if fallback != "outside" and grid.is_file():
        # Named by the caller: a region the inside source cannot reach is refused before the outside half is built.
        refusal = region_outside_refusal(start_region(grid, getattr(arguments, "blend_core", None)), grid,
                                         intermediate, float(block["taper_km"]), row["id"], inside_row["id"],
                                         outside_row["id"])
        if refusal:
            raise BlendRefusal(refusal)
    out_dir = arguments.out_dir.expanduser().absolute()
    outside_dir, inside_dir = out_dir / "outside", out_dir / "inside"
    decoding = arguments.stop_after in ("acquire", "decode")
    if given_outside is not None and Path(given_outside["path"]).resolve() == (out_dir / "init.nc").resolve():
        raise BlendRefusal(f"--outside-init {given_outside['path']} is the blend's own output; give another --out-dir")
    # The outside child starts from the outside row's own member (--outside-member); the inside member and its
    # companion words are the inside half's.
    outside_args = None if given_outside is not None else _child_arguments(
        arguments, source=outside_row["id"], out_dir=outside_dir, cycle=outside_cycle.when.strftime("%Y-%m-%dT%H"),
        lead_hours=outside_lead, blend_fallback=None, boundary_cycle=None, outside_init=None,
        member=members["outside"], outside_member=None, start_condensate=None, source_cache=None)
    check_halves(arguments, table, inside_row, outside_row, outside_args, source_cycle, lead, members["inside"],
                 building=not decoding)
    out_dir.mkdir(parents=True, exist_ok=True)
    inside_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / "init-source-receipt.json"
    member_block = None if members == {"inside": None, "outside": None} else members
    prior = {}
    if getattr(arguments, "from_decoded", False) and receipt_path.is_file():
        prior = json.loads(receipt_path.read_text(encoding="utf-8"))
        # The member is part of the request: a decode of member 1 taken as member 3's start is the breakage.
        if (prior.get("source") != row["id"] or prior.get("cycle") != source_cycle.start_time
                or prior.get("member") != member_block):
            raise BlendRefusal(f"{receipt_path} was written for another request; --from-decoded reads only its own")
    receipt: dict[str, Any] = {
        "schema": "gpuwm-hex.init-source-receipt/v1", "blend_schema": BLEND_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "table": {"path": table["_path"], "sha256": table["_sha256"]},
        "source": row["id"], "member": member_block, "cycle": source_cycle.start_time,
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
    prefetching = None
    if decoding:
        # The inside source's files need no mesh either: they come down from the stage's first second, beside the
        # outside half's fetch and decode and beside the door's mesh and static.
        prefetching = ThreadPoolExecutor(max_workers=1, thread_name_prefix="blend-inside-prefetch")
        prefetched = prefetching.submit(prefetch_inside_timed, inside_dir, intermediate,
                                        source_cycle.when.replace(tzinfo=None), lead, int(arguments.jobs or 8),
                                        arguments, inside_row)
    outside_state: dict[str, Any] = {}
    outside_pool = None
    template = inside_dir / "outside-prepared.nc"

    def finish_outside() -> int:
        """Wait for the outside half (once), record it; its exit code."""
        if "rc" in outside_state:
            return outside_state["rc"]
        future = outside_state.get("future")
        rc, seconds = future.result() if future is not None else outside_state["ran"]
        stages["outside" if not decoding else "outside_decode"] = seconds
        outside_state["rc"] = rc
        if rc != 0:
            receipt["failed"] = f"the outside row {outside_row['id']} exited {rc}"
            return rc
        outside_receipt = json.loads((outside_dir / "init-source-receipt.json").read_text(encoding="utf-8"))
        receipt["outside"] = {key: outside_receipt.get(key) for key in
                              ("source", "products", "decode", "init", "init_argv", "stage_seconds", "seconds",
                               "effective_first_guess")}
        receipt["first_guess"] = {"outside": outside_receipt.get("effective_first_guess",
                                                                 outside_row["first_guess"])}
        return rc

    if given_outside is None:
        def run_outside() -> tuple[int, float]:
            began = time.time()
            return run_init_source_command(outside_args), round(time.time() - began, 3)

        if decoding:
            outside_state["ran"] = run_outside()
        else:
            # The outside half runs beside the inside half's plan, cut, intermediate and init (they need only the
            # mesh until the inside init's template, which a producer suite publishes from the outside's prepare
            # stage: PREPARED_TEMPLATE_ENV).  THE COST THIS REMOVES (hex-t2-night proof): outside 18.7 s, then plan
            # 2.7, cut 6.0, intermediate 38.8 and inside init 24.6 s, one after the other.
            from .mpasphys.rrfs.cold_start_rrfs import PREPARED_TEMPLATE_ENV
            for stale in (template, template.with_name(template.name + ".ready")):
                stale.unlink(missing_ok=True)
            os.environ[PREPARED_TEMPLATE_ENV] = str(template)
            outside_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="blend-outside")
            outside_state["future"] = outside_pool.submit(run_outside)
        receipt["blend"]["outside_beside_inside"] = not decoding
    else:
        receipt["outside"] = {"given": given_outside}
        receipt["first_guess"] = {"outside": "given"}
        outside_state["rc"] = 0
    if decoding:
        rc = finish_outside()
        t0 = time.time()
        receipt["blend"]["prefetch"] = prefetched.result()
        prefetching.shutdown(wait=True)
        stages["inside_prefetch"] = receipt["blend"]["prefetch"].get("wall_seconds", 0.0)
        stages["inside_prefetch_after_outside"] = round(time.time() - t0, 3)
        write_receipt()
        return rc

    outside_init = Path(given_outside["path"]) if given_outside else outside_dir / "init.nc"
    init = out_dir / "init.nc"

    def copy_drag() -> None:
        # The zoom door discovers producer drag beside its final init. Keep that contract when the
        # whole-mesh producer ran in the outside subdirectory, or hrrrv5 loses its GSL statistics.
        # A given outside init carries its producer's drag beside it the same way. THE BREAKAGE THIS CLOSES: with
        # --outside-init only the self-built outside's drag was copied, so a zoom globe whose members share one outside
        # init (one GFS init for every REFS member of a cycle) started hrrrv5 without its GSL statistics.
        drag = (outside_init.parent if given_outside else outside_dir) / "ugwp_oro_data.nc"
        target = out_dir / drag.name
        if "drag" in receipt or not drag.is_file() or drag.resolve() == target.resolve():
            return
        if given_outside:
            # The caller's file, possibly shared by every member: a link where the file system allows one.
            if target.exists() or target.is_symlink():
                target.unlink()
            try:
                os.link(drag, target)
            except OSError:
                shutil.copyfile(drag, target)
        else:
            shutil.copyfile(drag, target)
        receipt["drag"] = {"path": str(target), "source": str(drag)}

    def outside_ready() -> None:
        """The outside half finished and well; its producer drag beside the final init."""
        if finish_outside() != 0:
            raise BlendRefusal(receipt["failed"])
        copy_drag()

    # The inside half hears of the outside only while the outside runs beside it (a given outside init is whole).
    beside = ({"outside": OutsideHalf(ready=outside_ready, future=outside_state["future"], template=template)}
              if outside_state.get("future") is not None else {})
    try:
        try:
            result = _build_inside_and_blend(arguments, row, block, inside_row, intermediate, source_cycle, lead,
                                             valid, outside_init, inside_dir, init, receipt, stages, **beside)
        finally:
            if outside_pool is not None:
                from .mpasphys.rrfs.cold_start_rrfs import PREPARED_TEMPLATE_ENV
                outside_pool.shutdown(wait=True)
                os.environ.pop(PREPARED_TEMPLATE_ENV, None)
    except Exception as error:
        if finish_outside() != 0:
            write_receipt()
            return outside_state["rc"]
        copy_drag()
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
    # A given outside init (no outside half beside the inside) still carries its producer drag to the final init.
    copy_drag()
    carried = result.pop("hrrr_surface", None)
    receipt["blend"].update(result)
    receipt["init"] = {"path": str(init), "provenance": str(init.with_name(init.name + ".provenance.json"))}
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


@dataclass
class OutsideHalf:
    """The outside half as the inside half sees it while both run: ``ready()`` waits for it (and raises when it
    failed); ``future`` is the running outside init (None when it already ran or was given); ``template`` is where a
    producer suite publishes its prepared vertical template before its case 7 (cold_start_rrfs.publish_prepared)."""

    ready: Any
    future: Any = None
    template: Path | None = None

    def prepared_template(self, poll_seconds: float = 0.2) -> Path | None:
        """The prepared template once published, or None once the outside init has ended without publishing one."""
        if self.future is None or self.template is None:
            return None
        marker = self.template.with_name(self.template.name + ".ready")
        while not marker.is_file():
            if self.future.done():
                return self.template if marker.is_file() else None
            time.sleep(poll_seconds)
        return self.template


def _recover_fitted_cut(grid: Path, decoder_grid: Path, taken: Mapping[str, Any],
                        region: StartRegion, taper_km: float, engine):
    """Recover a redundant corner cut only within the selected HRRR interpolation grid."""
    from .cull_door import cull_one
    from .hrrr_intermediate import _mesh_point_degrees, cells_outside, source_row, target_from_mesh

    score = _plan_weight(taken["plan"], region, taper_km)
    if score >= 1.0:
        return None
    guard = taken["attempts"][-1]["guard_rings"]
    wider = plan_cut(grid, taken["box"], guard_rings=guard, recover_corners=True)
    if _plan_weight(wider, region, taper_km) <= score:
        return None

    # The intermediate's longitude origin depends on the centroid of
    # all cut cells and edges. Moving it would change even the columns
    # at full weight far from this corner. Keep the original lattice.
    target, _ = target_from_mesh(decoder_grid, source_row("hrrr"))
    region_path = decoder_grid.with_name("expanded-region.json")
    cut_grid = decoder_grid.with_name("expanded.grid.nc")
    region_path.write_text(json.dumps(wider["region"], indent=2) + "\n", encoding="utf-8")
    cut = cull_one(engine, grid, region_path, cut_grid, clobber=True)
    if any(cells_outside(target, *_mesh_point_degrees(cut_grid, kind)) for kind in ("Cell", "Edge")):
        return None
    return cut, wider, region_path, cut_grid


def _two_metre(init: Path, document: Mapping[str, Any] | None, outside_init: Path, inside_met: Path, weights: Any) -> dict:
    """The blend's own 2 m record; its receipt. The outside half's is of another 2 m temperature and another air. How far that
    half moves comes from its first guess, by its provenance ``document``; a region's outside start has none beside it (its
    first guess is a larger mesh's), and its own record says how far."""
    from .start_two_metre import keep
    met = ((document or {}).get("inputs") or {}).get("met")
    met = met.get("path") if isinstance(met, dict) else met
    met = met if met and Path(met).is_file() else None
    return keep(init, met, inside=(inside_met, weights), outside=None if met else outside_init)


def _build_inside_and_blend(arguments, row, block, inside_row, intermediate, source_cycle, lead, valid,
                            outside_init: Path, inside_dir: Path, init: Path, receipt, stages,
                            outside: OutsideHalf | None = None) -> dict[str, Any]:
    from .cull_door import carry_lineage, cull_one, resolve_mesh_engine

    if outside is None:
        outside = OutsideHalf(ready=lambda: None)

    def wait_outside(name: str) -> None:
        began = time.time()
        outside.ready()
        stages[name] = round(time.time() - began, 3)

    result: dict[str, Any] = {}
    grid = Path(arguments.grid).expanduser().absolute()
    # Read by a suite with no producer only (cut_templates); a producer suite may be given none.
    static = Path(arguments.static).expanduser().absolute() if getattr(arguments, "static", None) else None
    # 2. the box the inside source covers about the region this start is for, and the cut that keeps its rings
    #    inside it.
    t0 = time.time()
    region = start_region(grid, getattr(arguments, "blend_core", None))
    refusal = region_outside_refusal(region, grid, intermediate, float(block["taper_km"]), row["id"],
                                     inside_row["id"], block["outside"])
    if refusal:
        raise BlendRefusal(refusal)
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
    engine = resolve_mesh_engine(None)
    cut_grid, cut_static, cut_vertical = (inside_dir / "cut.grid.nc", inside_dir / "cut.static.nc",
                                          inside_dir / "cut.vertical.nc")
    taken = cut_for_source(grid, box, plan, choice, intermediate, region_path, cut_grid,
                           lambda path: cull_one(engine, grid, path, cut_grid, clobber=True), region=region,
                           taper_km=float(block["taper_km"]))
    cut, plan = taken["cut"], taken["plan"]
    decoder_grid = cut_grid
    if intermediate == "hrrr" and taken["name"] == "fitted" and region is not None:
        expanded = _recover_fitted_cut(grid, decoder_grid, taken, region, float(block["taper_km"]), engine)
        if expanded is not None:
            cut, plan, region_path, cut_grid = expanded
            result["decoder_cut_plan"] = taken["plan"]
            _log(f"recovered redundant corner trim on the fitted cut, retaining {decoder_grid} for interpolation")
    if choice is not None:
        choice["taken"] = taken["name"]
        if "boxes" in choice:
            choice["boxes"][taken["name"]] = taken["box"]
    result["cut_plan"] = plan
    result["cut_attempts"] = taken["attempts"]
    cuts = {"grid": cut}
    cuts["grid"]["lineage"] = carry_lineage(grid, cut_grid, drives_boundaries=False)
    stages["inside_cut_grid"] = round(time.time() - t0, 3)

    def cut_templates() -> None:
        """The cut's static and vertical grid: a producer suite's from the outside's prepared template (or its init),
        any other suite's static from the mesh's and its vertical grid from the outside init's artifact."""
        began = time.time()
        if producer:
            capsule = outside.prepared_template()
            stages["inside_template_wait"] = round(time.time() - began, 3)
            if capsule is None:
                wait_outside("inside_template_wait")
                capsule = outside_init
        else:
            cuts["static"] = cull_one(engine, static, region_path, cut_static, clobber=True,
                                      provenance_grid=cut_grid, mark_parent=grid)
            wait_outside("inside_template_wait")
            capsule = _capsule_of(outside_init)
            if capsule is None:
                capsule = outside_init
                _log(f"the outside init names no vertical artifact on disk; the cut takes its vertical grid from "
                     f"{capsule}")
        t1 = time.time()
        if producer:
            cuts["static"] = cull_one(engine, capsule, region_path, cut_static, clobber=True,
                                      provenance_grid=cut_grid, mark_parent=grid)
        cuts["vertical"] = same_cut(cuts["static"], capsule, cut_vertical) or cull_one(
            engine, capsule, region_path, cut_vertical, clobber=True, provenance_grid=cut_grid, mark_parent=grid)
        result["cut"] = {name: {key: value for key, value in item.items() if key in ("out", "seconds", "receipt",
                                                                                     "same_cut_as")}
                         for name, item in cuts.items()}
        result["cut"]["vertical_parent"] = str(capsule)
        stages["inside_cut"] = round(stages["inside_cut_grid"] + time.time() - t1, 3)

    # 4. the inside source on the cut: its intermediate, then its init with the cut's vertical grid.  The cut's
    #    templates are made beside the intermediate: a producer suite's template is published while the intermediate
    #    runs (THE COST THIS REMOVES: test host, the template cut of 6-14 s ran after the intermediate, with the template
    #    already waiting).
    templating = ThreadPoolExecutor(max_workers=1, thread_name_prefix="blend-template")
    templated = templating.submit(cut_templates)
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
    argv = ["intermediate", "--source", intermediate, "--grid", decoder_grid, "--grib-dir", grib_dir,
            "--cycle", source_cycle.when.strftime("%Y-%m-%dT%H"), "--hours", inside_hours(intermediate, lead),
            "--out-dir", met_dir,
            "--workers", str(max(int(getattr(arguments, "jobs", None) or 8), os.cpu_count() or 1))]
    if inside_hours(intermediate, lead) != str(lead):
        # The decoder series pairs the start hour with the next; only the start hour is regridded and written.
        argv += ["--write-hours", str(lead)]
    if getattr(arguments, "physics_suite", None):
        argv += ["--physics-suite", arguments.physics_suite]
    argv += inside_words(arguments)
    try:
        refused = _cli(argv) != 0
    except BaseException:
        templating.shutdown(wait=True)
        raise
    if refused:
        templating.shutdown(wait=True)
        raise BlendRefusal(f"the intermediate door refused {inside_row['id']} over the cut ({met_dir})")
    stages["inside_intermediate"] = round(time.time() - t0, 3)
    t0 = time.time()
    templated.result()
    templating.shutdown(wait=True)
    stages["inside_template_after_intermediate"] = round(time.time() - t0, 3)
    t0 = time.time()
    intermediate_receipt = json.loads((met_dir / "intermediate-receipt.json").read_text(encoding="utf-8"))
    if intermediate_receipt.get("condensate") in ("companion",) or intermediate_receipt.get("condensate_fallback"):
        # What the start holds, not what was asked for: a companion that could not be used leaves a dry REFS half.
        receipt["blend"]["start_condensate"] = intermediate_receipt["condensate"]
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
    argv += physics_words(arguments)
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
    # HRRR's live land beside its soil (land-start, 21 Nov 2026): cover, canopy water, and snow water with its depth as
    # one pair, on RUC suites; the start says which land it used (LAND SOURCE line, receipt).  THE BREAKAGE: 16 Jan
    # 2024 12Z gdaq, no RRFS land: the init's snow depth (water at 200 kg m-3, half HRRR's) put 2 m temperature +2.2 K
    # over Iowa's snow within the first hour, where HRRR held -0.9 K.  Word WOOF_HEX_HRRR_SURFACE: carry (unset),
    # table (the init's own land), rrfs (RRFS's whole land state; a failure stops).
    # It goes on the INSIDE half, before the blend, so it takes the start's weights like every other field.  THE
    # BREAKAGE THIS PREVENTS (zoom globe hrrrv5, HRRR 2026-12-08 06Z inside GFS): carried onto the blended init, it
    # wrote HRRR's cover, canopy water and snow on all 98,285 land cells inside HRRR's grid, the 70,852-cell GFS-alone
    # part and the 300 km taper included, under GFS's air and soil.
    t0 = time.time()
    from .hrrr_surface_carry import door_carry
    prefetched_grib = ((receipt["blend"].get("prefetch") or {}).get("surface_grib") or {}).get("path")
    carried = door_carry(inside_init, row_id=inside_row["id"], suite=suite,
                         cycle=source_cycle.when.strftime("%Y%m%d%H"), lead=int(lead),
                         word=getattr(arguments, "hrrr_surface", None) or os.environ.get("WOOF_HEX_HRRR_SURFACE", "carry"),
                         grib=Path(prefetched_grib) if prefetched_grib else None)
    if carried is not None:
        if carried.get("land_source"):
            carried["land_source"] += " (the blend's inside half; it takes the start's weights)"
        result["hrrr_surface"] = carried
        stages["inside_carry"] = round(time.time() - t0, 3)
    # 5. the blend, once the outside half has ended.
    wait_outside("outside_wait")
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
                              workers=max(int(getattr(arguments, "jobs", None) or 8), os.cpu_count() or 1),
                              keep_outside=block.get("keep_outside") or (),
                              water_from=block.get("water_from", "outside"))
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
    document = json.loads(provenance.read_text(encoding="utf-8")) if provenance.is_file() else None
    result["start_two_metre"] = _two_metre(init, document, outside_init, mets[0], cell_w)
    if document is not None:
        document["blend"] = {"schema": BLEND_SCHEMA, "outside_init": document.get("output"),
                             "inside_init": inside_described.result(), "taper_km": float(block["taper_km"]),
                             "cells": weights["cells"]}
        if (carried or {}).get("observed_snow"):
            document["observed_snow"] = {**(document.get("observed_snow") or {}), "inside_half": carried["observed_snow"]}
        document["output"] = _described(init)
        document["start_two_metre"] = result["start_two_metre"]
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
