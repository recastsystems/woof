"""A blended start for one regional domain: an inside analysis where its grid reaches, the boundary source's own
start everywhere else, tapered between.

    woof domain --source gfs-pressure --initial-source hrrr-gfs --cycle 2026-12-10T17 \\
        --boundary-cycle 2026-12-10T12 ...

THE BREAKAGE THIS CLOSES.  A domain that reaches past the inside source's grid (HRRR's 3 km CONUS lattice) could
start only from the global source: the mapped preparation refuses a target point off the source grid with exit 78
(woof.ingest.source_coverage), so a WOOF-ArWen run over Nova Scotia, the Gulf or the Canadian border started wholly
from GFS while two thirds of it lay under HRRR's analysis.

THE METHOD, the same rule as woof hex's blend_start (Apache-2.0, our own code), on WOOF-ArWen's own doors:

1. **outside**: the boundary source's start on the whole domain, through the staged chain unchanged -- the start
   a run without ``initial_source`` gets.
2. **inside**: the inside source's analysis (``inside``, a packaged mapped source) through the same horizontal map,
   real initialization and soil router on the model's own grid.  The horizontal map reads it at every target point:
   a point beyond the inside grid's inset lattice reads the nearest inset-lattice point instead (the projected
   lattice indices are clamped to the inset), so the map never leaves the inside grid.  Every such point carries
   weight 0, so no value read there reaches the start; every point with weight above 0 is read at its own place.
3. **weight**: ``w = smoothstep(d / taper_km) * edge * lid``, where ``d`` is the distance in from the inside grid's
   edge less ``margin_km`` (projected lattice cells over the map factor), ``edge`` is 0 in the lateral relaxation
   zone (``spec_bdy_width`` rows) and rises as a smoothstep to 1 over the next ``edge_rows`` rows, so the start
   meets the boundary source where the boundaries act, and ``lid`` is 1 below ``lid_taper_m[0]`` and 0 above
   ``lid_taper_m[1]`` metres above sea level (the inside source's own top is below the model's).  A u face takes
   the mean of its two cells' weights, a v face likewise.
4. **blend**: every floating-point array the two starts share becomes ``outside + w * (inside - outside)``.  An
   array whose values are whole numbers in both starts (a land, ice or snow flag held as a float) and the named
   flags (``SWITCHED``) take the source that weighs more (``w >= 0.5``); integer arrays are never blended.  The soil
   is each start's own soil router output on the model's soil levels (both RUC's nine on the HRRR suite).
   Lakes and lake ice follow the route's own rules after the blend, as on every other start.

The row is data (``data/initial-blends.v1.json``): another regional analysis inside another boundary source is a
row, never a code path.  A domain whose mean weight is ``min_mean_weight`` or less is refused by name before
anything is downloaded: a blend that adds nothing is not run under a blended start's name.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

BLENDS_SCHEMA = "gpuwm-initial-blends-v1"
RECEIPT_SCHEMA = "gpuwm-initial-blend-receipt-v1"
TABLE = Path(__file__).resolve().parent / "data" / "initial-blends.v1.json"
ROW_KEYS = frozenset({"id", "inside", "taper_km", "margin_km", "lid_taper_m", "edge_rows", "min_mean_weight",
                      "about"})
#: Flags held as floats that switch at w >= 0.5 even where a source writes them fractional (RUC's snow cover).
SWITCHED = frozenset({"landmask", "landsea", "xland", "seaice", "xice", "snowc", "icemask", "lakemask",
                      "sea_ice", "snow_cover"})
#: Arrays the two starts share by construction (terrain-only base state, map factors, static fields); left as the
#: outside start holds them, which is what a blend of two equal arrays would write.
STATE_SKIP = frozenset({"base", "coord"})
#: The largest value a whole-numbered field may hold and still be taken for a flag or a category (land-use and soil
#: classes, 0/1 masks, XLAND's 1/2); larger whole numbers are amounts (number concentrations) and are blended.
FLAG_MAX = 1000.0
#: WRF's g (module_model_constants), for heights from geopotential.
GRAVITY = 9.81


class BlendRefusal(ValueError):
    """A blended start this domain cannot take, and why."""


@lru_cache(maxsize=1)
def blend_rows() -> Mapping[str, Mapping[str, Any]]:
    """The packaged blend rows, checked, by id."""
    doc = json.loads(TABLE.read_text(encoding="utf-8"))
    if doc.get("schema") != BLENDS_SCHEMA or not isinstance(doc.get("rows"), list):
        raise ValueError(f"{TABLE.name}: schema must be {BLENDS_SCHEMA} with a rows list")
    rows = {}
    for row in doc["rows"]:
        unknown = set(row) - ROW_KEYS
        if unknown:
            raise ValueError(f"{TABLE.name}: row {row.get('id')!r} has unknown keys {sorted(unknown)}")
        lid = row.get("lid_taper_m")
        if (not str(row.get("id", "")).strip() or not str(row.get("inside", "")).strip()
                or not row.get("taper_km", 0) > 0 or row.get("margin_km", -1) < 0
                or type(row.get("edge_rows")) is not int or row["edge_rows"] < 0
                or not isinstance(lid, list) or len(lid) != 2 or not 0 < lid[0] < lid[1]
                or not 0 <= row.get("min_mean_weight", -1) < 1):
            raise ValueError(f"{TABLE.name}: row {row.get('id')!r} needs id, inside, taper_km > 0, margin_km >= 0, "
                             "edge_rows >= 0, lid_taper_m [bottom, top] and 0 <= min_mean_weight < 1")
        rows[row["id"]] = MappingProxyType(dict(row))
    return MappingProxyType(rows)


def blend_row(name) -> Mapping[str, Any] | None:
    """The blend row NAME selects, or None when NAME is a plain source."""
    if not isinstance(name, str):
        return None
    return blend_rows().get(name)


def smoothstep(t):
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _window(row):
    from woof.source_adapters import source_coverage_window
    window = source_coverage_window(row["inside"])
    if window is None or not hasattr(window, "_ij"):
        raise BlendRefusal(f"blended start {row['id']}: inside source {row['inside']} declares no native grid "
                           "window to taper from")
    return window


def inside_distance_km(row, latitude, longitude):
    """Distance (km) in from the inside grid's edge less the row's margin: positive inside, 0 or less outside."""
    window = _window(row)
    x, y = window._ij(latitude, longitude)  # one-based lattice indices on the declared grid
    grid = window.grid()
    cells = np.minimum(np.minimum(x - 1.0, float(window.nx) - x), np.minimum(y - 1.0, float(window.ny) - y))
    factor = np.asarray(grid.map_factor(np.asarray(latitude, dtype=np.float64)), dtype=np.float64)
    distance = cells * (float(grid.dx) / 1000.0) / factor - float(row["margin_km"])
    return np.where(np.isfinite(distance), distance, -np.inf)


def edge_factor(ny: int, nx: int, width: int, rows: int) -> np.ndarray:
    """0 in the ``width`` relaxation rows of every side, a smoothstep to 1 over the next ``rows`` rows."""
    j = np.arange(ny, dtype=np.float64)[:, None]
    i = np.arange(nx, dtype=np.float64)[None, :]
    n = np.minimum(np.minimum(i, nx - 1 - i), np.minimum(j, ny - 1 - j))
    if rows <= 0:
        return (n >= width).astype(np.float64)
    return np.where(n < width, 0.0, smoothstep((n - width + 1.0) / float(rows)))


def lid_factor(z_m, lid_m) -> np.ndarray:
    bottom, top = float(lid_m[0]), float(lid_m[1])
    return 1.0 - smoothstep((np.asarray(z_m, dtype=np.float64) - bottom) / (top - bottom))


def _faces(mass: np.ndarray, axis: int) -> np.ndarray:
    """Face weights: the mean of the two cells beside each face, the edge faces their one cell."""
    padded = np.concatenate([np.take(mass, [0], axis=axis), mass, np.take(mass, [-1], axis=axis)], axis=axis)
    lo = np.take(padded, np.arange(0, padded.shape[axis] - 1), axis=axis)
    hi = np.take(padded, np.arange(1, padded.shape[axis]), axis=axis)
    return 0.5 * (lo + hi)


@dataclasses.dataclass(frozen=True)
class BlendWeights:
    row: Mapping[str, Any]
    mass: np.ndarray
    u: np.ndarray
    v: np.ndarray
    distance_km: np.ndarray

    def receipt(self) -> dict[str, Any]:
        w = self.mass
        full = int(np.count_nonzero(w >= 1.0 - 1e-12))
        outside = int(np.count_nonzero(w <= 0.0))
        return {
            "schema": RECEIPT_SCHEMA, "blend": self.row["id"], "inside_source": self.row["inside"],
            "taper_km": float(self.row["taper_km"]), "margin_km": float(self.row["margin_km"]),
            "edge_rows": int(self.row["edge_rows"]), "lid_taper_m": [float(v) for v in self.row["lid_taper_m"]],
            "cells": int(w.size), "cells_full_weight": full, "cells_in_taper": int(w.size - full - outside),
            "cells_outside_alone": outside, "cells_inside_grid": int(np.count_nonzero(self.distance_km > 0.0)),
            "mean_weight": round(float(w.mean()), 6),
        }


def blend_weights(row, grid, *, spec_bdy_width: int) -> BlendWeights:
    """The row's weights on ``grid``'s mass, u and v points (float64), before the lid."""
    latitude, longitude = grid.latlon_mass()
    latitude = np.asarray(latitude, dtype=np.float64)
    distance = inside_distance_km(row, latitude, np.asarray(longitude, dtype=np.float64))
    ny, nx = latitude.shape
    mass = smoothstep(distance / float(row["taper_km"])) * edge_factor(ny, nx, int(spec_bdy_width),
                                                                        int(row["edge_rows"]))
    return BlendWeights(row, mass, _faces(mass, 1), _faces(mass, 0), distance)


def refusal(row, weights: BlendWeights) -> str | None:
    """The refusal of a domain the blend adds nothing to, or None."""
    mean = float(weights.mass.mean())
    if mean <= float(row["min_mean_weight"]):
        inside = int(np.count_nonzero(weights.distance_km > 0.0))
        return (f"blended start {row['id']}: this domain lies outside {row['inside']}'s grid (mean weight "
                f"{mean:.4f}, {inside} of {weights.mass.size} cells more than {row['margin_km']:g} km inside it), "
                f"so the start would be the boundary source alone. Next: start it from the boundary source "
                "(remove --initial-source) or move the domain under the inside source's grid.")
    return None


def check_domain(row, grid, *, spec_bdy_width: int) -> BlendWeights:
    weights = blend_weights(row, grid, spec_bdy_width=spec_bdy_width)
    message = refusal(row, weights)
    if message:
        raise BlendRefusal(message)
    return weights


def check_initial_source_domain(initial: str, grid, *, spec_bdy_width: int):
    """The before-download check of a separate start on ``grid``: a blend row's weights (refused where they add
    nothing), or a plain source's declared grid window, which must hold every mass point (the preparation would
    otherwise refuse the first point off it with exit 78, after both sources were downloaded).  Returns the blend
    weights, or None for a plain source.  Breakage it prevents: `woof domain --initial-source hrrr-native` over
    London was written and fetched HRRR and GFS before the preparation refused it."""
    row = blend_row(initial)
    if row is not None:
        return check_domain(row, grid, spec_bdy_width=spec_bdy_width)
    from woof.source_adapters import source_coverage_window
    window = source_coverage_window(initial)
    if window is None or not hasattr(window, "outside"):
        return None
    latitude, longitude = (np.asarray(a, dtype=np.float64) for a in grid.latlon_mass())
    from types import SimpleNamespace
    from woof.source_adapters import get_source_adapter
    from woof.source_coverage import _root_is_window_grid
    if get_source_adapter(initial).same_grid_pairing == "identity" and _root_is_window_grid(
            window, SimpleNamespace(e_we=latitude.shape[-1] + 1, e_sn=latitude.shape[0] + 1,
                                    latlon_mass=lambda: (latitude, longitude))):
        # The domain IS the source's grid (on WRF's sphere, its outer ring up to a third of a cell past the
        # window's): the preparation copies every point from its own cell, as the boundary check allows
        # (woof.source_coverage._root_coverage_gap).  Refused, the shipped hrrr_v4_gsd41 recipe could not start.
        return None
    off = np.asarray(window.outside(latitude, longitude), dtype=bool)
    if off.any():
        j, i = np.argwhere(off)[0]
        raise BlendRefusal(
            f"--initial-source {initial}: {int(off.sum())} of {off.size} cells of this domain lie off {initial}'s "
            f"grid (the first at {latitude[j, i]:.2f}N {longitude[j, i]:.2f}E), so its analysis cannot start the "
            f"run. Next: the blended start (hrrr-gfs where {initial} is HRRR's) or the boundary source alone.")
    return None


def clamped_grid(row, grid):
    """``grid`` with every target point beyond the inside grid's inset read at the nearest inset-lattice point.

    Only the coordinates the horizontal map reads (mass, u and v latitude and longitude) change; rotation, map
    factors and every static field stay the grid's own.  Returns ``(grid, moved_points)``."""
    window = _window(row)
    lattice = window.grid()
    margin = float(row["margin_km"]) * 1000.0 / float(lattice.dx)
    lo_x, hi_x = 1.0 + margin, float(window.nx) - margin
    lo_y, hi_y = 1.0 + margin, float(window.ny) - margin
    if not (lo_x < hi_x and lo_y < hi_y):
        raise BlendRefusal(f"blended start {row['id']}: the {row['margin_km']} km margin leaves no inside grid")
    proxy = copy.copy(grid)
    moved_total = 0
    for name in ("latlon_mass", "latlon_u", "latlon_v"):
        latitude, longitude = (np.asarray(a, dtype=np.float64) for a in getattr(grid, name)())
        distance = inside_distance_km(row, latitude, longitude)
        x, y = window._ij(latitude, longitude)
        x = np.where(np.isfinite(x), x, 0.5 * (lo_x + hi_x))
        y = np.where(np.isfinite(y), y, 0.5 * (lo_y + hi_y))
        xc, yc = np.clip(x, lo_x, hi_x), np.clip(y, lo_y, hi_y)
        moved = (distance <= 0.0) & ((xc != x) | (yc != y))
        if moved.any():
            new_lat, new_lon = lattice.ij_to_latlon(xc[moved], yc[moved])
            latitude, longitude = latitude.copy(), longitude.copy()
            latitude[moved] = np.asarray(new_lat, dtype=np.float64)
            # Keep the target's own longitude branch (no seam jump inside one grid).
            lon = np.asarray(new_lon, dtype=np.float64)
            longitude[moved] = lon + 360.0 * np.round((longitude[moved] - lon) / 360.0)
        moved_total += int(np.count_nonzero(moved))
        pair = (latitude, longitude)
        setattr(proxy, name, (lambda pair=pair: pair))
    return proxy, moved_total


# ---------------------------------------------------------------------------
# the blend of two starts
# ---------------------------------------------------------------------------
def _xp(array):
    module = type(array).__module__.split(".")[0]
    if module == "cupy":
        import cupy
        return cupy
    return np


def _is_float_array(value) -> bool:
    dtype = getattr(value, "dtype", None)
    return (dtype is not None and hasattr(value, "shape") and getattr(value, "ndim", 0) >= 2
            and np.issubdtype(np.dtype(dtype), np.floating))


class _Blender:
    """Applies one domain's weights to arrays of any staggering, level count and device."""

    def __init__(self, weights: BlendWeights, z_full_m: np.ndarray | None, lid_m):
        self.weights = weights
        ny, nx = weights.mass.shape
        self.plane = {(ny, nx): weights.mass, (ny, nx + 1): weights.u, (ny + 1, nx): weights.v}
        self.lid = {}
        if z_full_m is not None:
            z_full = np.asarray(z_full_m, dtype=np.float64)        # (nz + 1, ny, nx), metres above sea level
            z_half = 0.5 * (z_full[1:] + z_full[:-1])
            for z in (z_full, z_half):
                mass = lid_factor(z, lid_m)
                self.lid[(z.shape[0], ny, nx)] = mass
                self.lid[(z.shape[0], ny, nx + 1)] = _faces(mass, 2)
                self.lid[(z.shape[0], ny + 1, nx)] = _faces(mass, 1)
        self._device = {}
        self._lock = threading.Lock()
        self.blended, self.switched, self.untouched, self.unchanged = [], [], [], []

    def weight_for(self, shape, xp):
        found = self._weights(shape, xp)
        return None if found is None else found[0]

    def _weights(self, shape, xp):
        """``(weight, active, inactive)`` for one array shape on one device, made once."""
        plane = self.plane.get(tuple(shape[-2:]))
        if plane is None:
            return None
        key = (tuple(shape), xp.__name__)
        with self._lock:
            if key not in self._device:
                weight = plane
                if len(shape) == 3 and tuple(shape) in self.lid:
                    weight = plane[None, :, :] * self.lid[tuple(shape)]
                elif len(shape) >= 3:
                    weight = np.broadcast_to(plane, shape)
                weight = xp.asarray(weight)
                active = weight > 0.0
                self._device[key] = (weight, active, ~active, bool(xp.any(active)))
            return self._device[key]

    def array(self, name: str, outside, inside):
        """The blend of two arrays (a new array of outside's dtype), or None to keep outside's as it is.

        The same decisions and the same float64 arithmetic as the original reading, without its gathered
        copies: the finite and equality tests read the whole arrays under the inactive mask, and the
        whole-number test stops at the first sample that is not whole.  Named breakage: blending a 518 x 380
        x 49 start into its outside took 29.3 s of a 96.4 s start state (storm-scale member,
        2026-12-11, ``start_blend`` in root_initialize_steps)."""
        if not (_is_float_array(outside) and _is_float_array(inside)) or outside.shape != inside.shape:
            return None
        xp = _xp(outside)
        weights = self._weights(outside.shape, xp)
        if weights is None:
            self.untouched.append(name)
            return None
        weight, active, inactive, any_active = weights
        if not any_active:
            return None
        base = outside.astype(xp.float64)
        incoming = xp.asarray(inside).astype(xp.float64)
        bad = ~xp.isfinite(incoming)
        bad &= active
        if bool(bad.any()):
            raise BlendRefusal(f"the inside start's {name} is not finite where it is blended in")
        del bad
        same = base == incoming
        same |= inactive
        if bool(same.all()):
            # The two starts agree wherever the inside weighs (a time-level
            # copy, a tendency or a scratch array both start at zero, a field
            # both take from the statics): nothing is written.
            self.unchanged.append(name)
            return None
        del same
        leaf = name.rsplit(".", 1)[-1].rsplit("[", 1)[-1].strip("]'\"").lower()
        # A flag or a category: whole numbers in both starts, and small ones.  Breakage the bound prevents: an
        # aerosol number concentration (nwfa, ~1e8 per kg) is whole in float32 everywhere and was switched at
        # w >= 0.5 instead of blended.
        whole = (_all_whole(base, xp) and _all_whole(incoming, xp)
                 and float(xp.abs(base).max()) <= FLAG_MAX and float(xp.abs(incoming).max()) <= FLAG_MAX)
        if leaf in SWITCHED or whole:
            # A flag held as a float is never averaged: each element takes the start that weighs more.
            result = xp.where(weight >= 0.5, incoming, base)
            self.switched.append(name)
        else:
            # base + weight * (incoming - base), the same three IEEE operations in place.
            result = incoming
            result -= base
            result *= weight
            result += base
            self.blended.append(name)
        return result.astype(outside.dtype)


#: Elements read before a whole-number test reads a whole array: a physical field fails within them.
_WHOLE_SAMPLE = 4096


def _all_whole(values, xp) -> bool:
    """``array_equal(values, round(values))``, stopping at a first sample that is not whole."""
    flat = values.reshape(-1)
    head = flat[:_WHOLE_SAMPLE]
    if not bool(xp.array_equal(head, xp.round(head))):
        return False
    return bool(xp.array_equal(values, xp.round(values)))


def _independent(arrays) -> bool:
    """Whether no two host arrays may share memory (a device array keeps the one-by-one order)."""
    if any(not isinstance(array, np.ndarray) for array in arrays):
        return False
    for i, first in enumerate(arrays):
        for second in arrays[i + 1:]:
            if np.may_share_memory(first, second):
                return False
    return True


#: How many arrays a blend works on at once (numpy releases the interpreter lock inside its loops).
_BLEND_WORKERS = max(1, min(16, (os.cpu_count() or 1)))
_IN_BLEND_WORKER = threading.local()


def _each(function, items):
    """``[function(item) for item in items]``, several at once at the top level, in order."""
    items = list(items)
    if len(items) < 2 or _BLEND_WORKERS < 2 or getattr(_IN_BLEND_WORKER, "active", False):
        return [function(item) for item in items]

    def run(item):
        _IN_BLEND_WORKER.active = True
        try:
            return function(item)
        finally:
            _IN_BLEND_WORKER.active = False

    with ThreadPoolExecutor(max_workers=min(_BLEND_WORKERS, len(items)),
                            thread_name_prefix="start-blend") as pool:
        return list(pool.map(run, items))


def _blend_mapping(blender, label, outside: Mapping, inside: Mapping) -> dict:
    out = dict(outside)
    keys = [key for key in outside if key in inside]
    news = _each(lambda key: _blend_value(blender, f"{label}[{key!r}]", outside[key], inside[key]), keys)
    for key, new in zip(keys, news):
        if new is not None:
            out[key] = new
    return out


def _blend_value(blender, label, outside, inside):
    """The blended value, or None when outside's stays as it is."""
    if outside is None or inside is None:
        return None
    if hasattr(outside, "dtype") and hasattr(outside, "shape"):
        return blender.array(label, outside, inside)
    if isinstance(outside, Mapping) and isinstance(inside, Mapping):
        new = _blend_mapping(blender, label, outside, inside)
        changed = any(new[k] is not outside[k] for k in new)
        if not changed:
            return None
        return MappingProxyType(new) if isinstance(outside, MappingProxyType) else new
    if dataclasses.is_dataclass(outside) and not isinstance(outside, type) and type(outside) is type(inside):
        changes = {}
        for f in dataclasses.fields(outside):
            if not f.init:
                continue
            new = _blend_value(blender, f"{label}.{f.name}", getattr(outside, f.name), getattr(inside, f.name))
            if new is not None:
                changes[f.name] = new
        return dataclasses.replace(outside, **changes) if changes else None
    return None


def blend_state_in_place(blender, label, outside, inside) -> None:
    """Every float array attribute of a model state, blended into the outside state's own arrays."""
    pairs = []
    for name, value in list(vars(outside).items()):
        if name in STATE_SKIP or name.startswith("__"):
            continue
        other = getattr(inside, name, None)
        if other is None:
            continue
        if hasattr(value, "dtype") and hasattr(value, "shape"):
            pairs.append((f"{label}.{name}", value, other))
        elif isinstance(value, dict) and isinstance(other, Mapping):
            for key, item in value.items():
                if key in other and hasattr(item, "dtype"):
                    pairs.append((f"{label}.{name}[{key!r}]", item, other[key]))
    # Each array is blended on its own and written into its own outside array, several at once, unless two
    # of them may share memory: then one after another, as a later one reads what an earlier one wrote.
    def blend(pair):
        name, value, other = pair
        new = blender.array(name, value, other)
        if new is not None:
            value[...] = new
    if _independent([value for _, value, _ in pairs]):
        _each(blend, pairs)
    else:
        for pair in pairs:
            blend(pair)


class StartBlender:
    """One domain's blend of an inside start into an outside start.

    :meth:`result` writes the blended state into the outside start's own state arrays (that state is the run's
    start, and the first boundary record is made from it) and returns the outside initialization result with its
    other float arrays blended; :meth:`value` blends any other pair the two starts produced the same way (the
    mapped surface fields, the soil router's output); :meth:`receipt` says what was done."""

    def __init__(self, row, weights: BlendWeights, outside_result):
        geopotential = getattr(outside_result, "total_geopotential", None)
        if geopotential is None:
            geopotential = _host(outside_result.base.phb) + _host(outside_result.state.php)
        self.row, self.weights = row, weights
        self._blender = _Blender(weights, _host(geopotential) / GRAVITY, row["lid_taper_m"])

    def result(self, outside_result, inside_result):
        blend_state_in_place(self._blender, "state", outside_result.state, inside_result.state)
        names = [f.name for f in dataclasses.fields(outside_result)
                 if f.name not in ("state", "base", "coord") and f.init]
        news = _each(lambda name: _blend_value(self._blender, f"result.{name}", getattr(outside_result, name),
                                               getattr(inside_result, name, None)), names)
        changes = {name: new for name, new in zip(names, news) if new is not None}
        return dataclasses.replace(outside_result, **changes) if changes else outside_result

    def value(self, label, outside, inside):
        new = _blend_value(self._blender, label, outside, inside)
        return outside if new is None else new

    def receipt(self, **extra) -> dict[str, Any]:
        return {**self.weights.receipt(), **extra,
                "arrays_blended": sorted(set(self._blender.blended)),
                "arrays_switched": sorted(set(self._blender.switched)),
                "arrays_equal_in_both": len(set(self._blender.unchanged)),
                "arrays_other_staggering": sorted(set(self._blender.untouched))}


def _host(array):
    get = getattr(array, "get", None)
    return np.asarray(get() if callable(get) and type(array).__module__.startswith("cupy") else array)


__all__ = ["BLENDS_SCHEMA", "RECEIPT_SCHEMA", "BlendRefusal", "BlendWeights", "StartBlender", "blend_row",
           "blend_rows", "blend_weights", "check_domain", "check_initial_source_domain", "clamped_grid", "edge_factor", "inside_distance_km",
           "lid_factor", "refusal", "smoothstep"]
