# SPDX-License-Identifier: Apache-2.0
"""The noise twin of ``woof hex hillclimb edit``: the control's start with theta one float32 ulp higher in one value,
run beside the members, and the envelope its difference from the control draws.

A float32 forecast cannot keep a local change local.  Round-off travels at the scheme's numerical domain of dependence
(every split step, Runge-Kutta stage and acoustic substep reaches one ring further) and physics thresholds amplify it,
so a one-ulp change in one cell differs across the globe within hours: on the 120 km gfs_v17 globe at 6 h, the
column-maximum theta difference beyond 10,000 km had a median of 0.015 K and a largest of 4.8 K for a one-ulp twin,
and 0.015 K and 3.7 K for a 1 K edit of one cell.  A member's difference map alone cannot tell its edit from that
growth.  The twin can: where a
member's |difference| is at or under the twin's largest |difference| over the cell and its neighbours ``noise.rings``
rings out (the noise envelope), the cell is marked within noise.

Products: ``products/noise/envelope.npz`` (the envelope per map and hour, on the mesh's cells),
``products/noise/<member>-within-noise.npz`` (the marks, True within noise), a ``noise`` row in each member's numbers,
and maps drawn on the native mesh by the Rust renderer (``meshdiff:`` and ``mesh:``): each member's difference beyond
noise (cells within noise drawn as zero) and the envelope itself.

Experimental: nothing here runs unless ``hillclimb edit`` is typed.  In a set of two or more members the twin runs
unless ``noise.member`` is off (``--no-noise``).
"""
from __future__ import annotations

import datetime as _dt
import math
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

#: The twin's one changed value: theta at this model level (0-based) of the cell nearest the members' edits.
TWIN_FIELD = "theta"
TWIN_LEVEL = 10
_RENDERED = re.compile(r"^RENDERED\s+(\S+)\s+(.+\.png)\s*$")


# ------------------------------------------------------------------------------------------------ the twin
def twin_site(init: Path, regions: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """The cell and level the twin changes: the cell nearest the centre of every member's edit footprint (cell 0 when
    no member edits the state), level TWIN_LEVEL (or the top level of a shallower grid)."""
    from netCDF4 import Dataset
    from ..netcdf_lock import NETCDF
    from .edit_geometry import unit_vectors
    with NETCDF, Dataset(init) as ds:
        lat = np.asarray(ds["latCell"][:], np.float64)
        lon = np.asarray(ds["lonCell"][:], np.float64)
        levels = ds.dimensions["nVertLevels"].size
    xyz = unit_vectors(lat, lon)
    found = [np.asarray(cells, np.int64) for cells in regions.values() if np.size(cells)]
    if found:
        centre = xyz[np.unique(np.concatenate(found))].sum(axis=0)
        centre /= np.linalg.norm(centre)
        cell, chosen = int(np.argmax(xyz @ centre)), "the cell nearest the centre of the members' edits"
    else:
        cell, chosen = 0, "cell 0: no member edits the state"
    return {"cell": cell, "level": min(TWIN_LEVEL, levels - 1), "lat": math.degrees(lat[cell]),
            "lon": (math.degrees(lon[cell]) + 180.0) % 360.0 - 180.0, "chosen": chosen}


def make_twin(state_in: Path | str, state_out: Path | str, cell: int, level: int) -> dict[str, Any]:
    """``state_out``: ``state_in`` byte for byte but for theta at (cell, level), one float32 ulp higher (in the file's
    own type: a float64 file takes the next float32 value above the one the forecast reads).  No other byte moves,
    no attribute is added."""
    from netCDF4 import Dataset
    from ..netcdf_lock import NETCDF
    from .edit_apply import _sha256
    began = time.monotonic()
    state_in, state_out = Path(state_in), Path(state_out)
    state_out.parent.mkdir(parents=True, exist_ok=True)
    pending = state_out.with_name(state_out.name + ".part")
    shutil.copyfile(state_in, pending)
    with NETCDF, Dataset(pending, "r+") as ds:
        v = ds[TWIN_FIELD]
        v.set_auto_maskandscale(False)
        index = (0, cell, level) if v.dimensions and v.dimensions[0] == "Time" else (cell, level)
        before = np.asarray(v[index]).astype(v.dtype)
        before32 = np.float32(before)
        after32 = np.nextafter(before32, np.float32(np.inf))
        after = np.asarray(after32).astype(v.dtype)
        v[index] = after
        dtype = str(v.dtype)
    pending.replace(state_out)
    return {"kind": "noise twin", "field": TWIN_FIELD, "cell": int(cell), "level": int(level), "dtype": dtype,
            "before": float(before), "after": float(after),
            "float32_bits": [int(np.asarray(before32).view(np.uint32)), int(np.asarray(after32).view(np.uint32))],
            "values_changed": 1, "sha256_in": _sha256(state_in), "sha256_out": _sha256(state_out),
            "init_out": str(state_out), "seconds": round(time.monotonic() - began, 3)}


# ------------------------------------------------------------------------------------------------ the envelope
def neighbours(*paths: Path | str) -> np.ndarray:
    """Each cell's neighbours (cells x maxEdges, 0-based; the cell count where a slot is empty), from the first file
    that carries cellsOnCell."""
    from netCDF4 import Dataset
    from ..netcdf_lock import NETCDF
    for path in paths:
        if path is None or not Path(path).is_file():
            continue
        with NETCDF, Dataset(path) as ds:
            if "cellsOnCell" not in ds.variables or "nEdgesOnCell" not in ds.variables:
                continue
            coc = np.asarray(ds["cellsOnCell"][:], np.int64)
            count = np.asarray(ds["nEdgesOnCell"][:], np.int64)
        n = coc.shape[0]
        used = (np.arange(coc.shape[1])[None, :] < count[:, None]) & (coc > 0)
        return np.where(used, coc - 1, n)
    raise FileNotFoundError(f"no cellsOnCell in {', '.join(str(p) for p in paths if p is not None)}")


def envelope(twin_abs: np.ndarray, near: np.ndarray, rings: int) -> np.ndarray:
    """The twin's largest |difference| over each cell and its neighbours ``rings`` rings out."""
    out = np.asarray(twin_abs, np.float64).copy()
    for _ in range(int(rings)):
        padded = np.concatenate([out, [-np.inf]])
        out = np.maximum(out, padded[near].max(axis=1))
    return out


def within_noise(diff: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """True where a member's |difference| is at or under the noise (the envelope, or the twin's own |difference|)."""
    return np.abs(np.asarray(diff, np.float64)) <= np.asarray(noise, np.float64)


def _fraction(mask: np.ndarray, area: np.ndarray, scope: np.ndarray | None) -> float | None:
    if scope is not None:
        mask, area = mask[scope], area[scope]
    total = float(area.sum())
    return float(area[mask].sum() / total) if total > 0 else None


def marks(diff: np.ndarray, noise: np.ndarray, twin_abs: np.ndarray, area: np.ndarray,
          window: np.ndarray | None) -> tuple[np.ndarray, dict[str, Any]]:
    """(the within-noise marks, their numbers): area fractions within noise (by the envelope, and cell by cell
    against the twin's own |difference|), the member's difference over the cells beyond noise, and the envelope."""
    within = within_noise(diff, noise)
    by_cell = within_noise(diff, twin_abs)
    scopes = {"globe": None}
    if window is not None:
        scopes.update(window=window, outside_window=~window)
    beyond = ~within
    out: dict[str, Any] = {
        "within_noise_area_fraction": {k: _fraction(within, area, s) for k, s in scopes.items()},
        "within_noise_cell_by_cell_area_fraction": {k: _fraction(by_cell, area, s) for k, s in scopes.items()},
        "beyond_noise": {}, "envelope": {}}
    for key, scope in scopes.items():
        pick = beyond if scope is None else beyond & scope
        d = np.abs(diff[pick])
        out["beyond_noise"][key] = ({"cells": int(pick.sum()), "max_abs": float(d.max()),
                                     "rms": float(np.sqrt(np.sum(area[pick] * d * d) / np.sum(area[pick])))}
                                    if d.size else {"cells": 0})
        e = noise if scope is None else noise[scope]
        a = area if scope is None else area[scope]
        out["envelope"][key] = {"max": float(e.max()), "mean": float(np.sum(a * e) / np.sum(a))} if e.size else {}
    if window is not None:
        total = float(area[beyond].sum())
        out["beyond_noise_area_in_window_fraction"] = (float(area[beyond & window].sum() / total) if total > 0
                                                       else None)
    return within, out


def start_frame_difference(control: Path, twin: Path) -> dict[str, Any]:
    """The values of the twin's first history frame that differ from the control's, by field (the twin's start reads
    one value apart; a field beside it that differs was derived from it)."""
    from netCDF4 import Dataset
    from ..netcdf_lock import NETCDF
    out: dict[str, int] = {}
    with NETCDF, Dataset(control) as a, Dataset(twin) as b:
        for name, v in b.variables.items():
            if name not in a.variables or ("nCells" not in v.dimensions and "nEdges" not in v.dimensions):
                continue
            x, y = np.asarray(a[name][...]), np.asarray(v[...])
            if x.shape != y.shape:
                continue
            count = int(np.count_nonzero(x != y))
            if count:
                out[name] = count
    return {"frame": twin.name, "values_differing": out}


# ------------------------------------------------------------------------------------------------ maps
def write_mesh_fields(path: Path, fields: Mapping[str, tuple[np.ndarray, str]], valid: _dt.datetime,
                      start: str | None) -> Path:
    """A small native-mesh history the renderer's mesh products read: one valid time, the named cell fields."""
    from netCDF4 import Dataset
    from ..netcdf_lock import NETCDF
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = valid.strftime("%Y-%m-%d_%H:%M:%S")
    n = len(next(iter(fields.values()))[0])
    with NETCDF, Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("StrLen", 64)
        ds.createDimension("nCells", n)
        xtime = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
        xtime[0, :] = np.array(list(stamp.ljust(64)), "S1")
        for name, (values, units) in fields.items():
            v = ds.createVariable(name, "f4", ("Time", "nCells"))
            v[0, :] = np.asarray(values, np.float32)
            v.units = units
        if start:
            ds.setncattr("config_start_time", start)
    return path


#: How far a map's colours may reach, times a power of ten: ten bands a side of any of them have plain edges.
REACHES = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
#: The share of the cells a map's colours cover where no difference is shared with the cells around it.
COLOUR_SHARE = 0.99


def plain_reach(value: float) -> float:
    """The next of REACHES, times a power of ten, at or above ``value``."""
    base = 10.0 ** math.floor(math.log10(value))
    return next((float(f"{step * base:.6g}") for step in REACHES if value <= step * base * (1.0 + 1e-6)), 10.0 * base)


def shared_extent(difference: np.ndarray, near: np.ndarray, shown: np.ndarray | None = None) -> tuple[float, float]:
    """Of one frame, among the cells ``shown``: the largest |difference| that a cell shares with most of its neighbours
    (the median over the cell and the cells ``near`` names), and the share COLOUR_SHARE of the cells that differ."""
    values = np.append(np.asarray(difference, np.float64), np.nan)
    values[~np.isfinite(values)] = np.nan
    pick = np.arange(values.size - 1) if shown is None else np.flatnonzero(shown)
    pick = pick[np.nan_to_num(values[pick]) != 0.0]
    if not pick.size:
        return 0.0, 0.0
    block = np.concatenate([values[pick][:, None], values[near[pick]]], axis=1)
    return float(np.abs(np.nanmedian(block, axis=1)).max()), float(np.quantile(np.abs(values[pick]), COLOUR_SHARE))


def colour_reach(extents: Sequence[tuple[float, float]]) -> float | None:
    """How far either side of zero a difference map's colours reach, one number for every frame whose
    :func:`shared_extent` is given: the largest difference that a cell shares with most of its neighbours, rounded up to a
    plain number; where only single cells differ, the share of them; None where nothing does.

    THE TWO BREAKAGES THIS PREVENTS (60 km sets of 19 and 20 Dec 2026). Spanned to the one largest cell, the 2 m
    temperature map ran from -10 to 10 K for differences of some tenths over three continents, and looked empty. Held to
    the 99th percentile of the whole globe, a 500 hPa height map stopped at 8 m where its own window reached 46 m, and
    the centre of the change was one flat colour."""
    reach = max((e[0] for e in extents), default=0.0) or max((e[1] for e in extents), default=0.0)
    return plain_reach(reach) if reach > 0.0 else None


def envelope_top(envelopes: Sequence[np.ndarray], shown: np.ndarray | None = None) -> float | None:
    """The top of the envelope maps' colours, one number for every frame given: the 99th percentile of the frame where
    it is largest, among the cells ``shown``, rounded up to a plain number."""
    tops = [float(np.quantile(v[np.isfinite(v)], COLOUR_SHARE)) for v in
            (np.asarray(e, np.float64) if shown is None else np.asarray(e, np.float64)[shown] for e in envelopes)
            if np.isfinite(v).any()]
    return plain_reach(max(tops)) if tops and max(tops) > 0.0 else None


def in_bounds(lat: np.ndarray, lon: np.ndarray, bounds: str) -> np.ndarray:
    """The cells (degrees) inside a view's W,E,S,N."""
    west, east, south, north = (float(v) for v in bounds.split(","))
    return (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)


def window_bounds(window: Mapping[str, Any]) -> str:
    """W,E,S,N of the edits view around a window (the same width and 0.7 aspect as the other edits maps)."""
    half_w = min(float(window["radius_km"]), 4500.0)
    half_h = 0.7 * half_w
    lat, lon = float(window["lat"]), float(window["lon"])
    dlat = half_h / 111.2
    dlon = half_w / (111.2 * max(math.cos(math.radians(lat)), 0.2))
    return (f"{max(-180.0, lon - dlon):.3f},{min(180.0, lon + dlon):.3f},"
            f"{max(-90.0, lat - dlat):.3f},{min(90.0, lat + dlat):.3f}")


def render_mesh(renderer: Path, products: Sequence[str], subject: Path, out_dir: Path, *, grid: Path,
                store: Path, reference: Path | None = None, labels: tuple[str, str] | None = None,
                bounds: str | None = None) -> tuple[dict[str, Path], str | None]:
    """Draw mesh products of ``subject`` (``meshdiff:`` against ``reference``) with the Rust renderer; returns
    ({slug: picture}, the failure's words or None)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [str(renderer), "--store-root", str(store), "--out-dir", str(out_dir), "--products", ",".join(products),
               "--mesh-grid", str(grid)]
    if reference is not None:
        command += ["--mesh-reference", str(reference)]
    if labels is not None:
        command += ["--mesh-labels", ",".join(labels)]
    if bounds is not None:
        command += ["--mesh-bounds", bounds]
    command.append(str(subject))
    done = subprocess.run(command, capture_output=True, text=True)
    pictures = {}
    for line in done.stdout.splitlines():
        found = _RENDERED.match(line.strip())
        if found:
            pictures[found.group(1)] = Path(found.group(2))
    failure = None if done.returncode == 0 else f"rw_wrfbatch exited {done.returncode}: {done.stderr.strip()[-400:]}"
    return pictures, failure


__all__ = ["TWIN_FIELD", "TWIN_LEVEL", "twin_site", "make_twin", "neighbours", "envelope", "within_noise", "marks",
           "start_frame_difference", "write_mesh_fields", "shared_extent", "colour_reach", "envelope_top", "plain_reach", "in_bounds",
           "window_bounds", "render_mesh"]
