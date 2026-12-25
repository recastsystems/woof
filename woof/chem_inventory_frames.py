"""City and industry emissions from a published annual inventory (EDGAR).

``chem_sources = "...,edgar-v81"`` adds the inventory's flux to the rows that
name it, through WRF-Chem's gridded-inventory arithmetic
(:mod:`woof.core.chem_inventory`).  This module gets the files and puts them
on the model grid:

* each field is one pinned zip archive holding one global NetCDF file of a
  flux density (kg m-2 s-1).  It is downloaded once into the emission cache
  (:func:`woof.chem_emission_frames.source_cache_dir`), checked against the
  size and SHA-256 in the source row, and its NetCDF member kept beside it;
* a model cell takes the inventory's mean over the cell (``cell_mean``): the
  model cell is divided into equal parts no wider than a quarter of an
  inventory cell, and each part takes the value of the inventory cell its
  centre lies in.  An inventory value is itself a cell mean, so the emitted
  mass is the inventory's at any model spacing, coarser or finer, up to the
  parts' width at the edges.  The gather runs on the model's card.

The flux is an annual mean and is held for the whole run: no weekly or daily
cycle is invented.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Mapping

__all__ = ["InventoryError", "InventoryFrames", "cell_mean", "fetch",
           "is_inventory", "parts_per_cell"]

EARTH_RADIUS_M = 6370000.0
#: A part's width, as a fraction of an inventory cell.
PART_FRACTION = 0.25


class InventoryError(ValueError):
    """An inventory field cannot be supplied; the message names why."""


def is_inventory(row) -> bool:
    """A source row whose fields are pinned archives of an annual flux."""
    return (getattr(row, "kind", None) == "emission"
            and getattr(row, "remap", None) == "cell_mean"
            and all(isinstance(spec.get("selector"), Mapping) and spec["selector"].get("url")
                    for spec in row.variables.values()))


def fetch(row, *, cache=None, fields=None, progress=None) -> dict:
    """``{field: NetCDF path}``, downloading only what the cache lacks."""
    from woof.chem_emission_frames import source_cache_dir
    from woof.chem_source_netcdf import file_sha256
    from woof.fetch_routes import _download_object

    say = progress or (lambda text: print(text, file=sys.stderr, flush=True))
    cache = Path(cache) if cache is not None else source_cache_dir(row.name)
    cache.mkdir(parents=True, exist_ok=True)
    paths = {}
    for field in fields or sorted(row.variables):
        pin = row.variables[field]["selector"]
        path = cache / pin["member"]
        note = path.with_suffix(path.suffix + ".receipt.json")
        if path.is_file() and note.is_file():
            kept = json.loads(note.read_text())
            if (kept["archive_sha256"] == pin["archive_sha256"]
                    and kept["sha256"] == file_sha256(path)):
                paths[field] = path
                continue
        say(f"emission: downloading {row.name} {field} "
            f"({pin['archive_bytes'] / 1e6:.0f} MB; kept for later runs)")
        with tempfile.TemporaryDirectory(dir=cache) as scratch:
            archive = Path(scratch) / pin["archive"]
            got = _download_object(pin["url"], archive, magic="PK")
            if (got["bytes"], got["sha256"]) != (pin["archive_bytes"], pin["archive_sha256"]):
                raise InventoryError(
                    f"{row.name}: {pin['url']} gave {got['bytes']} bytes with SHA-256 "
                    f"{got['sha256']}, not the pinned {pin['archive_bytes']} and "
                    f"{pin['archive_sha256']}; the publisher changed the file or the "
                    "download was altered, so it is not used")
            with zipfile.ZipFile(archive) as bundle:
                bundle.extract(pin["member"], scratch)
            (Path(scratch) / pin["member"]).replace(path)
        note.write_text(json.dumps({**got, "archive_sha256": pin["archive_sha256"],
                                    "sha256": file_sha256(path)}, sort_keys=True) + "\n")
        paths[field] = path
    return paths


def read(row, field: str, path):
    """The global flux as float32 ``(nlat, nlon)``, south to north from -90."""
    import numpy as np
    from woof import netcdf_bridge

    spec, grid = row.variables[field], row.grid
    shape = (grid["nlat"], grid["nlon"])
    with netcdf_bridge.open_dataset(path) as dataset:
        variable = dataset.variables[spec["selector"]["variable"]]
        if getattr(variable, "units", None) not in (spec["units"], None):
            raise InventoryError(f"{row.name} {field}: the file is in {variable.units!r}, the row in "
                                 f"{spec['units']!r}; the emission would have the wrong scale")
        latitude = np.asarray(dataset.variables["lat"][:], dtype=np.float64)
        longitude = np.asarray(dataset.variables["lon"][:], dtype=np.float64)
        values = np.asarray(variable[:], dtype=np.float32)
    values = values.reshape(values.shape[-2:])
    step = grid["spacing_deg"]
    for axis, first, count in ((latitude, grid["lat_first"], shape[0]),
                               (longitude, grid["lon_first"], shape[1])):
        if axis.size != count or abs(axis[0] - first) > 1e-3 or abs(
                axis[-1] - (first + step * (count - 1))) > 1e-3:
            raise InventoryError(f"{row.name} {field}: the file's coordinates are not the row's grid; "
                                 "cities would be put in the wrong place")
    if values.shape != shape:
        raise InventoryError(f"{row.name} {field}: the flux is {values.shape}, the row's grid {shape}")
    return np.where(np.isfinite(values) & (values > 0), values, np.float32(0))


def parts_per_cell(row, latitude, dx_m: float, map_factors) -> int:
    """Parts along each side of a model cell (see the module docstring)."""
    import numpy as np

    widest = float(np.abs(np.asarray(latitude)).max())
    inventory_m = math.radians(row.grid["spacing_deg"]) * EARTH_RADIUS_M * max(
        math.cos(math.radians(widest)), 0.05)
    cell_m = float(dx_m) / float(np.asarray(map_factors).min())
    return max(1, math.ceil(cell_m / (PART_FRACTION * inventory_m)))


def cell_mean(flux, row, latitude, longitude, parts: int):
    """The inventory's mean over every model cell, float32 on the card."""
    import cupy as cp

    lat = cp.asarray(latitude, dtype=cp.float64)
    lon = cp.asarray(longitude, dtype=cp.float64)
    grid = row.grid
    step, nlat, nlon = grid["spacing_deg"], grid["nlat"], grid["nlon"]

    def slopes(values, wrap):
        out = []
        for axis in (0, 1):
            if values.shape[axis] == 1:
                out.append(cp.zeros_like(values))
                continue
            across = cp.diff(values, axis=axis)
            if wrap:
                across = (across + 180.0) % 360.0 - 180.0
            first, last = [slice(None)] * 2, [slice(None)] * 2
            first[axis], last[axis] = slice(0, 1), slice(-1, None)
            wide = cp.concatenate((across[tuple(first)], across, across[tuple(last)]), axis=axis)
            low, high = [slice(None)] * 2, [slice(None)] * 2
            low[axis], high[axis] = slice(0, -1), slice(1, None)
            out.append(0.5 * (wide[tuple(low)] + wide[tuple(high)]))
        return out

    lat_j, lat_i = slopes(lat, False)
    lon_j, lon_i = slopes(lon, True)
    flux = cp.asarray(flux, dtype=cp.float32)
    total = cp.zeros(lat.shape, dtype=cp.float64)
    for b in range(parts):
        for a in range(parts):
            dj, di = (b + 0.5) / parts - 0.5, (a + 0.5) / parts - 0.5
            y = lat + dj * lat_j + di * lat_i
            x = lon + dj * lon_j + di * lon_i
            j = cp.clip(cp.floor((y - grid["lat_first"]) / step + 0.5), 0, nlat - 1).astype(cp.int32)
            i = (cp.floor((x - grid["lon_first"]) / step + 0.5) % nlon).astype(cp.int32)
            total += flux[j, i]
    return (total / (parts * parts)).astype(cp.float32)


class InventoryFrames:
    """The inventory on one domain's mass grid, read once and held.

    ``at(source, field, valid_time)`` is the call of every other frame
    provider; an annual mean is the same at every time.
    """

    def __init__(self, table, *, latitude, longitude, map_factors, dx_m, cache=None):
        self.table = table
        self.latitude, self.longitude = latitude, longitude
        self.map_factors, self.dx_m = map_factors, float(dx_m)
        self.cache = cache
        self._planes: dict = {}

    def at(self, source: str, field: str, valid_time=None):
        del valid_time
        plane = self._planes.get((source, field))
        if plane is None:
            row = self.table.sources[source]
            if not is_inventory(row):
                raise InventoryError(f"{source} is not an annual inventory with pinned files")
            path = fetch(row, cache=self.cache, fields=(field,))[field]
            parts = parts_per_cell(row, self.latitude, self.dx_m, self.map_factors)
            plane = self._planes[source, field] = cell_mean(
                read(row, field, path), row, self.latitude, self.longitude, parts)
        return plane


def frames_for_context(ctx):
    """``ctx.frames`` when the driver hands one over, else this domain's own,
    built once and kept on its chemistry state."""
    if getattr(ctx, "frames", None) is not None:
        return ctx.frames
    chem = ctx.state.chem
    frames = getattr(chem, "inventory_frames", None)
    if frames is None:
        import cupy as cp

        frames = chem.inventory_frames = InventoryFrames(
            ctx.table, latitude=cp.asnumpy(cp.asarray(ctx.met("xlat"))),
            longitude=cp.asnumpy(cp.asarray(ctx.met("xlong"))),
            map_factors=cp.asnumpy(cp.asarray(ctx.state.msft)), dx_m=float(ctx.cfg.dx))
    return frames
