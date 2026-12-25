"""The false water of the published global statics, read as land.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.14 and earlier): the land-use data has water, lake and ice in its columns at 180
degrees and the soil data a strip of water 0.48 degrees wide just west of that line. ``rw_mpas_static`` reads both as the
land beside them since 0.7.15, but the 240, 120, 60 and 30 km globes take a ready static published before it. On the 30 km
globe 19 cells of Chukotka and Fiji, up to 770 m above the sea, were sea, and 18 more had water or another class for soil;
on the 60 km globe one cell and eight, on the 120 and 240 km globes one cell's soil layers.

The same files count the blank pixels of the satellite's plant cover, two thirds of every town and nearly all land ice, as
bare ground: London began at 23 % green in July for 43 %. ``rw_mpas_static`` leaves the blank ones out since 0.8. The package
carries what that does to each cell of the four files (data/published-plant-cover, one factor for the twelve months where the
blank pixels are the same all year, else the twelve values; made by tools/make_published_plant_cover.py).

The package carries the right values of those cells (data/published-static-repairs.v1.json), by the checksum of the
published file. The commands that make a start or a sea-surface series read such a file through ``as_read``: a private copy
with the cells repaired, removed afterwards. The published file is never written, and any other file is read as it is. The
forecast takes its land from the start. ``WOOF_HEX_PUBLISHED_STATIC=stored`` leaves the cells as published, and so do
strict numerics and a global run in exact mode: they compare with MPAS-A, whose own static has the same false water.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

ENV = "WOOF_HEX_PUBLISHED_STATIC"
CHOICES = ("repaired", "stored")
TABLE = Path(__file__).with_name("data") / "published-static-repairs.v1.json"
PLANTS = Path(__file__).with_name("data") / "published-plant-cover"
#: What ``rw_mpas_static`` writes into a file whose plant cover is the mean of the pixels that hold a value.
BLANKS = ("rw_mpas_blank_plants", "left out")


def choice() -> tuple[str, str]:
    """(repaired or stored, who chose it)."""
    from . import numerics
    named = os.environ.get(ENV, "").strip().lower()
    if named:
        if named not in CHOICES:
            raise ValueError(f"{ENV}={named!r} is not one of {', '.join(CHOICES)}")
        return named, ENV
    return ("stored", "strict numerics") if numerics.is_strict() else ("repaired", "default")


def environment(mode: str | None) -> dict[str, str]:
    """What a command that makes the start and the forecast sets for its stages: exact mode reads the file as stored,
    unless the caller has named a choice."""
    return {ENV: "stored"} if mode == "exact" and not os.environ.get(ENV, "").strip() else {}


def table(path: str | Path = TABLE) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["meshes"]


def row_of(static: str | Path) -> tuple[str, dict[str, Any]] | None:
    """(mesh, row) when ``static`` is a published file the table has: its size first, then its checksum."""
    size = Path(static).stat().st_size
    for mesh, row in table().items():
        if row["static_bytes"] == size:
            from .file_digest import sha256_file
            if sha256_file(Path(static)) == row["static_sha256"]:
                return mesh, row
    return None


def write_cells(path: Path, row: Mapping[str, Any]) -> None:
    """The row's values written into ``path``: a private copy of the file the row is for, or a start made from it."""
    from netCDF4 import Dataset
    from .netcdf_lock import NETCDF
    with NETCDF, Dataset(str(path), "r+") as data:
        data.set_auto_maskandscale(False)
        for item in row["cells"]:
            for name, value in item["fields"].items():
                if name in data.variables:
                    timed = data[name].dimensions[0] == "Time"
                    data[name][(0, item["cell"]) if timed else item["cell"]] = value


def blanks_left_out(static: str | Path) -> bool:
    """Whether ``static`` says that its plant cover leaves the satellite's blank pixels out."""
    from netCDF4 import Dataset
    from .netcdf_lock import NETCDF
    with NETCDF, Dataset(str(static)) as data:
        return BLANKS[0] in data.ncattrs() and str(data.getncattr(BLANKS[0])) == BLANKS[1]


def write_plant_cover(path: Path, mesh: str, plants: str | Path = PLANTS) -> int:
    """The published mesh's plant cover without the blank pixels, written into ``path``: a private copy of its file, or a
    start made from it. The count of cells, 0 where the package has none for the mesh."""
    file = Path(plants) / f"{mesh}.npz"
    if not file.is_file():
        return 0
    from netCDF4 import Dataset
    from .netcdf_lock import NETCDF
    with np.load(file, allow_pickle=False) as kept:
        cell, factor, whole, months = (kept[name] for name in ("cell", "factor", "whole", "months"))
    with NETCDF, Dataset(str(path), "r+") as data:
        data.set_auto_maskandscale(False)
        if "greenfrac" not in data.variables:
            return 0
        green = np.asarray(data["greenfrac"][...])
        held = green.reshape(-1, green.shape[-1])
        held[cell] = held[cell] * factor[:, None]
        held[whole] = months
        data["greenfrac"][...] = green
        cells = np.concatenate([cell, whole])
        for name, value in (("shdmin", held[cells].min(axis=1)), ("shdmax", held[cells].max(axis=1))):
            if name in data.variables:
                least_most = np.asarray(data[name][...])
                least_most.reshape(-1)[cells] = value
                data[name][...] = least_most
    return int(cells.size)


def complete_start(init: Path, record: Mapping[str, Any] | None) -> None:
    """The same cells in the start that was made while ``as_read`` gave the repaired copy.

    THE BREAKAGE THIS PREVENTS (30 km globe, GFS of 20 Dec 2026 00Z): the start program computes land use, soil and skin
    from the static, but copies the land mask, greenness, deep soil temperature, monthly albedo and soil layers from the
    vertical artifact, which is kept between starts and was made from the published file. The 19 cells had tundra for land
    use and a land mask that said sea."""
    if record is not None and record["form"] == "repaired":
        write_plant_cover(init, record["mesh"])
        write_cells(init, table()[record["mesh"]])


@contextmanager
def as_read(static: str | Path, folder: str | Path,
            say: Callable[[str], None] | None = None) -> Iterator[tuple[Path, dict[str, Any] | None]]:
    """The file a program reads for ``static``, and the record of what was done (None for a file not in the table)."""
    static = Path(static).expanduser()
    found = row_of(static) if static.is_file() else None
    if found is None:
        yield static, None
        return
    mesh, row = found
    form, chosen_by = choice()
    record = {"mesh": mesh, "form": form, "chosen_by": chosen_by, "cells": len(row["cells"]),
              "sea_to_land": row["sea_to_land"], "static_sha256": row["static_sha256"]}
    if form == "stored":
        yield static, record
        return
    copy = Path(folder) / f".{static.name}.{os.getpid()}.repaired"
    try:
        shutil.copyfile(static, copy)
        record["plant_cover_cells"] = write_plant_cover(copy, mesh)
        write_cells(copy, row)
        wet = row["sea_to_land"]
        (say or (lambda text: print(text, file=sys.stderr, flush=True)))(
            f"STATIC  {static.name}: {len(row['cells'])} cell{'s' if len(row['cells']) > 1 else ''} beside 180 degrees "
            f"read without the source data's false water" + (f", {wet} of them land that the file has as sea" if wet else "")
            + f" ({ENV}=stored reads the file as it is)")
        yield copy, record
    finally:
        copy.unlink(missing_ok=True)


def reading(command: Sequence[str], static: Path) -> list[str]:
    """``command`` with ``static`` for its ``--static``, as a new list. The one that goes into a start's record keeps the
    published file's name: a start is made again from its record, and the private copy is gone by then."""
    at = list(command).index("--static") + 1
    return [*command[:at], str(static), *command[at + 1:]]


def start_agrees(init: str | Path, mode: str | None = None) -> bool:
    """Whether a start made earlier holds the form a run in ``mode`` asks for. One without a record (an older version's,
    or on another mesh) is kept: a run that goes on from it must find the same start."""
    try:
        record = json.loads(Path(f"{init}.provenance.json").read_text(encoding="utf-8")).get("published_static")
    except (OSError, ValueError):
        return True
    return record is None or record.get("form") == (environment(mode).get(ENV) or choice()[0])
