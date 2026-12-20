"""A run's vertical grid, written once beside its history: ``<out>/meta/zgrid.nc``.

What it holds. The fields the run's later commands read from an init file, and nothing else: ``zgrid`` (the
model's layer-interface heights, ``nCells x nVertLevelsP1``), ``ter`` (the terrain the model ran on), ``landmask``
and ``ivgtyp`` (the converter's LANDMASK and LU_INDEX), and the 1-D vertical coefficients ``rdzw``, ``fzm``, ``fzp``
and ``dzu`` when the source holds them. Each is copied with its dtype, dimensions and attributes; no value is
computed here. The file is written by the forecast door when the forecast ends (however it ended, once history is on
disk), from the files the run itself read: the vertical grid from the history's own ``zgrid`` when the frames carry
it (the MPAS-physics route), else from the native invariant file the run read it from, else from the init (the
ArWen-physics route reads its vertical grid from those and writes no ``zgrid`` in its frames); the terrain from the
history's own ``ter`` when it carries one; the land fields from the init. The history frames are not touched.

Who reads it. ``woof hex store`` (and so ``woof hex globe``, whose keeper it runs) and ``woof hex products`` take
it as the converter's ``--init`` when no ``--init`` is given and the run's receipt names no init that is still there;
``woof hex levels`` finds ``RUN/meta/zgrid*.nc`` by itself. A run folder kept or copied without its init keeps its
height products (pressure levels, heights above ground, soundings, the column store) with no hand-built init.

THE BREAKAGE THIS PREVENTS (the 20 km, 127-level ``tempo_edmf`` globe of 25 Nov 2026): its history, grid and static
files carry no ``zgrid``, the frames were kept without the init, and the store could make no height-based product
until an init was built by hand from the static file plus the init's vertical fields. The static file's ``ter`` is
the raw terrain (up to 888 m from the terrain the model ran on), so it could not stand in.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

#: Where the forecast door writes the file, relative to the run's ``--out``.
VERTICAL_FILE = Path("meta") / "zgrid.nc"
#: The schema the file's global attribute names.
SCHEMA = "gpuwm-hex.run-vertical/v1"
#: The init-shaped fields the file holds: what the converter, the sounding points and the levels writer read from an
#: init (``rw_mpas`` FIELD_MAP init rows: zgrid, landmask, ivgtyp), the terrain, and the 1-D vertical coefficients.
CELL_FIELDS = ("zgrid", "ter", "landmask", "ivgtyp")
COLUMN_FIELDS = ("rdzw", "fzm", "fzp", "dzu")


def vertical_file(run: Path) -> Path:
    return Path(run) / VERTICAL_FILE


def find_vertical_file(run: Path | None, histories: Iterable[Path] = ()) -> Path | None:
    """The run's own ``meta/zgrid.nc``: in the run folder, else beside (or one up from) its history frames."""

    folders: list[Path] = []
    if run is not None:
        folders.append(Path(run))
    for history in histories:
        parent = Path(history).parent
        folders += [parent, parent.parent]
    seen: set[Path] = set()
    for folder in folders:
        if folder in seen:
            continue
        seen.add(folder)
        candidate = folder / VERTICAL_FILE
        if candidate.is_file():
            return candidate
    return None


def resolve_init(explicit: str | None, receipt_init: str | None, run: Path | None,
                 histories: Iterable[Path] = ()) -> tuple[Path | None, str]:
    """The file a run's products read zgrid from, and where it came from, in a phrase.

    ``--init`` when given; else the init the run's receipt names, when it is still there (a run's store and products
    are then the very bytes they were); else the run's own ``meta/zgrid.nc``; else the receipt's init as named (the
    caller's own missing-file refusal names it), else none."""

    if explicit:
        return Path(explicit), "--init"
    if receipt_init and Path(receipt_init).is_file():
        return Path(receipt_init), "the forecast receipt's init"
    own = find_vertical_file(run, histories)
    if own is not None:
        why = "the run's own vertical grid"
        if receipt_init:
            why += f" (the receipt's init {receipt_init} is no longer there)"
        return own, why
    if receipt_init:
        return Path(receipt_init), "the forecast receipt's init"
    return None, "none"


def missing_line(run: Path | None) -> str:
    """The one line a command prints when a run has no vertical grid at all."""

    return (f"no vertical grid for {run}: no --init, no init named by its receipt, and no {VERTICAL_FILE} (a forecast "
            "door of this version writes it beside the history); the height products (pressure levels, heights above "
            "ground, soundings, the column store) are not made. Pass --init INIT.nc, the init the run started from")


def _copy(source, target, name: str) -> None:
    """One variable, its dtype, attributes and words as stored; a per-record one (a frame's ``ter``) as its first
    record, under the init's own dimensions."""

    variable = source.variables[name]
    dims = tuple(dim for dim in variable.dimensions if dim != "Time")
    for dim in dims:
        if dim not in target.dimensions:
            target.createDimension(dim, len(source.dimensions[dim]))
    attributes = {key: variable.getncattr(key) for key in variable.ncattrs()}
    fill = attributes.pop("_FillValue", None)
    copy = target.createVariable(name, variable.dtype, dims, fill_value=fill)
    copy.setncatts(attributes)
    variable.set_auto_maskandscale(False)
    copy.set_auto_maskandscale(False)
    copy[...] = variable[0, ...] if len(dims) < len(variable.dimensions) else variable[...]


def write_vertical_file(out: Path, *, init: Path, grid_source: Path | None = None,
                        history: Path | None = None, static: Path | None = None) -> Path:
    """Write ``<out>/meta/zgrid.nc`` (atomically; an existing file is replaced) and return its path.

    ``grid_source`` is the file the run read its vertical grid from (the native invariant file, else the init);
    ``history`` is a frame of the run, whose own ``zgrid`` and ``ter`` win when it carries them; ``static`` stands in
    for a land field the init lacks.

    Every netCDF call holds the process-wide netCDF lock (woof.hex.netcdf_lock): a resident moving process writes
    this file as its segment closes, the second its next segment's preparation starts reading on its own thread."""

    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF

    target_path = vertical_file(out)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    partial = target_path.with_name("." + target_path.name + ".partial")
    opened: dict[Path, object] = {}

    with NETCDF:
        def dataset(path: Path | None):
            if path is None or not Path(path).is_file():
                return None
            key = Path(path)
            if key not in opened:
                opened[key] = Dataset(str(key))
            return opened[key]

        try:
            frame, grid, start, land = dataset(history), dataset(grid_source or init), dataset(init), dataset(static)
            if start is None:
                raise FileNotFoundError(f"the run's init {init} is not there")
            sources = {"zgrid": (frame, grid, start), "ter": (frame, start, grid), "landmask": (start, land),
                       "ivgtyp": (start, land), **{name: (frame, grid, start) for name in COLUMN_FIELDS}}
            taken: dict[str, str] = {}
            with Dataset(str(partial), "w", format="NETCDF4_CLASSIC") as target:
                for name in (*CELL_FIELDS, *COLUMN_FIELDS):
                    source = next((ds for ds in sources[name] if ds is not None and name in ds.variables), None)
                    if source is None:
                        if name == "zgrid":
                            raise ValueError(f"no zgrid in {history}, {grid_source or init} or {init}")
                        continue
                    _copy(source, target, name)
                    taken[name] = Path(source.filepath()).name
                target.setncattr("schema", SCHEMA)
                target.setncattr("source_files", "; ".join(f"{name} from {where}" for name, where in taken.items()))
                target.setncattr("about", "the run's vertical grid and land fields, copied (no value computed) from "
                                          "the files the run read, for the converter's --init and the levels writer")
            os.replace(partial, target_path)
        finally:
            for handle in opened.values():
                handle.close()
            if partial.exists():
                partial.unlink()
    return target_path
