"""Where a start's ground albedo, largest snow albedo and drag statistics sit, and the form the run's mode reads.

THE BREAKAGE THIS PREVENTS: ``albedo12m`` and ``snoalb`` are read from 0.05-degree MODIS pixels cut into 3 x 3 parts.
MPAS-A lays the parts from the pixel's centre towards the next pixel (mpas_geotile_manager.F:765), so both fields came
out a third of a pixel, 1.85 km, south-east of their place on every mesh: over the Alps at 1 km up to 34 W/m2 of
absorbed sun in the wrong valley. The boxes of 30-second terrain behind the drag statistics (``var2d`` to ``ol4``) lie
1 to 1.5 pixels, 0.9 to 1.4 km, north and east of their cell by MPAS-A's rule (mpas_init_atm_gwd.F:730-785): in 3 km
cells the terrain's standard deviation came out 26 to 31 % wrong. MPAS-A also counts a missing (water) sample as 0.08 %
of albedo, so land cells on a lake shore were nearly black. ``rw_mpas_static`` mends all three since 0.7.15 and says so
in the file (global attribute ``rw_mpas_subpixels = "centred"``, which a start inherits from its static). A file without
it holds MPAS-A's places: every older static and start, the published statics, and every file MPAS-A made.

The run asks for one form (finding AL1): the centred one, or MPAS-A's in exact mode and with
``--physics-correct-skip AL1``. A start that holds the other form is not refused: ``rw_mpas_static albedo-place`` makes
both fields again on the mesh the start carries, and the background albedo of its date, in a small file the pools read
after the start (seconds; nothing is copied or downloaded). Land ice, sea ice and cells the start has rewritten keep
their values. The drag statistics are moved the same way where the 30-second terrain and land use are on the machine.
The published global meshes (240, 120, 60 and 30 km) come with a ready static, so their machine may hold
no geography: the package carries both forms of their albedo (data/albedo-places, 7 MB), and their drag statistics stay
as published (the terrain's standard deviation is 3 to 4 % from the centred one at 30 km, 2 % at 60 km). Where the file
cannot be made (no builder, no MODIS archive) the run goes on with the start's own values and says so by name, as every
correction does (woof.hex.correct_mode).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

FINDING = "AL1"
ATTRIBUTE = "rw_mpas_subpixels"
CENTRED, NATIVE = "centred", "native"
FILE_SUFFIX = ".albedo-places.nc"
SCHEMA = "gpuwm-hex.albedo-place/v1"
#: The two MODIS archives the fields are made from (WPS_GEOG folder names), and the command that stages them.
DATASETS = ("albedo_modis", "maxsnowalb_modis")
#: The two the drag statistics are made from.
DRAG_DATASETS = ("topo_gmted2010_30s", "landuse_30s")
#: Both forms of the published global meshes, packed by ``rw_mpas_static albedo-place --make-table``.
TABLES = Path(__file__).with_name("data") / "albedo-places"
TABLE_MAGIC = b"RWALBPL1"


def wanted_form(mode: str, correct_skip=()) -> str:
    """The form a run reads: MPAS-A's in exact mode or with AL1 skipped, else centred."""
    return NATIVE if mode == "exact" or FINDING in tuple(correct_skip or ()) else CENTRED


def declared_form(path: str | Path) -> str:
    """The form a static or start says it holds; one that says nothing holds MPAS-A's."""
    from netCDF4 import Dataset
    from .netcdf_lock import NETCDF
    with NETCDF, Dataset(str(path)) as data:
        return CENTRED if ATTRIBUTE in data.ncattrs() and str(data.getncattr(ATTRIBUTE)) == CENTRED else NATIVE


def builder_words(forecast_args: Sequence[Any] | None) -> list[str]:
    """The words a region's static takes for the forecast it is made for: none, or ``--native-subpixels`` (MPAS-A's own
    file, every cut field) when its ``--forecast-arg`` words ask for exact mode."""
    from .global_door import forecast_arg_physics
    return ["--native-subpixels"] if forecast_arg_physics(forecast_args).get("mode") == "exact" else []


def table_for(start: str | Path, tables: str | Path = TABLES) -> Path | None:
    """The packed forms of the published mesh ``start`` is on, by the grid its static names as its own."""
    from netCDF4 import Dataset
    from .netcdf_lock import NETCDF
    with NETCDF, Dataset(str(start)) as data:
        cells = len(data.dimensions["nCells"]) if "nCells" in data.dimensions else None
        try:
            grid = json.loads(data.getncattr("rw_static_provenance_json"))["grid_sha256"]
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
    for table in sorted(Path(tables).glob("*.bin")):
        with table.open("rb") as stream:
            if stream.read(8) != TABLE_MAGIC:
                continue
            header = json.loads(stream.read(int.from_bytes(stream.read(4), "little")))
        if header["grid_sha256"] == grid and header["n_cells"] == cells:
            return table
    return None


def table_with_land(table: Path, start: str | Path, out: Path) -> Path:
    """``table`` for the start's own land: a copy at ``out`` with room for the cells that ``published_static`` made land,
    else ``table`` itself.

    THE BREAKAGE THIS PREVENTS: the packed table is for the land mask of the published file and the builder refuses it on
    any other, so a plain start of the 30 and 60 km globes kept MPAS-A's places on a machine without the geography. The
    new cells hold their right albedo already: their words are zero, which no start holds, and the builder keeps them."""
    import hashlib

    import numpy as np
    from netCDF4 import Dataset
    from .netcdf_lock import NETCDF
    from .published_static import table as repairs
    raw = Path(table).read_bytes()
    size = int.from_bytes(raw[8:12], "little")
    header = json.loads(raw[12:12 + size])
    with NETCDF, Dataset(str(start)) as data:
        land = np.asarray(data["landmask"][:]).reshape(-1).astype(np.uint8)
    said = lambda mask: hashlib.sha256(mask.tobytes()).hexdigest()
    if said(land) == header["landmask_sha256"]:
        return Path(table)
    for row in repairs().values():
        new = np.array([item["cell"] for item in row["cells"] if "landmask" in item["fields"]], dtype=np.int64)
        published = land.copy()
        published[new[new < land.size]] = 0
        if said(published) != header["landmask_sha256"]:
            continue
        kept = published[land != 0] != 0
        words = np.zeros((30, kept.size), dtype=np.uint8)
        words[:, kept] = np.frombuffer(raw, dtype=np.uint8, offset=12 + size).reshape(30, -1)
        text = json.dumps({**header, "land_cells": int(kept.size), "landmask_sha256": said(land)}).encode()
        Path(out).write_bytes(TABLE_MAGIC + len(text).to_bytes(4, "little") + text + words.tobytes())
        return Path(out)
    return Path(table)


def _speaks(builder: Path) -> bool:
    probe = subprocess.run([str(builder), "--abi"], capture_output=True, text=True)
    return "\talbedo-place" in probe.stdout


def place(start: str | Path, wanted: str, out: str | Path, *, geog: str | Path | None = None,
          builder: str | Path | None = None, tables: str | Path = TABLES,
          run: Callable[..., Any] = subprocess.run) -> dict[str, Any]:
    """The record of ``rw_mpas_static albedo-place`` on ``start``: ``file`` is the side file, None when the start
    holds the wanted form already. ``gap`` names what is missing when it cannot be made."""
    from . import engines
    start, out = Path(start).resolve(), Path(out).resolve()
    record: dict[str, Any] = {"schema": SCHEMA, "finding": FINDING, "start": str(start), "wanted": wanted, "file": None}

    def gap(reason: str) -> dict[str, Any]:
        return {**record, "gap": reason}

    try:
        exe = Path(builder) if builder is not None else engines.resolve(engines.STATIC)
    except engines.EngineRefusal as error:
        return gap(f"no rw_mpas_static here ({str(error).splitlines()[0]})")
    if not _speaks(exe):
        return gap(f"{exe} predates albedo-place (hex 0.8.0); unset the setting that names it, or name a newer one")
    if geog is None:
        from .mesh_point import PointPlanRefusal, resolve_geog
        try:
            geog = resolve_geog(None)
        except PointPlanRefusal:
            geog = None
    absent = lambda names: [name for name in names if geog is None or not (Path(geog) / name / "index").is_file()]
    missing, table = absent(DATASETS), table_for(start, tables)
    if missing and table is None:
        return gap(f"the MODIS archive(s) {' and '.join(missing)} are not in {geog or 'any WPS_GEOG folder'}; stage them "
                   f"with `woof fetch-geog --datasets {','.join(DATASETS)}` (82 MB)")
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(f".{out.name}.{os.getpid()}.partial")
    receipt = partial.with_name(partial.name + ".json")
    widened = partial.with_name(partial.name + ".table")
    began = time.monotonic()
    try:
        if table is not None:
            table = table_with_land(table, start, widened)
        result = run([str(exe), "albedo-place", "--start", str(start), "--out", str(partial), "--places", wanted,
                      *(["--table", str(table)] if table is not None else []),
                      *(["--geog", str(geog)] if not missing or (geog is not None and wanted == NATIVE) else []),
                      # A published mesh keeps the drag statistics it was published with, geography or not.
                      *(["--keep-drag"] if table is not None and wanted == CENTRED else []),
                      "--receipt", str(receipt), "--clobber"], capture_output=True, text=True)
        if result.returncode != 0:
            return gap(f"rw_mpas_static albedo-place exited {result.returncode}: "
                       f"{(result.stderr or result.stdout or '').strip()[-400:]}")
        native = json.loads(receipt.read_text(encoding="utf-8"))
        record.update(held=native["held"], fields=native["fields"], background_changed=native["background_changed"],
                      forms_from=native["forms_from"], drag=native.get("drag"),
                      builder=str(exe), seconds=round(time.monotonic() - began, 2))
        if record["drag"] is None and table is None and absent(DRAG_DATASETS) and native["held"] != "both":
            record["drag_kept"] = (f"the drag statistics keep the start's boxes: {' and '.join(absent(DRAG_DATASETS))} "
                                   f"not in {geog or 'any WPS_GEOG folder'}")
        if native["held"] == "neither" and native["output_path"] is None:
            return gap("the start's albedo is neither MPAS-A's MODIS field nor the centred one (another source or "
                       "another archive), so it is left as it is")
        if native["output_path"] is not None:
            os.replace(partial, out)
            record["file"] = str(out)
        return record
    finally:
        partial.unlink(missing_ok=True)
        receipt.unlink(missing_ok=True)
        widened.unlink(missing_ok=True)


def supplier(sources: Sequence[str | Path]) -> Path | None:
    """The file the pools take ``albedo12m`` from: the last source that carries it on a whole mesh."""
    from netCDF4 import Dataset
    from .netcdf_lock import NETCDF
    for path in reversed(list(sources)):
        try:
            with NETCDF, Dataset(str(path)) as data:
                if all(name in data.variables for name in ("albedo12m", "snoalb", "landmask", "cellsOnCell", "xCell")):
                    return Path(path)
        except OSError:
            continue  # a physics table that is no netCDF file
    return None


def _identity(start: Path, wanted: str) -> dict[str, Any]:
    stat = start.stat()
    return {"start": str(start.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "wanted": wanted}


def _name_the_fine_fields(start: Path, say: Callable[[str], None]) -> None:
    """Under 1.31 km the 30-second fields are cut too. They shape the start's levels, so they are not swapped here."""
    from .mesh_point import thirty_second_supersample
    try:
        cut = thirty_second_supersample(start) > 1
    except (KeyError, OSError, ValueError):
        return
    if cut:
        say("STATIC  WARNING: this start's terrain, soil and vegetation lie on their 30-second pixels; MPAS-A's own file "
            "has them up to half a pixel north-east. For an exact run make the static with rw_mpas_static "
            "--native-subpixels, as the region door does when its forecast words ask for --physics-mode exact")


def with_places(sources: Sequence[str | Path], mode: str, correct_skip, scratch: str | Path, *, log=None,
                **how: Any) -> tuple[list[Path], dict[str, Any] | None]:
    """The run's sources with its two albedo fields in the form its mode reads, and the record of what was done.

    The side file follows the source that supplied ``albedo12m``, so a source read later (a restart's own snow albedo)
    still has the last word. The record is None when that source says it holds the wanted form: nothing is made."""
    kept = [Path(s) for s in sources if not str(s).endswith(FILE_SUFFIX)]
    start = supplier(kept)
    if start is None:
        return kept, None
    wanted = wanted_form(mode, correct_skip)
    say = log or (lambda text: print(text, file=sys.stderr, flush=True))
    from .correct_mode import CorrectionGap, record_start
    if declared_form(start) == wanted:
        if wanted == CENTRED:
            record_start(FINDING, {"form": wanted, "start": str(start), "held_by_the_start": True})
        else:
            say("ALBEDO  ground and snow albedo in MPAS-A's places, 1.85 km south-east of their pixels "
                f"({'exact mode' if mode == 'exact' else 'AL1 skipped'})")
        return kept, None
    if wanted == NATIVE:
        _name_the_fine_fields(start, say)
    out = Path(scratch) / f"{start.name.removesuffix('.nc')}{FILE_SUFFIX}"
    note, identity = out.with_name(out.name + ".json"), _identity(start, wanted)
    from .file_lock import held
    with held(out.with_name(out.name + ".lock")):  # one of a run's ranks makes it; the others read it
        try:  # so does a moving region whose preparation, beside the segment before, has made it
            record = json.loads(note.read_text(encoding="utf-8"))
            ready = (record.get("identity") == identity and "gap" not in record
                     and (record["file"] is None or out.is_file()))
        except (OSError, ValueError, KeyError):
            ready = False
        if not ready:
            record = {**place(start, wanted, out, **how), "identity": identity}
            note.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if wanted == CENTRED:
        record_start(FINDING, {"form": wanted, **{k: v for k, v in record.items() if k != "identity"}},
                     CorrectionGap(FINDING, "start", record["gap"]) if "gap" in record else None)
    if ready:
        if record["file"] is not None:
            kept.insert(kept.index(start) + 1, Path(record["file"]))
        return kept, record
    if "gap" in record:
        if wanted == NATIVE:
            say(f"ALBEDO  WARNING: this run asks for MPAS-A's places and reads the start's own: {record['gap']}")
    elif record["file"] is None:
        say(f"ALBEDO  {start.name} holds the {wanted} ground and snow albedo already")
    else:
        months, snow = record["fields"]["albedo12m"], record["fields"]["snoalb"]
        where = ("on their MODIS pixels" if wanted == CENTRED else
                 "in MPAS-A's places, 1.85 km south-east of their pixels")
        say(f"ALBEDO  ground and snow albedo put {where} for this run in {record['seconds']:.1f} s: {months['changed']:,} "
            f"land cells, ground albedo by {months['shift_rms_percent']:.2f} % of the sun typically and "
            f"{months['shift_max_percent']:.1f} at most, snow albedo by {snow['shift_rms_percent']:.2f} and "
            f"{snow['shift_max_percent']:.1f}")
        drag = record.get("drag")
        if drag:
            say(f"DRAG    terrain statistics of {drag['changed']:,} cells taken from boxes "
                f"{'around the cell' if wanted == CENTRED else 'where MPAS-A lays them'}: the standard deviation by "
                f"{drag['var2d_shift_rms_m']:.0f} m typically of {drag['var2d_rms_m']:.0f}")
        elif record.get("drag_kept"):
            say(f"DRAG    {record['drag_kept']}")
        kept.insert(kept.index(start) + 1, Path(record["file"]))
    return kept, record
