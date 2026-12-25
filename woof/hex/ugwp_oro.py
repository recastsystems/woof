"""The GSL drag's orographic statistics file (``<mesh>.ugwp_oro_data.nc``) for any hex mesh.

THE BREAKAGE THIS PREVENTS: the RRFS-shape suite (``--physics-suite
rrfs_v2_dev``, and any selection of ``config_gwdo_scheme='bl_ugwp_gwdo'``)
runs the GSL orographic drag, which reads twenty per-cell statistics (var2d,
con, oa1-4, ol1-4 at large and small scale) from the mesh's
``ugwp_oro_data.nc``.  RRFS publishes that file only for its own meshes
(conus3km, conus12km), so on every other mesh -- a global, a zoom globe, a
region, a point mesh, a storm-following member -- the forecast refused before
its first step: "--orographic-statistics names a missing file
.../region-adb5903adc0b.ugwp_oro_data.nc" (3 km region from GFS 2026-10-23
18Z f348, 2026-10-24).

This module builds the file for any mesh, from the 30-arc-second terrain the
static already reads (``topo_gmted2010_30s``), with the Rust generator
``rw_hex_ugwp_oro`` (rust/ugwp-oro: the method, its papers, every core).  The
grid is read through the engine's Rust NetCDF bridge; the twenty fields are
written beside the grid with RRFS's own names, units and long names.

Per cell, the statistics box has the side of the cell's nominal spacing,
MPAS's ``len_disp / meshDensity**0.25`` (``nominalMinDc`` and
``meshDensity`` on the grid), which on RRFS's meshes is 12 km and 3 km; where
a grid carries no usable density the cell's own mean ``dcEdge`` is used.

Validated against RRFS's published files on RRFS's own meshes (conus12km,
157,859 cells; conus3km, 2,341,818 cells) and MPAS-A v8.4.2's own file for the
120 km globe: docs/physics-suites.md has the table.  The file is a product of the mesh and the terrain alone, so it is
stored in the per-mesh preparation store with the static
(``woof.hex.prep_store``, kind ``ugwp_oro``) and fetched, never rebuilt, where
the store holds it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA = "gpuwm-hex.ugwp-oro-data/v1"
#: Bump when the method (rust/ugwp-oro defaults) changes: it keys the store, and a file an older one made is made anew.
#: 2: "ls" from unfiltered 2.5-arc-minute terrain less the grid's own resolved terrain, as MPAS-A v8.4.2 and RRFS make
#: it.  1 took it from terrain less its 20 km mean, so a 120 km cell kept a third of its mountains (42 m for 135 m).
#: 3: a box an even number of pixels wide or high lies about its cell; 2 laid it half a pixel (0.46 km) east or north.
METHOD_NAME = "hex-ugwp-oro"
METHOD = f"{METHOD_NAME}/3"
TOPO_DATASET = "topo_gmted2010_30s"
BINARY_ENV = "WOOF_HEX_RW_UGWP_ORO"
FILE_SUFFIX = ".ugwp_oro_data.nc"
EARTH_RADIUS_M = 6371229.0

#: name -> (units, long_name), exactly as RRFS's files carry them.
VARIABLES: dict[str, tuple[str, str]] = {}
for _scale, _what in (("ls", "meso-scale GWD"), ("ss", "small-scale GWD")):
    VARIABLES[f"var2d{_scale}"] = ("m", f"standard deviation of subgrid-scale orography ({_what})")
    VARIABLES[f"con{_scale}"] = ("unitless", f"orographic convexity ({_what})")
    for _k, _flow in enumerate(("westerly", "southerly", "south-westerly", "north-westerly"), start=1):
        VARIABLES[f"oa{_k}{_scale}"] = (
            "unitless", f"asymmetry of subgrid-scale orography for {_flow} flow ({_what})")
    for _k, _flow in enumerate(("westerly", "southerly", "south-westerly", "north-westerly"), start=1):
        VARIABLES[f"ol{_k}{_scale}"] = ("unitless", f"effective orographic length for {_flow} flow ({_what})")
ORDER = tuple(VARIABLES)
#: The generator's own field after RRFS's twenty: the blocking height of the GFS v17 form of the drag.
#: THE BREAKAGE THIS PREVENTS (2026-12-21): that drag took its elvmax from the KIM drag's statistics, whose box is
#: twice the cell each way (config_gwd_cell_scaling 2.0), so a peak in a neighbouring cell blocked the flow here: over
#: the mountains of a 120 km globe 1902 m above the surface where the cell's own terrain reaches 1454 m, and the drag of
#: blocked flow over land came out twice its size.
CELL_MAXIMUM = "elvmax"
FIELDS = ORDER + (CELL_MAXIMUM,)


from .errors import MpasPortError
from .netcdf_lock import NETCDF


class UgwpOroError(MpasPortError):
    """The statistics could not be built; the message names what is missing.

    A refusal like every door's (MpasPortError, itself a RuntimeError): the console prints its sentence and exits 2.
    As a bare RuntimeError a plain global run's stop reached the user as a traceback."""


def binary() -> Path:
    """The generator: $WOOF_HEX_RW_UGWP_ORO, the wheel's libexec, a source-tree build, then PATH."""
    name = "rw_hex_ugwp_oro" + (".exe" if os.name == "nt" else "")
    explicit = os.environ.get(BINARY_ENV)
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise UgwpOroError(f"{BINARY_ENV}={path} does not exist")
        return path
    here = Path(__file__).resolve()
    candidates = [here.with_name("libexec") / name]
    # (WOOF 1.1.7) A PyPI wheel of recast-woof carries the hex helpers' pins, not the helpers: rw_hex_ugwp_oro comes in
    # the release's woof-hex-helpers archive, staged on first use like every other hex helper (woof.hex.helpers).
    # THE BREAKAGE: `woof hex regional ... --physics-suite hrrrv5` on a generated mesh stopped building its static on
    # "rw_hex_ugwp_oro is not installed" from a clean install of the built wheels (the Grell-Freitas command of the
    # manual's section 11.10 among them).  Only a helper this install pins is fetched; a source checkout has no pins.
    from woof.hex import helpers
    if helpers.on_demand(name):
        candidates.append(helpers.path(name))
    candidates.append(here.parents[2] / "rust/ugwp-oro/target/release" / name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    found = shutil.which(name)
    if found:
        return Path(found)
    raise UgwpOroError(
        "rw_hex_ugwp_oro is not installed (it ships in the woof hex wheel's woof/hex/libexec). "
        f"From a source tree: cargo build --release --manifest-path rust/ugwp-oro/Cargo.toml, or set {BINARY_ENV}.")


def topo_dir(geog: str | Path) -> Path:
    from .prep_store import resolve_geog_dataset_dir
    where = resolve_geog_dataset_dir(Path(geog).expanduser(), TOPO_DATASET)
    if not (where / "index").is_file():
        raise UgwpOroError(
            f"{where} has no index: the orographic statistics read the 30-arc-second terrain "
            f"({TOPO_DATASET}); stage it with `woof fetch-geog --datasets mesh`")
    return where


def topo_fingerprint(geog: str | Path) -> dict[str, Any]:
    """Every tile's name and size plus the index digest (as prep_store fingerprints a geography)."""
    where = topo_dir(geog)
    listing = sorted([p.name, p.stat().st_size] for p in where.iterdir() if p.is_file())
    blob = json.dumps(listing, separators=(",", ":")).encode()
    return {"dataset": TOPO_DATASET, "files": hashlib.sha256(blob).hexdigest(), "n_files": len(listing),
            "index_sha256": hashlib.sha256((where / "index").read_bytes()).hexdigest()}


def default_path(grid: str | Path, mesh: str) -> Path:
    """Where the forecast door looks: ``<mesh>.ugwp_oro_data.nc`` beside the grid (RRFS's layout)."""
    return Path(grid).parent / f"{mesh}{FILE_SUFFIX}"


def _attribute(dataset, name):
    for get in (lambda: dataset.getncattr(name), lambda: getattr(dataset, name)):
        try:
            return get()
        except Exception:
            continue
    return None


def cell_boxes(grid: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """latCell, lonCell (rad) and each cell's statistics box side (m), read through the Rust bridge."""
    from woof.netcdf_bridge import open_dataset

    dataset = open_dataset(Path(grid))
    radius = _attribute(dataset, "sphere_radius")
    radius = float(radius) if radius is not None else 1.0
    scale = EARTH_RADIUS_M if radius < 10.0 else EARTH_RADIUS_M / radius
    lat = np.ascontiguousarray(np.asarray(dataset.variables["latCell"][:], dtype="<f8"))
    lon = np.ascontiguousarray(np.asarray(dataset.variables["lonCell"][:], dtype="<f8"))
    n = lat.size
    edges = np.asarray(dataset.variables["edgesOnCell"][:], dtype=np.int64) - 1
    count = np.asarray(dataset.variables["nEdgesOnCell"][:], dtype=np.int64)
    dc = np.asarray(dataset.variables["dcEdge"][:], dtype=np.float64) * scale
    valid = (np.arange(edges.shape[1])[None, :] < count[:, None]) & (edges >= 0) & (edges < dc.size)
    local = np.where(valid, dc[np.clip(edges, 0, dc.size - 1)], 0.0).sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
    side = local.copy()
    how = {"local_mean_dcEdge": int(n), "nominal": 0}
    names = set(dataset.variables)
    if "meshDensity" in names and "nominalMinDc" in names:
        nominal = float(np.asarray(dataset.variables["nominalMinDc"][:]).reshape(-1)[0]) * scale
        density = np.asarray(dataset.variables["meshDensity"][:], dtype=np.float64)
        if nominal > 0 and density.shape == (n,) and np.all(density > 0):
            spacing = nominal / density ** 0.25
            # MPAS's own spacing where the grid's density follows its convention
            # (spacing ~ density**-1/4); the cell's own edges where it does not.
            agree = (spacing > 0.75 * local) & (spacing < 1.33 * local)
            side = np.where(agree, spacing, local)
            how = {"local_mean_dcEdge": int((~agree).sum()), "nominal": int(agree.sum()),
                   "nominal_min_dc_m": nominal}
    if not np.all(np.isfinite(side) & (side > 0)):
        raise UgwpOroError(f"{grid}: a cell has no positive spacing (edgesOnCell/dcEdge)")
    return lat, lon, np.ascontiguousarray(side, dtype="<f8"), how


def write(path: Path, fields: np.ndarray, *, provenance: Mapping[str, Any]) -> None:
    """The twenty fields as RRFS lays them out: float32 [nCells], RRFS's names, units and long names; then the
    cell's highest terrain where ``fields`` carries it."""
    import netCDF4

    n = fields.shape[1]
    partial = path.with_name(path.name + ".partial")
    partial.unlink(missing_ok=True)
    with NETCDF, netCDF4.Dataset(partial, "w", format="NETCDF3_64BIT_DATA") as out:
        out.createDimension("nCells", n)
        for k, name in enumerate(FIELDS[:len(fields)]):
            units, long_name = VARIABLES.get(name, ("m", "highest terrain in the cell, above sea level"))
            var = out.createVariable(name, "f4", ("nCells",))
            var.units = units
            var.long_name = long_name
            var[:] = fields[k]
        out.Conventions = "MPAS"
        out.source = "woof hex rw_hex_ugwp_oro"
        out.method = METHOD
        out.provenance = json.dumps(provenance, sort_keys=True)
    os.replace(partial, path)


def build(grid: str | Path, out: str | Path, geog: str | Path, *, receipt: str | Path | None = None,
          threads: int | None = None) -> dict[str, Any]:
    """Build ``out`` for ``grid`` from the terrain under ``geog``; returns (and writes) the receipt."""
    grid, out = Path(grid), Path(out)
    started = time.perf_counter()
    lat, lon, side, how = cell_boxes(grid)
    read_s = time.perf_counter() - started
    exe = binary()
    with tempfile.TemporaryDirectory(prefix="ugwp-oro-", dir=out.parent) as tmp:
        cells, values = Path(tmp) / "cells.bin", Path(tmp) / "stats.bin"
        with open(cells, "wb") as stream:
            stream.write(np.uint64(lat.size).tobytes())
            for array in (lat, lon, side):
                stream.write(array.tobytes())
        argv = [str(exe), "--cells", str(cells), "--topo", str(topo_dir(geog)), "--out", str(values)]
        if threads:
            argv += ["--threads", str(int(threads))]
        result = subprocess.run(argv, capture_output=True, text=True)
        if result.returncode != 0:
            raise UgwpOroError(f"rw_hex_ugwp_oro exited {result.returncode}: {result.stderr.strip()}")
        stats = json.loads(result.stdout)
        if stats.get("made_as") != METHOD or list(stats["variables"]) != list(FIELDS):
            raise UgwpOroError(f"{exe} makes {stats.get('made_as', 'an older form of the drag statistics')}, this woof hex needs {METHOD}: "
                               "the program is of another version. Reinstall woof hex, or build it from rust/ugwp-oro")
        fields = np.fromfile(values, dtype="<f4").reshape(len(FIELDS), lat.size)
    if not np.all(np.isfinite(fields)):
        raise UgwpOroError("rw_hex_ugwp_oro wrote non-finite statistics")
    provenance = {"schema": SCHEMA, "method": METHOD, "grid": grid.name, "mesh_sha256": mesh_identity(grid),
                  "terrain": topo_fingerprint(geog), "box_side": how}
    write(out, fields, provenance=provenance)
    record = {**provenance, "out": str(out), "cells": int(lat.size), "generator": stats,
              "generator_binary": str(exe),
              "seconds": {"grid_read": round(read_s, 2), "total": round(time.perf_counter() - started, 2)},
              "summary": {name: {"mean": float(fields[k].mean()), "max": float(fields[k].max()),
                                 "nonzero_fraction": float(np.mean(fields[k] != 0))}
                          for k, name in enumerate(FIELDS)
                          if name in ("var2dls", "var2dss", "conss", "ol1ss", CELL_MAXIMUM)}}
    if receipt is not None:
        Path(receipt).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def ensure(grid: str | Path, out: str | Path, geog: str | Path | None = None, *,
           receipt: str | Path | None = None, log=None) -> dict[str, Any]:
    """``out`` for ``grid``: kept if present, else fetched from the preparation store, else built (and staged).

    A file an older method of this module made is not kept (:func:`superseded`): it is made anew in its place, and put
    back if that cannot be done.  ``geog`` defaults to the root the static builder reads (``mesh_point.resolve_geog``).
    """
    out = Path(out)
    if out.is_file():
        if not superseded(out):
            return {"source": "present", "out": str(out)}
        old = out.with_name(out.name + ".old-method")
        os.replace(out, old)
        try:
            got = ensure(grid, out, geog, receipt=receipt, log=log)
        except BaseException:
            os.replace(old, out)
            raise
        old.unlink()
        return got
    if geog is None:
        from .mesh_point import PointPlanRefusal, resolve_geog
        try:
            geog = resolve_geog(None)
        except PointPlanRefusal as error:
            # The door turns this into its own refusal naming the statistics.
            raise UgwpOroError(str(error)) from error
    from . import prep_store
    say = log or (lambda text: print(text, file=sys.stderr, flush=True))
    started = time.perf_counter()
    got = prep_store.ugwp_oro(Path(grid), Path(geog), out,
                              receipt=None if receipt is None else Path(receipt),
                              builder=lambda: build(grid, out, geog, receipt=receipt))
    say(f"ugwp_oro_data: {out.name} {got['source']} in {time.perf_counter() - started:.1f} s")
    return {**got, "out": str(out)}


def mesh_identity(grid: str | Path) -> str:
    """The mesh's recorded identity: the topology digest the KIM statistics are keyed by (latCell, lonCell,
    nEdgesOnCell, cellsOnCell), the same for a mesh's grid, static and init."""
    from .kim_gwd_static import mesh_digest
    return mesh_digest(Path(grid))


def _recorded(path: Path) -> tuple[int | None, dict[str, Any] | None, str | None]:
    """(nCells, provenance, why unreadable) of one statistics file, from its own header."""
    from woof.netcdf_bridge import open_dataset
    try:
        dataset = open_dataset(path)
    except Exception as error:  # noqa: BLE001 - any unreadable file is reported by name, never chosen
        return None, None, f"not a readable NetCDF file ({type(error).__name__})"
    dims = getattr(dataset, "dimensions", {}) or {}
    cells = int(len(dims["nCells"])) if "nCells" in dims else None
    text = _attribute(dataset, "provenance")
    try:
        provenance = json.loads(text) if text else None
    except (TypeError, ValueError):
        provenance = None
    return cells, provenance if isinstance(provenance, dict) else None, None


def cell_maximum_for(grid: str | Path, statistics: str | Path) -> Path:
    """The file that carries each cell's own highest terrain (``elvmax``) for ``grid``: ``statistics`` itself where this
    module made it, else (a published or native file holds RRFS's twenty fields alone) this module's file for the mesh,
    kept beside the grid as ``<mesh>.cell_terrain.nc``."""
    from woof.netcdf_bridge import open_dataset
    if CELL_MAXIMUM in open_dataset(Path(statistics)).variables:
        return Path(statistics)
    grid = Path(grid)
    own = grid.with_name(grid.name.split(".grid.nc")[0] + ".cell_terrain.nc")
    ensure(grid, own)
    return own


def superseded(path: str | Path) -> bool:
    """Was this statistics file made by an older method of this module?  Its header says; a published file never is."""
    method = str((_recorded(Path(path))[1] or {}).get("method") or "")
    return method.startswith(METHOD_NAME + "/") and method != METHOD


def _content_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def statistics_for(grid: str | Path, names: Sequence[str] = ()) -> Path | None:
    """The GSL statistics file beside ``grid`` that was made for this mesh, chosen by its recorded identity.

    Every ``*.ugwp_oro_data.nc`` in the grid's folder is read for its own ``nCells`` and the ``mesh_sha256`` its
    provenance records.  The mesh's own names are ``names`` and the global door's vertical-spec variants of them
    (``<name>-v<12 hex digits>``, its runtime mesh name).  A file recording this mesh's identity is this mesh's.  A
    file with no recorded identity (an RRFS-published file, or one built before identities were recorded) counts only
    at one of the mesh's own names and only with this mesh's cell count.  Modification times never choose.  A file an
    older method of this module made never counts: the caller's ``ensure`` makes it anew.

    Of the files that count, the first of ``names`` present wins; otherwise one file, or several files with the same
    bytes (the statistics depend on the grid and the terrain alone, so a door's variants of one mesh are equal), the
    first by name.  Returns None when the folder holds no file for this mesh (the caller builds one at the mesh's
    own name).  Raises :class:`UgwpOroError`, naming each file, when a file at one of the mesh's own names belongs to
    another mesh, has another cell count or cannot be read, or when files that count differ from one another.

    THE BREAKAGE THIS PREVENTS: the start took the newest ``hex-<mesh>-native*`` file by modification time, and the
    column drag took the first ``*.ugwp_oro_data.nc`` in the folder by name, so the same init and mesh ran on
    another file's statistics after only a sibling's time stamp changed, or on an unrelated grid's."""
    import re
    grid = Path(grid)
    exact = [default_path(grid, name) for name in names]
    variant = re.compile("|".join(re.escape(name) + r"-v[0-9a-f]{12}" for name in names) or r"(?!)")

    def at_own_name(path: Path) -> bool:
        return path in exact or bool(variant.fullmatch(path.name[: -len(FILE_SUFFIX)]))

    found = sorted(set(grid.parent.glob(f"*{FILE_SUFFIX}")) | {p for p in exact if p.is_file()})
    if not found:
        return None
    digest = mesh_identity(grid)
    from woof.netcdf_bridge import open_dataset
    grid_dims = getattr(open_dataset(grid), "dimensions", {}) or {}
    grid_cells = int(len(grid_dims["nCells"])) if "nCells" in grid_dims else None
    matched: list[Path] = []
    refused: list[str] = []
    for path in found:
        cells, provenance, unreadable = _recorded(path)
        recorded = (provenance or {}).get("mesh_sha256")
        own = at_own_name(path)
        if unreadable:
            why = unreadable
        elif cells != grid_cells:
            why = f"nCells {cells}, the mesh has {grid_cells}"
        elif recorded and recorded != digest:
            why = f"records mesh {recorded[:16]}, the mesh is {digest[:16]}"
        elif superseded(path):
            continue
        elif recorded or own:
            matched.append(path)
            continue
        else:
            why = "records no mesh identity and is not at one of the mesh's own names"
        if own:
            refused.append(f"{path} ({why})")
    if refused:
        raise UgwpOroError(
            f"the GSL drag statistics for {grid.name} (mesh {digest[:16]}): " + "; ".join(refused)
            + ". Move that file away and the mesh's own statistics are built there")
    for path in exact:
        if path in matched:
            return path
    if len({_content_digest(path) for path in matched}) > 1:
        raise UgwpOroError(
            f"the GSL drag statistics for {grid.name} (mesh {digest[:16]}) are ambiguous: "
            + ", ".join(str(p) for p in matched) + " all count for this mesh, differ, and none is at "
            + ", ".join(p.name for p in exact) + ". Keep one of them")
    return matched[0] if matched else None


def suite_reads_ugwp(suite: str | None, physics: Sequence[str] = ()) -> bool:
    """True when the named MPAS-physics suite (or a --physics override) selects the GSL drag."""
    for item in physics:
        key, _, value = str(item).partition("=")
        if key.strip() == "config_gwdo_scheme":
            return value.strip() == "bl_ugwp_gwdo"
    if not suite:
        return False
    from importlib.resources import files
    table = json.loads(files("woof.hex").joinpath("data/profiles/mpas-physics-suites.v1.json").read_text())
    rows = table.get("suites", [])
    for row in rows:
        if row.get("name") == suite:
            return row.get("selectors", {}).get("config_gwdo_scheme") == "bl_ugwp_gwdo"
    # MPAS's own suites and the RRFS fork's (hrrrv5, the rrfs_* suites) declare their options in mpas_suites.
    # THE BREAKAGE THIS PREVENTS (hrrrv5 hex region, 2026-10-29): only the column rows above were read, so a
    # door's prepare stage built nothing for hrrrv5 and its forecast died on the drag's Registry zeros.
    options = (table.get("mpas_suites") or {}).get("suites", {}).get(suite)
    if isinstance(options, dict):
        return options.get("config_gwdo_scheme") == "bl_ugwp_gwdo"
    return False


def forecast_args_read_ugwp(argv: Sequence[str]) -> bool:
    """Does a forecast argv (``--physics-suite X``, ``--physics K=V``, ``--forecast-arg=...``) select the GSL drag?"""
    suite, physics = None, []
    items = []
    for item in argv:
        text = str(item)
        if text.startswith("--forecast-arg="):
            text = text.split("=", 1)[1]
        items.append(text)
    i = 0
    while i < len(items):
        text = items[i]
        flag, eq, value = text.partition("=")
        if flag in ("--physics-suite", "--physics"):
            if not eq:
                value = items[i + 1] if i + 1 < len(items) else ""
                i += 1
            if flag == "--physics-suite":
                suite = value
            else:
                physics.append(value)
        i += 1
    return suite_reads_ugwp(suite, physics)


def prepare_for_forecast(forecast_argv: Sequence[str], grid: str | Path, geog: str | Path | None = None,
                         *, log=None) -> dict[str, Any] | None:
    """At a door's prepare stage: build (or fetch) the file the planned forecast will read, before any card.

    None when the planned forecast's physics reads no GSL drag statistics, or
    when it names its own ``--orographic-statistics``.
    """
    argv = [str(a) for a in forecast_argv]
    if "--orographic-statistics" in argv or not forecast_args_read_ugwp(argv):
        return None
    mesh = argv[argv.index("--mesh") + 1] if "--mesh" in argv else Path(grid).name.split(".")[0]
    return ensure(grid, default_path(grid, mesh), geog, log=log)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m woof.hex.ugwp_oro", description=__doc__.split("\n\n")[0])
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="default: <grid dir>/<--mesh>.ugwp_oro_data.nc")
    parser.add_argument("--mesh", help="mesh name for the default output path")
    parser.add_argument("--geog", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--no-store", action="store_true", help="build here; do not consult the preparation store")
    args = parser.parse_args(argv)
    out = args.out or (default_path(args.grid, args.mesh) if args.mesh else None)
    if out is None:
        parser.error("--out or --mesh is required")
    if args.no_store:
        from .mesh_point import resolve_geog
        record = build(args.grid, out, resolve_geog(args.geog), receipt=args.receipt)
    else:
        record = ensure(args.grid, out, args.geog, receipt=args.receipt)
    print(json.dumps(record, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
