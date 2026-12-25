"""Runtime mesh rows: a generated mesh registers itself from its own bytes.

THE BLOCKER THIS REMOVES.  ``woof hex forecast`` resolves ``--mesh``
against ``woof.hex.drivers.mpas_mesh_binding.MESH_BINDINGS`` and refuses a name it
does not hold.  Every row in that file was typed by a person after the mesh
existed.  ``woof hex mesh-plan --point`` generates a mesh at a point nobody
typed a row for -- the whole point of the door is that the point is
arbitrary -- so the registry could never hold its row in advance, and a
checkout edit per point would be the hand-written-row-per-swath defect
``woof.hex.cascade_row`` retired for the cascade, wearing a different hat.

WHAT THIS MODULE IS, AND HOW IT DIFFERS FROM ``cascade_row``.  A cascade row
describes a CULL of a row somebody registered, and it insists on that:
lineage stops at a person.  A runtime row describes a mesh the GENERATOR
made from a spec the door wrote, so its lineage stops at the spec and at the
generator's own receipt:

* a ``generated-global`` row names the spec by SHA-256, the generator
  receipt, the static receipt, and the pair's bytes;
* a ``generated-parent-grid`` row is a global parent described by its grid
  alone: the door built geography only around the cull it cut from it (see
  :mod:`woof.hex.mesh_point`, the halo route), so the parent has no static,
  is not a runnable mesh, and is registered as LINEAGE for its culls only;
* a ``generated-cull`` row names the ``generated-global`` row it was cut
  from (which must be in the same file, or already registered), the cull
  receipt, the region, the boundary-mask digest and the boundary source.

Everything a registry row BUYS is kept, and it is worth restating which
half is a review and which is a measurement (``cascade_row`` says the same):
the bytes are pinned by count and SHA-256 and re-hashed at bind; the
Courant, dual-edge, cell-coordination and regional admissions are
measurements of the files at bind; the timestep is refused unless an anchor
covers the configuration; the regional forecast opener re-measures the class
key and requires a contract deck on THESE rings.  None of those become
weaker because the row was written by the door that generated the mesh.
What is genuinely lost is a person reading the row; what stands in for that
is the door's own admission pass on the pair it just built (dual edge, cell
coordination, Courant at the declared timestep), recorded in the row file
and refused at write time when it fails.

WHAT THIS MODULE REFUSES, by name:

* a name that collides with a shipped registry row (a runtime row may never
  shadow one);
* a cull row whose parent is neither in the same file nor registered;
* a row of any kind but ``generated-parent-grid`` that names no static, and a
  ``generated-parent-grid`` row that names one;
* a row whose declared bytes do not match the files on disk now;
* a cull row carrying a boundary zone and no ``lbc_source``;
* a file that is not a ``gpuwm-hex.mesh-rows/v1`` document.

Rows are supplied through a FILE, like cascade rows, because the forecast
door runs the driver in another process.  ``woof.hex.drivers.mpas_mesh_binding``
applies them where it builds ``MESH_BINDINGS`` -- before the cascade rows,
so a cascade may cull a generated parent -- and the door's by-path
re-execution of that module picks them up as the first copy did.  The file
is named by ``$WOOF_HEX_MESH_ROWS`` (``os.pathsep``-separated when there
are several) and, by convention, lives beside the mesh it describes as
``mesh-rows.json``.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import hashlib
import json
import os
from pathlib import Path
import threading
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .errors import MpasPortError

#: The document schema this module writes and reads.
ROWS_SCHEMA = "gpuwm-hex.mesh-rows/v1"

#: Where the forecast door is told to look for runtime rows.
MESH_ROWS_ENVIRONMENT = "WOOF_HEX_MESH_ROWS"

#: The file name a generating door leaves beside the mesh.
MESH_ROWS_FILENAME = "mesh-rows.json"

#: Stamped into a row's ``notes`` so the bind log and the run receipt say
#: what the row is, in the row's own words.
GENERATED_ROW_MARKER = "GENERATED-AT-POINT"
CULL_ROW_MARKER = "GENERATED-CULL"

#: A global parent described by its grid alone.  Its static was built only
#: for the neighbourhood of its cull, so nothing can run it; it is the
#: lineage a ``generated-cull`` row names, verified by its grid's bytes.
PARENT_GRID_KIND = "generated-parent-grid"

ARCHIVED_GLOBAL_KIND = "archived-global"
#: A mesh the user brings (MPAS-Tools, JIGSAW, an NCAR mesh not in the table, a centre's own grid), described from its
#: own grid, static and init files when the forecast door is given them with no registered ``--mesh`` (0.7.3).
OWN_MESH_KIND = "own-mesh"
ROW_KINDS = ("generated-global", "generated-cull", PARENT_GRID_KIND, ARCHIVED_GLOBAL_KIND, OWN_MESH_KIND)


class MeshRowRefusal(MpasPortError):
    """A runtime mesh row is refused, and the message says why."""


@dataclass(frozen=True, slots=True)
class MeshRow:
    """One generated mesh, described by the receipts that made it."""

    kind: str
    name: str
    n_cells: int
    n_edges: int
    n_levels: int
    n_interfaces: int
    n_soil_levels: int
    nominal_dx_m: float
    dt_seconds: float
    grid: str
    grid_bytes: int
    grid_sha256: str
    #: ``None`` on a ``generated-parent-grid`` row, and only there.
    static: str | None
    static_bytes: int | None
    static_sha256: str | None
    #: The resolution spec the generator was handed, by digest, and the
    #: receipts it and the static builder wrote.  Lineage stops here.
    spec_sha256: str
    generator_receipt: str
    static_receipt: str | None
    #: The point, fine spacing and core radius the spec was built from.
    point_deg: tuple[float, float]
    fine_dx_m: float
    core_radius_km: float
    background_km: float
    #: The door's own admission pass over the pair, recorded so the row
    #: says what was measured before it was written.
    admission: Mapping[str, Any]
    # -- cull rows only ---------------------------------------------------
    parent_row: str | None = None
    boundary_zone_width: int | None = None
    bdy_mask_sha256: str | None = None
    lbc_source: str | None = None
    cull_receipt: str | None = None
    cull_region: Mapping[str, Any] | None = None
    cull_pad_scale: float | None = None
    resolution_spec: Mapping[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, Mapping):
                value = json.loads(json.dumps(dict(value)))
            elif isinstance(value, tuple):
                value = list(value)
            out[item.name] = value
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "MeshRow":
        names = {item.name for item in fields(cls)}
        missing = sorted(name for name in names if name not in raw
                         and name in _REQUIRED_KEYS)
        if missing:
            raise MeshRowRefusal(
                f"a mesh row is missing {missing}; a row that does not say "
                f"what it pins cannot be bound.  Rows are written by "
                f"`woof hex mesh-plan --point --generate`, never by hand"
            )
        unknown = sorted(name for name in raw if name not in names)
        if unknown:
            raise MeshRowRefusal(
                f"a mesh row carries fields this build does not know "
                f"({unknown}); a row from a newer door is refused rather than "
                f"read with its unknown fields ignored"
            )
        values = dict(raw)
        values["point_deg"] = tuple(float(v) for v in values["point_deg"])
        values["admission"] = MappingProxyType(dict(values.get("admission") or {}))
        if values.get("resolution_spec") is not None:
            values["resolution_spec"] = MappingProxyType(dict(values["resolution_spec"]))
        if values.get("cull_region") is not None:
            values["cull_region"] = MappingProxyType(dict(values["cull_region"]))
        return cls(**{name: values.get(name) for name in names})

    def notes(self) -> str:
        lat, lon = self.point_deg
        if self.resolution_spec is not None:
            return (
                f"GENERATED-GLOBAL-VR: resolution spec SHA-256 {self.spec_sha256}; "
                f"generator receipt {self.generator_receipt}; static receipt {self.static_receipt}. "
                f"{len(self.resolution_spec.get('regions', []))} refinement regions, "
                f"{self.background_km:g} km background, {self.fine_dx_m:g} m finest requested. "
                "Grid and static bytes are pinned and admissions are measured at bind. "
                "Generation is not an observation-skill qualification."
            )
        if self.kind == OWN_MESH_KIND:
            return (
                f"OWN-MESH: described from its own files (grid {self.grid}, static {self.static}); this mesh is "
                f"not among the registered rows.  Dimensions, levels and spacing ({self.nominal_dx_m:g} m finest, "
                f"{self.background_km:g} km coarsest) were read from those files, and every geometry and Courant "
                f"admission is measured on them at bind.  Bytes are recorded, not reviewed."
            )
        if self.kind == ARCHIVED_GLOBAL_KIND:
            return (
                f"ARCHIVED-GLOBAL: external mesh archive and preprocessing provenance "
                f"at {self.generator_receipt}, source specification digest "
                f"{self.spec_sha256}; static provenance at {self.static_receipt}. "
                f"Grid and static bytes are pinned independently. Geometry and "
                f"Courant admissions are measured at bind for declared dt "
                f"{self.dt_seconds:g} s. Archive registration earns no native "
                f"endpoint or observation-skill qualification."
            )
        if self.kind == "generated-cull":
            return (
                f"{CULL_ROW_MARKER}: a limited-area cull of the runtime row "
                f"{self.parent_row!r} (a {self.fine_dx_m:g} m core of "
                f"{self.core_radius_km:g} km radius at {lat:.4f} N {lon:.4f} E "
                f"on a {self.background_km:g} km background), cut at pad "
                f"{float(self.cull_pad_scale or 0.0):g} with rw_mpas_mesh "
                f"--cull-parent.  Nobody hand-wrote this row: it is written "
                f"from the cull receipt at {self.cull_receipt}, the parent's "
                f"generator receipt at {self.generator_receipt}, and the spec "
                f"digest {self.spec_sha256[:16]}...; every admission behind "
                f"it is a measurement of these files at bind, and the "
                f"regional opener requires a contract deck on these rings "
                f"and re-measures the class key.  Boundary series: "
                f"{self.lbc_source}."
            )
        if self.kind == PARENT_GRID_KIND:
            return (
                f"{GENERATED_ROW_MARKER}: the global parent of a {self.fine_dx_m:g} m "
                f"core of {self.core_radius_km:g} km radius at {lat:.4f} N "
                f"{lon:.4f} E on a {self.background_km:g} km background, generated "
                f"by rw_mpas_mesh from the spec digest {self.spec_sha256[:16]}... "
                f"(receipt {self.generator_receipt}).  Described by its grid "
                f"alone: its geography was built only around the cull cut from "
                f"it, so this row is that cull's lineage and not a runnable "
                f"mesh.  Dual edges, cell coordination and Courant at dt "
                f"{self.dt_seconds:g} s were measured on its grid before it was "
                f"written."
            )
        return (
            f"{GENERATED_ROW_MARKER}: a {self.fine_dx_m:g} m core of "
            f"{self.core_radius_km:g} km radius at {lat:.4f} N {lon:.4f} E on a "
            f"{self.background_km:g} km global background, generated by "
            f"rw_mpas_mesh from the spec digest {self.spec_sha256[:16]}... "
            f"(receipt {self.generator_receipt}); static by rw_mpas_static "
            f"(receipt {self.static_receipt}).  Nobody hand-wrote this row: "
            f"the door that generated the pair measured dual edges, cell "
            f"coordination and Courant at dt {self.dt_seconds:g} s before "
            f"writing it, and the bind measures them again."
        )


_REQUIRED_KEYS = {
    "kind", "name", "n_cells", "n_edges", "n_levels", "n_interfaces",
    "n_soil_levels", "nominal_dx_m", "dt_seconds", "grid", "grid_bytes",
    "grid_sha256", "static", "static_bytes", "static_sha256", "spec_sha256",
    "generator_receipt", "static_receipt", "point_deg", "fine_dx_m",
    "core_radius_km", "background_km", "admission",
}


def sha256_file(path: Path) -> str:
    # The real SHA-256, computed once per file version (woof.hex.file_digest):
    # every forecast re-verified the same grid and static bytes.
    from woof.hex.file_digest import sha256_file as file_version_sha256
    return file_version_sha256(path)


# ---------------------------------------------------------------------------
# the file
# ---------------------------------------------------------------------------
def write_rows(path: Path, rows: Sequence[MeshRow]) -> Path:
    """Write (replace) the runtime row document at ``path``, in one step: a run that reads it meanwhile finds the old or the new."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [row.name for row in rows]
    if len(set(names)) != len(names):
        raise MeshRowRefusal(
            f"two rows in one document share a name ({names}); a name must "
            f"resolve to exactly one pair of files"
        )
    part = path.with_name(f".{path.name}.{os.getpid()}-{threading.get_ident()}.part")
    part.write_text(
        json.dumps(
            {"schema": ROWS_SCHEMA, "rows": [row.as_dict() for row in rows]},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(part, path)
    return path


_SAID_BESIDE: set[tuple[str, str, str]] = set()


def _found_beside(recorded: str | None, rows_dir: Path, size: int | None, *, name: str, role: str) -> str | None:
    """The file ``recorded`` names, read in the folder the row document now sits in; ``recorded`` as the fallback.

    THE BREAKAGE THIS PREVENTS (the WOOF-RDA 1.2.7 release machine, 17 Dec 2026): a regional work folder copied to
    another machine after its stages ran stopped its forecast at bind ("names a grid at <the old path> that is not a
    file"), because rows record absolute paths. The longest tail of the recorded path that names a file of the
    recorded size under the document's folder, or the folder above it (the work folder), is read instead, so a
    moved or copied folder runs on its own files. A file kept outside that folder (a shared mesh cache) is read at
    its recorded path. The bind still checks the bytes and SHA-256 of whichever file it reads (``_verify_bytes``)."""
    if recorded is None:
        return None
    path = Path(recorded)
    parts = path.parts[1:] if path.is_absolute() else path.parts
    for start in range(len(parts)):
        tail = Path(*parts[start:])
        for base in (rows_dir.parent, rows_dir):
            candidate = base / tail
            if not candidate.is_file() or (size is not None and candidate.stat().st_size != int(size)):
                continue
            if path.is_file() and candidate.samefile(path):
                return recorded
            found = str(candidate.resolve())
            if (name, role, found) not in _SAID_BESIDE:
                _SAID_BESIDE.add((name, role, found))
                print(f"woof hex: the mesh row {name!r} records its {role} at {recorded}; it is read from {found}, "
                      "beside its row file (the folder moved after its stages ran)", flush=True)
            return found
    return recorded


def read_rows(path: Path) -> list[MeshRow]:
    """The rows one document holds, refused by name when it is not one."""

    location = Path(path)
    if not location.is_file():
        raise MeshRowRefusal(
            f"{location} is not a file.  A door told to read runtime mesh "
            f"rows from a file that is not there would fall back to the "
            f"shipped registry and run the wrong mesh"
        )
    try:
        document = json.loads(location.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MeshRowRefusal(f"{location} is not readable JSON: {error}") from error
    if not isinstance(document, dict) or document.get("schema") != ROWS_SCHEMA:
        raise MeshRowRefusal(
            f"{location} is not a {ROWS_SCHEMA} document (schema "
            f"{document.get('schema') if isinstance(document, dict) else None!r})"
        )
    rows = document.get("rows")
    if not isinstance(rows, list):
        raise MeshRowRefusal(f"{location} carries no 'rows' list")
    here = location.resolve().parent
    out: list[MeshRow] = []
    for raw in rows:
        row = MeshRow.from_dict(raw)
        grid = _found_beside(row.grid, here, row.grid_bytes, name=row.name, role="grid")
        static = _found_beside(row.static, here, row.static_bytes, name=row.name, role="static")
        out.append(row if (grid, static) == (row.grid, row.static) else replace(row, grid=grid, static=static))
    return out


def append_row(path: Path, row: MeshRow) -> Path:
    """Add one row to a document, creating it when absent."""

    location = Path(path)
    existing = read_rows(location) if location.is_file() else []
    if any(item.name == row.name for item in existing):
        raise MeshRowRefusal(
            f"{location} already holds a row named {row.name!r}; a generated "
            f"pair is registered once, and re-registering it would let two "
            f"sets of bytes claim one name"
        )
    return write_rows(location, [*existing, row])


def match_init_levels(path: Path, name: str, init: Path) -> MeshRow | None:
    """Give row ``name`` in ``path`` the level and soil counts ``init`` carries; the new row, or None if they agree.

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.1 seal, 3 Dec 2026, a 1 km hrrrv5 deck built by ``woof hex
    regional``): the cull row kept its parent's vertical spec (55 levels) and the four soil levels a row defaults
    to, while the init the door built for the suite carried 59 levels and RUC's nine, so the WOOF-ArWen route bound the
    row's counts and stopped ('rho shape (59, N) != (55, N)').  The row now says what the start file holds; the
    contract stage already keys the class on the init's own levels."""

    from dataclasses import replace

    dims = _dimensions(Path(init))
    levels, soil = dims.get("nVertLevels"), dims.get("nSoilLevels")
    if not levels or soil is None:
        return None
    rows = read_rows(path)
    changed: MeshRow | None = None
    out: list[MeshRow] = []
    for row in rows:
        if row.name == name and (row.n_levels, row.n_soil_levels) != (int(levels), int(soil)):
            row = changed = replace(row, n_levels=int(levels), n_interfaces=int(levels) + 1,
                                    n_soil_levels=int(soil))
        out.append(row)
    if changed is not None:
        write_rows(path, out)
    return changed


def row_files(path: Path | str | None = None) -> list[Path]:
    """The documents to read: an explicit path, or ``$WOOF_HEX_MESH_ROWS``."""

    if path is not None:
        return [Path(path)]
    raw = os.environ.get(MESH_ROWS_ENVIRONMENT, "")
    # One file named twice is read once.  THE BREAKAGE THIS PREVENTS (hillclimb edit aim, 96 GB box, 18 Dec 2026):
    # the sensitivity doors gfs_v17 start put the plans row file in front of the same file its caller had named,
    # and the bind refused "two runtime row files both register hex-x1.40962-native".  Two different files that
    # register one name are still refused.
    out: list[Path] = []
    seen: set[str] = set()
    for piece in raw.split(os.pathsep):
        if not piece.strip():
            continue
        location = Path(piece.strip())
        key = os.path.realpath(location)
        if key not in seen:
            seen.add(key)
            out.append(location)
    return out


def load_rows(path: Path | str | None = None) -> list[MeshRow]:
    rows: list[MeshRow] = []
    for location in row_files(path):
        rows.extend(read_rows(location))
    return rows


# ---------------------------------------------------------------------------
# describing a pair
# ---------------------------------------------------------------------------
def _dimensions(path: Path) -> dict[str, int]:
    from netCDF4 import Dataset
    from .netcdf_lock import NETCDF

    with NETCDF, Dataset(str(path)) as dataset:
        return {key: int(value.size) for key, value in dataset.dimensions.items()}


def describe_generated(
    *,
    name: str,
    grid: Path,
    static: Path | None,
    spec_path: Path,
    generator_receipt: Path,
    static_receipt: Path | None,
    point_deg: tuple[float, float],
    fine_dx_m: float,
    core_radius_km: float,
    background_km: float,
    dt_seconds: float,
    n_levels: int,
    admission: Mapping[str, Any],
    n_soil_levels: int = 4,
) -> MeshRow:
    """Measure a freshly-generated pair and write the row that describes it.

    ``static=None`` describes the parent by its grid alone: a
    ``generated-parent-grid`` row, the lineage of a cull whose geography was
    built around the cull only.
    """

    grid = Path(grid)
    dims = _dimensions(grid)
    for key in ("nCells", "nEdges"):
        if key not in dims:
            raise MeshRowRefusal(
                f"{grid} declares no {key}; it is not an MPAS grid and cannot "
                f"be registered"
            )
    if static is None:
        return MeshRow(
            kind=PARENT_GRID_KIND,
            name=name,
            n_cells=int(dims["nCells"]),
            n_edges=int(dims["nEdges"]),
            n_levels=int(n_levels),
            n_interfaces=int(n_levels) + 1,
            n_soil_levels=int(n_soil_levels),
            nominal_dx_m=float(fine_dx_m),
            dt_seconds=float(dt_seconds),
            grid=str(grid),
            grid_bytes=grid.stat().st_size,
            grid_sha256=sha256_file(grid),
            static=None,
            static_bytes=None,
            static_sha256=None,
            spec_sha256=sha256_file(Path(spec_path)),
            generator_receipt=str(generator_receipt),
            static_receipt=None,
            point_deg=(float(point_deg[0]), float(point_deg[1])),
            fine_dx_m=float(fine_dx_m),
            core_radius_km=float(core_radius_km),
            background_km=float(background_km),
            admission=MappingProxyType(dict(admission)),
        )
    static = Path(static)
    static_dims = _dimensions(static)
    if static_dims.get("nCells") != dims["nCells"]:
        raise MeshRowRefusal(
            f"{grid} has nCells={dims['nCells']} and {static} has "
            f"nCells={static_dims.get('nCells')}; the pair was not generated "
            f"together and a row pinning both would bind a static to the "
            f"wrong mesh"
        )
    return MeshRow(
        kind="generated-global",
        name=name,
        n_cells=int(dims["nCells"]),
        n_edges=int(dims["nEdges"]),
        n_levels=int(n_levels),
        n_interfaces=int(n_levels) + 1,
        n_soil_levels=int(n_soil_levels),
        nominal_dx_m=float(fine_dx_m),
        dt_seconds=float(dt_seconds),
        grid=str(grid),
        grid_bytes=grid.stat().st_size,
        grid_sha256=sha256_file(grid),
        static=str(static),
        static_bytes=static.stat().st_size,
        static_sha256=sha256_file(static),
        spec_sha256=sha256_file(Path(spec_path)),
        generator_receipt=str(generator_receipt),
        static_receipt=str(static_receipt),
        point_deg=(float(point_deg[0]), float(point_deg[1])),
        fine_dx_m=float(fine_dx_m),
        core_radius_km=float(core_radius_km),
        background_km=float(background_km),
        admission=MappingProxyType(dict(admission)),
    )


def _variable_values(path: Path, name: str):
    from netCDF4 import Dataset
    import numpy as np
    from .netcdf_lock import NETCDF

    with NETCDF, Dataset(str(path)) as dataset:
        variable = dataset.variables.get(name)
        if variable is None:
            return None, float(getattr(dataset, "sphere_radius", 0.0) or 0.0)
        return np.asarray(variable[:]), float(getattr(dataset, "sphere_radius", 0.0) or 0.0)


def describe_own_mesh(
    *,
    name: str,
    grid: Path,
    static: Path,
    init: Path | None = None,
    lbc_source: str | None = None,
) -> MeshRow:
    """A row for a mesh of the user's own, read from its files (0.7.3).

    Until 0.7.3 the forecast door refused any ``--mesh`` that was not a shipped row or one written by hex's own
    generator, fetcher or cull ("the door cannot size the run").  Every value a row holds is in the files: cells and
    edges from the grid, levels and soil levels from the init (else the static), the finest spacing from the static's
    nominalMinDc (else its smallest dcEdge), the coarsest from its largest dcEdge, and the boundary rings from the
    grid's bdyMask triple when it carries one.  The timestep default is MPAS's 6 s per km of the finest spacing.  The
    bind measures the geometry and the Courant number on the same files, as it does for every row.
    """

    import numpy as np
    from .mpas_defaults import default_dt_seconds

    grid, static = Path(grid), Path(static)
    dims = _dimensions(grid)
    for key in ("nCells", "nEdges"):
        if key not in dims:
            raise MeshRowRefusal(f"{grid} declares no {key}; it is not an MPAS grid")
    static_dims = _dimensions(static)
    if static_dims.get("nCells") != dims["nCells"]:
        raise MeshRowRefusal(
            f"{grid} has nCells={dims['nCells']} and {static} has nCells={static_dims.get('nCells')}; the static "
            "belongs to another mesh, so its fields would land on the wrong cells")
    init_dims = _dimensions(Path(init)) if init is not None and Path(init).is_file() else {}
    levels = init_dims.get("nVertLevels") or static_dims.get("nVertLevels")
    if not levels:
        raise MeshRowRefusal(
            f"neither {init} nor {static} declares nVertLevels; the run's arrays are sized by the level count")
    soil = init_dims.get("nSoilLevels") or static_dims.get("nSoilLevels") or 4
    nominal, _ = _variable_values(static, "nominalMinDc")
    dc_edge, _ = _variable_values(static, "dcEdge")
    if dc_edge is None:
        raise MeshRowRefusal(f"{static} carries no dcEdge; the step cannot be measured against the mesh spacing")
    dc_edge = np.asarray(dc_edge, dtype=np.float64)
    finest = float(np.float32(np.asarray(nominal).ravel()[0])) if nominal is not None else float(
        np.float32(dc_edge.min()))
    coarsest = float(dc_edge.max())
    regional: dict[str, Any] = {}
    masks = {}
    from .mesh import REGIONAL_BOUNDARY_MASK_NAMES, regional_boundary_mask_digest

    for mask in REGIONAL_BOUNDARY_MASK_NAMES:
        values, _ = _variable_values(grid, mask)
        if values is not None:
            masks[mask] = values
    width = max((int(np.asarray(v).max()) for v in masks.values()), default=0)
    if len(masks) == len(REGIONAL_BOUNDARY_MASK_NAMES) and width > 0:
        regional = {"boundary_zone_width": width,
                    "bdy_mask_sha256": regional_boundary_mask_digest(masks),
                    "lbc_source": lbc_source}
    grid_sha = sha256_file(grid)
    return MeshRow(
        kind=OWN_MESH_KIND,
        name=name,
        n_cells=int(dims["nCells"]),
        n_edges=int(dims["nEdges"]),
        n_levels=int(levels),
        n_interfaces=int(levels) + 1,
        n_soil_levels=int(soil),
        nominal_dx_m=finest,
        dt_seconds=float(default_dt_seconds(finest)["dt_seconds"]),
        grid=str(grid.resolve()),
        grid_bytes=grid.stat().st_size,
        grid_sha256=grid_sha,
        static=str(static.resolve()),
        static_bytes=static.stat().st_size,
        static_sha256=sha256_file(static),
        spec_sha256=grid_sha,
        generator_receipt="",
        static_receipt=None,
        point_deg=(0.0, 0.0),
        fine_dx_m=finest,
        core_radius_km=0.0,
        background_km=coarsest / 1000.0,
        admission=MappingProxyType({"scope": "own mesh: described from its files; every geometry and Courant "
                                             "admission is measured on them at bind"}),
        **regional,
    )


def describe_cull(
    *,
    name: str,
    parent: MeshRow,
    grid: Path,
    static: Path,
    cull_receipt: Path,
    cull_region: Mapping[str, Any],
    cull_pad_scale: float,
    lbc_source: str,
    admission: Mapping[str, Any],
    dt_seconds: float | None = None,
    static_receipt: Path | None = None,
) -> MeshRow:
    """Measure a freshly-cut pair and write the cull row that describes it.

    ``static_receipt`` names the receipt of the static this cull's static was
    cut from when that is not the parent's own (the halo route builds it on a
    wider cut of the parent, which has none).
    """

    from netCDF4 import Dataset
    import numpy as np

    from .mesh import REGIONAL_BOUNDARY_MASK_NAMES, regional_boundary_mask_digest

    from .netcdf_lock import NETCDF

    grid = Path(grid)
    static = Path(static)
    with NETCDF, Dataset(str(grid)) as dataset:
        dataset.set_auto_maskandscale(False)
        dims = {key: int(value.size) for key, value in dataset.dimensions.items()}
        masks = {
            item: dataset.variables[item][:]
            for item in REGIONAL_BOUNDARY_MASK_NAMES
            if item in dataset.variables
        }
    if len(masks) != len(REGIONAL_BOUNDARY_MASK_NAMES):
        raise MeshRowRefusal(
            f"{grid} carries {sorted(masks)} of the boundary-mask triple "
            f"{list(REGIONAL_BOUNDARY_MASK_NAMES)}; a cull with an "
            f"incomplete triple cannot identify its own rings"
        )
    zone_width = int(np.max(np.asarray(masks["bdyMaskCell"])))
    digest = regional_boundary_mask_digest(masks)
    if zone_width <= 0:
        raise MeshRowRefusal(
            f"{grid} carries an all-zero boundary mask, so it is not a "
            f"limited-area cull; register it as a global row instead"
        )
    if not lbc_source:
        raise MeshRowRefusal(
            f"a cull row for {name!r} declares a {zone_width}-ring boundary "
            f"zone and no lbc_source, so nothing is registered to force it "
            f"and a run would integrate an unforced boundary inward"
        )
    return MeshRow(
        kind="generated-cull",
        name=name,
        n_cells=int(dims["nCells"]),
        n_edges=int(dims["nEdges"]),
        n_levels=parent.n_levels,
        n_interfaces=parent.n_interfaces,
        n_soil_levels=parent.n_soil_levels,
        nominal_dx_m=parent.nominal_dx_m,
        dt_seconds=float(parent.dt_seconds if dt_seconds is None else dt_seconds),
        grid=str(grid),
        grid_bytes=grid.stat().st_size,
        grid_sha256=sha256_file(grid),
        static=str(static),
        static_bytes=static.stat().st_size,
        static_sha256=sha256_file(static),
        spec_sha256=parent.spec_sha256,
        generator_receipt=parent.generator_receipt,
        static_receipt=(
            str(static_receipt) if static_receipt is not None else parent.static_receipt
        ),
        point_deg=parent.point_deg,
        fine_dx_m=parent.fine_dx_m,
        core_radius_km=parent.core_radius_km,
        background_km=parent.background_km,
        admission=MappingProxyType(dict(admission)),
        parent_row=parent.name,
        boundary_zone_width=zone_width,
        bdy_mask_sha256=digest,
        lbc_source=str(lbc_source),
        cull_receipt=str(cull_receipt),
        cull_region=MappingProxyType(json.loads(json.dumps(dict(cull_region)))),
        cull_pad_scale=float(cull_pad_scale),
    )


# ---------------------------------------------------------------------------
# applying rows to the registry
# ---------------------------------------------------------------------------
def _verify_bytes(row: MeshRow) -> None:
    grid_only = row.kind == PARENT_GRID_KIND
    if grid_only and row.static is not None:
        raise MeshRowRefusal(
            f"the {PARENT_GRID_KIND} row {row.name!r} names a static at "
            f"{row.static}; that kind describes a parent with no static, so a "
            f"row carrying one is not what it says it is"
        )
    if not grid_only and (row.static is None or row.static_sha256 is None
                          or row.static_bytes is None):
        raise MeshRowRefusal(
            f"the {row.kind} row {row.name!r} names no static; a runnable row "
            f"pins its static by bytes and digest, and only a "
            f"{PARENT_GRID_KIND} row may go without one"
        )
    checks = [("grid", Path(row.grid), row.grid_bytes, row.grid_sha256)]
    if not grid_only:
        checks.append(("static", Path(row.static), row.static_bytes, row.static_sha256))
    for role, file_path, want_bytes, want_sha in checks:
        if not file_path.is_file():
            raise MeshRowRefusal(
                f"the mesh row {row.name!r} names a {role} at {file_path} "
                f"that is not a file"
            )
        size = file_path.stat().st_size
        if size != want_bytes:
            raise MeshRowRefusal(
                f"the mesh row {row.name!r} declares a {role} of {want_bytes} "
                f"bytes and {file_path} is {size}.  The row was written from "
                f"the generator's receipt; a mismatch means the file moved "
                f"under it"
            )
        measured = sha256_file(file_path)
        if measured != want_sha:
            raise MeshRowRefusal(
                f"the mesh row {row.name!r} declares a {role} SHA-256 "
                f"{want_sha[:16]}... and {file_path} digests to "
                f"{measured[:16]}..."
            )


def apply_rows(
    registry: Mapping[str, Any], binding_type: Any, path: Path | str | None = None,
    rows: Sequence[MeshRow] | None = None,
) -> Mapping[str, Any]:
    """Return ``registry`` with the runtime rows added (those of ``path``/$WOOF_HEX_MESH_ROWS, or ``rows``).

    Returns the mapping UNCHANGED when no runtime row file is named, which
    is every ordinary run.
    """

    rows = load_rows(path) if rows is None else list(rows)
    if not rows:
        return registry
    patched = dict(registry)
    #: Parents described by their grid alone: verified, never bound.
    lineage: dict[str, MeshRow] = {}
    for row in rows:
        if row.kind not in ROW_KINDS:
            raise MeshRowRefusal(
                f"the mesh row {row.name!r} is of kind {row.kind!r}; this "
                f"build knows {list(ROW_KINDS)}"
            )
        if row.name in registry:
            raise MeshRowRefusal(
                f"the runtime row {row.name!r} collides with a shipped "
                f"registry row.  A runtime row may never shadow one: the "
                f"shipped row pins bytes a person reviewed and this one "
                f"would replace them silently"
            )
        if row.name in patched or row.name in lineage:
            raise MeshRowRefusal(
                f"two runtime row files both register {row.name!r}; a name "
                f"must resolve to exactly one pair of files"
            )
        _verify_bytes(row)
        if row.kind == PARENT_GRID_KIND:
            lineage[row.name] = row
            continue
        regional: dict[str, Any] = {}
        if row.kind == OWN_MESH_KIND and row.boundary_zone_width is not None:
            # A limited-area mesh of the user's own: its rings are the grid's own.  With no boundary source the bind
            # still refuses it by name (admit_regional_row: nothing would force the zone).
            regional = {
                "boundary_zone_width": int(row.boundary_zone_width),
                "bdy_mask_sha256": row.bdy_mask_sha256,
                "lbc_source": row.lbc_source,
            }
        if row.kind == "generated-cull":
            if not row.parent_row or (
                row.parent_row not in patched and row.parent_row not in lineage
            ):
                # 0.7.3: recorded, not refused.  The cull's own grid and static are pinned in its own row, so the
                # parent is not needed to run it; the missing lineage is said once and kept in the row's notes.
                print(f"woof hex: the cull row {row.name!r} names parent {row.parent_row!r}, which is neither in "
                      "its own row file nor a registered mesh; its lineage is not recorded, and it runs on its own "
                      "files", flush=True)
            if not row.lbc_source:
                raise MeshRowRefusal(
                    f"the cull row {row.name!r} declares a "
                    f"{row.boundary_zone_width}-ring boundary zone and no "
                    f"lbc_source, so nothing is registered to force it"
                )
            regional = {
                "boundary_zone_width": int(row.boundary_zone_width or 0),
                "bdy_mask_sha256": row.bdy_mask_sha256,
                "lbc_source": row.lbc_source,
            }
        # A generated global row's background is its coarsest cell, which
        # the convection decision needs from the row alone at preflight (a
        # variable mesh is decided per cell; woof.hex.convection_admission).
        # A cull keeps only part of its parent, so it carries no claim.
        if row.kind != "generated-cull" and not regional.get("boundary_zone_width") and "coarsest_dx_m" in getattr(
            binding_type, "__dataclass_fields__", {}
        ):
            regional["coarsest_dx_m"] = float(row.background_km) * 1000.0
        patched[row.name] = binding_type(
            name=row.name,
            n_cells=row.n_cells,
            n_edges=row.n_edges,
            n_levels=row.n_levels,
            n_interfaces=row.n_interfaces,
            n_soil_levels=row.n_soil_levels,
            nominal_dx_m=row.nominal_dx_m,
            dt_seconds=row.dt_seconds,
            grid_bytes=row.grid_bytes,
            grid_sha256=row.grid_sha256,
            static_bytes=row.static_bytes,
            static_sha256=row.static_sha256,
            drop_carried_deformation=True,
            notes=row.notes(),
            **regional,
        )
    return MappingProxyType(patched)


__all__ = [
    "CULL_ROW_MARKER",
    "GENERATED_ROW_MARKER",
    "MESH_ROWS_ENVIRONMENT",
    "MESH_ROWS_FILENAME",
    "ROWS_SCHEMA",
    "ROW_KINDS",
    "MeshRow",
    "MeshRowRefusal",
    "OWN_MESH_KIND",
    "PARENT_GRID_KIND",
    "append_row",
    "apply_rows",
    "describe_cull",
    "describe_generated",
    "describe_own_mesh",
    "load_rows",
    "read_rows",
    "row_files",
    "sha256_file",
    "write_rows",
]


def describe_resolution_spec(*, spec: Mapping[str, Any], **kwargs: Any) -> MeshRow:
    """Register an authored global spec without a hand registry row."""
    from dataclasses import replace

    if kwargs["admission"].get("regional"):
        raise MeshRowRefusal("a global resolution spec produced a regional mesh")
    row = describe_generated(**kwargs)
    if row.kind != "generated-global":
        raise MeshRowRefusal("a runnable global VR row requires the generated static")
    return replace(row, resolution_spec=MappingProxyType(dict(spec)))


def static_receipt_of(name: Any) -> str | None:
    """The static receipt a runtime row named ``name`` records, or None (a shipped mesh, or no such row)."""

    for piece in os.environ.get(MESH_ROWS_ENVIRONMENT, "").split(os.pathsep):
        try:
            rows = json.loads(Path(piece).read_text(encoding="utf-8")).get("rows", ()) if piece else ()
        except (OSError, ValueError):
            continue
        for row in rows:
            if row.get("name") == name and row.get("static_receipt"):
                return str(row["static_receipt"])
    return None
