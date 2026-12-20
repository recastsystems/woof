"""``woof hex mesh-rotate``: move a one-cap variable-resolution global mesh's fine cap to a new centre.

    woof hex mesh-rotate --grid G.grid.nc [--static G.static.nc] --center-lat LAT --center-lon LON --out DIR
                          [--from-center LAT,LON] [--geog ROOT] [--nominal-dx-m M] [--no-static]

The grid is turned rigidly on the sphere (:func:`woof.hex.moving_mesh.rotate_grid`, the rotation the moving door and the
zoom globe already use), so the cap's spacing, ramp and cell count are the source's, centred on the new point.  The
static is never rotated: terrain, land use, soil and the drag statistics belong to the ground under each cell, so it is
built again from WPS_GEOG on the rotated grid (``rw_mpas_static``, as ``mesh-plan`` builds a generated grid's).  A
``--static`` given is read for its nominal spacing only.

Only a mesh whose spacing depends on the distance from one centre (one concentric cap, or a uniform mesh) is rotated:
any other mesh would carry its other fine areas to the wrong places, so it is refused with the ring that shows it.

THE BREAKAGE THIS PREVENTS (17 Dec 2026): the Hex Direct pipeline re-centred its 48 -> 3 km mesh for a box outside its
CONUS patch with ``woof hex moving --grid ... --center-lat ... --center-lon ...``, which no woof hex has; rotation
existed only inside a moving case (``moving prepare-member --rotate-from``), so the site refused every such box.

Writes, under ``--out``: ``<stem>-<point>.grid.nc``, ``<stem>-<point>.static.nc`` and ``mesh-rotate-receipt.json``
(schema ``gpuwm-hex.mesh-rotate/v1``): the source and output SHA-256s, the measured cap (finest spacing, fine radius,
the widest spacing spread in any ring about its centre), the rotation, the static build and the spacing the rotated
grid holds at the new centre, read from the written file.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

from .errors import MpasPortError

SCHEMA = "gpuwm-hex.mesh-rotate/v1"
EARTH_RADIUS_M = 6371229.0
#: The widest p98/p02 spacing ratio a ring of cells about the cap's centre may hold, after the radial profile is taken
#: out.  One concentric cap keeps every ring near one spacing, up to its generator's scatter: measured 1.13 on hex's own
#: 48 -> 3 km template and 1.51 on the rw-mpas 0.1.0 48 -> 3 km 610,089-cell mesh (17 Dec 2026).  A second fine area
#: puts its cells into the rings of the background around it: 8.33 for the E4 start member (a 3 km core and a 3 km
#: static zone in a 96 km globe), about the ratio of the two spacings.
CONCENTRIC_TOLERANCE = 2.0
#: Rings: equal numbers of cells in order of distance from the centre, so a ring is thin where cells are dense.
RINGS = 400
#: The finest cells: within this factor of the smallest spacing.
FINE_FACTOR = 1.25
#: A mesh whose p98/p02 spacing ratio over all cells is under this is uniform: any rotation is the same mesh shape.
UNIFORM_RATIO = 1.15


class MeshRotateRefusal(MpasPortError):
    """A mesh-rotate the door will not make, with its reason."""


def _unit(lat_rad, lon_rad):
    import numpy as np
    lat, lon = np.asarray(lat_rad, dtype=np.float64), np.asarray(lon_rad, dtype=np.float64)
    return np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)


def _degrees(vector) -> tuple[float, float]:
    x, y, z = (float(v) for v in vector)
    norm = math.sqrt(x * x + y * y + z * z)
    return math.degrees(math.asin(max(-1.0, min(1.0, z / norm)))), math.degrees(math.atan2(y, x))


def cell_spacing_m(area, sphere_radius: float):
    """Each cell's spacing, the centre distance of a regular hexagon of its area, in metres."""
    import numpy as np
    area = np.asarray(area, dtype=np.float64)
    if sphere_radius < 10.0:  # unit-sphere files (the hex generator's and MPAS's x1 grids) record radians squared
        area = area * EARTH_RADIUS_M ** 2
    return np.sqrt(2.0 * area / math.sqrt(3.0))


def cap_geometry(lat_rad, lon_rad, spacing_m, centre_deg: tuple[float, float] | None = None, *,
                 rings: int = RINGS) -> dict[str, Any]:
    """The cap a mesh holds: its centre (given, or the mean direction of the finest cells), finest spacing, fine
    radius and the widest p98/p02 spacing ratio of any ring of cells about the centre (``ring_ratio``)."""
    import numpy as np
    spacing = np.asarray(spacing_m, dtype=np.float64)
    xyz = _unit(lat_rad, lon_rad)
    finest = float(spacing.min())
    spread = float(np.percentile(spacing, 98) / np.percentile(spacing, 2))
    fine = spacing <= FINE_FACTOR * finest
    if centre_deg is not None:
        centre = _unit(math.radians(centre_deg[0]), math.radians(centre_deg[1]))
        how = "given"
    elif spread < UNIFORM_RATIO:
        return {"uniform": True, "finest_m": finest, "spacing_ratio_all": spread, "centre_deg": None,
                "centre_from": "uniform mesh: no cap", "ring_ratio": spread, "fine_cells": int(fine.sum())}
    else:
        # The cells finer than the geometric mean of the finest and coarsest spacing: the cap and the inner half of its
        # ramp, symmetric about the centre.  The finest cells alone lean with the generator's scatter: 48 km off on the
        # rw-mpas 580k mesh, against 12.8 km for this cut (its spec centre 37.0N 91.0W).
        mean = xyz[spacing <= math.sqrt(finest * float(spacing.max()))].mean(axis=0)
        centre = mean / np.linalg.norm(mean)
        how = "mean direction of the cells finer than the geometric mean of the finest and coarsest spacing"
    distance_km = np.arccos(np.clip(xyz @ centre, -1.0, 1.0)) * EARTH_RADIUS_M / 1000.0
    order = np.argsort(distance_km, kind="stable")
    chunks = [chunk for chunk in np.array_split(order, max(1, min(rings, len(order) // 50))) if len(chunk) >= 20]
    # The radial profile (each ring's median spacing at its median distance) is taken out first, so a ring's spread is
    # the cells' scatter about the profile and not the ramp across the ring's own width.
    ring_km = np.array([np.median(distance_km[chunk]) for chunk in chunks])
    ring_m = np.array([np.median(spacing[chunk]) for chunk in chunks])
    residual = spacing / np.interp(distance_km, ring_km, ring_m)
    worst, worst_at = 1.0, 0.0
    for chunk, at in zip(chunks, ring_km):
        low, high = np.percentile(residual[chunk], (2, 98))
        ratio = float(high / low)
        if ratio > worst:
            worst, worst_at = ratio, float(at)
    return {"uniform": False, "centre_deg": list(_degrees(centre)), "centre_from": how, "finest_m": finest,
            "fine_cells": int(fine.sum()), "fine_radius_km": float(distance_km[fine].max()),
            "spacing_ratio_all": spread, "ring_ratio": worst, "ring_ratio_at_km": worst_at, "rings": rings}


def _point_token(lat: float, lon: float) -> str:
    return f"{'n' if lat >= 0 else 's'}{abs(lat):05.2f}{'e' if lon >= 0 else 'w'}{abs(lon):06.2f}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_cells(grid: Path):
    from netCDF4 import Dataset
    import numpy as np
    with Dataset(grid) as ds:
        radius = float(getattr(ds, "sphere_radius", EARTH_RADIUS_M))
        lat = np.asarray(ds["latCell"][:], dtype=np.float64)
        lon = np.asarray(ds["lonCell"][:], dtype=np.float64)
        area = np.asarray(ds["areaCell"][:], dtype=np.float64)
    return lat, lon, cell_spacing_m(area, radius)


def _nominal_dx_m(paths: Sequence[Path | None]) -> float | None:
    """``nominalMinDc`` from the first file that records it, in metres (unit-sphere files scaled)."""
    from netCDF4 import Dataset
    import numpy as np
    for path in paths:
        if path is None or not Path(path).is_file():
            continue
        with Dataset(path) as ds:
            if "nominalMinDc" not in ds.variables:
                continue
            value = float(np.min(np.asarray(ds["nominalMinDc"][:], dtype=np.float64)))
            radius = float(getattr(ds, "sphere_radius", EARTH_RADIUS_M))
            return value * EARTH_RADIUS_M if radius < 10.0 else value
    return None


def spacing_at(grid: Path, lat_deg: float, lon_deg: float) -> dict[str, Any]:
    """The cell of ``grid`` nearest the point and its spacing, read from the file."""
    import numpy as np
    lat, lon, spacing = _read_cells(grid)
    xyz = _unit(lat, lon)
    point = _unit(math.radians(lat_deg), math.radians(lon_deg))
    index = int(np.argmax(xyz @ point))
    distance_km = float(np.arccos(np.clip(xyz[index] @ point, -1, 1)) * EARTH_RADIUS_M / 1000.0)
    near = np.arccos(np.clip(xyz @ point, -1, 1)) * EARTH_RADIUS_M / 1000.0 <= 100.0
    return {"cell": index, "cell_deg": [math.degrees(lat[index]), math.degrees(lon[index])],
            "distance_km": distance_km, "spacing_m": float(spacing[index]),
            "within_100_km": {"cells": int(near.sum()), "median_spacing_m": float(np.median(spacing[near])),
                              "max_spacing_m": float(spacing[near].max())}}


def add_mesh_rotate_parser(commands: Any) -> None:
    parser = commands.add_parser(
        "mesh-rotate",
        help="move a one-cap variable-resolution global mesh's fine cap to a new centre and build its static there",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", type=Path, required=True, help="the source global grid (MPAS grid file)")
    parser.add_argument("--static", type=Path, default=None,
                        help="the source static: read for its nominal spacing only, never rotated (the static is "
                             "built again at the new place)")
    parser.add_argument("--center-lat", type=float, required=True, help="the new centre's latitude, degrees")
    parser.add_argument("--center-lon", type=float, required=True, help="the new centre's longitude, degrees")
    parser.add_argument("--out", type=Path, required=True, help="the folder the rotated grid, static and receipt go in")
    parser.add_argument("--from-center", metavar="LAT,LON", default=None,
                        help="the cap's centre in --grid (default: the mean direction of its finest cells)")
    parser.add_argument("--geog", type=Path, default=None, help="WPS_GEOG root for the static (default: as mesh-plan)")
    parser.add_argument("--static-exe", type=Path, default=None, help="rw_mpas_static to use (default: the engine's)")
    parser.add_argument("--nominal-dx-m", type=float, default=None,
                        help="the finest nominal spacing the static records (default: nominalMinDc of --grid or "
                             "--static, else the measured finest spacing)")
    parser.add_argument("--no-static", action="store_true", help="rotate the grid only")
    parser.add_argument("--concentric-tolerance", type=float, default=CONCENTRIC_TOLERANCE,
                        help=f"the widest p98/p02 spacing ratio a ring about the centre may hold "
                             f"(default {CONCENTRIC_TOLERANCE})")
    parser.set_defaults(handler=run_mesh_rotate)


def spec_beside(grid: Path) -> tuple[dict[str, Any] | None, Path | None]:
    """The generator spec written beside ``grid`` (``<stem>.json`` or ``<stem>.spec.json``), if one is there."""
    stem = grid.name.split(".")[0]
    for candidate in (grid.parent / f"{stem}.json", grid.parent / f"{stem}.spec.json"):
        if candidate.is_file():
            try:
                spec = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(spec, dict) and "background_km" in spec and isinstance(spec.get("regions"), list):
                return spec, candidate
    return None, None


def spec_centre(spec: dict[str, Any], path: Path) -> tuple[float, float]:
    """The one cap's centre a generator spec names, or a refusal when it names anything else."""
    regions = spec.get("regions") or []
    kinds = [str((region.get("shape") or {}).get("kind")) for region in regions]
    if len(regions) != 1 or kinds != ["cap"]:
        raise MeshRotateRefusal(f"{path} names {len(regions)} region(s) ({', '.join(kinds) or 'none'}), not one cap: a "
                                "rotation would move its other fine areas too. Build a mesh at the new centre instead "
                                "(woof hex mesh-plan --global-mesh --generate).")
    lat, lon = regions[0]["shape"]["center_deg"]
    return float(lat), float(lon)


def _centre_arg(text: str | None) -> tuple[float, float] | None:
    if text is None:
        return None
    try:
        lat, lon = (float(part) for part in text.split(","))
    except ValueError:
        raise MeshRotateRefusal(f"--from-center {text!r} is not LAT,LON") from None
    return lat, lon


def run_mesh_rotate(arguments: argparse.Namespace) -> int:
    began = time.monotonic()
    grid = Path(arguments.grid)
    if not grid.is_file():
        raise MeshRotateRefusal(f"--grid {grid} is not a file")
    lat, lon = float(arguments.center_lat), float(arguments.center_lon)
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 360.0):
        raise MeshRotateRefusal(f"--center-lat {lat} --center-lon {lon} is not a point on the globe")
    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = grid.name.split(".")[0]
    token = _point_token(lat, lon if lon <= 180.0 else lon - 360.0)
    rotated = out / f"{stem}-{token}.grid.nc"
    static = out / f"{stem}-{token}.static.nc"
    receipt_path = out / "mesh-rotate-receipt.json"
    for path in (rotated, static):
        if path.exists():
            raise MeshRotateRefusal(f"{path} exists: give a new --out")

    cell_lat, cell_lon, spacing = _read_cells(grid)
    given = _centre_arg(arguments.from_center)
    spec, spec_path = (None, None) if given is not None else spec_beside(grid)
    if spec is not None:
        given = spec_centre(spec, spec_path)
    cap = cap_geometry(cell_lat, cell_lon, spacing, given)
    if spec is not None:
        measured = cap_geometry(cell_lat, cell_lon, spacing)
        cap["centre_from"] = f"the generator spec {spec_path}"
        if measured.get("centre_deg"):
            a = _unit(*(math.radians(v) for v in cap["centre_deg"]))
            b = _unit(*(math.radians(v) for v in measured["centre_deg"]))
            cap["measured_centre_deg"] = measured["centre_deg"]
            cap["measured_centre_off_km"] = math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b))))) * 111.195
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source": {"grid": str(grid), "grid_sha256": _sha256(grid), "cells": int(len(spacing)),
                   "static": str(arguments.static) if arguments.static else None},
        "cap": cap, "to_deg": [lat, lon], "outcome": "running"}
    if not cap["uniform"] and cap["ring_ratio"] > float(arguments.concentric_tolerance):
        receipt["outcome"] = "refused"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        raise MeshRotateRefusal(
            f"{grid} is not one concentric cap: a ring {cap['ring_ratio_at_km']:,.0f} km from its centre "
            f"({cap['centre_deg'][0]:.2f}, {cap['centre_deg'][1]:.2f}) holds spacings {cap['ring_ratio']:.2f} times "
            f"apart (p98/p02; at most {arguments.concentric_tolerance} for one cap), so a rotation would move its other "
            "fine areas too. Build a mesh at the new centre instead (woof hex mesh-plan --global-mesh --generate).")
    start = tuple(cap["centre_deg"]) if cap["centre_deg"] is not None else (0.0, 0.0)

    from .moving_mesh import rotate_grid
    file_id = hashlib.sha256(f"{receipt['source']['grid_sha256']} {lat!r} {lon!r}".encode()).hexdigest()[:32]
    rotation = rotate_grid(grid, rotated, start=list(start), end=[lat, lon], file_id=file_id)
    receipt["rotation"] = rotation
    receipt["grid"] = {"path": str(rotated), "sha256": rotation.get("sha256") or _sha256(rotated)}
    print(f"mesh-rotate: {grid.name} cap at ({start[0]:.2f}, {start[1]:.2f}) -> ({lat:.2f}, {lon:.2f}) in "
          f"{rotation.get('wall_seconds', 0.0):.1f} s: {rotated}", flush=True)

    if not arguments.no_static:
        from . import mesh_point
        from .card_fit import run_stage
        from .engines import STATIC, resolve
        nominal = (arguments.nominal_dx_m or _nominal_dx_m([grid, arguments.static])
                   or round(cap["finest_m"], 1))
        engine = resolve(STATIC, arguments.static_exe)
        geog = mesh_point.resolve_geog(arguments.geog)
        static_receipt = out / "mesh-rotate-static.json"
        started = time.monotonic()
        result = run_stage([str(engine), "--grid", str(rotated), "--out", str(static), "--geog", str(geog),
                            "--nominal-dx-m", str(nominal), "--native-init", "--native-gwd-static",
                            "--receipt", str(static_receipt)], name="static", directory=out / "logs")
        if result["returncode"]:
            receipt["outcome"] = "failed"
            receipt["static"] = result
            receipt_path.write_text(json.dumps(receipt, indent=2, default=str) + "\n", encoding="utf-8")
            raise MeshRotateRefusal(f"the static build exited {result['returncode']}; log {result['log']}")
        errors = mesh_point.static_coordinate_errors(rotated, static)
        if errors:
            raise MeshRotateRefusal(errors[0])
        admission = mesh_point.admit_pair(rotated, static, fine_dx_m=float(nominal))
        receipt["static"] = {"path": str(static), "sha256": _sha256(static), "engine": str(engine),
                             "geog": str(geog), "nominal_dx_m": float(nominal),
                             "seconds": round(time.monotonic() - started, 1), "log": result.get("log"),
                             "dt_seconds": (admission.get("timestep_choice") or {}).get("dt_seconds")}
        print(f"mesh-rotate: static built in {receipt['static']['seconds']:.0f} s: {static}", flush=True)

    receipt["at_new_centre"] = spacing_at(rotated, lat, lon)
    receipt["outcome"] = "done"
    receipt["seconds"] = round(time.monotonic() - began, 1)
    receipt_path.write_text(json.dumps(receipt, indent=2, default=str) + "\n", encoding="utf-8")
    near = receipt["at_new_centre"]
    print(f"mesh-rotate: at ({lat:.2f}, {lon:.2f}) the nearest cell is {near['distance_km']:.1f} km away with "
          f"{near['spacing_m']:,.0f} m spacing; within 100 km the median is "
          f"{near['within_100_km']['median_spacing_m']:,.0f} m. Receipt {receipt_path}", flush=True)
    return 0


__all__ = ["CONCENTRIC_TOLERANCE", "MeshRotateRefusal", "SCHEMA", "add_mesh_rotate_parser", "cap_geometry",
           "cell_spacing_m", "run_mesh_rotate", "spacing_at"]
