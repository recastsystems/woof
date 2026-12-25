#!/usr/bin/env python3
"""Global Variable-Resolution (global_vr) Hex Mesh Support for WOOF-RDA.

Provides:
  1. Auto-detection of mesh topology (`global_vr` vs `regional`) from MPAS grid/init
     NetCDFs or geometry objects (`bdyMaskCell`, `on_a_sphere`, `areaCell` ratio).
  2. Zero-LBC mode switch helpers (`apply_lbcs=False`, full-domain `ones(nCells)`
     interior mask with zero relaxation rim).
  3. Exact 3D unit-vector spherical geometry `(lat, lon) -> (x, y, z)` on S^2:
     - 100% dateline-safe (continuous across +/-180 deg) and pole-safe (no cos(lat) distortion)
     - 3D spherical cKDTree lookup with chord & great-circle distances
     - reference-angle Fibonacci sphere coarse grids
     - Bochner 3D-chord random Fourier spherical Gaussian random field (`spherical_smooth_2d_cell_noise`)
     - Exact spherical Gaussian low-pass filter (`spherical_gaussian_lowpass`) for hourly >200 km anchoring
     - Exact-transpose `SphericalSurface2DCoarseB` and `SphericalSynopticCoarseB` operators
       (strictly self-adjoint <fwd(v), y> == <v, adj(y)> on both NumPy CPU and CuPy GPU)
  4. Resolution-aware `dx_cell_km` storm-scale sigmoid tapering:
       w_storm(dx) = sigmoid((dx_cutoff_km - dx_cell_km) / width_km)
     Full storm-scale 3 km B_dyn + radar Z/Vr inside the fine cap, smoothly tapering to 0
     in the coarse 15-60 km global shell while keeping synoptic B_syn (240 km) and global
     surface/upper-air/satellite observations active everywhere.
  5. Generalized dual-parent ensemble roster presets (`regional`: 4 RRFS + 4 HRRR;
     `global_vr`: 4 GFS + 4 IFS or 4 GFS_RRFS + 4 IFS_HRRR; or arbitrary --parent-a/--parent-b).

Pure NumPy / SciPy / netCDF4 (explicit CuPy GPU interop when GPU arrays are supplied).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import netCDF4 as nc
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

EARTH_RADIUS_M: float = 6_371_229.0
EARTH_RADIUS_KM: float = EARTH_RADIUS_M / 1000.0

VALID_MESH_TOPOLOGIES: Tuple[str, ...] = ("auto", "regional", "global_vr")

# Built-in dual-parent 4+4 ensemble presets
DUAL_PARENT_PRESETS: Dict[str, Tuple[str, str]] = {
    "regional": ("rrfs", "hrrr"),
    "global_vr": ("gfs", "ifs"),
    "global_vr_gfs_ifs": ("gfs", "ifs"),
    "global_vr_hybrid": ("gfs_rrfs", "ifs_hrrr"),
}

SAFE_PARENT_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


# -----------------------------------------------------------------------------
# Array backend helpers (seamless CPU NumPy + GPU CuPy)
# -----------------------------------------------------------------------------

def _is_cupy_array(arr: Any) -> bool:
    return type(arr).__module__.startswith("cupy")


def _to_numpy(arr: Any) -> np.ndarray:
    if arr is None:
        return np.empty((0,), dtype=np.float64)
    if hasattr(arr, "get") and callable(arr.get):
        return np.asarray(arr.get())
    return np.asarray(arr)


def _as_backend(np_arr: np.ndarray, *, use_cupy: bool, dtype: Any = np.float32) -> Any:
    if use_cupy:
        import cupy as cp
        return cp.asarray(np_arr, dtype=dtype)
    return np.asarray(np_arr, dtype=dtype)


# -----------------------------------------------------------------------------
# 1. Dual-Parent Roster Preset Helpers
# -----------------------------------------------------------------------------

def normalize_parent_name(name: str) -> str:
    """Validate and normalize a parent family identifier (lowercase, filesystem/manifest safe)."""
    s = str(name).strip().lower()
    if not s or s in ("combined", ".", "..") or not SAFE_PARENT_RE.fullmatch(s):
        raise ValueError(
            f"Invalid parent family name {name!r}: must match [a-z0-9][a-z0-9._-]* and not be 'combined'"
        )
    return s


def resolve_dual_parents(
    mesh_topology: str = "regional",
    *,
    parent_a: Optional[str] = None,
    parent_b: Optional[str] = None,
    preset: Optional[str] = None,
) -> Tuple[str, str]:
    """Resolve dual-parent (parent_a, parent_b) pair for an 8-member (4+4) ensemble.

    Defaults:
      - regional  -> ("rrfs", "hrrr")
      - global_vr -> ("gfs", "ifs")
    Presets: "regional", "global_vr", "global_vr_gfs_ifs", "global_vr_hybrid" ("gfs_rrfs", "ifs_hrrr").
    Explicit parent_a / parent_b arguments override preset values.
    """
    if preset is not None:
        pkey = str(preset).strip().lower()
        if pkey not in DUAL_PARENT_PRESETS:
            raise ValueError(
                f"Unknown dual-parent preset {preset!r}; expected one of {sorted(DUAL_PARENT_PRESETS)}"
            )
        def_a, def_b = DUAL_PARENT_PRESETS[pkey]
    else:
        topo = str(mesh_topology).strip().lower()
        def_a, def_b = DUAL_PARENT_PRESETS["global_vr"] if topo == "global_vr" else DUAL_PARENT_PRESETS["regional"]

    out_a = normalize_parent_name(parent_a) if parent_a is not None else def_a
    out_b = normalize_parent_name(parent_b) if parent_b is not None else def_b
    return out_a, out_b


# -----------------------------------------------------------------------------
# 2. Spherical 3D Unit-Vector Geometry (Dateline & Pole Safe!)
# -----------------------------------------------------------------------------

def normalize_latlon_deg(lat: np.ndarray, lon: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert MPAS lat/lon (radians or degrees) to float64 degrees with lon wrapped to [-180, 180)."""
    la = np.asarray(lat, dtype=np.float64)
    lo = np.asarray(lon, dtype=np.float64)
    if la.size > 0 and float(np.max(np.abs(la))) <= (math.pi * 0.5 + 0.05) and float(np.max(np.abs(lo))) <= (2.0 * math.pi + 0.05):
        # Heuristic: MPAS NetCDF latCell/lonCell are in radians unless already in degrees
        # Only convert if range looks strictly radian (<= pi/2+eps for lat and <= 2*pi+eps for lon)
        # Note: callers with already-degree arrays should call latlon_to_unit_xyz directly.
        la = np.degrees(la)
        lo = np.degrees(lo)
    lo = ((lo + 180.0) % 360.0) - 180.0
    return la, lo


def latlon_to_unit_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Map (lat_deg, lon_deg) -> 3D unit vectors (x, y, z) on S^2 in float64.

    Completely invariant to +/-180 deg dateline wrap and smooth across +/-90 deg poles.
    """
    lat_r = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon_r = np.radians(np.asarray(lon_deg, dtype=np.float64))
    clat = np.cos(lat_r)
    x = clat * np.cos(lon_r)
    y = clat * np.sin(lon_r)
    z = np.sin(lat_r)
    return np.stack([x, y, z], axis=-1)


def unit_xyz_to_latlon(xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Invert 3D unit vectors (..., 3) -> (lat_deg, lon_deg) with lon in [-180, 180]."""
    arr = np.asarray(xyz, dtype=np.float64)
    norm = np.maximum(1e-15, np.linalg.norm(arr, axis=-1, keepdims=True))
    u = arr / norm
    lat_deg = np.degrees(np.arcsin(np.clip(u[..., 2], -1.0, 1.0)))
    lon_deg = np.degrees(np.arctan2(u[..., 1], u[..., 0]))
    return lat_deg, lon_deg


def spherical_chord_distance_km(
    xyz_a: np.ndarray,
    xyz_b: np.ndarray,
    *,
    radius_km: float = EARTH_RADIUS_KM,
) -> np.ndarray:
    """Euclidean 3D chord distance on a sphere of radius_km between unit vectors."""
    diff = np.asarray(xyz_a, dtype=np.float64) - np.asarray(xyz_b, dtype=np.float64)
    return np.linalg.norm(diff, axis=-1) * float(radius_km)


def spherical_great_circle_distance_km(
    xyz_a: np.ndarray,
    xyz_b: np.ndarray,
    *,
    radius_km: float = EARTH_RADIUS_KM,
) -> np.ndarray:
    """Exact great-circle arc distance (km) via numerically stable half-chord formula."""
    diff = np.asarray(xyz_a, dtype=np.float64) - np.asarray(xyz_b, dtype=np.float64)
    chord_unit = np.linalg.norm(diff, axis=-1)
    return 2.0 * float(radius_km) * np.arcsin(np.clip(0.5 * chord_unit, 0.0, 1.0))


def build_spherical_kdtree(lat_deg: np.ndarray, lon_deg: np.ndarray) -> cKDTree:
    """Build a 3D unit-sphere cKDTree (100% dateline- and pole-safe)."""
    xyz = latlon_to_unit_xyz(lat_deg, lon_deg).reshape(-1, 3)
    return cKDTree(xyz)


def query_spherical_kdtree(
    tree: cKDTree,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    *,
    k: int = 1,
    radius_km: float = EARTH_RADIUS_KM,
) -> Tuple[np.ndarray, np.ndarray]:
    """Query a 3D spherical cKDTree, returning (great_circle_dist_km, indices)."""
    xyz = latlon_to_unit_xyz(lat_deg, lon_deg).reshape(-1, 3)
    chord_u, idx = tree.query(xyz, k=int(k))
    gc_km = 2.0 * float(radius_km) * np.arcsin(np.clip(0.5 * np.asarray(chord_u, dtype=np.float64), 0.0, 1.0))
    return gc_km, np.asarray(idx, dtype=np.int32)


def fibonacci_sphere_nodes(n_nodes: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate n_nodes quasi-uniform points on the unit sphere via reference-angle Fibonacci lattice.

    Returns (xyz [N, 3], lat_deg [N], lon_deg [N]). Zero polar clustering, zero dateline seam.
    """
    n = max(4, int(n_nodes))
    idx = np.arange(n, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * idx / float(n)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    phi = golden_angle * np.arange(n, dtype=np.float64)
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    xyz = np.stack([x, y, z], axis=-1)
    lat_deg, lon_deg = unit_xyz_to_latlon(xyz)
    return xyz, lat_deg, lon_deg


def spans_dateline_or_high_lat(lat_deg: np.ndarray, lon_deg: np.ndarray) -> bool:
    """Return True if coordinates span near +/-180 deg dateline, >180 deg lon width, or |lat| > 68 deg."""
    la = np.asarray(lat_deg, dtype=np.float64)
    lo = ((np.asarray(lon_deg, dtype=np.float64) + 180.0) % 360.0) - 180.0
    if la.size == 0:
        return False
    if float(np.max(np.abs(la))) > 68.0:
        return True
    lo_span = float(np.max(lo) - np.min(lo))
    if lo_span > 180.0:
        return True
    # Also detect a narrow patch straddling +/-180 deg (points both < -170 and > +170)
    if bool(np.any(lo < -170.0)) and bool(np.any(lo > 170.0)):
        return True
    return False


# -----------------------------------------------------------------------------
# 3. Mesh Topology Auto-Detection & Resolution-Aware Storm-Scale Tapering
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class MeshTopologyInfo:
    """Resolved mesh topology and resolution statistics for WOOF-RDA."""

    topology: str                 # "global_vr" or "regional"
    apply_lbcs: bool              # False for global_vr, True for regional
    on_a_sphere: bool
    has_bdy_mask: bool
    n_bdy_cells: int
    n_cells: int
    min_dx_km: float
    max_dx_km: float
    dx_ratio: float
    is_variable_resolution: bool
    sphere_radius_m: float
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "topology": self.topology,
            "apply_lbcs": bool(self.apply_lbcs),
            "on_a_sphere": bool(self.on_a_sphere),
            "has_bdy_mask": bool(self.has_bdy_mask),
            "n_bdy_cells": int(self.n_bdy_cells),
            "n_cells": int(self.n_cells),
            "min_dx_km": round(float(self.min_dx_km), 4),
            "max_dx_km": round(float(self.max_dx_km), 4),
            "dx_ratio": round(float(self.dx_ratio), 4),
            "is_variable_resolution": bool(self.is_variable_resolution),
            "sphere_radius_m": round(float(self.sphere_radius_m), 2),
            "reason": self.reason,
        }


def _parse_on_a_sphere(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val) != 0
    s = str(val).strip().upper()
    return s in ("YES", "TRUE", "1", "Y")


def _extract_mesh_arrays(grid_nc_or_geom: Any) -> Dict[str, Any]:
    """Extract standard mesh metadata/arrays from a NetCDF path, Dataset, geom object, or dict."""
    if isinstance(grid_nc_or_geom, (str, Path)):
        p = Path(grid_nc_or_geom)
        with nc.Dataset(str(p), "r") as ds:
            return _extract_mesh_arrays(ds)

    if isinstance(grid_nc_or_geom, nc.Dataset):
        ds = grid_nc_or_geom
        n_cells = int(len(ds.dimensions["nCells"])) if "nCells" in ds.dimensions else 0
        on_sphere = _parse_on_a_sphere(getattr(ds, "on_a_sphere", "YES"))
        sr = float(getattr(ds, "sphere_radius", EARTH_RADIUS_M))
        bdy = np.asarray(ds.variables["bdyMaskCell"][:], dtype=np.int32) if "bdyMaskCell" in ds.variables else None
        area = np.asarray(ds.variables["areaCell"][:], dtype=np.float64) if "areaCell" in ds.variables else None
        dc_edge = np.asarray(ds.variables["dcEdge"][:], dtype=np.float64) if "dcEdge" in ds.variables else None
        eoc = np.asarray(ds.variables["edgesOnCell"][:], dtype=np.int32) if "edgesOnCell" in ds.variables else None
        neoc = np.asarray(ds.variables["nEdgesOnCell"][:], dtype=np.int32) if "nEdgesOnCell" in ds.variables else None
        lat = np.asarray(ds.variables["latCell"][:], dtype=np.float64) if "latCell" in ds.variables else None
        lon = np.asarray(ds.variables["lonCell"][:], dtype=np.float64) if "lonCell" in ds.variables else None
        if lat is not None and lon is not None:
            lat_deg = np.degrees(lat) if float(np.max(np.abs(lat))) <= 3.2 else lat
            lon_deg = np.degrees(lon) if float(np.max(np.abs(lon))) <= 6.5 else lon
        else:
            lat_deg = lon_deg = None
        return {
            "n_cells": n_cells,
            "on_a_sphere": on_sphere,
            "sphere_radius_m": sr,
            "bdy_mask_cell": bdy,
            "bdy_weight": None,
            "area_cell": area,
            "dc_edge": dc_edge,
            "edges_on_cell": eoc,
            "n_edges_on_cell": neoc,
            "lat_deg": lat_deg,
            "lon_deg": lon_deg,
        }

    if isinstance(grid_nc_or_geom, Mapping):
        d = grid_nc_or_geom
        lat = d.get("lat_deg", d.get("latCell"))
        lon = d.get("lon_deg", d.get("lonCell"))
        bdy = d.get("bdyMaskCell", d.get("bdy_mask_cell"))
        bdy_w = d.get("bdyWeight", d.get("bdy_weight"))
        area = d.get("areaCell", d.get("area_cell"))
        dc_edge = d.get("dcEdge", d.get("dc_edge"))
        n_cells = int(d.get("nCells", d.get("n_cells", len(lat) if lat is not None else (len(area) if area is not None else 0))))
        return {
            "n_cells": n_cells,
            "on_a_sphere": _parse_on_a_sphere(d.get("on_a_sphere", "YES")),
            "sphere_radius_m": float(d.get("sphere_radius", d.get("sphere_radius_m", EARTH_RADIUS_M))),
            "bdy_mask_cell": _to_numpy(bdy).astype(np.int32) if bdy is not None else None,
            "bdy_weight": _to_numpy(bdy_w).astype(np.float32) if bdy_w is not None else None,
            "area_cell": _to_numpy(area).astype(np.float64) if area is not None else None,
            "dc_edge": _to_numpy(dc_edge).astype(np.float64) if dc_edge is not None else None,
            "edges_on_cell": _to_numpy(d.get("edgesOnCell")).astype(np.int32) if d.get("edgesOnCell") is not None else None,
            "n_edges_on_cell": _to_numpy(d.get("nEdgesOnCell")).astype(np.int32) if d.get("nEdgesOnCell") is not None else None,
            "lat_deg": _to_numpy(lat).astype(np.float64) if lat is not None else None,
            "lon_deg": _to_numpy(lon).astype(np.float64) if lon is not None else None,
        }

    # Duck-typed geometry object (e.g., MpasGpuGeometry or test SimpleNamespace)
    g = grid_nc_or_geom
    lat = getattr(g, "lat_deg", None)
    lon = getattr(g, "lon_deg", None)
    bdy = getattr(g, "bdyMaskCell", getattr(g, "bdy_mask_cell", None))
    bdy_w = getattr(g, "bdyWeight", getattr(g, "bdy_weight", None))
    area = getattr(g, "areaCell", getattr(g, "area_cell", None))
    dc_edge = getattr(g, "dcEdge", getattr(g, "dc_edge", None))
    n_cells = int(getattr(g, "nCells", getattr(g, "n_cells", len(lat) if lat is not None else 0)))
    return {
        "n_cells": n_cells,
        "on_a_sphere": _parse_on_a_sphere(getattr(g, "on_a_sphere", "YES")),
        "sphere_radius_m": float(getattr(g, "sphere_radius", getattr(g, "sphere_radius_m", EARTH_RADIUS_M))),
        "bdy_mask_cell": _to_numpy(bdy).astype(np.int32) if bdy is not None else None,
        "bdy_weight": _to_numpy(bdy_w).astype(np.float32) if bdy_w is not None else None,
        "area_cell": _to_numpy(area).astype(np.float64) if area is not None else None,
        "dc_edge": _to_numpy(dc_edge).astype(np.float64) if dc_edge is not None else None,
        "edges_on_cell": _to_numpy(getattr(g, "edgesOnCell", None)).astype(np.int32) if getattr(g, "edgesOnCell", None) is not None else None,
        "n_edges_on_cell": _to_numpy(getattr(g, "nEdgesOnCell", None)).astype(np.int32) if getattr(g, "nEdgesOnCell", None) is not None else None,
        "lat_deg": _to_numpy(lat).astype(np.float64) if lat is not None else None,
        "lon_deg": _to_numpy(lon).astype(np.float64) if lon is not None else None,
    }


def compute_cell_dx_km(grid_nc_or_geom: Any) -> np.ndarray:
    """Compute per-cell effective horizontal resolution dx_cell_km = sqrt(areaCell) / 1000.

    Handles both Earth-scaled MPAS grids (sphere_radius ~ 6.37e6 m) and unit-sphere
    MPAS grids (sphere_radius ~ 1.0 m). Falls back to per-cell dcEdge mean or 3D
    spherical nearest-neighbor distance if areaCell is absent.
    """
    info = _extract_mesh_arrays(grid_nc_or_geom)
    sr = float(info["sphere_radius_m"])
    # Unit-sphere MPAS grids have sphere_radius == 1.0; scale lengths to Earth meters
    length_scale = (EARTH_RADIUS_M / sr) if (0.0 < sr < 1000.0) else 1.0

    area = info["area_cell"]
    if area is not None and area.size > 0:
        # Auto-detect unit-sphere areaCell (values << 10.0) even when sphere_radius attr is omitted
        if length_scale == 1.0 and float(np.nanmax(area)) < 10.0 and bool(info["on_a_sphere"]):
            length_scale = EARTH_RADIUS_M
        area_m2 = np.maximum(1.0, area * (length_scale ** 2))
        return (np.sqrt(area_m2) / 1000.0).astype(np.float32)

    dc_edge = info["dc_edge"]
    eoc = info["edges_on_cell"]
    neoc = info["n_edges_on_cell"]
    if dc_edge is not None and eoc is not None and neoc is not None and info["n_cells"] > 0:
        nC = int(info["n_cells"])
        eoc0 = eoc - 1 if int(np.max(eoc)) >= dc_edge.size else eoc
        max_e = eoc0.shape[1]
        valid = (np.arange(max_e)[None, :] < neoc[:, None]) & (eoc0 >= 0) & (eoc0 < dc_edge.size)
        e_safe = np.where(valid, eoc0, 0)
        vals = np.where(valid, dc_edge[e_safe] * length_scale, 0.0)
        cnt = np.maximum(1.0, np.sum(valid, axis=1))
        return (np.sum(vals, axis=1) / cnt / 1000.0).astype(np.float32)

    lat_deg = info["lat_deg"]
    lon_deg = info["lon_deg"]
    if lat_deg is not None and lon_deg is not None and lat_deg.size >= 2:
        xyz = latlon_to_unit_xyz(lat_deg, lon_deg)
        tree = cKDTree(xyz)
        dists, _ = tree.query(xyz, k=2)
        nn_km = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(0.5 * dists[:, 1], 0.0, 1.0))
        return np.maximum(0.5, nn_km).astype(np.float32)

    nC = max(1, int(info["n_cells"]))
    return np.full((nC,), 3.0, dtype=np.float32)


def detect_mesh_topology(
    grid_nc_or_geom: Any,
    *,
    requested_mode: str = "auto",
    vr_ratio_threshold: float = 1.25,
) -> MeshTopologyInfo:
    """Auto-detect `global_vr` vs `regional` mesh topology from MPAS grid/init/geom.

    Rules for `requested_mode == "auto"`:
      - `global_vr` (`apply_lbcs=False`) iff `on_a_sphere == YES` AND (`bdyMaskCell` absent
        or all zeros — zero lateral boundary cells).
      - `regional` (`apply_lbcs=True`) otherwise (any `bdyMaskCell > 0` or planar non-sphere mesh).
    Also reports `min_dx_km`, `max_dx_km`, `dx_ratio = max_dx / min_dx`, and
    `is_variable_resolution = (dx_ratio >= vr_ratio_threshold)`.
    """
    mode = str(requested_mode).strip().lower()
    if mode not in VALID_MESH_TOPOLOGIES:
        raise ValueError(
            f"Invalid mesh_topology {requested_mode!r}; expected one of {VALID_MESH_TOPOLOGIES}"
        )

    info = _extract_mesh_arrays(grid_nc_or_geom)
    on_sphere = bool(info["on_a_sphere"])
    n_cells = int(info["n_cells"])
    bdy = info["bdy_mask_cell"]
    bdy_w = info["bdy_weight"]

    if bdy is not None:
        has_bdy = True
        n_bdy = int(np.sum(bdy > 0))
    elif bdy_w is not None:
        # Infer from smooth interior weight (1.0 everywhere => no boundary rim)
        n_bdy = int(np.sum(bdy_w < 0.999))
        has_bdy = n_bdy > 0
    else:
        has_bdy = False
        n_bdy = 0

    dx_km = compute_cell_dx_km(info)
    min_dx = float(np.min(dx_km)) if dx_km.size > 0 else 3.0
    max_dx = float(np.max(dx_km)) if dx_km.size > 0 else 3.0
    dx_ratio = max_dx / max(1e-6, min_dx)
    is_vr = bool(dx_ratio >= float(vr_ratio_threshold))

    if mode == "global_vr":
        resolved = "global_vr"
        apply_lbcs = False
        reason = f"explicit global_vr (n_bdy_cells={n_bdy}, on_a_sphere={on_sphere}, dx_ratio={dx_ratio:.2f})"
    elif mode == "regional":
        resolved = "regional"
        apply_lbcs = True
        reason = f"explicit regional (n_bdy_cells={n_bdy}, on_a_sphere={on_sphere}, dx_ratio={dx_ratio:.2f})"
    else:
        if on_sphere and n_bdy == 0:
            resolved = "global_vr"
            apply_lbcs = False
            reason = (
                f"auto global_vr: on_a_sphere=YES, bdyMaskCell {'all-zero' if has_bdy else 'absent'}, "
                f"dx={min_dx:.2f}-{max_dx:.2f} km (ratio={dx_ratio:.2f})"
            )
        else:
            resolved = "regional"
            apply_lbcs = True
            reason = (
                f"auto regional: on_a_sphere={'YES' if on_sphere else 'NO'}, "
                f"n_bdy_cells={n_bdy}, dx={min_dx:.2f}-{max_dx:.2f} km (ratio={dx_ratio:.2f})"
            )

    return MeshTopologyInfo(
        topology=resolved,
        apply_lbcs=apply_lbcs,
        on_a_sphere=on_sphere,
        has_bdy_mask=has_bdy,
        n_bdy_cells=n_bdy,
        n_cells=n_cells,
        min_dx_km=min_dx,
        max_dx_km=max_dx,
        dx_ratio=dx_ratio,
        is_variable_resolution=is_vr,
        sphere_radius_m=float(info["sphere_radius_m"]),
        reason=reason,
    )


def build_interior_mask(
    n_cells: int,
    topology: str,
    bdy_mask_cell: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return float32 interior mask (n_cells,).

    When topology == 'global_vr': exact ones(n_cells) (ZERO relaxation rim!).
    When topology == 'regional': (bdyMaskCell == 0) if present, else ones(n_cells).
    """
    nC = int(n_cells)
    if str(topology).strip().lower() == "global_vr" or bdy_mask_cell is None:
        return np.ones((nC,), dtype=np.float32)
    return (np.asarray(bdy_mask_cell).ravel()[:nC] == 0).astype(np.float32)


def compute_storm_scale_taper(
    dx_cell_km: np.ndarray,
    *,
    dx_cutoff_km: float = 6.5,
    width_km: float = 1.2,
) -> np.ndarray:
    """Smooth resolution-aware storm-scale weight w_storm(dx) in (0, 1):

        w_storm(dx) = sigmoid((dx_cutoff_km - dx_cell_km) / width_km)

    Defaults (dx_cutoff=6.5 km, width=1.2 km):
      - dx =  3.0 km -> w ~ 0.949 (full storm-scale 3 km B_dyn + radar Z/Vr)
      - dx =  6.5 km -> w = 0.500 (smooth transition midpoint)
      - dx = 15.0 km -> w ~ 0.0008 (suppressed in coarse shell)
      - dx = 30.0 km -> w ~ 3.1e-9 (~0.0 in global coarse domain)
    """
    dx = np.asarray(dx_cell_km, dtype=np.float64)
    w = max(1e-4, float(width_km))
    arg = np.clip((float(dx_cutoff_km) - dx) / w, -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-arg))).astype(np.float32)


def apply_radar_taper_weights(
    weights: Any,
    cell_idx: Any,
    storm_taper_nC: np.ndarray,
) -> Any:
    """Multiply per-observation radar Z/Vr weights by resolution-aware w_storm[cell_idx]."""
    w_np = _to_numpy(weights).astype(np.float32)
    c_np = _to_numpy(cell_idx).astype(np.int32)
    t_np = np.asarray(storm_taper_nC, dtype=np.float32)
    scaled = (w_np * t_np[c_np]).astype(np.float32)
    return _as_backend(scaled, use_cupy=_is_cupy_array(weights), dtype=np.float32)


# -----------------------------------------------------------------------------
# 4. Spherical Correlated Noise & Low-Pass Filtering (Zero Dateline/Pole Seam!)
# -----------------------------------------------------------------------------

def spherical_smooth_2d_cell_noise(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    rng: np.random.Generator,
    *,
    corr_km: float = 30.0,
    n_features: int = 256,
    radius_km: float = EARTH_RADIUS_KM,
) -> np.ndarray:
    """Generate a unit-RMS, C^inf isotropic spherical Gaussian random field on S^2.

    Uses Bochner's theorem for the strictly positive-definite 3D chord-distance Gaussian
    kernel k(x, y) = exp(-R^2 ||x - y||^2 / (2 L^2)) on S^2 subset R^3:
      omega_m ~ N(0, (R / L)^2 I_3),  b_m ~ U[0, 2*pi)
      f(x) = sqrt(2 / M) * sum_m cos(omega_m . x + b_m)

    Guarantees:
      - Exact continuity across +/-180 deg dateline (depends ONLY on 3D unit vector xyz)
      - Exact isotropy at North/South poles (zero cos(lat) distortion or singularity)
      - O(nCells * n_features) time and low memory for arbitrary corr_km (3 km to 1000 km)
      - Exact determinism from rng (preserves bitwise antithetic zero-mean!)
    """
    xyz = latlon_to_unit_xyz(lat_deg, lon_deg).reshape(-1, 3)  # (nC, 3)
    nC = xyz.shape[0]
    if nC == 0:
        return np.empty((0,), dtype=np.float32)

    m_feat = max(32, int(n_features))
    inv_len_rad = float(radius_km) / max(1.0, float(corr_km))
    # Wavevectors in R^3 scaled by R_E / L_corr
    omega = rng.standard_normal((m_feat, 3)) * inv_len_rad
    phases = rng.uniform(0.0, 2.0 * math.pi, size=(m_feat,))

    # Chunked evaluation keeps peak memory tiny even for 1M+ global VR cells
    vals = np.empty((nC,), dtype=np.float64)
    chunk = 65536
    scale = math.sqrt(2.0 / float(m_feat))
    for i0 in range(0, nC, chunk):
        i1 = min(nC, i0 + chunk)
        proj = xyz[i0:i1] @ omega.T + phases[None, :]
        vals[i0:i1] = scale * np.sum(np.cos(proj), axis=1)

    vals = vals - float(np.mean(vals))
    std = float(np.std(vals))
    if std > 1e-8:
        vals = vals / std
    return vals.astype(np.float32)


def _local_fibonacci_cap_nodes(
    center_xyz: np.ndarray,
    theta_outer: float,
    n_points: int,
) -> np.ndarray:
    """Generate n_points quasi-uniform equal-area Fibonacci nodes inside a spherical cap
    of angular radius theta_outer around unit vector center_xyz (100% dateline & pole safe)."""
    m = max(4, int(n_points))
    c_hat = np.asarray(center_xyz, dtype=np.float64)
    c_hat = c_hat / max(1e-15, float(np.linalg.norm(c_hat)))
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(c_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = np.cross(ref, c_hat)
    e1 /= max(1e-15, float(np.linalg.norm(e1)))
    e2 = np.cross(c_hat, e1)

    t_out = float(np.clip(theta_outer, 1e-4, math.pi))
    idx = np.arange(m, dtype=np.float64) + 0.5
    cos_t = 1.0 - (1.0 - math.cos(t_out)) * idx / float(m)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    phi = golden_angle * np.arange(m, dtype=np.float64)

    pts = (
        (sin_t * np.cos(phi))[:, None] * e1[None, :]
        + (sin_t * np.sin(phi))[:, None] * e2[None, :]
        + cos_t[:, None] * c_hat[None, :]
    )
    norms = np.maximum(1e-15, np.linalg.norm(pts, axis=1, keepdims=True))
    return np.ascontiguousarray(pts / norms, dtype=np.float64)


def _cluster_fine_cap_cells_3d(
    xyz_cap: np.ndarray,
    *,
    bin_km: float = 50.0,
    link_km: float = 160.0,
    radius_km: float = EARTH_RADIUS_KM,
    min_cluster_cells: int = 8,
) -> list[np.ndarray]:
    """Partition fine-cap 3D unit vectors on S^2 into connected spatial clusters (K >= 1).

    Uses 3D cubic-lattice supercell hashing + cKDTree connected components directly on S^2,
    so it is O(N log B), 100% dateline- and pole-safe, and works even for antipodal caps.
    Returns a deterministic list of index arrays into `xyz_cap` (sorted largest-first).
    """
    n_pts = int(xyz_cap.shape[0])
    if n_pts == 0:
        return []
    if n_pts < max(2, int(min_cluster_cells)):
        return [np.arange(n_pts, dtype=np.int32)]

    b_km = max(10.0, float(bin_km))
    l_km = max(2.2 * b_km, float(link_km))
    bin_chord = 2.0 * math.sin(min(math.pi * 0.5, 0.5 * b_km / float(radius_km)))
    link_chord = 2.0 * math.sin(min(math.pi * 0.5, 0.5 * l_km / float(radius_km)))

    # 3D integer supercell hashing (offset +1.05 keeps all coordinates strictly positive)
    ijk = np.floor((xyz_cap + 1.05) / max(1e-6, bin_chord)).astype(np.int64)
    keys = (ijk[:, 0] << 40) | (ijk[:, 1] << 20) | ijk[:, 2]
    _, inv = np.unique(keys, return_inverse=True)
    n_bins = int(inv.max()) + 1
    if n_bins <= 1:
        return [np.arange(n_pts, dtype=np.int32)]

    # Representative unit vector for each occupied supercell
    cnt = np.bincount(inv, minlength=n_bins).astype(np.float64)
    bx = np.bincount(inv, weights=xyz_cap[:, 0], minlength=n_bins) / np.maximum(1.0, cnt)
    by = np.bincount(inv, weights=xyz_cap[:, 1], minlength=n_bins) / np.maximum(1.0, cnt)
    bz = np.bincount(inv, weights=xyz_cap[:, 2], minlength=n_bins) / np.maximum(1.0, cnt)
    bin_xyz = np.stack([bx, by, bz], axis=-1)
    bin_xyz /= np.maximum(1e-15, np.linalg.norm(bin_xyz, axis=1, keepdims=True))

    bin_tree = cKDTree(bin_xyz)
    adj = bin_tree.sparse_distance_matrix(bin_tree, max_distance=link_chord, output_type="coo_matrix")
    n_comp, comp_labels = connected_components(adj, directed=False)
    if n_comp <= 1:
        return [np.arange(n_pts, dtype=np.int32)]

    cell_comp = comp_labels[inv]
    raw_clusters = [np.flatnonzero(cell_comp == c).astype(np.int32) for c in range(n_comp)]
    keep_min = max(4, int(min_cluster_cells))
    major = [idx for idx in raw_clusters if idx.size >= keep_min]
    minor = [idx for idx in raw_clusters if idx.size < keep_min]
    if not major:
        return [np.arange(n_pts, dtype=np.int32)]

    # Merge any tiny isolated specks into the nearest major cluster on S^2
    if minor:
        maj_ctrs = []
        for idx in major:
            c_v = np.mean(xyz_cap[idx], axis=0)
            c_n = float(np.linalg.norm(c_v))
            maj_ctrs.append(c_v / max(1e-15, c_n))
        maj_tree = cKDTree(np.asarray(maj_ctrs, dtype=np.float64))
        for m_idx in minor:
            m_v = np.mean(xyz_cap[m_idx], axis=0)
            m_v /= max(1e-15, float(np.linalg.norm(m_v)))
            _, nearest_k = maj_tree.query(m_v, k=1)
            major[int(nearest_k)] = np.concatenate([major[int(nearest_k)], m_idx])

    # Sort deterministically: largest cluster first, tie-break by centroid (z, x, y)
    def _sort_key(idx: np.ndarray) -> Tuple[int, float, float, float]:
        c_v = np.mean(xyz_cap[idx], axis=0)
        return (-int(idx.size), -round(float(c_v[2]), 6), -round(float(c_v[0]), 6), -round(float(c_v[1]), 6))

    major.sort(key=_sort_key)
    return major


def _allocate_cluster_budgets(weights: Sequence[float], total_budget: int, min_per_cluster: int = 8) -> list[int]:
    """Deterministic proportional integer allocation summing exactly to total_budget."""
    k = len(weights)
    if k <= 0:
        return []
    if k == 1:
        return [int(total_budget)]
    budget = max(k, int(total_budget))
    floor_each = min(int(min_per_cluster), budget // k)
    rem = budget - floor_each * k
    w_arr = np.maximum(1e-9, np.asarray(weights, dtype=np.float64))
    exact = (w_arr / float(np.sum(w_arr))) * float(rem)
    base = np.floor(exact).astype(np.int64)
    leftover = int(rem - int(np.sum(base)))
    if leftover > 0:
        order = np.argsort(-(exact - base))
        for j in order[:leftover]:
            base[int(j)] += 1
    return [int(floor_each + b) for b in base]


def _build_adaptive_vr_fibonacci_nodes(
    xyz_cells: np.ndarray,
    cell_dx_km: np.ndarray,
    *,
    dx_km: float,
    corr_km: float,
    max_nodes: int = 1600,
    radius_km: float = EARTH_RADIUS_KM,
    cap_dx_thresh_km: float = 20.0,
    cap_node_fraction: float = 0.75,
) -> Optional[Tuple[np.ndarray, float, float, int, int]]:
    """Build resolution-adaptive spherical Fibonacci nodes for Global VR meshes with K >= 1 caps.

    When max(cell_dx_km) / min(cell_dx_km) > 2.0, automatically detects all K >= 1 connected
    fine/transition cap clusters on S^2 (e.g. a single regional cap OR multiple disconnected
    3 km caps such as Seattle + Southern Arizona), allocates ~cap_node_fraction (~75%,
    e.g. ~1,200 of 1,600 nodes) proportionally by effective surface area across every cap,
    and distributes the remaining ~25% (~400 nodes) quasi-uniformly across the global coarse shell.
    Returns (nodes_xyz, cap_eff_dx_km, shell_eff_dx_km, n_cap_nodes, n_shell_nodes) or None
    if the mesh is not variable-resolution.
    """
    dx_arr = np.asarray(cell_dx_km, dtype=np.float64).ravel()
    if dx_arr.size != xyz_cells.shape[0] or dx_arr.size < 16:
        return None
    min_dx = float(np.nanmin(dx_arr))
    max_dx = float(np.nanmax(dx_arr))
    if not (math.isfinite(min_dx) and math.isfinite(max_dx) and min_dx > 0.0):
        return None
    if (max_dx / max(1e-6, min_dx)) <= 2.0:
        return None

    # Identify fine/transition cap cells (with safe fallback if min_dx > cap_dx_thresh_km)
    cap_mask = dx_arr <= float(cap_dx_thresh_km)
    if int(np.sum(cap_mask)) < 16 and float(cap_dx_thresh_km) < 20.0:
        cap_mask = dx_arr <= 20.0
    if int(np.sum(cap_mask)) < 16:
        cap_mask = dx_arr <= max(float(cap_dx_thresh_km), 2.5 * min_dx)
    n_cap_cells = int(np.sum(cap_mask))
    if n_cap_cells < 8 or n_cap_cells >= int(0.95 * dx_arr.size):
        return None

    xyz_cap = np.asarray(xyz_cells[cap_mask], dtype=np.float64)
    clusters = _cluster_fine_cap_cells_3d(
        xyz_cap,
        bin_km=max(40.0, 2.5 * float(cap_dx_thresh_km)),
        link_km=max(160.0, 8.0 * float(cap_dx_thresh_km)),
        radius_km=float(radius_km),
        min_cluster_cells=8,
    )
    if not clusters:
        return None

    n_total_budget = max(32, int(max_nodes))
    frac_cap = float(np.clip(cap_node_fraction, 0.50, 0.90))
    n_cap_budget = max(16, int(round(n_total_budget * frac_cap)))
    sphere_area_km2 = 4.0 * math.pi * (float(radius_km) ** 2)

    # First pass: inspect geometry & effective surface area of each connected fine cap cluster
    cluster_meta: list[Dict[str, Any]] = []
    for cl_idx in clusters:
        xyz_k = xyz_cap[cl_idx]
        c_vec = np.mean(xyz_k, axis=0)
        c_norm = float(np.linalg.norm(c_vec))
        if c_norm < 1e-4:
            continue
        c_hat = c_vec / c_norm
        dots_c = np.clip(xyz_k @ c_hat, -1.0, 1.0)
        theta_max = float(np.max(np.arccos(dots_c)))
        if theta_max > 0.75 * math.pi:
            continue

        tree_k = cKDTree(xyz_k)
        sample_step = max(1, xyz_k.shape[0] // 1024)
        xyz_samp = xyz_k[::sample_step]
        if xyz_samp.shape[0] >= 2:
            d_nn, _ = tree_k.query(xyz_samp, k=2)
            nn_km = 2.0 * float(radius_km) * math.asin(min(1.0, 0.5 * float(np.percentile(d_nn[:, 1], 95.0))))
        else:
            nn_km = min_dx

        area_bound_km2 = max(1.0, 2.0 * math.pi * (float(radius_km) ** 2) * (1.0 - math.cos(max(theta_max, 1e-4))))
        # Preliminary probe for surface area weighting across K caps
        prelim_budget = max(16, n_cap_budget // max(1, len(clusters)))
        dx_prelim = math.sqrt(area_bound_km2 / float(prelim_budget))
        keep_prelim_km = max(1.5 * nn_km, 0.80 * dx_prelim, 12.0)
        keep_prelim_chord = 2.0 * math.sin(min(math.pi * 0.5, 0.5 * keep_prelim_km / float(radius_km)))
        pad_rad = min(0.15, 0.5 * keep_prelim_km / float(radius_km))
        theta_outer = min(0.85 * math.pi, theta_max + pad_rad)
        area_outer_km2 = max(1.0, 2.0 * math.pi * (float(radius_km) ** 2) * (1.0 - math.cos(theta_outer)))
        probe_n = 2048 if len(clusters) == 1 else 1024
        probe_pts = _local_fibonacci_cap_nodes(c_hat, theta_outer, probe_n)
        d_probe, _ = tree_k.query(probe_pts, k=1)
        fill_frac = max(0.08, float(np.mean(d_probe <= keep_prelim_chord)))
        area_eff_km2 = max(1.0, area_outer_km2 * fill_frac)

        cluster_meta.append({
            "xyz": xyz_k,
            "tree": tree_k,
            "c_hat": c_hat,
            "theta_max": theta_max,
            "nn_km": nn_km,
            "area_bound_km2": area_bound_km2,
            "area_eff_km2": area_eff_km2,
        })

    if not cluster_meta:
        return None

    # Allocate n_cap_budget proportionally across all K caps by effective surface area
    n_k = len(cluster_meta)
    min_per_cap = max(8, min(32, n_cap_budget // max(1, 4 * n_k)))
    budgets = _allocate_cluster_budgets(
        [m["area_eff_km2"] for m in cluster_meta],
        n_cap_budget,
        min_per_cluster=min_per_cap,
    )

    # Second pass: generate dense quasi-uniform Fibonacci nodes inside EACH cap cluster
    cap_node_blocks: list[np.ndarray] = []
    total_area_cap_eff = 0.0
    keep_chords: list[float] = []

    for meta, k_budget in zip(cluster_meta, budgets):
        tree_k = meta["tree"]
        c_hat = meta["c_hat"]
        theta_max = float(meta["theta_max"])
        nn_km = float(meta["nn_km"])
        area_bound_km2 = float(meta["area_bound_km2"])

        dx_bound_est = math.sqrt(area_bound_km2 / float(max(4, k_budget)))
        keep_km = max(1.5 * nn_km, 0.80 * dx_bound_est, 12.0)
        keep_chord = 2.0 * math.sin(min(math.pi * 0.5, 0.5 * keep_km / float(radius_km)))
        keep_chords.append(keep_chord)

        pad_rad = min(0.15, 0.5 * keep_km / float(radius_km))
        theta_outer = min(0.85 * math.pi, theta_max + pad_rad)
        area_outer_km2 = max(1.0, 2.0 * math.pi * (float(radius_km) ** 2) * (1.0 - math.cos(theta_outer)))

        probe_pts = _local_fibonacci_cap_nodes(c_hat, theta_outer, 2048 if n_k == 1 else 1024)
        d_probe, _ = tree_k.query(probe_pts, k=1)
        fill_frac = max(0.08, float(np.mean(d_probe <= keep_chord)))

        m_gen = min(200_000, max(k_budget, int(round(k_budget / fill_frac * 1.12))))
        cand_cap = _local_fibonacci_cap_nodes(c_hat, theta_outer, m_gen)
        d_cap, _ = tree_k.query(cand_cap, k=1)
        nodes_k = cand_cap[d_cap <= keep_chord]
        if nodes_k.shape[0] < max(8, int(0.5 * k_budget)):
            nodes_k = cand_cap[d_cap <= (2.0 * keep_chord)]
        if nodes_k.shape[0] < 8:
            nodes_k = _local_fibonacci_cap_nodes(c_hat, theta_outer, max(8, k_budget))
        if nodes_k.shape[0] > k_budget:
            sel = np.linspace(0, nodes_k.shape[0] - 1, k_budget, dtype=np.int32)
            nodes_k = nodes_k[sel]

        cap_node_blocks.append(nodes_k)
        total_area_cap_eff += max(1.0, area_outer_km2 * fill_frac)

    cap_nodes = np.ascontiguousarray(np.vstack(cap_node_blocks), dtype=np.float64)
    n_cap_nodes = int(cap_nodes.shape[0])
    area_cap_eff = max(1.0, total_area_cap_eff)
    cap_eff_dx_km = math.sqrt(area_cap_eff / float(max(1, n_cap_nodes)))

    # Generate quasi-uniform global Fibonacci nodes outside ALL fine caps
    cap_tree = cKDTree(xyz_cap)
    keep_chord_shell = float(max(keep_chords))
    rem_budget = max(16, n_total_budget - n_cap_nodes)
    shell_frac = max(0.25, 1.0 - min(0.75, area_cap_eff / sphere_area_km2))
    n_shell_gen = max(rem_budget + 8, int(round(rem_budget / shell_frac * 1.08)))
    shell_all, _, _ = fibonacci_sphere_nodes(n_shell_gen)
    d_sh, _ = cap_tree.query(shell_all, k=1)
    shell_nodes = shell_all[d_sh > keep_chord_shell]
    if shell_nodes.shape[0] < 8:
        shell_nodes = shell_all
    if shell_nodes.shape[0] > rem_budget:
        sel_s = np.linspace(0, shell_nodes.shape[0] - 1, rem_budget, dtype=np.int32)
        shell_nodes = shell_nodes[sel_s]
    n_shell_nodes = int(shell_nodes.shape[0])
    shell_eff_dx_km = math.sqrt(sphere_area_km2 / float(max(16, n_shell_gen)))

    nodes_xyz = np.ascontiguousarray(np.vstack([cap_nodes, shell_nodes]), dtype=np.float64)
    return nodes_xyz, float(cap_eff_dx_km), float(shell_eff_dx_km), n_cap_nodes, n_shell_nodes


def _build_focus_box_fibonacci_nodes(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    focus_bounds_snwe: Sequence[float],
    *,
    max_nodes: int = 1600,
    focus_node_fraction: float = 0.75,
    pad_deg: float = 1.5,
    radius_km: float = EARTH_RADIUS_KM,
) -> Optional[Tuple[np.ndarray, float, float, int, int]]:
    """Build focus-region-dense + global-shell spherical Fibonacci nodes on a uniform global mesh.

    For a uniform global mesh (e.g. x1.2621442 15 km globe) assimilating regional/CONUS obs,
    places ~focus_node_fraction (75-80%) of nodes quasi-uniformly inside focus_bounds_snwe
    (S, N, W, E) and the remainder quasi-uniformly across the rest of the globe.
    Returns (nodes_xyz, focus_eff_dx_km, shell_eff_dx_km, n_focus_nodes, n_shell_nodes).
    """
    if focus_bounds_snwe is None or len(focus_bounds_snwe) != 4:
        return None
    s_lat, n_lat, w_lon, e_lon = [float(x) for x in focus_bounds_snwe]
    s_p = max(-89.5, s_lat - float(pad_deg))
    n_p = min(89.5, n_lat + float(pad_deg))
    w_p = w_lon - float(pad_deg)
    e_p = e_lon + float(pad_deg)
    if n_p <= s_p or e_p <= w_p:
        return None

    sphere_area_km2 = 4.0 * math.pi * (float(radius_km) ** 2)
    # Exact spherical lat/lon box area
    sin_s, sin_n = math.sin(math.radians(s_p)), math.sin(math.radians(n_p))
    dlon_rad = math.radians(min(360.0, e_p - w_p))
    area_box_km2 = max(1.0, (float(radius_km) ** 2) * dlon_rad * max(1e-4, sin_n - sin_s))
    box_frac = float(np.clip(area_box_km2 / sphere_area_km2, 0.005, 0.90))

    n_total_budget = max(32, int(max_nodes))
    frac_f = float(np.clip(focus_node_fraction, 0.50, 0.88))
    n_focus_budget = max(16, int(round(n_total_budget * frac_f)))
    n_shell_budget = max(16, n_total_budget - n_focus_budget)

    # Generate dense local cap centered on focus box and filter to [s_p..n_p] x [w_p..e_p]
    c_lat = 0.5 * (s_p + n_p)
    c_lon = 0.5 * (w_p + e_p)
    c_hat = latlon_to_unit_xyz(np.array([c_lat]), np.array([c_lon]))[0]
    corners = latlon_to_unit_xyz(
        np.array([s_p, s_p, n_p, n_p]),
        np.array([w_p, e_p, w_p, e_p]),
    )
    theta_max = float(np.max(np.arccos(np.clip(corners @ c_hat, -1.0, 1.0))))
    theta_outer = min(0.85 * math.pi, theta_max + 0.03)
    area_cap_km2 = max(1.0, 2.0 * math.pi * (float(radius_km) ** 2) * (1.0 - math.cos(theta_outer)))
    fill_est = max(0.15, min(1.0, area_box_km2 / area_cap_km2))
    m_gen = min(200_000, max(n_focus_budget, int(round(n_focus_budget / fill_est * 1.15))))
    cand = _local_fibonacci_cap_nodes(c_hat, theta_outer, m_gen)
    cla, clo = unit_xyz_to_latlon(cand)
    in_box = (cla >= s_p) & (cla <= n_p) & (clo >= w_p) & (clo <= e_p)
    focus_nodes = cand[in_box]
    if focus_nodes.shape[0] < 16:
        return None
    if focus_nodes.shape[0] > n_focus_budget:
        sel = np.linspace(0, focus_nodes.shape[0] - 1, n_focus_budget, dtype=np.int32)
        focus_nodes = focus_nodes[sel]
    n_focus_nodes = int(focus_nodes.shape[0])
    focus_eff_dx_km = math.sqrt(area_box_km2 / float(max(1, n_focus_nodes)))

    # Global shell nodes outside focus box
    shell_frac = max(0.15, 1.0 - box_frac)
    n_shell_gen = max(n_shell_budget + 8, int(round(n_shell_budget / shell_frac * 1.10)))
    sh_all, sh_la, sh_lo = fibonacci_sphere_nodes(n_shell_gen)
    out_box = ~((sh_la >= s_p) & (sh_la <= n_p) & (sh_lo >= w_p) & (sh_lo <= e_p))
    shell_nodes = sh_all[out_box]
    if shell_nodes.shape[0] < 8:
        shell_nodes = sh_all
    if shell_nodes.shape[0] > n_shell_budget:
        sel_s = np.linspace(0, shell_nodes.shape[0] - 1, n_shell_budget, dtype=np.int32)
        shell_nodes = shell_nodes[sel_s]
    n_shell_nodes = int(shell_nodes.shape[0])
    shell_eff_dx_km = math.sqrt(sphere_area_km2 / float(max(16, n_shell_gen)))

    nodes_xyz = np.ascontiguousarray(np.vstack([focus_nodes, shell_nodes]), dtype=np.float64)
    return nodes_xyz, float(focus_eff_dx_km), float(shell_eff_dx_km), n_focus_nodes, n_shell_nodes


def _build_active_fibonacci_nodes(
    xyz_cells: np.ndarray,
    *,
    dx_km: float,
    corr_km: float,
    max_nodes: int = 1600,
    radius_km: float = EARTH_RADIUS_KM,
    cell_dx_km: Optional[np.ndarray] = None,
    cap_dx_thresh_km: float = 20.0,
    cap_node_fraction: float = 0.75,
) -> Tuple[np.ndarray, float]:
    """Select active quasi-uniform Fibonacci sphere nodes covering xyz_cells (dateline & pole safe).

    When `cell_dx_km` is supplied for a Global VR mesh (`max(dx)/min(dx) > 2.0`), allocates
    ~75% of `max_nodes` densely inside the fine/transition cap (`dx <= cap_dx_thresh_km`)
    and ~25% across the global coarse shell instead of placing all nodes uniformly over Earth.
    """
    if cell_dx_km is not None:
        vr_res = _build_adaptive_vr_fibonacci_nodes(
            xyz_cells,
            cell_dx_km,
            dx_km=dx_km,
            corr_km=corr_km,
            max_nodes=max_nodes,
            radius_km=radius_km,
            cap_dx_thresh_km=cap_dx_thresh_km,
            cap_node_fraction=cap_node_fraction,
        )
        if vr_res is not None:
            nodes_xyz, cap_eff_dx_km, _, _, _ = vr_res
            return nodes_xyz, float(cap_eff_dx_km)

    n_cap = max(16, int(max_nodes))
    # Ideal global Fibonacci count for spacing dx_km
    sphere_area_km2 = 4.0 * math.pi * (float(radius_km) ** 2)
    n_global_ideal = int(round(sphere_area_km2 / max(1.0, float(dx_km) ** 2)))

    # If the full sphere fits within max_nodes (or mesh spans most of the globe), use global Fibonacci nodes
    # Otherwise refine locally by filtering a denser global Fibonacci lattice to active neighborhood!
    if n_global_ideal <= n_cap:
        n_total = max(24, n_global_ideal)
        nodes_xyz, _, _ = fibonacci_sphere_nodes(n_total)
        dx_eff = math.sqrt(sphere_area_km2 / float(n_total))
    else:
        # Estimate solid-angle fraction occupied by xyz_cells using a quick coarse probe
        probe_xyz, _, _ = fibonacci_sphere_nodes(512)
        cell_tree = cKDTree(xyz_cells)
        probe_d, _ = cell_tree.query(probe_xyz, k=1)
        pad_km = max(2.5 * float(corr_km), 2.0 * float(dx_km), 600.0)
        pad_chord = 2.0 * math.sin(min(math.pi * 0.5, 0.5 * pad_km / float(radius_km)))
        frac = max(0.01, float(np.mean(probe_d <= pad_chord)))
        # Choose global node count so active subset has <= n_cap nodes
        n_total = min(n_global_ideal, max(n_cap, int(round(n_cap / frac))))
        n_total = min(n_total, 250_000)  # Cap generation cost cleanly
        all_xyz, _, _ = fibonacci_sphere_nodes(n_total)
        d_all, _ = cell_tree.query(all_xyz, k=1)
        active = d_all <= pad_chord
        if int(np.sum(active)) < 16:
            # Fallback to globally capped lattice
            nodes_xyz, _, _ = fibonacci_sphere_nodes(n_cap)
            dx_eff = math.sqrt(sphere_area_km2 / float(n_cap))
        else:
            nodes_xyz = all_xyz[active]
            if nodes_xyz.shape[0] > n_cap:
                # Subsample deterministically to stay within max_nodes
                sel = np.linspace(0, nodes_xyz.shape[0] - 1, n_cap, dtype=np.int32)
                nodes_xyz = nodes_xyz[sel]
            dx_eff = math.sqrt(sphere_area_km2 / float(n_total))
    return np.ascontiguousarray(nodes_xyz, dtype=np.float64), float(dx_eff)


def smooth_interp_weights(xyz_cells: np.ndarray, nodes_xyz: np.ndarray, *, reach_spacings: float = 1.9) -> Tuple[np.ndarray, np.ndarray]:
    """(idx, w), both (cells, k), rows of w summing to one: how each cell reads a field given at ``nodes_xyz``.

    The weight of a point falls smoothly to zero at 1.9 of the spacing of the points round it, so a point enters or leaves
    without a step, also where dense points meet sparse ones. The breakage this prevents: with the 4 nearest points
    weighted by 1/distance2 the correction stepped by 6 to 8 % of its size wherever the 4th one changed, at 65 N on 15 km
    cells, and its slope, which the wind answers to, was wrong by two thirds."""
    n_cells, n_nodes = int(xyz_cells.shape[0]), int(nodes_xyz.shape[0])
    nodes = cKDTree(nodes_xyz)
    near = min(7, n_nodes)
    d = np.asarray(nodes.query(nodes_xyz, k=near)[0], dtype=np.float64).reshape(n_nodes, near)
    # on an even lattice the 6 neighbours lie 1.09 spacings away on average (spacing: the root of the area of a point)
    reach = float(reach_spacings) * np.maximum(np.mean(d[:, 1:], axis=1) / 1.09, 1.0e-9) if near > 1 else np.full(1, 4.0)
    cells = cKDTree(xyz_cells)
    lists = [np.asarray(cells.query_ball_point(x, r), dtype=np.int64) for x, r in zip(nodes_xyz, reach)]
    node = np.repeat(np.arange(n_nodes, dtype=np.int64), [len(x) for x in lists])
    cell = np.concatenate(lists)
    q = np.minimum(np.linalg.norm(xyz_cells[cell] - nodes_xyz[node], axis=1) / reach[node], 1.0)
    w = (1.0 - q) ** 4 * (4.0 * q + 1.0)
    order = np.lexsort((node, cell))                                    # each cell's points in the order of their numbers
    cell, node, w = cell[order], node[order], w[order]
    held = np.bincount(cell, minlength=n_cells)
    alone = np.flatnonzero(np.bincount(cell, weights=w, minlength=n_cells) < 1.0e-12)          # no point in reach: the nearest
    k = max(1, int(held.max(initial=0)))
    idx, out = np.zeros((n_cells, k), dtype=np.int32), np.zeros((n_cells, k), dtype=np.float64)
    place = np.arange(cell.size, dtype=np.int64) - np.repeat(np.cumsum(held) - held, held)
    idx[cell, place], out[cell, place] = node, w
    if alone.size:
        out[alone], idx[alone, 0], out[alone, 0] = 0.0, nodes.query(xyz_cells[alone], k=1)[1], 1.0
    return idx, (out / np.sum(out, axis=1, keepdims=True)).astype(np.float32)


def spherical_gaussian_lowpass(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    field: np.ndarray,
    *,
    scale_km: float = 200.0,
    max_nodes: int = 1600,
    radius_km: float = EARTH_RADIUS_KM,
) -> np.ndarray:
    """Exact dateline- and pole-safe spherical Gaussian low-pass filter on S^2.

    Supports 1D (nPts,) or 2D (nPts, nVert) input arrays.
    Preserves constant fields exactly (c -> c everywhere) and wraps seamlessly across +/-180 deg.
    """
    arr = np.asarray(field, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr2d = arr[:, None]
    else:
        arr2d = arr
    nPts, nK = arr2d.shape
    if nPts == 0:
        return np.empty_like(field, dtype=np.float32)

    xyz = latlon_to_unit_xyz(lat_deg, lon_deg).reshape(nPts, 3)
    dx_target = max(float(scale_km) / 3.0, 25.0)
    nodes_xyz, _ = _build_active_fibonacci_nodes(
        xyz, dx_km=dx_target, corr_km=float(scale_km), max_nodes=max_nodes, radius_km=radius_km
    )
    nN = nodes_xyz.shape[0]

    # 1. Bin each point onto its nearest Fibonacci sphere node
    tree = cKDTree(nodes_xyz)
    _, nearest = tree.query(xyz, k=1)
    cnt = np.bincount(nearest, minlength=nN).astype(np.float64)
    has = (cnt > 0).astype(np.float64)

    g = np.zeros((nN, nK), dtype=np.float64)
    for k in range(nK):
        s = np.bincount(nearest, weights=arr2d[:, k], minlength=nN)
        g[:, k] = np.where(cnt > 0, s / np.maximum(1.0, cnt), 0.0)

    # 2. Exact spherical chord-distance Gaussian kernel between Fibonacci nodes
    #    d_chord^2 = 2 * R^2 * (1 - u_i . u_j)
    dots = np.clip(nodes_xyz @ nodes_xyz.T, -1.0, 1.0)
    d2_km2 = 2.0 * (float(radius_km) ** 2) * np.maximum(0.0, 1.0 - dots)
    K = np.exp(-0.5 * d2_km2 / max(1.0, float(scale_km) ** 2))

    den = np.maximum(1e-12, K @ has)
    sm_nodes = (K @ (g * has[:, None])) / den[:, None]  # (nN, nK)

    # 3. Back to every point
    idx_nn, w_nn = smooth_interp_weights(xyz, nodes_xyz)
    out = np.zeros((idx_nn.shape[0], sm_nodes.shape[1]), dtype=np.float64)
    for j in range(idx_nn.shape[1]):
        out += w_nn[:, j : j + 1].astype(np.float64) * sm_nodes[idx_nn[:, j]]
    res = out[:, 0] if was_1d else out
    return res.astype(np.float32)


# -----------------------------------------------------------------------------
# 5. Exact-Transpose Spherical B^{1/2} Operators (CPU NumPy + GPU CuPy!)
# -----------------------------------------------------------------------------

def _build_symmetric_spherical_kernel(
    nodes_xyz: np.ndarray,
    *,
    corr_km: float,
    l1_norm: bool = False,
    radius_km: float = EARTH_RADIUS_KM,
    node_corr_km: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build strictly symmetric positive-definite spherical Gaussian matrix S (nN, nN).

    Supports either a uniform scalar `corr_km` or a per-node `node_corr_km` vector via the
    strictly symmetric non-stationary Gaussian kernel K_ij = exp(-d_ij^2 / (sig_i^2 + sig_j^2))
    so Global VR fine-cap nodes retain sharp local correlation length (e.g. 55 km surface /
    240 km synoptic) while sparse global shell nodes stay smooth across poles and dateline.

    If l1_norm=False: row-L2 normalized via symmetric D^{-1/2} K D^{-1/2} scaled to ~unit RMS.
    If l1_norm=True : symmetrically normalized D^{-1/2} K D^{-1/2} divided by mean L1 row sum
                      (matching SynopticCoarseB so constant v=1 maps to ~1.0).
    """
    dots = np.clip(nodes_xyz @ nodes_xyz.T, -1.0, 1.0)
    d2_km2 = 2.0 * (float(radius_km) ** 2) * np.maximum(0.0, 1.0 - dots)
    if node_corr_km is not None:
        nc_arr = np.asarray(node_corr_km, dtype=np.float64).ravel()
        if nc_arr.size != nodes_xyz.shape[0]:
            raise ValueError(f"node_corr_km length {nc_arr.size} != n_nodes {nodes_xyz.shape[0]}")
        sig = np.maximum(1.0, nc_arr) / math.sqrt(2.0)
        sig2 = sig * sig
        sig2_sum = sig2[:, None] + sig2[None, :]
        # Exact symmetric positive-definite Paciorek-Schervish (2006) non-stationary Gaussian kernel:
        # prefactor == 1.0 for matched scales (cap-cap or shell-shell), smoothly decouples cap/shell scales!
        prefac = (2.0 * sig[:, None] * sig[None, :]) / sig2_sum
        K = prefac * np.exp(-d2_km2 / sig2_sum)
    else:
        # B = S @ S^T has correlation length corr_km -> S uses sigma = corr_km / sqrt(2)
        sig_km = max(1.0, float(corr_km) / math.sqrt(2.0))
        K = np.exp(-0.5 * d2_km2 / (sig_km * sig_km))
    row_sum = np.sqrt(np.maximum(1e-12, np.sum(K, axis=1)))
    S = K / (row_sum[:, None] * row_sum[None, :])
    if l1_norm:
        mean_l1 = float(np.mean(np.sum(S, axis=1)))
        S = S / max(1e-12, mean_l1)
    else:
        mean_l2 = float(np.mean(np.sqrt(np.maximum(1e-12, np.sum(S * S, axis=1)))))
        S = S / max(1e-12, mean_l2)
    # Symmetrize explicitly against FP rounding
    S = 0.5 * (S + S.T)
    return S.astype(np.float32)


def surface_smoother(n: int, corr_km: float, dx_km: float) -> np.ndarray:
    """G of the ground correction along one axis of its coarse grid (n points, dx_km apart), each row of unit length.

    The correction's correlation is G G^T, so G itself has the named length over the square root of 2. The breakage this
    prevents: with the named length in G a correction named 45 km reached 64 km (46 now, the width of the coarse grid's
    cells included), and one airport moved the ground of twice the area."""
    at = np.arange(n, dtype=np.float64)
    points = max(0.8, float(corr_km) / float(dx_km) / math.sqrt(2.0))
    K = np.exp(-0.5 * ((at[:, None] - at[None, :]) ** 2) / points ** 2)
    return (K / np.sqrt(np.sum(K * K, axis=1))[:, None]).astype(np.float32)


def named_spread_weights(idx: np.ndarray, w: np.ndarray, S: np.ndarray) -> np.ndarray:
    """The weights ``w`` (cells, k) with which each cell reads the points ``idx`` of a field S v, scaled so that the
    field's spread is one at every cell. Read as they were, a ground correction of 2 K had .58 to 1.16 of it."""
    C = S.astype(np.float64) @ S.astype(np.float64).T
    var = np.zeros(idx.shape[0], dtype=np.float64)
    for j in range(idx.shape[1]):
        for k in range(j, idx.shape[1]):
            var += (1.0 if j == k else 2.0) * w[:, j].astype(np.float64) * w[:, k] * C[idx[:, j], idx[:, k]]
    return (w / np.sqrt(np.maximum(1e-12, var))[:, None]).astype(np.float32)


class SphericalSurface2DCoarseB:
    """Exact-transpose 2D Spherical Gaussian B^{1/2} on S^2 for land skin/soil temperature.

    100% dateline-safe and pole-safe: uses resolution-adaptive Fibonacci sphere coarse nodes
    (on Global VR meshes: ~75% of `max_nodes` densely inside the fine cap at ~35-45 km spacing
    and ~25% across the global shell) + strictly symmetric 3D-chord Gaussian kernel, read
    by smooth_interp_weights.
    Exact transpose property: <fwd(v), y> == <v, adj(y)> to < 1e-6 on CPU & GPU!
    """

    def __init__(
        self,
        geom: Any,
        *,
        dx_km: float = 18.0,
        corr_km: float = 55.0,
        max_nodes: int = 1600,
        cap_dx_thresh_km: float = 8.5,
        cap_node_fraction: float = 0.75,
        cell_dx_km: Optional[np.ndarray] = None,
        use_cupy: Optional[bool] = None,
    ) -> None:
        lat_deg = _to_numpy(geom.lat_deg).astype(np.float64)
        lon_deg = _to_numpy(geom.lon_deg).astype(np.float64)
        self.nC = int(lat_deg.size)
        self.corr_km = float(corr_km)
        self.dx_km = float(dx_km)

        if use_cupy is None:
            bdy_attr = getattr(geom, "bdyWeight", None)
            use_cupy = _is_cupy_array(bdy_attr)
        self._use_cupy = bool(use_cupy)

        xyz = latlon_to_unit_xyz(lat_deg, lon_deg)
        c_dx = np.asarray(cell_dx_km, dtype=np.float64) if cell_dx_km is not None else compute_cell_dx_km(geom)
        vr_res = _build_adaptive_vr_fibonacci_nodes(
            xyz,
            c_dx,
            dx_km=float(dx_km),
            corr_km=float(corr_km),
            max_nodes=max_nodes,
            cap_dx_thresh_km=float(cap_dx_thresh_km),
            cap_node_fraction=float(cap_node_fraction),
        )
        if vr_res is not None:
            nodes_xyz, cap_dx, shell_dx, n_cap_nodes, n_shell_nodes = vr_res
            self.is_vr_adaptive = True
            self.n_cap_nodes = int(n_cap_nodes)
            self.n_shell_nodes = int(n_shell_nodes)
            self.cap_eff_dx_km = float(cap_dx)
            self.shell_eff_dx_km = float(shell_dx)
            self.eff_dx_km = float(cap_dx)
            eff_corr_cap = max(float(corr_km), 0.85 * float(cap_dx))
            eff_corr_shell = max(float(corr_km), 0.85 * float(shell_dx))
            node_corr = np.empty((nodes_xyz.shape[0],), dtype=np.float64)
            node_corr[:n_cap_nodes] = eff_corr_cap
            node_corr[n_cap_nodes:] = eff_corr_shell
            self.eff_corr_km = float(eff_corr_cap)
            self.node_corr_km = node_corr
            S_np = _build_symmetric_spherical_kernel(
                nodes_xyz, corr_km=eff_corr_cap, l1_norm=False, node_corr_km=node_corr
            )
        else:
            nodes_xyz, self.eff_dx_km = _build_active_fibonacci_nodes(
                xyz, dx_km=float(dx_km), corr_km=float(corr_km), max_nodes=max_nodes
            )
            self.is_vr_adaptive = False
            self.n_cap_nodes = int(nodes_xyz.shape[0])
            self.n_shell_nodes = 0
            self.cap_eff_dx_km = float(self.eff_dx_km)
            self.shell_eff_dx_km = float(self.eff_dx_km)
            # Effective correlation length >= 0.85 * eff_dx_km so global coarse nodes remain smooth
            eff_corr = max(float(corr_km), 0.85 * self.eff_dx_km)
            self.eff_corr_km = float(eff_corr)
            self.node_corr_km = np.full((nodes_xyz.shape[0],), eff_corr, dtype=np.float64)
            S_np = _build_symmetric_spherical_kernel(nodes_xyz, corr_km=eff_corr, l1_norm=False)

        node_lat, node_lon = unit_xyz_to_latlon(nodes_xyz)
        self.nodes_xyz = nodes_xyz
        self.node_lat_deg = node_lat
        self.node_lon_deg = node_lon
        self.n_nodes = int(nodes_xyz.shape[0])
        self.coarse_size = self.n_nodes

        idx_np, w_np = smooth_interp_weights(xyz, nodes_xyz)
        w_np = named_spread_weights(idx_np, w_np, S_np)
        self.k_nn = int(idx_np.shape[1])

        self._S_np = S_np
        self._idx_np = idx_np
        self._w_np = w_np
        if self._use_cupy:
            import cupy as cp
            self._S = cp.asarray(S_np, dtype=cp.float32)
            self._idx = cp.asarray(idx_np, dtype=cp.int32)
            self._w = cp.asarray(w_np, dtype=cp.float32)
        else:
            self._S = S_np
            self._idx = idx_np
            self._w = w_np

    def fwd(self, v_flat: Any) -> Any:
        """v_flat (coarse_size,) -> MPAS 2D field (nCells,)."""
        use_cp = _is_cupy_array(v_flat)
        if use_cp:
            import cupy as cp
            S = self._S if self._use_cupy else cp.asarray(self._S_np)
            idx = self._idx if self._use_cupy else cp.asarray(self._idx_np)
            w = self._w if self._use_cupy else cp.asarray(self._w_np)
            s = S @ v_flat.astype(cp.float32)
            return cp.sum(w * s[idx], axis=1).astype(cp.float32)
        v_np = np.asarray(v_flat, dtype=np.float32)
        s = self._S_np @ v_np
        return np.sum(self._w_np * s[self._idx_np], axis=1).astype(np.float32)

    def adj(self, adj_nC: Any) -> Any:
        """Exact transpose of fwd: adj_nC (nCells,) -> adj_v (coarse_size,)."""
        use_cp = _is_cupy_array(adj_nC)
        if use_cp:
            import cupy as cp
            from ..det_scatter import add_at as det_add_at
            S = self._S if self._use_cupy else cp.asarray(self._S_np)
            idx = self._idx if self._use_cupy else cp.asarray(self._idx_np)
            w = self._w if self._use_cupy else cp.asarray(self._w_np)
            adj_s = cp.zeros((self.n_nodes,), dtype=cp.float32)
            for j in range(self.k_nn):
                det_add_at(adj_s, idx[:, j], adj_nC * w[:, j])
            return (S.T @ adj_s).astype(cp.float32)
        a_np = np.asarray(adj_nC, dtype=np.float32)
        adj_s = np.zeros((self.n_nodes,), dtype=np.float32)
        for j in range(self.k_nn):
            np.add.at(adj_s, self._idx_np[:, j], a_np * self._w_np[:, j])
        return (self._S_np.T @ adj_s).astype(np.float32)


class SphericalSynopticCoarseB:
    """Exact-transpose 3D Spherical Synoptic-Scale (L ~ 240 km) B_syn^{1/2} on S^2.

    100% dateline-safe and pole-safe: separable (Fibonacci-sphere horizontal S_h) x
    (symmetric vertical Gaussian G_z) mapped to MPAS cells (nCells, nz) by
    smooth_interp_weights with exact transpose `adj`.
    """

    def __init__(
        self,
        geom: Any,
        *,
        dx_km: float = 25.0,
        corr_km: float = 240.0,
        vert_corr_levels: float = 4.5,
        max_nodes: int = 1600,
        cap_dx_thresh_km: float = 20.0,
        cap_node_fraction: float = 0.75,
        cell_dx_km: Optional[np.ndarray] = None,
        use_cupy: Optional[bool] = None,
    ) -> None:
        lat_deg = _to_numpy(geom.lat_deg).astype(np.float64)
        lon_deg = _to_numpy(geom.lon_deg).astype(np.float64)
        self.nC = int(lat_deg.size)
        self.nz = int(getattr(geom, "nVert", 1))
        self.corr_km = float(corr_km)
        self.dx_km = float(dx_km)

        if use_cupy is None:
            bdy_attr = getattr(geom, "bdyWeight", None)
            use_cupy = _is_cupy_array(bdy_attr)
        self._use_cupy = bool(use_cupy)

        xyz = latlon_to_unit_xyz(lat_deg, lon_deg)
        c_dx = np.asarray(cell_dx_km, dtype=np.float64) if cell_dx_km is not None else compute_cell_dx_km(geom)
        vr_res = _build_adaptive_vr_fibonacci_nodes(
            xyz,
            c_dx,
            dx_km=max(float(dx_km), float(corr_km) / 4.0),
            corr_km=float(corr_km),
            max_nodes=max_nodes,
            cap_dx_thresh_km=float(cap_dx_thresh_km),
            cap_node_fraction=float(cap_node_fraction),
        )
        if vr_res is not None:
            nodes_xyz, cap_dx, shell_dx, n_cap_nodes, n_shell_nodes = vr_res
            self.is_vr_adaptive = True
            self.n_cap_nodes = int(n_cap_nodes)
            self.n_shell_nodes = int(n_shell_nodes)
            self.cap_eff_dx_km = float(cap_dx)
            self.shell_eff_dx_km = float(shell_dx)
            self.eff_dx_km = float(cap_dx)
            eff_corr_cap = max(float(corr_km), 0.85 * float(cap_dx))
            eff_corr_shell = max(float(corr_km), 0.85 * float(shell_dx))
            node_corr = np.empty((nodes_xyz.shape[0],), dtype=np.float64)
            node_corr[:n_cap_nodes] = eff_corr_cap
            node_corr[n_cap_nodes:] = eff_corr_shell
            self.eff_corr_km = float(eff_corr_cap)
            self.node_corr_km = node_corr
            Sh_np = _build_symmetric_spherical_kernel(
                nodes_xyz, corr_km=eff_corr_cap, l1_norm=True, node_corr_km=node_corr
            )
        else:
            nodes_xyz, self.eff_dx_km = _build_active_fibonacci_nodes(
                xyz, dx_km=max(float(dx_km), float(corr_km) / 4.0), corr_km=float(corr_km), max_nodes=max_nodes
            )
            self.is_vr_adaptive = False
            self.n_cap_nodes = int(nodes_xyz.shape[0])
            self.n_shell_nodes = 0
            self.cap_eff_dx_km = float(self.eff_dx_km)
            self.shell_eff_dx_km = float(self.eff_dx_km)
            eff_corr = max(float(corr_km), 0.85 * self.eff_dx_km)
            self.eff_corr_km = float(eff_corr)
            self.node_corr_km = np.full((nodes_xyz.shape[0],), eff_corr, dtype=np.float64)
            Sh_np = _build_symmetric_spherical_kernel(nodes_xyz, corr_km=eff_corr, l1_norm=True)

        node_lat, node_lon = unit_xyz_to_latlon(nodes_xyz)
        self.nodes_xyz = nodes_xyz
        self.node_lat_deg = node_lat
        self.node_lon_deg = node_lon
        self.n_nodes = int(nodes_xyz.shape[0])
        self.coarse_size = self.n_nodes * self.nz

        # Symmetric 1D vertical Gaussian kernel (exact self-adjoint Gz == Gz^T)
        z_idx = np.arange(self.nz, dtype=np.float64)
        sig_v = max(0.5, float(vert_corr_levels) / math.sqrt(2.0))
        Kz = np.exp(-0.5 * ((z_idx[:, None] - z_idx[None, :]) ** 2) / (sig_v * sig_v))
        rz = np.sqrt(np.maximum(1e-12, np.sum(Kz, axis=1)))
        Sz = Kz / (rz[:, None] * rz[None, :])
        Sz = Sz / max(1e-12, float(np.mean(np.sum(Sz, axis=1))))
        Gz_np = (0.5 * (Sz + Sz.T)).astype(np.float32)

        idx_np, w_np = smooth_interp_weights(xyz, nodes_xyz)
        self.k_nn = int(idx_np.shape[1])

        self._Sh_np = Sh_np
        self._Gz_np = Gz_np
        self._idx_np = idx_np
        self._w_np = w_np
        if self._use_cupy:
            import cupy as cp
            self._Sh = cp.asarray(Sh_np, dtype=cp.float32)
            self._Gz = cp.asarray(Gz_np, dtype=cp.float32)
            self._idx = cp.asarray(idx_np, dtype=cp.int32)
            self._w = cp.asarray(w_np, dtype=cp.float32)
        else:
            self._Sh = Sh_np
            self._Gz = Gz_np
            self._idx = idx_np
            self._w = w_np

    def fwd(self, v_syn_flat: Any) -> Any:
        """v_syn_flat (n_nodes*nz,) -> MPAS field (nCells, nz)."""
        use_cp = _is_cupy_array(v_syn_flat)
        if use_cp:
            import cupy as cp
            Sh = self._Sh if self._use_cupy else cp.asarray(self._Sh_np)
            Gz = self._Gz if self._use_cupy else cp.asarray(self._Gz_np)
            idx = self._idx if self._use_cupy else cp.asarray(self._idx_np)
            w = self._w if self._use_cupy else cp.asarray(self._w_np)
            v2d = v_syn_flat.astype(cp.float32).reshape(self.n_nodes, self.nz)
            sm = (Sh @ v2d) @ Gz.T  # (n_nodes, nz)
            out = cp.zeros((self.nC, self.nz), dtype=cp.float32)
            for j in range(self.k_nn):
                out += w[:, j:j + 1] * sm[idx[:, j]]
            return out
        v2d = np.asarray(v_syn_flat, dtype=np.float32).reshape(self.n_nodes, self.nz)
        sm = (self._Sh_np @ v2d) @ self._Gz_np.T
        out = np.zeros((self.nC, self.nz), dtype=np.float32)
        for j in range(self.k_nn):
            out += self._w_np[:, j:j + 1] * sm[self._idx_np[:, j]]
        return out

    def adj(self, adj_cnz: Any) -> Any:
        """Exact transpose of fwd: adj_cnz (nCells, nz) -> adj_v_syn_flat (n_nodes*nz,)."""
        use_cp = _is_cupy_array(adj_cnz)
        if use_cp:
            import cupy as cp
            from ..det_scatter import add_at as det_add_at
            Sh = self._Sh if self._use_cupy else cp.asarray(self._Sh_np)
            Gz = self._Gz if self._use_cupy else cp.asarray(self._Gz_np)
            idx = self._idx if self._use_cupy else cp.asarray(self._idx_np)
            w = self._w if self._use_cupy else cp.asarray(self._w_np)
            adj_sm = cp.zeros((self.n_nodes, self.nz), dtype=cp.float32)
            for j in range(self.k_nn):
                det_add_at(adj_sm, idx[:, j], adj_cnz * w[:, j:j + 1])
            return ((Sh.T @ adj_sm) @ Gz).ravel().astype(cp.float32)
        a_np = np.asarray(adj_cnz, dtype=np.float32)
        adj_sm = np.zeros((self.n_nodes, self.nz), dtype=np.float32)
        for j in range(self.k_nn):
            np.add.at(adj_sm, self._idx_np[:, j], a_np * self._w_np[:, j:j + 1])
        return ((self._Sh_np.T @ adj_sm) @ self._Gz_np).ravel().astype(np.float32)
