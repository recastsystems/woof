"""The wind of the run's own files, for the radial velocities: a hex start, analysis or history file, or the WPS
intermediate file (``FILE:YYYY-MM-DD_HH``) a start is made from.

The radar measures the wind along its beam only up to its folding speed, 22 to 33 m/s; a stronger wind comes back a whole
fold (twice that speed) too low. A wind that is right to within the folding speed says which fold it was."""
from __future__ import annotations

import datetime as dt
import struct
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import netCDF4 as nc
import numpy as np

from woof_rda.errors import RefusedInputError

from .radar_3d_obs_builder import WindBackground3D

HEIGHTS_M = np.concatenate([np.arange(0.0, 3000.0, 100.0), np.arange(3000.0, 16001.0, 250.0)])
BOX_DEG = 0.10
FARTHEST_H = 3.0        # a file of another day unfolds wrongly and says nothing: refused beyond this


def cell_wind(ds: nc.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    """Eastward and northward wind (cells, levels). From ``u`` on the edges, the wind the model moves with, by least squares over
    each cell's edges; from the cell winds in the file where it holds no edges."""
    if all(k in ds.variables for k in ("u", "angleEdge", "edgesOnCell", "nEdgesOnCell")):
        edge = np.asarray(ds["edgesOnCell"][:], dtype=np.int64) - 1
        there = (np.arange(edge.shape[1]) < np.asarray(ds["nEdgesOnCell"][:], dtype=np.int64)[:, None]) & (edge >= 0)
        edge = np.where(there, edge, 0)
        angle = np.asarray(ds["angleEdge"][:], dtype=np.float64)[edge]
        c, s = np.cos(angle) * there, np.sin(angle) * there
        u = np.asarray(ds["u"][0], dtype=np.float64)
        p, q = np.zeros((2, edge.shape[0], u.shape[1]))
        for j in range(edge.shape[1]):
            un = u[edge[:, j]]
            p += c[:, j, None] * un
            q += s[:, j, None] * un
        cc, ss, cs = (c * c).sum(1)[:, None], (s * s).sum(1)[:, None], (c * s).sum(1)[:, None]
        det = np.maximum(cc * ss - cs * cs, 1e-6)
        return (ss * p - cs * q) / det, (cc * q - cs * p) / det
    if all(k in ds.variables for k in ("uReconstructZonal", "uReconstructMeridional")):
        return tuple(np.asarray(ds[k][0], dtype=np.float64) for k in ("uReconstructZonal", "uReconstructMeridional"))
    raise RefusedInputError(f"{ds.filepath()} holds no wind: neither u on the edges nor uReconstructZonal")


def to_heights(z: np.ndarray, f: np.ndarray, heights: np.ndarray = HEIGHTS_M) -> np.ndarray:
    """(columns, levels) at heights ``z`` that rise with the level -> (columns, heights); the end values outside."""
    out = np.empty((z.shape[0], heights.size))
    row = np.arange(z.shape[0])
    for j, h in enumerate(heights):
        k = np.clip((z <= h).sum(axis=1), 1, z.shape[1] - 1)
        w = np.clip((h - z[row, k - 1]) / np.maximum(z[row, k] - z[row, k - 1], 1e-3), 0.0, 1.0)
        out[:, j] = (1.0 - w) * f[row, k - 1] + w * f[row, k]
    return out


def _hex_wind(path: Path, lats: np.ndarray, lons: np.ndarray) -> Tuple[dt.datetime, np.ndarray, np.ndarray]:
    """Mean of the cells in each box; a box without one, outside the mesh too, takes the nearest cell: a box without a wind
    would leave its gates folded."""
    from scipy.spatial import cKDTree
    with nc.Dataset(str(path)) as ds:
        for name in ("latCell", "lonCell", "zgrid", "xtime"):
            if name not in ds.variables:
                raise RefusedInputError(f"{path} is no hex start or history file: it holds no {name}")
        when = dt.datetime.strptime(b"".join(np.ma.filled(ds["xtime"][0], b" ")).decode("ascii")[:19], "%Y-%m-%d_%H:%M:%S")
        la, lo = (np.degrees(np.asarray(ds[k][:], dtype=np.float64)) for k in ("latCell", "lonCell"))
        lo = (lo + 180.0) % 360.0 - 180.0
        near = (la >= lats[0] - 0.2) & (la <= lats[-1] + 0.2) & (lo >= lons[0] - 0.2) & (lo <= lons[-1] + 0.2)
        if not near.any():
            raise RefusedInputError(f"{path} has no cell over the bounds")
        zf = np.asarray(ds["zgrid"][:], dtype=np.float64)[near]
        u, v = (w[near] for w in cell_wind(ds))
    la, lo = la[near], lo[near]
    z = 0.5 * (zf[:, 1:] + zf[:, :-1])
    ny, nx = lats.size, lons.size
    j, i = (np.clip(np.rint((x - g[0]) / BOX_DEG).astype(int), 0, g.size - 1) for x, g in ((la, lats), (lo, lons)))
    n = np.bincount(j * nx + i, minlength=ny * nx)
    east = np.cos(np.radians(0.5 * (lats[0] + lats[-1])))
    gla, glo = np.meshgrid(lats, lons, indexing="ij")
    _, cell = cKDTree(np.column_stack([la, lo * east])).query(np.column_stack([gla.ravel(), glo.ravel() * east]))
    grids = []
    for w in (u, v):
        w = to_heights(z, w)
        box = np.stack([np.bincount(j * nx + i, weights=w[:, k], minlength=ny * nx) for k in range(w.shape[1])])
        grids.append(np.where(n > 0, box / np.maximum(n, 1), w[cell].T).reshape(-1, ny, nx))
    return when, grids[0], grids[1]


def _wps_wind(path: Path, lats: np.ndarray, lons: np.ndarray) -> Tuple[dt.datetime, np.ndarray, np.ndarray]:
    """UU, VV and GHT on the pressure levels of a WPS intermediate file on a latitude-longitude grid."""
    raw, at = path.read_bytes(), 0
    fields: Dict[str, Dict[float, np.ndarray]] = {"UU": {}, "VV": {}, "GHT": {}}
    when = la = lo = None

    def record() -> bytes:
        nonlocal at
        n = struct.unpack_from(">i", raw, at)[0]
        at += n + 8
        return raw[at - n - 4:at - 4]

    try:
        while at < len(raw):
            version, head, proj, _, slab = (record() for _ in range(5))
            name = head[60:69].decode("ascii").strip()
            level, nx, ny, kind = struct.unpack_from(">f3i", head, 140)
            if name not in fields or level > 110000.0:
                continue
            if struct.unpack(">i", version)[0] != 5 or kind != 0:
                raise RefusedInputError(f"{path} is not on a latitude-longitude grid (WPS projection {kind}); name the start file made from it")
            la0, lo0, dla, dlo = struct.unpack_from(">4f", proj, 8)
            la, lo = la0 + dla * np.arange(ny), (lo0 + dlo * np.arange(nx) + 180.0) % 360.0 - 180.0
            when = dt.datetime.strptime(head[:19].decode("ascii"), "%Y-%m-%d_%H:%M:%S")
            fields[name][level] = np.frombuffer(slab, ">f4", nx * ny).reshape(ny, nx)
    except (struct.error, ValueError, UnicodeDecodeError) as exc:
        if isinstance(exc, RefusedInputError):
            raise
        raise RefusedInputError(f"{path} is neither a netCDF file, an npz of winds nor a WPS intermediate file ({exc})") from exc
    levels = sorted(set.intersection(*(set(f) for f in fields.values())), reverse=True)
    if len(levels) < 5:
        raise RefusedInputError(f"{path} holds UU, VV and GHT together on {len(levels)} pressure levels")
    jj, ii = np.argsort(la), np.argsort(lo)
    la, lo = la[jj], lo[ii]
    jj, ii = (o[(g >= x[0] - 1.0) & (g <= x[-1] + 1.0)] for o, g, x in ((jj, la, lats), (ii, lo, lons)))
    la, lo = (g[(g >= x[0] - 1.0) & (g <= x[-1] + 1.0)] for g, x in ((la, lats), (lo, lons)))
    if la.size < 2 or lo.size < 2:
        raise RefusedInputError(f"{path} has no point over the bounds")
    z, u, v = (np.stack([fields[k][p][np.ix_(jj, ii)] for p in levels], axis=-1).reshape(-1, len(levels)).astype(np.float64) for k in ("GHT", "UU", "VV"))
    own = WindBackground3D(HEIGHTS_M, la, lo, *(to_heights(z, w).T.reshape(-1, la.size, lo.size) for w in (u, v)))
    gh, gla, glo = np.meshgrid(HEIGHTS_M, lats, lons, indexing="ij")
    return (when, *own.eval_uv(gla, glo, gh))


def wind_from_files(paths: Sequence[Path], middle: dt.datetime, south: float, north: float, west: float, east: float) -> WindBackground3D:
    """The wind at ``middle``, the middle of the window: from the two files on either side of it, or from the nearest one."""
    paths = [Path(p) for p in paths]
    for p in paths:
        if not p.is_file():
            raise RefusedInputError(f"the wind file {p} does not exist")
    if len(paths) == 1 and paths[0].suffix == ".npz":
        return WindBackground3D.from_npz(paths[0])
    lats, lons = (np.arange(a - 1.5, b + 1.51, BOX_DEG) for a, b in ((south, north), (west, east)))
    got: List[Tuple[float, str, np.ndarray, np.ndarray]] = []
    for p in paths:
        with open(p, "rb") as f:
            magic = f.read(4)
        when, u, v = (_hex_wind if magic[:3] == b"CDF" or magic == b"\x89HDF" else _wps_wind)(p, lats, lons)
        got.append(((when.replace(tzinfo=dt.timezone.utc) - middle).total_seconds() / 3600.0, f"{p.name}@{when:%Y-%m-%d_%H:%M:%S}", u, v))
    got.sort(key=lambda g: g[0])
    before, after = [g for g in got if g[0] <= 0.0][-1:], [g for g in got if g[0] > 0.0][:1]
    use = before + after
    if len(use) == 2 and use[1][0] - use[0][0] > 2.0 * FARTHEST_H:
        use = [min(use, key=lambda g: abs(g[0]))]
    if abs(min(use, key=lambda g: abs(g[0]))[0]) > FARTHEST_H:
        raise RefusedInputError(f"the wind file nearest to {middle:%Y-%m-%d %H:%M}Z is {use[0][1] if len(use) == 1 else ' and '.join(g[1] for g in use)}, more than {FARTHEST_H:g} hours away")
    share = [1.0] if len(use) == 1 else [use[1][0] / (use[1][0] - use[0][0]), -use[0][0] / (use[1][0] - use[0][0])]
    u, v = (sum(w * g[k] for w, g in zip(share, use)) for k in (2, 3))
    return WindBackground3D(HEIGHTS_M, lats, lons, u, v, source=",".join(g[1] for g in use))
