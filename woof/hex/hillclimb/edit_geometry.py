# SPDX-License-Identifier: Apache-2.0
"""Mesh geometry for state edits: where a region is, how a column moves, gradients on height surfaces.

Everything is read from the start file itself (an MPAS init carries its mesh), so an edit needs no other input.
Positions are unit vectors on the sphere in float64; distances are on the file's sphere (``sphere_radius``).
Experimental, off by default: used only by ``woof hex hillclimb edit``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

OMEGA = 7.292e-5          # the rotation rate MPAS uses (mpas_constants: omega)
KM = 1000.0


def unit_vectors(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def east_north(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit east and north vectors at unit positions (east is taken along +y at a pole)."""
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    horizontal = np.hypot(x, y)
    safe = np.where(horizontal > 1e-12, horizontal, 1.0)
    east = np.stack([np.where(horizontal > 1e-12, -y / safe, 0.0), np.where(horizontal > 1e-12, x / safe, 1.0),
                     np.zeros_like(x)], axis=-1)
    north = np.cross(xyz, east)
    return east, north


def great_circle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle (radians) between unit vectors, stable at small angles."""
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1))


def move(xyz: np.ndarray, east_m: np.ndarray, north_m: np.ndarray, radius: float) -> np.ndarray:
    """The points reached from ``xyz`` by going east_m, north_m (metres, along the great circle of that heading)."""
    east, north = east_north(xyz)
    step = east * np.asarray(east_m)[..., None] + north * np.asarray(north_m)[..., None]
    length = np.linalg.norm(step, axis=-1)
    theta = length / radius
    direction = np.where(length[..., None] > 0, step / np.where(length > 0, length, 1.0)[..., None], 0.0)
    out = np.cos(theta)[..., None] * xyz + np.sin(theta)[..., None] * direction
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def transport(vectors: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Tangent vectors at ``source`` carried to ``target`` by the rotation that takes one point to the other."""
    # vectors (n, levels, 3) at source (n, 3); Rodrigues: v cos + (k x v) sin + k (k.v)(1 - cos)
    axis = np.cross(source, target)
    sine = np.linalg.norm(axis, axis=-1)
    cosine = np.clip(np.sum(source * target, axis=-1), -1.0, 1.0)
    k = np.where(sine[:, None] > 1e-15, axis / np.where(sine > 1e-15, sine, 1.0)[:, None], 0.0)[:, None, :]
    s, c = sine[:, None, None], cosine[:, None, None]
    v = vectors
    return v * c + np.cross(np.broadcast_to(k, v.shape), v) * s + k * np.sum(k * v, axis=-1, keepdims=True) * (1.0 - c)


def taper(distance: np.ndarray, inside: float, width: float) -> np.ndarray:
    """1 within ``inside``, falling to 0 over ``width`` beyond it as cos squared."""
    d = np.asarray(distance, np.float64)
    if width <= 0:
        return (d <= inside).astype(np.float64)
    s = np.clip((d - inside) / width, 0.0, 1.0)
    # exactly 0 at and past the taper's end (cos(pi/2)**2 is 3.7e-33, not 0: every cell would be "inside")
    return np.where(s >= 1.0, 0.0, np.cos(0.5 * math.pi * s) ** 2)


class Rows:
    """Values given at a few cells and zero at the others, indexed by cell like a whole-mesh array.  An edit moves tens of
    cells; a whole-mesh array made for each was most of the time of the aim's several hundred trial places."""

    def __init__(self, n_cells: int, cells: np.ndarray, values: np.ndarray):
        self._slot = np.full(n_cells, -1, np.int64)
        self._slot[cells] = np.arange(len(cells))
        self._values = np.concatenate([values, np.zeros((1,) + values.shape[1:], values.dtype)])

    def __getitem__(self, cells: np.ndarray) -> np.ndarray:
        return self._values[self._slot[cells]]


@dataclass
class Geometry:
    """The mesh a start file carries."""

    radius: float
    cell_xyz: np.ndarray
    edge_xyz: np.ndarray
    cells_on_cell: np.ndarray          # (cells, maxEdges) 0-based, -1 padded
    cells_on_edge: np.ndarray          # (edges, 2) 0-based
    edges_on_cell: np.ndarray          # (cells, maxEdges) 0-based, -1 padded
    edge_normals: np.ndarray           # (edges, 3) unit, from cellsOnEdge[0] to cellsOnEdge[1]
    reconstruct: np.ndarray            # (cells, maxEdges, 3)
    zgrid: np.ndarray                  # (cells, levels + 1)
    dc_mean_m: float
    dc_edge: np.ndarray | None = None      # (edges,) m between the two cells
    dv_edge: np.ndarray | None = None      # (edges,) m, the edge's length
    area_cell: np.ndarray | None = None    # (cells,) m2
    _tree: Any = field(default=None, repr=False)
    _z_mid: Any = field(default=None, repr=False)

    @classmethod
    def from_dataset(cls, ds) -> "Geometry":
        def read(name):
            v = ds[name]
            v.set_auto_maskandscale(False)
            return np.asarray(v[...])
        radius = float(getattr(ds, "sphere_radius", 6371229.0))
        cell_xyz = unit_vectors(read("latCell"), read("lonCell"))
        edge_xyz = unit_vectors(read("latEdge"), read("lonEdge"))
        n_cells = cell_xyz.shape[0]
        coe = read("cellsOnEdge").astype(np.int64)
        base = 1 if coe.min() >= 1 else 0          # MPAS files are 1-based; a 0-based writer is read as it is
        n_on = read("nEdgesOnCell").astype(np.int64)
        slots = np.arange(read("cellsOnCell").shape[1])[None, :]
        coc = read("cellsOnCell").astype(np.int64) - base
        coc = np.where((slots < n_on[:, None]) & (coc >= 0) & (coc < n_cells), coc, -1)
        eoc = read("edgesOnCell").astype(np.int64) - base
        eoc = np.where((slots < n_on[:, None]) & (eoc >= 0), eoc, -1)
        coe = coe - base
        normals = read("edgeNormalVectors").astype(np.float64)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        # The sign the model reads u with: positive from cellsOnEdge[0] to cellsOnEdge[1].  A file whose normals
        # point the other way is turned round here, so every edge increment below is in the model's sense.
        valid = (coe[:, 0] >= 0) & (coe[:, 1] >= 0)
        along = np.einsum("ij,ij->i", normals[valid], cell_xyz[coe[valid, 1]] - cell_xyz[coe[valid, 0]])
        if np.mean(along > 0) < 0.5:
            normals = -normals
        dc = read("dcEdge").astype(np.float64)
        return cls(radius=radius, cell_xyz=cell_xyz, edge_xyz=edge_xyz, cells_on_cell=coc, cells_on_edge=coe,
                   edges_on_cell=eoc, edge_normals=normals, reconstruct=read("coeffs_reconstruct").astype(np.float64),
                   zgrid=read("zgrid").astype(np.float64), dc_mean_m=float(np.mean(dc)), dc_edge=dc,
                   dv_edge=read("dvEdge").astype(np.float64) if "dvEdge" in ds.variables else None,
                   area_cell=read("areaCell").astype(np.float64) if "areaCell" in ds.variables else None)

    # ---------------------------------------------------------------- positions
    @property
    def n_cells(self) -> int:
        return int(self.cell_xyz.shape[0])

    @property
    def z_mid(self) -> np.ndarray:
        if self._z_mid is None:
            self._z_mid = 0.5 * (self.zgrid[:, 1:] + self.zgrid[:, :-1])
        return self._z_mid

    def lat_lon_deg(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lat = np.degrees(np.arcsin(np.clip(xyz[..., 2], -1.0, 1.0)))
        lon = np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))
        return lat, lon

    def distance_m(self, xyz: np.ndarray, lat: float, lon: float) -> np.ndarray:
        centre = unit_vectors(np.radians(lat), np.radians(lon))
        return great_circle(xyz, np.broadcast_to(centre, xyz.shape)) * self.radius

    def region_weight(self, region: Mapping[str, Any], xyz: np.ndarray | None = None) -> np.ndarray:
        """The region's weight (1 inside, cos squared taper outside) at cells, or at the given points."""
        xyz = self.cell_xyz if xyz is None else xyz
        if "circle" in region:
            c = region["circle"]
            d = self.distance_m(xyz, float(c["lat"]), float(c["lon"]))
            return taper(d, float(c["radius_km"]) * KM, float(c.get("taper_km", 0.5 * c["radius_km"])) * KM)
        box = region["box"]
        lat, lon = self.lat_lon_deg(xyz)
        south, north = float(box["south"]), float(box["north"])
        west, east = (float(box["west"]) + 180.0) % 360.0 - 180.0, (float(box["east"]) + 180.0) % 360.0 - 180.0
        width = (east - west) % 360.0 or 360.0
        offset = (lon - west) % 360.0
        inside_lon = offset <= width
        dlon = np.where(inside_lon, 0.0, np.minimum(offset - width, 360.0 - offset))
        dlat = np.maximum.reduce([south - lat, np.zeros_like(lat), lat - north])
        metres_per_degree = self.radius * math.pi / 180.0
        d = np.hypot(dlat, dlon * np.cos(np.radians(np.clip(lat, -89.0, 89.0)))) * metres_per_degree
        return taper(d, 0.0, float(box.get("taper_km", 250.0)) * KM)

    def region_centre(self, region: Mapping[str, Any]) -> tuple[float, float]:
        if "circle" in region:
            return float(region["circle"]["lat"]), float(region["circle"]["lon"])
        box = region["box"]
        west, east = float(box["west"]), float(box["east"])
        width = (east - west) % 360.0
        return 0.5 * (float(box["south"]) + float(box["north"])), ((west + 0.5 * width + 180.0) % 360.0) - 180.0

    # ---------------------------------------------------------------- neighbours and gradients
    def ring(self, cells: np.ndarray, rings: int = 1) -> np.ndarray:
        """``cells`` with their neighbours out to ``rings`` rings."""
        out = np.unique(cells)
        for _ in range(rings):
            nb = self.cells_on_cell[out]
            out = np.unique(np.concatenate([out, nb[nb >= 0]]))
        return out

    def gradient_on_heights(self, cells: np.ndarray, field: np.ndarray, dfdz: np.ndarray | None = None
                            ) -> tuple[np.ndarray, np.ndarray]:
        """(east, north) gradient of ``field`` (cells, levels) at ``cells`` on surfaces of constant height, by least
        squares over each cell's neighbours: a neighbour's value is first carried to the cell's height of the same
        level with ``dfdz`` (the field's vertical derivative at the cell), so terrain-following levels do not show
        their slope as a gradient."""
        nb = self.cells_on_cell[cells]                         # (n, m)
        ok = nb >= 0
        nbs = np.where(ok, nb, 0)
        x0 = self.cell_xyz[cells]
        east, north = east_north(x0)
        d = (self.cell_xyz[nbs] - x0[:, None, :]) * self.radius
        dx = np.einsum("nmk,nk->nm", d, east) * ok
        dy = np.einsum("nmk,nk->nm", d, north) * ok
        a11, a12, a22 = (dx * dx).sum(1), (dx * dy).sum(1), (dy * dy).sum(1)
        det = a11 * a22 - a12 * a12
        z = self.z_mid
        df = field[nbs] - field[cells][:, None, :]                       # (n, m, L)
        if dfdz is not None:
            df = df - dfdz[cells][:, None, :] * (z[nbs] - z[cells][:, None, :])
        df = df * ok[..., None]
        b1 = np.einsum("nm,nml->nl", dx, df)
        b2 = np.einsum("nm,nml->nl", dy, df)
        gx = (a22[:, None] * b1 - a12[:, None] * b2) / det[:, None]
        gy = (a11[:, None] * b2 - a12[:, None] * b1) / det[:, None]
        return gx, gy

    def edges_of(self, cells: np.ndarray) -> np.ndarray:
        e = self.edges_on_cell[cells]
        return np.unique(e[e >= 0])

    def cell_vectors_to_edges(self, cells: np.ndarray, east_v: np.ndarray, north_v: np.ndarray,
                              n_cells_total: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Edge-normal components of a cell vector field given at ``cells`` (zero elsewhere): (edges, values)."""
        total = self.n_cells if n_cells_total is None else n_cells_total
        e_c, n_c = east_north(self.cell_xyz[cells])
        vec = east_v[..., None] * e_c[:, None, :] + north_v[..., None] * n_c[:, None, :]   # (n, L, 3)
        full = Rows(total, cells, vec)
        edges = self.edges_of(cells)
        c = self.cells_on_edge[edges]
        mean = 0.5 * (full[c[:, 0]] + full[c[:, 1]])
        return edges, np.einsum("elk,ek->el", mean, self.edge_normals[edges])

    def reconstruct_cells(self, cells: np.ndarray, u: np.ndarray) -> np.ndarray:
        """3-D wind vectors (cells, levels, 3) from the edge-normal wind ``u`` (edges, levels), with the mesh's own
        reconstruction coefficients (MPAS mpas_reconstruct)."""
        e = self.edges_on_cell[cells]
        ok = e >= 0
        coeffs = self.reconstruct[cells] * ok[..., None]              # (n, m, 3)
        values = u[np.where(ok, e, 0)] * ok[..., None]                # (n, m, L)
        return np.einsum("nmk,nml->nlk", coeffs, values)

    # ---------------------------------------------------------------- interpolation
    def tree(self):
        if self._tree is None:
            from scipy.spatial import cKDTree
            self._tree = cKDTree(self.cell_xyz)
        return self._tree

    def horizontal_weights(self, xyz: np.ndarray, k: int = 4) -> tuple[np.ndarray, np.ndarray]:
        """Inverse-distance weights over the ``k`` nearest cells of each point (exact at a cell centre)."""
        dist, idx = self.tree().query(xyz, k=k)
        dist = dist * self.radius
        floor = (0.05 * self.dc_mean_m) ** 2
        w = 1.0 / (dist ** 2 + floor)
        exact = dist[:, 0] < 1e-3
        w[exact] = 0.0
        w[exact, 0] = 1.0
        return idx, w / w.sum(axis=1, keepdims=True)


def vertical_interpolate(z_src: np.ndarray, f_src: np.ndarray, z_tgt: np.ndarray, *,
                         below: str = "hold", lapse: float = 0.0065, tv0: np.ndarray | None = None) -> np.ndarray:
    """Columns ``f_src`` on heights ``z_src`` (n, L) read at ``z_tgt`` (n, M), linear in height.

    Below the lowest level: ``hold`` keeps the lowest value, ``lapse`` adds ``lapse`` K per metre going down (a
    temperature), ``lnp`` follows the hydrostatic relation with the lowest level's density temperature ``tv0`` (the
    logarithm of pressure).  Above the top level the top value is kept."""
    from ..init_balance import G, RD
    n, levels = z_src.shape
    position = np.sum(z_src[:, None, :] < z_tgt[:, :, None], axis=2)            # (n, M) in 0..L
    lo = np.clip(position - 1, 0, levels - 2)
    hi = lo + 1
    rows = np.arange(n)[:, None]
    z0, z1 = z_src[rows, lo], z_src[rows, hi]
    f0, f1 = f_src[rows, lo], f_src[rows, hi]
    t = np.clip((z_tgt - z0) / np.where(z1 != z0, z1 - z0, 1.0), 0.0, 1.0)
    out = f0 + t * (f1 - f0)
    under = z_tgt < z_src[:, :1]
    if np.any(under):
        depth = (z_src[:, :1] - z_tgt)
        if below == "lapse":
            out = np.where(under, f_src[:, :1] + lapse * depth, out)
        elif below == "lnp":
            out = np.where(under, f_src[:, :1] + G * depth / (RD * tv0[:, None]), out)
        else:
            out = np.where(under, f_src[:, :1], out)
    return out


__all__ = ["Geometry", "OMEGA", "KM", "unit_vectors", "east_north", "great_circle", "move", "transport", "taper",
           "vertical_interpolate"]
