# SPDX-License-Identifier: Apache-2.0
"""Experimental tensor remapping and mass-constrained MPAS initialization.

The immutable geometry is prepared once. The interpolations, pressure solve and
vector transforms are torch operations on the caller's device. No remapping of
a surface observation through a sea/land mask is implicit.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..init_balance import CP, G, P0, RD, RV, CONDENSATE
from .weather import (T, Z, Q, U, V, OMEGA, T2, TD2, PS, MSL, U10, V10, SST, U100, V100,
                      WeatherGrid)


def _xyz(lat, lon):
    lat, lon = lat.deg2rad(), lon.deg2rad()
    return torch.stack((lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), -1)


@dataclass
class Stencil:
    index: torch.Tensor
    weight: torch.Tensor
    valid: torch.Tensor

    def __call__(self, field):
        # Avoid an extra [levels, target, neighbors] allocation on a fine grid.
        out = 0
        for i, w in zip(self.index.unbind(-1), self.weight.unbind(-1)):
            out = out + field.index_select(-1, i) * w.to(field.dtype)
        return out

    @classmethod
    def latlon(cls, grid, latitude, longitude):
        """Bilinear interpolation with a periodic longitude seam on a global grid."""
        if grid.paired:
            return cls.points(*grid.points(), latitude, longitude)
        y, x = (v.to(latitude).contiguous() for v in (grid.latitude, grid.longitude))
        if not torch.isclose(x[-1] - x[0] + (x[1] - x[0]), x.new_tensor(360.), atol=1.e-4):
            raise ValueError("the longitude grid must span a periodic globe without a repeated endpoint")
        x = torch.cat((x, x[:1] + 360))
        lon = (longitude - x[0]).remainder(360) + x[0]
        i = torch.searchsorted(x, lon).clamp(1, len(x)-1)
        j = torch.searchsorted(y, latitude.contiguous()).clamp(1, len(y)-1)
        a = (lon - x[i-1]) / (x[i] - x[i-1])
        b = ((latitude - y[j-1]) / (y[j] - y[j-1])).clamp(0, 1)
        width = len(x)-1
        p, q = (j-1)*width + i-1, (j-1)*width + i.remainder(width)
        return cls(torch.stack((p, q, p+width, q+width), -1),
                   torch.stack(((1-a)*(1-b), a*(1-b), (1-a)*b, a*b), -1),
                   (latitude >= y[0]) & (latitude <= y[-1]))

    @classmethod
    def points(cls, lat, lon, target_lat, target_lon, *, radius=None):
        """Four nearest points by chord distance. CPU tree only at geometry setup."""
        from scipy.spatial import cKDTree
        xyz = _xyz(lat.double(), lon.double()).cpu().numpy()
        target = _xyz(target_lat.double(), target_lon.double()).cpu().numpy()
        d, j = cKDTree(xyz).query(target, k=min(4, len(xyz)), workers=-1)
        device = target_lat.device
        d = torch.as_tensor(d, device=device).reshape(len(target), -1)
        j = torch.as_tensor(j, device=device).reshape(len(target), -1)
        w = d.clamp_min(1.e-12).reciprocal().square()
        valid = (d[:, 0] <= radius) if radius is not None else torch.ones_like(d[:, 0], dtype=torch.bool)
        return cls(j, w / w.sum(1, keepdim=True), valid)


def vertical(field, p, target):
    """Linear in log(Pa), nearest endpoint outside. Both pressure arguments are differentiable."""
    if p.shape[0] < 2:
        raise ValueError("interpolation needs two or more pressure levels")
    x = p.log()
    y = target.log()
    if x.ndim == 1:
        hi = torch.searchsorted(x, y.contiguous()).clamp(1, len(x)-1)
        a, b = x[hi-1], x[hi]
    else:
        hi = torch.searchsorted(x.T.contiguous(), y.T.contiguous()).T.clamp(1, len(x)-1)
        a, b = x.gather(0, hi-1), x.gather(0, hi)
    w = ((y-a)/(b-a)).clamp(0, 1)
    lo = field.gather(0, hi-1)
    return lo + w * (field.gather(0, hi) - lo)


def pressure(state):
    return P0 * (RD * state["rho"] * state["theta"] * (1 + RV/RD * state["qv"]) / P0)**(CP/(CP-RD))


@dataclass
class Mesh:
    """Fixed metric and reference arrays in level-major order. Indices are zero based, -1 missing."""
    lat: torch.Tensor
    lon: torch.Tensor
    area: torch.Tensor
    z: torch.Tensor
    zz: torch.Tensor
    rho_base: torch.Tensor
    theta_base: torch.Tensor
    fzm: torch.Tensor
    fzp: torch.Tensor
    rdzu: torch.Tensor
    rdzw: torch.Tensor
    cells: torch.Tensor
    edges: torch.Tensor
    normals: torch.Tensor
    coeff: torch.Tensor
    ring: torch.Tensor
    conductance: torch.Tensor | None = None

    @classmethod
    def from_init(cls, path, *, device="cuda", dtype=torch.float32):
        """Read a complete MPAS cold start. Returns (mesh, physical state)."""
        import numpy as np
        from netCDF4 import Dataset
        from ..netcdf_lock import NETCDF
        with NETCDF, Dataset(str(path)) as d:
            d.set_auto_maskandscale(False)

            def read(name, dt=dtype, *, transpose=False):
                v = d[name]
                a = v[0] if v.dimensions[0] == "Time" else v[:]
                return torch.as_tensor(np.ascontiguousarray(a.T if transpose else a), dtype=dt, device=device)

            def col(name):
                return read(name, transpose=True)

            cells, edges = (read(k, torch.int64) - 1 for k in ("cellsOnEdge", "edgesOnCell"))
            live = torch.arange(edges.shape[1], device=device)[None] < read("nEdgesOnCell", torch.long)[:, None]
            edges = torch.where(live, edges, -1)
            ring = (read("bdyMaskCell", torch.int32) if "bdyMaskCell" in d.variables
                    else torch.zeros(len(edges), device=device, dtype=torch.int32))
            # A float32 pi/2 converted in double precision overshoots 90 by 2.5e-6 degrees.
            lat = read("latCell").rad2deg()
            if (lat.abs() > 90.00001).any():
                raise ValueError("latCell must be in radians on the sphere")
            mesh = cls(lat.clamp(-90, 90), read("lonCell").rad2deg(), read("areaCell"), col("zgrid"),
                       col("zz"), col("rho_base"), col("theta_base"), read("fzm"), read("fzp"), read("rdzu"),
                       read("rdzw"), cells, edges, read("edgeNormalVectors"), read("coeffs_reconstruct"), ring)
            if "dvEdge" in d.variables and "dcEdge" in d.variables:
                mesh.conductance = read("dvEdge") / read("dcEdge")
            state = {k: col(k) for k in ("rho", "theta", "qv", "u", "w", *CONDENSATE, "ni", "nr")
                     if k in d.variables}
            for name, key in (("surface_pressure", PS), ("t2m", T2), ("u10", U10), ("v10", V10), ("sst", SST)):
                if name in d.variables:
                    state[key] = read(name)
        return mesh, state

    def _basis(self):
        lat, lon = self.lat.deg2rad(), self.lon.deg2rad()
        return (torch.stack((-lon.sin(), lon.cos(), torch.zeros_like(lon)), -1),
                torch.stack((-lat.sin()*lon.cos(), -lat.sin()*lon.sin(), lat.cos()), -1))

    def project(self, east, north):
        """Geographic cell winds to the mesh's signed edge normals."""
        out = 0
        for ids in self.cells.unbind(1):
            i = ids.clamp_min(0)
            for x, basis in zip((east, north), self._basis()):
                w = (basis[i] * self.normals).sum(-1) * (ids >= 0)
                out = out + x.index_select(-1, i) * w
        return out / (self.cells >= 0).sum(-1).clamp_min(1)

    def reconstruct(self, u):
        """Edge winds to geographic cell winds with the mesh reconstruction coefficients."""
        out = []
        for basis in self._basis():
            w = (basis[:, None] * self.coeff).sum(-1) * (self.edges >= 0)
            out.append(sum(u.index_select(-1, ids.clamp_min(0)) * a
                           for ids, a in zip(self.edges.unbind(1), w.unbind(1))))
        return tuple(out)

    def dry_mass(self, rho):
        return ((rho.double() * self.z.double().diff(dim=0)).sum(0) * self.area.double()).sum()

    def balance(self, temp, qv, ps, condensate=0., *, dry_mass=None):
        """Solve the loaded MPAS hydrostatic stencil, with the cold-reader EOS.

        With T and mixing ratios fixed, density is linear in pressure. Each level
        satisfies p[k] = a[k] p[k-1] + b[k]. The cumulative product solves every
        column in parallel. A uniform surface pressure offset optionally fixes
        the integrated dry mass. This is vertical, not geostrophic balance.
        """
        dtype = temp.dtype
        t, q, zz = temp.double(), qv.double(), self.zz.double()
        rb, tb = self.rho_base.double(), self.theta_base.double()
        pb = P0 * (RD * rb * zz * tb / P0)**(CP/(CP-RD))
        inv = 1 / (RD * t * (1 + RV/RD*q))
        alpha = G * (1 + q + condensate) * inv / zz
        m, l, r = (v[1:, None].double() for v in (self.fzm, self.fzp, self.rdzu))
        den = r + m*alpha[1:]
        a = (r - l*alpha[:-1]) / den
        b = (r*pb.diff(dim=0) + G*(m*rb[1:] + l*rb[:-1])) / den
        c = .5 / self.rdzw[0].double()
        gain = 1 / (1 + c*(1.25*alpha[0] - .25*alpha[1]*a[0]))
        p0 = (ps.double() + c*.25*alpha[1]*b[0]) * gain
        scale = torch.cat((torch.ones_like(p0)[None], a.cumprod(0)))
        p = scale * (p0 + torch.cat((torch.zeros_like(p0)[None], (b / scale[1:]).cumsum(0))))
        if dry_mass is not None:
            dp = (dry_mass - self.dry_mass(p * inv)) / self.dry_mass(scale * gain * inv)
            p = p + dp * scale * gain
            ps = ps + dp
        return {"rho": (p*inv).to(dtype), "theta": (t*(P0/p)**(RD/CP)).to(dtype), "qv": qv,
                PS: ps.to(dtype)}


def _apply(recompute, function, *args):
    # Geometry is fixed. Save the inputs to each expensive transform once
    # and recompute its intermediates when the reverse reaches it.
    if recompute and torch.is_grad_enabled():
        from torch.utils.checkpoint import checkpoint
        return checkpoint(function, *args, use_reentrant=False, preserve_rng_state=False)
    return function(*args)


class ColumnMap:
    """Atmospheric columns without edge projection, also usable in bounded tiles."""

    def __init__(self, grid: WeatherGrid, mesh: Mesh):
        self.grid, self.mesh = grid, mesh
        self.to_cells = Stencil.latlon(grid, mesh.lat, mesh.lon)
        if not self.to_cells.valid.all():
            raise ValueError("source latitude range does not cover the mesh")
        self.levels = mesh.lat.new_tensor(grid.levels) * 100

    def sample(self, frame, member=0):
        self.grid.validate(frame)
        if type(member) is not int or not 0 <= member < next(iter(frame.values())).shape[0]:
            raise ValueError("select one member from the batch")
        for name, value in frame.items():
            if value.device != self.mesh.lat.device or value.dtype not in (torch.float32, torch.float64):
                raise ValueError(f"{name} needs physical float32 or float64 on {self.mesh.lat.device}")
        return {k: self.to_cells(x[member].flatten(-len(self.grid.shape))) for k, x in frame.items()}

    @classmethod
    def tiles(cls, path, grid, *, tile_cells=32768, dtype=torch.float32):
        """Yield (slice, column operator, background) on the coordinate device.

        Read only the columns currently being scored. A gradient reduction can
        consume a tile and release its graph before reading the next. Pass the
        same global reference frame to every tile. No per-tile mass offsets.
        """
        from netCDF4 import Dataset
        import numpy as np
        from ..netcdf_lock import NETCDF

        if not isinstance(tile_cells, int) or tile_cells < 1:
            raise ValueError("tile_cells must be a positive integer")
        device = grid.latitude.device
        with NETCDF, Dataset(str(path)) as d:
            n = len(d.dimensions["nCells"])
        for start in range(0,n,tile_cells):
            block = slice(start,min(n,start+tile_cells))
            # Never hold the netCDF lock across a yield.
            with NETCDF, Dataset(str(path)) as d:
                d.set_auto_maskandscale(False)

                def read(key):
                    var = d[key]
                    indices = tuple(0 if dim=="Time" else block if dim=="nCells" else slice(None)
                                    for dim in var.dimensions)
                    value = np.ascontiguousarray(var[indices].T)
                    return torch.as_tensor(value,device=device,dtype=dtype)

                lat = read("latCell").rad2deg()
                if (lat.abs() > 90.00001).any():
                    raise ValueError("latCell must be in radians on the sphere")
                mesh = Mesh(lat.clamp(-90,90), read("lonCell").rad2deg(), read("areaCell"), read("zgrid"),
                            read("zz"), read("rho_base"), read("theta_base"), read("fzm"), read("fzp"),
                            read("rdzu"), read("rdzw"), None, None, None, None, None)
                bg = {k:read(k) for k in ("theta","rho","qv","w",PS,*CONDENSATE) if k in d.variables}
            yield block, cls(grid,mesh), bg

    def columns(self, frame, background, *, member=0):
        """Pressure-anchored hydrostatic state with geographic winds on model levels.

        Unlike a whole-mesh analysis, a tile cannot impose a global mass
        constraint. Surface pressure sets the mass of each column here.
        """
        out, east, north, _ = self._analysis(frame,background,member,False,1.)
        return {**out, U:east, V:north}

    def _analysis(self, frame, background, member, conserve_mass, fraction, recompute=False):
        m = self.mesh
        f = self.sample(frame, member)
        for k in (T, Q, U, V):
            if k not in f:
                raise ValueError(f"missing pressure-level field {k}")
        p0 = pressure(background)
        t0 = background["theta"] * (p0/P0)**(RD/CP)
        ps0 = background[PS]
        ps = f.get(PS)
        if ps is None and MSL in f:
            tv = f.get(T2, t0[0]) + .00325*m.z[0]
            ps = f[MSL] * torch.exp(-G*m.z[0]/(RD*tv))
        ps = ps0 if ps is None else ps0 + fraction * (ps-ps0)
        water = sum(background.get(k, 0.) for k in CONDENSATE)
        mass = m.dry_mass(background["rho"]) if conserve_mass else None
        # Fix the taper in the background coordinates. A pressure-dependent
        # binary switch makes the whole analysis jump as a level crosses 50 hPa.
        s = ((p0 - self.levels[0]) / (self.levels[1] - self.levels[0])).clamp(0, 1)
        weight = fraction * s.square() * (3 - 2*s)

        def solve(p):
            t = t0 + weight * (vertical(f[T], self.levels, p) - t0)
            q = vertical(f[Q], self.levels, p).clamp(0, .1)
            qv = background["qv"] + weight * (q/(1-q) - background["qv"])
            thermo = m.balance(t, qv, ps, water, dry_mass=mass)
            return thermo, pressure(thermo)

        p = _apply(recompute, solve, p0)[1]
        thermo, p = _apply(recompute, solve, p)
        east, north = (_apply(recompute, vertical, f[k], self.levels, p) for k in (U, V))
        out = {**background, **thermo}
        if OMEGA in f:
            w = -_apply(recompute, vertical, f[OMEGA], self.levels, p)/(G*thermo["rho"]*(1+thermo["qv"]+water))
            w = m.fzm[1:, None]*w[1:] + m.fzp[1:, None]*w[:-1]
            w0 = background["w"]
            out["w"] = torch.cat((w0[:1], w0[1:-1] + weight[1:]*(w-w0[1:-1]), w0[-1:]))
        for k in (T2, U10, V10, SST, U100, V100):
            if k in f:
                base = background.get(k, f[k])
                out[k] = torch.where(torch.isfinite(f[k]), base + fraction*(f[k]-base), base)
        return out,east,north,weight


class StateMap(ColumnMap):
    """One fixed grid and one Hex mesh. All evaluation is tensor-to-tensor."""

    def __init__(self, grid: WeatherGrid, mesh: Mesh, *, regional=None):
        super().__init__(grid,mesh)
        lat, lon = grid.points()
        lat, lon = lat.to(mesh.lat), lon.to(mesh.lon)
        self.to_grid = Stencil.points(mesh.lat, mesh.lon, lat, lon)
        if regional is None:
            regional = bool((mesh.ring > 0).any())
        if regional:
            near = self.to_grid.index[:, 0]
            dist = (_xyz(lat, lon) - _xyz(mesh.lat[near], mesh.lon[near])).norm(dim=1)
            self.to_grid.valid = (mesh.ring[near] == 0) & (dist * 6371229. < 2 * mesh.area[near].sqrt())
        self.support = self.to_grid.valid.reshape(grid.shape)

    def to_hex(self, frame, background, *, member=0, conserve_mass=True, fraction=1., recompute=False):
        """Insert an AI analysis into an existing cold start, retaining land and unpredicted tracers.

        Use native levels above the highest supplied pressure surface. The first
        hydrostatic solve updates the pressure used by the second interpolation.
        With recompute=True, reverse-mode training replays each vertical
        solve and the edge projection instead of retaining intermediate arrays.
        """
        m = self.mesh
        if isinstance(fraction, (float, int)):
            if not 0 <= fraction <= 1:
                raise ValueError("blend fraction must be in [0, 1]")
            if fraction == 0:
                return dict(background)
        out,east,north,weight = self._analysis(frame, background, member, conserve_mass, fraction, recompute)
        edge = _apply(recompute, m.project, east, north)
        # One-sided edges use their sole physical cell.
        c, d = m.cells.unbind(1)
        wc = weight.index_select(1, torch.where(c >= 0, c, d))
        wd = weight.index_select(1, torch.where(d >= 0, d, c))
        out["u"] = background["u"] + .5*(wc+wd)*(edge-background["u"])
        return out

    def from_hex(self, state, *, parent=None):
        """Return [1,(L,),*grid] fields. Unsupported points take the parent or NaN."""
        m, shape = self.mesh, self.grid.shape
        p = pressure(state)
        target = self.levels[:, None].expand(-1, p.shape[1])
        t = state["theta"] * (p/P0)**(RD/CP)
        qv = state["qv"]
        density = state["rho"] * (1+qv+sum(state.get(k, 0.) for k in CONDENSATE))
        w = .5*(state["w"][:-1] + state["w"][1:])
        east, north = m.reconstruct(state["u"])
        result = {}

        def emit(k, x):
            a = self.to_grid(x).reshape(1, *x.shape[:-1], *shape)
            other = parent[k] if parent is not None and k in parent else torch.nan
            result[k] = torch.where(self.support, a, other)

        for k, x in ((T,t), (Q,qv/(1+qv)), (Z,.5*G*(m.z[1:]+m.z[:-1])), (U,east), (V,north),
                     (OMEGA,-G*density*w)):
            emit(k, vertical(x.flip(0), p.flip(0), target))
        for k in (PS,T2,TD2,U10,V10,SST):
            if k in state:
                emit(k, state[k])
        # Wind at 100 m above local terrain for the quarter-degree layout.
        # Interpolate actual geometric heights, with a constant end extension.
        height = .5*(m.z[1:]+m.z[:-1]) - m.z[0]
        hi = (height < 100.).sum(0, keepdim=True).clamp(1, len(height)-1)
        z0 = height.gather(0,hi-1)
        blend = ((100.-z0)/(height.gather(0,hi)-z0)).clamp(0,1)
        for k, wind in ((U100,east), (V100,north)):
            if k in state:
                emit(k, state[k])
            else:
                lo = wind.gather(0,hi-1)
                emit(k, (lo+blend*(wind.gather(0,hi)-lo))[0])
        if PS in state:
            emit(MSL, state[PS]*torch.exp(G*m.z[0]/(RD*(state.get(T2,t[0])+.00325*m.z[0]))))
        return result
