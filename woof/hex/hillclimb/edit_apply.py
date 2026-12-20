# SPDX-License-Identifier: Apache-2.0
"""Physically balanced state edits to a start file (``woof hex hillclimb edit``; experimental, off by default).

Every edit reads the start file and nothing else, and writes a new start file in which only the fields it moved
differ.  The methods (each written here from the published relations, no outside code):

thermal, moisture
    A temperature change at fixed height, or a vapour change, in a region and pressure layer.  Mass is rebuilt by the
    start's own discrete hydrostatic relation (MPAS-A init_atm case 7's stencil with total water,
    :mod:`woof.hex.init_balance`, :func:`woof.hex.zoom_roster.balanced_columns`) as an increment on the start, each
    column keeping its surface pressure (anchor ``surface``) or its model-top pressure (``top``).  With balance
    ``balanced`` the wind takes the geostrophic increment of the new pressure field on height surfaces
    (v = k x grad p / (rho f); Holton, An Introduction to Dynamic Meteorology, sec. 3.1), f floored at its 10 degree
    value and the increment tapered to zero within 5 degrees of the equator, where no such balance holds.
vortex
    insert: an axisymmetric vortex whose tangential wind V(r) = Vmax (r/R) exp(1 - r/R) (Chan and Williams 1987,
    J. Atmos. Sci. 44, 1257, their b = 1 profile) falls smoothly to zero at the outer radius and above top_hpa; the
    pressure follows from gradient-wind balance on each level, dp/dr = rho (V^2/r + f V), integrated inward from the
    outer radius, and the temperature from the hydrostatic relation of that pressure (a warm core), as in the balanced
    vortices of Rotunno and Emanuel (1987, J. Atmos. Sci. 44, 542) and Nolan et al. (2001, J. Atmos. Sci. 58, 3243).
    remove: the azimuthal-mean tangential wind about the surface-pressure centre (the axisymmetric vortex, as
    Kurihara et al. 1993, Mon. Wea. Rev. 121, 2030 separate it) is taken away with its gradient-wind pressure and
    hydrostatic temperature.  The asymmetric part of the storm stays.
shift
    A feature moved by a displacement field (the region's weight times east_km, north_km), as in feature-alignment
    methods (Hoffman et al. 1995, Mon. Wea. Rev. 123, 2758; Brewster 2003, Mon. Wea. Rev. 131, 480): each column
    takes the increment between the state read at its upstream point and at itself, read on height surfaces so terrain
    is respected; surface pressure is carried to the new terrain height and mass is rebuilt hydrostatically; the wind
    is carried by the rotation that moves its point.  Condensate and number concentrations are left as they were.
sst
    Open water only: sst, skintemp, tmn and a water cell's soil-temperature column move by the region's weight times
    delta_k (as :func:`woof.hex.zoom_roster.lower_boundary_start` does for its offset).
physics
    No state change: the constants' values are written as the forward's parameter file (WOOF_HEX_AD_PARAMS,
    :mod:`woof.hex.mpasphys.ad_params_override`), which the member's forecast is given.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..init_balance import CP, G, P0, RD, RV, cold_pressure
from .edit_geometry import (KM, OMEGA, Geometry, Rows, east_north, move, taper, transport, unit_vectors,
                            vertical_interpolate)
from .edit_spec import (EditRefusal, MODEL_KINDS, canonical_sha256, edit_with_defaults, shift_area_ratio,
                        validate_edit)

CONDENSATE = ("qc", "qr", "qi", "qs", "qg", "qh")
KAPPA = RD / CP
#: The latitude below which the Coriolis parameter is held at its value there, and the band about the equator over
#: which a geostrophic increment falls to zero (no geostrophic balance there).
F_FLOOR_LATITUDE = 10.0
EQUATOR_TAPER = (5.0, 15.0)
#: Fields written when an edit moves them; every other field of the start keeps its bytes.
STATE_FIELDS = ("theta", "qv", "rho", "u", "surface_pressure", "t2m", "q2", "u10", "v10")
SURFACE_FIELDS = ("sst", "skintemp", "tmn", "tslb")
#: A start edit that leaves a column's discrete hydrostatic residual above this many times the start's own largest
#: residual is reported out of balance.  The rebuild is an increment on the start, so a strong edit's second-order
#: terms move the residual by a few per cent (2.7 % for a removed 998 hPa low, 18 Dec 2026); an edit that skips the
#: rebuild (balance "none") moves it by orders of magnitude.
HYDROSTATIC_RATIO = 1.1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _stats(values: np.ndarray) -> dict[str, float]:
    v = np.asarray(values, np.float64)
    if v.size == 0:
        return {"min": None, "max": None, "mean": None}
    return {"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean())}


def _delta(before: np.ndarray, after: np.ndarray, scale: float = 1.0) -> dict[str, Any]:
    d = (np.asarray(after, np.float64) - np.asarray(before, np.float64)) * scale
    moved = d != 0
    return {"points_changed": int(np.count_nonzero(moved)),
            "min": float(d.min()) if d.size else 0.0, "max": float(d.max()) if d.size else 0.0,
            "max_abs": float(np.abs(d).max()) if d.size else 0.0,
            "rms_where_changed": float(np.sqrt(np.mean(d[moved] ** 2))) if np.any(moved) else 0.0}


class StartState:
    """A start file's state, read once, edited in memory, written once."""

    def __init__(self, path: Path | str, grid: Path | str | None = None):
        """``path``: the state file (a start, or a background a forecast wrote).  ``grid``: a start on the same mesh
        and vertical grid, read for whatever the state file does not carry (mesh, heights, base state)."""
        from contextlib import ExitStack
        from netCDF4 import Dataset
        from ..netcdf_lock import NETCDF
        self.path = Path(path)
        with NETCDF, ExitStack() as stack:
            ds = stack.enter_context(Dataset(self.path))
            gs = stack.enter_context(Dataset(grid)) if grid is not None and Path(grid) != self.path else ds
            whole = all(n in ds.variables for n in ("latCell", "zgrid", "cellsOnEdge", "coeffs_reconstruct"))
            self.geom = Geometry.from_dataset(ds if whole else gs)

            def read(name, dtype=np.float64):
                source = ds if name in ds.variables else gs
                v = source[name]
                v.set_auto_maskandscale(False)
                a = np.asarray(v[...])
                a = a[0] if v.dimensions and v.dimensions[0] == "Time" else a
                return a.astype(dtype)

            self.has = set(ds.variables)
            self.theta, self.qv, self.rho = read("theta"), read("qv"), read("rho")
            self.zz, self.rho_base, self.theta_base = read("zz"), read("rho_base"), read("theta_base")
            self.condensate = sum((read(n) for n in CONDENSATE if n in ds.variables), np.zeros_like(self.qv))
            self.stencil = {n: read(n) for n in ("fzm", "fzp", "rdzu")}
            self.rdzw0 = float(read("rdzw")[0])
            self.ps = read("surface_pressure")
            self.u = read("u")
            self.ter = read("ter") if "ter" in ds.variables or "ter" in gs.variables else self.geom.zgrid[:, 0].copy()
            self.surface = {n: read(n) for n in (*SURFACE_FIELDS, "t2m", "q2", "u10", "v10")
                            if n in ds.variables}
            self.landmask = (read("landmask", np.int64) if "landmask" in ds.variables or "landmask" in gs.variables
                             else None)
            ice = np.zeros(self.qv.shape[0], bool)
            for name in ("xice", "seaice"):
                if name in ds.variables:
                    ice |= read(name) > 0.5
            self.ice = ice
            start = getattr(ds, "config_start_time", None)
            self.start_time = str(start) if start is not None else None
            self.sphere_radius = self.geom.radius
        self.p = cold_pressure(self.rho, self.theta, self.qv)
        self.original = {"theta": self.theta.copy(), "qv": self.qv.copy(), "rho": self.rho.copy(),
                         "u": self.u.copy(), "surface_pressure": self.ps.copy(), "p": self.p.copy(),
                         **{n: v.copy() for n, v in self.surface.items()}}
        self.written: set[str] = set()
        self.cells_changed = np.zeros(self.qv.shape[0], bool)
        self.sea_patch: np.ndarray | None = None

    # -------------------------------------------------------------- thermodynamics
    def exner(self, p: np.ndarray) -> np.ndarray:
        return (p / P0) ** KAPPA

    def temperature(self, cells=slice(None)) -> np.ndarray:
        return self.theta[cells] * self.exner(self.p[cells])

    def density_temperature(self, cells, temperature=None, pressure=None) -> np.ndarray:
        t = self.temperature(cells) if temperature is None else temperature
        return t * (1.0 + RV / RD * self.qv[cells]) / (1.0 + self.qv[cells] + self.condensate[cells])

    def total_density(self, cells=slice(None)) -> np.ndarray:
        return self.rho[cells] * (1.0 + self.qv[cells] + self.condensate[cells])

    def _columns(self, cells, theta, qv, p_top):
        from ..zoom_roster import balanced_columns
        return balanced_columns(theta=theta, qv=qv, condensate=self.condensate[cells], zz=self.zz[cells],
                                rho_base=self.rho_base[cells], theta_base=self.theta_base[cells],
                                rdzw0=self.rdzw0, p_top=p_top, **self.stencil)

    def rebuild(self, cells: np.ndarray, theta1: np.ndarray, qv1: np.ndarray, *, anchor: str,
                ps_target: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(dry density, pressure, surface pressure) of ``cells`` with the new theta and vapour, in the start's
        discrete hydrostatic balance, as an increment on the start (a column given back its own theta and vapour
        gets back its own bytes).  anchor ``surface`` holds each column's surface pressure, or ``ps_target`` when
        given; ``top`` holds the model-top pressure."""
        theta0, qv0, p0 = self.theta[cells], self.qv[cells], self.p[cells]
        rho0, ps0 = self.rho[cells], self.ps[cells]
        top0 = p0[:, -1].copy()
        b_rho, b_p, b_ps = self._columns(cells, theta0, qv0, top0)
        target = ps0 if ps_target is None else ps_target
        top = top0.copy()
        previous = None
        for _ in range(12):
            n_rho, n_p, n_ps = self._columns(cells, theta1, qv1, top)
            if anchor == "top" and ps_target is None:
                break
            new_ps = ps0 + (n_ps - b_ps)
            miss = target - new_ps
            if np.max(np.abs(miss)) < 0.01:
                break
            # Secant on each column's top pressure (the first step guesses d ps / d p_top = ps / p_top).
            slope = new_ps / top
            if previous is not None:
                d_top, d_ps = top - previous[0], new_ps - previous[1]
                usable = np.abs(d_top) > 1e-9
                slope = np.where(usable, d_ps / np.where(usable, d_top, 1.0), slope)
                slope = np.where(slope > 0, slope, new_ps / top)
            previous = (top.copy(), new_ps.copy())
            top = top + miss / slope
        return rho0 + (n_rho - b_rho), p0 + (n_p - b_p), ps0 + (n_ps - b_ps)

    def set_thermo(self, cells: np.ndarray, t_target: np.ndarray, qv1: np.ndarray, *, balance: str, anchor: str,
                   ps_target: np.ndarray | None = None, geostrophic: bool | None = None) -> dict[str, Any]:
        """Give ``cells`` the temperature ``t_target`` (at their heights) and vapour ``qv1``, balanced as asked;
        returns what the balance did."""
        record: dict[str, Any] = {"balance": balance, "anchor": anchor if balance != "none" else None}
        if cells.size == 0:
            return record
        p_old = self.p[cells].copy()
        if balance == "none":
            theta1 = t_target / self.exner(p_old)
            self.theta[cells], self.qv[cells] = theta1, qv1
            self.p[cells] = cold_pressure(self.rho[cells], theta1, qv1)
            self.written.update({"theta", "qv"})
            self.cells_changed[cells] = True
            record["note"] = "theta and vapour written alone; dry density kept, so pressure follows the equation of state"
            return record
        # The target is a temperature at fixed height: theta is read through the rebuilt pressure, and the pair is
        # iterated until the temperature the rebuilt column holds is within 0.005 K of the target.
        theta1 = t_target / self.exner(p_old)
        iterations = 0
        for iterations in range(1, 13):
            rho1, p1, ps1 = self.rebuild(cells, theta1, qv1, anchor=anchor, ps_target=ps_target)
            if np.max(np.abs(theta1 * self.exner(p1) - t_target)) < 0.005:
                break
            theta1 = t_target / self.exner(p1)
        record["theta_pressure_iterations"] = iterations
        dp = p1 - p_old
        self.theta[cells], self.qv[cells], self.rho[cells], self.p[cells], self.ps[cells] = theta1, qv1, rho1, p1, ps1
        self.written.update({"theta", "qv", "rho", "surface_pressure"})
        self.cells_changed[cells] = True
        realised = self.temperature(cells) - t_target
        record.update({"temperature_after_rebuild_minus_target_max_abs_K": float(np.abs(realised).max()),
                       "pressure_change_hpa": _delta(p_old, p1, 0.01),
                       "surface_pressure_change_hpa": _delta(self.original["surface_pressure"][cells], ps1, 0.01)})
        if (balance == "balanced") if geostrophic is None else geostrophic:
            record["geostrophic_wind"] = self.geostrophic_increment(cells, dp)
        return record

    def geostrophic_increment(self, cells: np.ndarray, dp: np.ndarray) -> dict[str, Any]:
        """Add to the edge wind the geostrophic wind of the pressure change ``dp`` (cells, levels) on heights."""
        geom = self.geom
        n = self.qv.shape[0]
        around = geom.ring(cells, 1)
        full = Rows(n, cells, dp)
        zs = geom.z_mid[around]
        dfdz = Rows(n, around, np.gradient(full[around], axis=1) / np.gradient(zs, axis=1))
        gx, gy = geom.gradient_on_heights(around, full, dfdz)
        lat = np.degrees(np.arcsin(np.clip(geom.cell_xyz[around, 2], -1.0, 1.0)))
        f = 2.0 * OMEGA * np.sin(np.radians(lat))
        floor = 2.0 * OMEGA * math.sin(math.radians(F_FLOOR_LATITUDE))
        f_eff = np.where(lat >= 0, 1.0, -1.0) * np.maximum(np.abs(f), floor)
        lo, hi = EQUATOR_TAPER
        weight = np.clip((np.abs(lat) - lo) / (hi - lo), 0.0, 1.0)
        weight = np.sin(0.5 * math.pi * weight) ** 2
        density = self.total_density(around)
        scale = (weight / f_eff)[:, None] / density
        ue, vn = -gy * scale, gx * scale
        edges, du = geom.cell_vectors_to_edges(around, ue, vn)
        self.u[edges] += du
        self.written.add("u")
        self._move_10m(around, ue[:, 0], vn[:, 0])
        speed = np.hypot(ue, vn)
        return {"edges": int(edges.size), "max_speed_ms": float(speed.max()) if speed.size else 0.0,
                "max_edge_change_ms": float(np.abs(du).max()) if du.size else 0.0,
                "f_floor_latitude_deg": F_FLOOR_LATITUDE, "equator_taper_deg": list(EQUATOR_TAPER)}

    def _move_10m(self, cells, east_v, north_v):
        if np.size(cells) == 0:
            return
        if "u10" in self.surface and "v10" in self.surface:
            self.surface["u10"][cells] += east_v
            self.surface["v10"][cells] += north_v
            self.written.update({"u10", "v10"})

    def move_2m(self, cells, t_before, t_after, qv_before, qv_after):
        if np.size(cells) == 0:
            return
        if "t2m" in self.surface:
            self.surface["t2m"][cells] += (t_after - t_before)[:, 0]
            self.written.add("t2m")
        if "q2" in self.surface:
            ratio = np.divide(qv_after[:, 0], qv_before[:, 0], out=np.ones_like(qv_before[:, 0]),
                              where=qv_before[:, 0] > 0)
            self.surface["q2"][cells] *= ratio
            self.written.add("q2")

    # -------------------------------------------------------------- write
    def write(self, out: Path) -> list[str]:
        """Copy the start to ``out`` and write the moved fields into the copy; returns the fields written."""
        from netCDF4 import Dataset
        from ..netcdf_lock import NETCDF
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        pending = out.with_name(out.name + ".part")
        shutil.copyfile(self.path, pending)
        values = {"theta": self.theta, "qv": self.qv, "rho": self.rho, "u": self.u,
                  "surface_pressure": self.ps, **self.surface}
        written = sorted(name for name in self.written if name in values and name in self.has)
        with NETCDF, Dataset(pending, "r+") as ds:
            for name in written:
                v = ds[name]
                v.set_auto_maskandscale(False)
                data = np.asarray(values[name]).astype(v.dtype)
                if v.dimensions and v.dimensions[0] == "Time":
                    v[0, ...] = data
                else:
                    v[...] = data
            ds.setncattr("hillclimb_edits", "state edits by woof hex hillclimb edit (experimental)")
        pending.replace(out)
        return written


# ------------------------------------------------------------------------------------------------ helpers
def saturation_qv(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    from ..zoom_roster import saturation_qv as qsat
    return qsat(p, t)


def layer_weight(p_pa: np.ndarray, layer: Mapping[str, Any] | None) -> np.ndarray:
    if layer is None:
        return np.ones_like(p_pa)
    p = p_pa / 100.0
    bottom, top, width = float(layer["bottom_hpa"]), float(layer["top_hpa"]), float(layer.get("taper_hpa", 50.0))
    below = taper(p - bottom, 0.0, width)
    above = taper(top - p, 0.0, width)
    return np.where(p > bottom, below, np.where(p < top, above, 1.0))


def _footprint(weight: np.ndarray) -> np.ndarray:
    return np.flatnonzero(weight > 0)


def delta_temperature_from_pressure(state: StartState, cells: np.ndarray, dp: np.ndarray) -> np.ndarray:
    """The temperature change at fixed height that makes the pressure change ``dp`` hydrostatic: the density
    temperature of each layer between levels, -g dz / (R ln(p_upper / p_lower)), before and after, put back on the
    levels as the mean of the layers each level bounds."""
    z = state.geom.z_mid[cells]
    p0 = state.p[cells]
    p1 = p0 + dp
    dz = np.diff(z, axis=1)
    t_rho0 = -G * dz / (RD * np.log(p0[:, 1:] / p0[:, :-1]))
    t_rho1 = -G * dz / (RD * np.log(p1[:, 1:] / p1[:, :-1]))
    d_layer = t_rho1 - t_rho0
    d_level = np.empty_like(p0)
    d_level[:, 1:-1] = 0.5 * (d_layer[:, 1:] + d_layer[:, :-1])
    d_level[:, 0], d_level[:, -1] = d_layer[:, 0], d_layer[:, -1]
    t0 = state.temperature(cells)
    return d_level * t0 / state.density_temperature(cells)


def gradient_wind_pressure(radii: np.ndarray, speed: np.ndarray, density: float, f: float) -> np.ndarray:
    """p'(r) of an axisymmetric vortex in gradient-wind balance, dp/dr = rho (V^2/r + |f| V) with V positive
    cyclonic, zero at the last radius: the integral from r outward, by the trapezoid rule."""
    r = np.asarray(radii, np.float64)
    v = np.asarray(speed, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(r > 0, v * v / np.where(r > 0, r, 1.0), 0.0) + abs(f) * v
    integrand = density * term
    steps = 0.5 * (integrand[1:] + integrand[:-1]) * np.diff(r)
    outward = np.concatenate([np.cumsum(steps[::-1])[::-1], [0.0]])
    return -outward


def _vertical_profile(state: StartState, cells: np.ndarray, top_hpa: float) -> np.ndarray:
    """A level-by-level weight falling from 1 at the surface to 0 at ``top_hpa`` as cos squared of the pressure depth
    (level-mean pressures over ``cells``): the wind of a vortex weakens through its depth, so its warm core spreads
    through the column instead of sitting in one layer under the top."""
    p_level = state.p[cells].mean(axis=0) / 100.0
    p_surface = state.ps[cells].mean() / 100.0
    sigma = np.clip((p_surface - p_level) / max(p_surface - top_hpa, 1.0), 0.0, 1.0)
    return np.where(sigma >= 1.0, 0.0, np.cos(0.5 * math.pi * sigma) ** 2)


def _tangential(xyz: np.ndarray, centre: np.ndarray, sign: float) -> np.ndarray:
    """Unit cyclonic tangential direction at ``xyz`` about ``centre`` (counterclockwise in the north)."""
    towards = centre[None, :] - np.sum(centre[None, :] * xyz, axis=1, keepdims=True) * xyz
    norm = np.linalg.norm(towards, axis=1, keepdims=True)
    outward = -np.where(norm > 1e-15, towards / np.where(norm > 1e-15, norm, 1.0), 0.0)
    return sign * np.cross(xyz, outward)


# ------------------------------------------------------------------------------------------------ the edits
def edit_thermal(state: StartState, edit: Mapping[str, Any]) -> dict[str, Any]:
    weight = state.geom.region_weight(edit["region"])
    cells = _footprint(weight)
    t0 = state.temperature(cells)
    dt = float(edit["delta_t_k"]) * weight[cells, None] * layer_weight(state.p[cells], edit["layer"])
    moved = np.any(dt != 0, axis=1)
    cells, t0, dt = cells[moved], t0[moved], dt[moved]
    qv = state.qv[cells].copy()
    record = state.set_thermo(cells, t0 + dt, qv, balance=edit["balance"], anchor=edit["anchor"])
    state.move_2m(cells, t0, state.temperature(cells), qv, state.qv[cells])
    return {"cells": cells, "balance": record,
            "temperature_change_K": _delta(t0, state.temperature(cells))}


def edit_moisture(state: StartState, edit: Mapping[str, Any]) -> dict[str, Any]:
    weight = state.geom.region_weight(edit["region"])
    cells = _footprint(weight)
    t0 = state.temperature(cells)
    p0 = state.p[cells]
    qv0 = state.qv[cells].copy()
    wl = weight[cells, None] * layer_weight(p0, edit["layer"])
    qsat = saturation_qv(p0, t0)
    if "scale" in edit:
        qv1 = qv0 * float(edit["scale"]) ** wl
    elif "delta_rh" in edit:
        qv1 = qv0 + float(edit["delta_rh"]) * qsat * wl
    else:
        qv1 = qv0 + float(edit["delta_g_per_kg"]) / 1000.0 * wl
    raw = np.maximum(qv1, 0.0)
    ceiling = np.maximum(float(edit["max_rh"]) * qsat, qv0)
    qv1 = np.minimum(raw, ceiling)
    clipped = int(np.count_nonzero(qv1 != raw))
    moved = np.any(qv1 != qv0, axis=1)
    cells, t0, qv0, qv1, p0 = cells[moved], t0[moved], qv0[moved], qv1[moved], p0[moved]
    record = state.set_thermo(cells, t0, qv1, balance=edit["balance"], anchor=edit["anchor"])
    state.move_2m(cells, t0, state.temperature(cells), qv0, qv1)
    dz = np.diff(state.geom.zgrid[cells], axis=1)
    column = np.sum((qv1 - qv0) * state.rho[cells] * dz, axis=1)
    return {"cells": cells, "balance": record, "vapour_change_g_per_kg": _delta(qv0, qv1, 1000.0),
            "points_held_at_ceiling_or_zero": clipped,
            "column_vapour_change_kg_per_m2": _stats(column), "relative_humidity_ceiling": float(edit["max_rh"])}


def _vortex_apply(state: StartState, cells: np.ndarray, edges: np.ndarray, centre: np.ndarray, sign: float,
                  radii: np.ndarray, speed_levels: np.ndarray, r_cells: np.ndarray, r_edges: np.ndarray,
                  lat_c: float) -> dict[str, Any]:
    """Insert the axisymmetric vortex speed_levels[k, i] (positive cyclonic) on the radii grid: its gradient-wind
    pressure, its hydrostatic temperature and its wind."""
    geom = state.geom
    levels = state.qv.shape[1]
    f = 2.0 * OMEGA * math.sin(math.radians(lat_c))
    density = state.total_density(cells).mean(axis=0)
    dp = np.zeros((cells.size, levels))
    for k in range(levels):
        if not np.any(speed_levels[k]):
            continue
        profile = gradient_wind_pressure(radii, speed_levels[k], float(density[k]), f)
        dp[:, k] = np.interp(r_cells, radii, profile)
    t0 = state.temperature(cells)
    qv = state.qv[cells].copy()
    dt = delta_temperature_from_pressure(state, cells, dp)
    p_low = state.p[cells, 0]
    ps_target = state.ps[cells] + dp[:, 0] * state.ps[cells] / p_low
    record = state.set_thermo(cells, t0 + dt, qv, balance="hydrostatic", anchor="surface", ps_target=ps_target,
                              geostrophic=False)
    achieved = state.p[cells] - state.original["p"][cells]
    # The wind: the vortex's own tangential wind, in gradient-wind balance with the pressure above by construction.
    tangential = _tangential(geom.edge_xyz[edges], centre, sign)
    along = np.einsum("ek,ek->e", tangential, geom.edge_normals[edges])
    speed_e = np.stack([np.interp(r_edges, radii, speed_levels[k]) for k in range(levels)], axis=1)
    du = speed_e * along[:, None]
    state.u[edges] += du
    state.written.add("u")
    tc = _tangential(geom.cell_xyz[cells], centre, sign)
    e_c, n_c = east_north(geom.cell_xyz[cells])
    s0 = np.interp(r_cells, radii, speed_levels[0])
    state._move_10m(cells, s0 * np.einsum("ck,ck->c", tc, e_c), s0 * np.einsum("ck,ck->c", tc, n_c))
    state.move_2m(cells, t0, state.temperature(cells), qv, qv)
    record.update({"gradient_wind_pressure_hpa": {"min": float(dp.min() / 100.0), "max": float(dp.max() / 100.0)},
                   "rebuilt_pressure_minus_gradient_wind_max_abs_hpa": float(np.abs(achieved - dp).max() / 100.0),
                   "edge_wind_change_max_abs_ms": float(np.abs(du).max()) if du.size else 0.0,
                   "warm_core_K": _delta(t0, state.temperature(cells))})
    return record


def _vortex_grid(outer_m: float, spacing_m: float) -> np.ndarray:
    return np.linspace(0.0, outer_m, int(max(200, math.ceil(outer_m / max(spacing_m, 500.0)))) + 1)


def edit_vortex(state: StartState, edit: Mapping[str, Any]) -> dict[str, Any]:
    geom = state.geom
    outer = float(edit["outer_radius_km"]) * KM
    lat, lon = float(edit["lat"]), float(edit["lon"])
    found = None
    if edit["action"] == "remove":
        lat, lon, found = _find_centre(state, lat, lon, float(edit["search_km"]) * KM)
    centre = unit_vectors(math.radians(lat), math.radians(lon))
    sign = 1.0 if lat >= 0 else -1.0
    r_cells_all = geom.distance_m(geom.cell_xyz, lat, lon)
    cells = np.flatnonzero(r_cells_all < outer)
    r_cells = r_cells_all[cells]
    r_edges_all = geom.distance_m(geom.edge_xyz, lat, lon)
    edges = np.flatnonzero(r_edges_all < outer)
    r_edges = r_edges_all[edges]
    radii = _vortex_grid(outer, 1000.0)
    outer_taper = taper(radii, 0.7 * outer, 0.3 * outer)
    vertical = _vertical_profile(state, cells, float(edit["top_hpa"]))
    if edit["action"] == "insert":
        rm = float(edit["radius_km"]) * KM
        shape = (radii / rm) * np.exp(1.0 - radii / rm) * outer_taper
        speed = float(edit["vmax_ms"]) * vertical[:, None] * shape[None, :]
        removed = None
    else:
        mean, bins = _azimuthal_mean(state, cells, r_cells, centre, sign, outer)
        profile = np.stack([np.interp(radii, bins, mean[k]) for k in range(mean.shape[0])])
        speed = -(profile * outer_taper[None, :] * vertical[:, None])
        removed = {"centre_found": {"lat": lat, "lon": lon, **found},
                   "removed_tangential_wind_max_ms": float(-speed.min()) if speed.size else 0.0,
                   "removed_at_radius_km": float(radii[np.unravel_index(np.argmin(speed), speed.shape)[1]] / KM)}
    record = _vortex_apply(state, cells, edges, centre, sign, radii, speed, r_cells, r_edges, lat)
    out = {"cells": cells, "balance": record, "centre": {"lat": lat, "lon": lon},
           "surface_pressure_change_hpa": _delta(state.original["surface_pressure"][cells], state.ps[cells], 0.01),
           "peak_tangential_wind_ms": float(np.abs(speed).max())}
    if removed:
        out["removed"] = removed
    return out


def _sea_level_pressure(state: StartState, cells: np.ndarray) -> np.ndarray:
    """A sea-level pressure for finding a centre: the surface pressure carried down the terrain height with the
    lowest level's density temperature plus a 6.5 K/km lapse to mid-way."""
    t_rho = state.density_temperature(cells)[:, 0] + 0.0065 * 0.5 * state.ter[cells]
    return state.ps[cells] * np.exp(G * state.ter[cells] / (RD * t_rho))


def _find_centre(state: StartState, lat: float, lon: float, search_m: float) -> tuple[float, float, dict]:
    geom = state.geom
    near = np.flatnonzero(geom.distance_m(geom.cell_xyz, lat, lon) <= max(search_m, geom.dc_mean_m))
    slp = _sea_level_pressure(state, near)
    best = near[int(np.argmin(slp))]
    blat, blon = geom.lat_lon_deg(geom.cell_xyz[best])
    return float(blat), float(blon), {"sea_level_pressure_hpa": float(slp.min() / 100.0),
                                      "moved_km": float(geom.distance_m(geom.cell_xyz[best][None], lat, lon)[0] / KM)}


def _azimuthal_mean(state: StartState, cells: np.ndarray, r_cells: np.ndarray, centre: np.ndarray, sign: float,
                    outer: float) -> tuple[np.ndarray, np.ndarray]:
    """The azimuthal-mean cyclonic tangential wind (levels, bins) about ``centre`` in rings half a cell wide."""
    geom = state.geom
    wind = geom.reconstruct_cells(cells, state.u)                      # (n, L, 3)
    tangential = _tangential(geom.cell_xyz[cells], centre, sign)        # (n, 3)
    vt = np.einsum("nlk,nk->ln", wind, tangential)                     # (L, n)
    width = 0.5 * geom.dc_mean_m
    nbins = int(math.ceil(outer / width))
    index = np.minimum((r_cells / width).astype(np.int64), nbins - 1)
    counts = np.bincount(index, minlength=nbins).astype(np.float64)
    sums = np.stack([np.bincount(index, weights=vt[k], minlength=nbins) for k in range(vt.shape[0])])
    centres = (np.arange(nbins) + 0.5) * width
    have = counts > 0
    mean = np.zeros_like(sums)
    for k in range(sums.shape[0]):
        if np.any(have):
            mean[k] = np.interp(centres, centres[have], sums[k, have] / counts[have])
    mean = np.concatenate([np.zeros((mean.shape[0], 1)), mean], axis=1)
    radii = np.concatenate([[0.0], centres])
    kernel = np.array([0.25, 0.5, 0.25])
    smooth = np.stack([np.convolve(np.pad(row, 1, mode="edge"), kernel, mode="valid") for row in mean])
    smooth[:, 0] = 0.0
    return smooth, radii


def _interp_op(state: StartState, points: np.ndarray):
    return state.geom.horizontal_weights(points, k=4)


def _read_columns(state: StartState, op, field: np.ndarray, z_target: np.ndarray, *, below: str,
                  tv0: np.ndarray | None = None) -> np.ndarray:
    idx, w = op
    z = state.geom.z_mid
    out = np.zeros(z_target.shape)
    for m in range(idx.shape[1]):
        cols = idx[:, m]
        out += w[:, m, None] * vertical_interpolate(z[cols], field[cols], z_target, below=below,
                                                    tv0=None if tv0 is None else tv0[cols])
    return out


def edit_shift(state: StartState, edit: Mapping[str, Any]) -> dict[str, Any]:
    geom = state.geom
    east_m, north_m = float(edit["east_km"]) * KM, float(edit["north_km"]) * KM
    weight = geom.region_weight(edit["region"])
    cells = _footprint(weight)
    here = geom.cell_xyz[cells]
    upstream = move(here, -east_m * weight[cells], -north_m * weight[cells], geom.radius)
    op_here, op_up = _interp_op(state, here), _interp_op(state, upstream)
    z = geom.z_mid[cells]
    t_all = state.temperature()
    lnp = np.log(state.p)
    t_rho0 = state.density_temperature(slice(None))[:, 0]
    d_t = (_read_columns(state, op_up, t_all, z, below="lapse")
           - _read_columns(state, op_here, t_all, z, below="lapse"))
    d_q = (_read_columns(state, op_up, state.qv, z, below="hold")
           - _read_columns(state, op_here, state.qv, z, below="hold"))
    z_sfc = geom.zgrid[cells, :1]
    d_lnps = (_read_columns(state, op_up, lnp, z_sfc, below="lnp", tv0=t_rho0)
              - _read_columns(state, op_here, lnp, z_sfc, below="lnp", tv0=t_rho0))[:, 0]
    layer = edit.get("layer")
    if layer is not None:
        lw = layer_weight(state.p[cells], layer)
        d_t, d_q = d_t * lw, d_q * lw
        ps_target = None
    else:
        ps_target = state.ps[cells] * np.exp(d_lnps)
    t0, qv0 = state.temperature(cells), state.qv[cells].copy()
    qsat = saturation_qv(state.p[cells], t0 + d_t)
    qv1 = np.minimum(np.maximum(qv0 + d_q, 0.0), np.maximum(qsat, qv0))
    # A layer moved alone keeps the column below it, so the moved wind no longer matches the pressure the layer now
    # sits on: its wind is the geostrophic wind of the rebuilt pressure change instead.  THE BREAKAGE THIS PREVENTS
    # (5-day 60 km edit proof, 18 Dec 2026): a 600-200 hPa trough moved 300 km with its own wind jolted its first
    # hour, 7.69 hPa/h more mean |dps/dt| over its cells than the control (5.3 times), where the warm layer, the dry
    # feed and the vortex added 0.05 to 0.38.  A whole column keeps its own wind: its pressure moves with it.
    record = state.set_thermo(cells, t0 + d_t, qv1, balance="hydrostatic", anchor="surface", ps_target=ps_target,
                              geostrophic=layer is not None)
    state.move_2m(cells, t0, state.temperature(cells), qv0, qv1)
    if layer is not None:
        moved_km = np.hypot(east_m, north_m) * weight[cells] / KM
        return {"cells": cells, "balance": record, "displacement_km": {"east": east_m / KM, "north": north_m / KM,
                                                                      "largest": float(moved_km.max())},
                "smallest_area_ratio": shift_area_ratio(edit),
                "wind": "the geostrophic wind of the rebuilt pressure change (a layer moved alone)",
                "temperature_change_K": _delta(t0, state.temperature(cells)),
                "vapour_change_g_per_kg": _delta(qv0, qv1, 1000.0),
                "left_as_they_were": "condensate and number concentrations"}
    # The wind: each edge takes the increment of the wind carried from its upstream point.
    edge_weight = geom.region_weight(edit["region"], geom.edge_xyz)
    edges = np.flatnonzero(edge_weight > 0)
    ex = geom.edge_xyz[edges]
    eup = move(ex, -east_m * edge_weight[edges], -north_m * edge_weight[edges], geom.radius)
    ce = geom.cells_on_edge[edges]
    z_e = 0.5 * (geom.z_mid[ce[:, 0]] + geom.z_mid[ce[:, 1]])
    op_e_here, op_e_up = _interp_op(state, ex), _interp_op(state, eup)
    source_cells = np.unique(np.concatenate([op_e_here[0].ravel(), op_e_up[0].ravel()]))
    vectors = np.zeros((state.qv.shape[0], state.qv.shape[1], 3))
    vectors[source_cells] = geom.reconstruct_cells(source_cells, state.u)
    v_here = np.stack([_read_columns(state, op_e_here, vectors[..., c], z_e, below="hold") for c in range(3)], -1)
    v_up = np.stack([_read_columns(state, op_e_up, vectors[..., c], z_e, below="hold") for c in range(3)], -1)
    v_up = transport(v_up, eup, ex)
    du = np.einsum("elk,ek->el", v_up - v_here, geom.edge_normals[edges])
    state.u[edges] += du
    state.written.add("u")
    moved_km = np.hypot(east_m, north_m) * weight[cells] / KM
    return {"cells": cells, "_moved": (cells, upstream), "balance": record,
            "displacement_km": {"east": east_m / KM, "north": north_m / KM, "largest": float(moved_km.max())},
            "smallest_area_ratio": shift_area_ratio(edit),
            "temperature_change_K": _delta(t0, state.temperature(cells)),
            "vapour_change_g_per_kg": _delta(qv0, qv1, 1000.0),
            "edge_wind_change_ms": _delta(np.zeros_like(du), du), "wind": "carried with its column",
            "left_as_they_were": "condensate and number concentrations"}


def _layer_mass(state: StartState, cells: np.ndarray, *, before: bool = False) -> np.ndarray:
    """Each layer's mass per unit area (kg/m2) in ``cells``: total density times the layer's depth."""
    dz = np.diff(state.geom.zgrid[cells], axis=1)
    if before:
        o = state.original
        rho = o["rho"][cells] * (1.0 + o["qv"][cells] + state.condensate[cells])
    else:
        rho = state.total_density(cells)
    return rho * dz


def _net_outflow(state: StartState, cells: np.ndarray, flux: np.ndarray, edge_slot: np.ndarray) -> np.ndarray:
    """Each cell's net outflow (kg/s) of the column flux ``flux`` given at edges, ``edge_slot`` mapping an edge to
    its place in ``flux`` (-1: no flux)."""
    geom = state.geom
    eoc = geom.edges_on_cell[cells]
    valid = eoc >= 0
    e = np.where(valid, eoc, 0)
    slot = edge_slot[e]
    sign = np.where(geom.cells_on_edge[e, 0] == cells[:, None], 1.0, -1.0)
    return np.sum(np.where(valid & (slot >= 0), sign * flux[np.maximum(slot, 0)], 0.0), axis=1)


def hold_column_mass(state: StartState, u_before: np.ndarray, cells: np.ndarray,
                     moved: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, Any]:
    """Keep the column's mass divergence where it was, so an edit's wind does not start its forecast by moving air
    in or out of whole columns.

    The surface pressure tendency of the first step is -g times the divergence of the column's horizontal mass flux.
    An edit's balanced wind (geostrophic on a sphere, or a moved column squeezed by its taper) and its new density
    change that divergence; a gravity wave carries the difference away in the first hour and the balance check sees
    it as a jolt.  The change is removed by the gradient of one potential chi over the cells it reaches and a ring
    round them, weighted in the vertical as the wind change is: L chi = (target) - (net outflow now), L the mesh's
    Laplacian weighted by the column mass the correction moves, chi = 0 at one cell (the residual sums to zero over
    the cells, so the pinned row holds by itself).  The target is the start's own net outflow; for a column moved
    whole (``moved``: its cells and their upstream points) it is the start's net outflow per area read upstream.
    The balanced, rotational part of the wind is untouched.  THE BREAKAGE THIS PREVENTS (60 km gfs_v17, 18 Dec 2026):
    a trough layer moved 300 km with its geostrophic wind implied 6.9 hPa/h mean, 94 hPa/h at most, on its first
    step and jolted its first hour (1.7 hPa/h more than the control's)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    geom = state.geom
    if geom.dv_edge is None or geom.area_cell is None:
        return {"held": False, "note": "the start carries no dvEdge or areaCell"}
    began = time.monotonic()
    n_cells = geom.n_cells
    around = geom.ring(np.asarray(cells, np.int64), 2)
    edges = geom.edges_of(around)
    du = state.u[edges] - u_before[edges]
    changed = np.any(du != 0.0, axis=1)
    domain = geom.ring(np.union1d(around, np.unique(geom.cells_on_edge[edges[changed]])), 1)
    inside = np.zeros(n_cells, bool)
    inside[domain] = True
    all_edges = geom.edges_of(domain)
    coe = geom.cells_on_edge[all_edges]
    internal = all_edges[inside[coe[:, 0]] & inside[coe[:, 1]]]
    ce = geom.cells_on_edge[internal]
    mass_cells = np.unique(ce)
    slot_cell = np.full(n_cells, -1, np.int64)
    slot_cell[mass_cells] = np.arange(mass_cells.size)
    m_new = _layer_mass(state, mass_cells)
    m_old = _layer_mass(state, mass_cells, before=True)
    a0, a1 = slot_cell[ce[:, 0]], slot_cell[ce[:, 1]]
    me_new, me_old = 0.5 * (m_new[a0] + m_new[a1]), 0.5 * (m_old[a0] + m_old[a1])
    dv = geom.dv_edge[internal]
    flux_new = np.sum(me_new * state.u[internal], axis=1) * dv
    flux_old = np.sum(me_old * u_before[internal], axis=1) * dv
    edge_slot = np.full(geom.cells_on_edge.shape[0], -1, np.int64)
    edge_slot[internal] = np.arange(internal.size)
    # The cells on the domain's rim also have edges outside it; those carry no change and cancel in new - old.
    out_new = _net_outflow(state, domain, flux_new, edge_slot)
    out_old = _net_outflow(state, domain, flux_old, edge_slot)
    target = out_old.copy()
    area = geom.area_cell[domain]
    if moved is not None:
        moved_cells, upstream = moved
        idx, w = geom.horizontal_weights(upstream, k=4)
        # the start's own column divergence (per area) at the upstream points, from every edge of their cells
        source = np.unique(idx)
        src_edges = geom.edges_of(source)
        sc = geom.cells_on_edge[src_edges]
        ring = np.unique(sc[sc >= 0])
        slot_src = np.full(n_cells, -1, np.int64)
        slot_src[ring] = np.arange(ring.size)
        m_src = _layer_mass(state, ring, before=True)
        ok = (sc[:, 0] >= 0) & (sc[:, 1] >= 0)
        me_src = np.zeros((src_edges.size, m_src.shape[1]))
        me_src[ok] = 0.5 * (m_src[slot_src[sc[ok, 0]]] + m_src[slot_src[sc[ok, 1]]])
        f_src = np.sum(me_src * u_before[src_edges], axis=1) * geom.dv_edge[src_edges]
        src_slot = np.full(geom.cells_on_edge.shape[0], -1, np.int64)
        src_slot[src_edges] = np.arange(src_edges.size)
        div_src = _net_outflow(state, source, f_src, src_slot) / geom.area_cell[source]
        lookup = np.zeros(n_cells)
        lookup[source] = div_src
        at = np.full(n_cells, -1, np.int64)
        at[domain] = np.arange(domain.size)
        k = at[moved_cells]
        keep = k >= 0
        target[k[keep]] = np.sum(w * lookup[idx], axis=1)[keep] * area[k[keep]]
    # A moved target need not hold the domain's total outflow (its rim is fixed): the difference is spread over the
    # domain by area, so the target the correction meets is reachable.
    spread = (target - out_new).sum() / area.sum()
    target = target - area * spread
    residual = target - out_new
    # the vertical profile of the correction: as the wind change's, level by level
    du_int = state.u[internal] - u_before[internal]
    rms = np.sqrt(np.mean(du_int ** 2, axis=0))
    profile = rms / rms.max() if rms.max() > 0 else np.ones_like(rms)
    weight = np.sum(me_new * profile[None, :], axis=1) * dv / geom.dc_edge[internal]
    at = np.full(n_cells, -1, np.int64)
    at[domain] = np.arange(domain.size)
    i0, i1 = at[ce[:, 0]], at[ce[:, 1]]
    n = domain.size
    lap = coo_matrix((np.concatenate([weight, weight, -weight, -weight]),
                      (np.concatenate([i0, i1, i0, i1]), np.concatenate([i0, i1, i1, i0]))), shape=(n, n)).tocsr()
    chi = np.zeros(n)
    if n > 1 and np.any(residual != 0.0):
        chi[1:] = spsolve(lap[1:, 1:].tocsc(), residual[1:])
    grad = (chi[i1] - chi[i0]) / geom.dc_edge[internal]
    correction = -grad[:, None] * profile[None, :]
    state.u[internal] += correction
    state.written.add("u")
    flux_after = np.sum(me_new * state.u[internal], axis=1) * dv
    out_after = _net_outflow(state, domain, flux_after, edge_slot)
    to_hpa_per_h = G / area * 36.0                    # net outflow (kg/s) -> -dps/dt (hPa/h)

    def implied(out):
        d = np.abs((out - target) * to_hpa_per_h)
        return {"mean_abs": float(d.mean()), "max_abs": float(d.max())}
    return {"held": True, "cells": int(n), "edges": int(internal.size),
            "target": "the start's net outflow read upstream" if moved is not None else "the start's net outflow",
            "first_step_dps_dt_beyond_target_hpa_per_h": {"before": implied(out_new), "after": implied(out_after)},
            "target_spread_hpa_per_h": float(abs(spread) * G * 36.0),
            "correction_ms": _delta(np.zeros_like(correction), correction),
            "seconds": round(time.monotonic() - began, 3)}


def edit_sst(state: StartState, edit: Mapping[str, Any]) -> dict[str, Any]:
    weight = state.geom.region_weight(edit["region"])
    land = state.landmask == 1 if state.landmask is not None else np.zeros_like(weight, bool)
    water = ~land & ~state.ice
    delta = float(edit["delta_k"]) * weight * water
    cells = np.flatnonzero(delta != 0)
    out: dict[str, Any] = {"cells": cells, "water_cells": int(cells.size)}
    for name in ("sst", "skintemp", "tmn"):
        if name in state.surface:
            before = state.surface[name][cells].copy()
            state.surface[name][cells] += delta[cells]
            state.written.add(name)
            out[name + "_K"] = {"before": _stats(before), "after": _stats(state.surface[name][cells]),
                               "change": _delta(before, state.surface[name][cells])}
    if "tslb" in state.surface:
        state.surface["tslb"][cells] += delta[cells, None]
        state.written.add("tslb")
    if cells.size == 0:
        out["note"] = "the region holds no open water: nothing moved"
    # The gfs_v17 start takes its sea from the GFS surface analysis, not from the start file: the same per-cell change
    # goes to it through the forecast's environment (woof.hex.gfs_v17_start.SEA_PATCH_ENV).
    state.sea_patch = delta if state.sea_patch is None else state.sea_patch + delta
    return out


def physics_params_document(edit: Mapping[str, Any]) -> dict[str, Any]:
    from ..ad.params import BY_NAME, float32_bits
    rows = []
    for name, factor in sorted(edit["multipliers"].items()):
        constant = BY_NAME[name]
        value = float(np.float32(constant.default * float(factor)))
        rows.append({"name": name, "p0_bits": float32_bits(value), "value": value, "default": constant.default,
                     "multiplier": float(factor), "scheme": constant.scheme, "units": constant.units})
    return {"schema": "woof.hex.ad.params/v1", "params": rows}


EDITORS: dict[str, Callable[[StartState, Mapping[str, Any]], dict[str, Any]]] = {
    "thermal": edit_thermal, "moisture": edit_moisture, "vortex": edit_vortex, "shift": edit_shift,
    "sst": edit_sst,
}


def _hydrostatic_check(state: StartState, cells: np.ndarray) -> dict[str, Any]:
    from ..zoom_roster import hydrostatic_residual
    if cells.size == 0:
        return {"columns": 0}
    common = dict(condensate=state.condensate[cells], zz=state.zz[cells], rho_base=state.rho_base[cells],
                  theta_base=state.theta_base[cells], **state.stencil)
    before = hydrostatic_residual(rho=state.original["rho"][cells], theta=state.original["theta"][cells],
                                  qv=state.original["qv"][cells], **common)
    after = hydrostatic_residual(rho=state.rho[cells], theta=state.theta[cells], qv=state.qv[cells], **common)
    worst_before = float(before.max())
    return {"columns": int(cells.size), "start_max_residual_pa_per_m": worst_before,
            "edited_max_residual_pa_per_m": float(after.max()),
            "ratio": float(after.max() / worst_before) if worst_before > 0 else None,
            "limit_ratio": HYDROSTATIC_RATIO,
            "within": bool(after.max() <= HYDROSTATIC_RATIO * worst_before)}


def _holds_column_mass(edit: Mapping[str, Any]) -> bool:
    """Whether an edit's wind is balanced and so keeps the column mass divergence (hold_column_mass): a vortex, a
    shift, and a thermal or moisture edit balanced with its geostrophic wind.  "hydrostatic" and "none" are kept as
    asked."""
    if edit["kind"] in ("vortex", "shift"):
        return True
    return edit["kind"] in ("thermal", "moisture") and edit.get("balance") == "balanced"


def apply_edits(edits: Sequence[Mapping[str, Any]], init_in: Path | str, init_out: Path | str, *,
                grid: Path | str | None = None, suite: str | None = None) -> dict[str, Any]:
    """Apply one member's edits, in order, to the start ``init_in`` and write ``init_out``.

    Returns the receipt: input and output SHA-256, the fields written, each edit's before/after statistics and the
    balance it applied, the hydrostatic check over the edited columns, and ``forecast_env`` (the parameter file of a
    physics edit, for the member's forecast).  The cells the edits touched are saved beside ``init_out``
    (``<init_out>.footprint.npy``) for the balance check.  Refuses (:class:`EditRefusal`) an illegal edit before
    reading the file."""
    began = time.monotonic()
    init_in, init_out = Path(init_in), Path(init_out)
    problems = []
    for index, edit in enumerate(edits):
        for words in validate_edit(edit, "any", suite=suite):
            problems.append(f"edit {index} ({edit.get('kind') if isinstance(edit, Mapping) else edit}): {words}")
    if problems:
        raise EditRefusal("; ".join(problems))
    full = [edit_with_defaults(e) for e in edits]
    receipt: dict[str, Any] = {"schema": "gpuwm-hex.hillclimb-member-edits/v1", "init_in": str(init_in),
                               "sha256_in": _sha256(init_in), "edits": [], "forecast_env": {}}
    state_edits = [e for e in full if e["kind"] not in MODEL_KINDS]
    state = StartState(init_in, grid) if state_edits else None
    footprint = np.zeros(0, np.int64)
    for index, edit in enumerate(full):
        started = time.monotonic()
        row: dict[str, Any] = {"index": index, "kind": edit["kind"], "edit": edit, "edit_sha256": canonical_sha256(edits[index])}
        if edit["kind"] in MODEL_KINDS:
            document = physics_params_document(edit)
            params = init_out.with_name(init_out.name + ".params.json")
            params.parent.mkdir(parents=True, exist_ok=True)
            params.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
            receipt["forecast_env"]["WOOF_HEX_AD_PARAMS"] = str(params)
            row["constants"] = document["params"]
        else:
            u_before = state.u.copy() if _holds_column_mass(edit) else None
            result = EDITORS[edit["kind"]](state, edit)
            moved = result.pop("_moved", None)
            cells = np.asarray(result.pop("cells"), np.int64)
            if u_before is not None and cells.size:
                result["column_mass"] = hold_column_mass(state, u_before, cells, moved)
            footprint = np.union1d(footprint, cells)
            row.update(result)
            row["cells_changed"] = int(cells.size)
            lat, lon = state.geom.lat_lon_deg(state.geom.cell_xyz[cells]) if cells.size else (np.zeros(0),) * 2
            row["footprint_bounds"] = ({"south": float(lat.min()), "north": float(lat.max()),
                                        "west": float(lon.min()), "east": float(lon.max())} if cells.size else None)
        row["seconds"] = round(time.monotonic() - started, 3)
        receipt["edits"].append(row)
    if state is not None:
        receipt["fields"] = _field_summary(state, footprint)
        receipt["hydrostatic"] = _hydrostatic_check(state, footprint)
        written = state.write(init_out)
        receipt["fields_changed"] = written
        np.save(init_out.with_name(init_out.name + ".footprint.npy"), footprint)
        if state.sea_patch is not None and np.any(state.sea_patch):
            from ..gfs_v17_start import SEA_PATCH_ENV
            sea = init_out.with_name(init_out.name + ".sea-patch.npy")
            np.save(sea, state.sea_patch)
            receipt["forecast_env"][SEA_PATCH_ENV] = str(sea)
        receipt["footprint_cells"] = int(footprint.size)
        receipt["sha256_out"] = _sha256(init_out)
        receipt["init_out"] = str(init_out)
    else:
        receipt["fields_changed"] = []
        receipt["init_out"] = str(init_in)
        receipt["sha256_out"] = receipt["sha256_in"]
        receipt["footprint_cells"] = 0
        receipt["note"] = "no start edit: the member starts from the base start itself"
    receipt["seconds"] = round(time.monotonic() - began, 2)
    return receipt


def _field_summary(state: StartState, cells: np.ndarray) -> dict[str, Any]:
    """Each written field before and after over the cells (or their edges) the edits touched."""
    out = {}
    if cells.size == 0:
        return out
    t_before = state.original["theta"][cells] * state.exner(state.original["p"][cells])
    out["temperature_K"] = {"before": _stats(t_before), "after": _stats(state.temperature(cells)),
                            "change": _delta(t_before, state.temperature(cells))}
    for name, scale, units in (("theta", 1.0, "K"), ("qv", 1000.0, "g/kg"), ("rho", 1.0, "kg/m3"),
                               ("surface_pressure", 0.01, "hPa")):
        if name not in state.written:
            continue
        before = state.original[name][cells] * scale
        after = getattr(state, {"surface_pressure": "ps"}.get(name, name))[cells] * scale
        out[name] = {"units": units, "before": _stats(before), "after": _stats(after),
                     "change": _delta(before, after)}
    if "u" in state.written:
        edges = state.geom.edges_of(state.geom.ring(cells, 2))
        changed = np.any(state.u[edges] != state.original["u"][edges], axis=1)
        out["u"] = {"units": "m/s (edge-normal)", "edges_changed": int(np.count_nonzero(changed)),
                    "change": _delta(state.original["u"][edges], state.u[edges])}
    for name in ("sst", "skintemp", "tmn", "t2m", "q2", "u10", "v10"):
        if name in state.written and name in state.surface:
            out[name] = {"before": _stats(state.original[name][cells]), "after": _stats(state.surface[name][cells]),
                         "change": _delta(state.original[name][cells], state.surface[name][cells])}
    return out


def apply_edit(edit: Mapping[str, Any], init_in: Path | str, init_out: Path | str, case: Any = None
               ) -> dict[str, Any]:
    """One start edit to ``init_in``, written to ``init_out`` (the bench's form; ``case`` is not read)."""
    return apply_edits([edit], init_in, init_out)


#: The amount a differentiable edit is scaled by, by kind.
AMOUNTS = {"thermal": ("delta_t_k",), "moisture": ("delta_g_per_kg", "delta_rh")}


def edit_direction(edit: Mapping[str, Any], start: Path | str, *, grid: Path | str | None = None,
                   size: float | None = None) -> dict[str, Any]:
    """The state increment of a thermal or moisture edit per unit of its amount (K, or g/kg, or RH fraction): the
    balanced edit made at ``size`` (default the edit's own amount) and divided by it, on cells (theta, qv, rho,
    surface_pressure) and edges (u).  Contracted with a sensitivity's dJ/dx it gives dJ/d(amount) to first order;
    the mass rebuild and the geostrophic wind are in it, so it is the direction the member's run takes."""
    full = edit_with_defaults(edit)
    keys = [k for k in AMOUNTS.get(full["kind"], ()) if k in full]
    if not keys:
        raise EditRefusal(f"a {full['kind']} edit has no differentiable amount (thermal: delta_t_k; moisture: "
                          "delta_g_per_kg or delta_rh)")
    key = keys[0]
    amount = float(full[key] if size is None else size)
    if amount == 0.0:
        raise EditRefusal("a direction is taken at a non-zero size")
    state = StartState(start, grid)
    sized = {**full, key: amount}
    u_before = state.u.copy() if _holds_column_mass(sized) else None
    result = EDITORS[full["kind"]](state, sized)
    if u_before is not None and np.asarray(result["cells"]).size:
        hold_column_mass(state, u_before, np.asarray(result["cells"], np.int64), result.get("_moved"))
    return {"amount": key, "size": amount,
            "theta": (state.theta - state.original["theta"]) / amount,
            "qv": (state.qv - state.original["qv"]) / amount,
            "rho": (state.rho - state.original["rho"]) / amount,
            "u": (state.u - state.original["u"]) / amount,
            "surface_pressure": (state.ps - state.original["surface_pressure"]) / amount}


def edit_change(state: StartState, edit: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """What a thermal or moisture edit (with its defaults) changes in an unedited ``state``, as its member is given it:
    ``cells`` with their theta, qv and rho before and after, ``edges`` with their wind before and after.  The state is
    put back, so one start serves any number of trial places."""
    result = EDITORS[edit["kind"]](state, edit)
    cells = np.asarray(result["cells"], np.int64)
    if cells.size and _holds_column_mass(edit):
        hold_column_mass(state, state.original["u"], cells, result.get("_moved"))
    edges = np.flatnonzero(np.any(state.u != state.original["u"], axis=1)) if "u" in state.written else np.zeros(0, np.int64)
    out = {"cells": cells, "edges": edges, "u": (state.original["u"][edges], state.u[edges])}
    for name in ("theta", "qv", "rho"):
        out[name] = (state.original[name][cells], getattr(state, name)[cells])
    for name in ("theta", "qv", "rho", "p"):
        getattr(state, name)[cells] = state.original[name][cells]
    state.ps[cells] = state.original["surface_pressure"][cells]
    state.u[edges] = state.original["u"][edges]
    for name, values in state.surface.items():
        values[...] = state.original[name]
    state.written.clear()
    state.cells_changed[:] = False
    return out


__all__ = ["apply_edits", "apply_edit", "edit_change", "edit_direction", "StartState", "EDITORS", "gradient_wind_pressure", "layer_weight",
           "physics_params_document"]
