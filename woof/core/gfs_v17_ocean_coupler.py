# SPDX-License-Identifier: Apache-2.0
"""Experimental, opt-in: a tripolar ocean and 5-category sea ice coupled to the gfs_v17 physics host.

Off by default. Nothing here is imported unless ``WOOF_GFS_V17_OCEAN_GRID`` names a tripolar grid file (or
``GfsV17OceanCoupler`` is constructed explicitly); with it unset a gfs_v17 run is unchanged.

The ocean and sea ice are the ``arwen_global.ocean_dyn`` modules of the gpuwm-global package, which must be
installed beside woof; without it the request is refused by name. Scope: one card's whole globe (a run split
over several cards is refused); the ocean starts from the atmosphere's own sea surface temperature and ice with an
analytic temperature and salinity profile below it (not an ocean analysis: its first days are a spin-up). A checkpoint
of a coupled run holds the ocean, the ice and the coupling clock, and a resume goes on from them.

Couples :class:`woof.core.gfs_v17_host.GfsV17Host` on MPAS Voronoi columns to
:mod:`arwen_global.ocean_dyn`:
  * Murray (1996) curvilinear tripolar ocean grid (e.g. ``1440 x 1080 x 75``, 78S-90N, 2 m surface z*),
  * Stage-2 CVMix mixing (Langmuir + St. Laurent internal tides + LMD94 double diffusion),
  * Griffies & Hallberg (2000) biharmonic Smagorinsky viscosity,
  * 5-category 4-layer Bitz-Lipscomb + fused CUDA mEVP sea-ice (:class:`SeaIceMEVP`).

Both remap directions (MPAS -> Tripolar and Tripolar -> MPAS) use deterministic sparse CSR
operators with exact transposes (``to_ocean_ad``, ``to_atmosphere_ad``) for bitwise-repeatable
coupled tangent-linear and adjoint differentiation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

CON_RD = 287.05
CON_CP = 1004.6
CON_RV = 461.50
CON_FVIRT = CON_RV / CON_RD - 1.0
CON_HVAP = 2.5000e6
SIGMA_SB = 5.670374419e-8
RHO_FW = 1000.0
KELVIN = 273.15


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _sphere_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    la = np.deg2rad(lat_deg)
    lo = np.deg2rad(lon_deg)
    cl = np.cos(la)
    return np.stack([cl * np.cos(lo), cl * np.sin(lo), np.sin(la)], axis=-1)


def _clean(x, xp, limit: float = 1.0e12):
    a = xp.asarray(x, dtype=xp.float64)
    return xp.where(xp.isfinite(a) & (xp.abs(a) < limit), a, 0.0)



_DET_CSRMV_F64_SRC = r"""
extern "C" __global__ void det_csrmv_f64(
    const int nrows,
    const int* __restrict__ indptr,
    const int* __restrict__ indices,
    const double* __restrict__ data,
    const double* __restrict__ x,
    double* __restrict__ y)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrows) return;
    double acc = 0.0;
    int s = indptr[r];
    int e = indptr[r + 1];
    for (int k = s; k < e; ++k) {
        acc += data[k] * x[indices[k]];
    }
    y[r] = acc;
}
"""
_DET_CSRMV_KERNEL = None


def _csr_matvec(mat, x, xp):
    """Bitwise-deterministic (zero-atomic) FP64 CSR matvec on CPU or CUDA."""
    global _DET_CSRMV_KERNEL
    if xp.__name__ == "cupy":
        if _DET_CSRMV_KERNEL is None:
            _DET_CSRMV_KERNEL = xp.RawKernel(_DET_CSRMV_F64_SRC, "det_csrmv_f64")
        nrows = int(mat.shape[0])
        x64 = xp.ascontiguousarray(x, dtype=xp.float64)
        y = xp.empty((nrows,), dtype=xp.float64)
        if nrows > 0:
            threads = 256
            blocks = (nrows + threads - 1) // threads
            _DET_CSRMV_KERNEL((blocks,), (threads,), (nrows, mat.indptr, mat.indices, mat.data, x64, y))
        return y
    return mat.dot(x)


class MpasTripolarRemap:
    """First-order conservative MPAS <-> tripolar remapper with exact transposes, for either grid the finer.

    The MPAS water columns (``owned``) are the atmosphere's side of the exchange.  To the ocean: each wet
    tripolar cell takes the area-weighted mean of the water columns whose centres lie in it (nearest wet cell
    centre), or, when no column centre lies in it (an ocean finer than the mesh), the column that contains its
    centre (a coastal cell under a land column: the nearest water column); the global total is then made the
    atmosphere's own by spreading the residual over the wet area.  To the atmosphere: each water column takes the
    area-weighted mean of the wet cells whose centres lie in it, or, when none does (an ocean coarser than the
    mesh), the nearest wet cell.  So with either grid the finer every water column gets the ocean and every wet
    cell gets the atmosphere.

    THE BREAKAGE THE TWO "WHEN NONE" RULES PREVENT (1 Dec 2026, 60 km mesh with a 1 degree ocean): built for an
    ocean finer than the mesh, the exchange left 66,572 of 117,373 water columns (57 %) without the ocean (they kept
    their own sea surface, a patchwork) and counted only the other 50,801 columns' fluxes in the total it handed to
    the ocean, so the ocean received about 43 % of the atmosphere's heat and fresh water.

    All operations are sparse matrix products (deterministic, no atomics) and the ``*_ad`` methods apply the exact
    transposes, so ``<R x, y> == <x, R^T y>`` to binary64 rounding.
    """

    def __init__(
        self,
        ocean_grid,
        *,
        atm_lat_deg: np.ndarray,
        atm_lon_deg: np.ndarray,
        atm_area_m2: np.ndarray,
        atm_water_mask: np.ndarray,
    ):
        from scipy.spatial import cKDTree
        from scipy import sparse

        og = ocean_grid
        self.og = og
        self.ny = int(og.ny)
        self.nx = int(og.nx)
        self.n_ocn = self.ny * self.nx
        self.lat_a = np.asarray(atm_lat_deg, dtype=np.float64).reshape(-1)
        self.lon_a = np.mod(np.asarray(atm_lon_deg, dtype=np.float64).reshape(-1), 360.0)
        self.area_a = np.asarray(atm_area_m2, dtype=np.float64).reshape(-1)
        self.ncol = int(self.lat_a.size)
        self.atm_water = np.asarray(atm_water_mask, dtype=bool).reshape(-1)

        self.area_o = np.broadcast_to(og.area, (self.ny, self.nx)).astype(np.float64).copy()
        self.wet_o = og.wet.astype(np.float64).copy()
        wet_flat = og.wet.ravel()
        area_flat = self.area_o.ravel()
        self.wet_area_total = float((self.area_o * self.wet_o).sum())

        # Voronoi cell containment on the unit sphere (exact for MPAS centroidal Voronoi meshes)
        xyz_a = _sphere_xyz(self.lat_a, self.lon_a)
        xyz_o = _sphere_xyz(og.lat_t2.ravel(), np.mod(og.lon_t2.ravel(), 360.0))
        tree_all = cKDTree(xyz_a)
        _, mp_idx = tree_all.query(xyz_o)
        mp_idx = np.asarray(mp_idx, dtype=np.int64)

        wet_area_per_atm = np.bincount(mp_idx[wet_flat], weights=area_flat[wet_flat], minlength=self.ncol)
        self.coverage = np.clip(wet_area_per_atm / np.maximum(self.area_a, 1.0), 0.0, 1.0)
        self.has_a = wet_area_per_atm > 0.0
        # The atmosphere's side of the exchange: its water columns (every column holding a wet cell if it has none).
        self.owned = self.atm_water.copy() if self.atm_water.any() else self.has_a.copy()
        own_idx = np.nonzero(self.owned)[0].astype(np.int64)
        self.wet_idx = np.nonzero(wet_flat)[0].astype(np.int64)
        self.wet_atm_idx = mp_idx[self.wet_idx]
        self.wet_areas = area_flat[self.wet_idx]

        # To the ocean.  (a) Each water column's centre lies in its nearest wet cell: a cell holding column centres
        # takes their area-weighted mean.  (b) A cell holding none takes the column containing its centre, or, if that
        # column is not a water column (a coastal cell under land), the nearest water column.
        tree_wet = cKDTree(xyz_o[self.wet_idx])
        _, near_wet = tree_wet.query(xyz_a[own_idx])
        col_cell = self.wet_idx[np.asarray(near_wet, dtype=np.int64)]          # the wet cell each water column is in
        held = np.bincount(col_cell, weights=self.area_a[own_idx], minlength=self.n_ocn)
        self.o2a_idx = mp_idx.copy()
        lone = self.wet_idx[held[self.wet_idx] == 0.0]                          # wet cells holding no column centre
        under_land = lone[~self.owned[mp_idx[lone]]]
        if under_land.size:
            _, near = cKDTree(xyz_a[own_idx]).query(xyz_o[under_land])
            self.o2a_idx[under_land] = own_idx[np.asarray(near, dtype=np.int64)]
        self.fill_ocean = under_land.astype(np.int64)
        self.fill_atm = self.o2a_idx[under_land].astype(np.int64)
        rows = np.concatenate([col_cell, lone])
        cols = np.concatenate([own_idx, self.o2a_idx[lone]])
        vals = np.concatenate([self.area_a[own_idx] / held[col_cell], np.ones(lone.size)])
        self._M_a2o_cpu = sparse.csr_matrix((vals, (rows, cols)), shape=(self.n_ocn, self.ncol), dtype=np.float64)
        self._M_a2o_T_cpu = self._M_a2o_cpu.T.tocsr()
        self.ocean_cells_holding_columns = int((held[self.wet_idx] > 0.0).sum())

        # To the atmosphere.  (a) A water column holding wet-cell centres takes their area-weighted mean.  (b) A
        # water column holding none (an ocean coarser than the mesh) takes the wet cell its own centre lies in.
        self.den_a = np.where(self.has_a, wet_area_per_atm, 1.0)
        a_rows = [self.wet_atm_idx]
        a_cols = [self.wet_idx]
        a_vals = [self.wet_areas / self.den_a[self.wet_atm_idx]]
        bare = self.owned & ~self.has_a
        self.fill_atm_from_ocean = int(bare.sum())
        if bare.any():
            bare_idx = np.nonzero(bare)[0]
            pos = np.searchsorted(own_idx, bare_idx)
            a_rows.append(bare_idx)
            a_cols.append(col_cell[pos])
            a_vals.append(np.ones(bare_idx.size))
        self._M_o2a_cpu = sparse.csr_matrix(
            (np.concatenate(a_vals), (np.concatenate(a_rows), np.concatenate(a_cols))),
            shape=(self.ncol, self.n_ocn), dtype=np.float64)
        self._M_o2a_T_cpu = self._M_o2a_cpu.T.tocsr()
        self.covered = self.has_a | self.owned                                  # columns the ocean hands a value to
        self._dev: dict = {}

    def on(self, xp) -> dict:
        key = xp.__name__
        if key not in self._dev:
            d = {
                "area_a": xp.asarray(self.area_a),
                "area_o": xp.asarray(self.area_o),
                "wet_o": xp.asarray(self.wet_o),
                "owned": xp.asarray(self.owned),
                "has_a": xp.asarray(self.has_a),
                "covered": xp.asarray(self.covered),
                "den_a": xp.asarray(self.den_a),
                "o2a_idx": xp.asarray(self.o2a_idx),
                "wet_idx": xp.asarray(self.wet_idx),
                "wet_atm_idx": xp.asarray(self.wet_atm_idx),
                "wet_areas": xp.asarray(self.wet_areas),
            }
            mats = {"M_a2o": self._M_a2o_cpu, "M_a2o_T": self._M_a2o_T_cpu, "M_o2a": self._M_o2a_cpu,
                    "M_o2a_T": self._M_o2a_T_cpu}
            if key == "cupy":
                # The rows as arrays for this module's own product: CuPy's sparse class opens cuSPARSE when it is
                # made, and nothing else here needs that library.
                mats = {k: SimpleNamespace(shape=m.shape, indptr=xp.asarray(m.indptr, dtype=xp.int32),
                                           indices=xp.asarray(m.indices, dtype=xp.int32),
                                           data=xp.asarray(m.data, dtype=xp.float64)) for k, m in mats.items()}
            d.update(mats)
            self._dev[key] = d
        return self._dev[key]

    def stats(self) -> dict:
        return {
            "atm_columns": self.ncol,
            "atm_water_columns": int(self.atm_water.sum()),
            "owned_columns": int(self.owned.sum()),
            "owned_arctic_gt65N": int((self.owned & (self.lat_a > 65.0)).sum()),
            "ocean_wet_columns": int(self.wet_idx.size),
            "ocean_cells_filled_from_nearest": int(self.fill_ocean.size),
            "ocean_cells_holding_column_centres": self.ocean_cells_holding_columns,
            "water_columns_filled_from_nearest_ocean_cell": self.fill_atm_from_ocean,
            "owned_area_m2": float((self.area_a * self.owned).sum()),
            "wet_area_m2": self.wet_area_total,
        }

    def to_ocean(self, f_atm, xp, *, spread: bool = True):
        """Conservatively remap MPAS column field ``(ncol,)`` -> Tripolar ``(ny, nx)``."""
        d = self.on(xp)
        f = xp.asarray(f_atm, dtype=xp.float64).reshape(self.ncol)
        fm = xp.where(d["owned"], f, 0.0)
        g_raw = _csr_matvec(d["M_a2o"], fm, xp).reshape(self.ny, self.nx) * d["wet_o"]
        total_a = xp.sum(fm * d["area_a"])
        total_o = xp.sum(g_raw * d["area_o"])
        residual = total_a - total_o
        if spread:
            g = g_raw + d["wet_o"] * (residual / self.wet_area_total)
        else:
            g = g_raw
        return g, residual

    def to_ocean_ad(self, g_bar, xp, *, spread: bool = True):
        """Exact deterministic adjoint of :meth:`to_ocean`: ``(ny, nx)`` -> ``(ncol,)``."""
        d = self.on(xp)
        gb = xp.asarray(g_bar, dtype=xp.float64).reshape(self.ny, self.nx) * d["wet_o"]
        if spread:
            c = xp.sum(gb) / self.wet_area_total
            g_raw_bar = gb - c * d["area_o"] * d["wet_o"]
            fm_bar = _csr_matvec(d["M_a2o_T"], g_raw_bar.reshape(-1), xp) + c * d["area_a"]
        else:
            fm_bar = _csr_matvec(d["M_a2o_T"], gb.reshape(-1), xp)
        return xp.where(d["owned"], fm_bar, 0.0)

    def to_atmosphere(self, g_ocn, xp):
        """Tripolar ``(ny, nx)`` -> MPAS ``(ncol,)``: the area-weighted mean of the wet cells in each column, or the
        wet cell a water column lies in; zero on a column the ocean does not reach (``covered`` False)."""
        d = self.on(xp)
        g = (xp.asarray(g_ocn, dtype=xp.float64).reshape(self.ny, self.nx) * d["wet_o"]).reshape(-1)
        return _csr_matvec(d["M_o2a"], g, xp)

    def to_atmosphere_ad(self, f_bar, xp):
        """Exact deterministic adjoint of :meth:`to_atmosphere`: ``(ncol,)`` -> ``(ny, nx)``."""
        d = self.on(xp)
        fb = xp.asarray(f_bar, dtype=xp.float64).reshape(self.ncol)
        return (_csr_matvec(d["M_o2a_T"], fb, xp) * d["wet_o"].reshape(-1)).reshape(self.ny, self.nx)


def _pget(pool: dict, name: str, default=0.0):
    if name in pool:
        return pool[name]
    from woof.core import gfs_v17_bind as _B
    v = _B.get(pool, name)
    return default if v is None else v


def extract_gfs_v17_fluxes(pool: dict, dt_atm: float, xp) -> dict:
    """Extract physical ocean & sea-ice forcing fluxes (SI units) from ``GfsV17Host.f``."""
    t1 = _clean(_pget(pool, "air_temperature_at_surface_adjacent_layer"), xp)
    t1_safe = xp.maximum(t1, 150.0)
    p1 = xp.maximum(_clean(_pget(pool, "air_pressure_at_surface_adjacent_layer"), xp), 1000.0)
    q1 = xp.maximum(
        _clean(_pget(pool, "physics_timestep_initial_specific_humidity_at_surface_adjacent_layer"), xp),
        1.0e-8,
    )
    rho_a = p1 / (CON_RD * t1_safe * (1.0 + CON_FVIRT * q1))

    u1 = _clean(_pget(pool, "x_wind_at_surface_adjacent_layer"), xp)
    v1 = _clean(_pget(pool, "y_wind_at_surface_adjacent_layer"), xp)
    wspd = xp.maximum(xp.sqrt(u1 * u1 + v1 * v1), 1.0e-6)
    ux = u1 / wspd
    uy = v1 / wspd

    # Open-water surface fluxes (GFS stores kinematic hflx/evap and stress = cm * wind^2 = u*^2)
    sh_wat = rho_a * CON_CP * _clean(_pget(pool, "kinematic_surface_upward_sensible_heat_flux_over_water"), xp)
    evap_kg_wat = rho_a * _clean(_pget(pool, "kinematic_surface_upward_latent_heat_flux_over_water"), xp)
    lh_wat = CON_HVAP * evap_kg_wat
    tau_wat = rho_a * xp.maximum(_clean(_pget(pool, "surface_wind_stress_over_water"), xp), 0.0)
    taux_wat = tau_wat * ux
    tauy_wat = tau_wat * uy

    tsfc_w = _clean(_pget(pool, "surface_skin_temperature_over_water"), xp)
    tsfc_w = xp.where(tsfc_w > 200.0, xp.clip(tsfc_w, 268.0, 325.0), 273.15)
    semis_w = _clean(_pget(pool, "surface_longwave_emissivity_over_water", 0.97), xp)
    semis_w = xp.where(semis_w > 0.5, xp.clip(semis_w, 0.90, 1.00), 0.97)
    ulw_wat = semis_w * SIGMA_SB * (tsfc_w ** 4)

    dlw = _clean(_pget(pool, "surface_downwelling_longwave_flux"), xp)
    dsw = xp.maximum(_clean(_pget(pool, "surface_downwelling_shortwave_flux"), xp), 0.0)
    nsw = xp.maximum(_clean(_pget(pool, "surface_net_downwelling_shortwave_flux"), xp), 0.0)
    q_ns_wat = dlw - ulw_wat - sh_wat - lh_wat

    # Precipitation from GFS_MP_generic_post (tprcp in meters of liquid water per dt_atm)
    tprcp_key = "nonnegative_lwe_thickness_of_precipitation_amount_on_dynamics_timestep"
    tprcp = xp.maximum(_clean(_pget(pool, tprcp_key, 0.0), xp), 0.0)
    sr_raw = pool.get("precipitation_type", pool.get("flag_for_precipitation_type", 0.0))
    srflag = xp.clip(_clean(sr_raw, xp), 0.0, 1.0)
    precip_kg_m2_s = tprcp * (RHO_FW / float(dt_atm))
    snowfall = precip_kg_m2_s * srflag
    fw_wat = precip_kg_m2_s - evap_kg_wat

    # Over-ice fluxes
    sh_ice = rho_a * CON_CP * _clean(_pget(pool, "kinematic_surface_upward_sensible_heat_flux_over_ice"), xp)
    lh_ice = CON_HVAP * rho_a * _clean(_pget(pool, "kinematic_surface_upward_latent_heat_flux_over_ice"), xp)
    q_sl_ice = sh_ice + lh_ice
    tau_ice = rho_a * xp.maximum(_clean(_pget(pool, "surface_wind_stress_over_ice"), xp), 0.0)
    taux_ice = tau_ice * ux
    tauy_ice = tau_ice * uy

    return {
        "q_ns_wat": q_ns_wat,
        "q_sw_wat": nsw,
        "fw_wat": fw_wat,
        "taux_wat": taux_wat,
        "tauy_wat": tauy_wat,
        "f_sw_down": dsw,
        "f_lw_down": dlw,
        "t_air_c": t1_safe - KELVIN,
        "q_sl_ice": q_sl_ice,
        "taux_ice": taux_ice,
        "tauy_ice": tauy_ice,
        "snowfall": snowfall,
    }


@dataclass
class OceanCouplerConfig:
    grid_path: str
    dt_ocean_s: float = 720.0
    cplflx_mode: str = "nsst"         # "nsst" (preserve NSST diurnal skin on top of tref) | "direct"
    mixing_stage2: bool = True
    visc_biharmonic: float = 0.06
    visc_biharmonic_min: float = 1.0e9
    mevp_subcycles: int = 120
    use_cuda_mevp: bool = True
    receipt_path: str | None = None
    snapshot_path: str | None = None
    check_path: str | None = None


#: What ``WOOF_GFS_V17_OCEAN_CHECK`` stops on besides a non-finite value: ranges no ocean or sea ice can hold.
#: THE BREAKAGE THEY PREVENT: on 3 Dec 2026 a quarter-degree coupled run reached 1,383 psu and 488 m of ice at one
#: coupling and 2.4e7 C two couplings later, all finite, and the check let them reach the atmosphere until the ice's
#: CFL went non-finite.
_CHECK_LIMITS = {
    "sst_c": (-3.0, 45.0),
    "sss_psu": (0.0, 50.0),
    "ice_fraction": (0.0, 1.0 + 1.0e-9),
    "ice_thickness_max_m": (0.0, 100.0),
    "surface_current_max_m_s": (0.0, 5.0),
    "ice_speed_max_m_s": (0.0, 5.0),
}

#: The word that turns coupling on: the path of a tripolar grid file (``TripolarOceanGrid.save``).
GRID_WORD = "WOOF_GFS_V17_OCEAN_GRID"


def requested() -> bool:
    """True when this run asked for the coupled ocean."""
    return bool(os.environ.get(GRID_WORD, "").strip())


def _ocean_modules():
    """The gpuwm-global ocean and sea-ice modules, or a refusal naming the package."""
    try:
        from arwen_global.ocean_dyn import model, sea_ice_mevp, tripolar
    except ImportError as error:
        raise RuntimeError(
            f"{GRID_WORD} asks for the coupled ocean, which runs the ocean and sea ice of the gpuwm-global package "
            f"(arwen_global.ocean_dyn); it is not importable here ({error}). It cannot share an environment with "
            f"recast-woof: install gpuwm-hex[ocean] in an environment of its own and run there, or unset {GRID_WORD}") from error
    # THE BREAKAGE THIS PREVENTS: an ocean that takes the moving ice's stress explicitly (gpuwm-global 0.5.0 and
    # earlier) overshoots the ice in its 2 m top layer once ice and ocean move apart faster than about 0.5 m s-1 at a
    # 720 s step, and the overshoot grows (1.65 m s-1 under ice moving at 1 m s-1 after one step in gpuwm-global's test).
    if not getattr(model, "ICE_DRAG_IMPLICIT", False):
        raise RuntimeError(
            f"{GRID_WORD} asks for the coupled ocean, which needs gpuwm-global 0.5.1 or later (its ocean takes the "
            f"sea ice's drag implicitly; the installed one takes it explicitly, which goes unstable under strong ice "
            f"drift). Upgrade gpuwm-global, or unset {GRID_WORD}")
    return model, sea_ice_mevp, tripolar


def attach(host):
    """The coupler for ``host`` when the run asked for it, else None (nothing imported, nothing changed).

    THE BREAKAGE THE RANK CHECK PREVENTS: on a run split over several cards each rank's host holds a slice of the
    mesh; a coupler per rank would run its own whole ocean against a slice of the atmosphere and write the ocean of
    the other ranks' columns into nothing."""
    if not requested():
        return None
    nmesh = int(getattr(host, "nmesh", host.ncol))
    if nmesh != int(host.ncol):
        raise ValueError(f"{GRID_WORD}: the coupled ocean runs on one card's whole globe; this run holds "
                         f"{host.ncol} of {nmesh} columns on this card (a run over several cards is not coupled)")
    return GfsV17OceanCoupler.from_env(host)


#: Key a coupled run's gfs_v17 checkpoint payload carries (absent from every uncoupled payload).
COUPLED_KEY = "ocean_coupled"
#: The ocean, the sea ice and the coupling clock of that payload (:meth:`GfsV17OceanCoupler.export_state`).
STATE_KEY = "ocean_state"
STATE_SCHEMA = "gpuwm.gfs_v17_ocean_state/v1"

#: What the coupler holds between two atmosphere steps beside the ocean's and the ice's own state dictionaries.
_BETWEEN_COUPLINGS = ("_ice_q_ocn_w_m2", "_ice_fw_ocn", "_ice_vol_chg", "_ice_salt", "_ice_tau_x", "_ice_tau_y",
                      "_a_ice_prev")
_COUNTERS = ("couplings", "atm_steps", "total_ridging_events", "max_remap_a2o_rel")


def check_resume(payload) -> dict | None:
    """The ocean state a resume of ``payload`` restores, or None for an uncoupled run.

    A coupled checkpoint resumes coupled whether or not the word is set again: it says itself which grid file, step
    and hand-over it ran with. Two resumes stop here, each of which would be a different forecast without a word:
    an uncoupled checkpoint with the word set (it would start a fresh ocean mid-forecast), and a coupled checkpoint
    written before the ocean kept its state."""
    coupled = isinstance(payload, dict) and bool(payload.get(COUPLED_KEY))
    if not coupled:
        if requested():
            raise ValueError(f"gfs_v17 resume with {GRID_WORD} set: this checkpoint is of a run without the coupled "
                             f"ocean, so it holds no ocean to go on from; unset {GRID_WORD} to resume it, or start "
                             "a coupled run from its beginning")
        return None
    state = payload.get(STATE_KEY)
    if not isinstance(state, dict) or state.get("schema") != STATE_SCHEMA:
        raise ValueError("gfs_v17 resume from a coupled-ocean checkpoint that holds no ocean state (one written "
                         "before the ocean kept it): run it again from its start")
    return state


def resume(host, state: dict | None) -> None:
    """Put the checkpoint's ocean, ice and coupling clock back beside ``host``, whose pool is restored already."""
    if state is None:
        return
    if getattr(host, "ocean", None) is None:
        config = OceanCouplerConfig(**{**state["settings"], "receipt_path": os.environ.get("WOOF_GFS_V17_OCEAN_RECEIPT"),
                                       "snapshot_path": os.environ.get("WOOF_GFS_V17_OCEAN_SNAPSHOT"),
                                       "check_path": os.environ.get("WOOF_GFS_V17_OCEAN_CHECK") or None})
        if not Path(config.grid_path).is_file():
            raise FileNotFoundError(f"gfs_v17 resume from a coupled-ocean checkpoint: its ocean grid file "
                                    f"{config.grid_path} is not there; set {GRID_WORD} to where it is now")
        host.ocean = GfsV17OceanCoupler.from_host(host, config)
    host.ocean.restore_state(state)


class GfsV17OceanCoupler:
    """Live opt-in 1/4-deg x 75 Murray Tripolar Ocean + 5-Cat mEVP Sea-Ice coupler for GfsV17Host."""

    def __init__(
        self,
        *,
        config: OceanCouplerConfig,
        atm_lat_deg: np.ndarray,
        atm_lon_deg: np.ndarray,
        atm_area_m2: np.ndarray,
        pool: dict,
        xp,
    ):
        _model, _ice, _tri = _ocean_modules()
        BOOKS, OceanModel, OceanParams = _model.BOOKS, _model.OceanModel, _model.OceanParams
        CAT_BOUNDS_M, ICE_BOOKS, NCAT = _ice.CAT_BOUNDS_M, _ice.ICE_BOOKS, _ice.NCAT
        SeaIceMEVP, SeaIceMEVPParams = _ice.SeaIceMEVP, _ice.SeaIceMEVPParams
        TripolarOceanGrid = _tri.TripolarOceanGrid
        rotate_geo_to_grid, rotate_grid_to_geo = _tri.rotate_geo_to_grid, _tri.rotate_grid_to_geo

        self.cfg = config
        self.xp = xp
        self._BOOKS = BOOKS
        self._ICE_BOOKS = ICE_BOOKS
        self._rotate_geo_to_grid = rotate_geo_to_grid
        self._rotate_grid_to_geo = rotate_grid_to_geo

        self.grid = TripolarOceanGrid.load(config.grid_path)
        self.dt_ocean = float(config.dt_ocean_s)
        substeps = self.grid.barotropic_substeps(self.dt_ocean)

        landfrac = _host(pool["land_area_fraction"]).reshape(-1)
        lakefrac = _host(pool.get("lake_area_fraction", np.zeros_like(landfrac))).reshape(-1)
        atm_water = (landfrac < 0.999) & (lakefrac < 0.5)

        self.remap = MpasTripolarRemap(
            self.grid,
            atm_lat_deg=atm_lat_deg,
            atm_lon_deg=atm_lon_deg,
            atm_area_m2=atm_area_m2,
            atm_water_mask=atm_water,
        )
        self.ncol = self.remap.ncol

        is_025 = (self.grid.nx >= 1000)
        self.ocean_params = OceanParams(
            dt=self.dt_ocean,
            gm=not is_025,
            kpp=True,
            mixing_stage2=bool(config.mixing_stage2),
            sponge=False,
            sss_piston_m_per_day=None,
            visc_a_min=50.0 if is_025 else 500.0,
            visc_smag=0.0 if is_025 else 2.0,
            visc_biharmonic=float(config.visc_biharmonic) if is_025 else 0.0,
            visc_biharmonic_min=float(config.visc_biharmonic_min) if is_025 else 0.0,
            substeps=substeps,
            grid="tripolar_025" if is_025 else "tripolar_100",
            sea_ice="mevp_5cat",
        )
        # THE BREAKAGE THIS PREVENTS: the ice hands the ocean its frozen and melted water in kg m-2 at the ice
        # model's density, and the ocean turns the ice's salt into a salt flux at its own; a different (or a
        # non-finite) ocean ice density would make the coupled water and salt books disagree without a word.
        ice_rho = float(_ice.RHO_ICE)
        if not (np.isfinite(float(self.ocean_params.rho_ice)) and float(self.ocean_params.rho_ice) == ice_rho):
            raise ValueError(f"the coupled ocean's ice density ({self.ocean_params.rho_ice!r}) must be the sea "
                             f"ice's own ({ice_rho} kg m-3)")
        self._rho0 = float(getattr(_model, "RHO0", 1035.0))
        self.ocean_model = OceanModel(self.grid, self.ocean_params, xp)
        self.ice_params = SeaIceMEVPParams(
            dt=self.dt_ocean,
            n_subcycles=int(config.mevp_subcycles),
            use_cuda_kernel=bool(config.use_cuda_mevp and xp.__name__ == "cupy"),
        )
        self.ice_model = SeaIceMEVP(self.grid, self.ice_params, xp=xp)
        self.cos_rot = xp.asarray(self.grid.cos_rot, dtype=xp.float64)
        self.sin_rot = xp.asarray(self.grid.sin_rot, dtype=xp.float64)

        self._initialize_states_from_pool(pool, CAT_BOUNDS_M, NCAT)

        self._acc_keys = (
            "q_ns_wat", "q_sw_wat", "fw_wat", "taux_wat", "tauy_wat",
            "f_sw_down", "f_lw_down", "t_air_c", "q_sl_ice", "taux_ice", "tauy_ice", "snowfall",
        )
        self._acc = {k: xp.zeros(self.ncol, dtype=xp.float64) for k in self._acc_keys}
        self._acc_time_s = 0.0

        z2 = xp.zeros((self.grid.ny, self.grid.nx), dtype=xp.float64)
        self._ice_q_ocn_w_m2 = z2.copy()
        self._ice_fw_ocn = z2.copy()
        self._ice_vol_chg = z2.copy()
        self._ice_salt = z2.copy()
        self._ice_tau_x = z2.copy()
        self._ice_tau_y = z2.copy()
        self._a_ice_prev = xp.clip(self.ice_state["a_cat"].sum(axis=0), 0.0, 1.0)

        self.couplings = 0
        self.atm_steps = 0
        self.ocean_step_ms: list[float] = []
        self.ice_step_ms: list[float] = []
        self.remap_ms: list[float] = []
        self.max_remap_a2o_rel = 0.0
        self.max_remap_o2a_const_err = 0.0
        self.total_ridging_events = 0
        self.peak_vram_gib = 0.0

        test_const = xp.full((self.grid.ny, self.grid.nx), 12.345, dtype=xp.float64)
        back = self.remap.to_atmosphere(test_const, xp)
        covered = self.remap.on(xp)["covered"]
        self.max_remap_o2a_const_err = float(xp.max(xp.abs(xp.where(covered, back - 12.345, 0.0))))

    @classmethod
    def from_env(cls, host) -> "GfsV17OceanCoupler":
        grid_path = os.environ[GRID_WORD].strip()
        if not Path(grid_path).is_file():
            raise FileNotFoundError(f"{GRID_WORD}={grid_path}: no tripolar grid file there")
        dt_ocean = float(os.environ.get("WOOF_GFS_V17_OCEAN_DT", "720.0"))
        cplflx_mode = os.environ.get("WOOF_GFS_V17_OCEAN_MODE", "nsst")
        if cplflx_mode not in ("nsst", "direct"):
            raise ValueError(f"WOOF_GFS_V17_OCEAN_MODE={cplflx_mode!r}: the coupled ocean hands its sea surface "
                             f"to the atmosphere as 'nsst' (under NSST's skin) or 'direct'")
        if not dt_ocean > 0.0:
            raise ValueError(f"WOOF_GFS_V17_OCEAN_DT={dt_ocean}: the ocean step must be positive seconds")
        receipt_path = os.environ.get("WOOF_GFS_V17_OCEAN_RECEIPT")
        snapshot_path = os.environ.get("WOOF_GFS_V17_OCEAN_SNAPSHOT")
        check_path = os.environ.get("WOOF_GFS_V17_OCEAN_CHECK") or None
        mevp_sub = int(os.environ.get("WOOF_GFS_V17_MEVP_SUBCYCLES", "120"))
        cfg = OceanCouplerConfig(
            grid_path=grid_path,
            dt_ocean_s=dt_ocean,
            cplflx_mode=cplflx_mode,
            mevp_subcycles=mevp_sub,
            receipt_path=receipt_path,
            snapshot_path=snapshot_path,
            check_path=check_path,
        )
        return cls.from_host(host, cfg)

    @classmethod
    def from_host(cls, host, cfg: "OceanCouplerConfig") -> "GfsV17OceanCoupler":
        """The coupler beside ``host`` with these settings, its ocean started from the host's pool."""
        receipt_path = cfg.receipt_path
        # The binary32 pool keeps its pool latitude and longitude in binary32 and the binary64 radians beside them.
        lat_rad = getattr(host, "_lat_rad_host", None)
        lon_rad = getattr(host, "_lon_rad_host", None)
        lat_deg = np.rad2deg(np.asarray(_host(host.f["latitude"]) if lat_rad is None else lat_rad, np.float64))
        lon_deg = np.rad2deg(np.asarray(_host(host.f["longitude"]) if lon_rad is None else lon_rad, np.float64))
        area_m2 = _host(host.f["cell_area"])
        coupler = cls(
            config=cfg,
            atm_lat_deg=lat_deg,
            atm_lon_deg=lon_deg,
            atm_area_m2=area_m2,
            pool=host.f,
            xp=host.cp,
        )
        if receipt_path:
            import atexit
            atexit.register(coupler.write_receipt, receipt_path)
        return coupler

    def _initialize_states_from_pool(self, pool: dict, cat_bounds: tuple, ncat: int) -> None:
        xp = self.xp
        g = self.grid
        z = xp.asarray(g.z_t_nom, dtype=xp.float64)[:, None, None]
        lat2 = xp.asarray(g.lat_t2, dtype=xp.float64)
        t_atm_c = xp.clip(_clean(pool["sea_surface_temperature"], xp) - KELVIN, -1.8, 35.0)
        fice_atm = xp.clip(_clean(pool["sea_ice_area_fraction_of_sea_area_fraction"], xp), 0.0, 1.0)
        sst_o, _ = self.remap.to_ocean(t_atm_c, xp, spread=False)
        ice_o, _ = self.remap.to_ocean(fice_atm, xp, spread=False)
        wet = self.ocean_model.g["wet"]
        sst_init = xp.where(wet, xp.maximum(xp.where(ice_o >= 0.5, -1.8, sst_o), -1.8), 0.0)
        T3 = xp.maximum(2.0 + (sst_init[None] - 2.0) * xp.exp(-z / 450.0), -1.8)
        S3 = 34.5 + 0.8 * xp.cos(xp.deg2rad(lat2))[None] * xp.exp(-z / 400.0)
        self.ocean_state = self.ocean_model.new_state(T3, S3)
        del T3, S3, sst_o

        hice_atm = xp.clip(_clean(pool["sea_ice_thickness"], xp), 0.0, 6.0)
        tisfc_atm = xp.clip(_clean(pool["surface_skin_temperature_over_ice"], xp) - KELVIN, -45.0, -0.1)
        snow_atm = xp.clip(_clean(pool.get("water_equivalent_accumulated_snow_depth_over_ice", 0.0), xp) * 1e-3, 0.0, 1.5)
        hice_o, _ = self.remap.to_ocean(hice_atm, xp, spread=False)
        tisfc_o, _ = self.remap.to_ocean(tisfc_atm, xp, spread=False)
        snow_o, _ = self.remap.to_ocean(snow_atm, xp, spread=False)

        a_host = np.zeros((ncat, g.ny, g.nx), dtype=np.float64)
        v_host = np.zeros_like(a_host)
        vs_host = np.zeros_like(a_host)
        ice_np = np.where(g.wet, np.clip(_host(ice_o), 0.0, 1.0), 0.0)
        h_np = np.where(ice_np > 0.01, np.maximum(_host(hice_o), 0.30), 0.0)
        sn_np = np.where(ice_np > 0.01, np.clip(_host(snow_o), 0.0, 0.5), 0.0)
        for n in range(ncat):
            lo, hi = cat_bounds[n], cat_bounds[n + 1]
            in_cat = (ice_np > 0.01) & (h_np >= lo) & (h_np < hi)
            a_host[n] = np.where(in_cat, ice_np, 0.0)
            v_host[n] = a_host[n] * np.where(in_cat, h_np, 0.0)
            vs_host[n] = a_host[n] * np.where(in_cat, sn_np, 0.0)
        self.ice_state = self.ice_model.new_state(
            a_cat=a_host, v_cat=v_host, vs_cat=vs_host, t_ice_c=-5.0, t_snow_c=-8.0
        )

    # -- checkpoint / restart ----------------------------------------------------------------------------
    def _identity(self) -> dict:
        """What a checkpoint's ocean and the run resuming it must share: the ocean's cells and the columns."""
        def digest(*arrays):
            h = hashlib.sha256()
            for a in arrays:
                h.update(np.ascontiguousarray(a).tobytes())
            return h.hexdigest()
        g = self.grid
        return {"ocean_grid": digest(g.wet, g.area, g.lat_t2, g.lon_t2, g.z_t_nom),
                "atmosphere_columns": digest(self.remap.lat_a, self.remap.lon_a, self.remap.owned)}

    def export_settings(self) -> dict:
        """The settings that decide the forecast (not where its receipts go)."""
        settings = {k: v for k, v in asdict(self.cfg).items() if k not in ("receipt_path", "snapshot_path", "check_path")}
        return {**settings, "grid_path": os.path.abspath(settings["grid_path"])}

    def export_state(self) -> dict:
        """The ocean, the sea ice, the fluxes gathered since the last coupling and the coupling clock, on the host.

        About 6 GB at a quarter degree with 75 levels, beside the atmosphere's own checkpoint."""
        copy = lambda held: {k: np.array(_host(v), order="C") for k, v in held.items()}      # noqa: E731
        return {"schema": STATE_SCHEMA, "settings": self.export_settings(), "identity": self._identity(),
                "ocean": copy(self.ocean_state), "ice": copy(self.ice_state), "gathered": copy(self._acc),
                "gathered_seconds": float(self._acc_time_s),
                "between_couplings": copy({k: getattr(self, k) for k in _BETWEEN_COUPLINGS}),
                "counters": {k: getattr(self, k) for k in _COUNTERS}}

    def restore_state(self, state: dict) -> None:
        """Go on from :meth:`export_state`. Everything is checked before anything is changed."""
        mine, asked = self.export_settings(), state["settings"]
        for name in sorted(set(mine) | set(asked)):
            if name != "grid_path" and mine.get(name) != asked.get(name):
                raise ValueError(f"gfs_v17 coupled-ocean resume: the checkpoint's run had {name} = {asked.get(name)!r} "
                                 f"and this one has {mine.get(name)!r}; resume with the settings it ran with")
        for name, value in self._identity().items():
            if state["identity"].get(name) != value:
                raise ValueError(f"gfs_v17 coupled-ocean resume: this run's {name.replace('_', ' ')} is not the "
                                 f"checkpoint's (its ocean grid file was {asked.get('grid_path')})")
        held = {"ocean": self.ocean_state, "ice": self.ice_state, "gathered": self._acc,
                "between_couplings": {k: getattr(self, k) for k in _BETWEEN_COUPLINGS}}
        for part, live in held.items():
            if set(live) != set(state[part]):
                raise ValueError(f"gfs_v17 coupled-ocean resume: the checkpoint's {part} holds {sorted(state[part])}, "
                                 f"this woof global's holds {sorted(live)}")
            for name, value in live.items():
                was = np.asarray(state[part][name])
                if was.shape != np.shape(value) or was.dtype != np.asarray(_host(value)).dtype:
                    raise ValueError(f"gfs_v17 coupled-ocean resume: {part} {name} is {was.shape} {was.dtype} in the "
                                     f"checkpoint and {np.shape(value)} here")
        for part, live in held.items():
            for name in list(live):
                was = np.asarray(state[part][name])
                live[name] = None                     # one field at a time: the card never holds two whole oceans
                live[name] = self.xp.asarray(was) if isinstance(was, np.ndarray) else was
        for name in _BETWEEN_COUPLINGS:
            setattr(self, name, held["between_couplings"][name])
        self._acc_time_s = float(state["gathered_seconds"])
        for name in _COUNTERS:
            setattr(self, name, state["counters"][name])

    def after_step(self, pool: dict, *, dt: float, kdt: int) -> bool:
        """Accumulate fluxes after one atmosphere step; couple when ``acc_time_s >= dt_ocean``."""
        xp = self.xp
        self.atm_steps += 1
        flx = extract_gfs_v17_fluxes(pool, dt, xp)
        for k in self._acc_keys:
            self._acc[k] = self._acc[k] + flx[k] * float(dt)
        self._acc_time_s += float(dt)

        if self._acc_time_s + 1.0e-6 < self.dt_ocean:
            return False

        self._couple_once(pool)
        return True

    def _sync(self):
        if self.xp.__name__ == "cupy":
            self.xp.cuda.Device().synchronize()

    def _couple_once(self, pool: dict) -> None:
        xp = self.xp
        inv_t = 1.0 / self._acc_time_s
        means = {k: self._acc[k] * inv_t for k in self._acc_keys}
        for k in self._acc_keys:
            self._acc[k][...] = 0.0
        self._acc_time_s = 0.0

        self._sync()
        t_r0 = time.perf_counter()

        q_ns_o, _ = self.remap.to_ocean(means["q_ns_wat"], xp, spread=True)
        q_sw_o, _ = self.remap.to_ocean(means["q_sw_wat"], xp, spread=True)
        fw_o, _ = self.remap.to_ocean(means["fw_wat"], xp, spread=True)
        tx_w_geo, _ = self.remap.to_ocean(means["taux_wat"], xp, spread=False)
        ty_w_geo, _ = self.remap.to_ocean(means["tauy_wat"], xp, spread=False)
        tx_i_geo, _ = self.remap.to_ocean(means["taux_ice"], xp, spread=False)
        ty_i_geo, _ = self.remap.to_ocean(means["tauy_ice"], xp, spread=False)
        f_sw_o, _ = self.remap.to_ocean(means["f_sw_down"], xp, spread=False)
        f_lw_o, _ = self.remap.to_ocean(means["f_lw_down"], xp, spread=False)
        t_air_o, _ = self.remap.to_ocean(means["t_air_c"], xp, spread=False)
        q_sl_i_o, _ = self.remap.to_ocean(means["q_sl_ice"], xp, spread=False)
        snow_o, _ = self.remap.to_ocean(means["snowfall"], xp, spread=True)

        d = self.remap.on(xp)
        for atm_f, ocn_f in ((means["q_ns_wat"], q_ns_o), (means["q_sw_wat"], q_sw_o), (means["fw_wat"], fw_o)):
            tot_a = float(xp.sum(xp.where(d["owned"], atm_f, 0.0) * d["area_a"]))
            tot_o = float(xp.sum(ocn_f * d["area_o"] * d["wet_o"]))
            if abs(tot_a) > 1.0e-12:
                self.max_remap_a2o_rel = max(self.max_remap_a2o_rel, abs(tot_a - tot_o) / abs(tot_a))

        taux_w_g, tauy_w_g = self._rotate_geo_to_grid(tx_w_geo, ty_w_geo, self.cos_rot, self.sin_rot)
        taux_i_g, tauy_i_g = self._rotate_geo_to_grid(tx_i_geo, ty_i_geo, self.cos_rot, self.sin_rot)

        self._sync()
        t_o0 = time.perf_counter()

        f_open = xp.clip(1.0 - self._a_ice_prev, 0.0, 1.0)
        fc_ocean = {
            "q_ns": f_open * q_ns_o + self._ice_q_ocn_w_m2,
            "q_sw": f_open * q_sw_o,
            "fw": f_open * fw_o + self._ice_fw_ocn,
            # the ice's drag on the ocean is not in taux/tauy: the ocean takes it implicitly from the ice velocity
            # ("ice_u", "ice_v"), so the 2 m top layer cannot overshoot the ice (the explicit stress could)
            "taux": f_open * taux_w_g,
            "tauy": f_open * tauy_w_g,
            "ice_u": self.ice_state["u_ice"],
            "ice_v": self.ice_state["v_ice"],
            "ice": self._a_ice_prev,
            # The ice's frozen water already leaves the ocean through "fw" (fw_to_ocn: -rho_ice dV), which the
            # ocean's virtual salt flux turns into +s_ref rho_ice dV / (rho0 dt): the brine of fresh ice.  Only the
            # salt the ice keeps goes back here (-s_ice rho_ice dV / (rho0 dt)), so the ocean takes
            # (s_ref - s_ice) rho_ice dV / (rho0 dt) once.  3.0.9 also handed "ice_growth_m", which the ocean
            # adds as a second (s_ref - s_ice) rho_ice dV / (rho0 dt): the brine was counted twice.
            "salt_flux": self._ice_salt,
        }
        self.ocean_state, diag_o = self.ocean_model.step(self.ocean_state, fc_ocean)

        self._sync()
        t_i0 = time.perf_counter()

        fc_ice = {
            "taux_air": taux_i_g,
            "tauy_air": tauy_i_g,
            "u_ocn": self.ocean_state["u"][0].astype(xp.float64),
            "v_ocn": self.ocean_state["v"][0].astype(xp.float64),
            "eta": self.ocean_state["eta"],
            "t_ocn_c": self.ocean_state["theta"][0],
            "s_ocn": self.ocean_state["salt"][0],
            "f_sw_down": f_sw_o,
            "f_lw_down": f_lw_o,
            "t_air_c": t_air_o,
            "q_sens_lat_up": q_sl_i_o,
            "snowfall_kg_m2_s": snow_o,
            "frazil_j_m2": diag_o["frazil_j_m2"],
        }
        self.ice_state, diag_i = self.ice_model.step(self.ice_state, fc_ice)
        self._ice_q_ocn_w_m2 = diag_i["q_ocn_delta_j_m2"] / self.dt_ocean
        self._ice_fw_ocn = diag_i["fw_to_ocn_kg_m2"] / self.dt_ocean
        self._ice_vol_chg = diag_i["ice_vol_change_m"]
        self._ice_salt = (-float(self.ocean_params.s_ice) * (float(self.ocean_params.rho_ice) / self._rho0)
                          * self._ice_vol_chg / self.dt_ocean)
        self._ice_tau_x = diag_i["tau_io_x"]
        self._ice_tau_y = diag_i["tau_io_y"]
        self._a_ice_prev = diag_i["ice_fraction"]
        self.total_ridging_events += int(diag_i.get("ridging_events", 0))

        self._sync()
        t_r1 = time.perf_counter()

        self._apply_ocean_ice_to_pool(pool, diag_i)

        self._sync()
        t_end = time.perf_counter()

        self.couplings += 1
        if self.cfg.check_path:
            self._check_coupling(diag_i)
        self.ocean_step_ms.append((t_i0 - t_o0) * 1000.0)
        self.ice_step_ms.append((t_r1 - t_i0) * 1000.0)
        self.remap_ms.append(((t_o0 - t_r0) + (t_end - t_r1)) * 1000.0)
        if xp.__name__ == "cupy":
            free_b, total_b = xp.cuda.runtime.memGetInfo()
            self.peak_vram_gib = max(self.peak_vram_gib, (total_b - free_b) / (1024.0 ** 3))

    def _check_coupling(self, diag_i: dict) -> None:
        """``WOOF_GFS_V17_OCEAN_CHECK=FILE`` (off by default): after every coupling, one JSON line of the ocean's and
        the ice's ranges (sea surface temperature and salinity over wet cells, the north-fold row, its velocity
        asymmetry, ice fraction, thickness and volume, the surface current and ice speed, with where the thickest ice
        and the fastest surface current are) and their non-finite counts; a non-finite value, or one no ocean can
        hold (``_CHECK_LIMITS``), stops the run here, naming the coupling and the field, instead of reaching the
        atmosphere.  It reads the state back to the host each coupling (a few milliseconds at a quarter degree),
        which is why it is a word and not the default."""
        g = self.grid
        wet = g.wet
        st_o, st_i = self.ocean_state, self.ice_state
        sst = _host(st_o["theta"][0])
        sss = _host(st_o["salt"][0])
        v0 = _host(st_o["v"][0])
        u0 = _host(st_o["u"][0])
        a_tot = _host(st_i["a_cat"]).sum(axis=0)
        v_tot = _host(st_i["v_cat"]).sum(axis=0)
        h_ice = np.where(wet & (a_tot > 1.0e-6), v_tot / np.maximum(a_tot, 1.0e-6), 0.0)
        spd_o = np.where(wet, np.hypot(u0.astype(np.float64), v0.astype(np.float64)), 0.0)
        spd_i = np.where(wet, np.hypot(_host(st_i["u_ice"]).astype(np.float64),
                                       _host(st_i["v_ice"]).astype(np.float64)), 0.0)

        def _at(a):
            j, i = np.unravel_index(int(np.argmax(np.where(np.isfinite(a), a, np.inf))), a.shape)
            return [round(float(g.lat_t2[j, i]), 3), round(float(g.lon_t2[j, i]), 3)]
        fold = wet[-1, :]
        bad = {name: int(np.size(a) - np.isfinite(a).sum())
               for name, a in (("ocean_" + k, _host(v)) for k, v in st_o.items())
               if np.issubdtype(np.asarray(a).dtype, np.floating)}
        bad.update({"ice_" + k: int(np.size(a) - np.isfinite(a).sum())
                    for k, a in ((k, _host(v)) for k, v in st_i.items())
                    if np.issubdtype(np.asarray(a).dtype, np.floating)})
        bad = {k: n for k, n in bad.items() if n}
        row = {
            "coupling": int(self.couplings), "atm_steps": int(self.atm_steps),
            "sst_c": [float(np.nanmin(sst[wet])), float(np.nanmax(sst[wet]))],
            "sss_psu": [float(np.nanmin(sss[wet])), float(np.nanmax(sss[wet]))],
            "north_fold_sst_c": ([float(np.nanmin(sst[-1, fold])), float(np.nanmax(sst[-1, fold]))]
                                 if fold.any() else None),
            "north_fold_v_asym_max": float(np.nanmax(np.abs(v0[-1, :] + v0[-1, ::-1]))),
            "ice_fraction": [float(np.nanmin(a_tot[wet])), float(np.nanmax(a_tot[wet]))],
            "ice_volume_km3": float((g.area * np.where(wet, v_tot, 0.0)).sum()) * 1e-9,
            "ice_volume_km3_nh_sh": [float((g.area * np.where(wet & (g.lat_t2 > 0.0), v_tot, 0.0)).sum()) * 1e-9,
                                     float((g.area * np.where(wet & (g.lat_t2 < 0.0), v_tot, 0.0)).sum()) * 1e-9],
            "ice_extent_mkm2_nh_sh": [float((g.area * (wet & (g.lat_t2 > 0.0) & (a_tot >= 0.15))).sum()) * 1e-12,
                                      float((g.area * (wet & (g.lat_t2 < 0.0) & (a_tot >= 0.15))).sum()) * 1e-12],
            "ice_thickness_max_m": float(np.nanmax(h_ice)),
            "ice_thickness_max_at": _at(h_ice),
            "surface_current_max_m_s": float(np.nanmax(spd_o)),
            "surface_current_max_at": _at(spd_o),
            "ice_speed_max_m_s": float(np.nanmax(spd_i)),
            "nonfinite": bad,
        }
        out_of_range = {k: row[k] for k, (lo, hi) in _CHECK_LIMITS.items()
                        if isinstance(row[k], list) and not (lo <= row[k][0] and row[k][1] <= hi)}
        out_of_range.update({k: row[k] for k, (lo, hi) in _CHECK_LIMITS.items()
                             if isinstance(row[k], float) and not (lo <= row[k] <= hi)})
        row["out_of_range"] = out_of_range
        p = Path(self.cfg.check_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a") as f:
            f.write(json.dumps(row) + chr(10))
        if bad:
            raise FloatingPointError(f"coupled ocean: non-finite values after coupling {self.couplings} "
                                     f"(atmosphere step {self.atm_steps}): {bad}")
        if out_of_range:
            raise FloatingPointError(f"coupled ocean: values no ocean can hold after coupling {self.couplings} "
                                     f"(atmosphere step {self.atm_steps}): {out_of_range}; thickest ice at "
                                     f"{row['ice_thickness_max_at']}, fastest surface current at "
                                     f"{row['surface_current_max_at']}")

    def _apply_ocean_ice_to_pool(self, pool: dict, diag_i: dict) -> None:
        xp = self.xp
        d = self.remap.on(xp)
        owned = d["owned"]

        sst_k_atm = self.remap.to_atmosphere(self.ocean_state["theta"][0] + KELVIN, xp)
        fice_atm = xp.clip(self.remap.to_atmosphere(diag_i["ice_fraction"], xp), 0.0, 1.0)
        vice_atm = xp.maximum(self.remap.to_atmosphere(diag_i["ice_volume_m"], xp), 0.0)
        vsnow_atm = xp.maximum(self.remap.to_atmosphere(diag_i["snow_volume_m"], xp), 0.0)

        a_cat = self.ice_state["a_cat"]
        a_tot = xp.maximum(a_cat.sum(axis=0), 1.0e-12)
        t_sf_mean = (a_cat * (self.ice_state["t_sf"] + KELVIN)).sum(axis=0) / a_tot
        tisfc_atm = self.remap.to_atmosphere(xp.where(a_cat.sum(axis=0) > 1.0e-6, t_sf_mean, 271.35), xp)

        u0 = self.ocean_state["u"][0].astype(xp.float64)
        v0 = self.ocean_state["v"][0].astype(xp.float64)
        u_t = 0.5 * (u0 + self.ocean_model.wx(u0))
        v_t = 0.5 * (v0 + self.ocean_model.sj(v0))
        u_geo, v_geo = self._rotate_grid_to_geo(u_t, v_t, self.cos_rot, self.sin_rot)
        usfco_atm = self.remap.to_atmosphere(u_geo, xp)
        vsfco_atm = self.remap.to_atmosphere(v_geo, xp)

        tref = pool["reference_sea_surface_temperature"]
        tsfco = pool["sea_surface_temperature"]
        sst_clamped = xp.clip(sst_k_atm, 271.2, 320.0)
        if self.cfg.cplflx_mode == "direct":
            tref_new = xp.where(owned, sst_clamped, tref)
            tsfco_new = xp.where(owned, sst_clamped, tsfco)
        else:
            dt_skin = xp.clip(tsfco - tref, -3.0, 5.0)
            tref_new = xp.where(owned, sst_clamped, tref)
            tsfco_new = xp.where(owned, xp.clip(tref_new + dt_skin, 271.2, 325.0), tsfco)

        pool["reference_sea_surface_temperature"][...] = tref_new
        pool["sea_surface_temperature"][...] = tsfco_new
        _pget(pool, "surface_skin_temperature_over_water")[...] = tsfco_new
        if "surface_skin_temperature_after_iteration_over_water" in pool:
            pool["surface_skin_temperature_after_iteration_over_water"][...] = tsfco_new

        # The suite's own cimin (the pool's min_sea_ice_area_fraction); the delivered code read a name the pool
        # does not have and always fell back to 0.15.
        min_ice = float(pool.get("min_sea_ice_area_fraction", 0.15))
        has_ice = fice_atm >= min_ice
        fice_out = xp.where(has_ice, fice_atm, 0.0)
        hice_out = xp.where(has_ice, xp.clip(vice_atm / xp.maximum(fice_atm, 0.01), 0.05, 10.0), 0.0)
        tisfc_out = xp.where(has_ice, xp.clip(tisfc_atm, 210.0, 273.15), 271.35)
        snow_weasd_mm = xp.where(has_ice, xp.clip(vsnow_atm * 330.0 / xp.maximum(fice_atm, 0.01), 0.0, 500.0), 0.0)

        pool["sea_ice_area_fraction_of_sea_area_fraction"][...] = xp.where(
            owned, fice_out, pool["sea_ice_area_fraction_of_sea_area_fraction"]
        )
        pool["sea_ice_thickness"][...] = xp.where(owned, hice_out, pool["sea_ice_thickness"])
        pool["surface_skin_temperature_over_ice"][...] = xp.where(
            owned & has_ice, tisfc_out, pool["surface_skin_temperature_over_ice"]
        )
        if "surface_skin_temperature_after_iteration_over_ice" in pool:
            pool["surface_skin_temperature_after_iteration_over_ice"][...] = xp.where(
                owned & has_ice, tisfc_out, pool["surface_skin_temperature_after_iteration_over_ice"]
            )
        if "water_equivalent_accumulated_snow_depth_over_ice" in pool:
            pool["water_equivalent_accumulated_snow_depth_over_ice"][...] = xp.where(
                owned, snow_weasd_mm, pool["water_equivalent_accumulated_snow_depth_over_ice"]
            )
        if "x_ocean_current" in pool:
            pool["x_ocean_current"][...] = xp.where(owned, usfco_atm, pool["x_ocean_current"])
        if "y_ocean_current" in pool:
            pool["y_ocean_current"][...] = xp.where(owned, vsfco_atm, pool["y_ocean_current"])
        if "area_type" in pool:
            lf = pool["land_area_fraction"]
            pure_ocn = owned & (lf < 0.5)
            pool["area_type"][...] = xp.where(pure_ocn, xp.where(has_ice, 2.0, 0.0), pool["area_type"])

    def receipt(self) -> dict:
        g = self.grid
        st_o = self.ocean_state
        st_i = self.ice_state

        heat, salt, vol = self.ocean_model.contents(st_o)
        bo = _host(st_o["books"])
        ii = self._BOOKS.index
        ocn_heat_rel = abs(heat - bo[ii("heat_content0_j")] - bo[ii("heat_sources_j")]) / max(abs(heat), 1.0)
        ocn_salt_rel = abs(salt - bo[ii("salt_content0")] - bo[ii("salt_sources")]) / max(abs(salt), 1.0)
        ocn_vol_rel = abs(vol - bo[ii("volume0_m3")]) / max(abs(vol), 1.0)

        ice_e, ice_v, ice_sv, ice_s = self.ice_model.contents(st_i)
        bi = _host(st_i["ice_books"])
        ij = self._ICE_BOOKS.index
        ice_e_rel = abs(ice_e - bi[ij("energy0_j")] - bi[ij("energy_sources_j")]) / max(abs(ice_e), 1.0)
        ice_v_rel = abs(ice_v - bi[ij("volume0_m3")] - bi[ij("volume_sources_m3")]) / max(abs(ice_v), 1.0)

        wet = g.wet
        sst = _host(st_o["theta"][0])
        sss = _host(st_o["salt"][0])
        hbl = _host(st_o["hbl"])
        eta = _host(st_o["eta"])
        u0 = _host(st_o["u"][0])
        v0 = _host(st_o["v"][0])
        spd0 = np.hypot(u0, v0)
        a_tot = np.clip(_host(st_i["a_cat"]).sum(axis=0), 0.0, 1.0)
        v_tot = _host(st_i["v_cat"]).sum(axis=0)
        ui = _host(st_i["u_ice"])
        vi = _host(st_i["v_ice"])
        isp = np.hypot(ui, vi)

        arctic = wet & (g.lat_t2 > 65.0)
        fold_wet = wet[-1, :]
        nh_ice_mkm2 = float((g.area * np.where(wet & (g.lat_t2 > 0.0) & (a_tot >= 0.15), 1.0, 0.0)).sum()) * 1e-12
        sh_ice_mkm2 = float((g.area * np.where(wet & (g.lat_t2 < 0.0) & (a_tot >= 0.15), 1.0, 0.0)).sum()) * 1e-12
        ice_vol_km3 = float((g.area * np.where(wet, v_tot, 0.0)).sum()) * 1e-9

        ocean_finite = all(bool(np.isfinite(_host(v)).all()) for v in st_o.values())
        ice_finite = all(bool(np.isfinite(_host(v)).all()) for v in st_i.values())

        return {
            "schema": "gpuwm.gfs_v17_ocean_couple_receipt/v1",
            "grid_shape": [g.nz, g.ny, g.nx],
            "wet_columns": int(wet.sum()),
            "wet_cells_3d": int(g.cells),
            "dt_ocean_s": self.dt_ocean,
            "cplflx_mode": self.cfg.cplflx_mode,
            "atm_steps": int(self.atm_steps),
            "couplings": int(self.couplings),
            "barotropic_substeps": int(self.ocean_model.nsub),
            "mevp_subcycles": int(self.ice_params.n_subcycles),
            "remap_stats": self.remap.stats(),
            "all_finite": bool(ocean_finite and ice_finite),
            "ocean_finite": ocean_finite,
            "ice_finite": ice_finite,
            "conservation_rel": {
                "ocean_heat": ocn_heat_rel,
                "ocean_salt": ocn_salt_rel,
                "ocean_volume": ocn_vol_rel,
                "sea_ice_energy": ice_e_rel,
                "sea_ice_volume": ice_v_rel,
                "remap_a2o_max_rel": self.max_remap_a2o_rel,
                "remap_o2a_const_err": self.max_remap_o2a_const_err,
            },
            "extrema": {
                "sst_c_min": float(sst[wet].min()),
                "sst_c_max": float(sst[wet].max()),
                "sss_psu_min": float(sss[wet].min()),
                "sss_psu_max": float(sss[wet].max()),
                "mld_hbl_m_max": float(hbl[wet].max()),
                "eta_m_min": float(eta[wet].min()),
                "eta_m_max": float(eta[wet].max()),
                "ocean_u0_max_m_s": float(spd0.max()),
                "arctic_gt65N_sst_c_min": float(sst[arctic].min()) if arctic.any() else None,
                "arctic_gt65N_sst_c_max": float(sst[arctic].max()) if arctic.any() else None,
                "north_fold_row_sst_c_min": float(sst[-1, fold_wet].min()) if fold_wet.any() else None,
                "north_fold_row_sst_c_max": float(sst[-1, fold_wet].max()) if fold_wet.any() else None,
                "north_fold_v_asym_max": float(np.abs(v0[-1, :] + v0[-1, ::-1]).max()),
                "sea_ice_nh_extent_mkm2": nh_ice_mkm2,
                "sea_ice_sh_extent_mkm2": sh_ice_mkm2,
                "sea_ice_total_volume_km3": ice_vol_km3,
                "sea_ice_max_drift_m_s": float(isp.max()),
                "sea_ice_ridging_events": int(self.total_ridging_events),
            },
            "timing_ms": {
                "ocean_median_ms": float(np.median(self.ocean_step_ms)) if self.ocean_step_ms else 0.0,
                "sea_ice_median_ms": float(np.median(self.ice_step_ms)) if self.ice_step_ms else 0.0,
                "remap_median_ms": float(np.median(self.remap_ms)) if self.remap_ms else 0.0,
                "ocean_total_s": float(np.sum(self.ocean_step_ms)) * 1e-3,
                "sea_ice_total_s": float(np.sum(self.ice_step_ms)) * 1e-3,
                "remap_total_s": float(np.sum(self.remap_ms)) * 1e-3,
            },
            "peak_device_vram_gib": float(self.peak_vram_gib),
        }

    def write_receipt(self, path: str | Path) -> dict:
        rec = self.receipt()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=2) + "\n")
        if self.cfg.snapshot_path:
            sp = Path(self.cfg.snapshot_path)
            sp.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                sp,
                sst_c=_host(self.ocean_state["theta"][0]).astype(np.float32),
                sss_psu=_host(self.ocean_state["salt"][0]).astype(np.float32),
                hbl_m=_host(self.ocean_state["hbl"]).astype(np.float32),
                eta_m=_host(self.ocean_state["eta"]).astype(np.float32),
                ice_frac=np.clip(_host(self.ice_state["a_cat"]).sum(axis=0), 0.0, 1.0).astype(np.float32),
                ice_vol_m=_host(self.ice_state["v_cat"]).sum(axis=0).astype(np.float32),
            )
        return rec


__all__ = [
    "GfsV17OceanCoupler",
    "MpasTripolarRemap",
    "OceanCouplerConfig",
    "extract_gfs_v17_fluxes",
]


# --- Names of 3.0.19, kept for programs that import them ---


def refuse_resume(payload) -> None:
    """Refuses nothing: a coupled run resumes from its checkpoint since 3.1."""
