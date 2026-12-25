#!/usr/bin/env python3
"""GPU Multi-Radar 3D Z + Multi-Doppler 3D Vr + 33-Level 3D MRMS + In-Cloud RH +
Disjoint-Train ASOS Observation Operators (Forward + Exact Adjoint, Huber VarQC, Pure FP32 CUDA)."""
from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cupy as cp
import netCDF4 as nc
import numpy as np
from scipy.spatial import cKDTree

from ..det_scatter import GatherPlan, add_at_each
from ..fourdvar.obs_norm import ECHO_MIN_DBZ
from .mpas_4dvar_dyn_gpu import MpasGpuGeometry
from .tempo_refl_gpu import tempo_refl_fwd_adj_s

_OBS_CUDA = r"""
// NVRTC built-in math (no #include <math.h> needed)

// 3D interpolation forward: 3 horizontal MPAS cells x 2 vertical levels (6-point trilinear/barycentric)
extern "C" __global__ void obs_interp3d_fwd_f32(
    const int nObs,
    const int nVert,
    const int* __restrict__ c0, const int* __restrict__ c1, const int* __restrict__ c2,
    const float* __restrict__ w0, const float* __restrict__ w1, const float* __restrict__ w2,
    const int* __restrict__ k0, const int* __restrict__ k1,
    const float* __restrict__ wz0, const float* __restrict__ wz1,
    const float* __restrict__ field,
    float* __restrict__ out
) {
    int o = blockDim.x * blockIdx.x + threadIdx.x;
    if (o >= nObs) return;
    int kk0 = k0[o], kk1 = k1[o];
    float z0 = wz0[o], z1 = wz1[o];
    int i0 = c0[o] * nVert;
    int i1 = c1[o] * nVert;
    int i2 = c2[o] * nVert;
    float v0 = z0 * field[i0 + kk0] + z1 * field[i0 + kk1];
    float v1 = z0 * field[i1 + kk0] + z1 * field[i1 + kk1];
    float v2 = z0 * field[i2 + kk0] + z1 * field[i2 + kk1];
    out[o] = w0[o] * v0 + w1[o] * v1 + w2[o] * v2;
}

// Exact adjoint of obs_interp3d_fwd_f32 using FP32 atomicAdd
extern "C" __global__ void obs_interp3d_adj_f32(
    const int nObs,
    const int nVert,
    const int* __restrict__ c0, const int* __restrict__ c1, const int* __restrict__ c2,
    const float* __restrict__ w0, const float* __restrict__ w1, const float* __restrict__ w2,
    const int* __restrict__ k0, const int* __restrict__ k1,
    const float* __restrict__ wz0, const float* __restrict__ wz1,
    const float* __restrict__ adj_out,
    float* __restrict__ adj_field
) {
    int o = blockDim.x * blockIdx.x + threadIdx.x;
    if (o >= nObs) return;
    float g = adj_out[o];
    if (g == 0.0f) return;
    int kk0 = k0[o], kk1 = k1[o];
    float z0 = wz0[o], z1 = wz1[o];
    float g0 = g * w0[o], g1 = g * w1[o], g2 = g * w2[o];
    int i0 = c0[o] * nVert;
    int i1 = c1[o] * nVert;
    int i2 = c2[o] * nVert;
    atomicAdd(&adj_field[i0 + kk0], g0 * z0);
    atomicAdd(&adj_field[i0 + kk1], g0 * z1);
    atomicAdd(&adj_field[i1 + kk0], g1 * z0);
    atomicAdd(&adj_field[i1 + kk1], g1 * z1);
    atomicAdd(&adj_field[i2 + kk0], g2 * z0);
    atomicAdd(&adj_field[i2 + kk1], g2 * z1);
}

// Huber loss + gradient wrt y_mod:
//   r = (y_mod - y_obs) / sigma
//   if |r| <= delta: L = 0.5 * r^2,            dL/dy = r / sigma
//   else:            L = delta*(|r| - 0.5*d),  dL/dy = sign(r) * delta / sigma
extern "C" __global__ void huber_loss_grad_f32(
    const int nObs,
    const float* __restrict__ y_mod,
    const float* __restrict__ y_obs,
    const float* __restrict__ inv_sigma,
    const float* __restrict__ weight,
    const float delta,
    float* __restrict__ loss_out,
    float* __restrict__ grad_out
) {
    int o = blockDim.x * blockIdx.x + threadIdx.x;
    if (o >= nObs) return;
    float w = weight[o];
    if (w <= 0.0f) {
        loss_out[o] = 0.0f;
        grad_out[o] = 0.0f;
        return;
    }
    float isig = inv_sigma[o];
    float r = (y_mod[o] - y_obs[o]) * isig;
    float ar = fabsf(r);
    if (ar <= delta) {
        loss_out[o] = w * 0.5f * r * r;
        grad_out[o] = w * r * isig;
    } else {
        float sgn = (r > 0.0f) ? 1.0f : -1.0f;
        loss_out[o] = w * delta * (ar - 0.5f * delta);
        grad_out[o] = w * sgn * delta * isig;
    }
}
"""

_OBS_MOD = None


def _get_obs_mod():
    global _OBS_MOD
    if _OBS_MOD is None:
        _OBS_MOD = cp.RawModule(code=_OBS_CUDA, options=("--std=c++17", "--use_fast_math"))
    return _OBS_MOD


@dataclass
class GpuObsInterp3D:
    nObs: int
    nVert: int
    c0: cp.ndarray
    c1: cp.ndarray
    c2: cp.ndarray
    w0: cp.ndarray
    w1: cp.ndarray
    w2: cp.ndarray
    k0: cp.ndarray
    k1: cp.ndarray
    wz0: cp.ndarray
    wz1: cp.ndarray

    def fwd(self, field: cp.ndarray) -> cp.ndarray:
        if self.nObs == 0:
            return cp.empty((0,), dtype=cp.float32)
        mod = _get_obs_mod()
        kern = mod.get_function("obs_interp3d_fwd_f32")
        out = cp.empty((self.nObs,), dtype=cp.float32)
        tpb = 256
        kern(
            ((self.nObs + tpb - 1) // tpb,), (tpb,),
            (self.nObs, self.nVert, self.c0, self.c1, self.c2,
             self.w0, self.w1, self.w2, self.k0, self.k1, self.wz0, self.wz1,
             field, out),
        )
        return out

    def adj(self, adj_out: cp.ndarray, adj_field: cp.ndarray) -> None:
        """adj_field (cells, nVert) += the transpose of fwd applied to adj_out.

        Each model point sums the observations that read it in a fixed order (det_scatter), so the result is the
        same word for word on every run (a float atomicAdd here made two identical 4D-Var runs differ).
        """
        if self.nObs == 0:
            return
        plan = self.__dict__.get("_det_plan")
        if plan is None:
            nv = np.int64(self.nVert)
            c0, c1, c2 = (c.astype(cp.int64) * nv for c in (self.c0, self.c1, self.c2))
            k0, k1 = self.k0.astype(cp.int64), self.k1.astype(cp.int64)
            tgt = cp.stack([c0 + k0, c0 + k1, c1 + k0, c1 + k1, c2 + k0, c2 + k1], axis=1)
            plan = GatherPlan(tgt.ravel(), cp.repeat(cp.arange(self.nObs, dtype=cp.int64), 6))
            w = cp.stack([self.w0 * self.wz0, self.w0 * self.wz1, self.w1 * self.wz0,
                          self.w1 * self.wz1, self.w2 * self.wz0, self.w2 * self.wz1], axis=1)
            plan.weight("w", w)
            self.__dict__["_det_plan"] = plan
        plan.gather(adj_field, cp.ascontiguousarray(adj_out, dtype=cp.float32), wa=plan.weight("w", None))


def build_obs_interp3d(
    geom: MpasGpuGeometry,
    tree: cKDTree,
    lats: np.ndarray,
    lons: np.ndarray,
    heights_msl: np.ndarray,
) -> Tuple[GpuObsInterp3D, np.ndarray]:
    """Map (lat, lon, z_msl) observations onto the 3D MPAS mesh (3-cell IDW + linear vertical).
    Returns (GpuObsInterp3D, valid_mask_bool)."""
    n_in = len(lats)
    if n_in == 0:
        empty_i = cp.empty((0,), dtype=cp.int32)
        empty_f = cp.empty((0,), dtype=cp.float32)
        return GpuObsInterp3D(0, geom.nVert, empty_i, empty_i, empty_i, empty_f, empty_f, empty_f, empty_i, empty_i, empty_f, empty_f), np.zeros(0, dtype=bool)

    cos_ref = math.cos(math.radians(float(np.mean(geom.lat_deg))))
    pts = np.column_stack([lats, lons * cos_ref])
    dists, idx = tree.query(pts, k=3)
    # Reject points > 0.12 deg (~13 km) outside mesh or on open boundary
    bdy_np = geom.bdyWeight.get()
    valid = (dists[:, 0] < 0.10) & (bdy_np[idx[:, 0]] > 0.05) & np.isfinite(heights_msl)
    if not np.any(valid):
        empty_i = cp.empty((0,), dtype=cp.int32)
        empty_f = cp.empty((0,), dtype=cp.float32)
        return GpuObsInterp3D(0, geom.nVert, empty_i, empty_i, empty_i, empty_f, empty_f, empty_f, empty_i, empty_i, empty_f, empty_f), valid

    d_v = dists[valid]
    i_v = idx[valid].astype(np.int32)
    z_v = heights_msl[valid].astype(np.float64)

    # Inverse-distance-squared weights with smooth epsilon (0.002 deg ~ 220 m)
    invd = 1.0 / (d_v * d_v + 4.0e-6)
    w_h = invd / np.sum(invd, axis=1, keepdims=True)

    # Vertical bracket in the level heights at the report's own place, the same mean of the three cells the fields get.
    # Taken from the nearest cell alone, the value read over sloping ground belonged to another height.
    z_cols = sum(w_h[:, i, None].astype(np.float32) * geom.z_mid_np[i_v[:, i]] for i in range(3))  # (n_valid, nVert)
    nv = geom.nVert
    # Vectorized searchsorted along vertical column
    k_hi = np.sum(z_cols < z_v[:, None], axis=1)
    k0 = np.clip(k_hi - 1, 0, nv - 2).astype(np.int32)
    k1 = (k0 + 1).astype(np.int32)
    rows = np.arange(len(z_v))
    z0 = z_cols[rows, k0]
    z1 = z_cols[rows, k1]
    frac = np.clip((z_v - z0) / np.maximum(1.0, z1 - z0), 0.0, 1.0)
    wz1 = frac.astype(np.float32)
    wz0 = (1.0 - frac).astype(np.float32)

    interp = GpuObsInterp3D(
        nObs=int(len(z_v)), nVert=nv,
        c0=cp.asarray(i_v[:, 0]), c1=cp.asarray(i_v[:, 1]), c2=cp.asarray(i_v[:, 2]),
        w0=cp.asarray(w_h[:, 0].astype(np.float32)),
        w1=cp.asarray(w_h[:, 1].astype(np.float32)),
        w2=cp.asarray(w_h[:, 2].astype(np.float32)),
        k0=cp.asarray(k0), k1=cp.asarray(k1),
        wz0=cp.asarray(wz0), wz1=cp.asarray(wz1),
    )
    return interp, valid


# A WSR-88D half-power beam is 0.925 degrees wide; seen twice, out and back, the power falls as a Gaussian of
# width/(4 sqrt(ln 2)) about the axis. Five Gauss-Hermite points carry its mean over a profile.
BEAM_SIGMA_RAD = math.radians(0.925) / (4.0 * math.sqrt(math.log(2.0)))
BEAM_NODES = np.array([-2.8569700, -1.3556262, 0.0, 1.3556262, 2.8569700])
BEAM_NODE_WEIGHTS = np.array([0.01125741, 0.22207592, 0.53333333, 0.22207592, 0.01125741])
R_EFF_M = 4.0 / 3.0 * 6371000.0


class BeamInterp3D:
    """Interpolation averaged over the height of the radar beam: each report reads the model at five heights with fixed
    weights. ``fwd`` and ``adj`` stand in for GpuObsInterp3D's; ``points`` holds the five reads of each report in a row."""

    def __init__(self, points: GpuObsInterp3D, node_weights: np.ndarray) -> None:
        self.points, self.nVert = points, points.nVert
        self.nObs = int(points.nObs) // len(BEAM_NODES)
        self.node_weights = cp.asarray(node_weights, dtype=cp.float32)        # (nObs, 5), each row sums to 1

    @property
    def c0(self) -> cp.ndarray:
        return self.points.c0[:: len(BEAM_NODES)]                             # the nearest cell of each report

    def fwd(self, field: cp.ndarray) -> cp.ndarray:
        return cp.sum(self.points.fwd(field).reshape(self.nObs, -1) * self.node_weights, axis=1)

    def adj(self, adj_out: cp.ndarray, adj_field: cp.ndarray) -> None:
        self.points.adj((cp.asarray(adj_out, dtype=cp.float32)[:, None] * self.node_weights).ravel(), adj_field)


def slant_range_m(station_ids, lats, lons, heights_msl, station_alt_m, sin_local_el) -> np.ndarray:
    """Distance from each report to its radar: by the radar's place where the table has it, else from the height above
    the radar and the beam's elevation at the report (4/3 earth)."""
    from woof_rda.obs.nexrad_sites import NEXRAD_SITES

    ids, inv = np.unique(np.asarray(station_ids).astype(str), return_inverse=True)
    site = np.array([NEXRAD_SITES.get(i, (np.nan, np.nan, np.nan))[:2] for i in ids], dtype=np.float64).reshape(-1, 2)[inv]
    dh = np.asarray(heights_msl, dtype=np.float64) - np.asarray(station_alt_m, dtype=np.float64)
    la, lo = np.radians(lats), np.radians(lons)
    a, o = np.radians(site[:, 0]), np.radians(site[:, 1])
    ang = 2.0 * np.arcsin(np.sqrt(np.sin((la - a) / 2) ** 2 + np.cos(la) * np.cos(a) * np.sin((lo - o) / 2) ** 2))
    by_place = np.hypot(6371000.0 * ang, dh)
    up = (R_EFF_M + dh) * np.asarray(sin_local_el, dtype=np.float64)
    by_beam = up - np.sqrt(np.maximum(up * up - ((R_EFF_M + dh) ** 2 - R_EFF_M ** 2), 0.0))
    return np.where(np.isfinite(by_place), by_place, by_beam)


def start_air(start_nc: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Temperature (K) and dry density (kg/m3) of a start file, cells first."""
    with nc.Dataset(str(start_nc), "r") as ds:
        th, qv, rho = (np.asarray(ds[k][0], dtype=np.float32) for k in ("theta", "qv", "rho"))
    return th * (287.0 * rho * th * (1.0 + 1.6084 * qv) / 1.0e5) ** (287.0 / 717.5), rho


def fall_speed_ms(dbz: np.ndarray, temp_k: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Speed (m/s, downward) at which the echo falls through the air: 2.6 Z^0.107 in rain (Joss and Waldvogel 1970),
    0.817 Z^0.063 in snow (Atlas and others 1973), (1.2/density)^0.4 for thin air (Foote and du Toit 1969). The change
    from snow to rain runs over the first 2 K above freezing. Zero where the report carries no reflectivity."""
    z = np.power(10.0, 0.1 * np.clip(np.where(np.isfinite(dbz), dbz, 0.0), 0.0, 55.0))
    rain = np.clip((temp_k - 273.15) / 2.0, 0.0, 1.0)
    v = (rain * 2.6 * z ** 0.107 + (1.0 - rain) * 0.817 * z ** 0.063) * (1.2 / np.maximum(rho, 0.1)) ** 0.4
    return np.where(np.isfinite(dbz) & (dbz >= 5.0), v, 0.0)


#: A radial wind farther than this many folding speeds from the first guess is taken for one unfolded a whole fold (two) wrongly.
#: 14 volumes of five storm cases (15 Mar 2025 twice, 21 and 26 May 2024, 17 May 2025), 655,000 reports, unfolded against a wind fitted to
#: their own folded speeds, and as first guess a two hour old HRRR or an hourly forecast of another model: 98 of 100 wrong ones are caught and 4 of
#: 10,000 right ones lost (6 to 7 where the echo is 35 dBZ or more).
FOLD_CHECK = 1.25
FOLD_CHECK_MS = 35.0         # the same in m/s, for files that do not say the folding speed


def first_guess_wind(start_nc: Path, geom, tree, lats, lons, heights_msl) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """East and north wind (m/s) of the first guess at each report: nearest cell, nearest level. None when the file has no wind."""
    from ...obs.start_wind import cell_wind
    with nc.Dataset(str(start_nc), "r") as ds:
        if "u" not in ds.variables and "uReconstructZonal" not in ds.variables:
            return None
        u, v = cell_wind(ds)
    cell = tree.query(np.column_stack([lats, lons * math.cos(math.radians(float(np.mean(geom.lat_deg))))]))[1]
    lev = np.concatenate([np.argmin(np.abs(geom.z_mid_np[cell[part]] - heights_msl[part, None]), axis=1)
                          for part in np.array_split(np.arange(cell.size), 1 + cell.size // 50000)])
    return u[cell, lev], v[cell, lev]


def far_from_first_guess(start_nc: Path, geom, tree, lats, lons, heights_msl, sin_az, cos_az, vr, nyquist) -> np.ndarray:
    """Which radial winds are left out because the first guess is a fold away: a wrongly unfolded wind is 44 to 66 m/s off and pulls
    the analysis the wrong way. They are left out, not turned: beside a storm the first guess has elsewhere, a right report can be
    nearer to the wrong fold."""
    wind = first_guess_wind(start_nc, geom, tree, lats, lons, heights_msl)
    if wind is None:
        return np.zeros(np.shape(vr), dtype=bool)
    limit = np.full(np.shape(vr), FOLD_CHECK_MS) if nyquist is None else FOLD_CHECK * nyquist
    return np.abs(vr - wind[0] * sin_az - wind[1] * cos_az) > limit


def build_beam_interp3d(geom, tree, lats, lons, heights_msl, range_m) -> Tuple[Any, np.ndarray]:
    """build_obs_interp3d for a radar's radial wind: the model is averaged over the beam, 2.5 km deep between half-power
    points at 155 km. The part of the beam below the model's ground is left out."""
    centre, valid = build_obs_interp3d(geom, tree, lats, lons, heights_msl)
    if centre.nObs == 0:
        return centre, valid
    n = len(BEAM_NODES)
    z = heights_msl[valid][:, None] + BEAM_NODES * (BEAM_SIGMA_RAD * np.maximum(range_m[valid], 0.0))[:, None]
    points, _ = build_obs_interp3d(geom, tree, np.repeat(lats[valid], n), np.repeat(lons[valid], n), z.ravel())
    near = cp.asnumpy(centre.c0)
    ground = (geom.z_mid_np[near, 0] - geom.z_agl_np[near, 0]).astype(np.float64)
    w = BEAM_NODE_WEIGHTS * ((z >= ground[:, None]) | (BEAM_NODES == 0.0))
    return BeamInterp3D(points, w / w.sum(axis=1, keepdims=True)), valid


def huber_loss_and_grad(
    y_mod: cp.ndarray, y_obs: cp.ndarray, inv_sigma: cp.ndarray, weight: cp.ndarray, delta: float
) -> Tuple[float, cp.ndarray]:
    n = int(y_mod.size)
    if n == 0:
        return 0.0, cp.empty((0,), dtype=cp.float32)
    mod = _get_obs_mod()
    kern = mod.get_function("huber_loss_grad_f32")
    loss = cp.empty((n,), dtype=cp.float32)
    grad = cp.empty((n,), dtype=cp.float32)
    tpb = 256
    kern(((n + tpb - 1) // tpb,), (tpb,), (n, y_mod, y_obs, inv_sigma, weight, np.float32(delta), loss, grad))
    return float(cp.sum(loss.astype(cp.float64)).get()), grad


@dataclass
class RadarZSlotObs:
    interp: GpuObsInterp3D
    z_obs: cp.ndarray          # dBZ (floored at 0.0)
    inv_sigma: cp.ndarray      # 1 / sigma_z
    weight: cp.ndarray
    is_clear_air: cp.ndarray   # bool
    n_echo: int
    n_clear: int
    counts_from_dbz: float = ECHO_MIN_DBZ   # an echo of this strength and more counts when the weight is set


@dataclass
class RadarVrSlotObs:
    interp: GpuObsInterp3D
    vr_obs: cp.ndarray
    inv_sigma: cp.ndarray
    weight: cp.ndarray
    sin_az_cos_el: cp.ndarray
    cos_az_cos_el: cp.ndarray
    sin_el: cp.ndarray


@dataclass
class AsosSlotObs:
    cell_idx: cp.ndarray       # (n,) int32
    t_obs: cp.ndarray          # K (NaN if missing)
    qv_obs: cp.ndarray         # kg/kg
    u_obs: cp.ndarray          # m/s
    v_obs: cp.ndarray          # m/s
    valid_t: cp.ndarray        # float32 0/1
    valid_qv: cp.ndarray
    valid_uv: cp.ndarray
    n_obs: int


@dataclass
class Mrms3DGridObs:
    """33-level 3D MRMS volume mapped directly onto the 3D MPAS (nCells, nVert) grid at t_end.
    Enables dense gap-free 3D Z + variational in-cloud RH moistening & clear-air suppression."""
    z_obs_3d: cp.ndarray       # (nCells, nVert) float32, -999 where unobserved
    valid_mask: cp.ndarray     # (nCells, nVert) float32 0/1
    echo_mask: cp.ndarray      # (nCells, nVert) float32 0/1 (Z >= 15 dBZ)
    clear_mask: cp.ndarray     # (nCells, nVert) float32 0/1 (Z < 5 dBZ)
    comp_obs_2d: np.ndarray    # (nCells,) float32 composite MRMS on MPAS cells


def build_mpas_kdtree(geom: MpasGpuGeometry) -> cKDTree:
    cos_ref = math.cos(math.radians(float(np.mean(geom.lat_deg))))
    return cKDTree(np.column_stack([geom.lat_deg, geom.lon_deg * cos_ref]))


def reports_used(obs_win_dir: Path, geom: MpasGpuGeometry, tree: cKDTree, name: str, spans) -> int:
    """How many reports of ``name`` (radar_z or radar_vr) the analysis read: on the mesh and inside one of the ``spans``
    (first, last second). One report in two spans counts once."""
    p = obs_win_dir / f"{name}.nc4"
    if not p.is_file() or not spans:
        return 0
    with nc.Dataset(str(p), "r") as ds:
        md = ds.groups["MetaData"]
        lats, lons, hgts, t_ep = (np.asarray(md[v][:], dtype=np.float64) for v in ("latitude", "longitude", "height", "dateTime"))
    m = np.zeros(t_ep.size, dtype=bool)
    for a, b in spans:
        m |= (t_ep >= a) & (t_ep <= b)
    m &= (hgts >= 200.0) & (hgts <= 15500.0)
    if not m.any():
        return 0
    away, cell = tree.query(np.column_stack([lats[m], lons[m] * math.cos(math.radians(float(np.mean(geom.lat_deg))))]))
    return int(((away < 0.10) & (cp.asnumpy(geom.bdyWeight)[cell] > 0.05)).sum())


def load_nexrad_window_slots(
    obs_win_dir: Path,
    geom: MpasGpuGeometry,
    tree: cKDTree,
    slot_epochs: List[float],
    half_slot_sec: float = 95.0,
    sigma_z_echo: float = 4.0,
    sigma_z_clear: float = 4.5,
    sigma_vr: float = 2.0,
    w_z: float = 1.0,
    w_vr: float = 1.0,
    start_nc: Optional[Path] = None,
    echo_weight_from_reports_read: bool = True,
    radial_wind_over_beam: bool = True,
) -> Tuple[List[Optional[RadarZSlotObs]], List[Optional[RadarVrSlotObs]]]:
    """Load 3D NEXRAD Z (echo + clear air) and 3D dealiased Vr grouped NetCDF4 obs files into 4D-Var time slots.
    The last two are rules of storm_rules.py."""
    counts_from = ECHO_MIN_DBZ if echo_weight_from_reports_read else -np.inf
    n_slots = len(slot_epochs)
    z_slots: List[Optional[RadarZSlotObs]] = [None] * n_slots
    vr_slots: List[Optional[RadarVrSlotObs]] = [None] * n_slots

    p_z = obs_win_dir / "radar_z.nc4"
    if p_z.is_file():
        with nc.Dataset(str(p_z), "r") as ds:
            md = ds.groups["MetaData"]
            ov = ds.groups["ObsValue"]
            lats = np.asarray(md["latitude"][:], dtype=np.float64)
            lons = np.asarray(md["longitude"][:], dtype=np.float64)
            hgts = np.asarray(md["height"][:], dtype=np.float64)
            t_ep = np.asarray(md["dateTime"][:], dtype=np.float64)
            zval = np.asarray(ov["reflectivity"][:], dtype=np.float64)
            is_ca = np.asarray(md["isClearAir"][:], dtype=np.int32) if "isClearAir" in md.variables else (zval < 2.0).astype(np.int32)
        zval = np.clip(np.where(np.isfinite(zval), zval, 0.0), 0.0, 75.0)
        for s, ts in enumerate(slot_epochs):
            m = (np.abs(t_ep - ts) <= half_slot_sec) & (hgts >= 400.0) & (hgts <= 15500.0)
            if not np.any(m):
                continue
            interp, val = build_obs_interp3d(geom, tree, lats[m], lons[m], hgts[m])
            if interp.nObs == 0:
                continue
            zv = zval[m][val].astype(np.float32)
            ca = (is_ca[m][val] > 0)
            sig = np.where(ca, sigma_z_clear, sigma_z_echo).astype(np.float32)
            z_slots[s] = RadarZSlotObs(
                interp=interp,
                z_obs=cp.asarray(zv),
                inv_sigma=cp.asarray(1.0 / sig),
                weight=cp.full((interp.nObs,), np.float32(w_z), dtype=cp.float32),
                is_clear_air=cp.asarray(ca),
                n_echo=int(np.sum(~ca & (zv >= counts_from))),       # the reports the cost reads
                n_clear=int(np.sum(ca)),
                counts_from_dbz=counts_from,
            )

    p_vr = obs_win_dir / "radar_vr.nc4"
    if p_vr.is_file():
        with nc.Dataset(str(p_vr), "r") as ds:
            md = ds.groups["MetaData"]
            ov = ds.groups["ObsValue"]
            lats = np.asarray(md["latitude"][:], dtype=np.float64)
            lons = np.asarray(md["longitude"][:], dtype=np.float64)
            hgts = np.asarray(md["height"][:], dtype=np.float64)
            t_ep = np.asarray(md["dateTime"][:], dtype=np.float64)
            vr_v = np.asarray(ov["radialVelocity"][:], dtype=np.float64)
            saz = np.asarray(md["sinAzimuthCosTilt"][:], dtype=np.float64)
            caz = np.asarray(md["cosAzimuthCosTilt"][:], dtype=np.float64)
            sel = np.asarray(md["sinTilt"][:], dtype=np.float64)
            dbz = np.ma.filled(np.ma.asarray(md["reflectivity"][:], dtype=np.float64), np.nan) if "reflectivity" in md.variables else None
            rng = slant_range_m(md["stationIdentification"][:], lats, lons, hgts, np.asarray(md["stationElevation"][:]), sel)
            nyq = np.asarray(md["nyquistVelocity"][:], dtype=np.float64) if "nyquistVelocity" in md.variables else None
        air = None
        if start_nc is not None and dbz is not None:                       # temperature and density, for the fall speed
            air = start_air(start_nc)
        if start_nc is not None and vr_v.size:
            far = far_from_first_guess(start_nc, geom, tree, lats, lons, hgts, saz, caz, vr_v, nyq)
            print(f"radial wind: {int(far.sum())} of {far.size} reports are a fold away from the first guess and are left out", flush=True)
            vr_v = np.where(far, np.nan, vr_v)
        for s, ts in enumerate(slot_epochs):
            m = (
                (np.abs(t_ep - ts) <= half_slot_sec)
                & np.isfinite(vr_v) & (np.abs(vr_v) <= 75.0)
                & (hgts >= 300.0) & (hgts <= 15000.0)
                & (np.abs(sel) <= 0.35)
            )
            if not np.any(m):
                continue
            if radial_wind_over_beam:
                interp, val = build_beam_interp3d(geom, tree, lats[m], lons[m], hgts[m], rng[m])
            else:
                interp, val = build_obs_interp3d(geom, tree, lats[m], lons[m], hgts[m])
            if interp.nObs == 0:
                continue
            vr_o = vr_v[m][val]
            if air is not None and radial_wind_over_beam:                  # the model's wind is the air's: take the fall out
                cell = cp.asnumpy(interp.c0)
                lev = np.concatenate([np.argmin(np.abs(geom.z_mid_np[c] - z[:, None]), axis=1) for c, z in zip(
                    np.array_split(cell, 1 + cell.size // 50000), np.array_split(hgts[m][val], 1 + cell.size // 50000))])
                vr_o = vr_o + sel[m][val] * fall_speed_ms(dbz[m][val], air[0][cell, lev], air[1][cell, lev])
            vr_slots[s] = RadarVrSlotObs(
                interp=interp,
                vr_obs=cp.asarray(vr_o.astype(np.float32)),
                inv_sigma=cp.full((interp.nObs,), np.float32(1.0 / sigma_vr), dtype=cp.float32),
                weight=cp.full((interp.nObs,), np.float32(w_vr), dtype=cp.float32),
                sin_az_cos_el=cp.asarray(saz[m][val].astype(np.float32)),
                cos_az_cos_el=cp.asarray(caz[m][val].astype(np.float32)),
                sin_el=cp.asarray(sel[m][val].astype(np.float32)),
            )

    return z_slots, vr_slots


def load_mrms_33level_on_mpas(
    mrms_nc_path: Path,
    geom: MpasGpuGeometry,
) -> Optional[Mrms3DGridObs]:
    """Interpolate a packed 33-level 3D MRMS NetCDF onto the exact 3D MPAS (nCells, nVert) grid."""
    if not mrms_nc_path.is_file():
        return None
    with nc.Dataset(str(mrms_nc_path), "r") as ds:
        lat_k = "latitude" if "latitude" in ds.variables else "lat"
        lon_k = "longitude" if "longitude" in ds.variables else "lon"
        mlats = np.asarray(ds[lat_k][:], dtype=np.float64)
        mlons = np.asarray(ds[lon_k][:], dtype=np.float64)
        # Support either height_m or level_km
        if "height_m" in ds.variables:
            mz = np.asarray(ds["height_m"][:], dtype=np.float64)
        elif "height_km" in ds.variables:
            mz = np.asarray(ds["height_km"][:], dtype=np.float64) * 1000.0
        elif "height" in ds.variables:
            mz = np.asarray(ds["height"][:], dtype=np.float64)
        else:
            mz = np.asarray(ds["z_m"][:], dtype=np.float64)
        z3_name = next((k for k in ("reflectivity_3d", "refl_3d", "mrms_3d", "reflectivity") if k in ds.variables), None)
        comp_name = next((k for k in ("reflectivity_composite", "refl_composite", "composite_reflectivity", "mrms_comp") if k in ds.variables), None)
        z3 = np.asarray(ds[z3_name][:], dtype=np.float32) if z3_name else None
        comp = np.asarray(ds[comp_name][:], dtype=np.float32) if comp_name else None
        if z3 is not None and z3.ndim == 4:
            z3 = z3[0]
        if comp is not None and comp.ndim == 3:
            comp = comp[0]

    if z3 is None:
        return None

    # Horizontal nearest lookup on regular MRMS grid (1 km grid -> nearest is < 0.7 km)
    dlat = mlats[1] - mlats[0]
    dlon = mlons[1] - mlons[0]
    iy = np.round((geom.lat_deg - mlats[0]) / dlat).astype(np.int64)
    ix = np.round((geom.lon_deg - mlons[0]) / dlon).astype(np.int64)
    in_h = (iy >= 0) & (iy < len(mlats)) & (ix >= 0) & (ix < len(mlons))
    iy_c = np.clip(iy, 0, len(mlats) - 1)
    ix_c = np.clip(ix, 0, len(mlons) - 1)

    # Extract MRMS column for every MPAS cell: shape (nCells, nz_mrms)
    # Check dimension order of z3: (nz, ny, nx)
    mrms_cols = z3[:, iy_c, ix_c].T.copy()  # (nCells, nz_mrms)
    comp_1d = comp[iy_c, ix_c] if comp is not None else np.nanmax(mrms_cols, axis=1)
    comp_1d = np.where(in_h & np.isfinite(comp_1d) & (comp_1d > -90.0), np.maximum(0.0, comp_1d), np.nan).astype(np.float32)

    # Sub-beam and clear-air fill (k=0..12 are always observed)
    is_ca_col = in_h & np.isfinite(comp_1d) & (comp_1d < 5.0)
    mrms_cols[is_ca_col, :] = 0.0
    valid_m3 = np.isfinite(mrms_cols) & (mrms_cols > -90.0)
    has_any = np.any(valid_m3, axis=1)
    first_v = np.argmax(valid_m3, axis=1)
    lowest_val = np.where(has_any, np.clip(mrms_cols[np.arange(geom.nCells), first_v], 0.0, 75.0), -999.0)
    lvl_idx = np.arange(mrms_cols.shape[1])[None, :]
    sub_beam = has_any[:, None] & (~valid_m3) & (lvl_idx < first_v[:, None])
    mrms_cols = np.where(sub_beam, lowest_val[:, None], mrms_cols)

    # Map MRMS 33 levels -> MPAS z_mid_np (nCells, nVert) by nearest height within 600 m
    z_mpas = geom.z_mid_np  # (nCells, nVert)
    # Vectorized nearest level index in mz (sorted ascending)
    idx_hi = np.searchsorted(mz, z_mpas)
    idx_hi = np.clip(idx_hi, 0, len(mz) - 1)
    idx_lo = np.clip(idx_hi - 1, 0, len(mz) - 1)
    d_hi = np.abs(mz[idx_hi] - z_mpas)
    d_lo = np.abs(mz[idx_lo] - z_mpas)
    k_near = np.where(d_lo <= d_hi, idx_lo, idx_hi)
    d_near = np.minimum(d_lo, d_hi)

    rows = np.arange(geom.nCells)[:, None]
    z_on_mpas = mrms_cols[rows, k_near]
    # Cap every 3D level by comp_1d so no level ever overshoots composite MRMS.
    comp_cap = np.where(np.isfinite(comp_1d), comp_1d, 75.0)[:, None]
    z_on_mpas = np.where(np.isfinite(z_on_mpas) & (z_on_mpas > -90.0), np.minimum(z_on_mpas, comp_cap), z_on_mpas)
    bdy_np = geom.bdyWeight.get()[:, None]
    valid = (
        in_h[:, None]
        & (bdy_np > 0.05)
        & ((d_near <= 1800.0) | (z_mpas < mz[0]))
        & (geom.z_agl_np <= 15500.0)
        & np.isfinite(z_on_mpas)
        & (z_on_mpas > -90.0)
    )
    z_clean = np.where(valid, np.clip(z_on_mpas, 0.0, 75.0), -999.0).astype(np.float32)
    echo_m = (valid & (z_clean >= 15.0)).astype(np.float32)
    clear_m = (valid & (z_clean < 5.0)).astype(np.float32)

    return Mrms3DGridObs(
        z_obs_3d=cp.asarray(z_clean),
        valid_mask=cp.asarray(valid.astype(np.float32)),
        echo_mask=cp.asarray(echo_m),
        clear_mask=cp.asarray(clear_m),
        comp_obs_2d=comp_1d,
    )


TOP_BEAM_DEG = 19.5          # no weather radar of the network looks higher; above this beam it sees nothing
NEW_SWEEP_S = 100.0          # reports of one sweep over one cell lie within this many seconds of each other


def top_seen_m(station_ids, lats, lons) -> np.ndarray:
    """Height (m, sea level) of the highest beam of the best placed radar over each point; infinite where no radar's place is known."""
    from woof_rda.obs.nexrad_sites import NEXRAD_SITES
    top = np.full(lats.shape, -np.inf)
    for name in np.unique(np.asarray(station_ids).astype(str)):
        if name not in NEXRAD_SITES:
            return np.full(lats.shape, np.inf)
        la, lo, alt = NEXRAD_SITES[name][:3]
        x = np.hypot(lats - la, (lons - lo) * math.cos(math.radians(la))) * 111195.0
        top = np.maximum(top, alt + x * math.tan(math.radians(TOP_BEAM_DEG)) + x * x / (2.0 * 4.0 / 3.0 * 6371229.0))
    return top


def echo_columns(geom, tree, lats, lons, heights, age_s, dbz, levels, box_km: float = 3.0) -> np.ndarray:
    """(cells, levels) reflectivity of the radar boxes, -999 where none was seen. A cell takes the mean of its own boxes, in
    power, of the newest sweep that saw it; a cell smaller than the boxes takes the box it lies in. Taking the mean in dBZ of
    the boxes round three cells made strong cores small: on 20 Aug 2026 over Florida 434 km2 of 50 dBZ or more where the
    reports hold 648 to 725."""
    nz = levels.size
    cos_ref = math.cos(math.radians(float(np.mean(geom.lat_deg))))
    size = np.sqrt(np.asarray(geom.areaCell.get() if hasattr(geom.areaCell, "get") else geom.areaCell, dtype=np.float64))
    k = np.clip(np.rint((heights - levels[0]) / (levels[1] - levels[0])).astype(np.int64), 0, nz - 1)
    at = np.column_stack([lats, lons * cos_ref])
    d, c = tree.query(at)
    own = d * 111.195e3 < np.maximum(3500.0, 0.7 * size[c])
    key = c * nz + k
    newest = np.full(geom.nCells * nz, np.inf)
    np.minimum.at(newest, key[own], age_s[own])
    use = own & (age_s <= newest[key] + NEW_SWEEP_S)
    n = np.bincount(key[use], minlength=geom.nCells * nz)
    power = np.bincount(key[use], weights=10.0 ** (0.1 * dbz[use]), minlength=geom.nCells * nz)
    out = np.where(n > 0, 10.0 * np.log10(np.maximum(power, 1e-30) / np.maximum(n, 1)), -999.0).reshape(-1, nz)
    bare = np.nonzero(~(n.reshape(-1, nz) > 0).any(axis=1))[0]
    if bare.size:
        there = np.column_stack([geom.lat_deg[bare], geom.lon_deg[bare] * cos_ref])
        for lev in np.unique(k[use]):
            m = np.nonzero(use & (k == lev))[0]
            dist, i = cKDTree(at[m]).query(there, distance_upper_bound=box_km * math.sqrt(0.5) / 111.195)
            hit = np.isfinite(dist)
            out[bare[hit], lev] = dbz[m[i[hit]]]
    return out


def fill_echo_columns(col: np.ndarray, levels: np.ndarray, top_m: np.ndarray) -> np.ndarray:
    """``col`` with every level of a column that holds echo filled: the lowest report below it, a straight line between two
    beams, no echo above the highest one as far up as a radar looks, and nothing said (-999) higher than that."""
    has = col > -90.0
    lev = np.arange(levels.size)[None, :]
    below = np.maximum.accumulate(np.where(has, lev, -1), axis=1)
    above = np.minimum.accumulate(np.where(has, lev, levels.size)[:, ::-1], axis=1)[:, ::-1]
    row = np.arange(col.shape[0])[:, None]
    lo, hi = col[row, np.maximum(below, 0)], col[row, np.minimum(above, levels.size - 1)]
    f = (lev - below) / np.maximum(above - below, 1)
    out = np.where(has, col, lo * (1.0 - f) + hi * f)
    out = np.where(below < 0, hi, out)
    out = np.where(above >= levels.size, np.where(levels[None, :] <= top_m[:, None], 0.0, -999.0), out)
    return np.where(has, col, np.where(has.any(axis=1)[:, None], out, -999.0))


def load_nexrad_3d_as_mrms_grid(
    obs_win_dir: Path,
    geom: MpasGpuGeometry,
    tree: cKDTree,
    t_end_epoch: float,
    lookback_sec: float = 420.0,
    box_km: float = 3.0,
) -> Optional[Mrms3DGridObs]:
    """The echo volume at ``t_end_epoch`` on the model's cells and levels, from the radar reports of radar_z.nc4 alone.

    ``lookback_sec`` is one whole scan (4.5 to 6 minutes in the rain patterns) and a little: only after a whole scan does a beam that
    reported nothing mean no echo. With 150 s, half a scan, Tampa alone on 20 Aug 2026 had a fifth of its echo of 15 dBZ or
    more written as empty air and four in five of its tall storms without their tops."""
    p_z = obs_win_dir / "radar_z.nc4"
    if not p_z.is_file():
        return None
    with nc.Dataset(str(p_z), "r") as ds:
        md = ds.groups["MetaData"]
        ov = ds.groups["ObsValue"]
        lats = np.asarray(md["latitude"][:], dtype=np.float64)
        lons = np.asarray(md["longitude"][:], dtype=np.float64)
        hgts = np.asarray(md["height"][:], dtype=np.float64)
        t_ep = np.asarray(md["dateTime"][:], dtype=np.float64)
        zval = np.asarray(ov["reflectivity"][:], dtype=np.float64)
        is_ca = np.asarray(md["isClearAir"][:], dtype=np.int32) if "isClearAir" in md.variables else (zval < 2.0).astype(np.int32)
    p_vr = obs_win_dir / "radar_vr.nc4"                     # the echo reports of all radars are mixed; the wind's name their radar
    radars = [""]
    if p_vr.is_file():
        with nc.Dataset(str(p_vr), "r") as ds:
            radars = ds["MetaData"]["stationIdentification"][:]

    m_echo_t = (
        (t_ep >= t_end_epoch - lookback_sec)
        & (t_ep <= t_end_epoch + 60.0)
        & np.isfinite(zval)
        & (hgts >= 200.0)
        & (hgts <= 15500.0)
        & (is_ca == 0) & (zval >= 5.0)
    )
    m_ca_t = (
        (t_ep >= t_end_epoch - max(300.0, lookback_sec))
        & (t_ep <= t_end_epoch + 60.0)
        & np.isfinite(zval)
        & ((is_ca > 0) | (zval < 5.0))
    )
    if not np.any(m_echo_t) and not np.any(m_ca_t):
        return None

    nC, nV = geom.nCells, geom.nVert
    cos_ref = math.cos(math.radians(float(np.mean(geom.lat_deg))))
    mz = np.arange(500.0, 16001.0, 500.0, dtype=np.float64)
    nz_b = len(mz)

    nex_3d = np.full((nC, nz_b), -999.0, dtype=np.float32)
    if np.any(m_echo_t):
        m = m_echo_t
        nex_3d = echo_columns(geom, tree, lats[m], lons[m], hgts[m], np.maximum(0.0, t_end_epoch - t_ep[m]), np.clip(zval[m], 0.0, 75.0), mz, box_km)
    has_echo_col = np.any(nex_3d >= 5.0, axis=1)
    comp_1d = np.where(has_echo_col, np.max(nex_3d, axis=1), np.nan).astype(np.float32)

    m_ca_low = m_ca_t & (hgts <= 4500.0)
    if np.any(m_ca_low):
        ca_pts = np.column_stack([lats[m_ca_low], lons[m_ca_low] * cos_ref])
        ca_tree = cKDTree(ca_pts)
        d_ca, _ = ca_tree.query(np.column_stack([geom.lat_deg, geom.lon_deg * cos_ref]), k=1)
        is_ca_col = (d_ca < 0.15) & (~has_echo_col)
        nex_3d[is_ca_col, :] = 0.0
        comp_1d[is_ca_col] = 0.0
    else:
        is_ca_col = np.zeros((nC,), dtype=bool)

    top = top_seen_m(radars, geom.lat_deg, geom.lon_deg)
    nex_3d = np.where(has_echo_col[:, None], fill_echo_columns(nex_3d, mz, top), np.where(is_ca_col[:, None], 0.0, -999.0)).astype(np.float32)

    z_mpas = geom.z_mid_np
    idx_hi = np.clip(np.searchsorted(mz, z_mpas), 0, nz_b - 1)
    idx_lo = np.clip(idx_hi - 1, 0, nz_b - 1)
    k_near = np.where(np.abs(mz[idx_lo] - z_mpas) <= np.abs(mz[idx_hi] - z_mpas), idx_lo, idx_hi)
    z_on_mpas = nex_3d[np.arange(nC)[:, None], k_near]
    comp_cap = np.where(np.isfinite(comp_1d), comp_1d, 75.0)[:, None]
    z_on_mpas = np.where(z_on_mpas > -90.0, np.minimum(z_on_mpas, comp_cap), z_on_mpas)

    bdy_np = geom.bdyWeight.get()[:, None]
    in_cov = (has_echo_col | is_ca_col)[:, None]
    valid = (
        in_cov
        & (bdy_np > 0.05)
        & (geom.z_agl_np <= 15500.0)
        & np.isfinite(z_on_mpas)
        & (z_on_mpas > -90.0)
    )
    z_clean = np.where(valid, np.clip(z_on_mpas, 0.0, 75.0), -999.0).astype(np.float32)
    echo_m = (valid & (z_clean >= 15.0)).astype(np.float32)
    clear_m = (valid & (z_clean < 5.0)).astype(np.float32)

    return Mrms3DGridObs(
        z_obs_3d=cp.asarray(z_clean),
        valid_mask=cp.asarray(valid.astype(np.float32)),
        echo_mask=cp.asarray(echo_m),
        clear_mask=cp.asarray(clear_m),
        comp_obs_2d=comp_1d,
    )


def mixing_ratio(specific_humidity) -> np.ndarray:
    """The model's water vapour (kg per kg of dry air) from the station file's (kg per kg of moist air)."""
    q = np.ma.filled(np.ma.asarray(specific_humidity, dtype=np.float64), np.nan)
    return q / (1.0 - q)


AT_SEA = ("MARITIME", "NOS-NWLON", "NOS-PORTS", "NDBC", "CMAN", "SFWMD", "HADS")     # the last two: gauges in lakes and rivers


def station_cells(geom: Any, tree: cKDTree, lats, lons, cos_ref: float, networks=None) -> Tuple[np.ndarray, np.ndarray]:
    """The model cell each surface station is compared with, and its distance in degrees: the nearest cell, but for a station
    on land whose nearest cell is water the nearest LAND cell of the two rings around it.

    THE BREAKAGE THIS PREVENTS: at 3 km the shore is a row of cells that are water as a whole. 38 to 47 land stations of a Florida
    analysis (airports by the beach, towers on the shore, coast towns) were compared with sea air, read 2.2 to 2.6 K
    warmer than it at midday, and heated the air over the water. Buoys, ships, tide and lake gauges keep the nearest cell, and
    so does a station with no land in the two rings (an oil platform)."""
    pts = np.column_stack([np.asarray(lats, dtype=np.float64), np.asarray(lons, dtype=np.float64) * cos_ref])
    dists, idx = tree.query(pts, k=1)
    land = getattr(geom, "land_np", None)
    if land is None or not len(pts):
        return dists, idx
    net = np.array([str(x).upper().removeprefix("MADIS_") for x in (networks if networks is not None else [""] * len(pts))])
    ask = np.flatnonzero((np.asarray(land)[idx] == 0) & ~np.isin(net, AT_SEA) & (dists < 0.08))
    if ask.size:
        d, c = tree.query(pts[ask], k=min(19, len(land)))              # the cell and two rings
        d = np.where(np.asarray(land)[c] == 1, d, np.inf)
        best = np.argmin(d, axis=1); row = np.arange(len(ask)); there = np.isfinite(d[row, best])
        dists[ask[there]], idx[ask[there]] = d[row, best][there], c[row, best][there]
    return dists, idx


STATION_HEIGHT_DIFF_MAX_M = 100.0


def station_on_model_ground(elevation_m, geom: Any, cells) -> np.ndarray:
    """False where a station stands more than 100 m above or below the ground of its model cell (WRFDA's
    max_stheight_diff). Such a station, mostly a ridge or a canyon, measures air the cell does not hold: in the western
    US, 21 Dec and 15 Jul 2026, 28 to 34 of 322 to 365 stations, 2 m temperature 2.1 and 3.9 K off HRRR by day where the
    rest are 1.2 and 1.5, wind 7.0 m/s off where the rest are 3.5. A station with no height is kept."""
    ground = np.asarray(geom.z_mid_np)[cells, 0].astype(np.float64) - np.asarray(geom.z_agl_np)[cells, 0]
    return ~(np.abs(np.asarray(elevation_m, dtype=np.float64) - ground) > STATION_HEIGHT_DIFF_MAX_M)


def load_asos_train_obs(
    asos_train_nc: Path,
    geom: MpasGpuGeometry,
    tree: cKDTree,
    t_center_epoch: float,
    half_win_sec: float = 1200.0,
) -> Optional[AsosSlotObs]:
    """Load strictly 80% training ASOS/METAR observations (20% holdout never touched)."""
    if not asos_train_nc.is_file():
        return None
    with nc.Dataset(str(asos_train_nc), "r") as ds:
        md = ds.groups["MetaData"]
        ov = ds.groups["ObsValue"]
        lats = np.asarray(md["latitude"][:], dtype=np.float64)
        lons = np.asarray(md["longitude"][:], dtype=np.float64)
        t_ep = np.asarray(md["dateTime"][:], dtype=np.float64)
        elev = np.asarray(md["stationElevation"][:], dtype=np.float64) if "stationElevation" in md.variables else np.full_like(lats, np.nan)
        t_v = np.asarray(ov["airTemperature"][:], dtype=np.float64) if "airTemperature" in ov.variables else np.full_like(lats, np.nan)
        q_v = mixing_ratio(ov["specificHumidity"][:]) if "specificHumidity" in ov.variables else np.full_like(lats, np.nan)
        u_v = np.asarray(ov["windEastward"][:], dtype=np.float64) if "windEastward" in ov.variables else np.full_like(lats, np.nan)
        v_v = np.asarray(ov["windNorthward"][:], dtype=np.float64) if "windNorthward" in ov.variables else np.full_like(lats, np.nan)

    m = (np.abs(t_ep - t_center_epoch) <= half_win_sec) & (t_ep <= t_center_epoch)
    if not np.any(m):
        return None
    cos_ref = math.cos(math.radians(float(np.mean(geom.lat_deg))))
    dists, idx = station_cells(geom, tree, lats[m], lons[m], cos_ref)
    bdy_np = geom.bdyWeight.get()
    ok = (dists < 0.08) & (bdy_np[idx] > 0.2) & station_on_model_ground(elev[m], geom, idx)
    if not np.any(ok):
        return None
    c_idx = idx[ok].astype(np.int32)
    tv = t_v[m][ok]; qv = q_v[m][ok]; uv = u_v[m][ok]; vv = v_v[m][ok]
    vt = (np.isfinite(tv) & (tv > 220.0) & (tv < 330.0)).astype(np.float32)
    vq = (np.isfinite(qv) & (qv > 1e-5) & (qv < 0.04)).astype(np.float32)
    vuv = (np.isfinite(uv) & np.isfinite(vv) & (np.abs(uv) < 50.0) & (np.abs(vv) < 50.0)).astype(np.float32)
    return AsosSlotObs(
        cell_idx=cp.asarray(c_idx),
        t_obs=cp.asarray(np.where(vt > 0, tv, 290.0).astype(np.float32)),
        qv_obs=cp.asarray(np.where(vq > 0, qv, 0.01).astype(np.float32)),
        u_obs=cp.asarray(np.where(vuv > 0, uv, 0.0).astype(np.float32)),
        v_obs=cp.asarray(np.where(vuv > 0, vv, 0.0).astype(np.float32)),
        valid_t=cp.asarray(vt),
        valid_qv=cp.asarray(vq),
        valid_uv=cp.asarray(vuv),
        n_obs=int(len(c_idx)),
    )


def eval_radar_z_slot(
    slot: RadarZSlotObs,
    sr: cp.ndarray, ss: cp.ndarray, sg: cp.ndarray,
    rho: cp.ndarray, temp: cp.ndarray,
    n0r: cp.ndarray, n0g: cp.ndarray, rhog: cp.ndarray,
    adj_sr: cp.ndarray, adj_ss: cp.ndarray, adj_sg: cp.ndarray,
    huber_delta: float = 3.0,
    hail_share: Optional[cp.ndarray] = None,
) -> float:
    """Evaluate 3D NEXRAD Reflectivity Huber cost & accumulate exact adjoint into (adj_sr, adj_ss, adj_sg)."""
    Z_grid, _, _, _ = tempo_refl_fwd_adj_s(sr, ss, sg, rho, temp, n0r, n0g, rhog, None, z_floor=1.0, hail_share=hail_share)
    Z_obs_mod = slot.interp.fwd(Z_grid)
    loss, dJ_dZobs = huber_loss_and_grad(Z_obs_mod, slot.z_obs, slot.inv_sigma, slot.weight, huber_delta)
    dJ_dZgrid = cp.zeros_like(Z_grid)
    slot.interp.adj(dJ_dZobs, dJ_dZgrid)
    _, g_sr, g_ss, g_sg = tempo_refl_fwd_adj_s(sr, ss, sg, rho, temp, n0r, n0g, rhog, dJ_dZ=dJ_dZgrid, z_floor=1.0, hail_share=hail_share)
    adj_sr += g_sr
    adj_ss += g_ss
    adj_sg += g_sg
    return loss


def eval_radar_vr_slot(
    slot: RadarVrSlotObs,
    u: cp.ndarray, v: cp.ndarray, w: cp.ndarray,
    adj_u: cp.ndarray, adj_v: cp.ndarray, adj_w: cp.ndarray,
    huber_delta: float = 3.0,
) -> float:
    """Evaluate 3D Multi-Doppler Radial Velocity Huber cost & accumulate exact adjoint into (adj_u, adj_v, adj_w)."""
    u_o = slot.interp.fwd(u)
    v_o = slot.interp.fwd(v)
    w_o = slot.interp.fwd(w)
    vr_mod = u_o * slot.sin_az_cos_el + v_o * slot.cos_az_cos_el + w_o * slot.sin_el
    loss, dJ_dvr = huber_loss_and_grad(vr_mod, slot.vr_obs, slot.inv_sigma, slot.weight, huber_delta)
    slot.interp.adj(dJ_dvr * slot.sin_az_cos_el, adj_u)
    slot.interp.adj(dJ_dvr * slot.cos_az_cos_el, adj_v)
    slot.interp.adj(dJ_dvr * slot.sin_el, adj_w)
    return loss


def storm_missing(z_bg_3d: cp.ndarray) -> cp.ndarray:
    """(cells, 1): 1 where the forecast's own echo column stays under 20 dBZ, 0 from 35 dBZ on. The radar's storms are given
    lift, warmth and moisture only as far as the forecast lacks them: a storm it already has is in part rain falling through
    sinking air, and asked for lift there the analysis pushed up 54 to 68 % of the core points of storms it had right."""
    top = cp.max(z_bg_3d, axis=1, keepdims=True)
    return cp.clip((np.float32(35.0) - top) / np.float32(15.0), np.float32(0.0), np.float32(1.0)).astype(cp.float32)


def bright_band_db(mrms: Mrms3DGridObs, temp: cp.ndarray, z_agl: cp.ndarray) -> cp.ndarray:
    """(cells,): by how much a column's strongest layer is melting snow and not rain. That is so where it lies from 1 km under
    to 500 m over the forecast's 0 C height and is 3 dB or more over the rain below it; at most 4.5 dB, and nothing for a
    column with a deep storm (30 dBZ above 5.5 km). A summer shower, strongest in its rain, is left as the radar saw it."""
    seen = mrms.valid_mask > 0.5
    z = cp.where(seen, mrms.z_obs_3d, np.float32(0.0))
    melting = cp.max(cp.where(temp >= np.float32(273.15), z_agl, np.float32(-1.0e4)), axis=1, keepdims=True)
    under = z_agl < melting - np.float32(1000.0)
    band = ~under & (z_agl <= melting + np.float32(500.0))
    peak = cp.max(z, axis=1)
    over_rain = cp.max(cp.where(band, z, np.float32(0.0)), axis=1) - cp.max(cp.where(under, z, np.float32(0.0)), axis=1)
    is_band = (cp.max(cp.where(band, z, np.float32(0.0)), axis=1) >= peak) & cp.any(under & seen, axis=1) & (over_rain >= np.float32(3.0))
    z_hi = cp.max(cp.where(z_agl >= 5500.0, z, np.float32(0.0)), axis=1)
    shallow = np.float32(1.0) / (np.float32(1.0) + cp.exp(cp.clip((z_hi - np.float32(30.0)) / np.float32(3.5), np.float32(-20.0), np.float32(20.0))))
    cut = cp.minimum(over_rain, cp.clip(np.float32(0.28) * (peak - np.float32(28.0)), np.float32(0.0), np.float32(4.5)))
    return cp.where(is_band, shallow * cut, np.float32(0.0)).astype(cp.float32)


def quiet_air_humidity(mrms: Mrms3DGridObs, rh_bg: cp.ndarray, z_bg_3d: cp.ndarray) -> cp.ndarray:
    """(1, levels): the forecast's mean relative humidity where neither it nor the radar has a storm. A storm the radar does not
    see is dried to this, the air around it, and no further; at least 0.62, which also stands where no such column is."""
    comp = cp.asarray(np.where(np.isfinite(mrms.comp_obs_2d), mrms.comp_obs_2d, 99.0).astype(np.float32))
    quiet = ((comp < 10.0) & (cp.max(z_bg_3d, axis=1) < 10.0)).astype(cp.float32)[:, None] * mrms.clear_mask
    n = cp.sum(quiet, axis=0, keepdims=True)
    mean = cp.sum(quiet * cp.clip(rh_bg, np.float32(0.0), np.float32(1.0)), axis=0, keepdims=True) / cp.maximum(n, np.float32(1.0))
    return cp.maximum(mean, np.float32(0.62)).astype(cp.float32)


def eval_mrms_3d_grid_and_cloud_rh(
    mrms: Mrms3DGridObs,
    sr: cp.ndarray, ss: cp.ndarray, sg: cp.ndarray,
    qv: cp.ndarray, qvs: cp.ndarray,
    rho: cp.ndarray, temp: cp.ndarray, z_agl: cp.ndarray,
    n0r: cp.ndarray, n0g: cp.ndarray, rhog: cp.ndarray,
    z_bg_3d: cp.ndarray,
    adj_sr: cp.ndarray, adj_ss: cp.ndarray, adj_sg: cp.ndarray, adj_qv: cp.ndarray,
    sigma_z_echo: float = 3.0,
    sigma_z_clear: float = 2.6,
    w_mrms_z: float = 1.0,
    w_mrms_comp: float = 4.0,
    w_cloud_rh: float = 1.0,
    sigma_rh_cloud: float = 0.10,
    sigma_rh_clear: float = 0.08,
    huber_delta: float = 3.5,
    hail_share: Optional[cp.ndarray] = None,
    w_bg: Optional[cp.ndarray] = None,
    cloud_base_agl: Optional[cp.ndarray] = None,
    rh_around: Optional[cp.ndarray] = None,
) -> Tuple[float, float]:
    """Evaluate dense 33-level 3D MRMS reflectivity + exact 2D column composite reflectivity
    + calibrated in-cloud saturation (Z>=35 dBZ only) & the drying of storms the radar does not see, to ``rh_around``
    (quiet_air_humidity; 0.62 without it). Air without echo is not taken for dry: radar without echo says no rain. A limit of
    0.72 to 0.78 there took 0.8 to 3.4 mm of vapour from the column and moved it away from 383 GPS receivers. ``w_bg``
    (the forecast's upward wind) and ``cloud_base_agl`` (per cell) hold the saturation to cloud: above the base, and in rising air or a storm the forecast
    lacks. Rain under the base and in a downdraught falls through dry air."""
    loss_z = 0.0
    if w_mrms_z > 0.0 or w_mrms_comp > 0.0:
        Z_grid, _, _, _ = tempo_refl_fwd_adj_s(sr, ss, sg, rho, temp, n0r, n0g, rhog, None, z_floor=1.0, hail_share=hail_share)
        dJ_dZ_tot = cp.zeros_like(Z_grid)

        if w_mrms_z > 0.0:
            inv_sig = cp.where(mrms.echo_mask > 0.5, np.float32(1.0 / sigma_z_echo), np.float32(1.0 / sigma_z_clear))
            w_cell = cp.where(
                mrms.echo_mask > 0.5, np.float32(w_mrms_z),
                cp.where(mrms.clear_mask > 0.5, np.float32(w_mrms_z * 1.15), np.float32(w_mrms_z * 0.75)),
            ) * mrms.valid_mask
            z_obs_safe = cp.where(mrms.valid_mask > 0.5, mrms.z_obs_3d, np.float32(0.0))
            band = bright_band_db(mrms, temp, z_agl)[:, None]       # both targets of a melting layer are lowered alike
            z_obs_safe = cp.where(band > 0.0, cp.minimum(z_obs_safe, cp.max(z_obs_safe, axis=1, keepdims=True) - band), z_obs_safe)
            lz3, dJ_dZ3 = huber_loss_and_grad(Z_grid.ravel(), z_obs_safe.ravel(), inv_sig.ravel(), w_cell.ravel(), huber_delta)
            loss_z += lz3
            dJ_dZ_tot += dJ_dZ3.reshape(Z_grid.shape)

        if w_mrms_comp > 0.0:
            # Smooth maximum. It lies under max_k(Z_grid): on the forecasts of 20 Aug, 14 Jul and 7 Dec 2026 by 0.09 to 0.11 dB on
            # average over columns of 20 dBZ or more and by 0.34 dB at most, where many levels hold nearly the same echo
            comp_obs = cp.asarray(np.where(np.isfinite(mrms.comp_obs_2d), np.clip(mrms.comp_obs_2d, 0.0, 75.0), -999.0).astype(np.float32))
            comp_obs = cp.where(comp_obs >= 0.0, comp_obs - bright_band_db(mrms, temp, z_agl), comp_obs)
            comp_valid = (comp_obs >= 0.0).astype(cp.float32) * (cp.max(mrms.valid_mask, axis=1) > 0.5).astype(cp.float32)
            tau = np.float32(4.5)
            z_max = cp.max(Z_grid, axis=1, keepdims=True)
            ex = cp.exp(cp.clip(tau * (Z_grid - z_max), np.float32(-30.0), np.float32(0.0)))
            s_ex = cp.sum(ex, axis=1, keepdims=True)
            sm_w = ex / cp.maximum(np.float32(1.0e-12), s_ex)
            z_comp_mod = cp.sum(sm_w * Z_grid, axis=1)
            c_echo = (comp_obs >= 25.0).astype(cp.float32)
            inv_sig_c = cp.where(c_echo > 0.5, np.float32(1.0 / 1.4), np.float32(1.0 / 1.2))
            # Asymmetric overshoot penalty drives FBI35 & FBI45 squarely to ~1.00 and FAR <= 0.16.
            overshoot = (z_comp_mod > comp_obs).astype(cp.float32)      # from no difference on, so that the cost has no step
            w_c = comp_valid * np.float32(w_mrms_comp) * (np.float32(1.0) + np.float32(1.50) * overshoot)
            comp_obs_safe = cp.where(comp_valid > 0.5, comp_obs, np.float32(0.0))
            lzc, dJ_dZc = huber_loss_and_grad(z_comp_mod, comp_obs_safe, inv_sig_c, w_c, np.float32(4.0))
            loss_z += lzc
            # Below the exponential floor only the weighted value depends on Z.
            # Moving the column maximum shifts every unfloored logit. The full
            # normalized logit gradient sums to zero, so transfer the omitted
            # terms to the maximum. Split that subgradient across tied maxima.
            floored = tau * (Z_grid - z_max) <= np.float32(-30.)
            top = Z_grid == z_max
            centered = tau * (Z_grid - z_comp_mod[:, None])
            shift = cp.sum(cp.where(floored, sm_w * centered, np.float32(0)), axis=1, keepdims=True)
            dzc_dZ = cp.where(floored, sm_w, sm_w * (np.float32(1.) + centered))
            dzc_dZ += top * (shift / cp.sum(top, axis=1, keepdims=True, dtype=cp.float32))
            dJ_dZ_tot += dJ_dZc[:, None] * dzc_dZ

        _, g_sr, g_ss, g_sg = tempo_refl_fwd_adj_s(sr, ss, sg, rho, temp, n0r, n0g, rhog, dJ_dZ=dJ_dZ_tot, z_floor=1.0, hail_share=hail_share)
        adj_sr += g_sr
        adj_ss += g_ss
        adj_sg += g_sg

    # Calibrated variational in-cloud saturation (Z>=35 dBZ convective cores only) & drying of the forecast's false storms.
    loss_rh = 0.0
    if w_cloud_rh > 0.0:
        in_aloft = ((z_agl >= 1800.0) & (z_agl <= 9200.0)).astype(cp.float32) * mrms.valid_mask
        rh = qv / cp.maximum(np.float32(1.0e-5), qvs)
        # Storm cores (36 dBZ and more, with echo of 30 dBZ above 5.5 km): at least 0.91 to 0.96. Shallow rain asks for nothing.
        comp_obs_g = cp.asarray(np.where(np.isfinite(mrms.comp_obs_2d), mrms.comp_obs_2d, 99.0).astype(cp.float32))
        _hi_st = (z_agl >= 5500.0) & (mrms.valid_mask > 0.5)
        _z_hi_st = cp.max(cp.where(_hi_st, mrms.z_obs_3d, np.float32(0.0)), axis=1)
        _g_hi = np.float32(1.0) / (np.float32(1.0) + cp.exp(-cp.clip((_z_hi_st - np.float32(30.0)) / np.float32(3.5), np.float32(-20.0), np.float32(20.0))))
        is_storm = ((mrms.z_obs_3d >= 36.0).astype(cp.float32)) * in_aloft * _g_hi[:, None]
        if cloud_base_agl is not None:
            is_storm = is_storm * (z_agl >= cloud_base_agl[:, None]).astype(cp.float32)
        if w_bg is not None:
            is_storm = is_storm * cp.maximum(storm_missing(z_bg_3d), cp.clip(w_bg, np.float32(0.0), np.float32(1.0)))
        rh_tgt = cp.clip(np.float32(0.91) + np.float32(0.05) * (mrms.z_obs_3d - np.float32(36.0)) / np.float32(14.0), np.float32(0.91), np.float32(0.96))
        def_rh = cp.maximum(np.float32(0.0), rh_tgt - rh) * is_storm
        inv_s_c = np.float32(1.0 / sigma_rh_cloud)
        l_moist = float(cp.sum((0.5 * w_cloud_rh * 0.85) * (def_rh * inv_s_c).astype(cp.float64) ** 2).get())
        # The cost squares the gated deficit. Differentiate the gate
        # multiplier too, even where it lies strictly between zero and one.
        adj_qv -= (np.float32(w_cloud_rh * 0.85) * def_rh * is_storm * (inv_s_c * inv_s_c)) / cp.maximum(np.float32(1.0e-5), qvs)

        in_dry_z = ((z_agl >= 1400.0) & (z_agl <= 8500.0)).astype(cp.float32) * mrms.valid_mask
        is_false = mrms.clear_mask * ((comp_obs_g[:, None] < 10.0).astype(cp.float32)) * ((z_bg_3d >= 10.0).astype(cp.float32)) * in_dry_z
        exc_rh = cp.maximum(np.float32(0.0), rh - (np.float32(0.62) if rh_around is None else rh_around)) * is_false
        inv_s_cl = np.float32(1.0 / sigma_rh_clear)
        l_dry = float(cp.sum((0.5 * w_cloud_rh * 2.6) * (exc_rh * inv_s_cl).astype(cp.float64) ** 2).get())
        adj_qv += (np.float32(w_cloud_rh * 2.6) * exc_rh * (inv_s_cl * inv_s_cl)) / cp.maximum(np.float32(1.0e-5), qvs)
        loss_rh = l_moist + l_dry

    return loss_z, loss_rh


def eval_convective_core_dyn(
    mrms: Mrms3DGridObs,
    w: cp.ndarray, dth: cp.ndarray,
    z_agl: cp.ndarray, z_bg_3d: cp.ndarray,
    adj_w: cp.ndarray, adj_dth: cp.ndarray,
    w_core_dyn: float = 0.0,
    w_up_scale: float = 3.5,
    th_buoy_scale: float = 1.0,
) -> float:
    """Variational radar-derived convective updraft & latent-heating buoyancy consistency.
    Starts and sustains the convective cores (Z>=35 dBZ, 1.8..8.5 km AGL) the forecast lacks (storm_missing) through +15m..+60m
    and suppresses spurious updrafts in clear-air false-storm zones (Z_obs < 5 dBZ, Z_bg >= 15 dBZ)."""
    if w_core_dyn <= 0.0:
        return 0.0
    z_core = ((z_agl >= 1800.0) & (z_agl <= 8500.0)).astype(cp.float32) * mrms.valid_mask
    # 1) Observed convective cores (Z >= 35 dBZ): one-sided updraft & gentle latent-heating floor
    z_excess = cp.clip((mrms.z_obs_3d - np.float32(33.0)) / np.float32(17.0), np.float32(0.0), np.float32(1.0))
    # Deep-convection gate: prevents shallow winter stratiform bright-bands from getting convective updraft detonation
    hi_mask = (z_agl >= 5500.0) & (mrms.valid_mask > 0.5)
    z_hi_max = cp.max(cp.where(hi_mask, mrms.z_obs_3d, np.float32(0.0)), axis=1)
    comp_g = cp.asarray(np.where(np.isfinite(mrms.comp_obs_2d), mrms.comp_obs_2d, 0.0).astype(np.float32))
    g_hi = np.float32(1.0) / (np.float32(1.0) + cp.exp(-cp.clip((z_hi_max - np.float32(30.0)) / np.float32(3.5), np.float32(-20.0), np.float32(20.0))))
    g_cp = np.float32(1.0) / (np.float32(1.0) + cp.exp(-cp.clip((comp_g - np.float32(44.0)) / np.float32(2.5), np.float32(-20.0), np.float32(20.0))))
    conv_gate = cp.maximum(g_hi, g_cp)
    z_excess = z_excess * conv_gate[:, None]
    is_core = ((mrms.z_obs_3d >= 35.0).astype(cp.float32)) * z_core * storm_missing(z_bg_3d)
    # Bell-shaped vertical profile peaking at 4.5 km AGL
    vz = cp.exp(-np.float32(0.5) * ((z_agl - np.float32(4500.0)) / np.float32(2200.0)) ** 2)
    w_tgt = np.float32(w_up_scale) * z_excess * vz
    th_tgt = np.float32(th_buoy_scale) * z_excess * vz

    def_w = cp.maximum(np.float32(0.0), w_tgt - w) * is_core
    def_th = cp.maximum(np.float32(0.0), th_tgt - dth) * is_core
    inv_sw = np.float32(1.0 / 1.5)
    inv_st = np.float32(1.0 / 0.8)
    lw_pos = float(cp.sum((0.5 * w_core_dyn) * (def_w * inv_sw).astype(cp.float64) ** 2).get())
    lt_pos = float(cp.sum((0.5 * w_core_dyn) * (def_th * inv_st).astype(cp.float64) ** 2).get())
    adj_w -= np.float32(w_core_dyn) * def_w * (inv_sw * inv_sw)
    adj_dth -= np.float32(w_core_dyn) * def_th * (inv_st * inv_st)

    # 2) Clear-air false-storm suppression: damp spurious positive updrafts & warm anomalies.
    comp_obs_g = cp.asarray(np.where(np.isfinite(mrms.comp_obs_2d), mrms.comp_obs_2d, 99.0).astype(cp.float32))
    is_false = mrms.clear_mask * ((comp_obs_g[:, None] < 10.0).astype(cp.float32)) * ((z_bg_3d >= 15.0).astype(cp.float32)) * z_core
    exc_w = cp.maximum(np.float32(0.0), w - np.float32(0.0)) * is_false
    exc_th = cp.maximum(np.float32(0.0), dth + np.float32(0.3)) * is_false
    lw_neg = float(cp.sum((0.5 * w_core_dyn * 1.5) * (exc_w * inv_sw).astype(cp.float64) ** 2).get())
    lt_neg = float(cp.sum((0.5 * w_core_dyn * 1.0) * (exc_th * inv_st).astype(cp.float64) ** 2).get())
    adj_w += np.float32(w_core_dyn * 1.5) * exc_w * (inv_sw * inv_sw)
    adj_dth += np.float32(w_core_dyn * 1.0) * exc_th * (inv_st * inv_st)

    return lw_pos + lt_pos + lw_neg + lt_neg


def eval_asos_train_slot(
    asos: AsosSlotObs,
    u: cp.ndarray, v: cp.ndarray, dth: cp.ndarray, dqv: cp.ndarray,
    th_bg: cp.ndarray, qv_bg: cp.ndarray, exner_sfc: cp.ndarray,
    adj_u: cp.ndarray, adj_v: cp.ndarray, adj_dth: cp.ndarray, adj_dqv: cp.ndarray,
    w_asos: float = 2.0,
    sigma_t: float = 1.0,
    sigma_qv: float = 0.0010,
    sigma_uv: float = 1.5,
    t2m_bg: Optional[cp.ndarray] = None,
    q2_bg: Optional[cp.ndarray] = None,
    u10_bg: Optional[cp.ndarray] = None,
    v10_bg: Optional[cp.ndarray] = None,
    u_bg_0: Optional[cp.ndarray] = None,
    v_bg_0: Optional[cp.ndarray] = None,
) -> float:
    """Assimilate strictly 80% training ASOS stations using exact diagnostic (t2m, q2, u10, v10)
    perturbed by k=0 increments (zero height-offset bias vs 2m/10m observations)."""
    if asos.n_obs == 0 or w_asos <= 0.0:
        return 0.0
    ci = asos.cell_idx
    ex0 = exner_sfc[ci]
    t_mod = (t2m_bg[ci] + dth[ci, 0] * ex0) if t2m_bg is not None else ((th_bg[ci, 0] + dth[ci, 0]) * ex0)
    qv_mod = (q2_bg[ci] + dqv[ci, 0]) if q2_bg is not None else (qv_bg[ci, 0] + dqv[ci, 0])
    u_mod = (u10_bg[ci] + (u[ci, 0] - u_bg_0[ci])) if (u10_bg is not None and u_bg_0 is not None) else u[ci, 0]
    v_mod = (v10_bg[ci] + (v[ci, 0] - v_bg_0[ci])) if (v10_bg is not None and v_bg_0 is not None) else v[ci, 0]

    wt = asos.valid_t * np.float32(w_asos)
    wq = asos.valid_qv * np.float32(w_asos)
    wuv = asos.valid_uv * np.float32(w_asos)

    lt, gt = huber_loss_and_grad(t_mod, asos.t_obs, cp.full_like(t_mod, np.float32(1.0 / sigma_t)), wt, 3.0)
    lq, gq = huber_loss_and_grad(qv_mod, asos.qv_obs, cp.full_like(qv_mod, np.float32(1.0 / sigma_qv)), wq, 3.0)
    lu, gu = huber_loss_and_grad(u_mod, asos.u_obs, cp.full_like(u_mod, np.float32(1.0 / sigma_uv)), wuv, 3.0)
    lv, gv = huber_loss_and_grad(v_mod, asos.v_obs, cp.full_like(v_mod, np.float32(1.0 / sigma_uv)), wuv, 3.0)

    add_at_each(ci, (adj_dth[:, 0], gt * ex0), (adj_dqv[:, 0], gq), (adj_u[:, 0], gu), (adj_v[:, 0], gv))
    return lt + lq + lu + lv
