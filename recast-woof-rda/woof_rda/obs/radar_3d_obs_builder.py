"""Full 3D Multi-Radar Quality Control, Background-Guided 3D Velocity Dealiasing,
Multi-Doppler Cross-Beam Coverage Analysis, True 3D Clear-Air Builder, and NetCDF4 Observation Group Writer.
"""
from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import netCDF4 as nc
import numpy as np

from .level2_decoder import DecodedRadarData, MomentGrid, SweepData
from .radar_birds import (BIRD_LOW_RHO, BIRD_LOW_RHO_SHARE, BIRD_ORDER_MAX_DBZ, BIRD_RANGE_M, bird_layers, flying,
                          layer_of)

R_EARTH_M = 6371000.0
R_EFF_M = (4.0 / 3.0) * R_EARTH_M
WGS84_A_M, WGS84_E2 = 6378137.0, 0.00669437999014
#: the lowest tilt read. Fifteen radars scan at 0.2 degree or less; a limit of 0.25 threw away their lowest look at a storm and
#: its repeats within a scan. What stands behind a hill is taken out gate by gate (over_the_ground).
LOWEST_TILT_DEG = -1.0


@dataclass
class GridSpec3D:
    south: float
    north: float
    west: float
    east: float
    dx_km: float = 3.0
    dz_m: float = 500.0
    z_min_m: float = 500.0
    z_max_m: float = 15000.0
    dt_sec: int = 120  # exact 2-minute sub-window bins

    @property
    def center_lat(self) -> float:
        return 0.5 * (self.south + self.north)

    @property
    def center_lon(self) -> float:
        return 0.5 * (self.west + self.east)

    @property
    def dlat(self) -> float:
        return self.dx_km / 111.195

    @property
    def dlon(self) -> float:
        return self.dx_km / (111.195 * max(0.2, math.cos(math.radians(self.center_lat))))

    @property
    def ny(self) -> int:
        return max(1, int(math.ceil((self.north - self.south) / self.dlat)))

    @property
    def nx(self) -> int:
        return max(1, int(math.ceil((self.east - self.west) / self.dlon)))

    @property
    def nz(self) -> int:
        return max(1, int(math.ceil((self.z_max_m - self.z_min_m) / self.dz_m)))


class WindBackground3D:
    """3D wind background (u_bg, v_bg) for background-guided Doppler dealiasing."""

    def __init__(
        self,
        z_levels_m: np.ndarray,
        lats: Optional[np.ndarray] = None,
        lons: Optional[np.ndarray] = None,
        u_grid: Optional[np.ndarray] = None,
        v_grid: Optional[np.ndarray] = None,
        u_1d: Optional[np.ndarray] = None,
        v_1d: Optional[np.ndarray] = None,
        source: str = "vad",
    ) -> None:
        self.z_levels_m = np.asarray(z_levels_m, dtype=np.float32)
        self.lats = None if lats is None else np.asarray(lats, dtype=np.float32)
        self.lons = None if lons is None else np.asarray(lons, dtype=np.float32)
        self.u_grid = None if u_grid is None else np.asarray(u_grid, dtype=np.float32)
        self.v_grid = None if v_grid is None else np.asarray(v_grid, dtype=np.float32)
        self.u_1d = None if u_1d is None else np.asarray(u_1d, dtype=np.float32)
        self.v_1d = None if v_1d is None else np.asarray(v_1d, dtype=np.float32)
        self.source = source

    @classmethod
    def from_npz(cls, path: Path) -> "WindBackground3D":
        with open(path, "rb") as f:         # closed again also when the file is damaged: Windows deletes no open file
            d = np.load(f)
            return cls(
                z_levels_m=d["z_m"],
                lats=d["lats"],
                lons=d["lons"],
                u_grid=d["u"],
                v_grid=d["v"],
                source=str(d["source"]) if "source" in d else "hrrr_3d_npz",
            )

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(path),
            z_m=self.z_levels_m,
            lats=self.lats,
            lons=self.lons,
            u=self.u_grid,
            v=self.v_grid,
            source=self.source,
        )

    def eval_uv(
        self,
        lat: np.ndarray,
        lon: np.ndarray,
        h_m: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized fast 3D trilinear (or 1D vertical) wind interpolation."""
        shape = h_m.shape
        zf = np.clip(h_m.ravel().astype(np.float32), self.z_levels_m[0], self.z_levels_m[-1])
        iz1 = np.clip(np.searchsorted(self.z_levels_m, zf, side="right"), 1, len(self.z_levels_m) - 1)
        iz0 = iz1 - 1
        wz = (zf - self.z_levels_m[iz0]) / np.maximum(1.0, self.z_levels_m[iz1] - self.z_levels_m[iz0])

        if self.u_grid is not None and self.lats is not None and self.lons is not None:
            laf = np.clip(lat.ravel().astype(np.float32), self.lats[0], self.lats[-1])
            lof = np.clip(lon.ravel().astype(np.float32), self.lons[0], self.lons[-1])
            iy1 = np.clip(np.searchsorted(self.lats, laf, side="right"), 1, len(self.lats) - 1)
            iy0 = iy1 - 1
            wy = (laf - self.lats[iy0]) / np.maximum(1e-6, self.lats[iy1] - self.lats[iy0])

            ix1 = np.clip(np.searchsorted(self.lons, lof, side="right"), 1, len(self.lons) - 1)
            ix0 = ix1 - 1
            wx = (lof - self.lons[ix0]) / np.maximum(1e-6, self.lons[ix1] - self.lons[ix0])

            def interp3(g: np.ndarray) -> np.ndarray:
                c00 = g[iz0, iy0, ix0] * (1.0 - wx) + g[iz0, iy0, ix1] * wx
                c01 = g[iz0, iy1, ix0] * (1.0 - wx) + g[iz0, iy1, ix1] * wx
                c10 = g[iz1, iy0, ix0] * (1.0 - wx) + g[iz1, iy0, ix1] * wx
                c11 = g[iz1, iy1, ix0] * (1.0 - wx) + g[iz1, iy1, ix1] * wx
                c0 = c00 * (1.0 - wy) + c01 * wy
                c1 = c10 * (1.0 - wy) + c11 * wy
                return (c0 * (1.0 - wz) + c1 * wz).reshape(shape)

            return interp3(self.u_grid), interp3(self.v_grid)

        u = (self.u_1d[iz0] * (1.0 - wz) + self.u_1d[iz1] * wz).reshape(shape)
        v = (self.v_1d[iz0] * (1.0 - wz) + self.v_1d[iz1] * wz).reshape(shape)
        return u, v


def fit_vad_background(decoded_list: Sequence[DecodedRadarData]) -> WindBackground3D:
    """Estimate a smooth 1D vertical VAD wind profile (u(z), v(z)) directly from sweeps."""
    z_bins = np.linspace(500.0, 14500.0, 29, dtype=np.float32)
    u_prof = np.full_like(z_bins, np.nan)
    v_prof = np.full_like(z_bins, np.nan)

    A_sum = np.zeros((len(z_bins), 2, 2), dtype=np.float64)
    b_sum = np.zeros((len(z_bins), 2), dtype=np.float64)
    cnt = np.zeros(len(z_bins), dtype=np.int64)

    for dec in decoded_list:
        for sw in dec.sweeps:
            if "VEL" not in sw.moments or sw.n_radials < 24:
                continue
            nyq_med = float(np.nanmedian(sw.nyquist_ms))
            if not np.isfinite(nyq_med) or nyq_med < 12.0:
                continue
            vm = sw.moments["VEL"]
            _nrad, ng = vm.data.shape
            r = vm.first_gate_m + np.arange(ng, dtype=np.float32) * vm.gate_step_m
            r_sel = np.arange(0, ng, max(1, ng // 120))
            r_sub = r[r_sel]
            ok_r = (r_sub >= 12000.0) & (r_sub <= 140000.0)
            r_sel = r_sel[ok_r]
            if r_sel.size == 0:
                continue
            vr = vm.data[:, r_sel]
            az_r = np.radians(sw.az_deg)[:, None]
            el_r = np.radians(sw.el_deg)[:, None]
            rs = r[r_sel][None, :]
            h = sw.site_alt_m + np.sqrt(rs * rs + R_EFF_M * R_EFF_M + 2.0 * rs * R_EFF_M * np.sin(el_r)) - R_EFF_M
            good = np.isfinite(vr) & (np.abs(vr) < 0.72 * nyq_med)
            if not np.any(good):
                continue
            h_g = h[good]
            vr_g = vr[good].astype(np.float64)
            cx = np.broadcast_to(np.sin(az_r) * np.cos(el_r), vr.shape)[good].astype(np.float64)
            cy = np.broadcast_to(np.cos(az_r) * np.cos(el_r), vr.shape)[good].astype(np.float64)
            bi = np.clip(np.rint((h_g - 500.0) / 500.0).astype(np.int32), 0, len(z_bins) - 1)
            for k in np.unique(bi):
                m = bi == k
                if m.sum() < 10:
                    continue
                x, y, v = cx[m], cy[m], vr_g[m]
                A_sum[k, 0, 0] += float(np.dot(x, x))
                A_sum[k, 0, 1] += float(np.dot(x, y))
                A_sum[k, 1, 0] += float(np.dot(x, y))
                A_sum[k, 1, 1] += float(np.dot(y, y))
                b_sum[k, 0] += float(np.dot(x, v))
                b_sum[k, 1] += float(np.dot(y, v))
                cnt[k] += int(m.sum())

    for k in range(len(z_bins)):
        if cnt[k] >= 25:
            det = A_sum[k, 0, 0] * A_sum[k, 1, 1] - A_sum[k, 0, 1] ** 2
            if det > 1e-3:
                sol = np.linalg.solve(A_sum[k] + np.eye(2) * 1e-2, b_sum[k])
                if np.hypot(sol[0], sol[1]) < 65.0:
                    u_prof[k], v_prof[k] = float(sol[0]), float(sol[1])

    valid = np.isfinite(u_prof)
    if np.any(valid):
        u_prof = np.interp(z_bins, z_bins[valid], u_prof[valid]).astype(np.float32)
        v_prof = np.interp(z_bins, z_bins[valid], v_prof[valid]).astype(np.float32)
    else:
        u_prof = np.full_like(z_bins, 10.0)
        v_prof = np.full_like(z_bins, 5.0)
    return WindBackground3D(z_levels_m=z_bins, u_1d=u_prof, v_1d=v_prof, source="auto_vad")


def beam_geometry_43earth(
    site_lat_deg: float,
    site_lon_deg: float,
    site_alt_m: float,
    az_deg: np.ndarray,
    el_deg: np.ndarray,
    slant_range_m: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """4/3-earth beam propagation in height, the WGS84 earth in place.

    Returns (lat_deg, lon_deg, h_msl_m, ground_range_m, local_el_rad) with shape (nrad, ngate).
    """
    az_r = np.radians(az_deg.astype(np.float64))[:, None]
    el_r = np.radians(el_deg.astype(np.float64))[:, None]
    r = slant_range_m.astype(np.float64)[None, :]

    sin_el = np.sin(el_r)
    cos_el = np.cos(el_r)
    h_msl = site_alt_m + np.sqrt(r * r + R_EFF_M * R_EFF_M + 2.0 * r * R_EFF_M * sin_el) - R_EFF_M
    s_ground = R_EFF_M * np.arctan2(r * cos_el, R_EFF_M + r * sin_el)
    local_el = el_r + s_ground / R_EFF_M

    lat1 = math.radians(site_lat_deg)
    lon1 = math.radians(site_lon_deg)
    # The site's latitude is that of the flattened earth (WGS84). The north and the east part of the way are each measured with the
    # earth's own radius half way; on a round earth gates 150 km away stood up to 560 m off (26 N), and two radars put one storm
    # up to 1.1 km apart. Against a geodesic 6 m are left at 150 km and 14 at 230.
    mid = lat1 + 0.5 * s_ground * np.cos(az_r) / R_EARTH_M                       # latitude half way
    w = np.sqrt(1.0 - WGS84_E2 * np.sin(mid) ** 2)
    north = np.cos(az_r) * w ** 3 / (WGS84_A_M * (1.0 - WGS84_E2))
    east = np.sin(az_r) * w / WGS84_A_M
    ang = s_ground * np.hypot(north, east)
    az_r = np.arctan2(east, north)
    sin_ang = np.sin(ang)
    cos_ang = np.cos(ang)
    sin_lat1 = math.sin(lat1)
    cos_lat1 = math.cos(lat1)

    sin_lat2 = sin_lat1 * cos_ang + cos_lat1 * sin_ang * np.cos(az_r)
    lat2 = np.arcsin(np.clip(sin_lat2, -1.0, 1.0))
    lon2 = lon1 + np.arctan2(
        np.sin(az_r) * sin_ang * cos_lat1,
        cos_ang - sin_lat1 * np.sin(lat2),
    )
    return (
        np.degrees(lat2).astype(np.float32),
        np.degrees(lon2).astype(np.float32),
        h_msl.astype(np.float32),
        s_ground.astype(np.float32),
        local_el.astype(np.float32),
    )


def azimuth_at_gate(site_lat_deg: float, site_lon_deg: float, az_deg: np.ndarray, lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Direction (degrees from north at the gate) in which the beam travels when it passes the gate. Meridians converge:
    200 km east of a radar at 35 N the beam sent at 90 degrees travels at 91.3."""
    half = np.radians(np.asarray(lon_deg, dtype=np.float64) - site_lon_deg) / 2.0
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    site = math.radians(site_lat_deg)
    turn = 2.0 * np.arctan(np.tan(half) * np.sin(0.5 * (lat + site)) / np.cos(0.5 * (lat - site)))
    return np.asarray(az_deg, dtype=np.float64) + np.degrees(turn)


def _speckle_filter_3x3(valid_mask: np.ndarray, min_neighbors: int = 2) -> np.ndarray:
    """Fast vectorized 3x3 speckle filter wrapping azimuth cyclically (removes isolated gates)."""
    if valid_mask.shape[0] < 3 or valid_mask.shape[1] < 3:
        return valid_mask
    m = valid_mask.astype(np.uint8)
    p = np.pad(m, ((1, 1), (1, 1)), mode="constant", constant_values=0)
    p[0, :] = p[-2, :]
    p[-1, :] = p[1, :]
    nbr_cnt = (
        p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
        + p[1:-1, :-2] + p[1:-1, 2:]
        + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    )
    return valid_mask & (nbr_cnt >= min_neighbors)


def _resample_moment_to_target(
    src: MomentGrid,
    src_az: np.ndarray,
    dst_az: np.ndarray,
    dst_r0: float,
    dst_dr: float,
    dst_ng: int,
) -> np.ndarray:
    """Nearest-neighbor align one moment grid (e.g. RHO or REF) onto another moment's (az, gate) grid."""
    idx_az = np.clip(np.searchsorted(src_az, dst_az), 0, len(src_az) - 1)
    prev_az = np.clip(idx_az - 1, 0, len(src_az) - 1)
    d_cur = np.abs(((src_az[idx_az] - dst_az + 180.0) % 360.0) - 180.0)
    d_prv = np.abs(((src_az[prev_az] - dst_az + 180.0) % 360.0) - 180.0)
    az_map = np.where(d_prv < d_cur, prev_az, idx_az)

    dst_r = dst_r0 + np.arange(dst_ng, dtype=np.float32) * dst_dr
    g_idx = np.rint((dst_r - src.first_gate_m) / max(1.0, src.gate_step_m)).astype(np.int32)
    in_b = (g_idx >= 0) & (g_idx < src.data.shape[1])
    g_idx_c = np.clip(g_idx, 0, src.data.shape[1] - 1)
    out = src.data[az_map[:, None], g_idx_c[None, :]].astype(np.float32)
    if not np.all(in_b):
        out[:, ~in_b] = np.nan
    return out


def _ground_gates(vel: np.ndarray, width: Optional[np.ndarray], valid: np.ndarray, half: int = 4) -> np.ndarray:
    """Gates of one Doppler sweep that see the ground instead of the air.

    THE BREAKAGE THIS PREVENTS: on a clear night a low beam bends down to the ground far from the radar, and the return
    has a velocity of 0 and a spectrum width of 0. Read as wind it says "calm" at 2 to 6 km, where the wind blows at
    10 m/s; on 21 Dec 2026 08Z ten radars of the south-east said so, and the analysis slowed the wind over whole states.

    A gate is still when it moves by 1 m/s or less and is 1 m/s wide or less (half a metre per second and less where the
    sweep carries no width). Where still gates are half or more of the valid gates of a 9 x 9 box, its middle may be
    ground, and so may the still gates beside it. Slow rain is still too: its widths go down to 0.5 m/s, and whole storms
    of 5 Aug 2025 near Tampa moved by less than 1 m/s along the beam. Two things tell the ground from it: its return has
    holes (fewer than 6 in 10 gates of the box are valid), or it stands exactly (velocity within 0.5 m/s and width within
    0.25 m/s in 3 of 10 valid gates or more). The start's wind is not used.
    """
    from scipy.ndimage import uniform_filter

    ok = np.asarray(valid, dtype=bool) & np.isfinite(vel)
    speed = np.abs(np.where(ok, vel, 99.0))
    if width is None:
        still = ok & (speed <= 0.5)
    else:
        still = ok & np.where(np.isfinite(width), (speed <= 1.0) & (np.nan_to_num(width) <= 1.0), speed <= 0.5)
    size = 2 * half + 1

    def count(a: np.ndarray) -> np.ndarray:
        return uniform_filter(a.astype(np.float64), size=size, mode=("wrap", "constant")) * size * size

    n_still, n_ok = count(still), count(ok)
    exact = ok & (speed <= 0.5) & (np.nan_to_num(width, nan=9.0) <= 0.25) if width is not None else ok & (speed == 0.0)
    looks = (n_ok < 0.6 * size * size) | (count(exact) >= 0.3 * n_ok)
    ground = ok & looks & (n_still > 2.5) & (n_still >= 0.5 * n_ok)
    return ground | (still & (count(ground) > 0.5))


SAME_TILT_DEG = 0.10      # the halves of a split cut lie up to 0.085 degree apart (593 of them), a tilt of its own 0.13 and more


def _sweep_with(moment: str, sw: SweepData, all_sweeps: Sequence[SweepData]) -> Optional[SweepData]:
    """The sweep itself if it carries ``moment``, or the other half of its split cut: the same tilt before another within 0.4
    degree, then the nearest in time. The 0.5 degree Doppler cut is often nearer in time to the 0.9 degree surveillance cut
    than its own half, and a low tilt repeated within the volume is nearly the same to 0.01 degree but minutes away."""
    if moment in sw.moments:
        return sw
    t = float(np.median(sw.timestamps_utc))
    near = [o for o in all_sweeps if moment in o.moments and abs(o.elev_deg_mean - sw.elev_deg_mean) < 0.40]
    return min(near, key=lambda o: (abs(o.elev_deg_mean - sw.elev_deg_mean) > SAME_TILT_DEG, abs(float(np.median(o.timestamps_utc)) - t))) if near else None


def _find_doppler_sweep(sw: SweepData, all_sweeps: Sequence[SweepData]) -> Optional[SweepData]:
    """The sweep that carries the wind of ``sw``'s beam: itself or the Doppler half of its split cut."""
    return _sweep_with("VEL", sw, all_sweeps)


GROUND_MAX_ELEV_DEG = 1.6      # a beam sent higher does not come down to the ground


def _ground_of(sw: SweepData) -> MomentGrid:
    """``_ground_gates`` of a Doppler sweep, on its velocity gates (1 = ground); none above ``GROUND_MAX_ELEV_DEG``."""
    v = sw.moments["VEL"]
    w = sw.moments.get("SW")
    if w is not None:
        w = _resample_moment_to_target(w, sw.az_deg, sw.az_deg, v.first_gate_m, v.gate_step_m, v.data.shape[1])
    g = _ground_gates(v.data, w, ~v.range_folded) if sw.elev_deg_mean <= GROUND_MAX_ELEV_DEG else np.zeros(v.data.shape, dtype=bool)
    return MomentGrid(data=g.astype(np.float32), range_folded=np.zeros_like(g), first_gate_m=v.first_gate_m, gate_step_m=v.gate_step_m)


def _find_paired_rho(sw: SweepData, all_sweeps: Sequence[SweepData]) -> Optional[Tuple[MomentGrid, np.ndarray]]:
    """The correlation (and its azimuths) that belongs to ``sw``: its own or that of the surveillance half of its split cut."""
    half = _sweep_with("RHO", sw, all_sweeps)
    return None if half is None else (half.moments["RHO"], half.az_deg)


def _count_jumps(vr: np.ndarray, ok: np.ndarray, nyq: np.ndarray) -> int:
    """Gate-to-gate steps along each radial larger than that radial's Nyquist velocity."""
    both = ok[:, 1:] & ok[:, :-1]
    step = np.abs(np.diff(np.where(ok, vr, 0.0), axis=1))
    return int(np.sum(both & (step > nyq[:, None])))


def _neighbour_mean(vr: np.ndarray, ok: np.ndarray, half: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Mean of the valid gates in the (2 half + 1)^2 box around each gate, the gate itself left out.

    Azimuth wraps (the sweep is a circle); range does not."""
    from scipy.ndimage import uniform_filter

    size = 2 * half + 1
    w = ok.astype(np.float64)
    v = np.where(ok, vr, 0.0).astype(np.float64)
    box = float(size * size)
    sums = uniform_filter(v, size=size, mode=("wrap", "constant")) * box - v
    counts = np.rint(uniform_filter(w, size=size, mode=("wrap", "constant")) * box - w)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(counts > 0, sums / np.maximum(counts, 1.0), np.nan)
    return mean.astype(np.float32), counts.astype(np.int32)


def _unfold_patches(
    vr: np.ndarray, ok: np.ndarray, nyq: np.ndarray, vr_bg: np.ndarray, az_deg: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, int]:
    """Bring whole patches of gates into one fold by continuity; the background only chooses the fold of each joined patch.

    A patch is a set of gates linked by steps of at most half the Nyquist velocity. Where two patches touch, the gates along the
    border vote for the number of folds between them, and patches are joined in the order of those votes; a join needs 5 votes, or as
    many as the smaller of the two joined sets has gates, so a single noisy gate cannot tie two echoes together. Radials more than
    2.5 degrees apart (``az_deg``: a sector, a gap) are not neighbours. Written for WOOF-RDA:
    where the background wind is wrong by more than the Nyquist velocity, the gate by gate choice puts a whole patch in a wrong
    fold, which a small neighbour box cannot see. Returns the velocities and the number of gates moved."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    na, nr = vr.shape
    num = np.full(vr.shape, -1, dtype=np.int64)
    n = int(ok.sum())
    if n == 0:
        return vr, 0
    num[ok] = np.arange(n)
    v = vr[ok].astype(np.float64)
    vn = np.broadcast_to(nyq[:, None], vr.shape)[ok].astype(np.float64)
    along = ok[:, :-1] & ok[:, 1:]
    across = ok & np.roll(ok, -1, axis=0) if na > 2 else np.zeros_like(ok)       # azimuth wraps
    if az_deg is not None:
        across &= ((np.roll(az_deg, -1) - az_deg) % 360.0 <= 2.5)[:, None]
    a = np.concatenate([num[:, :-1][along], num[across]])
    b = np.concatenate([num[:, 1:][along], np.roll(num, -1, axis=0)[across]])
    step, width = v[b] - v[a], vn[a] + vn[b]
    same = np.abs(step) <= 0.25 * width
    n_patch, patch = connected_components(coo_matrix((np.ones(int(same.sum()), dtype=np.int8), (a[same], b[same])), shape=(n, n)), directed=False)
    size = np.bincount(patch, minlength=n_patch)

    # votes for the folds between touching patches, lower patch number first
    pa, pb, k = patch[a], patch[b], np.rint(step / width).astype(np.int64)
    apart = pa != pb
    pa, pb, k = pa[apart], pb[apart], k[apart]
    lo, hi, k = np.minimum(pa, pb), np.maximum(pa, pb), np.where(pa < pb, k, -k)
    (rows, votes) = np.unique(np.stack([lo, hi, k], axis=1), axis=0, return_counts=True) if len(k) else (np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64))
    parent, shift = np.arange(n_patch), np.zeros(n_patch, dtype=np.int64)        # shift: folds to add to a patch to match its parent

    def root(i: int) -> Tuple[int, int]:
        path, total = [], 0
        while parent[i] != i:
            path.append(i)
            i = int(parent[i])
        for j in reversed(path):
            total += int(shift[j])
            parent[j], shift[j] = i, total
        return i, total

    if len(rows):
        pair = np.unique(rows[:, :2], axis=0, return_inverse=True)[1].reshape(-1)
        net = 2 * votes - np.bincount(pair, weights=votes)[pair]                  # votes for this fold less those for any other
        gates = size.copy()                                                       # of the joined set, kept at its root
        for m in np.argsort(-net, kind="stable"):
            if net[m] < 1:
                break
            (ra, sa), (rb, sb) = root(int(rows[m, 0])), root(int(rows[m, 1]))
            if ra != rb and net[m] >= min(5, gates[ra], gates[rb]):
                gates[ra] += gates[rb]                                           # v_hi - v_lo = 2 k Vn, so hi moves down by k
                parent[rb], shift[rb] = ra, sa - int(rows[m, 2]) - sb
    joined = np.array([root(i) for i in range(n_patch)], dtype=np.int64)
    region, folds = joined[patch, 0], joined[patch, 1]
    # one whole number of folds for each joined region: the median departure from the background
    depart = (vr_bg[ok] - v) / (2.0 * vn) - folds
    use = np.flatnonzero(np.isfinite(depart))
    use = use[np.lexsort((depart[use], region[use]))]
    start = np.flatnonzero(np.r_[True, np.diff(region[use]) != 0]) if len(use) else np.zeros(0, dtype=np.int64)
    count = np.diff(np.r_[start, len(use)])
    own = np.zeros(n_patch, dtype=np.int64)
    own[region[use][start]] = np.rint(0.5 * (depart[use][start + (count - 1) // 2] + depart[use][start + count // 2])).astype(np.int64)
    total = folds + own[region]
    out = vr.copy()
    out[ok] = (v + 2.0 * vn * total).astype(vr.dtype)
    return out, int(np.count_nonzero(total))


def _dealias_sweep_vr(
    vr_raw: np.ndarray,
    valid_mask: np.ndarray,
    vr_bg: np.ndarray,
    nyq_per_rad: np.ndarray,
    az_deg: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Unfold one sweep of radial velocity in three passes.

    Written for WOOF-RDA from the published background-wind method (Gong, J., L. Wang and Q. Xu, 2003:
    A three-step dealiasing method for Doppler velocity data quality control. J. Atmos. Oceanic
    Technol., 20, 1738-1748):

    1. Background: at each valid gate the whole number k of Nyquist intervals that brings
       Vr + 2 k Vn nearest the background radial wind Vr_bg.
    2. Continuity: a gate still farther than Vn from the mean of its valid neighbours (5 x 5 box,
       at least 6 neighbours, azimuth wrapping) is moved by the 2 k Vn that brings it nearest that
       mean; two passes.
    3. Patches: neighbouring patches of gates are brought into one fold as a whole, and the background
       chooses only the fold of each joined patch (`_unfold_patches`).

    Returns the unfolded sweep (NaN outside ``valid_mask``) and the pass counts.
    """
    nyq = np.asarray(nyq_per_rad, dtype=np.float32)
    nyq = np.where(np.isfinite(nyq) & (nyq > 0.0), nyq, np.nan).astype(np.float32)
    ok = np.asarray(valid_mask, dtype=bool) & np.isfinite(vr_raw) & np.isfinite(nyq)[:, None]
    vr0 = np.where(ok, vr_raw, np.nan).astype(np.float32)
    two_vn = (2.0 * nyq)[:, None].astype(np.float32)
    jumps_before = _count_jumps(vr0, ok, nyq)
    bg_ok = ok & np.isfinite(vr_bg)
    d0 = (vr0 - vr_bg)[bg_ok]
    bg_rmse_before = float(np.sqrt(np.mean(d0 * d0))) if d0.size else 0.0

    with np.errstate(invalid="ignore"):
        k_bg = np.where(bg_ok, np.rint((vr_bg - vr0) / two_vn), 0.0).astype(np.float32)
    vr = np.where(ok, vr0 + k_bg * two_vn, np.nan).astype(np.float32)
    n_unfolded_bg = int(np.sum(ok & (k_bg != 0)))

    n_unfolded_spatial = 0
    for _ in range(2):
        ref, counts = _neighbour_mean(vr, ok)
        with np.errstate(invalid="ignore"):
            off = ok & (counts >= 6) & np.isfinite(ref) & (np.abs(vr - ref) > nyq[:, None])
            k_sp = np.where(off, np.rint((ref - vr) / two_vn), 0.0).astype(np.float32)
        moved = off & (k_sp != 0)
        if not np.any(moved):
            break
        vr = np.where(moved, vr + k_sp * two_vn, vr).astype(np.float32)
        n_unfolded_spatial += int(np.sum(moved))
    vr, n_patch = _unfold_patches(vr, ok, nyq, np.asarray(vr_bg), az_deg)
    n_unfolded_spatial += n_patch

    jumps_after = _count_jumps(vr, ok, nyq)
    d1 = (vr - vr_bg)[bg_ok]
    bg_rmse_after = float(np.sqrt(np.mean(d1 * d1))) if d1.size else 0.0
    return vr, {
        "n_valid_gates": int(np.sum(ok)),
        "n_unfolded_bg": n_unfolded_bg,
        "n_unfolded_spatial": n_unfolded_spatial,
        "jumps_before": jumps_before,
        "jumps_after": jumps_after,
        "bg_rmse_before": bg_rmse_before,
        "bg_rmse_after": bg_rmse_after,
    }


_NC_WRITE_LOCK = threading.Lock()


def _counts_of_clean(vr_raw: np.ndarray, vr: np.ndarray, vr_bg: np.ndarray, nyq_per_rad: np.ndarray) -> Dict[str, Any]:
    """The counts of ``_dealias_sweep_vr`` for speeds that ``volume_wind`` has unfolded."""
    ok = np.isfinite(vr)
    nyq = np.asarray(nyq_per_rad, dtype=np.float32)
    raw = np.where(ok, vr_raw, np.nan).astype(np.float32)
    at = ok & np.isfinite(vr_bg)
    rmse = lambda a: float(np.sqrt(np.mean((a - vr_bg)[at].astype(np.float64) ** 2))) if at.any() else 0.0
    return {
        "n_valid_gates": int(ok.sum()), "n_unfolded_bg": int(np.sum(np.abs(vr - raw)[ok] > 1.0)), "n_unfolded_spatial": 0,
        "jumps_before": _count_jumps(raw, ok, nyq), "jumps_after": _count_jumps(vr, ok, nyq),
        "bg_rmse_before": rmse(raw), "bg_rmse_after": rmse(vr),
    }


def write_obs_group_nc4(
    out_path: Path,
    metadata: Dict[str, Tuple[np.ndarray, str]],
    obs_values: Dict[str, Tuple[np.ndarray, np.ndarray, str]],
    global_attrs: Optional[Dict[str, Any]] = None,
    channels: Optional[np.ndarray] = None,
) -> int:
    """Write hierarchical NetCDF4 observation group file (MetaData / ObsValue / ObsError)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nlocs = len(next(iter(metadata.values()))[0]) if metadata else 0
    if nlocs == 0:
        return 0

    with _NC_WRITE_LOCK, nc.Dataset(str(out_path), "w", format="NETCDF4") as ds:
        ds.createDimension("Location", nlocs)
        ds.setncattr("obs_format", "woof_rda_obs_v1")
        ds.setncattr("obs_format_version", np.int32(1))
        for k, v in (global_attrs or {}).items():
            ds.setncattr(k, v)
        lv = ds.createVariable("Location", "i4", ("Location",))
        lv[:] = np.arange(nlocs, dtype=np.int32)
        if channels is not None:
            ds.createDimension("Channel", len(channels))
            cv = ds.createVariable("Channel", "i4", ("Channel",))
            cv[:] = np.asarray(channels, dtype=np.int32)

        md = ds.createGroup("MetaData")
        for k, (arr, units) in metadata.items():
            a = np.asarray(arr)
            if a.dtype.kind in ("U", "S", "O"):
                v = md.createVariable(k, str, ("Location",))
                v[:] = np.array([str(x) for x in a], dtype=object)
            else:
                v = md.createVariable(k, a.dtype, ("Location",))
                v[:] = a
            if units:
                v.units = units

        ov = ds.createGroup("ObsValue")
        oe = ds.createGroup("ObsError")
        pq = ds.createGroup("PreQC")
        fv = nc.default_fillvals["f4"]
        for vname, (val, err, units) in obs_values.items():
            va = np.asarray(val, dtype=np.float32)
            ea = np.asarray(err, dtype=np.float32)
            dims = ("Location", "Channel") if (channels is not None and va.ndim == 2) else ("Location",)
            x = ov.createVariable(vname, "f4", dims, fill_value=fv)
            x[:] = np.where(np.isfinite(va), va, fv)
            if units:
                x.units = units
            e = oe.createVariable(vname, "f4", dims, fill_value=fv)
            e[:] = np.where(np.isfinite(ea), ea, fv)
            if units:
                e.units = units
            q = pq.createVariable(vname, "i4", dims)
            q[:] = np.zeros(va.shape, dtype=np.int32)
    return nlocs


HALF_BEAM_DEG = 0.46              # half the half-power width of the WSR-88D's beam

_HORIZON: Dict[str, Any] = {}


def hill_angle(icao: str, az_deg: np.ndarray, r_m: np.ndarray) -> Optional[np.ndarray]:
    """Highest ground angle (degrees, float32) on the way to each gate (radial, gate); None for a radar not in the table.

    ``wsr88d_horizon.npz`` holds it per site, degree of azimuth and 5 km of range, for the bent beam (4/3 earth)."""
    if not _HORIZON:
        with np.load(Path(__file__).with_name("wsr88d_horizon.npz")) as f:
            _HORIZON.update(zip(f["sites"].tolist(), f["hundredths"]))
    hill = _HORIZON.get(icao)
    if hill is None:
        return None
    step = np.clip(np.rint(np.asarray(r_m) / 5000.0).astype(np.int64) - 1, 0, hill.shape[1] - 1)
    row = np.rint(np.asarray(az_deg)).astype(np.int64) % 360
    return hill[row][:, step].astype(np.float32) * np.float32(0.01)


def over_the_ground(hill: Optional[np.ndarray], el_deg: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Gates (radial, gate) whose beam axis stands above every hill on its way (all of them where no hills are known).

    THE BREAKAGE THIS PREVENTS: a gate behind a ridge reads "below threshold" like one in clear air, and rain there reads 5
    to 11 dB too weak. In one storm each over the Cascades and the Sierra a third and a half of the no-echo reports of the
    lowest two heights stood behind hills."""
    if hill is None:
        return np.ones(shape, dtype=bool)
    return np.asarray(el_deg, dtype=np.float32)[:, None] > hill


SEEN_DZ_M = 250.0                 # height step of the record of where a radar looked (0 to 15 km above the sea)
SEEN_NZ = 60
SEEN_RANGE_M = (15000.0, 180000.0)


def seen_boxes(
    looked: np.ndarray, hill: Optional[np.ndarray], el_deg: np.ndarray, r_m: np.ndarray, h_msl: np.ndarray,
    cell: np.ndarray, n_cell: int,
) -> np.ndarray:
    """Flat numbers (height step * n_cell + cell) of the boxes that the free part of a beam passes, for the gates ``looked``.

    Every gate counts over the half-power depth of its beam, cut off below at the highest hill on its way. ``cell`` is the
    column of each of these gates, in the order of ``np.nonzero(looked)``."""
    ri, gi = np.nonzero(looked)
    r, h, el = r_m[gi].astype(np.float32), h_msl[ri, gi], np.asarray(el_deg, dtype=np.float32)[ri]
    low = np.full(el.shape, HALF_BEAM_DEG, dtype=np.float32) if hill is None else np.minimum(el - hill[ri, gi], HALF_BEAM_DEG)
    axis = np.clip((h / SEEN_DZ_M).astype(np.int64), 0, SEEN_NZ - 1)          # the step the axis runs through always counts
    lo = np.clip(np.ceil((h - r * np.radians(low)) / SEEN_DZ_M - 0.5).astype(np.int64), 0, axis)
    hi = np.clip(np.floor((h + r * math.radians(HALF_BEAM_DEG)) / SEEN_DZ_M - 0.5).astype(np.int64), axis, SEEN_NZ - 1)
    size = (SEEN_NZ + 1) * n_cell
    edge = np.bincount(lo * n_cell + cell, minlength=size) - np.bincount((hi + 1) * n_cell + cell, minlength=size)
    return np.flatnonzero(np.cumsum(edge.reshape(SEEN_NZ + 1, n_cell), axis=0)[:SEEN_NZ] > 0).astype(np.int32)


def seen_levels(seen: Sequence[Tuple[float, float, np.ndarray]], t_s: float, t_e: float, ny: int, nx: int, levels_msl: Sequence[float]) -> np.ndarray:
    """Clear-air boxes (level, y, x) whose middle some radar's beam passed freely between ``t_s`` and ``t_e``.

    THE BREAKAGE THIS PREVENTS: "no echo" was written everywhere between a radar's lowest and highest tilt, also between
    two tilts, behind hills, in sectors that were not scanned and where only the first parts of a scan had come in. The
    analysis reads the report at the middle of its box, so a beam that passes only the box's top says nothing about it.
    ``seen`` holds, per tilt, its first and last time and the boxes (``SEEN_DZ_M`` deep, counted from the sea) it passed."""
    full = np.zeros((SEEN_NZ, ny, nx), dtype=bool)
    for t0, t1, cells in seen:
        if t1 >= t_s and t0 <= t_e:
            full.ravel()[cells] = True
    step = np.floor(np.asarray(levels_msl, dtype=np.float64) / SEEN_DZ_M).astype(np.int64)
    out = full[np.clip(step, 0, SEEN_NZ - 1)]
    out[(step < 0) | (step >= SEEN_NZ)] = False
    return out


def ground_boxes(at: Dict[str, np.ndarray], grid: GridSpec3D, dlat: float, dlon: float, levels_m: np.ndarray, base_elev: float) -> np.ndarray:
    """Clear-air boxes (level, y, x) in which the ground test took echo away: what the air holds there is not known, so they
    get no report of clear air. ``at`` holds the places the test found."""
    ny = max(1, int(math.ceil((grid.north - grid.south) / dlat)))
    nx = max(1, int(math.ceil((grid.east - grid.west) / dlon)))
    out = np.zeros((len(levels_m), ny, nx), dtype=bool)
    if len(at["height"]):
        off = np.abs((at["height"] - base_elev)[:, None] - np.asarray(levels_m, dtype=np.float64)[None, :])
        iz = np.argmin(off, axis=1)
        use = off[np.arange(iz.size), iz] <= 500.0
        iy = np.clip(((at["latitude"] - grid.south) / dlat).astype(np.int64), 0, ny - 1)
        ix = np.clip(((at["longitude"] - grid.west) / dlon).astype(np.int64), 0, nx - 1)
        out[iz[use], iy[use], ix[use]] = True
    return out


def build_multi_radar_3d_obs(
    decoded_list: Sequence[DecodedRadarData],
    grid: GridSpec3D,
    t_start_utc: float,
    t_end_utc: float,
    wind_bg: Optional[WindBackground3D] = None,
    sigma_z_dbz: float = 12.0,
    min_gates_z: int = 2,
    min_gates_vr: int = 2,
    build_clear_air: bool = True,
    clear_air_dx_km: float = 6.0,
    clear_air_levels_m: Sequence[float] = (
        1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0, 7000.0, 8000.0, 9000.0, 10000.0
    ),
    radar_winds: str = "model",
) -> Dict[str, Any]:
    """Process decoded multi-radar sweeps into superobbed 3D Z, dealiased 3D Vr,
    true 3D Clear-Air Z=0, and full multi-Doppler cross-beam + dealiasing diagnostics.

    ``radar_winds="volume"`` (experimental) takes gates and folds of the wind from ``volume_wind.clean_volume``: each volume is
    unfolded with the wind found in itself, ``wind_bg`` being one more first guess. The echo is not touched by it.
    """
    if radar_winds not in ("model", "volume"):
        raise ValueError(f"radar_winds is 'model' or 'volume', not {radar_winds!r}")
    model_wind = wind_bg
    if wind_bg is None:
        wind_bg = fit_vad_background(decoded_list)
    winds_from = wind_bg.source if radar_winds == "model" else "volume" if model_wind is None else f"volume, {model_wind.source} as one guess"
    found_winds: Dict[str, Any] = {}            # radar -> the last wind found in a volume of it, and its facts

    z_acc: Dict[int, List[float]] = {}
    icaos = sorted({d.icao for d in decoded_list if d.icao})
    icao_to_id = {s: i for i, s in enumerate(icaos)}
    vr_acc: Dict[Tuple[int, int], List[float]] = {}
    birds: Dict[int, set] = {}                  # radar -> its layers of birds
    radar_meta: Dict[str, Dict[str, Any]] = {}

    ca_dlat = clear_air_dx_km / 111.195
    ca_dlon = clear_air_dx_km / (111.195 * max(0.2, math.cos(math.radians(grid.center_lat))))
    ca_ny = max(1, int(math.ceil((grid.north - grid.south) / ca_dlat)))
    ca_nx = max(1, int(math.ceil((grid.east - grid.west) / ca_dlon)))
    ca_z_arr = np.asarray(clear_air_levels_m, dtype=np.float32)
    ca_nz = len(ca_z_arr)
    ca_echo_grid = np.zeros((ca_nz, ca_ny, ca_nx), dtype=bool)
    ca_echo_by_radar: Dict[str, np.ndarray] = {}
    gnd_parts: List[np.ndarray] = []            # lat, lon, height, time of the boxes that lost echo to the ground test
    seen: List[Tuple[float, float, np.ndarray]] = []   # per tilt: first and last time, boxes it looked at (seen_levels)

    ny, nx, nz = grid.ny, grid.nx, grid.nz
    stride_y = nx
    stride_z = nx * ny
    stride_t = nx * ny * nz

    dealias_totals = {
        "wind_bg_source": winds_from,
        "n_sweeps_z": 0,
        "n_sweeps_vr": 0,
        "n_gates_z_raw": 0,
        "n_gates_z_qc_pass": 0,
        "n_gates_z_rejected_rhohv": 0,
        "n_gates_z_rejected_speckle": 0,
        "n_gates_z_rejected_ground": 0,
        "n_gates_vr_rejected_ground": 0,
        "n_gates_vr_raw": 0,
        "n_gates_vr_qc_pass": 0,
        "n_gates_vr_rejected_rf": 0,
        "n_gates_vr_rejected_lowz_or_sw": 0,
        "n_gates_vr_unfolded_bg": 0,
        "n_gates_vr_unfolded_spatial": 0,
        "n_boxes_vr_left_out_birds": 0,
        "vr_jumps_before": 0,
        "vr_jumps_after": 0,
        "nyquist_min_ms": 999.0,
        "nyquist_max_ms": 0.0,
        "raw_vr_min_ms": 999.0,
        "raw_vr_max_ms": -999.0,
        "dealiased_vr_min_ms": 999.0,
        "dealiased_vr_max_ms": -999.0,
        "bg_sqerr_before_sum": 0.0,
        "bg_sqerr_after_sum": 0.0,
        "bg_count": 0,
    }
    per_radar_counts: Dict[str, Dict[str, int]] = {
        s: {"sweeps": 0, "z_gates_qc": 0, "vr_gates_qc": 0, "vr_superobs": 0} for s in icaos
    }

    # Clear-air levels stand above one height, the median radar's, for the echo marks, the coverage and the report alike.
    site_alts = {d.icao: float(d.site_alt_m) for d in decoded_list if d.sweeps and d.icao}
    base_elev = float(np.median(list(site_alts.values()))) if site_alts else 0.0

    for dec in decoded_list:
        if not dec.sweeps or not dec.icao:
            continue
        icao = dec.icao
        iid = icao_to_id[icao]
        rm = radar_meta.setdefault(
            icao,
            {
                "lat": dec.site_lat,
                "lon": dec.site_lon,
                "alt_m": dec.site_alt_m,
                "min_el": 90.0,
                "max_el": 0.0,
                "last_ts": t_end_utc - 60.0,
            },
        )
        if icao not in ca_echo_by_radar:
            ca_echo_by_radar[icao] = np.zeros((ca_nz, ca_ny, ca_nx), dtype=bool)

        near_gates: List[Tuple[np.ndarray, ...]] = []          # this volume's unfolded gates near the radar, for the bird test
        ground: Dict[int, MomentGrid] = {}  # per Doppler sweep of this volume
        clean = None
        if radar_winds == "volume":
            from .volume_wind import clean_volume
            clean = clean_volume(dec, model=model_wind)
            found_winds[icao] = {"wind": clean.wind, "facts": clean.facts}

        def ground_on(sweep: SweepData, m: MomentGrid) -> Optional[np.ndarray]:
            """Ground gates on the gates of moment ``m`` of ``sweep``."""
            dop = _find_doppler_sweep(sweep, dec.sweeps)
            if dop is None:
                return None
            if id(dop) not in ground:
                ground[id(dop)] = _ground_of(dop)
            return _resample_moment_to_target(
                ground[id(dop)], dop.az_deg, sweep.az_deg, m.first_gate_m, m.gate_step_m, m.data.shape[1]
            ) > 0.5

        for sw in dec.sweeps:
            if sw.elev_deg_mean < LOWEST_TILT_DEG or sw.elev_deg_mean > 20.0:
                continue
            sw_ts_med = float(np.median(sw.timestamps_utc))
            # A beam belongs to the window it was measured in. Until 1.2.12 a sweep up to 3 min outside was taken in and its time
            # set to the window's edge: 11 to 16 % of the reports were later than the analysis, and the next window took them again.
            in_time = ((sw.timestamps_utc > t_start_utc) & (sw.timestamps_utc <= t_end_utc))[:, None]
            if not np.any(in_time):
                continue
            rm["min_el"] = min(rm["min_el"], sw.elev_deg_mean)
            rm["max_el"] = max(rm["max_el"], sw.elev_deg_mean)
            rm["last_ts"] = max(rm["last_ts"], min(t_end_utc - 1.0, max(t_start_utc + 1.0, sw_ts_med)))
            per_radar_counts[icao]["sweeps"] += 1

            rho_pair = _find_paired_rho(sw, dec.sweeps)

            # ---- 1. 3D Reflectivity (Z) QC & Superobbing ----
            if "REF" in sw.moments:
                dealias_totals["n_sweeps_z"] += 1
                ref_m = sw.moments["REF"]
                z_arr = ref_m.data
                _nrad, ng = z_arr.shape
                r_m = ref_m.first_gate_m + np.arange(ng, dtype=np.float32) * ref_m.gate_step_m
                lat, lon, h_msl, _sg, _lel = beam_geometry_43earth(
                    sw.site_lat, sw.site_lon, sw.site_alt_m, sw.az_deg, sw.el_deg, r_m
                )

                in_range = (r_m[None, :] >= 10000.0) & (r_m[None, :] <= 230000.0)
                hill = hill_angle(icao, sw.az_deg, r_m)
                unblocked = over_the_ground(hill, sw.el_deg, h_msl.shape)

                raw_echo = in_range & unblocked & np.isfinite(z_arr) & (z_arr >= 5.0) & (z_arr <= 75.0)
                dealias_totals["n_gates_z_raw"] += int(np.sum(raw_echo))

                if rho_pair is not None:
                    rho_m, rho_az = rho_pair
                    rho_aligned = _resample_moment_to_target(
                        rho_m, rho_az, sw.az_deg, ref_m.first_gate_m, ref_m.gate_step_m, ng
                    )
                    bio_clutter = raw_echo & np.isfinite(rho_aligned) & (rho_aligned < 0.70) & (z_arr < 30.0)
                    dealias_totals["n_gates_z_rejected_rhohv"] += int(np.sum(bio_clutter))
                    qc_z = raw_echo & ~bio_clutter
                else:
                    qc_z = raw_echo

                gnd = ground_on(sw, ref_m)
                gone = None
                if gnd is not None:
                    gone = qc_z & gnd & in_time
                    dealias_totals["n_gates_z_rejected_ground"] += int(np.sum(gone))
                    qc_z = qc_z & ~gnd

                qc_z_sp = _speckle_filter_3x3(qc_z, min_neighbors=2)
                dealias_totals["n_gates_z_rejected_speckle"] += int(np.sum(qc_z & ~qc_z_sp))
                qc_z = qc_z_sp

                in_box = (
                    (lat >= grid.south) & (lat < grid.north)
                    & (lon >= grid.west) & (lon < grid.east)
                    & (h_msl >= grid.z_min_m) & (h_msl < grid.z_max_m)
                )
                if gone is not None and np.any(gone & in_box):
                    ri, gi = np.nonzero(gone & in_box)
                    cell = np.stack([(lat[ri, gi] - grid.south) / grid.dlat, (lon[ri, gi] - grid.west) / grid.dlon, (h_msl[ri, gi] - grid.z_min_m) / grid.dz_m])
                    one = np.unique(cell.astype(np.int64), axis=1, return_index=True)[1]
                    ts = np.clip(sw.timestamps_utc[ri[one]], t_start_utc + 1.0, t_end_utc - 1.0)
                    gnd_parts.append(np.stack([lat[ri, gi][one], lon[ri, gi][one], h_msl[ri, gi][one], ts]).astype(np.float64))
                looked = in_range & unblocked & in_box & ~ref_m.range_folded & (r_m[None, :] >= SEEN_RANGE_M[0]) & (r_m[None, :] <= SEEN_RANGE_M[1])
                if np.any(looked):
                    sy = np.clip(((lat[looked] - grid.south) / ca_dlat).astype(np.int64), 0, ca_ny - 1)
                    sx = np.clip(((lon[looked] - grid.west) / ca_dlon).astype(np.int64), 0, ca_nx - 1)
                    st = np.clip(sw.timestamps_utc, t_start_utc + 1.0, t_end_utc - 1.0)
                    seen.append((float(st.min()), float(st.max()), seen_boxes(looked, hill, sw.el_deg, r_m, h_msl, sy * ca_nx + sx, ca_ny * ca_nx)))
                in_dom = qc_z & in_box & in_time
                n_pass = int(np.sum(in_dom))
                dealias_totals["n_gates_z_qc_pass"] += n_pass
                per_radar_counts[icao]["z_gates_qc"] += n_pass

                if n_pass > 0:
                    ri, gi = np.nonzero(in_dom)
                    la_g = lat[ri, gi]
                    lo_g = lon[ri, gi]
                    hh_g = h_msl[ri, gi]
                    zz_g = z_arr[ri, gi]
                    ts_g = np.clip(sw.timestamps_utc[ri], t_start_utc + 1.0, t_end_utc - 1.0)

                    if build_clear_air:
                        cy = np.clip(((la_g - grid.south) / ca_dlat).astype(np.int32), 0, ca_ny - 1)
                        cx = np.clip(((lo_g - grid.west) / ca_dlon).astype(np.int32), 0, ca_nx - 1)
                        cz = np.argmin(np.abs((hh_g - base_elev)[:, None] - ca_z_arr[None, :]), axis=1)
                        ca_echo_grid[cz, cy, cx] = True
                        ca_echo_by_radar[icao][cz, cy, cx] = True

                    ix = np.clip(((lo_g - grid.west) / grid.dlon).astype(np.int64), 0, nx - 1)
                    iy = np.clip(((la_g - grid.south) / grid.dlat).astype(np.int64), 0, ny - 1)
                    iz = np.clip(((hh_g - grid.z_min_m) / grid.dz_m).astype(np.int64), 0, nz - 1)
                    it = np.maximum(0, ((ts_g - t_start_utc) // grid.dt_sec).astype(np.int64))
                    keys = it * stride_t + iz * stride_z + iy * stride_y + ix

                    zlin = np.power(10.0, zz_g.astype(np.float64) * 0.1)
                    order = np.argsort(keys)
                    ks = keys[order]
                    uniq, first_idx, counts = np.unique(ks, return_index=True, return_counts=True)
                    zlin_s = np.add.reduceat(zlin[order], first_idx)
                    lat_s = np.add.reduceat(la_g[order].astype(np.float64), first_idx)
                    lon_s = np.add.reduceat(lo_g[order].astype(np.float64), first_idx)
                    h_s = np.add.reduceat(hh_g[order].astype(np.float64), first_idx)
                    t_s = np.add.reduceat(ts_g[order].astype(np.float64), first_idx)

                    # The box's reflectivity is the mean over every gate the beam looked at in it, the ones with no echo
                    # as zero. Over the echo gates alone, scattered weak echo read as a full box of it (2 to 7 dB too
                    # high at 5 to 15 dBZ on seven radars). Gates taken out by the quality control are not counted.
                    boxes = np.zeros((ny, nx), dtype=bool)
                    boxes[iy, ix] = True
                    rj, gj = np.nonzero(in_range & unblocked & in_box & in_time & ~raw_echo & ~ref_m.range_folded)
                    jx = np.clip(((lon[rj, gj] - grid.west) / grid.dlon).astype(np.int64), 0, nx - 1)
                    jy = np.clip(((lat[rj, gj] - grid.south) / grid.dlat).astype(np.int64), 0, ny - 1)
                    near = boxes[jy, jx]
                    rj, gj, jx, jy = rj[near], gj[near], jx[near], jy[near]
                    jz = np.clip(((h_msl[rj, gj] - grid.z_min_m) / grid.dz_m).astype(np.int64), 0, nz - 1)
                    tj = np.clip(sw.timestamps_utc[rj], t_start_utc + 1.0, t_end_utc - 1.0)
                    jt = np.maximum(0, ((tj - t_start_utc) // grid.dt_sec).astype(np.int64))
                    kj = jt * stride_t + jz * stride_z + jy * stride_y + jx
                    at = np.minimum(np.searchsorted(uniq, kj), len(uniq) - 1)
                    here = uniq[at] == kj
                    looked = counts + np.bincount(at[here], minlength=len(uniq))
                    weak = z_arr[rj[here], gj[here]].astype(np.float64)                  # under 5 dBZ, or no echo (NaN)
                    zlin_s = zlin_s + np.bincount(
                        at[here], weights=np.where(np.isfinite(weak) & (weak < 5.0), np.power(10.0, 0.1 * np.nan_to_num(weak, nan=-99.0)), 0.0),
                        minlength=len(uniq),
                    )

                    for k_u, zl_u, la_u, lo_u, h_u, t_u, c_u, n_u in zip(uniq, zlin_s, lat_s, lon_s, h_s, t_s, counts, looked):
                        ki = int(k_u)
                        acc = z_acc.get(ki)
                        if acc is None:
                            z_acc[ki] = [float(zl_u), float(la_u), float(lo_u), float(h_u), float(t_u), float(c_u), float(n_u)]
                        else:
                            acc[0] += float(zl_u); acc[1] += float(la_u); acc[2] += float(lo_u)
                            acc[3] += float(h_u); acc[4] += float(t_u); acc[5] += float(c_u); acc[6] += float(n_u)

            # ---- 2. 3D Radial Velocity (Vr) QC, Dealiasing & Per-Radar Superobbing ----
            if "VEL" in sw.moments:
                nyq_med = float(np.nanmedian(sw.nyquist_ms))
                if not np.isfinite(nyq_med) or nyq_med < 10.0:
                    continue
                dealias_totals["n_sweeps_vr"] += 1
                dealias_totals["nyquist_min_ms"] = min(dealias_totals["nyquist_min_ms"], float(np.nanmin(sw.nyquist_ms)))
                dealias_totals["nyquist_max_ms"] = max(dealias_totals["nyquist_max_ms"], float(np.nanmax(sw.nyquist_ms)))

                vel_m = sw.moments["VEL"]
                vr_raw = vel_m.data
                _nrad, ng = vr_raw.shape
                r_m = vel_m.first_gate_m + np.arange(ng, dtype=np.float32) * vel_m.gate_step_m
                lat, lon, h_msl, s_ground, local_el = beam_geometry_43earth(
                    sw.site_lat, sw.site_lon, sw.site_alt_m, sw.az_deg, sw.el_deg, r_m
                )

                in_range = (r_m[None, :] >= 10000.0) & (r_m[None, :] <= 230000.0)
                hill = hill_angle(icao, sw.az_deg, r_m)
                unblocked = over_the_ground(hill, sw.el_deg, h_msl.shape)

                dealias_totals["n_gates_vr_rejected_rf"] += int(np.sum(in_range & vel_m.range_folded))
                vr_valid = in_range & unblocked & np.isfinite(vr_raw) & (~vel_m.range_folded)
                dealias_totals["n_gates_vr_raw"] += int(np.sum(vr_valid))

                rej_mask = np.zeros_like(vr_valid)
                low_rho = np.zeros_like(vr_valid)
                if "REF" in sw.moments:
                    z_al = _resample_moment_to_target(
                        sw.moments["REF"], sw.az_deg, sw.az_deg, vel_m.first_gate_m, vel_m.gate_step_m, ng
                    )
                    rej_mask |= (~np.isfinite(z_al)) | (z_al < 5.0)
                else:
                    z_al = None

                if "SW" in sw.moments:
                    sw_al = _resample_moment_to_target(
                        sw.moments["SW"], sw.az_deg, sw.az_deg, vel_m.first_gate_m, vel_m.gate_step_m, ng
                    )
                    rej_mask |= np.isfinite(sw_al) & (sw_al > 10.0)

                if rho_pair is not None and z_al is not None:
                    rho_m, rho_az = rho_pair
                    rho_al = _resample_moment_to_target(
                        rho_m, rho_az, sw.az_deg, vel_m.first_gate_m, vel_m.gate_step_m, ng
                    )
                    rej_mask |= np.isfinite(rho_al) & (rho_al < 0.70) & (z_al < 30.0)
                    low_rho = np.isfinite(rho_al) & (rho_al < BIRD_LOW_RHO)

                dealias_totals["n_gates_vr_rejected_lowz_or_sw"] += int(np.sum(vr_valid & rej_mask))
                gnd = ground_on(sw, vel_m)
                dealias_totals["n_gates_vr_rejected_ground"] += int(np.sum(vr_valid & ~rej_mask & gnd))
                rej_mask |= gnd
                vr_qc = _speckle_filter_3x3(vr_valid & (~rej_mask), min_neighbors=2)
                if clean is not None:
                    vr_clean = np.full(vr_raw.shape, np.nan, dtype=np.float32)
                    v = clean.speeds.get(id(sw))
                    if v is not None:
                        n = min(v.shape[1], ng)
                        vr_clean[:, :n] = v[:, :n]
                    vr_qc = np.isfinite(vr_clean)
                if not np.any(vr_qc):
                    continue

                u_bg, v_bg = wind_bg.eval_uv(lat, lon, h_msl)
                az_here = azimuth_at_gate(sw.site_lat, sw.site_lon, sw.az_deg[:, None], lat, lon)
                az_r = np.radians(az_here).astype(np.float32)
                cos_el = np.cos(local_el)
                sin_el = np.sin(local_el)
                vr_bg = u_bg * (np.sin(az_r) * cos_el) + v_bg * (np.cos(az_r) * cos_el)

                if clean is not None:
                    vr_dealiased, dstat = vr_clean, _counts_of_clean(vr_raw, vr_clean, vr_bg, sw.nyquist_ms)
                else:
                    vr_dealiased, dstat = _dealias_sweep_vr(vr_raw, vr_qc, vr_bg, sw.nyquist_ms, sw.az_deg)

                if clean is None and wind_bg.u_grid is not None and z_al is not None:      # clean_volume has taken the birds out
                    pi, pg = np.nonzero(vr_qc & (s_ground <= BIRD_RANGE_M) & np.isfinite(vr_dealiased))
                    near_gates.append((az_r[pi, pg], local_el[pi, pg], h_msl[pi, pg], vr_dealiased[pi, pg],
                                       np.full(pi.size, len(near_gates)), low_rho[pi, pg], z_al[pi, pg], sw.timestamps_utc[pi]))

                dealias_totals["n_gates_vr_unfolded_bg"] += dstat["n_unfolded_bg"]
                dealias_totals["n_gates_vr_unfolded_spatial"] += dstat["n_unfolded_spatial"]
                dealias_totals["vr_jumps_before"] += dstat["jumps_before"]
                dealias_totals["vr_jumps_after"] += dstat["jumps_after"]
                n_vg = dstat["n_valid_gates"]
                if n_vg > 0:
                    dealias_totals["bg_sqerr_before_sum"] += (dstat["bg_rmse_before"] ** 2) * n_vg
                    dealias_totals["bg_sqerr_after_sum"] += (dstat["bg_rmse_after"] ** 2) * n_vg
                    dealias_totals["bg_count"] += n_vg
                    dealias_totals["raw_vr_min_ms"] = min(dealias_totals["raw_vr_min_ms"], float(np.nanmin(vr_raw[vr_qc])))
                    dealias_totals["raw_vr_max_ms"] = max(dealias_totals["raw_vr_max_ms"], float(np.nanmax(vr_raw[vr_qc])))
                    dealias_totals["dealiased_vr_min_ms"] = min(dealias_totals["dealiased_vr_min_ms"], float(np.nanmin(vr_dealiased[vr_qc])))
                    dealias_totals["dealiased_vr_max_ms"] = max(dealias_totals["dealiased_vr_max_ms"], float(np.nanmax(vr_dealiased[vr_qc])))

                in_dom = (
                    vr_qc & in_time
                    & np.isfinite(vr_dealiased)
                    & (np.abs(vr_dealiased) <= 75.0)
                    & (lat >= grid.south) & (lat < grid.north)
                    & (lon >= grid.west) & (lon < grid.east)
                    & (h_msl >= grid.z_min_m) & (h_msl < grid.z_max_m)
                )
                n_vpass = int(np.sum(in_dom))
                dealias_totals["n_gates_vr_qc_pass"] += n_vpass
                per_radar_counts[icao]["vr_gates_qc"] += n_vpass

                if n_vpass > 0:
                    ri, gi = np.nonzero(in_dom)
                    la_g = lat[ri, gi]
                    lo_g = lon[ri, gi]
                    hh_g = h_msl[ri, gi]
                    vv_g = vr_dealiased[ri, gi]
                    ts_g = np.clip(sw.timestamps_utc[ri], t_start_utc + 1.0, t_end_utc - 1.0)
                    az_g = az_here[ri, gi]
                    el_g = np.degrees(local_el[ri, gi]).astype(np.float64)
                    st_g = sin_el[ri, gi].astype(np.float64)
                    cact_g = (np.cos(np.radians(az_g)) * np.cos(local_el[ri, gi])).astype(np.float64)
                    sact_g = (np.sin(np.radians(az_g)) * np.cos(local_el[ri, gi])).astype(np.float64)

                    ix = np.clip(((lo_g - grid.west) / grid.dlon).astype(np.int64), 0, nx - 1)
                    iy = np.clip(((la_g - grid.south) / grid.dlat).astype(np.int64), 0, ny - 1)
                    iz = np.clip(((hh_g - grid.z_min_m) / grid.dz_m).astype(np.int64), 0, nz - 1)
                    it = np.maximum(0, ((ts_g - t_start_utc) // grid.dt_sec).astype(np.int64))
                    keys = it * stride_t + iz * stride_z + iy * stride_y + ix
                    zz_g = z_al[ri, gi].astype(np.float64) if z_al is not None else np.full(ri.size, np.nan)
                    z_there = np.isfinite(zz_g)
                    zlin_g = np.where(z_there, np.power(10.0, 0.1 * np.where(z_there, zz_g, 0.0)), 0.0)

                    order = np.argsort(keys)
                    ks = keys[order]
                    uniq, first_idx, counts = np.unique(ks, return_index=True, return_counts=True)
                    zl_s = np.add.reduceat(zlin_g[order], first_idx)
                    zn_s = np.add.reduceat(z_there[order].astype(np.float64), first_idx)
                    lr_s = np.add.reduceat(low_rho[ri, gi][order].astype(np.float64), first_idx)
                    vn_s = np.add.reduceat(sw.nyquist_ms[ri][order].astype(np.float64), first_idx)
                    vv_o = vv_g[order].astype(np.float64)
                    vr_s = np.add.reduceat(vv_o, first_idx)
                    vr2_s = np.add.reduceat(vv_o * vv_o, first_idx)
                    lat_s = np.add.reduceat(la_g[order].astype(np.float64), first_idx)
                    lon_s = np.add.reduceat(lo_g[order].astype(np.float64), first_idx)
                    h_s = np.add.reduceat(hh_g[order].astype(np.float64), first_idx)
                    t_s = np.add.reduceat(ts_g[order].astype(np.float64), first_idx)
                    st_s = np.add.reduceat(st_g[order], first_idx)
                    cact_s = np.add.reduceat(cact_g[order], first_idx)
                    sact_s = np.add.reduceat(sact_g[order], first_idx)
                    el_s = np.add.reduceat(el_g[order], first_idx)

                    for idx_u in range(len(uniq)):
                        kpair = (iid, int(uniq[idx_u]))
                        vals = [
                            float(vr_s[idx_u]), float(vr2_s[idx_u]),
                            float(lat_s[idx_u]), float(lon_s[idx_u]),
                            float(h_s[idx_u]), float(t_s[idx_u]),
                            float(st_s[idx_u]), float(cact_s[idx_u]),
                            float(sact_s[idx_u]), float(el_s[idx_u]),
                            float(counts[idx_u]),
                            float(zl_s[idx_u]), float(zn_s[idx_u]), float(lr_s[idx_u]), float(vn_s[idx_u]),
                        ]
                        acc = vr_acc.get(kpair)
                        if acc is None:
                            vr_acc[kpair] = vals
                        else:
                            for j in range(len(vals)):
                                acc[j] += vals[j]

        # Without HRRR the unfolding wind is itself made from these radars, birds and all, and cannot tell.
        if near_gates and flying(dec.site_lat, dec.site_lon, float(np.median(np.concatenate([g[-1] for g in near_gates])))):
            az_n, el_n, h_n, vr_n, sweep_n, low_n, z_n, _t = (np.concatenate(c) for c in zip(*near_gates))

            def over_site(z_msl: float) -> Tuple[float, float]:
                bu, bv = wind_bg.eval_uv(*(np.array([x], dtype=np.float32) for x in (dec.site_lat, dec.site_lon, z_msl)))
                return float(bu[0]), float(bv[0])

            birds.setdefault(iid, set()).update(bird_layers(
                az_n, el_n, h_n, vr_n, sweep_n, low_n, z_n, dec.site_alt_m, over_site))

    # ---- Finalize 3D Z Superobs ----
    z_rows = [(k, v) for k, v in z_acc.items() if v[5] >= min_gates_z]
    nz_obs = len(z_rows)
    if nz_obs > 0:
        z_arr_m = np.array([v for _, v in z_rows], dtype=np.float64)
        cnt_z = z_arr_m[:, 5]
        z_dbz = (10.0 * np.log10(np.maximum(1e-3, z_arr_m[:, 0] / z_arr_m[:, 6]))).astype(np.float32)
        z_lat = (z_arr_m[:, 1] / cnt_z).astype(np.float32)
        z_lon = (z_arr_m[:, 2] / cnt_z).astype(np.float32)
        z_h = (z_arr_m[:, 3] / cnt_z).astype(np.float32)
        z_t = np.rint(z_arr_m[:, 4] / cnt_z).astype(np.int64)
        z_err = np.full(nz_obs, sigma_z_dbz, dtype=np.float32)
        z_is_ca = np.zeros(nz_obs, dtype=np.int32)
        z_sid = np.array(["MULTI3D"] * nz_obs, dtype=object)
    else:
        z_dbz = z_lat = z_lon = z_h = z_err = np.zeros(0, dtype=np.float32)
        z_t = np.zeros(0, dtype=np.int64)
        z_is_ca = np.zeros(0, dtype=np.int32)
        z_sid = np.zeros(0, dtype=object)

    # ---- Finalize Per-Radar 3D Vr Superobs & Multi-Doppler Cross-Beam Analysis ----
    vr_rows = [(k, v) for k, v in vr_acc.items() if v[10] >= min_gates_vr]

    def of_birds(iid: int, v: List[float]) -> bool:
        """A box in a layer of birds: weak echo, near the radar whatever its correlation, farther out by it."""
        n, rm = v[10], radar_meta[icaos[iid]]
        if int(layer_of(v[4] / n, rm["alt_m"])) not in birds.get(iid, ()):
            return False
        if v[12] > 0 and v[11] / v[12] >= 10.0 ** (0.1 * BIRD_ORDER_MAX_DBZ):
            return False
        east = (v[3] / n - rm["lon"]) * math.cos(math.radians(rm["lat"]))
        near = 111_195.0 * math.hypot(v[2] / n - rm["lat"], east) <= BIRD_RANGE_M
        return near or v[13] / n >= BIRD_LOW_RHO_SHARE

    if any(birds.values()):
        kept = [(k, v) for k, v in vr_rows if not of_birds(k[0], v)]
        dealias_totals["n_boxes_vr_left_out_birds"] = len(vr_rows) - len(kept)
        vr_rows = kept
    nvr_obs = len(vr_rows)
    cell_radars: Dict[int, Dict[int, List[float]]] = {}
    if nvr_obs > 0:
        vr_m = np.array([v for _, v in vr_rows], dtype=np.float64)
        cnt_v = vr_m[:, 10]
        vr_mean = (vr_m[:, 0] / cnt_v).astype(np.float32)
        vr_var = np.maximum(0.0, vr_m[:, 1] / cnt_v - (vr_m[:, 0] / cnt_v) ** 2)
        vr_err = np.clip(np.sqrt(2.0 ** 2 + vr_var), 2.0, 5.0).astype(np.float32)
        vr_lat = (vr_m[:, 2] / cnt_v).astype(np.float32)
        vr_lon = (vr_m[:, 3] / cnt_v).astype(np.float32)
        vr_h = (vr_m[:, 4] / cnt_v).astype(np.float32)
        vr_t = np.rint(vr_m[:, 5] / cnt_v).astype(np.int64)
        # the echo the wind was measured on: its particles fall through the air (NaN where the tilt had no reflectivity)
        vr_z = np.where(vr_m[:, 12] > 0, 10.0 * np.log10(np.maximum(1e-3, vr_m[:, 11]) / np.maximum(1.0, vr_m[:, 12])), np.nan).astype(np.float32)
        vr_nyq = (vr_m[:, 14] / cnt_v).astype(np.float32)         # half of one fold: the readers hold each report against the first guess with it
        st_m = vr_m[:, 6] / cnt_v
        cact_m = vr_m[:, 7] / cnt_v
        sact_m = vr_m[:, 8] / cnt_v
        vnorm = np.maximum(1e-6, np.sqrt(st_m * st_m + cact_m * cact_m + sact_m * sact_m))
        vr_st = (st_m / vnorm).astype(np.float32)
        vr_cact = (cact_m / vnorm).astype(np.float32)
        vr_sact = (sact_m / vnorm).astype(np.float32)
        vr_az = (np.degrees(np.arctan2(vr_sact, vr_cact)) % 360.0).astype(np.float32)
        vr_el = np.degrees(np.arcsin(np.clip(vr_st, -1.0, 1.0))).astype(np.float32)

        vr_sid_list = []
        vr_se_list = []
        for idx_r, ((iid, packed_k), _) in enumerate(vr_rows):
            ic = icaos[iid]
            vr_sid_list.append(ic)
            vr_se_list.append(radar_meta[ic]["alt_m"])
            per_radar_counts[ic]["vr_superobs"] += 1
            spatial_cell = packed_k % stride_t
            cell_radars.setdefault(spatial_cell, {}).setdefault(iid, []).append(float(vr_az[idx_r]))
        vr_sid = np.array(vr_sid_list, dtype=object)
        vr_se = np.array(vr_se_list, dtype=np.float32)
    else:
        vr_mean = vr_err = vr_z = vr_nyq = vr_lat = vr_lon = vr_h = vr_st = vr_cact = vr_sact = vr_az = vr_el = vr_se = np.zeros(0, dtype=np.float32)
        vr_t = np.zeros(0, dtype=np.int64)
        vr_sid = np.zeros(0, dtype=object)

    total_3d_vr_cells = len(cell_radars)
    cells_ge2 = 0
    cells_ge2_cross25 = 0
    cells_ge3 = 0
    cells_ge3_cross25 = 0
    cross_angles: List[float] = []
    by_alt_km: Dict[str, Dict[str, int]] = {}

    for scell, rmap in cell_radars.items():
        iz = int(scell // stride_z)
        alt_key = f"{(grid.z_min_m + (iz + 0.5) * grid.dz_m) / 1000.0:.1f}km"
        ab = by_alt_km.setdefault(alt_key, {"total": 0, "ge2_radars": 0, "ge2_cross25": 0})
        ab["total"] += 1
        nrad_c = len(rmap)
        if nrad_c >= 2:
            cells_ge2 += 1
            ab["ge2_radars"] += 1
            azs = [float(np.mean(v)) for v in rmap.values()]
            max_cross = 0.0
            for i in range(len(azs)):
                for j in range(i + 1, len(azs)):
                    d = abs(azs[i] - azs[j]) % 180.0
                    ang = min(d, 180.0 - d)
                    if ang > max_cross:
                        max_cross = ang
            cross_angles.append(max_cross)
            if max_cross >= 25.0:
                cells_ge2_cross25 += 1
                ab["ge2_cross25"] += 1
                if nrad_c >= 3:
                    cells_ge3_cross25 += 1
            if nrad_c >= 3:
                cells_ge3 += 1

    # ---- True 3D Clear-Air / No-Echo Builder (Z_obs = 0 dBZ) ----
    ca_lat = ca_lon = ca_h = ca_val = ca_err = np.zeros(0, dtype=np.float32)
    ca_t = np.zeros(0, dtype=np.int64)
    ca_sid = np.zeros(0, dtype=object)
    ca_stats: Dict[str, Any] = {"enabled": build_clear_air, "n_obs": 0}

    gnd_all = np.concatenate(gnd_parts, axis=1) if gnd_parts else np.zeros((4, 0))
    ground_at = dict(zip(("latitude", "longitude", "height", "dateTime"), gnd_all))
    if build_clear_air and radar_meta:
        padded = np.pad(ca_echo_grid, ((1, 1), (1, 1), (1, 1)), mode="constant", constant_values=False)
        echo_halo = np.zeros_like(ca_echo_grid)
        for dz_s in range(3):
            for dy_s in range(3):
                for dx_s in range(3):
                    echo_halo |= padded[dz_s : dz_s + ca_nz, dy_s : dy_s + ca_ny, dx_s : dx_s + ca_nx]

        lats_1d = grid.south + (np.arange(ca_ny, dtype=np.float64) + 0.5) * ca_dlat
        lons_1d = grid.west + (np.arange(ca_nx, dtype=np.float64) + 0.5) * ca_dlon
        la2, lo2 = np.meshgrid(lats_1d, lons_1d, indexing="ij")

        cover_cnt = seen_levels(seen, t_start_utc, t_end_utc, ca_ny, ca_nx, base_elev + ca_z_arr.astype(np.float64)).astype(np.int16)
        disagree = np.logical_or.reduce(list(ca_echo_by_radar.values()))

        valid_ca = (cover_cnt >= 1) & (~echo_halo) & (~disagree) & ~ground_boxes(ground_at, grid, ca_dlat, ca_dlon, ca_z_arr, base_elev)
        kz_i, ky_i, kx_i = np.nonzero(valid_ca)
        n_ca = int(kz_i.size)
        if n_ca > 0:
            ca_lat = lats_1d[ky_i].astype(np.float32)
            ca_lon = lons_1d[kx_i].astype(np.float32)
            ca_h = (ca_z_arr[kz_i] + base_elev).astype(np.float32)
            ca_val = np.zeros(n_ca, dtype=np.float32)
            ca_err = np.full(n_ca, sigma_z_dbz, dtype=np.float32)
            ca_t = np.full(n_ca, int(round(t_end_utc - 60.0)), dtype=np.int64)
            ca_sid = np.array(["CLEAR3D"] * n_ca, dtype=object)
        ca_stats = {
            "enabled": True,
            "n_obs": n_ca,
            "horizontal_spacing_km": clear_air_dx_km,
            "levels_agl_m": [float(x) for x in ca_z_arr],
            "min_range_km": 15.0,
            "max_range_km": 180.0,
            "covered_3d_cells_total": int(np.sum(cover_cnt >= 1)),
            "covered_by_ge2_radars_cells": int(np.sum(cover_cnt >= 2)),
            "excluded_echo_plus_halo_cells": int(np.sum((cover_cnt >= 1) & echo_halo)),
        }

    bg_cnt = max(1, dealias_totals["bg_count"])
    dealias_summary = {
        "wind_bg_source": dealias_totals["wind_bg_source"],
        "n_sweeps_z": dealias_totals["n_sweeps_z"],
        "n_sweeps_vr": dealias_totals["n_sweeps_vr"],
        "n_gates_z_raw": dealias_totals["n_gates_z_raw"],
        "n_gates_z_qc_pass": dealias_totals["n_gates_z_qc_pass"],
        "n_gates_z_rejected_rhohv": dealias_totals["n_gates_z_rejected_rhohv"],
        "n_gates_z_rejected_speckle": dealias_totals["n_gates_z_rejected_speckle"],
        "n_gates_z_rejected_ground": dealias_totals["n_gates_z_rejected_ground"],
        "n_gates_vr_rejected_ground": dealias_totals["n_gates_vr_rejected_ground"],
        "n_gates_vr_raw": dealias_totals["n_gates_vr_raw"],
        "n_gates_vr_qc_pass": dealias_totals["n_gates_vr_qc_pass"],
        "n_gates_vr_rejected_rf": dealias_totals["n_gates_vr_rejected_rf"],
        "n_gates_vr_rejected_lowz_or_sw": dealias_totals["n_gates_vr_rejected_lowz_or_sw"],
        "n_gates_vr_unfolded_bg": dealias_totals["n_gates_vr_unfolded_bg"],
        "n_gates_vr_unfolded_spatial": dealias_totals["n_gates_vr_unfolded_spatial"],
        "n_boxes_vr_left_out_birds": dealias_totals["n_boxes_vr_left_out_birds"],
        "nyquist_min_ms": round(dealias_totals["nyquist_min_ms"], 2) if dealias_totals["nyquist_min_ms"] < 900 else None,
        "nyquist_max_ms": round(dealias_totals["nyquist_max_ms"], 2) if dealias_totals["nyquist_max_ms"] > 0 else None,
        "raw_vr_min_ms": round(dealias_totals["raw_vr_min_ms"], 2) if dealias_totals["raw_vr_min_ms"] < 900 else None,
        "raw_vr_max_ms": round(dealias_totals["raw_vr_max_ms"], 2) if dealias_totals["raw_vr_max_ms"] > -900 else None,
        "dealiased_vr_min_ms": round(dealias_totals["dealiased_vr_min_ms"], 2) if dealias_totals["dealiased_vr_min_ms"] < 900 else None,
        "dealiased_vr_max_ms": round(dealias_totals["dealiased_vr_max_ms"], 2) if dealias_totals["dealiased_vr_max_ms"] > -900 else None,
        "bg_rmse_before_ms": round(math.sqrt(dealias_totals["bg_sqerr_before_sum"] / bg_cnt), 3),
        "bg_rmse_after_ms": round(math.sqrt(dealias_totals["bg_sqerr_after_sum"] / bg_cnt), 3),
        "spatial_jumps_gt_nyq_before": dealias_totals["vr_jumps_before"],
        "spatial_jumps_gt_nyq_after": dealias_totals["vr_jumps_after"],
    }

    multi_doppler = {
        "n_radars_active": len(icaos),
        "radars": icaos,
        "total_3d_vr_cells": total_3d_vr_cells,
        "cells_ge2_radars": cells_ge2,
        "cells_ge2_radars_cross_ge25deg": cells_ge2_cross25,
        "cells_ge3_radars": cells_ge3,
        "cells_ge3_radars_cross_ge25deg": cells_ge3_cross25,
        "frac_dual_doppler_ge25deg": round(cells_ge2_cross25 / max(1, total_3d_vr_cells), 4),
        "median_cross_angle_deg": round(float(np.median(cross_angles)), 2) if cross_angles else 0.0,
        "per_radar": per_radar_counts,
        "by_altitude": by_alt_km,
    }

    return {
        "z": {
            "latitude": z_lat, "longitude": z_lon, "height": z_h,
            "dateTime": z_t, "stationIdentification": z_sid,
            "isClearAir": z_is_ca, "reflectivity": z_dbz, "error": z_err,
        },
        "clear_air": {
            "latitude": ca_lat, "longitude": ca_lon, "height": ca_h,
            "dateTime": ca_t, "stationIdentification": ca_sid,
            "isClearAir": np.ones(len(ca_lat), dtype=np.int32),
            "reflectivity": ca_val, "error": ca_err,
        },
        "vr": {
            "latitude": vr_lat, "longitude": vr_lon, "height": vr_h,
            "stationElevation": vr_se, "beamAzimuthAngle": vr_az,
            "beamTiltAngle": vr_el, "sinTilt": vr_st,
            "cosAzimuthCosTilt": vr_cact, "sinAzimuthCosTilt": vr_sact,
            "dateTime": vr_t, "stationIdentification": vr_sid,
            "radialVelocity": vr_mean, "error": vr_err, "reflectivity": vr_z, "nyquistVelocity": vr_nyq,
        },
        "ground": ground_at,
        "seen": seen,
        "found_winds": found_winds,
        "dealiasing": dealias_summary,
        "multi_doppler": multi_doppler,
        "clear_air_stats": ca_stats,
    }


def write_radar_obs_bundle(
    result: Dict[str, Any],
    out_dir: Path,
    prefix: str = "",
    max_z_obs: int = 0,
    max_vr_obs: int = 0,
) -> Dict[str, Any]:
    """Write grouped NetCDF4 radar obs files: radar_z_3d, radar_clear_air_3d, radar_z (combined), and radar_vr."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = f"{prefix}_" if prefix else ""

    def maybe_thin(d: Dict[str, np.ndarray], cap: int) -> Dict[str, np.ndarray]:
        n = len(d["latitude"])
        if cap <= 0 or n <= cap:
            return d
        idx = np.linspace(0, n - 1, cap, dtype=int)
        return {k: v[idx] for k, v in d.items()}

    z = maybe_thin(result["z"], max_z_obs)
    ca = result["clear_air"]
    vr = maybe_thin(result["vr"], max_vr_obs)

    paths: Dict[str, str] = {}
    counts: Dict[str, int] = {}

    p_z = out_dir / f"{p}radar_z_3d.nc4"
    counts["radar_z_echo"] = write_obs_group_nc4(
        p_z,
        {
            "latitude": (z["latitude"], "degrees_north"),
            "longitude": (z["longitude"], "degrees_east"),
            "height": (z["height"], "m"),
            "dateTime": (z["dateTime"], "seconds since 1970-01-01T00:00:00Z"),
            "stationIdentification": (z["stationIdentification"], ""),
            "isClearAir": (z["isClearAir"], "1"),
        },
        {"reflectivity": (z["reflectivity"], z["error"], "dBZ")},
        {"source": "MULTI_NEXRAD_L2_3D_SUPEROB_ECHO"},
    )
    if counts["radar_z_echo"] > 0:
        paths["radar_z_echo"] = str(p_z)

    p_ca = out_dir / f"{p}radar_clear_air_3d.nc4"
    counts["radar_clear_air"] = write_obs_group_nc4(
        p_ca,
        {
            "latitude": (ca["latitude"], "degrees_north"),
            "longitude": (ca["longitude"], "degrees_east"),
            "height": (ca["height"], "m"),
            "dateTime": (ca["dateTime"], "seconds since 1970-01-01T00:00:00Z"),
            "stationIdentification": (ca["stationIdentification"], ""),
            "isClearAir": (ca["isClearAir"], "1"),
        },
        {"reflectivity": (ca["reflectivity"], ca["error"], "dBZ")},
        {"source": "MULTI_NEXRAD_L2_3D_CLEAR_AIR_0DBZ"},
    )
    if counts["radar_clear_air"] > 0:
        paths["radar_clear_air"] = str(p_ca)

    if len(z["latitude"]) + len(ca["latitude"]) > 0:
        comb = {
            k: np.concatenate([z[k], ca[k]])
            for k in (
                "latitude", "longitude", "height", "dateTime",
                "stationIdentification", "isClearAir", "reflectivity", "error",
            )
        }
        p_zc = out_dir / f"{p}radar_z.nc4"
        counts["radar_z"] = write_obs_group_nc4(
            p_zc,
            {
                "latitude": (comb["latitude"], "degrees_north"),
                "longitude": (comb["longitude"], "degrees_east"),
                "height": (comb["height"], "m"),
                "dateTime": (comb["dateTime"], "seconds since 1970-01-01T00:00:00Z"),
                "stationIdentification": (comb["stationIdentification"], ""),
                "isClearAir": (comb["isClearAir"], "1"),
            },
            {"reflectivity": (comb["reflectivity"], comb["error"], "dBZ")},
            {
                "source": "MULTI_NEXRAD_L2_3D_ECHO_PLUS_CLEAR_AIR",
                "echo_count": np.int32(len(z["latitude"])),
                "clear_air_count": np.int32(len(ca["latitude"])),
            },
        )
        paths["radar_z"] = str(p_zc)
    else:
        counts["radar_z"] = 0

    p_vr = out_dir / f"{p}radar_vr.nc4"
    counts["radar_vr"] = write_obs_group_nc4(
        p_vr,
        {
            "latitude": (vr["latitude"], "degrees_north"),
            "longitude": (vr["longitude"], "degrees_east"),
            "height": (vr["height"], "m"),
            "stationElevation": (vr["stationElevation"], "m"),
            "beamAzimuthAngle": (vr["beamAzimuthAngle"], "degree"),
            "beamTiltAngle": (vr["beamTiltAngle"], "degree"),
            "sinTilt": (vr["sinTilt"], "1"),
            "cosAzimuthCosTilt": (vr["cosAzimuthCosTilt"], "1"),
            "sinAzimuthCosTilt": (vr["sinAzimuthCosTilt"], "1"),
            "dateTime": (vr["dateTime"], "seconds since 1970-01-01T00:00:00Z"),
            "stationIdentification": (vr["stationIdentification"], ""),
            "reflectivity": (vr["reflectivity"], "dBZ"),
            "nyquistVelocity": (vr["nyquistVelocity"], "m s-1"),
        },
        {"radialVelocity": (vr["radialVelocity"], vr["error"], "m s-1")},
        {
            "source": "MULTI_NEXRAD_L2_3D_DEALIASED_VR",
            "wind_bg_source": str(result["dealiasing"]["wind_bg_source"]),
        },
    )
    if counts["radar_vr"] > 0:
        paths["radar_vr"] = str(p_vr)

    return {"paths": paths, "counts": counts}
