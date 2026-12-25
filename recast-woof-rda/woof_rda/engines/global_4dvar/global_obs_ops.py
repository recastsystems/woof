"""WOOF-RDA global_4dvar Global Observation Operators with Exact Transpose Adjoints & Huber VarQC.

Pure array-backend agnostic (NumPy on CPU, CuPy on GPU) differentiable forward
operators and exact transpose adjoints for all 5 global observation families:
  1. ``global_raob``     - 3D upper-air radiosondes (u, v, T, qv)
  2. ``global_aircraft`` - 3D AMDAR/ACARS aircraft reports (u, v, T, qv)
  3. ``global_sfc``      - Global surface METAR/SYNOP & marine buoys/ships
                           (p_sfc, T, qv, u, v) with hypsometric elevation
                           adjustment and gross-error background QC
  4. ``global_satwnd``   - Global satellite AMV winds (u, v) at pressure level
  5. ``global_gpsro``    - Global GNSS-RO refractivity:
                           ``N = 77.6 * (p_hPa / T) + 3.73e5 * (e_hPa / T^2)``
                           with exact analytical tangent and adjoint wrt (p, T, qv)

Huber VarQC (default ``delta = 3.0``) smoothly bounds outlier influence while
remaining C^1 smooth and strictly convex.
"""
from __future__ import annotations

import math

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .gfs17_window_adapter import GRAVITY, R_D, R_V, latlon_to_unit_xyz

EPS_MOIST: float = R_D / R_V  # 0.6217504332755632
GAMMA_LAPSE: float = 0.0065   # standard lapse rate [K m^-1] for surface elevation adjustment
OBS_FAMILIES: Tuple[str, ...] = (
    "global_raob",
    "global_aircraft",
    "global_sfc",
    "global_satwnd",
    "global_gpsro",
)


def _xp(arr: Any):
    if type(arr).__module__.startswith("cupy"):
        import cupy as cp
        return cp
    return np


def _fixed_order_add(xp, dst_flat, flat_idx, vals, plans: Optional[Dict[Any, Any]] = None, key: Any = None) -> None:
    """``dst_flat[flat_idx[i]] += vals[i]`` in one fixed order, so an adjoint gives the same bits on every run.

    NumPy adds in index order (``np.add.at``). On the card each target sums its entries in ascending entry order, one
    thread a target (``woof_rda.engines.det_scatter.GatherPlan``); float atomics (``cupyx.scatter_add``) summed in the
    order the threads arrived, and two runs of the global driver then took different gradients. The plan depends only
    on the index, so an operator keeps it in ``plans[key]`` and builds it once.
    """
    if xp is np:
        np.add.at(dst_flat, flat_idx, vals)
        return
    from woof_rda.engines.det_scatter import GatherPlan

    plan = None if plans is None else plans.get(key)
    if plan is None:
        plan = GatherPlan(xp.asarray(flat_idx))
        if plans is not None:
            plans[key] = plan
    v = xp.ascontiguousarray(vals, dtype=dst_flat.dtype).ravel()
    if int(v.size) != plan.n_entries:
        raise ValueError(f"fixed-order add: {v.size} values for a plan of {plan.n_entries} entries ({key})")
    plan.gather(dst_flat, v)


def _plans(op: Any) -> Dict[Any, Any]:
    """The fixed-order plans an operator keeps for its static stencils (built on the first adjoint on the card)."""
    d = op.__dict__.get("_det_plans")
    if d is None:
        d = op.__dict__["_det_plans"] = {}
    return d


def build_horizontal_knn_weights(
    mesh_xyz: np.ndarray,
    obs_lat_deg: np.ndarray,
    obs_lon_deg: np.ndarray,
    *,
    k: int = 3,
    power: float = 2.0,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute k-NN spherical IDW interpolation indices and normalized weights.

    Returns:
      - ``idx``: ``(n_obs, k)`` int64 cell indices
      - ``w``: ``(n_obs, k)`` float64 weights summing to 1.0 per obs
    """
    n_cells = int(mesh_xyz.shape[0])
    k_eff = min(max(1, int(k)), n_cells)
    obs_xyz = latlon_to_unit_xyz(obs_lat_deg, obs_lon_deg)
    if obs_xyz.shape[0] == 0:
        return np.zeros((0, k_eff), dtype=np.int64), np.zeros((0, k_eff), dtype=np.float64)

    tree = cKDTree(np.asarray(mesh_xyz, dtype=np.float64))
    dists, idx = tree.query(obs_xyz, k=k_eff)
    if k_eff == 1:
        dists = dists[:, None]
        idx = idx[:, None]
    dists = np.asarray(dists, dtype=np.float64)
    idx = np.asarray(idx, dtype=np.int64)

    # Exact hit handling: if closest cell is essentially coincident, weight=1 on nearest
    exact = dists[:, 0] < 1e-10
    inv = 1.0 / np.maximum(dists, eps) ** float(power)
    w = inv / np.sum(inv, axis=1, keepdims=True)
    if np.any(exact):
        w[exact] = 0.0
        w[exact, 0] = 1.0
    return idx, w


def build_vertical_interp_weights(
    coord_profile: np.ndarray,
    obs_coord: np.ndarray,
    *,
    descending: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build linear vertical interpolation bracket indices and weights per obs.

    Args:
      coord_profile: ``(n_obs, nz)`` horizontally interpolated column coordinate
        (e.g., ``ln(p)`` when ``descending=True``, or height ``z`` when ``descending=False``).
      obs_coord: ``(n_obs,)`` target observation coordinate.
      descending: True if ``coord_profile[:, k]`` decreases with level index ``k`` (pressure/ln(p)).

    Returns:
      ``(k_lo, k_hi, w_lo, w_hi)`` arrays of shape ``(n_obs,)`` with ``w_lo + w_hi == 1.0``.
    """
    n_obs, nz = coord_profile.shape
    k_lo = np.zeros(n_obs, dtype=np.int64)
    k_hi = np.zeros(n_obs, dtype=np.int64)
    w_lo = np.ones(n_obs, dtype=np.float64)
    w_hi = np.zeros(n_obs, dtype=np.float64)
    if nz <= 1 or n_obs == 0:
        return k_lo, k_hi, w_lo, w_hi

    for i in range(n_obs):
        prof = coord_profile[i]
        target = float(obs_coord[i])
        if descending:
            # prof[0] >= prof[1] >= ... >= prof[nz-1]
            if target >= prof[0]:
                k_lo[i], k_hi[i], w_lo[i], w_hi[i] = 0, 0, 1.0, 0.0
            elif target <= prof[-1]:
                k_lo[i], k_hi[i], w_lo[i], w_hi[i] = nz - 1, nz - 1, 1.0, 0.0
            else:
                # Search on negated ascending profile
                j = int(np.searchsorted(-prof, -target))
                j = min(max(j, 1), nz - 1)
                c0, c1 = float(prof[j - 1]), float(prof[j])
                denom = c1 - c0
                alpha = 0.0 if abs(denom) < 1e-12 else (target - c0) / denom
                alpha = float(np.clip(alpha, 0.0, 1.0))
                k_lo[i], k_hi[i] = j - 1, j
                w_lo[i], w_hi[i] = 1.0 - alpha, alpha
        else:
            # Ascending (e.g., geometric height z)
            if target <= prof[0]:
                k_lo[i], k_hi[i], w_lo[i], w_hi[i] = 0, 0, 1.0, 0.0
            elif target >= prof[-1]:
                k_lo[i], k_hi[i], w_lo[i], w_hi[i] = nz - 1, nz - 1, 1.0, 0.0
            else:
                j = int(np.searchsorted(prof, target))
                j = min(max(j, 1), nz - 1)
                c0, c1 = float(prof[j - 1]), float(prof[j])
                denom = c1 - c0
                alpha = 0.0 if abs(denom) < 1e-12 else (target - c0) / denom
                alpha = float(np.clip(alpha, 0.0, 1.0))
                k_lo[i], k_hi[i] = j - 1, j
                w_lo[i], w_hi[i] = 1.0 - alpha, alpha
    return k_lo, k_hi, w_lo, w_hi


def interp_2d_fwd(field_1d: Any, h_idx: Any, h_w: Any) -> Any:
    """Horizontal k-NN interpolation on 1D cell field ``(nC,)`` -> ``(n_obs,)``."""
    xp = _xp(field_1d)
    hi = xp.asarray(h_idx)
    hw = xp.asarray(h_w, dtype=field_1d.dtype)
    return xp.sum(field_1d[hi] * hw, axis=1)


def interp_2d_adj(
    y_bar: Any, n_cells: int, h_idx: Any, h_w: Any, *, plans: Optional[Dict[Any, Any]] = None, key: Any = None,
) -> Any:
    """Exact transpose adjoint of :func:`interp_2d_fwd`, summed in a fixed order (``plans``/``key``: where the
    caller keeps the order for its static index; see :func:`_fixed_order_add`)."""
    xp = _xp(y_bar)
    hi = xp.asarray(h_idx)
    hw = xp.asarray(h_w, dtype=y_bar.dtype)
    out = xp.zeros((int(n_cells),), dtype=y_bar.dtype)
    contrib = y_bar[:, None] * hw
    _fixed_order_add(xp, out, hi.reshape(-1), contrib.reshape(-1), plans, ("2d", int(n_cells), key))
    return out


def interp_3d_fwd(
    field_2d: Any,
    h_idx: Any,
    h_w: Any,
    k_lo: Any,
    k_hi: Any,
    w_lo: Any,
    w_hi: Any,
) -> Any:
    """Separable 3D (horizontal k-NN + vertical linear) interpolation on ``(nz, nC)`` -> ``(n_obs,)``."""
    xp = _xp(field_2d)
    dtype = field_2d.dtype
    hi = xp.asarray(h_idx)
    hw = xp.asarray(h_w, dtype=dtype)
    kl = xp.asarray(k_lo)
    kh = xp.asarray(k_hi)
    wl = xp.asarray(w_lo, dtype=dtype)
    wh = xp.asarray(w_hi, dtype=dtype)

    v_lo = xp.sum(field_2d[kl[:, None], hi] * hw, axis=1)
    v_hi = xp.sum(field_2d[kh[:, None], hi] * hw, axis=1)
    return wl * v_lo + wh * v_hi


def interp_3d_adj(
    y_bar: Any,
    shape_2d: Tuple[int, int],
    h_idx: Any,
    h_w: Any,
    k_lo: Any,
    k_hi: Any,
    w_lo: Any,
    w_hi: Any,
    *,
    plans: Optional[Dict[Any, Any]] = None,
    key: Any = None,
) -> Any:
    """Exact transpose adjoint of :func:`interp_3d_fwd`, summed in a fixed order (``plans``/``key`` as in
    :func:`interp_2d_adj`)."""
    xp = _xp(y_bar)
    dtype = y_bar.dtype
    hi = xp.asarray(h_idx)
    hw = xp.asarray(h_w, dtype=dtype)
    kl = xp.asarray(k_lo)
    kh = xp.asarray(k_hi)
    wl = xp.asarray(w_lo, dtype=dtype)
    wh = xp.asarray(w_hi, dtype=dtype)

    out = xp.zeros(shape_2d, dtype=dtype)
    k = int(hi.shape[1])
    c_lo = (y_bar * wl)[:, None] * hw
    c_hi = (y_bar * wh)[:, None] * hw
    kl_rep = xp.broadcast_to(kl[:, None], (kl.shape[0], k)).reshape(-1)
    kh_rep = xp.broadcast_to(kh[:, None], (kh.shape[0], k)).reshape(-1)
    hi_flat = hi.reshape(-1)
    if xp is np:
        np.add.at(out, (kl_rep, hi_flat), c_lo.reshape(-1))
        np.add.at(out, (kh_rep, hi_flat), c_hi.reshape(-1))
        return out
    # the lower then the upper level's entries, one plan for both (out is a fresh C-ordered (nz, nC) array)
    n_c = int(shape_2d[1])
    flat_idx = xp.concatenate([kl_rep.astype(xp.int64) * n_c + hi_flat, kh_rep.astype(xp.int64) * n_c + hi_flat])
    vals = xp.concatenate([c_lo.reshape(-1), c_hi.reshape(-1)])
    _fixed_order_add(xp, out.reshape(-1), flat_idx, vals, plans, ("3d", tuple(int(s) for s in shape_2d), key))
    return out


def huber_varqc(
    innov: Any,
    sigma: Any,
    *,
    delta: float = 3.0,
    weight: float = 1.0,
    valid_mask: Optional[Any] = None,
) -> Tuple[float, Any]:
    """Evaluate Huber VarQC cost and exact derivative wrt ``H(x)``.

    Given innovation ``d = H(x) - y`` and error std ``sigma > 0``:
      ``r = d / sigma``
      ``rho(r) = 0.5 * r^2`` if ``|r| <= delta`` else ``delta * (|r| - 0.5 * delta)``
      ``dJ/d(Hx) = (weight / sigma) * clip(r, -delta, +delta)``
    """
    xp = _xp(innov)
    dtype = innov.dtype
    sig = xp.maximum(xp.asarray(sigma, dtype=dtype), xp.asarray(1e-12, dtype=dtype))
    r = innov / sig
    ar = xp.abs(r)
    d_val = xp.asarray(float(delta), dtype=dtype)
    w_val = xp.asarray(float(weight), dtype=dtype)

    quad = ar <= d_val
    rho = xp.where(quad, 0.5 * r * r, d_val * (ar - 0.5 * d_val))
    psi = xp.where(quad, r, d_val * xp.sign(r))
    if valid_mask is not None:
        m = xp.asarray(valid_mask, dtype=dtype)
        rho = rho * m
        psi = psi * m

    cost = float(xp.sum(w_val * rho))
    d_hx = (w_val / sig) * psi
    return cost, d_hx


def geopotential_height(z_m: Any, lat_deg: Any) -> np.ndarray:
    """Geopotential height (m) of a geometric height above mean sea level (WMO-No. 8, gravity and radius by latitude).

    An occultation reports geometric height; the analyses the models start from, and so their levels, are in geopotential
    height. At 20 km the two differ by 11 m at the poles and 116 m at the equator."""
    s2 = np.sin(np.radians(np.asarray(lat_deg, dtype=np.float64))) ** 2
    g = 9.780325 * (1.0 + 0.00193185 * s2) / np.sqrt(1.0 - 0.00669435 * s2)
    r = 6378137.0 / (1.006803 - 0.006706 * s2)
    z = np.asarray(z_m, dtype=np.float64)
    return (g / 9.80665) * r * z / (r + z)


def gpsro_refractivity_fwd(
    p_pa: Any,
    temp_k: Any,
    qv: Any,
    *,
    wet_weight: Optional[Any] = None,
    mixing_ratio: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Exact GNSS-RO refractivity operator ``N(p, T, qv)`` and analytical partials.

    Formula:
      ``p_hPa = 0.01 * p_pa``
      ``e_hPa = p_hPa * qv_pos / (eps + (1 - eps) * qv_pos)``
      ``N = 77.6 * (p_hPa / T) + 3.73e5 * (w_wet * e_hPa / T^2)``

    ``mixing_ratio``: ``qv`` is per kg of dry air (MPAS), so ``e_hPa = p_hPa * qv_pos / (eps + qv_pos)``.

    When ``wet_weight`` is supplied (static background-derived dry upper-air mask in
    ``[0, 1]``, e.g., ``0`` above 9 km or ``T_bg < 235 K``), both the wet refractivity
    term and all wet partials (``dN/dp``, ``dN/dT``, ``dN/dqv``) are multiplied by
    ``wet_weight``, preserving exact analytical tangent/adjoint equivalence while
    preventing spurious UTLS moisture increments.
    """
    xp = _xp(p_pa)
    dtype = p_pa.dtype
    c1 = xp.asarray(77.6, dtype=dtype)
    c2 = xp.asarray(3.73e5, dtype=dtype)
    eps = xp.asarray(EPS_MOIST, dtype=dtype)
    scale_hpa = xp.asarray(0.01, dtype=dtype)

    p_hpa = scale_hpa * p_pa
    t_safe = xp.maximum(temp_k, xp.asarray(100.0, dtype=dtype))
    t_mask = (temp_k > xp.asarray(100.0, dtype=dtype)).astype(dtype)
    qv_pos = xp.maximum(qv, xp.asarray(0.0, dtype=dtype))
    qv_mask = (qv > xp.asarray(0.0, dtype=dtype)).astype(dtype)

    denom = eps + (qv_pos if mixing_ratio else (1.0 - eps) * qv_pos)
    e_hpa = p_hpa * qv_pos / denom
    if wet_weight is not None:
        w_wet = xp.asarray(wet_weight, dtype=dtype)
        e_eff = w_wet * e_hpa
        de_dp_hpa = w_wet * (qv_pos / denom)
        de_dqv = w_wet * ((p_hpa * eps / (denom * denom)) * qv_mask)
    else:
        e_eff = e_hpa
        de_dp_hpa = qv_pos / denom
        de_dqv = (p_hpa * eps / (denom * denom)) * qv_mask

    n_val = c1 * (p_hpa / t_safe) + c2 * (e_eff / (t_safe * t_safe))

    dn_dp_pa = scale_hpa * (c1 / t_safe + (c2 / (t_safe * t_safe)) * de_dp_hpa)
    dn_dT = (-c1 * p_hpa / (t_safe * t_safe) - 2.0 * c2 * e_eff / (t_safe * t_safe * t_safe)) * t_mask
    dn_dqv = (c2 / (t_safe * t_safe)) * de_dqv

    return n_val, {"dN_dp": dn_dp_pa, "dN_dT": dn_dT, "dN_dqv": dn_dqv}


@dataclass
class UpperAirObsSet:
    """3D upper-air observations (``global_raob`` or ``global_aircraft``)."""

    family: str
    lat_deg: np.ndarray        # (n,)
    lon_deg: np.ndarray        # (n,)
    p_pa: np.ndarray           # (n,) pressure level [Pa]
    var_name: np.ndarray       # (n,) str in {"u", "v", "T", "qv"}
    obs_val: np.ndarray        # (n,)
    sigma: np.ndarray          # (n,)
    weight: float = 1.0
    report_id: Optional[np.ndarray] = None  # (n,) optional: values of one balloon carry one number (see _share_in_layer)


@dataclass
class SurfaceObsSet:
    """Global surface & marine observations (``global_sfc``)."""

    lat_deg: np.ndarray        # (n,)
    lon_deg: np.ndarray        # (n,)
    elev_m: np.ndarray         # (n,) station/buoy elevation MSL [m]
    var_name: np.ndarray       # (n,) str in {"p_sfc", "T", "qv", "u", "v"}
    obs_val: np.ndarray        # (n,)
    sigma: np.ndarray          # (n,)
    gross_check_sigma: float = 8.0
    weight: float = 1.0
    f_10m: Optional[np.ndarray] = None          # (n,) optional 10m/k0 wind reduction factor
    t_sfc_offset: Optional[np.ndarray] = None   # (n,) optional (t2_bg - T0_bg) [K], clamped [-4, +4]
    qv_sfc_offset: Optional[np.ndarray] = None  # (n,) optional (q2_bg - qv0_bg) [kg/kg], clamped [-2e-3, +2e-3]


@dataclass
class SatWindObsSet:
    """Global satellite AMV winds (``global_satwnd``)."""

    lat_deg: np.ndarray        # (n,)
    lon_deg: np.ndarray        # (n,)
    p_pa: np.ndarray           # (n,)
    var_name: np.ndarray       # (n,) str in {"u", "v"}
    obs_val: np.ndarray        # (n,)
    sigma: np.ndarray          # (n,)
    weight: float = 1.0


@dataclass
class GpsroObsSet:
    """Global GNSS-RO refractivity observations (``global_gpsro``)."""

    lat_deg: np.ndarray        # (n,)
    lon_deg: np.ndarray        # (n,)
    z_m: np.ndarray            # (n,) geometric height MSL [m]
    obs_N: np.ndarray          # (n,) refractivity [N-units]
    sigma: np.ndarray          # (n,) refractivity obs error [N-units]
    weight: float = 1.0


@dataclass
class GlobalObsSlot:
    """Container for all 5 global observation families at a single 4D-Var time slot."""

    step: int
    raob: Optional[UpperAirObsSet] = None
    aircraft: Optional[UpperAirObsSet] = None
    sfc: Optional[SurfaceObsSet] = None
    satwnd: Optional[SatWindObsSet] = None
    gpsro: Optional[GpsroObsSet] = None


#: Background gross check of upper-air winds (raob, aircraft, satellite winds): a wind whose vector differs from
#: the background's by more than this is left out of the cost, both components. THE BREAKAGE THIS PREVENTS: reports
#: whose direction is mirrored (180 - d; airline AIREPs south of the equator, 2025-01-06) or otherwise wrong by
#: 50-110 m/s enter the cost with NCEP's prepBUFR mark "good"; Huber VarQC bounds their pull but not to zero.
UPPER_WIND_GROSS_MS = 25.0
#: The same check for upper-air temperatures (raob, aircraft). THE BREAKAGE THIS PREVENTS: a balloon with a broken sensor
#: (97372 Kupang, 2026-12-22 12Z: -24.5 C at 899 hPa, 45 K too cold) enters with the mark "good"; the Huber rule leaves
#: it a pull of 3 errors at every level, 1.4 K on the 927 hPa analysis over the station. On that day 20 K takes
#: out this sensor's four values and nothing else. 10 K also takes 29 others, most of them levels under the model's
#: ground in valleys; the fit to held-back balloons does not tell the two apart.
UPPER_TEMP_GROSS_K = 20.0
#: The same check for occultations, as a share of the background's refractivity.
GPSRO_GROSS_SHARE = 0.08


def _upper_wind_gross_mask(var_name, lat, lon, p, obs_val, hx_bg, gross_ms: float) -> np.ndarray:
    """1 where kept, 0 where the wind (u and v of one report together) is a gross error against the background."""
    n = obs_val.size
    mask = np.ones(n, dtype=np.float64)
    if gross_ms <= 0.0 or n == 0:
        return mask
    d = np.asarray(obs_val, dtype=np.float64) - np.asarray(hx_bg, dtype=np.float64)
    key = lambda i: (round(float(lat[i]), 5), round(float(lon[i]), 5), round(float(p[i]), 1))
    v_at = {key(i): i for i in np.nonzero(var_name == "v")[0]}
    seen_v = set()
    for i in np.nonzero(var_name == "u")[0]:
        j = v_at.get(key(i))
        if j is not None:
            seen_v.add(j)
            if math.hypot(d[i], d[j]) > gross_ms:
                mask[i] = mask[j] = 0.0
        elif abs(d[i]) > gross_ms:
            mask[i] = 0.0
    for j in np.nonzero(var_name == "v")[0]:
        if j not in seen_v and abs(d[j]) > gross_ms:
            mask[j] = 0.0
    return mask


def _share_in_layer(report_id, var_name, layer, kept) -> np.ndarray:
    """How many kept values of the same balloon and kind stand in the same model layer (1 for the values left out).

    A balloon sends about four values a layer and their misfits are nearly one and the same (likeness 0.78 within half a
    layer), so together they are worth one report: each error is taken times the root of this number."""
    n = np.ones(len(layer), dtype=np.float64)
    on = np.nonzero(np.asarray(kept) > 0)[0]
    if on.size:
        kind = np.unique(np.asarray(var_name)[on].astype(str), return_inverse=True)[1].ravel()
        key = np.stack([np.asarray(report_id)[on].astype(np.int64), np.asarray(layer)[on].astype(np.int64), kind])
        inv = np.unique(key, axis=1, return_inverse=True)[1].ravel()
        n[on] = np.bincount(inv)[inv]
    return n


class _CompiledUpperOp:
    """Precomputed 3D horizontal+log-p weights for RAOB / Aircraft / SATWND."""

    def __init__(
        self,
        family: str,
        mesh_xyz: np.ndarray,
        p_bg_2d: np.ndarray,
        lat_deg: np.ndarray,
        lon_deg: np.ndarray,
        p_pa: np.ndarray,
        var_name: np.ndarray,
        obs_val: np.ndarray,
        sigma: np.ndarray,
        weight: float,
        k_nn: int = 3,
        phys_bg: Optional[Mapping[str, Any]] = None,
        gross_wind_ms: float = 0.0,
        gross_temp_k: float = 0.0,
        report_id: Optional[np.ndarray] = None,
    ):
        self.family = family
        self.var_name = np.asarray(var_name)
        self.obs_val = np.asarray(obs_val, dtype=np.float64)
        self.sigma = np.asarray(sigma, dtype=np.float64)
        self.weight = float(weight)
        self.n_obs = int(self.obs_val.size)
        self.h_idx, self.h_w = build_horizontal_knn_weights(mesh_xyz, lat_deg, lon_deg, k=k_nn)
        if self.n_obs > 0:
            lnp_bg = np.log(np.maximum(np.asarray(p_bg_2d, dtype=np.float64), 1.0))  # (nz, nC)
            # Horizontally interpolated background log-pressure profile (n_obs, nz)
            prof = np.einsum("ok,zok->oz", self.h_w, lnp_bg[:, self.h_idx])
            lnp_obs = np.log(np.maximum(np.asarray(p_pa, dtype=np.float64), 1.0))
            self.k_lo, self.k_hi, self.w_lo, self.w_hi = build_vertical_interp_weights(
                prof, lnp_obs, descending=True
            )
        else:
            self.k_lo = self.k_hi = np.zeros(0, dtype=np.int64)
            self.w_lo = self.w_hi = np.zeros(0, dtype=np.float64)
        self.var_slices: Dict[str, np.ndarray] = {}
        for vn in ("u", "v", "T", "qv"):
            idx = np.nonzero(self.var_name == vn)[0]
            if idx.size > 0:
                self.var_slices[vn] = idx
        # Background gross check of the winds (computed once against the background, as the surface check is)
        self.qc_mask = np.ones(self.n_obs, dtype=np.float64)
        if (self.n_obs > 0 and gross_wind_ms > 0.0 and phys_bg is not None and "u" in phys_bg and "v" in phys_bg
                and ("u" in self.var_slices or "v" in self.var_slices)):
            hx_bg = np.zeros(self.n_obs, dtype=np.float64)
            for vn in ("u", "v"):
                if vn in self.var_slices:
                    idx = self.var_slices[vn]
                    hx_bg[idx] = interp_3d_fwd(
                        np.asarray(phys_bg[vn], dtype=np.float64), self.h_idx[idx], self.h_w[idx],
                        self.k_lo[idx], self.k_hi[idx], self.w_lo[idx], self.w_hi[idx],
                    )
            self.qc_mask = _upper_wind_gross_mask(
                self.var_name, np.asarray(lat_deg), np.asarray(lon_deg), np.asarray(p_pa), self.obs_val, hx_bg,
                float(gross_wind_ms),
            )
        if self.n_obs > 0 and gross_temp_k > 0.0 and phys_bg is not None and "T" in phys_bg and "T" in self.var_slices:
            idx = self.var_slices["T"]
            t_bg = interp_3d_fwd(
                np.asarray(phys_bg["T"], dtype=np.float64), self.h_idx[idx], self.h_w[idx],
                self.k_lo[idx], self.k_hi[idx], self.w_lo[idx], self.w_hi[idx],
            )
            self.qc_mask[idx[np.abs(self.obs_val[idx] - t_bg) > float(gross_temp_k)]] = 0.0
        if self.n_obs > 0 and report_id is not None:
            layer = np.where(self.w_hi > 0.5, self.k_hi, self.k_lo)
            self.sigma = self.sigma * np.sqrt(_share_in_layer(report_id, self.var_name, layer, self.qc_mask))

    def forward(self, phys: Mapping[str, Any]) -> Any:
        xp = _xp(phys["T"])
        dtype = phys["T"].dtype
        hx = xp.zeros((self.n_obs,), dtype=dtype)
        for vn, idx in self.var_slices.items():
            sub = interp_3d_fwd(
                phys[vn],
                self.h_idx[idx],
                self.h_w[idx],
                self.k_lo[idx],
                self.k_hi[idx],
                self.w_lo[idx],
                self.w_hi[idx],
            )
            hx[xp.asarray(idx)] = sub
        return hx

    def adjoint(self, y_bar: Any, shape_2d: Tuple[int, int]) -> Dict[str, Any]:
        xp = _xp(y_bar)
        out: Dict[str, Any] = {}
        for vn, idx in self.var_slices.items():
            idx_x = xp.asarray(idx)
            out[vn] = interp_3d_adj(
                y_bar[idx_x],
                shape_2d,
                self.h_idx[idx],
                self.h_w[idx],
                self.k_lo[idx],
                self.k_hi[idx],
                self.w_lo[idx],
                self.w_hi[idx],
                plans=_plans(self),
                key=vn,
            )
        return out


class _CompiledSurfaceOp:
    """Precomputed surface operator with hypsometric elevation adjustment, MOST/background
    surface-layer transfer factors (``f_10m``, ``t_sfc_offset``, ``qv_sfc_offset``),
    and background QC.
    """

    def __init__(
        self,
        mesh_xyz: np.ndarray,
        z_sfc_bg: np.ndarray,
        T0_bg: np.ndarray,
        qv0_bg: np.ndarray,
        psfc_bg: np.ndarray,
        obs: SurfaceObsSet,
        k_nn: int = 3,
        *,
        u0_bg: Optional[np.ndarray] = None,
        v0_bg: Optional[np.ndarray] = None,
        u10_bg: Optional[np.ndarray] = None,
        v10_bg: Optional[np.ndarray] = None,
        t2_bg: Optional[np.ndarray] = None,
        q2_bg: Optional[np.ndarray] = None,
        xland_bg: Optional[np.ndarray] = None,
        f_10m_cell: Optional[np.ndarray] = None,
        t_sfc_offset_cell: Optional[np.ndarray] = None,
        qv_sfc_offset_cell: Optional[np.ndarray] = None,
        z0_bg: Optional[np.ndarray] = None,
    ):
        self.family = "global_sfc"
        self.var_name = np.asarray(obs.var_name)
        self.obs_val = np.asarray(obs.obs_val, dtype=np.float64)
        self.sigma = np.asarray(obs.sigma, dtype=np.float64)
        self.weight = float(obs.weight)
        self.n_obs = int(self.obs_val.size)
        self.h_idx, self.h_w = build_horizontal_knn_weights(mesh_xyz, obs.lat_deg, obs.lon_deg, k=k_nn)

        z_mod = np.sum(np.asarray(z_sfc_bg, dtype=np.float64)[self.h_idx] * self.h_w, axis=1) if self.n_obs else np.zeros(0)
        dz = np.asarray(obs.elev_m, dtype=np.float64) - z_mod
        self.dz_elev = dz

        # Linearized hypsometric factor & static MOST transfer factors around background
        if self.n_obs > 0:
            t0_i = np.sum(np.asarray(T0_bg, dtype=np.float64)[self.h_idx] * self.h_w, axis=1)
            q0_i = np.maximum(np.sum(np.asarray(qv0_bg, dtype=np.float64)[self.h_idx] * self.h_w, axis=1), 0.0)
            tv_ref = np.maximum(t0_i * (1.0 + 0.608 * q0_i), 180.0)
            self.ps_factor = np.exp(-GRAVITY * dz / (R_D * tv_ref))
            if z0_bg is not None:
                # Each of the cells is brought to the station's height on its own, with the virtual temperature half way
                # between its ground and the station; the mean is taken after that. One step from the mean ground with
                # the lowest level's temperature stands 0.8 hPa too high at stations over 600 m off (15 km mesh).
                zs = np.asarray(z_sfc_bg, dtype=np.float64)
                dz_c = np.asarray(obs.elev_m, dtype=np.float64)[:, None] - zs[self.h_idx]
                tv_g = (np.asarray(T0_bg, dtype=np.float64) * (1.0 + 0.608 * np.maximum(np.asarray(qv0_bg, dtype=np.float64), 0.0))
                        + GAMMA_LAPSE * (np.asarray(z0_bg, dtype=np.float64) - zs))
                tv_c = np.maximum(tv_g[self.h_idx] - 0.5 * GAMMA_LAPSE * dz_c, 180.0)
                ps_w = np.asarray(psfc_bg, dtype=np.float64)[self.h_idx] * self.h_w
                self.ps_factor = np.sum(ps_w * np.exp(-GRAVITY * dz_c / (R_D * tv_c)), axis=1) / np.sum(ps_w, axis=1)

            # 10 m -> k=0 wind transfer factor f_10m (multiplicative, exact transpose)
            if obs.f_10m is not None:
                self.f_10m = np.clip(np.asarray(obs.f_10m, dtype=np.float64), 0.50, 1.00)
            elif f_10m_cell is not None:
                f_i = np.sum(np.asarray(f_10m_cell, dtype=np.float64)[self.h_idx] * self.h_w, axis=1)
                self.f_10m = np.clip(f_i, 0.50, 1.00)
            elif (u10_bg is not None and v10_bg is not None and u0_bg is not None and v0_bg is not None) or (xland_bg is not None):
                if xland_bg is not None:
                    xl_i = np.sum(np.asarray(xland_bg, dtype=np.float64)[self.h_idx] * self.h_w, axis=1)
                    f_fb = np.where(xl_i < 1.5, 0.78, 0.935)
                else:
                    f_fb = np.full(self.n_obs, 0.85, dtype=np.float64)
                if u10_bg is not None and v10_bg is not None and u0_bg is not None and v0_bg is not None:
                    u0_i = np.sum(np.asarray(u0_bg, dtype=np.float64)[self.h_idx] * self.h_w, axis=1)
                    v0_i = np.sum(np.asarray(v0_bg, dtype=np.float64)[self.h_idx] * self.h_w, axis=1)
                    u10_i = np.sum(np.asarray(u10_bg, dtype=np.float64)[self.h_idx] * self.h_w, axis=1)
                    v10_i = np.sum(np.asarray(v10_bg, dtype=np.float64)[self.h_idx] * self.h_w, axis=1)
                    spd0_sq = u0_i * u0_i + v0_i * v0_i
                    proj = (u10_i * u0_i + v10_i * v0_i) / np.maximum(spd0_sq, 1e-6)
                    alpha_w = np.clip((np.sqrt(spd0_sq) - 1.5) / 2.0, 0.0, 1.0)
                    self.f_10m = alpha_w * np.clip(proj, 0.65, 0.98) + (1.0 - alpha_w) * f_fb
                else:
                    self.f_10m = f_fb
            else:
                self.f_10m = np.ones(self.n_obs, dtype=np.float64)

            # 2 m -> k=0 temperature offset (t2_bg - T0_bg) clamped to [-4, +4] K
            if obs.t_sfc_offset is not None:
                self.t_sfc_offset = np.clip(np.asarray(obs.t_sfc_offset, dtype=np.float64), -4.0, 4.0)
            elif t_sfc_offset_cell is not None:
                ts_i = np.sum(np.asarray(t_sfc_offset_cell, dtype=np.float64)[self.h_idx] * self.h_w, axis=1)
                self.t_sfc_offset = np.clip(ts_i, -4.0, 4.0)
            elif t2_bg is not None:
                t2_i = np.sum(np.asarray(t2_bg, dtype=np.float64)[self.h_idx] * self.h_w, axis=1)
                self.t_sfc_offset = np.clip(t2_i - t0_i, -4.0, 4.0)
            else:
                self.t_sfc_offset = np.zeros(self.n_obs, dtype=np.float64)
            self.t_offset = self.t_sfc_offset - GAMMA_LAPSE * dz

            # 2 m -> k=0 moisture offset (q2_bg - qv0_bg) clamped to [-2e-3, +2e-3] kg/kg
            if obs.qv_sfc_offset is not None:
                self.qv_sfc_offset = np.clip(np.asarray(obs.qv_sfc_offset, dtype=np.float64), -2.0e-3, 2.0e-3)
            elif qv_sfc_offset_cell is not None:
                qs_i = np.sum(np.asarray(qv_sfc_offset_cell, dtype=np.float64)[self.h_idx] * self.h_w, axis=1)
                self.qv_sfc_offset = np.clip(qs_i, -2.0e-3, 2.0e-3)
            elif q2_bg is not None:
                q2_i = np.sum(np.asarray(q2_bg, dtype=np.float64)[self.h_idx] * self.h_w, axis=1)
                self.qv_sfc_offset = np.clip(q2_i - q0_i, -2.0e-3, 2.0e-3)
            else:
                self.qv_sfc_offset = np.zeros(self.n_obs, dtype=np.float64)
        else:
            self.ps_factor = np.zeros(0, dtype=np.float64)
            self.f_10m = np.zeros(0, dtype=np.float64)
            self.t_sfc_offset = np.zeros(0, dtype=np.float64)
            self.t_offset = np.zeros(0, dtype=np.float64)
            self.qv_sfc_offset = np.zeros(0, dtype=np.float64)

        self.var_slices: Dict[str, np.ndarray] = {}
        for vn in ("p_sfc", "T", "qv", "u", "v"):
            idx = np.nonzero(self.var_name == vn)[0]
            if idx.size > 0:
                self.var_slices[vn] = idx

        # Background gross-error QC mask (computed once against background trajectory)
        self.qc_mask = np.ones(self.n_obs, dtype=np.float64)
        if self.n_obs > 0 and obs.gross_check_sigma > 0:
            bg_hx = np.zeros(self.n_obs, dtype=np.float64)
            if "p_sfc" in self.var_slices:
                idx = self.var_slices["p_sfc"]
                bg_hx[idx] = np.sum(np.asarray(psfc_bg, dtype=np.float64)[self.h_idx[idx]] * self.h_w[idx], axis=1) * self.ps_factor[idx]
            if "T" in self.var_slices:
                idx = self.var_slices["T"]
                bg_hx[idx] = np.sum(np.asarray(T0_bg, dtype=np.float64)[self.h_idx[idx]] * self.h_w[idx], axis=1) + self.t_offset[idx]
            # Check p_sfc and T against gross threshold; keep u/v/qv open unless extreme
            for vn in ("p_sfc", "T"):
                if vn in self.var_slices:
                    idx = self.var_slices[vn]
                    bad = np.abs(bg_hx[idx] - self.obs_val[idx]) > float(obs.gross_check_sigma) * self.sigma[idx]
                    self.qc_mask[idx[bad]] = 0.0

    def forward(self, phys: Mapping[str, Any], *, linear: bool = False) -> Any:
        xp = _xp(phys["T"])
        dtype = phys["T"].dtype
        hx = xp.zeros((self.n_obs,), dtype=dtype)
        for vn, idx in self.var_slices.items():
            idx_x = xp.asarray(idx)
            if vn == "p_sfc":
                base = interp_2d_fwd(phys["p_sfc"], self.h_idx[idx], self.h_w[idx])
                hx[idx_x] = base * xp.asarray(self.ps_factor[idx], dtype=dtype)
            elif vn == "T":
                base = interp_2d_fwd(phys["T"][0], self.h_idx[idx], self.h_w[idx])
                hx[idx_x] = base if linear else (base + xp.asarray(self.t_offset[idx], dtype=dtype))
            elif vn == "qv":
                base = interp_2d_fwd(phys["qv"][0], self.h_idx[idx], self.h_w[idx])
                hx[idx_x] = base if linear else (base + xp.asarray(self.qv_sfc_offset[idx], dtype=dtype))
            elif vn in ("u", "v"):
                base = interp_2d_fwd(phys[vn][0], self.h_idx[idx], self.h_w[idx])
                hx[idx_x] = base * xp.asarray(self.f_10m[idx], dtype=dtype)
            else:
                hx[idx_x] = interp_2d_fwd(phys[vn][0], self.h_idx[idx], self.h_w[idx])
        return hx

    def adjoint(self, y_bar: Any, shape_2d: Tuple[int, int]) -> Dict[str, Any]:
        xp = _xp(y_bar)
        dtype = y_bar.dtype
        nz, nC = shape_2d
        out: Dict[str, Any] = {}
        for vn, idx in self.var_slices.items():
            idx_x = xp.asarray(idx)
            yb = y_bar[idx_x]
            if vn == "p_sfc":
                out["p_sfc"] = interp_2d_adj(yb * xp.asarray(self.ps_factor[idx], dtype=dtype), nC, self.h_idx[idx], self.h_w[idx], plans=_plans(self), key=vn)
            elif vn in ("u", "v"):
                g2d = xp.zeros((nz, nC), dtype=dtype)
                g2d[0] = interp_2d_adj(yb * xp.asarray(self.f_10m[idx], dtype=dtype), nC, self.h_idx[idx], self.h_w[idx], plans=_plans(self), key=vn)
                out[vn] = g2d
            else:
                g2d = xp.zeros((nz, nC), dtype=dtype)
                g2d[0] = interp_2d_adj(yb, nC, self.h_idx[idx], self.h_w[idx], plans=_plans(self), key=vn)
                out[vn] = g2d
        return out


class _CompiledGpsroOp:
    """Precomputed 3D GNSS-RO refractivity operator (interpolated in height z, pressure in its logarithm) with
    smooth upper-air dry mask (``0`` above ``9 km`` or ``T_bg <= 235 K``) so upper-air
    refractivity never injects spurious UTLS water vapor; there the vapour term is the background's.
    """

    def __init__(
        self,
        mesh_xyz: np.ndarray,
        z_mid_bg: np.ndarray,
        obs: GpsroObsSet,
        k_nn: int = 3,
        *,
        T_bg_2d: Optional[np.ndarray] = None,
        wet_z_lo_m: float = 7000.0,
        wet_z_hi_m: float = 9000.0,
        wet_T_lo_k: float = 235.0,
        wet_T_hi_k: float = 245.0,
        specific_humidity: bool = False,
        p_bg_2d: Optional[np.ndarray] = None,
        qv_bg_2d: Optional[np.ndarray] = None,
        gross_share: float = 0.0,
    ):
        self.family = "global_gpsro"
        self.mixing_ratio = not specific_humidity
        self.obs_val = np.asarray(obs.obs_N, dtype=np.float64)
        self.sigma = np.asarray(obs.sigma, dtype=np.float64)
        self.weight = float(obs.weight)
        self.n_obs = int(self.obs_val.size)
        self.h_idx, self.h_w = build_horizontal_knn_weights(mesh_xyz, obs.lat_deg, obs.lon_deg, k=k_nn)
        if self.n_obs > 0:
            z_bg = np.asarray(z_mid_bg, dtype=np.float64)  # (nz, nC)
            prof_z = np.einsum("ok,zok->oz", self.h_w, z_bg[:, self.h_idx])
            z_obs = geopotential_height(obs.z_m, obs.lat_deg)
            # a report above the model's top level or below its lowest has no model value: it is left out
            self.qc_mask = ((z_obs >= prof_z[:, 0]) & (z_obs <= prof_z[:, -1])).astype(np.float64)
            self.k_lo, self.k_hi, self.w_lo, self.w_hi = build_vertical_interp_weights(
                prof_z, z_obs, descending=False
            )
            # Smooth upper-air dry mask: 1 below 7 km, linear ramp 7-9 km, 0 above 9 km
            dz_ramp = max(float(wet_z_hi_m) - float(wet_z_lo_m), 1.0)
            w_z = np.clip((float(wet_z_hi_m) - z_obs) / dz_ramp, 0.0, 1.0)
            if T_bg_2d is not None:
                T_bg_i = interp_3d_fwd(
                    np.asarray(T_bg_2d, dtype=np.float64),
                    self.h_idx, self.h_w, self.k_lo, self.k_hi, self.w_lo, self.w_hi,
                )
                dT_ramp = max(float(wet_T_hi_k) - float(wet_T_lo_k), 1e-3)
                w_T = np.clip((T_bg_i - float(wet_T_lo_k)) / dT_ramp, 0.0, 1.0)
                self.wet_weight = np.minimum(w_z, w_T)
            else:
                self.wet_weight = w_z
        else:
            self.k_lo = self.k_hi = np.zeros(0, dtype=np.int64)
            self.w_lo = self.w_hi = np.zeros(0, dtype=np.float64)
            self.wet_weight = np.zeros(0, dtype=np.float64)
            self.qc_mask = np.zeros(0, dtype=np.float64)
        # Where the mask takes the vapour term away the report still holds it (1.5 % of N at 9 km in the tropics): the
        # background's own share stands in, a constant.
        self.wet_fixed = np.zeros(self.n_obs, dtype=np.float64)
        if self.n_obs > 0 and T_bg_2d is not None and p_bg_2d is not None and qv_bg_2d is not None:
            bg = self._interp_ptq({k: np.asarray(v, dtype=np.float64) for k, v in (("p", p_bg_2d), ("T", T_bg_2d), ("qv", qv_bg_2d))})
            whole = gpsro_refractivity_fwd(*bg, mixing_ratio=self.mixing_ratio)[0]
            self.wet_fixed = whole - gpsro_refractivity_fwd(*bg, wet_weight=self.wet_weight, mixing_ratio=self.mixing_ratio)[0]
            if gross_share > 0.0:
                self.qc_mask[np.abs(self.obs_val / whole - 1.0) > float(gross_share)] = 0.0

    def _interp_ptq(self, phys: Mapping[str, Any]):
        xp = _xp(phys["p"])
        lnp = xp.log(xp.maximum(phys["p"], xp.asarray(1.0, dtype=phys["p"].dtype)))
        p_i = xp.exp(interp_3d_fwd(lnp, self.h_idx, self.h_w, self.k_lo, self.k_hi, self.w_lo, self.w_hi))
        T_i = interp_3d_fwd(phys["T"], self.h_idx, self.h_w, self.k_lo, self.k_hi, self.w_lo, self.w_hi)
        q_i = interp_3d_fwd(phys["qv"], self.h_idx, self.h_w, self.k_lo, self.k_hi, self.w_lo, self.w_hi)
        return p_i, T_i, q_i

    def forward_with_partials(self, phys: Mapping[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        p_i, T_i, q_i = self._interp_ptq(phys)
        n_val, partials = gpsro_refractivity_fwd(p_i, T_i, q_i, wet_weight=self.wet_weight, mixing_ratio=self.mixing_ratio)
        # the slope to the logarithm of pressure, and the pressures it was taken at
        partials["dN_dlnp"], partials["p"] = partials["dN_dp"] * p_i, phys["p"]
        return n_val + _xp(n_val).asarray(self.wet_fixed, dtype=n_val.dtype), partials

    def tangent(self, dphys: Mapping[str, Any], partials: Mapping[str, Any]) -> Any:
        dlnp = dphys["p"] / partials["p"]
        dp_i = interp_3d_fwd(dlnp, self.h_idx, self.h_w, self.k_lo, self.k_hi, self.w_lo, self.w_hi)
        dT_i = interp_3d_fwd(dphys["T"], self.h_idx, self.h_w, self.k_lo, self.k_hi, self.w_lo, self.w_hi)
        dq_i = interp_3d_fwd(dphys["qv"], self.h_idx, self.h_w, self.k_lo, self.k_hi, self.w_lo, self.w_hi)
        return partials["dN_dlnp"] * dp_i + partials["dN_dT"] * dT_i + partials["dN_dqv"] * dq_i

    def adjoint(self, n_bar: Any, partials: Mapping[str, Any], shape_2d: Tuple[int, int]) -> Dict[str, Any]:
        pl = _plans(self)   # one order for the three fields: they share the stencil
        return {
            "p": interp_3d_adj(n_bar * partials["dN_dlnp"], shape_2d, self.h_idx, self.h_w, self.k_lo, self.k_hi, self.w_lo, self.w_hi, plans=pl, key="ro") / partials["p"],
            "T": interp_3d_adj(n_bar * partials["dN_dT"], shape_2d, self.h_idx, self.h_w, self.k_lo, self.k_hi, self.w_lo, self.w_hi, plans=pl, key="ro"),
            "qv": interp_3d_adj(n_bar * partials["dN_dqv"], shape_2d, self.h_idx, self.h_w, self.k_lo, self.k_hi, self.w_lo, self.w_hi, plans=pl, key="ro"),
        }


class GlobalObsOperator:
    """Unified differentiable observation operator for all 5 global families + Huber VarQC."""

    def __init__(
        self,
        mesh_xyz: np.ndarray,
        phys_bg: Mapping[str, np.ndarray],
        slot: GlobalObsSlot,
        *,
        huber_delta: float = 3.0,
        k_nn: int = 3,
        gross_wind_ms: float = UPPER_WIND_GROSS_MS,
        specific_humidity: bool = False,
        gross_temp_k: float = UPPER_TEMP_GROSS_K,
        gross_ro_share: float = GPSRO_GROSS_SHARE,
    ):
        """``specific_humidity``: the model's ``qv`` is per kg of moist air; MPAS carries it per kg of dry air."""
        self.step = int(slot.step)
        self.huber_delta = float(huber_delta)
        self.ops: Dict[str, Any] = {}

        p_bg = np.asarray(phys_bg["p"], dtype=np.float64)
        T_bg = np.asarray(phys_bg["T"], dtype=np.float64)
        qv_bg = np.asarray(phys_bg["qv"], dtype=np.float64)
        ps_bg = np.asarray(phys_bg["p_sfc"], dtype=np.float64)
        z_mid = np.asarray(phys_bg["z_mid"], dtype=np.float64)
        z_sfc = np.asarray(phys_bg["z_sfc"], dtype=np.float64)

        if slot.raob is not None and slot.raob.obs_val.size > 0:
            self.ops["global_raob"] = _CompiledUpperOp(
                "global_raob", mesh_xyz, p_bg, slot.raob.lat_deg, slot.raob.lon_deg,
                slot.raob.p_pa, slot.raob.var_name, slot.raob.obs_val, slot.raob.sigma, slot.raob.weight, k_nn=k_nn,
                phys_bg=phys_bg, gross_wind_ms=gross_wind_ms, gross_temp_k=gross_temp_k,
                report_id=getattr(slot.raob, "report_id", None),
            )
        if slot.aircraft is not None and slot.aircraft.obs_val.size > 0:
            self.ops["global_aircraft"] = _CompiledUpperOp(
                "global_aircraft", mesh_xyz, p_bg, slot.aircraft.lat_deg, slot.aircraft.lon_deg,
                slot.aircraft.p_pa, slot.aircraft.var_name, slot.aircraft.obs_val, slot.aircraft.sigma, slot.aircraft.weight, k_nn=k_nn,
                phys_bg=phys_bg, gross_wind_ms=gross_wind_ms, gross_temp_k=gross_temp_k,
            )
        if slot.sfc is not None and slot.sfc.obs_val.size > 0:
            u0_bg = np.asarray(phys_bg["u"][0], dtype=np.float64) if "u" in phys_bg else None
            v0_bg = np.asarray(phys_bg["v"][0], dtype=np.float64) if "v" in phys_bg else None
            self.ops["global_sfc"] = _CompiledSurfaceOp(
                mesh_xyz, z_sfc, T_bg[0], qv_bg[0], ps_bg, slot.sfc, k_nn=k_nn,
                u0_bg=u0_bg,
                v0_bg=v0_bg,
                u10_bg=phys_bg.get("u10_bg"),
                v10_bg=phys_bg.get("v10_bg"),
                t2_bg=phys_bg.get("t2_bg"),
                q2_bg=phys_bg.get("q2_bg"),
                xland_bg=phys_bg.get("xland_bg"),
                f_10m_cell=phys_bg.get("f_10m_cell"),
                t_sfc_offset_cell=phys_bg.get("t_sfc_offset_cell"),
                qv_sfc_offset_cell=phys_bg.get("qv_sfc_offset_cell"),
                z0_bg=z_mid[0],
            )
        if slot.satwnd is not None and slot.satwnd.obs_val.size > 0:
            self.ops["global_satwnd"] = _CompiledUpperOp(
                "global_satwnd", mesh_xyz, p_bg, slot.satwnd.lat_deg, slot.satwnd.lon_deg,
                slot.satwnd.p_pa, slot.satwnd.var_name, slot.satwnd.obs_val, slot.satwnd.sigma, slot.satwnd.weight, k_nn=k_nn,
                phys_bg=phys_bg, gross_wind_ms=gross_wind_ms,
            )
        if slot.gpsro is not None and slot.gpsro.obs_N.size > 0:
            self.ops["global_gpsro"] = _CompiledGpsroOp(
                mesh_xyz, z_mid, slot.gpsro, k_nn=k_nn, T_bg_2d=T_bg, specific_humidity=specific_humidity,
                p_bg_2d=p_bg, qv_bg_2d=qv_bg, gross_share=gross_ro_share,
            )

    def eval_cost_and_cotangent(
        self,
        phys: Mapping[str, Any],
    ) -> Tuple[float, Dict[str, Dict[str, float]], Dict[str, Any]]:
        """Evaluate Huber VarQC observation cost ``Jo`` and exact physical cotangents."""
        xp = _xp(phys["T"])
        dtype = phys["T"].dtype
        shape_2d = tuple(int(s) for s in phys["T"].shape)
        nz, nC = shape_2d

        cot: Dict[str, Any] = {
            "u": xp.zeros((nz, nC), dtype=dtype),
            "v": xp.zeros((nz, nC), dtype=dtype),
            "T": xp.zeros((nz, nC), dtype=dtype),
            "qv": xp.zeros((nz, nC), dtype=dtype),
            "p": xp.zeros((nz, nC), dtype=dtype),
            "p_sfc": xp.zeros((nC,), dtype=dtype),
        }
        metrics: Dict[str, Dict[str, float]] = {}
        jo_total = 0.0

        for fname, op in self.ops.items():
            if fname == "global_gpsro":
                hx, partials = op.forward_with_partials(phys)
                y_obs = xp.asarray(op.obs_val, dtype=dtype)
                sig = xp.asarray(op.sigma, dtype=dtype)
                innov = hx - y_obs
                mask = xp.asarray(op.qc_mask, dtype=dtype)
                c, d_hx = huber_varqc(innov, sig, delta=self.huber_delta, weight=op.weight, valid_mask=mask)
                adj_parts = op.adjoint(d_hx, partials, shape_2d)
            elif fname == "global_sfc":
                hx = op.forward(phys, linear=False)
                y_obs = xp.asarray(op.obs_val, dtype=dtype)
                sig = xp.asarray(op.sigma, dtype=dtype)
                mask = xp.asarray(op.qc_mask, dtype=dtype)
                innov = hx - y_obs
                c, d_hx = huber_varqc(innov, sig, delta=self.huber_delta, weight=op.weight, valid_mask=mask)
                adj_parts = op.adjoint(d_hx, shape_2d)
            else:
                hx = op.forward(phys)
                y_obs = xp.asarray(op.obs_val, dtype=dtype)
                sig = xp.asarray(op.sigma, dtype=dtype)
                mask = xp.asarray(op.qc_mask, dtype=dtype)
                innov = hx - y_obs
                c, d_hx = huber_varqc(innov, sig, delta=self.huber_delta, weight=op.weight, valid_mask=mask)
                adj_parts = op.adjoint(d_hx, shape_2d)

            jo_total += c
            for vn, grad_arr in adj_parts.items():
                cot[vn] = cot[vn] + grad_arr

            n_acc = float(xp.sum(mask))
            rmse = float(xp.sqrt(xp.sum(((innov * mask) ** 2)) / max(n_acc, 1.0)))
            norm_rmse = float(xp.sqrt(xp.sum((((innov / sig) * mask) ** 2)) / max(n_acc, 1.0)))
            metrics[fname] = {
                "jo": float(c),
                "n_obs": int(op.n_obs),
                "n_accepted": int(round(n_acc)),
                "rmse": rmse,
                "norm_rmse": norm_rmse,
            }

        return jo_total, metrics, cot
