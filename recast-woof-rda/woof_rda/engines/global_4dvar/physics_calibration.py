"""WOOF-RDA global_4dvar Physics Calibration Helpers (UTLS Moisture Taper, MOST Surface Transfer,
Calibrated Multi-Scale B Sigmas, Supersaturation Guard, and Exact Hydrostatic dp).

All array operators are NumPy/CuPy backend-agnostic and provide exact algebraic
transpose adjoints (``<L dx, y> == <dx, L^T y>`` to machine precision) and exact
``0.000e+00`` zero-shock identities at ``dx == 0``.

Quick 30-second integration into ``native_15km_8gpu_4dvar.py``:
  1. In ``DistributedMultiScaleGlobalControlTransform.__init__``:
     - Compute allreduced ``qv_ref`` alongside ``p_ref`` and store
       ``self.qv_taper_d = cp.asarray(build_qv_vertical_taper(p_ref, qv_ref), dtype=cp.float32)``.
     - Use ``calibrated_multiscale_b_sigmas()`` for ``cfg_syn`` / ``cfg_meso``
       (``syn: sigma_psi=4.5e6, sigma_chi=1.0e6``; ``meso: sigma_psi=1.4e6, sigma_chi=4.5e5``).
     - Instantiate ``self.hyd_op = HydrostaticPressureOperator(p_bg, p_sfc_bg, T_bg, qv0, geom_gpu.z_mid[:, :nC_own], geom_gpu.dz0[:nC_own])``.
     - In ``forward_phys_own``: ``out["qv"] = out["qv"] * self.qv_taper_d[:, None]``;
       in ``adjoint``: ``dx_bar["qv"] = dqv_b * self.qv_taper_d[:, None]``.
     - In ``forward``: replace ``dp = self.p_ratio * dPs[None, :]`` with
       ``dp = self.hyd_op.forward(dPs, dT, dqv)``;
       in ``adjoint``: replace ``dPs_b = cp.sum(dp_b * self.p_ratio, axis=0)`` with
       ``dPs_b, dT_hyd_b, dqv_hyd_b = self.hyd_op.adjoint(dp_b)`` and accumulate
       ``dT_b += dT_hyd_b``, ``dqv_b += dqv_hyd_b``.
  2. In ``_worker_main`` (Step 3/4, obs operator build):
     - Call ``sfc_bg = load_surface_transfer_fields_from_init(init_nc, layout.cell_l2g)`` once
       and call ``attach_surface_bg_to_phys(bg_phys_slots_cpu[s], sfc_bg)`` before building
       each ``GlobalObsOperator`` (auto-wires ``f_10m``, ``t_sfc_offset``, ``qv_sfc_offset``).
  3. In ``assemble_and_write_zero_shock_analysis``:
     - Use ``nonlinear_pressure_zero_shock(...)`` for ``p_n`` (pass ``(nz, nC)`` views)
       and ``cap_upper_supersaturation(qv_n, qb, T_n, p_n)``.
     - Apply ``f_10m_cell`` to ``u10, v10`` increments (``u10 += f_10m * du_c[0]``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np

from .gfs17_window_adapter import GRAVITY, R_D, R_V, RV_OVER_RD

EPS_MOIST: float = R_D / R_V


def _xp(arr: Any):
    if type(arr).__module__.startswith("cupy"):
        import cupy as cp
        return cp
    return np


# ---------------------------------------------------------------------------
# 1. UTLS Moisture Background-Error Taper (eliminates stratospheric cirrus)
# ---------------------------------------------------------------------------

def build_qv_vertical_taper(
    p_ref_pa: np.ndarray,
    qv_ref: Optional[np.ndarray] = None,
    *,
    p_zero_pa: float = 25000.0,
    p_full_pa: float = 40000.0,
    qv_scale: float = 0.008,
) -> np.ndarray:
    """Build smooth vertical background-error taper for specific humidity ``qv``.

    Combines:
      - Background moisture scaling ``clip(qv_ref / qv_scale, 0, 1)`` (when ``qv_ref``
        is supplied) so dry upper-tropospheric layers never receive surface-scale
        ``sigma_qv ~ 1.4 g/kg`` increments.
      - Hard UTLS pressure cutoff: ``0.0`` for ``p_ref <= p_zero_pa`` (default 250 hPa),
        smooth linear ramp ``0 -> 1`` over ``[250 hPa, 400 hPa]``, and ``1.0`` below
        ``400 hPa``.

    Returns float64 array of shape ``(nz,)`` in ``[0.0, 1.0]``.
    """
    p = np.asarray(p_ref_pa, dtype=np.float64)
    dp = max(float(p_full_pa) - float(p_zero_pa), 1.0)
    p_ramp = np.clip((p - float(p_zero_pa)) / dp, 0.0, 1.0)
    if qv_ref is not None:
        q = np.maximum(np.asarray(qv_ref, dtype=np.float64), 0.0)
        q_ramp = np.clip(q / max(float(qv_scale), 1e-9), 0.0, 1.0)
        taper = p_ramp * q_ramp
    else:
        taper = p_ramp
    return np.ascontiguousarray(taper, dtype=np.float64)


def upper_temperature_taper(p_ref_pa: np.ndarray, upper_T_taper_scale: float) -> np.ndarray:
    """Smooth symmetric upper-troposphere temperature background-error taper (float32, shape ``(nz,)``): 1.0 for
    p >= 400 hPa, tapering to ``t_scale`` at 220-120 hPa and ``0.85 * t_scale`` above 120 hPa (prevents 300-200 hPa
    overheating). ``t_scale`` is ``upper_T_taper_scale`` clipped to [0.2, 1]; 1.0 turns the taper off. The global
    driver's control transform and the torch-model 4D-Var read it from here."""
    p_ref_pa = np.asarray(p_ref_pa, dtype=np.float64)
    nz = int(p_ref_pa.size)
    t_scale = float(np.clip(upper_T_taper_scale, 0.2, 1.0))
    p_hpa = np.maximum(p_ref_pa * 0.01, 1.0)
    t_taper = np.ones((nz,), dtype=np.float32)
    if t_scale < 0.999:
        for k in range(nz):
            ph = float(p_hpa[k])
            if ph < 400.0:
                if ph >= 220.0:
                    frac = (400.0 - ph) / (400.0 - 220.0)
                    t_taper[k] = np.float32(1.0 - frac * (1.0 - t_scale))
                elif ph >= 120.0:
                    frac = (220.0 - ph) / (220.0 - 120.0)
                    t_taper[k] = np.float32(t_scale * (1.0 - 0.15 * frac))
                else:
                    t_taper[k] = np.float32(0.85 * t_scale)
    return t_taper


# ---------------------------------------------------------------------------
# 2. Calibrated 2-Scale Spherical B Sigmas (fixes 4-5x wind starvation)
# ---------------------------------------------------------------------------

def calibrated_multiscale_b_sigmas() -> Dict[str, Dict[str, float]]:
    """Return calibrated synoptic + mesoscale ``StaticBConfig`` error stds.

    Compensates for ``W = D^{-1/2} K D^{-1/2}`` variance shrinkage (``row_L2 ~ 0.25``
    synoptic, ``0.59`` mesoscale) so combined prior wind std reaches ``~1.2-1.5 m/s``
    (up from ``0.46 m/s``) while PBL ``D_thermo`` taper prevents ``T_b[k=0]`` blow-up.
    """
    return {
        "syn": {
            "sigma_psi": 4.5e6,
            "sigma_chi": 1.0e6,
            "sigma_T_u": 1.3,
            "sigma_qv_u": 1.4e-3,
            "sigma_Ps_u": 180.0,
        },
        "meso": {
            "sigma_psi": 1.4e6,
            "sigma_chi": 4.5e5,
            "sigma_T_u": 0.95,
            "sigma_qv_u": 1.1e-3,
            "sigma_Ps_u": 110.0,
        },
    }


# ---------------------------------------------------------------------------
# 3. MOST / Background Surface-Layer Transfer Fields (u10/v10/t2m/q2 -> k=0)
# ---------------------------------------------------------------------------

def compute_surface_transfer_fields(
    *,
    u0_bg: Optional[np.ndarray] = None,
    v0_bg: Optional[np.ndarray] = None,
    T0_bg: Optional[np.ndarray] = None,
    qv0_bg: Optional[np.ndarray] = None,
    u10_bg: Optional[np.ndarray] = None,
    v10_bg: Optional[np.ndarray] = None,
    t2_bg: Optional[np.ndarray] = None,
    q2_bg: Optional[np.ndarray] = None,
    xland_bg: Optional[np.ndarray] = None,
    f_land: float = 0.78,
    f_ocean: float = 0.935,
    t_clamp: float = 4.0,
    qv_clamp: float = 2.0e-3,
) -> Dict[str, np.ndarray]:
    """Compute per-cell static MOST surface-layer transfer factors/offsets from background.

    - ``f_10m_cell``: vector-projection ratio ``(u10*u0 + v10*v0)/(u0^2+v0^2)`` clamped to
      ``[0.65, 0.98]`` for strong winds (``|W_k0| >= 3.5 m/s``), smoothly blended to
      empirical fallback (``0.78`` land / ``0.935`` ocean) under light winds.
    - ``t_sfc_offset_cell``: ``clip(t2_bg - T0_bg, -t_clamp, +t_clamp)`` [K].
    - ``qv_sfc_offset_cell``: ``clip(q2_bg - qv0_bg, -qv_clamp, +qv_clamp)`` [kg/kg].
    """
    out: Dict[str, np.ndarray] = {}
    ref = next(
        (a for a in (xland_bg, u10_bg, t2_bg, q2_bg, u0_bg, T0_bg) if a is not None),
        None,
    )
    if ref is None:
        return out
    nC = int(np.asarray(ref).size)

    if xland_bg is not None:
        xl = np.asarray(xland_bg, dtype=np.float64)
        out["xland_bg"] = xl
        f_fb = np.where(xl < 1.5, float(f_land), float(f_ocean))
    else:
        f_fb = np.full(nC, 0.5 * (float(f_land) + float(f_ocean)), dtype=np.float64)

    if u10_bg is not None and v10_bg is not None:
        u10 = np.asarray(u10_bg, dtype=np.float64)
        v10 = np.asarray(v10_bg, dtype=np.float64)
        out["u10_bg"] = u10
        out["v10_bg"] = v10
        if u0_bg is not None and v0_bg is not None:
            u0 = np.asarray(u0_bg, dtype=np.float64)
            v0 = np.asarray(v0_bg, dtype=np.float64)
            spd0_sq = u0 * u0 + v0 * v0
            proj = (u10 * u0 + v10 * v0) / np.maximum(spd0_sq, 1e-6)
            alpha_w = np.clip((np.sqrt(spd0_sq) - 1.5) / 2.0, 0.0, 1.0)
            out["f_10m_cell"] = alpha_w * np.clip(proj, 0.65, 0.98) + (1.0 - alpha_w) * f_fb
        else:
            out["f_10m_cell"] = f_fb
    else:
        out["f_10m_cell"] = f_fb

    if t2_bg is not None:
        t2 = np.asarray(t2_bg, dtype=np.float64)
        out["t2_bg"] = t2
        if T0_bg is not None:
            out["t_sfc_offset_cell"] = np.clip(t2 - np.asarray(T0_bg, dtype=np.float64), -float(t_clamp), float(t_clamp))
    if q2_bg is not None:
        q2 = np.asarray(q2_bg, dtype=np.float64)
        out["q2_bg"] = q2
        if qv0_bg is not None:
            out["qv_sfc_offset_cell"] = np.clip(q2 - np.asarray(qv0_bg, dtype=np.float64), -float(qv_clamp), float(qv_clamp))
    return out


def load_surface_transfer_fields_from_init(
    init_nc: Union[str, Path],
    cell_indices: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Read background surface diagnostic fields (``u10, v10, t2m/t2, q2, xland``) from ``init.nc``.

    Returns dict of 1D float64 arrays indexed by ``cell_indices`` (or full global mesh if None),
    ready to pass into :func:`attach_surface_bg_to_phys` before constructing ``GlobalObsOperator``.
    """
    import netCDF4 as nc

    out: Dict[str, np.ndarray] = {}
    idx = None if cell_indices is None else np.asarray(cell_indices, dtype=np.int64)
    with nc.Dataset(str(init_nc), "r") as ds:
        vs = ds.variables
        for out_k, cand_names in (
            ("u10_bg", ("u10",)),
            ("v10_bg", ("v10",)),
            ("t2_bg", ("t2m", "t2")),
            ("q2_bg", ("q2",)),
            ("xland_bg", ("xland",)),
        ):
            for cn in cand_names:
                if cn in vs:
                    v = vs[cn]
                    arr = np.asarray(v[0] if v.ndim == 2 else v[:], dtype=np.float64)
                    out[out_k] = arr[idx] if idx is not None else arr
                    break
    return out


def attach_surface_bg_to_phys(
    phys_bg: Dict[str, np.ndarray],
    sfc_bg: Mapping[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Attach background surface fields and precomputed MOST transfer arrays onto ``phys_bg``."""
    u0 = phys_bg["u"][0] if "u" in phys_bg else None
    v0 = phys_bg["v"][0] if "v" in phys_bg else None
    T0 = phys_bg["T"][0] if "T" in phys_bg else None
    q0 = phys_bg["qv"][0] if "qv" in phys_bg else None
    calc = compute_surface_transfer_fields(
        u0_bg=u0,
        v0_bg=v0,
        T0_bg=T0,
        qv0_bg=q0,
        u10_bg=sfc_bg.get("u10_bg"),
        v10_bg=sfc_bg.get("v10_bg"),
        t2_bg=sfc_bg.get("t2_bg"),
        q2_bg=sfc_bg.get("q2_bg"),
        xland_bg=sfc_bg.get("xland_bg"),
    )
    phys_bg.update(calc)
    return phys_bg


# ---------------------------------------------------------------------------
# 4. Upper-Troposphere Ice Supersaturation Guard (exact zero-shock at dx == 0)
# ---------------------------------------------------------------------------

def qsat_ice_murphy_koop(T_k: Any, p_pa: Any) -> Any:
    """Murphy & Koop (2005) saturation water vapor mixing ratio over ice [kg/kg]."""
    xp = _xp(T_k)
    dtype = T_k.dtype
    T = xp.maximum(T_k, xp.asarray(110.0, dtype=dtype))
    es = xp.exp(
        xp.asarray(9.550426, dtype=dtype)
        - xp.asarray(5723.265, dtype=dtype) / T
        + xp.asarray(3.53068, dtype=dtype) * xp.log(T)
        - xp.asarray(0.00728332, dtype=dtype) * T
    )
    eps = xp.asarray(EPS_MOIST, dtype=dtype)
    return eps * es / xp.maximum(p_pa - es, xp.asarray(1.0, dtype=dtype))


def cap_upper_supersaturation(
    qv_new: Any,
    qv_bg: Any,
    T_new: Any,
    p_new: Any,
    *,
    max_rhi: float = 1.02,
    T_thresh_k: float = 250.0,
) -> Any:
    """Cap analyzed moisture at ``max(qv_bg, max_rhi * qsat_ice(T_new, p_new))`` where ``T_new < T_thresh_k``.

    Preserves exact ``0.000e+00`` zero-shock: whenever ``qv_new == qv_bg``, returns ``qv_bg``
    unchanged even if the background itself had ``RHi > max_rhi``.
    """
    xp = _xp(qv_new)
    dtype = qv_new.dtype
    q_cap = xp.maximum(qv_bg, xp.asarray(float(max_rhi), dtype=dtype) * qsat_ice_murphy_koop(T_new, p_new))
    cold = T_new < xp.asarray(float(T_thresh_k), dtype=dtype)
    return xp.where(cold, xp.minimum(qv_new, q_cap), qv_new)


# ---------------------------------------------------------------------------
# 5. Exact Hydrostatic Pressure Operator (Linear Fwd + Exact Adjoint + Zero-Shock Nonlinear)
# ---------------------------------------------------------------------------

class HydrostaticPressureOperator:
    """Exact linearized MPAS moist hydrostatic pressure operator and transpose adjoint.

    MPAS EOS + moist hydrostatic equation:
      ``p = rho_d * R_d * T * (1 + RV_OVER_RD * qv)``
      ``dp/dz = -g * rho_d * (1 + qv)``
      ``=> d(ln p)/dz = -(g / R_d) * (1 + qv) / (T * (1 + RV_OVER_RD * qv)) = -g / (R_d * T_eff)``

    Linearizing around background ``(p_bg, p_sfc_bg, T_bg, qv_bg)`` on ``(nz, nC)``:
      ``d(ln p)[k] = dPs / p_sfc_bg + integral_{z_sfc}^{z_mid[k]} (cT * dT + cq * dqv) dz``
      ``dp[k] = p_bg[k] * d(ln p)[k]``

    Using trapezoidal integration from ``z_sfc`` through ``z_mid[0..nz-1]``, both ``forward``
    and ``adjoint`` are 100% vectorized, GPU/CPU-agnostic, and algebraically exact transposes.
    """

    def __init__(
        self,
        p_bg: Any,
        p_sfc_bg: Any,
        T_bg: Any,
        qv_bg: Any,
        z_mid: Any,
        dz0: Any,
    ) -> None:
        xp = _xp(p_bg)
        dtype = p_bg.dtype
        self.dtype = dtype
        self.nz, self.nC = int(p_bg.shape[0]), int(p_bg.shape[1])

        qv_pos = xp.maximum(qv_bg, xp.asarray(0.0, dtype=dtype))
        T_safe = xp.maximum(T_bg, xp.asarray(120.0, dtype=dtype))
        ps_safe = xp.maximum(p_sfc_bg, xp.asarray(100.0, dtype=dtype))

        one = xp.asarray(1.0, dtype=dtype)
        rvord = xp.asarray(RV_OVER_RD, dtype=dtype)
        g_over_rd = xp.asarray(GRAVITY / R_D, dtype=dtype)
        coeff = one + rvord * qv_pos

        # Exact analytical derivatives of -g / (R_d * T_eff) wrt T and qv
        self.p_bg = p_bg
        self.inv_psfc = one / ps_safe
        self.cT = g_over_rd * (one + qv_pos) / (T_safe * T_safe * coeff)
        self.cq = g_over_rd * (rvord - one) / (T_safe * coeff * coeff)

        # Layer thicknesses: half-layer [z_sfc -> z_mid[0]] and midpoint layers [z_mid[k-1] -> z_mid[k]]
        self.dz_half0 = xp.asarray(0.5, dtype=dtype) * dz0
        if self.nz > 1:
            self.dz_mid = z_mid[1:] - z_mid[:-1]  # (nz-1, nC)
        else:
            self.dz_mid = xp.zeros((0, self.nC), dtype=dtype)

    def forward(self, dPs: Any, dT: Any, dqv: Any) -> Any:
        """Compute hydrostatically balanced pressure increment ``dp`` of shape ``(nz, nC)``."""
        xp = _xp(dT)
        dtype = self.dtype
        s = self.cT * dT + self.cq * dqv  # (nz, nC)

        inc = xp.empty((self.nz, self.nC), dtype=dtype)
        inc[0] = self.dz_half0 * s[0]
        if self.nz > 1:
            inc[1:] = xp.asarray(0.5, dtype=dtype) * self.dz_mid * (s[:-1] + s[1:])

        dlnp = (dPs * self.inv_psfc)[None, :] + xp.cumsum(inc, axis=0)
        return self.p_bg * dlnp

    def adjoint(self, dp_bar: Any) -> Tuple[Any, Any, Any]:
        """Exact algebraic transpose adjoint of :meth:`forward` -> ``(dPs_bar, dT_bar, dqv_bar)``."""
        xp = _xp(dp_bar)
        dtype = self.dtype
        half = xp.asarray(0.5, dtype=dtype)

        dlnp_bar = dp_bar * self.p_bg
        dPs_bar = xp.sum(dlnp_bar, axis=0) * self.inv_psfc

        # Reverse cumulative sum: acc[k] = sum_{m >= k} dlnp_bar[m]
        acc = xp.cumsum(dlnp_bar[::-1], axis=0)[::-1]

        s_bar = xp.zeros((self.nz, self.nC), dtype=dtype)
        s_bar[0] = self.dz_half0 * acc[0]
        if self.nz > 1:
            w_acc = half * self.dz_mid * acc[1:]  # (nz-1, nC)
            s_bar[:-1] = s_bar[:-1] + w_acc
            s_bar[1:] = s_bar[1:] + w_acc

        dT_bar = s_bar * self.cT
        dqv_bar = s_bar * self.cq
        return dPs_bar, dT_bar, dqv_bar


def nonlinear_pressure_zero_shock(
    p_bg: Any,
    p_sfc_bg: Any,
    T_bg: Any,
    qv_bg: Any,
    z_mid: Any,
    dz0: Any,
    dPs: Any,
    dT: Any,
    dqv: Any,
    *,
    p_min_pa: float = 10.0,
) -> Any:
    """Exact nonlinear delta-form hydrostatic pressure update on ``(nz, nC)`` arrays.

    Computes:
      ``delta_lnp[k] = ln((p_sfc_bg + dPs) / p_sfc_bg) - integral_{z_sfc}^{z_mid[k]} (g/R_d) * (1/T_eff_new - 1/T_eff_bg) dz``
      ``p_new = max(p_bg * exp(delta_lnp), p_min_pa)``

    Guarantees:
      1. Exact ``0.000e+00`` zero-shock when ``dPs == 0, dT == 0, dqv == 0``.
      2. Exact nonlinear hydrostatic balance ``d(p_new - p_bg)/dz + g * (rho_m_new - rho_m_bg) ≈ 0``.
      3. First-order tangent matches :meth:`HydrostaticPressureOperator.forward` identically.
    """
    xp = _xp(p_bg)
    dtype = p_bg.dtype
    nz, nC = int(p_bg.shape[0]), int(p_bg.shape[1])

    one = xp.asarray(1.0, dtype=dtype)
    half = xp.asarray(0.5, dtype=dtype)
    rvord = xp.asarray(RV_OVER_RD, dtype=dtype)
    g_over_rd = xp.asarray(GRAVITY / R_D, dtype=dtype)
    t_floor = xp.asarray(120.0, dtype=dtype)
    ps_floor = xp.asarray(100.0, dtype=dtype)

    ps_bg_s = xp.maximum(p_sfc_bg, ps_floor)
    ps_new_s = xp.maximum(p_sfc_bg + dPs, ps_floor)
    dln_ps = xp.log(ps_new_s / ps_bg_s)

    T_bg_s = xp.maximum(T_bg, t_floor)
    T_new_s = xp.maximum(T_bg + dT, t_floor)
    q_bg_s = xp.maximum(qv_bg, xp.asarray(0.0, dtype=dtype))
    q_new_s = xp.maximum(qv_bg + dqv, xp.asarray(0.0, dtype=dtype))

    inv_teff_bg = (one + q_bg_s) / (T_bg_s * (one + rvord * q_bg_s))
    inv_teff_new = (one + q_new_s) / (T_new_s * (one + rvord * q_new_s))
    # Delta form: exact 0.0 when dT == 0 and dqv == 0
    ds = -g_over_rd * (inv_teff_new - inv_teff_bg)

    inc = xp.empty((nz, nC), dtype=dtype)
    inc[0] = (half * dz0) * ds[0]
    if nz > 1:
        inc[1:] = half * (z_mid[1:] - z_mid[:-1]) * (ds[:-1] + ds[1:])

    dlnp = dln_ps[None, :] + xp.cumsum(inc, axis=0)
    active = (dT != 0.0) | (dqv != 0.0) | (dPs[None, :] != 0.0)
    # Apply only where column has any active increment to preserve exact bitwise 0.000e+00
    col_active = xp.any(active, axis=0, keepdims=True)
    p_upd = xp.maximum(p_bg * xp.exp(dlnp), xp.asarray(float(p_min_pa), dtype=dtype))
    return xp.where(col_active, p_upd, p_bg)
