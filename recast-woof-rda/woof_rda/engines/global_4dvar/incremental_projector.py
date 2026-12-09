"""WOOF-RDA global_4dvar ECMWF-Style Incremental Spherical Projector (Coarse -> Outer Globe).

Projects coarse-resolution 4D-Var analysis increments (e.g., ``global-60km``
``163,842`` cells) onto a fine outer global mesh (e.g., ``15 km`` ``x1.2621442``
or ``24 km`` ``x1.1024002``) using:
  - ``scipy.spatial.cKDTree`` 3-neighbor spherical barycentric / IDW weights on
    the unit sphere (exact partition of unity, non-negative, exact transpose).
  - Vector wind projection from coarse cell centers ``(du, dv)`` -> fine cell
    centers -> fine MPAS edge normals ``du_edge = du_e cos(angleEdge) + dv_e sin(angleEdge)``.
  - Exact hydrostatic MPAS thermodynamic update using ``RV_OVER_RD = 461.6 / 287.0``
    (NEVER ``0.608``!) with **guaranteed bit-exact ``0.000e+00`` increment at ``dx == 0``**.
"""
from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .gfs17_window_adapter import (
    GAMMA,
    GRAVITY,
    P0_PA,
    PROG_KEYS,
    R_D,
    RV_OVER_RD,
    MpasThermodynamicsGeometry,
)


def _spherical_barycentric_3nn_weights(
    coarse_xyz: np.ndarray,
    fine_xyz: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 3-neighbor spherical barycentric (with non-negative IDW fallback) weights.

    For each fine unit vector ``p`` and its 3 nearest coarse unit vectors
    ``(a, b, c)``, solve ``alpha * a + beta * b + gamma * c = s * p`` via
    3x3 determinant ratios (spherical triangle barycentric coordinates).
    If ``p`` lies outside the spherical triangle (any negative weight) or
    vertices are nearly collinear, fall back smoothly to normalized inverse-distance
    weights so every row strictly satisfies ``w_ij >= 0`` and ``sum_j w_ij == 1.0``.
    """
    c_xyz = np.asarray(coarse_xyz, dtype=np.float64)
    f_xyz = np.asarray(fine_xyz, dtype=np.float64)
    n_c = int(c_xyz.shape[0])
    n_f = int(f_xyz.shape[0])
    k = min(3, n_c)

    tree = cKDTree(c_xyz)
    dists, idx = tree.query(f_xyz, k=k)
    if k == 1:
        return idx[:, None].astype(np.int64), np.ones((n_f, 1), dtype=np.float64)
    idx = np.asarray(idx, dtype=np.int64)
    dists = np.asarray(dists, dtype=np.float64)

    # Default non-negative IDW weights
    exact = dists[:, 0] < 1e-11
    inv = 1.0 / np.maximum(dists, 1e-12) ** 2
    w_idw = inv / np.sum(inv, axis=1, keepdims=True)
    if np.any(exact):
        w_idw[exact] = 0.0
        w_idw[exact, 0] = 1.0

    if k < 3:
        return idx, w_idw

    # Spherical barycentric coordinates via triple products:
    # det(a,b,c) = a . (b x c), w0 = p . (b x c) / det, w1 = p . (c x a) / det, w2 = p . (a x b) / det
    a = c_xyz[idx[:, 0]]
    b = c_xyz[idx[:, 1]]
    c = c_xyz[idx[:, 2]]
    bc = np.cross(b, c)
    ca = np.cross(c, a)
    ab = np.cross(a, b)
    det = np.einsum("ij,ij->i", a, bc)

    w0 = np.einsum("ij,ij->i", f_xyz, bc)
    w1 = np.einsum("ij,ij->i", f_xyz, ca)
    w2 = np.einsum("ij,ij->i", f_xyz, ab)

    # Normalize by signed sum if all three have the same sign as det and det is non-degenerate
    sign_det = np.where(det >= 0.0, 1.0, -1.0)
    b0 = w0 * sign_det
    b1 = w1 * sign_det
    b2 = w2 * sign_det
    bsum = b0 + b1 + b2
    good = (np.abs(det) > 1e-12) & (b0 >= -1e-12) & (b1 >= -1e-12) & (b2 >= -1e-12) & (bsum > 1e-12) & (~exact)

    w = w_idw.copy()
    if np.any(good):
        inv_s = 1.0 / bsum[good]
        w[good, 0] = np.maximum(b0[good], 0.0) * inv_s
        w[good, 1] = np.maximum(b1[good], 0.0) * inv_s
        w[good, 2] = np.maximum(b2[good], 0.0) * inv_s
        # Re-normalize after clamp for exact 1.0 sum
        w[good] /= np.sum(w[good], axis=1, keepdims=True)
    return idx, w


class IncrementalSphereProjector:
    """Coarse-to-fine spherical increment projector with exact transpose and zero-shock update."""

    def __init__(
        self,
        coarse_xyz: np.ndarray,
        fine_xyz: np.ndarray,
    ):
        self.n_coarse = int(coarse_xyz.shape[0])
        self.n_fine = int(fine_xyz.shape[0])
        self.idx, self.weights = _spherical_barycentric_3nn_weights(coarse_xyz, fine_xyz)
        k = int(self.idx.shape[1])
        rows = np.repeat(np.arange(self.n_fine, dtype=np.int64), k)
        self.W = sparse.csr_matrix(
            (self.weights.reshape(-1), (rows, self.idx.reshape(-1))),
            shape=(self.n_fine, self.n_coarse),
            dtype=np.float64,
        )

    def project_cell_field(self, field_coarse: np.ndarray) -> np.ndarray:
        """Project 1D ``(nC_coarse,)`` or 2D ``(nz, nC_coarse)`` field to fine cells."""
        arr = np.asarray(field_coarse, dtype=np.float64)
        if arr.ndim == 1:
            return self.W @ arr
        if arr.ndim == 2:
            return arr @ self.W.T
        raise ValueError(f"Expected 1D or 2D field, got shape {arr.shape}")

    def project_cell_field_adjoint(self, field_fine_bar: np.ndarray) -> np.ndarray:
        """Exact transpose adjoint ``W^T`` of :meth:`project_cell_field`."""
        arr = np.asarray(field_fine_bar, dtype=np.float64)
        if arr.ndim == 1:
            return self.W.T @ arr
        if arr.ndim == 2:
            return arr @ self.W
        raise ValueError(f"Expected 1D or 2D field, got shape {arr.shape}")

    def project_physical_increment(
        self,
        dx_coarse: Mapping[str, np.ndarray],
        fine_geom: MpasThermodynamicsGeometry,
    ) -> Dict[str, np.ndarray]:
        """Project coarse physical increments ``(u, v, T, qv, p_sfc)`` onto the fine mesh."""
        du_f = self.project_cell_field(dx_coarse["u"])
        dv_f = self.project_cell_field(dx_coarse["v"])
        dT_f = self.project_cell_field(dx_coarse["T"])
        dqv_f = self.project_cell_field(dx_coarse["qv"])
        dPs_f = self.project_cell_field(dx_coarse["p_sfc"])

        # Project cell-center wind increment onto fine MPAS edge normals
        du_e = fine_geom.w0_edge[None, :] * du_f[:, fine_geom.c0_edge] + fine_geom.w1_edge[None, :] * du_f[:, fine_geom.c1_edge]
        dv_e = fine_geom.w0_edge[None, :] * dv_f[:, fine_geom.c0_edge] + fine_geom.w1_edge[None, :] * dv_f[:, fine_geom.c1_edge]
        du_edge_f = du_e * np.cos(fine_geom.angle_edge)[None, :] + dv_e * np.sin(fine_geom.angle_edge)[None, :]

        return {
            "u": du_f,
            "v": dv_f,
            "u_edge": du_edge_f,
            "T": dT_f,
            "qv": dqv_f,
            "p_sfc": dPs_f,
        }

    def apply_increment_zero_shock(
        self,
        bg_fine_prog: Mapping[str, np.ndarray],
        inc_fine: Mapping[str, np.ndarray],
        fine_geom: MpasThermodynamicsGeometry,
        *,
        max_abs_dT: float = 12.0,
        max_abs_du: float = 25.0,
        qv_min: float = 1e-7,
        qv_max: float = 0.035,
    ) -> Dict[str, np.ndarray]:
        """Apply fine physical increment to fine MPAS prognostic state with exact zero-shock.

        Uses exact MPAS ``RV_OVER_RD = 461.6 / 287.0``.
        When every array in ``inc_fine`` is identically zero, every output array is
        **bit-for-bit identical** to ``bg_fine_prog`` (``max |out - bg| == 0.000e+00``).
        """
        is_zero = all(
            float(np.max(np.abs(inc_fine[k]))) == 0.0
            for k in ("u_edge", "T", "qv", "p_sfc")
            if k in inc_fine
        )
        if is_zero:
            return {k: np.asarray(bg_fine_prog[k]).copy() for k in PROG_KEYS}

        rho_bg = np.asarray(bg_fine_prog["rho"], dtype=np.float64)
        rt_bg = np.asarray(bg_fine_prog["rho_theta"], dtype=np.float64)
        ru_bg = np.asarray(bg_fine_prog["rho_u"], dtype=np.float64)
        rw_bg = np.asarray(bg_fine_prog["rho_w"], dtype=np.float64)
        sc_bg = np.asarray(bg_fine_prog["scalars"], dtype=np.float64)

        rho_safe = np.maximum(rho_bg, 1e-6)
        rt_safe = np.maximum(rt_bg, 1e-3)
        qv_bg = sc_bg[0]
        qv_bg_pos = np.maximum(qv_bg, 0.0)
        p_bg = P0_PA * (((R_D * rt_safe) / P0_PA) ** GAMMA)
        exner_bg = (p_bg / P0_PA) ** (R_D / 1004.5)
        coeff_bg = 1.0 + RV_OVER_RD * qv_bg_pos
        T_bg = (rt_safe / (rho_safe * coeff_bg)) * exner_bg
        p_sfc_bg = p_bg[0] + 0.5 * GRAVITY * rho_safe[0] * (1.0 + qv_bg_pos[0]) * fine_geom.dz0

        dT = np.clip(np.asarray(inc_fine["T"], dtype=np.float64), -max_abs_dT, max_abs_dT)
        dqv_raw = np.asarray(inc_fine["qv"], dtype=np.float64)
        dPs = np.asarray(inc_fine["p_sfc"], dtype=np.float64)
        du_edge = np.clip(np.asarray(inc_fine["u_edge"], dtype=np.float64), -max_abs_du, max_abs_du)

        qv_new = np.clip(qv_bg + dqv_raw, qv_min, qv_max)
        # Keep exact bg where dqv_raw == 0 so zero-increment columns never drift from clamp
        qv_new = np.where(dqv_raw == 0.0, qv_bg, qv_new)

        dp = (p_bg / np.maximum(p_sfc_bg[None, :], 100.0)) * dPs[None, :]
        p_new = np.maximum(p_bg + dp, 10.0)
        T_new = np.maximum(T_bg + dT, 150.0)

        # Hydrostatic/EOS-consistent delta rho_theta and delta rho (0 when dp=dT=dqv=0)
        exner_new = (p_new / P0_PA) ** (R_D / 1004.5)
        theta_new = T_new / exner_new
        theta_m_new = theta_new * (1.0 + RV_OVER_RD * np.maximum(qv_new, 0.0))
        rt_new = (P0_PA / R_D) * ((p_new / P0_PA) ** (1.0 / GAMMA))
        rho_new = rt_new / np.maximum(theta_m_new, 50.0)

        # Preserve exact background where all thermodynamic increments are identically zero
        zero_thermo = (dT == 0.0) & (dqv_raw == 0.0) & (dp == 0.0)
        rho_out = np.where(zero_thermo, rho_bg, rho_new)
        rt_out = np.where(zero_thermo, rt_bg, rt_new)

        rho_edge_bg = np.maximum(
            fine_geom.w0_edge[None, :] * rho_safe[:, fine_geom.c0_edge]
            + fine_geom.w1_edge[None, :] * rho_safe[:, fine_geom.c1_edge],
            1e-6,
        )
        rho_edge_new = np.maximum(
            fine_geom.w0_edge[None, :] * rho_out[:, fine_geom.c0_edge]
            + fine_geom.w1_edge[None, :] * rho_out[:, fine_geom.c1_edge],
            1e-6,
        )
        u_edge_bg = ru_bg / rho_edge_bg
        u_edge_new = u_edge_bg + du_edge
        zero_edge = (du_edge == 0.0) & (rho_edge_new == rho_edge_bg)
        ru_out = np.where(zero_edge, ru_bg, rho_edge_new * u_edge_new)

        sc_out = sc_bg.copy()
        sc_out[0] = qv_new

        return {
            "rho": rho_out.astype(bg_fine_prog["rho"].dtype, copy=False),
            "rho_theta": rt_out.astype(bg_fine_prog["rho_theta"].dtype, copy=False),
            "rho_u": ru_out.astype(bg_fine_prog["rho_u"].dtype, copy=False),
            "rho_w": rw_bg.astype(bg_fine_prog["rho_w"].dtype, copy=False),
            "scalars": sc_out.astype(bg_fine_prog["scalars"].dtype, copy=False),
        }

    def write_incremental_analysis_netcdf(
        self,
        bg_fine_nc: str | Path,
        out_fine_nc: str | Path,
        inc_fine: Mapping[str, np.ndarray],
        fine_geom: MpasThermodynamicsGeometry,
    ) -> Dict[str, Any]:
        """Apply projected fine increment to a full MPAS NetCDF init file with exact zero-shock."""
        import netCDF4 as nc

        out_p = Path(out_fine_nc)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(bg_fine_nc), str(out_p))

        is_zero = all(
            float(np.max(np.abs(inc_fine[k]))) == 0.0
            for k in ("u_edge", "T", "qv", "p_sfc")
            if k in inc_fine
        )
        if is_zero:
            return {"zero_shock_exact": True, "max_abs_dtheta": 0.0, "max_abs_du": 0.0, "max_abs_drho": 0.0}

        with nc.Dataset(str(out_p), "r+") as ds:
            th_bg = np.asarray(ds.variables["theta"][0], dtype=np.float64)    # (nC, nz)
            rho_bg = np.asarray(ds.variables["rho"][0], dtype=np.float64)     # (nC, nz)
            qv_bg = np.asarray(ds.variables["qv"][0], dtype=np.float64)       # (nC, nz)
            u_bg = np.asarray(ds.variables["u"][0], dtype=np.float64)         # (nE, nz)

            # Convert (nz, nC) increments to MPAS NetCDF (nC, nz)
            dT = np.asarray(inc_fine["T"], dtype=np.float64).T
            dqv = np.asarray(inc_fine["qv"], dtype=np.float64).T
            dPs = np.asarray(inc_fine["p_sfc"], dtype=np.float64)
            du_e = np.asarray(inc_fine["u_edge"], dtype=np.float64).T

            if "pressure_base" in ds.variables and "pressure_p" in ds.variables:
                p_base = np.asarray(ds.variables["pressure_base"][0], dtype=np.float64)
                p_p = np.asarray(ds.variables["pressure_p"][0], dtype=np.float64)
                p_bg = np.maximum(p_base + p_p, 10.0)
            else:
                p_base = None
                rt_bg = rho_bg * th_bg * (1.0 + RV_OVER_RD * np.maximum(qv_bg, 0.0))
                p_bg = P0_PA * (((R_D * np.maximum(rt_bg, 1e-3)) / P0_PA) ** GAMMA)

            p_sfc_bg = p_bg[:, 0] + 0.5 * GRAVITY * rho_bg[:, 0] * (1.0 + np.maximum(qv_bg[:, 0], 0.0)) * fine_geom.dz0
            dp = (p_bg / np.maximum(p_sfc_bg[:, None], 100.0)) * dPs[:, None]
            p_new = np.maximum(p_bg + dp, 10.0)
            exner_bg = (p_bg / P0_PA) ** (R_D / 1004.5)
            exner_new = (p_new / P0_PA) ** (R_D / 1004.5)

            T_new = np.maximum(th_bg * exner_bg + dT, 150.0)
            th_new = T_new / exner_new
            qv_new = np.where(dqv == 0.0, qv_bg, np.clip(qv_bg + dqv, 1e-7, 0.035))
            thm_new = th_new * (1.0 + RV_OVER_RD * np.maximum(qv_new, 0.0))
            rt_new = (P0_PA / R_D) * ((p_new / P0_PA) ** (1.0 / GAMMA))
            rho_new = rt_new / np.maximum(thm_new, 50.0)

            ds.variables["theta"][0] = th_new.astype(ds.variables["theta"].dtype)
            ds.variables["qv"][0] = qv_new.astype(ds.variables["qv"].dtype)
            ds.variables["rho"][0] = rho_new.astype(ds.variables["rho"].dtype)
            ds.variables["u"][0] = (u_bg + du_e).astype(ds.variables["u"].dtype)
            if p_base is not None and "pressure_p" in ds.variables:
                ds.variables["pressure_p"][0] = (p_new - p_base).astype(ds.variables["pressure_p"].dtype)
            if "theta_m" in ds.variables:
                ds.variables["theta_m"][0] = thm_new.astype(ds.variables["theta_m"].dtype)

        return {
            "zero_shock_exact": False,
            "max_abs_dtheta": float(np.max(np.abs(th_new - th_bg))),
            "max_abs_du": float(np.max(np.abs(du_e))),
            "max_abs_drho": float(np.max(np.abs(rho_new - rho_bg))),
            "out_nc": str(out_p),
        }
