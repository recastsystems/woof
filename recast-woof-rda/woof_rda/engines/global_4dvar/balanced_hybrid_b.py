"""WOOF-RDA global_4dvar Global Balanced Spherical Static + Flow-Dependent Hybrid B^{1/2}.

Provides exact square-root background error covariance operators on the global
sphere with zero polar singularity and machine-precision exact transposes:

1. ``BalancedSphericalB`` (Static ``B_static^{1/2}``):
   - Uniform global Fibonacci sphere nodes (default ``2562`` nodes).
   - Exact symmetric spherical Gaussian smoothing operator ``W = D^{-1/2} K D^{-1/2}``
     and Cholesky vertical correlation ``L_v^{1/2}``.
   - Zero-pole-singularity 3D Cartesian tangent-plane gradient operators
     ``(G_east, G_north)`` mapping ``(psi, chi)`` -> ``(u, v) = k x grad(psi) + grad(chi)``.
   - Smooth mid-latitude geostrophic & thermal-wind balance operator mapping
     ``psi`` -> balanced ``(T_b, p_sfc_b)`` with equatorial Rossby taper
     ``sin^2(lat) / (sin^2(lat) + sin^2(15 deg))`` plus unbalanced
     ``(T_u, p_sfc_u, qv_u)``.
   - Sparse spherical IDW interpolation ``P_interp`` from Fibonacci nodes to MPAS cells.

2. ``HybridEnsembleB`` (Flow-Dependent ``B_ens^{1/2}``):
   - Combines ``M`` centered ensemble perturbation states (e.g., 8 x 60 km GFS v17
     members) with 5th-order Gaspari-Cohn spherical horizontal localization
     (``L_h ~ 800-1200 km``) and vertical Gaspari-Cohn localization (``L_v ~ 6`` levels)
     via exact PSD matrix square roots and Schur product localization.

3. ``GlobalHybridControlTransform``:
   - Combines ``dx_phys = sqrt(1 - beta) * B_static^{1/2}(v_s) + sqrt(beta) * B_ens^{1/2}(v_e)``
     and maps physical increments ``(u, v, T, qv, p_sfc)`` to linearized MPAS
     prognostic increments ``(rho, rho_theta, rho_u, rho_w, scalars)`` with exact
     transpose adjoint.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .gfs17_window_adapter import (
    GAMMA,
    GRAVITY,
    KAPPA,
    P0_PA,
    PROG_KEYS,
    R_D,
    R_EARTH_M,
    RV_OVER_RD,
    MpasThermodynamicsGeometry,
)

OMEGA_EARTH: float = 7.292115e-5
PHYS_INC_KEYS: Tuple[str, ...] = ("u", "v", "T", "qv", "p_sfc")


def fibonacci_sphere_nodes(n_nodes: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate ``n_nodes`` quasi-uniform points on the unit sphere.

    Returns ``(xyz, lat_rad, lon_rad)`` with ``xyz`` of shape ``(n_nodes, 3)``.
    """
    n = max(12, int(n_nodes))
    idx = np.arange(n, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * idx / float(n)
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    phi = idx * (math.pi * (3.0 - math.sqrt(5.0)))
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    xyz = np.stack([x, y, z], axis=-1)
    lat = np.arcsin(np.clip(z, -1.0, 1.0))
    lon = np.mod(np.arctan2(y, x), 2.0 * math.pi)
    return xyz, lat, lon


def gaspari_cohn_5th(r: np.ndarray) -> np.ndarray:
    """5th-order compactly supported Gaspari-Cohn (1999) correlation function.

    ``r = dist / c`` where ``c = sqrt(10/3) * L`` is the half-support radius
    (correlation reaches exact 0 at ``r >= 2``).
    """
    a = np.abs(np.asarray(r, dtype=np.float64))
    out = np.zeros_like(a)
    m1 = a <= 1.0
    m2 = (a > 1.0) & (a < 2.0)
    if np.any(m1):
        x = a[m1]
        out[m1] = (
            1.0
            - (5.0 / 3.0) * x**2
            + (5.0 / 8.0) * x**3
            + 0.5 * x**4
            - 0.25 * x**5
        )
    if np.any(m2):
        x = a[m2]
        out[m2] = (
            4.0
            - 5.0 * x
            + (5.0 / 3.0) * x**2
            + (5.0 / 8.0) * x**3
            - 0.5 * x**4
            + (1.0 / 12.0) * x**5
            - (2.0 / 3.0) / x
        )
    return np.clip(out, 0.0, 1.0)


def build_tangent_plane_gradient_operators(
    xyz: np.ndarray,
    lat_rad: np.ndarray,
    lon_rad: np.ndarray,
    *,
    k_neighbors: int = 10,
) -> Tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Build zero-pole-singularity sparse surface gradient matrices ``(G_east, G_north)`` [m^-1].

    Uses local 3D Cartesian tangent-plane weighted least squares on the unit
    sphere (never dividing by ``cos(lat)``), guaranteeing exact constant
    annihilation and smooth behavior across both poles.
    """
    n = int(xyz.shape[0])
    k = min(max(6, int(k_neighbors)), n - 1)
    tree = cKDTree(xyz)
    dists, nbrs = tree.query(xyz, k=k + 1)

    rows = []
    cols = []
    vals_e = []
    vals_n = []

    for i in range(n):
        ri = xyz[i]
        # Pole-safe orthonormal local tangent basis (east, north)
        if abs(ri[2]) < 0.999999:
            sl, cl = math.sin(lat_rad[i]), math.cos(lat_rad[i])
            so, co = math.sin(lon_rad[i]), math.cos(lon_rad[i])
            east = np.array([-so, co, 0.0], dtype=np.float64)
            north = np.array([-sl * co, -sl * so, cl], dtype=np.float64)
        else:
            east = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            north = np.array([0.0, 1.0 if ri[2] > 0 else -1.0, 0.0], dtype=np.float64)

        js = nbrs[i, 1:]
        dr = (xyz[js] - ri[None, :]) * R_EARTH_M  # (k, 3) meters
        dx = dr @ east
        dy = dr @ north
        d_m = np.maximum(dists[i, 1:] * R_EARTH_M, 1.0)
        d_scale = float(np.median(d_m))
        w = np.exp(-0.5 * (d_m / max(d_scale, 1.0)) ** 2)

        # Weighted 2x2 normal system: A = [[sum w dx^2, sum w dx dy], [sum w dx dy, sum w dy^2]]
        a00 = float(np.sum(w * dx * dx))
        a01 = float(np.sum(w * dx * dy))
        a11 = float(np.sum(w * dy * dy))
        det = a00 * a11 - a01 * a01
        if det <= 1e-18 * (a00 * a11 + 1.0):
            continue
        inv00 = a11 / det
        inv01 = -a01 / det
        inv11 = a00 / det

        ce = w * (inv00 * dx + inv01 * dy)
        cn = w * (inv01 * dx + inv11 * dy)

        # Diagonal entry ensures exact constant annihilation: sum_j c_j (f_j - f_i)
        rows.append(i)
        cols.append(i)
        vals_e.append(-float(np.sum(ce)))
        vals_n.append(-float(np.sum(cn)))
        for idx_loc, j in enumerate(js):
            rows.append(i)
            cols.append(int(j))
            vals_e.append(float(ce[idx_loc]))
            vals_n.append(float(cn[idx_loc]))

    g_east = sparse.csr_matrix((vals_e, (rows, cols)), shape=(n, n), dtype=np.float64)
    g_north = sparse.csr_matrix((vals_n, (rows, cols)), shape=(n, n), dtype=np.float64)
    return g_east, g_north


def _build_spherical_interp_csr(
    src_xyz: np.ndarray,
    dst_xyz: np.ndarray,
    *,
    k: int = 4,
    power: float = 2.0,
) -> sparse.csr_matrix:
    """Build row-normalized spherical IDW sparse matrix ``P`` mapping src -> dst."""
    n_src = int(src_xyz.shape[0])
    n_dst = int(dst_xyz.shape[0])
    k_eff = min(max(1, int(k)), n_src)
    tree = cKDTree(np.asarray(src_xyz, dtype=np.float64))
    dists, idx = tree.query(np.asarray(dst_xyz, dtype=np.float64), k=k_eff)
    if k_eff == 1:
        dists = dists[:, None]
        idx = idx[:, None]
    exact = dists[:, 0] < 1e-10
    inv = 1.0 / np.maximum(dists, 1e-12) ** float(power)
    w = inv / np.sum(inv, axis=1, keepdims=True)
    if np.any(exact):
        w[exact] = 0.0
        w[exact, 0] = 1.0
    rows = np.repeat(np.arange(n_dst, dtype=np.int64), k_eff)
    return sparse.csr_matrix((w.reshape(-1), (rows, idx.reshape(-1))), shape=(n_dst, n_src), dtype=np.float64)


def smooth_interp_weights(
    src_xyz: np.ndarray, dst_xyz: np.ndarray, *, reach_spacings: float = 1.9, k: int = 16
) -> Tuple[np.ndarray, np.ndarray]:
    """``(idx, w)`` of shape ``(n_dst, k)``, rows summing to one, from evenly spread points ``src`` to ``dst``.

    The weight falls smoothly to zero at ``reach_spacings`` point spacings, so a point enters or leaves without a step.
    With the 4 nearest points weighted by 1/distance2 the field stepped wherever the 4th one changed: on 15 km cells one
    pair of neighbours in twenty differed 3 to 8 times as much as the field asks for, and the wind fitted the slope of
    its own pressure field by 0.78 only (0.95 here).
    """
    n = int(src_xyz.shape[0])
    k_eff = min(int(k), n)
    d, idx = cKDTree(np.asarray(src_xyz, dtype=np.float64)).query(np.asarray(dst_xyz, dtype=np.float64), k=k_eff)
    d = np.asarray(d, dtype=np.float64).reshape(-1, k_eff)
    idx = np.asarray(idx, dtype=np.int64).reshape(-1, k_eff)
    q = np.minimum(d / (float(reach_spacings) * math.sqrt(4.0 * math.pi / n)), 1.0)
    w = (1.0 - q) ** 4 * (4.0 * q + 1.0)
    return idx, w / np.sum(w, axis=1, keepdims=True)


def tangent_basis(xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Unit east and north arrows ``(n, 3)`` at unit-sphere points (at a pole: the ones of longitude 0)."""
    x = np.asarray(xyz, dtype=np.float64)
    lon = np.arctan2(x[:, 1], x[:, 0])
    z = np.clip(x[:, 2], -1.0, 1.0)
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=-1)
    north = np.stack([-z * np.cos(lon), -z * np.sin(lon), r], axis=-1)
    return east, north


def wind_interp_weights(
    src_xyz: np.ndarray, dst_xyz: np.ndarray, idx: np.ndarray, w: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Weights ``(n_dst, k)`` that read a wind given as east/north parts at ``src``: ``u = sum(uu*u_s + uv*v_s)``,
    ``v = sum(vu*u_s + vv*v_s)``. Each source's wind is an arrow in space, split into east and north where it is read;
    read part by part instead, a wind across a pole came out in the wrong direction poleward of 85 degrees."""
    es, ns = tangent_basis(src_xyz)
    ed, nd = tangent_basis(dst_xyz)
    dot = lambda a, b: np.einsum("ijk,ik->ij", a[idx], b)
    return w * dot(es, ed), w * dot(ns, ed), w * dot(es, nd), w * dot(ns, nd)


def _build_symmetric_spherical_smoother(
    xyz: np.ndarray,
    length_km: float,
    *,
    cutoff_mult: float = 3.5,
) -> sparse.csr_matrix:
    """Build exact symmetric sparse smoothing matrix ``W = D^{-1/2} K D^{-1/2}``."""
    n = int(xyz.shape[0])
    length_rad = float(length_km) * 1000.0 / R_EARTH_M
    cutoff_chord = min(2.0, 2.0 * math.sin(min(math.pi * 0.5, 0.5 * cutoff_mult * length_rad)))
    tree = cKDTree(xyz)
    pairs = tree.sparse_distance_matrix(tree, max_distance=cutoff_chord, output_type="coo_matrix")
    # Convert chord distance to great-circle angle
    half_chord = np.clip(0.5 * pairs.data, 0.0, 1.0)
    gc_rad = 2.0 * np.arcsin(half_chord)
    k_vals = np.exp(-0.5 * (gc_rad / max(length_rad, 1e-6)) ** 2)
    K = sparse.coo_matrix((k_vals, (pairs.row, pairs.col)), shape=(n, n), dtype=np.float64).tocsr()
    # Ensure exact diagonal 1.0 and symmetry
    K.setdiag(1.0)
    K = 0.5 * (K + K.T)
    deg = np.asarray(K.sum(axis=1)).reshape(-1)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    D = sparse.diags(inv_sqrt)
    W = (D @ K @ D).tocsr()
    return 0.5 * (W + W.T)


def _build_vertical_cholesky(nz: int, L_v: float, p_ref_pa: Optional[np.ndarray] = None) -> np.ndarray:
    """Lower-triangular Cholesky square root of vertical Gaussian correlation.

    With ``p_ref_pa`` the reach is a distance in log pressure, the one ``L_v`` levels span at 500 hPa, the same at every
    height. Counted in level numbers it shrinks with the thin levels near the ground: the balanced temperature
    ``-(1/R_d) d(phi)/d(ln p)`` then had a spread of 2.7 K near 900 hPa (0.9 K at 500), more than radiosonde and
    forecast together differ.
    """
    if p_ref_pa is not None and int(nz) > 2:
        z = -np.log(np.maximum(np.asarray(p_ref_pa, dtype=np.float64), 10.0))
        k = min(max(int(np.argmin(np.abs(z + math.log(50000.0)))), 1), int(nz) - 2)
        idx = z / (0.5 * abs(z[k + 1] - z[k - 1]))       # one unit = one level at 500 hPa
    else:
        idx = np.arange(int(nz), dtype=np.float64)
    diff = (idx[:, None] - idx[None, :]) / max(float(L_v), 0.25)
    C = np.exp(-0.5 * diff * diff) + 1e-6 * np.eye(int(nz), dtype=np.float64)
    return np.linalg.cholesky(C)


def _build_thermal_wind_vertical_diff(
    nz: int,
    p_ref_pa: Optional[np.ndarray] = None,
    *,
    min_abs_dlnp: float = 0.04,
    pbl_taper_levels: int = 6,
    pbl_taper_min: float = 0.15,
) -> np.ndarray:
    """Linear vertical operator ``D_thermo`` mapping geopotential ``phi_b`` -> ``T_b = -(1/R_d) d(phi)/d(ln p)``.

    Floors ``|dlnp| >= min_abs_dlnp`` (preventing division by tiny surface-layer ``|dlnp|``)
    and applies a smooth frictional-PBL row taper on ``k = 0..k_pbl`` (``pbl_taper_min`` at
    ``k=0`` ramping smoothly to ``1.0`` at ``k=k_pbl``) because geostrophic thermal-wind
    balance breaks down in the frictional Ekman/surface layer. Because this scales rows of
    ``D_thermo``, ``D_thermo.T`` remains the exact algebraic adjoint.
    """
    if p_ref_pa is None:
        # Standard hydrostatic log-pressure profile from 1000 hPa to 10 hPa
        lnp = np.linspace(math.log(100000.0), math.log(1000.0), int(nz), dtype=np.float64)
    else:
        lnp = np.log(np.maximum(np.asarray(p_ref_pa, dtype=np.float64), 10.0))

    n = int(nz)
    D = np.zeros((n, n), dtype=np.float64)
    if n <= 1:
        return D

    min_d = max(float(min_abs_dlnp), 1e-9)

    def _safe_dlnp(val: float) -> float:
        if abs(val) <= 1e-9:
            return 0.0
        return math.copysign(max(abs(val), min_d), val)

    for k in range(n):
        if k == 0:
            dlnp = _safe_dlnp(float(lnp[1] - lnp[0]))
            if abs(dlnp) > 1e-9:
                D[k, 0] = 1.0 / (R_D * dlnp)
                D[k, 1] = -1.0 / (R_D * dlnp)
        elif k == n - 1:
            dlnp = _safe_dlnp(float(lnp[n - 1] - lnp[n - 2]))
            if abs(dlnp) > 1e-9:
                D[k, n - 2] = 1.0 / (R_D * dlnp)
                D[k, n - 1] = -1.0 / (R_D * dlnp)
        else:
            dlnp = _safe_dlnp(float(lnp[k + 1] - lnp[k - 1]))
            if abs(dlnp) > 1e-9:
                D[k, k - 1] = 1.0 / (R_D * dlnp)
                D[k, k + 1] = -1.0 / (R_D * dlnp)

    # Smooth frictional-PBL taper on lowest levels (k = 0..k_pbl)
    k_pbl = min(max(0, int(pbl_taper_levels)), max(1, n // 3)) if n > 2 else 0
    if k_pbl > 0:
        t_min = float(np.clip(pbl_taper_min, 0.0, 1.0))
        for k in range(k_pbl):
            # Smooth raised-cosine ramp from t_min (k=0) to 1.0 (k=k_pbl)
            frac = 0.5 * (1.0 - math.cos(math.pi * float(k) / float(k_pbl)))
            D[k, :] *= (t_min + (1.0 - t_min) * frac)
    return D


@dataclass
class StaticBConfig:
    n_nodes: int = 2562
    length_km: float = 650.0
    L_v: float = 3.5
    sigma_psi: float = 1.8e6     # m^2 s^-1 (~2-3 m/s balanced wind)
    sigma_chi: float = 6.0e5     # m^2 s^-1 (divergent wind component)
    sigma_T_u: float = 1.2       # K unbalanced temperature
    sigma_Ps_u: float = 120.0    # Pa unbalanced surface pressure
    sigma_qv_u: float = 1.2e-3   # kg/kg unbalanced moisture
    geo_balance_strength: float = 0.75
    geo_taper_lat_deg: float = 15.0
    ps_balance_alpha: float = 0.65
    rho_sfc_ref: float = 1.2


class BalancedSphericalB:
    """Global spherical static ``B_static^{1/2}`` with geostrophic/thermal-wind balance."""

    def __init__(
        self,
        mesh_xyz: np.ndarray,
        n_levels: int,
        *,
        cfg: Optional[StaticBConfig] = None,
        p_ref_pa: Optional[np.ndarray] = None,
    ):
        self.cfg = cfg or StaticBConfig()
        self.n_cells = int(mesh_xyz.shape[0])
        self.n_levels = int(n_levels)
        self.n_nodes = int(self.cfg.n_nodes)

        self.node_xyz, self.node_lat, self.node_lon = fibonacci_sphere_nodes(self.n_nodes)
        self.W_smooth = _build_symmetric_spherical_smoother(self.node_xyz, self.cfg.length_km)
        self.L_v = _build_vertical_cholesky(self.n_levels, self.cfg.L_v, p_ref_pa)
        self.G_east, self.G_north = build_tangent_plane_gradient_operators(
            self.node_xyz, self.node_lat, self.node_lon
        )
        idx_nn, w_nn = smooth_interp_weights(self.node_xyz, mesh_xyz)
        self.P_interp = sparse.csr_matrix(
            (w_nn.reshape(-1), idx_nn.reshape(-1), np.arange(0, idx_nn.size + 1, idx_nn.shape[1])),
            shape=(self.n_cells, self.n_nodes),
        )
        k_nn = self.P_interp.indices.size // self.n_cells
        parts = wind_interp_weights(
            self.node_xyz, mesh_xyz, self.P_interp.indices.reshape(self.n_cells, k_nn),
            self.P_interp.data.reshape(self.n_cells, k_nn),
        )
        self.P_uu, self.P_uv, self.P_vu, self.P_vv = (
            sparse.csr_matrix((p.reshape(-1), self.P_interp.indices, self.P_interp.indptr), shape=self.P_interp.shape)
            for p in parts
        )
        self.D_thermo = _build_thermal_wind_vertical_diff(self.n_levels, p_ref_pa=p_ref_pa)

        sin_lat = np.sin(self.node_lat)
        sin_tap = math.sin(math.radians(self.cfg.geo_taper_lat_deg))
        taper = (sin_lat * sin_lat) / (sin_lat * sin_lat + sin_tap * sin_tap)
        self.f_eff = self.cfg.geo_balance_strength * (2.0 * OMEGA_EARTH * sin_lat) * taper
        self.ps_geo_coeff = self.cfg.ps_balance_alpha * self.cfg.rho_sfc_ref * self.f_eff

        # Control vector packing: (psi, chi, T_u, qv_u) each (nz, n_nodes) + Ps_u (n_nodes,)
        n3 = self.n_levels * self.n_nodes
        self.slices = {
            "psi": slice(0, n3),
            "chi": slice(n3, 2 * n3),
            "T_u": slice(2 * n3, 3 * n3),
            "qv_u": slice(3 * n3, 4 * n3),
            "Ps_u": slice(4 * n3, 4 * n3 + self.n_nodes),
        }
        self.control_size = 4 * n3 + self.n_nodes

    def _smooth_3d(self, arr_nz_n: np.ndarray) -> np.ndarray:
        # Vertical Cholesky then symmetric horizontal smoother: (L_v @ arr) @ W^T
        return (self.L_v @ arr_nz_n) @ self.W_smooth.T

    def _smooth_3d_adj(self, bar_nz_n: np.ndarray) -> np.ndarray:
        return self.L_v.T @ (bar_nz_n @ self.W_smooth)

    def forward(self, v_s: np.ndarray) -> Dict[str, np.ndarray]:
        """Map dimensionless control vector ``v_s`` -> balanced global increments on MPAS cells."""
        v = np.asarray(v_s, dtype=np.float64)
        nz, nn = self.n_levels, self.n_nodes

        psi = self._smooth_3d(v[self.slices["psi"]].reshape(nz, nn)) * self.cfg.sigma_psi
        chi = self._smooth_3d(v[self.slices["chi"]].reshape(nz, nn)) * self.cfg.sigma_chi
        T_u = self._smooth_3d(v[self.slices["T_u"]].reshape(nz, nn)) * self.cfg.sigma_T_u
        qv_u = self._smooth_3d(v[self.slices["qv_u"]].reshape(nz, nn)) * self.cfg.sigma_qv_u
        Ps_u = (self.W_smooth @ v[self.slices["Ps_u"]]) * self.cfg.sigma_Ps_u

        # Zero-pole-singularity Helmholtz wind decomposition: u = -dpsi/dy + dchi/dx, v = dpsi/dx + dchi/dy
        # Note: for matrix M (nn, nn) acting on rows of F (nz, nn): (M @ F.T).T == F @ M.T
        u_node = -(psi @ self.G_north.T) + (chi @ self.G_east.T)
        v_node = (psi @ self.G_east.T) + (chi @ self.G_north.T)

        # Mid-latitude geostrophic & thermal-wind balance
        phi_b = psi * self.f_eff[None, :]
        T_b = self.D_thermo @ phi_b
        Ps_b = self.ps_geo_coeff * psi[0]

        T_node = T_b + T_u
        Ps_node = Ps_b + Ps_u

        # Interpolate from Fibonacci nodes to MPAS cells
        PT = self.P_interp.T
        return {
            "u": u_node @ self.P_uu.T + v_node @ self.P_uv.T,
            "v": u_node @ self.P_vu.T + v_node @ self.P_vv.T,
            "T": T_node @ PT,
            "qv": qv_u @ PT,
            "p_sfc": self.P_interp @ Ps_node,
        }

    def adjoint(self, dx_bar: Mapping[str, np.ndarray]) -> np.ndarray:
        """Exact transpose adjoint ``B_static^{T/2}``."""
        nz, nn = self.n_levels, self.n_nodes
        P = self.P_interp

        ub = np.asarray(dx_bar["u"], dtype=np.float64)
        vb = np.asarray(dx_bar["v"], dtype=np.float64)
        u_node_b = ub @ self.P_uu + vb @ self.P_vu
        v_node_b = ub @ self.P_uv + vb @ self.P_vv
        T_node_b = np.asarray(dx_bar["T"], dtype=np.float64) @ P
        qv_u_b = np.asarray(dx_bar["qv"], dtype=np.float64) @ P
        Ps_node_b = P.T @ np.asarray(dx_bar["p_sfc"], dtype=np.float64)

        # Split balanced vs unbalanced mass cotangents
        T_u_b = T_node_b
        Ps_u_b = Ps_node_b
        phi_b_bar = self.D_thermo.T @ T_node_b
        psi_b = phi_b_bar * self.f_eff[None, :]
        psi_b[0] = psi_b[0] + self.ps_geo_coeff * Ps_node_b

        # Helmholtz wind adjoint
        psi_b = psi_b - (u_node_b @ self.G_north) + (v_node_b @ self.G_east)
        chi_b = (u_node_b @ self.G_east) + (v_node_b @ self.G_north)

        out = np.empty(self.control_size, dtype=np.float64)
        out[self.slices["psi"]] = (self._smooth_3d_adj(psi_b * self.cfg.sigma_psi)).reshape(-1)
        out[self.slices["chi"]] = (self._smooth_3d_adj(chi_b * self.cfg.sigma_chi)).reshape(-1)
        out[self.slices["T_u"]] = (self._smooth_3d_adj(T_u_b * self.cfg.sigma_T_u)).reshape(-1)
        out[self.slices["qv_u"]] = (self._smooth_3d_adj(qv_u_b * self.cfg.sigma_qv_u)).reshape(-1)
        out[self.slices["Ps_u"]] = self.W_smooth.T @ (Ps_u_b * self.cfg.sigma_Ps_u)
        return out


class HybridEnsembleB:
    """Flow-dependent localized ensemble square-root covariance ``B_ens^{1/2}``.

    Takes ``M`` ensemble members (physical state dicts with ``u, v, T, qv, p_sfc``),
    auto-centers perturbations scaled by ``1 / sqrt(max(M - 1, 1))``, and applies
    spherical 5th-order Gaspari-Cohn horizontal localization (``L_h ~ 800-1200 km``)
    and vertical Gaspari-Cohn localization (``L_v ~ 6`` levels) via exact PSD
    square-root matrices and Schur product modulation.
    """

    def __init__(
        self,
        mesh_xyz: np.ndarray,
        ens_members: Sequence[Mapping[str, np.ndarray]],
        *,
        n_loc_nodes: int = 320,
        L_h_km: float = 1000.0,
        L_v_levels: float = 6.0,
    ):
        self.n_members = len(ens_members)
        if self.n_members < 2:
            raise ValueError("HybridEnsembleB requires at least 2 ensemble members")
        self.n_cells = int(mesh_xyz.shape[0])
        self.n_levels = int(np.asarray(ens_members[0]["T"]).shape[0])
        self.n_loc_nodes = int(n_loc_nodes)
        self.L_h_km = float(L_h_km)
        self.L_v_levels = float(L_v_levels)

        # Center ensemble members and scale by 1/sqrt(M - 1)
        scale = 1.0 / math.sqrt(float(self.n_members - 1))
        self.perts: Dict[str, np.ndarray] = {}
        for k in PHYS_INC_KEYS:
            stacked = np.stack([np.asarray(m[k], dtype=np.float64) for m in ens_members], axis=0)
            mean = np.mean(stacked, axis=0, keepdims=True)
            self.perts[k] = (stacked - mean) * scale

        # Coarse spherical localization nodes + Gaspari-Cohn PSD square root C_h^{1/2}
        self.loc_xyz, _, _ = fibonacci_sphere_nodes(self.n_loc_nodes)
        dots = np.clip(self.loc_xyz @ self.loc_xyz.T, -1.0, 1.0)
        dist_km = np.arccos(dots) * (R_EARTH_M / 1000.0)
        c_h = math.sqrt(10.0 / 3.0) * self.L_h_km
        C_h = gaspari_cohn_5th(dist_km / max(c_h, 1.0))
        C_h = 0.5 * (C_h + C_h.T)
        evals_h, evecs_h = np.linalg.eigh(C_h)
        evals_h = np.maximum(evals_h, 0.0)
        self.C_h_sqrt = (evecs_h * np.sqrt(evals_h)[None, :]) @ evecs_h.T  # symmetric (n_loc, n_loc)

        # Vertical Gaspari-Cohn PSD square root C_v^{1/2}
        lev = np.arange(self.n_levels, dtype=np.float64)
        c_v = math.sqrt(10.0 / 3.0) * self.L_v_levels
        C_v = gaspari_cohn_5th(np.abs(lev[:, None] - lev[None, :]) / max(c_v, 0.5))
        C_v = 0.5 * (C_v + C_v.T)
        evals_v, evecs_v = np.linalg.eigh(C_v)
        evals_v = np.maximum(evals_v, 0.0)
        self.C_v_sqrt = (evecs_v * np.sqrt(evals_v)[None, :]) @ evecs_v.T  # symmetric (nz, nz)

        self.P_loc = _build_spherical_interp_csr(self.loc_xyz, mesh_xyz, k=4)
        self.control_size = self.n_members * self.n_levels * self.n_loc_nodes

    def forward(self, v_e: np.ndarray) -> Dict[str, np.ndarray]:
        v = np.asarray(v_e, dtype=np.float64).reshape(self.n_members, self.n_levels, self.n_loc_nodes)
        out = {
            "u": np.zeros((self.n_levels, self.n_cells), dtype=np.float64),
            "v": np.zeros((self.n_levels, self.n_cells), dtype=np.float64),
            "T": np.zeros((self.n_levels, self.n_cells), dtype=np.float64),
            "qv": np.zeros((self.n_levels, self.n_cells), dtype=np.float64),
            "p_sfc": np.zeros((self.n_cells,), dtype=np.float64),
        }
        PT = self.P_loc.T
        for m in range(self.n_members):
            # alpha_m_nodes = C_v^{1/2} @ v[m] @ C_h^{1/2}
            alpha_nodes = (self.C_v_sqrt @ v[m]) @ self.C_h_sqrt.T
            alpha_cells = alpha_nodes @ PT  # (nz, nC)
            for k in ("u", "v", "T", "qv"):
                out[k] += alpha_cells * self.perts[k][m]
            out["p_sfc"] += alpha_cells[0] * self.perts["p_sfc"][m]
        return out

    def adjoint(self, dx_bar: Mapping[str, np.ndarray]) -> np.ndarray:
        v_bar = np.zeros((self.n_members, self.n_levels, self.n_loc_nodes), dtype=np.float64)
        P = self.P_loc
        for m in range(self.n_members):
            alpha_cells_b = np.zeros((self.n_levels, self.n_cells), dtype=np.float64)
            for k in ("u", "v", "T", "qv"):
                alpha_cells_b += np.asarray(dx_bar[k], dtype=np.float64) * self.perts[k][m]
            alpha_cells_b[0] += np.asarray(dx_bar["p_sfc"], dtype=np.float64) * self.perts["p_sfc"][m]
            alpha_nodes_b = alpha_cells_b @ P
            v_bar[m] = (self.C_v_sqrt.T @ alpha_nodes_b) @ self.C_h_sqrt
        return v_bar.reshape(-1)


class GlobalHybridControlTransform:
    """Unified control transform ``v -> dx_phys -> dx_prog`` with exact transpose.

    Combines static ``BalancedSphericalB`` and optional flow-dependent
    ``HybridEnsembleB``:
      ``dx_phys = sqrt(1 - beta) * B_static^{1/2}(v_s) + sqrt(beta) * B_ens^{1/2}(v_e)``
    and maps physical increments ``(u, v, T, qv, p_sfc)`` to linearized MPAS
    prognostic increments ``(rho, rho_theta, rho_u, rho_w, scalars)`` around
    background ``prog_bg``.
    """

    def __init__(
        self,
        geom: MpasThermodynamicsGeometry,
        prog_bg: Mapping[str, np.ndarray],
        b_static: BalancedSphericalB,
        b_ens: Optional[HybridEnsembleB] = None,
        *,
        beta_ens: float = 0.5,
    ):
        self.geom = geom
        self.b_static = b_static
        self.b_ens = b_ens
        self.beta_ens = float(beta_ens) if b_ens is not None else 0.0
        if not (0.0 <= self.beta_ens <= 1.0):
            raise ValueError(f"beta_ens must be in [0, 1], got {self.beta_ens}")
        self.w_static = math.sqrt(1.0 - self.beta_ens)
        self.w_ens = math.sqrt(self.beta_ens)
        self.n_static = b_static.control_size
        self.n_ens = b_ens.control_size if b_ens is not None else 0
        self.total_size = self.n_static + self.n_ens

        # Precompute background thermodynamic linearization coefficients for phys -> prog
        self.prog_bg = {k: np.asarray(prog_bg[k], dtype=np.float64) for k in PROG_KEYS}
        rho_bg = np.maximum(self.prog_bg["rho"], 1e-6)
        rt_bg = np.maximum(self.prog_bg["rho_theta"], 1e-3)
        qv_bg = np.maximum(self.prog_bg["scalars"][0], 0.0)
        p_bg = P0_PA * (((R_D * rt_bg) / P0_PA) ** GAMMA)
        exner_bg = (p_bg / P0_PA) ** KAPPA
        coeff_bg = 1.0 + RV_OVER_RD * qv_bg
        T_bg = (rt_bg / (rho_bg * coeff_bg)) * exner_bg
        p_sfc_bg = p_bg[0] + 0.5 * GRAVITY * rho_bg[0] * (1.0 + qv_bg[0]) * geom.dz0

        self.rho_bg = rho_bg
        self.rt_bg = rt_bg
        self.qv_bg = qv_bg
        self.p_bg = p_bg
        self.T_bg = T_bg
        # Vertical pressure fraction p(k)/p_sfc for distributing surface pressure increment hydrostatically
        self.p_ratio = p_bg / np.maximum(p_sfc_bg[None, :], 100.0)

        # Edge geometry for cell-center (du, dv) -> edge normal drho_u
        self.rho_edge_bg = np.maximum(
            geom.w0_edge[None, :] * rho_bg[:, geom.c0_edge]
            + geom.w1_edge[None, :] * rho_bg[:, geom.c1_edge],
            1e-6,
        )
        self.cos_ae = np.cos(geom.angle_edge)
        self.sin_ae = np.sin(geom.angle_edge)

    def forward_phys(self, v: np.ndarray) -> Dict[str, np.ndarray]:
        """Map control vector ``v`` -> physical space increments ``(u, v, T, qv, p_sfc)``."""
        v = np.asarray(v, dtype=np.float64)
        dx = self.b_static.forward(v[: self.n_static])
        if self.w_static != 1.0:
            for k in dx:
                dx[k] = dx[k] * self.w_static
        if self.b_ens is not None and self.w_ens > 0.0:
            dx_e = self.b_ens.forward(v[self.n_static :])
            for k in dx:
                dx[k] = dx[k] + self.w_ens * dx_e[k]
        return dx

    def adjoint_phys(self, dx_bar: Mapping[str, np.ndarray]) -> np.ndarray:
        """Exact transpose of :meth:`forward_phys`."""
        out = np.empty(self.total_size, dtype=np.float64)
        out[: self.n_static] = self.w_static * self.b_static.adjoint(dx_bar)
        if self.b_ens is not None:
            out[self.n_static :] = self.w_ens * self.b_ens.adjoint(dx_bar)
        return out

    def phys_inc_to_prog_inc(self, dx_phys: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Exact linear map from physical increments ``(u, v, T, qv, p_sfc)`` to MPAS ``PROG_KEYS``."""
        g = self.geom
        dT = dx_phys["T"]
        dqv = dx_phys["qv"]
        dPs = dx_phys["p_sfc"]
        du = dx_phys["u"]
        dv = dx_phys["v"]

        # Hydrostatic scaled pressure increment dp = (p_bg / p_sfc_bg) * dPs
        dp = self.p_ratio * dPs[None, :]
        # Exact linearized EOS:
        #   dp / p = GAMMA * drt / rt  =>  drt = (rt / (GAMMA * p)) * dp
        #   rho = p / (R_D * T * (1 + rvord * qv))
        #   => drho / rho = dp/p - dT/T - (rvord / (1 + rvord * qv)) * dqv
        drt = (self.rt_bg / (GAMMA * self.p_bg)) * dp
        coeff = 1.0 + RV_OVER_RD * self.qv_bg
        drho = self.rho_bg * (dp / self.p_bg - dT / self.T_bg - (RV_OVER_RD / coeff) * dqv)

        # Cell-center (du, dv) -> edge normal momentum drho_u = rho_edge * (du_e cos + dv_e sin)
        du_e = g.w0_edge[None, :] * du[:, g.c0_edge] + g.w1_edge[None, :] * du[:, g.c1_edge]
        dv_e = g.w0_edge[None, :] * dv[:, g.c0_edge] + g.w1_edge[None, :] * dv[:, g.c1_edge]
        drho_u = self.rho_edge_bg * (du_e * self.cos_ae[None, :] + dv_e * self.sin_ae[None, :])

        drho_w = np.zeros_like(self.prog_bg["rho_w"])
        dscalars = np.zeros_like(self.prog_bg["scalars"])
        dscalars[0] = dqv

        return {
            "rho": drho,
            "rho_theta": drt,
            "rho_u": drho_u,
            "rho_w": drho_w,
            "scalars": dscalars,
        }

    def prog_cot_to_phys_inc_cot(self, xbar_prog: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Exact transpose adjoint of :meth:`phys_inc_to_prog_inc`."""
        g = self.geom
        drho_b = np.asarray(xbar_prog["rho"], dtype=np.float64)
        drt_b = np.asarray(xbar_prog["rho_theta"], dtype=np.float64)
        dru_b = np.asarray(xbar_prog["rho_u"], dtype=np.float64)
        dqv_b = np.asarray(xbar_prog["scalars"][0], dtype=np.float64).copy()

        coeff = 1.0 + RV_OVER_RD * self.qv_bg
        dp_b = drt_b * (self.rt_bg / (GAMMA * self.p_bg)) + drho_b * (self.rho_bg / self.p_bg)
        dPs_b = np.sum(dp_b * self.p_ratio, axis=0)
        dT_b = drho_b * (-self.rho_bg / self.T_bg)
        dqv_b = dqv_b + drho_b * (-self.rho_bg * RV_OVER_RD / coeff)

        du_e_b = dru_b * self.rho_edge_bg * self.cos_ae[None, :]
        dv_e_b = dru_b * self.rho_edge_bg * self.sin_ae[None, :]
        du_b = np.zeros((g.n_levels, g.n_cells), dtype=np.float64)
        dv_b = np.zeros((g.n_levels, g.n_cells), dtype=np.float64)
        np.add.at(du_b, (slice(None), g.c0_edge), du_e_b * g.w0_edge[None, :])
        np.add.at(du_b, (slice(None), g.c1_edge), du_e_b * g.w1_edge[None, :])
        np.add.at(dv_b, (slice(None), g.c0_edge), dv_e_b * g.w0_edge[None, :])
        np.add.at(dv_b, (slice(None), g.c1_edge), dv_e_b * g.w1_edge[None, :])

        return {"u": du_b, "v": dv_b, "T": dT_b, "qv": dqv_b, "p_sfc": dPs_b}

    def forward_prog_state(self, v: np.ndarray) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Map control vector ``v`` -> ``(x0_prog, dx_phys)`` with ``x0_prog = prog_bg + dx_prog``."""
        dx_phys = self.forward_phys(v)
        dx_prog = self.phys_inc_to_prog_inc(dx_phys)
        x0_prog = {k: self.prog_bg[k] + dx_prog[k] for k in PROG_KEYS}
        return x0_prog, dx_phys

    def adjoint_from_prog_cot(self, xbar_prog: Mapping[str, np.ndarray]) -> np.ndarray:
        """Exact transpose mapping ``dJo/dx0_prog`` -> ``dJo/dv``."""
        dx_phys_b = self.prog_cot_to_phys_inc_cot(xbar_prog)
        return self.adjoint_phys(dx_phys_b)
