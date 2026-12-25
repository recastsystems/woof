#!/usr/bin/env python3
"""GPU-Resident Nonlinear sqrt(q) Multi-Radar 4D-Var Solver (Pure FP32 sm_120 L-BFGS)
+ Exact Zero-Shock MPAS Analysis Insertion (Rv/Rd=461.6/287.0, TEMPO-Consistent QN)
+ WOOF-HEX-A hrrrv5 Forecast Wrapper."""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cupy as cp
import netCDF4 as nc
import numpy as np

from ...station_names import station_key
from ..fdcheck import direction as fd_direction
from ..fourdvar.true_spread import ScaledAverages
from ..surface_pressure import write_surface_pressure
from ..two_metre_record import write_two_metre_record
from ..window_steps import validate_observation_steps
from .checkpoints import reverse_states
from .mpas_4dvar_dyn_gpu import (
    Mpas4DVarTrajectory,
    MpasContinuityBalance,
    MpasGpuGeometry,
    MultiScaleMpasB,
)
from .multi_radar_obs_gpu import (
    AsosSlotObs,
    Mrms3DGridObs,
    RadarVrSlotObs,
    RadarZSlotObs,
    eval_asos_train_slot,
    eval_convective_core_dyn,
    eval_mrms_3d_grid_and_cloud_rh,
    eval_radar_vr_slot,
    eval_radar_z_slot,
    mixing_ratio,
    quiet_air_humidity,
    station_cells,
    station_on_model_ground,
)
from .tempo_refl_gpu import (
    Q_EPS_G,
    Q_EPS_R,
    Q_EPS_S,
    carried_moment,
    consistent_tempo_moments_from_q,
    ANALYSED_NUMBERS,
    ANALYSED_NUMBERS_ATTRIBUTE,
    file_volume_litres,
    HAIL_FROM,
    extract_bg_n0_rhog,
    forecast_hail_share,
    graupel_beside_hail,
    graupel_closure,
    q_to_s,
    s_to_q,
    tempo_refl_exact_2m,
    tempo_refl_fwd_adj_s,
)

RD = 287.0
CP = 1004.5
CV = CP - RD
RV = 461.6
RVORD = RV / RD  # 1.608362369337979 (exact MPAS Rv/Rd, never 0.608)
P0 = 1.0e5
RCP = RD / CP
GAMMA = CP / CV


def compute_qvs(temp_k: np.ndarray, pres_pa: np.ndarray) -> np.ndarray:
    """Bolton (1980) saturation mixing ratio wrt liquid/ice smoothly blended."""
    tc = np.clip(temp_k - 273.15, -80.0, 50.0)
    es_w = 611.2 * np.exp(17.67 * tc / (tc + 243.5))
    es_i = 611.2 * np.exp(21.875 * tc / (tc + 265.5))
    w_liq = np.clip((temp_k - 253.15) / 20.0, 0.0, 1.0)
    es = w_liq * es_w + (1.0 - w_liq) * es_i
    return np.clip(0.622 * es / np.maximum(100.0, pres_pa - es), 1.0e-6, 0.05)


def reconstruct_cell_uv_np(ds: nc.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    if "uReconstructZonal" in ds.variables and "uReconstructMeridional" in ds.variables:
        return (
            np.asarray(ds["uReconstructZonal"][0], dtype=np.float32),
            np.asarray(ds["uReconstructMeridional"][0], dtype=np.float32),
        )
    u = np.asarray(ds["u"][0], dtype=np.float64)
    eoc = np.asarray(ds["edgesOnCell"][:], dtype=np.int64) - 1
    neoc = np.asarray(ds["nEdgesOnCell"][:], dtype=np.int64)
    cr = np.asarray(ds["coeffs_reconstruct"][:], dtype=np.float64)
    lat = np.asarray(ds["latCell"][:], dtype=np.float64)
    lon = np.asarray(ds["lonCell"][:], dtype=np.float64)
    nc_n, nz = lat.shape[0], u.shape[1]
    ux = np.zeros((nc_n, nz), dtype=np.float64)
    uy = np.zeros((nc_n, nz), dtype=np.float64)
    uz = np.zeros((nc_n, nz), dtype=np.float64)
    for j in range(eoc.shape[1]):
        m = (j < neoc) & (eoc[:, j] >= 0)
        ei = np.where(m, eoc[:, j], 0)
        ue = u[ei] * m[:, None]
        ux += cr[:, j, 0:1] * ue
        uy += cr[:, j, 1:2] * ue
        uz += cr[:, j, 2:3] * ue
    slat, clat = np.sin(lat)[:, None], np.cos(lat)[:, None]
    slon, clon = np.sin(lon)[:, None], np.cos(lon)[:, None]
    return (
        (-slon * ux + clon * uy).astype(np.float32),
        (-slat * clon * ux - slat * slon * uy + clat * uz).astype(np.float32),
    )


@dataclass
class BackgroundStateGpu:
    u: cp.ndarray
    v: cp.ndarray
    w: cp.ndarray
    theta: cp.ndarray
    qv: cp.ndarray
    rho: cp.ndarray
    pres: cp.ndarray
    temp: cp.ndarray
    qvs: cp.ndarray
    exner_sfc: cp.ndarray
    dth_dz: cp.ndarray
    dqv_dz: cp.ndarray
    sr: cp.ndarray
    ss: cp.ndarray
    sg: cp.ndarray
    n0r: cp.ndarray
    n0g: cp.ndarray
    rhog: cp.ndarray
    n0r_np: np.ndarray
    n0g_np: np.ndarray
    rhog_np: np.ndarray
    hail: cp.ndarray                                     # share of graupel over 0.5 g/kg that the forecast takes for hail
    hail_np: np.ndarray
    z_bg_3d: cp.ndarray
    cloud_base: Optional[cp.ndarray] = None              # metres above ground where the lowest air saturates when lifted
    t2m: Optional[cp.ndarray] = None
    q2: Optional[cp.ndarray] = None
    u10: Optional[cp.ndarray] = None
    v10: Optional[cp.ndarray] = None


def load_bg_state_gpu(init_nc: Path, geom: MpasGpuGeometry) -> BackgroundStateGpu:
    from ..fourdvar.obs_and_b_gpu import lifting_level_agl
    with nc.Dataset(str(init_nc), "r") as ds:
        u_np, v_np = reconstruct_cell_uv_np(ds)
        if "w" in ds.variables:
            w_if = np.asarray(ds["w"][0], dtype=np.float32)
            w_np = 0.5 * (w_if[:, :-1] + w_if[:, 1:]) if w_if.shape[1] == geom.nVert + 1 else w_if
        else:
            w_np = np.zeros((geom.nCells, geom.nVert), dtype=np.float32)
        th_np = np.asarray(ds["theta"][0], dtype=np.float32)
        qv_np = np.maximum(1.0e-7, np.asarray(ds["qv"][0], dtype=np.float32))
        rho_np = np.maximum(0.02, np.asarray(ds["rho"][0], dtype=np.float32))
        qr_np = np.maximum(0.0, np.asarray(ds["qr"][0], dtype=np.float32)) if "qr" in ds.variables else np.zeros_like(th_np)
        qs_np = np.maximum(0.0, np.asarray(ds["qs"][0], dtype=np.float32)) if "qs" in ds.variables else np.zeros_like(th_np)
        qg_np = np.maximum(0.0, np.asarray(ds["qg"][0], dtype=np.float32)) if "qg" in ds.variables else np.zeros_like(th_np)
        nr_np = np.asarray(ds["nr"][0], dtype=np.float32) if "nr" in ds.variables else (
            np.asarray(ds["qnrain"][0], dtype=np.float32) if "qnrain" in ds.variables else None
        )
        ng_np = np.asarray(ds["ng"][0], dtype=np.float32) if "ng" in ds.variables else (
            np.asarray(ds["qngraupel"][0], dtype=np.float32) if "qngraupel" in ds.variables else None
        )
        qb_np = np.asarray(ds["volg"][0], dtype=np.float32) if "volg" in ds.variables else (
            np.asarray(ds["qvolg"][0], dtype=np.float32) if "qvolg" in ds.variables else None
        )
        if qb_np is not None:
            qb_np = qb_np * np.float32(file_volume_litres())
        qc_np = np.maximum(0.0, np.asarray(ds["qc"][0], dtype=np.float32)) if "qc" in ds.variables else np.zeros_like(th_np)
        t2m_np = np.asarray(ds["t2m"][0], dtype=np.float32) if "t2m" in ds.variables else None
        q2_np = np.asarray(ds["q2"][0], dtype=np.float32) if "q2" in ds.variables else None
        u10_np = np.asarray(ds["u10"][0], dtype=np.float32) if "u10" in ds.variables else None
        v10_np = np.asarray(ds["v10"][0], dtype=np.float32) if "v10" in ds.variables else None

    thm = th_np.astype(np.float64) * (1.0 + RVORD * qv_np.astype(np.float64))
    pres_np = (P0 * np.power(np.maximum(1e-6, RD * rho_np.astype(np.float64) * thm / P0), GAMMA)).astype(np.float32)
    exner = np.power(np.maximum(100.0, pres_np) / P0, RCP).astype(np.float32)
    temp_np = (th_np * exner).astype(np.float32)
    qvs_np = compute_qvs(temp_np, pres_np).astype(np.float32)

    # Smooth background vertical gradients for 4D-Var buoyancy/moisture advection
    z_m = geom.z_mid_np
    dth_dz = np.zeros_like(th_np)
    dqv_dz = np.zeros_like(qv_np)
    dth_dz[:, 1:-1] = (th_np[:, 2:] - th_np[:, :-2]) / np.maximum(20.0, z_m[:, 2:] - z_m[:, :-2])
    dth_dz[:, 0] = (th_np[:, 1] - th_np[:, 0]) / np.maximum(20.0, z_m[:, 1] - z_m[:, 0])
    dth_dz[:, -1] = (th_np[:, -1] - th_np[:, -2]) / np.maximum(20.0, z_m[:, -1] - z_m[:, -2])
    dth_dz = np.clip(dth_dz, 0.0, 0.015).astype(np.float32)

    dqv_dz[:, 1:-1] = (qv_np[:, 2:] - qv_np[:, :-2]) / np.maximum(20.0, z_m[:, 2:] - z_m[:, :-2])
    dqv_dz[:, 0] = (qv_np[:, 1] - qv_np[:, 0]) / np.maximum(20.0, z_m[:, 1] - z_m[:, 0])
    dqv_dz[:, -1] = (qv_np[:, -1] - qv_np[:, -2]) / np.maximum(20.0, z_m[:, -1] - z_m[:, -2])
    dqv_dz = np.clip(dqv_dz, -6.0e-6, 2.0e-6).astype(np.float32)

    # the forecast's own graupel keeps its values cell by cell, hail split off as the forecast does; what an analysis adds
    # elsewhere gets the medians of it
    if ng_np is not None and qb_np is not None:
        state = (qg_np, ng_np, qb_np, rho_np, qr_np, qc_np, qv_np, temp_np, pres_np)
        added, share_np = graupel_closure(*state), forecast_hail_share(*state)
        beside = graupel_beside_hail(*state[:4], share_np)
        hail_np = np.where(qg_np > HAIL_FROM, share_np, np.float32(added.hail))
        n0r_np, n0g_np, rhog_np = extract_bg_n0_rhog(qr_np, nr_np, *beside, rho_np, added)
    else:
        hail_np = np.zeros_like(qg_np)
        n0r_np, n0g_np, rhog_np = extract_bg_n0_rhog(qr_np, nr_np, qg_np, ng_np, qb_np, rho_np)
    hail_g = cp.asarray(hail_np)
    qr_g, qs_g, qg_g = cp.asarray(qr_np), cp.asarray(qs_np), cp.asarray(qg_np)
    sr_g, ss_g, sg_g = q_to_s(qr_g, qs_g, qg_g)
    rho_g, temp_g = cp.asarray(rho_np), cp.asarray(temp_np)
    n0r_g, n0g_g, rhog_g = cp.asarray(n0r_np), cp.asarray(n0g_np), cp.asarray(rhog_np)
    z_bg_3d, _, _, _ = tempo_refl_fwd_adj_s(sr_g, ss_g, sg_g, rho_g, temp_g, n0r_g, n0g_g, rhog_g, None, z_floor=1.0, hail_share=hail_g)

    return BackgroundStateGpu(
        u=cp.asarray(u_np), v=cp.asarray(v_np), w=cp.asarray(w_np),
        theta=cp.asarray(th_np), qv=cp.asarray(qv_np),
        rho=rho_g, pres=cp.asarray(pres_np), temp=temp_g, qvs=cp.asarray(qvs_np),
        exner_sfc=cp.asarray(exner[:, 0].copy()),
        dth_dz=cp.asarray(dth_dz), dqv_dz=cp.asarray(dqv_dz),
        sr=sr_g, ss=ss_g, sg=sg_g,
        n0r=n0r_g, n0g=n0g_g, rhog=rhog_g,
        n0r_np=n0r_np, n0g_np=n0g_np, rhog_np=rhog_np, hail=hail_g, hail_np=hail_np,
        z_bg_3d=z_bg_3d,
        cloud_base=cp.asarray(lifting_level_agl(init_nc).astype(np.float32)),
        t2m=cp.asarray(t2m_np) if t2m_np is not None else None,
        q2=cp.asarray(q2_np) if q2_np is not None else None,
        u10=cp.asarray(u10_np) if u10_np is not None else None,
        v10=cp.asarray(v10_np) if v10_np is not None else None,
    )


@dataclass
class NL4DVarConfig:
    n_steps: int = 15              # 15 steps x 60s? No, use 30 steps x 30s = 15 min (or 18 steps x 30s = 9 min)
    dt_sec: float = 30.0
    max_iters: int = 25
    lbfgs_m: int = 8
    # Prior standard deviations (background error B diag)
    sigma_u: float = 2.8
    sigma_v: float = 2.8
    sigma_w: float = 1.0
    sigma_th: float = 1.4
    sigma_qv: float = 0.0020
    sigma_sr: float = 0.026
    sigma_ss: float = 0.022
    sigma_sg: float = 0.028
    # Cross-variable balance
    cont_scale: float = 0.35       # div(du, dv) -> dw continuity coupling
    c_lh_th: float = 18.0          # latent heating K per unit ds_hyd in mid-level cores (ds=0.03 -> +0.54 K)
    c_lh_w: float = 22.0           # convective updraft m/s per unit ds_hyd in cores (ds=0.03 -> +0.66 m/s)
    # Multi-scale B^{1/2}
    scales_dyn: Tuple[Tuple[float, int, int], ...] = ((0.35, 3, 1), (0.35, 12, 2), (0.30, 56, 3))
    scales_hyd: Tuple[Tuple[float, int, int], ...] = ((0.60, 2, 1), (0.30, 6, 1), (0.10, 18, 2))
    # Observation weights & errors
    w_nexrad_z: float = 0.30
    w_nexrad_vr: float = 0.85
    w_mrms_z: float = 0.55
    w_mrms_comp: float = 3.5
    w_cloud_rh: float = 0.60
    w_core_dyn: float = 0.0
    w_up_scale: float = 3.5
    th_buoy_scale: float = 1.0
    w_asos: float = 25.0
    sigma_z_echo: float = 3.0
    sigma_z_clear: float = 2.6
    sigma_rh_cloud: float = 0.10
    sigma_rh_clear: float = 0.08
    huber_z: float = 3.5
    huber_vr: float = 3.0
    # Regularization & decoupled stage toggles
    jb_weight: float = 1.0
    freeze_dyn: bool = False
    freeze_hyd: bool = False
    nexrad_only_grid: bool = True


def _sigmoid_cp(x: cp.ndarray) -> cp.ndarray:
    return np.float32(1.0) / (np.float32(1.0) + cp.exp(-cp.clip(x, np.float32(-20.0), np.float32(20.0))))


def solve_nl4dvar_window(
    geom: MpasGpuGeometry,
    bg: BackgroundStateGpu,
    z_slots: List[Optional[RadarZSlotObs]],
    vr_slots: List[Optional[RadarVrSlotObs]],
    slot_step_indices: List[int],
    mrms_end: Optional[Mrms3DGridObs],
    asos_train: Optional[AsosSlotObs],
    cfg: NL4DVarConfig,
    verify_grad: bool = False,
    *,
    checkpoint_stride: int = 1,
    check_direction: cp.ndarray | None = None,
    check_steps: tuple[float, ...] = (1.e-2, 1.e-3, 1.e-4, 1.e-5, 1.e-6),
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Run GPU-Resident Nonlinear sqrt(q) Multi-Radar 4D-Var (L-BFGS + exact reverse adjoint).
    Experimental: pass a flat check_direction in control units to check
    the full cost at the zero control before optimization. Step sizes
    multiply this direction without normalization. The existing verify_grad
    check uses a random control and direction when no direction is given.

    Experimental checkpoint_stride > 1 trades recomputation for lower
    memory use. By default each forward state is stored.

    Returns:
      - analysis_t_beg: dict of 3D numpy arrays at t_beg (u, v, w, theta, qv, qr, qs, qg)
      - diagnostics: cost history, timing, gradient verification, increment stats
    """
    if not len(z_slots) == len(vr_slots) == len(slot_step_indices):
        raise ValueError("radar slot lists and observation steps must have equal lengths")
    validate_observation_steps(slot_step_indices, cfg.n_steps)
    t_start = time.time()
    nC, nV = geom.nCells, geom.nVert
    shape = (nC, nV)

    # winds, warmth and vapour: the named spread is the spread (an average alone leaves 0.07 of it, 0.16 for vapour)
    B_dyn, B_qv = MultiScaleMpasB(geom, scales=cfg.scales_dyn), MultiScaleMpasB(geom, scales=((0.60, 2, 1), (0.40, 8, 1)))
    if not cfg.freeze_dyn:
        B_dyn, B_qv = ScaledAverages(B_dyn), ScaledAverages(B_qv)
    B_hyd = MultiScaleMpasB(geom, scales=cfg.scales_hyd)
    cont = MpasContinuityBalance(geom, scale=cfg.cont_scale)
    traj = Mpas4DVarTrajectory(geom, dt=cfg.dt_sec)

    # Physical vertical & temperature prior masks (fixed during inner loop)
    # Microphysical phase masks: newly initiated hydrometeors obey freezing-level masks,
    # while any pre-existing background hydrometeor (e.g. falling snow/graupel in 2-4 km melting layer)
    # always remains removable so false-alarm storms can be cleanly wiped to 0 dBZ.
    w_rain = cp.maximum(
        _sigmoid_cp((bg.temp - np.float32(271.5)) / np.float32(1.8)),
        (bg.sr > np.float32(math.sqrt(Q_EPS_R + 2.0e-6))).astype(cp.float32),
    )
    w_snow = cp.maximum(
        _sigmoid_cp((np.float32(273.0) - bg.temp) / np.float32(1.2)),
        (bg.ss > np.float32(math.sqrt(Q_EPS_S + 2.0e-6))).astype(cp.float32),
    )
    _conv_gate_col = None
    if mrms_end is not None:
        _hi_m = (geom.z_agl >= 5500.0) & (mrms_end.valid_mask > 0.5)
        _z_hi = cp.max(cp.where(_hi_m, mrms_end.z_obs_3d, np.float32(0.0)), axis=1)
        _cg = cp.asarray(np.where(np.isfinite(mrms_end.comp_obs_2d), mrms_end.comp_obs_2d, 0.0).astype(np.float32))
        _conv_gate_col = cp.maximum(
            _sigmoid_cp((_z_hi - np.float32(30.0)) / np.float32(3.5)),
            _sigmoid_cp((_cg - np.float32(44.0)) / np.float32(2.5)),
        )
        _graup_new = _sigmoid_cp((np.float32(274.5) - bg.temp) / np.float32(1.5)) * _sigmoid_cp((geom.z_agl - np.float32(1400.0)) / np.float32(450.0)) * (np.float32(0.15) + np.float32(0.85) * _conv_gate_col[:, None])
    else:
        _graup_new = _sigmoid_cp((np.float32(274.5) - bg.temp) / np.float32(1.5)) * _sigmoid_cp((geom.z_agl - np.float32(1400.0)) / np.float32(450.0))
    w_graup = cp.maximum(
        _graup_new,
        (bg.sg > np.float32(math.sqrt(Q_EPS_G + 2.0e-6))).astype(cp.float32),
    )
    # Suppress hydrometeors above 15.5 km or at ground level k=0
    w_hyd_z = _sigmoid_cp((np.float32(15000.0) - geom.z_agl) / np.float32(1000.0))
    # Core latent-heating / updraft balance mask (1.5 km .. 9.5 km AGL, zero in BL)
    w_core = _sigmoid_cp((geom.z_agl - np.float32(1500.0)) / np.float32(450.0)) * _sigmoid_cp((np.float32(9500.0) - geom.z_agl) / np.float32(1000.0))
    # Taper top of model (above 15 km) for all increments
    w_top = _sigmoid_cp((np.float32(16000.0) - geom.z_agl) / np.float32(1500.0))
    # Taper moisture prior by saturation mixing ratio aloft so stratospheric qv stays clean
    w_qv_z = cp.minimum(np.float32(1.0), bg.qvs / np.float32(0.008)) * w_top

    sig_u = (np.float32(0.0) if cfg.freeze_dyn else np.float32(cfg.sigma_u)) * w_top
    sig_v = (np.float32(0.0) if cfg.freeze_dyn else np.float32(cfg.sigma_v)) * w_top
    sig_w = (np.float32(0.0) if cfg.freeze_dyn else np.float32(cfg.sigma_w)) * w_top * _sigmoid_cp((geom.z_agl - np.float32(300.0)) / np.float32(200.0))
    if _conv_gate_col is not None:
        sig_w = sig_w * (np.float32(0.20) + np.float32(0.80) * _conv_gate_col)[:, None]
    sig_th = (np.float32(0.0) if cfg.freeze_dyn else np.float32(cfg.sigma_th)) * w_top
    sig_qv = (np.float32(0.0) if cfg.freeze_dyn else np.float32(cfg.sigma_qv)) * w_qv_z
    sig_sr = (np.float32(0.0) if cfg.freeze_hyd else np.float32(cfg.sigma_sr)) * w_rain * w_hyd_z
    _ss_boost = (np.float32(1.0) + np.float32(1.0) * (np.float32(1.0) - _conv_gate_col[:, None])) if _conv_gate_col is not None else np.float32(1.0)
    sig_ss = (np.float32(0.0) if cfg.freeze_hyd else np.float32(cfg.sigma_ss)) * _ss_boost * w_snow * w_hyd_z
    sig_sg = (np.float32(0.0) if cfg.freeze_hyd else np.float32(cfg.sigma_sg)) * w_graup * w_hyd_z

    sr_min = np.float32(math.sqrt(Q_EPS_R))
    ss_min = np.float32(math.sqrt(Q_EPS_S))
    sg_min = np.float32(math.sqrt(Q_EPS_G))

    # Map step index -> list of slot indices
    step_to_slots: Dict[int, List[int]] = {}
    for s_idx, step_i in enumerate(slot_step_indices):
        step_to_slots.setdefault(int(step_i), []).append(s_idx)

    def unpack_v(v_flat: cp.ndarray) -> Tuple[cp.ndarray, ...]:
        v8 = v_flat.reshape((8, nC, nV))
        return tuple(v8[k] for k in range(8))

    def control_to_dx(v_flat: cp.ndarray) -> Tuple[cp.ndarray, ...]:
        vu, vv, vw, vth, vqv, vsr, vss, vsg = unpack_v(v_flat)
        du = sig_u * B_dyn.apply_sqrt(vu)
        dv = sig_v * B_dyn.apply_sqrt(vv)
        dw_u = sig_w * B_dyn.apply_sqrt(vw)
        dth_u = sig_th * B_dyn.apply_sqrt(vth)
        dqv = sig_qv * B_qv.apply_sqrt(vqv)
        dsr = sig_sr * B_hyd.apply_sqrt(vsr)
        dss = sig_ss * B_hyd.apply_sqrt(vss)
        dsg = sig_sg * B_hyd.apply_sqrt(vsg)

        # Cross-variable dynamical/physical balance (exact linear operator)
        ds_tot = dsr + dss + dsg
        dw_bal = cont.fwd(du, dv, bg.rho) if cfg.cont_scale > 0.0 else cp.zeros_like(du)
        dw = dw_u + dw_bal + (np.float32(cfg.c_lh_w) * w_core) * ds_tot
        dth = dth_u + (np.float32(cfg.c_lh_th) * w_core) * ds_tot
        return du, dv, dw, dth, dqv, dsr, dss, dsg

    def adj_dx_to_v(adj_dx: Tuple[cp.ndarray, ...]) -> cp.ndarray:
        adu, adv, adw, adth, adqv, adsr, adss, adsg = [a.copy() for a in adj_dx]
        # Transpose of cross-variable balance
        ads_from_lh = (np.float32(cfg.c_lh_th) * w_core) * adth + (np.float32(cfg.c_lh_w) * w_core) * adw
        adsr += ads_from_lh
        adss += ads_from_lh
        adsg += ads_from_lh
        if cfg.cont_scale > 0.0:
            cont.adj(adw, bg.rho, adu, adv)

        # Transpose of Sigma * B^{1/2} (B^{1/2} without its factor is strictly self-adjoint)
        out = cp.empty((8, nC, nV), dtype=cp.float32)
        out[0] = B_dyn.apply_sqrt_t(sig_u * adu)
        out[1] = B_dyn.apply_sqrt_t(sig_v * adv)
        out[2] = B_dyn.apply_sqrt_t(sig_w * adw)
        out[3] = B_dyn.apply_sqrt_t(sig_th * adth)
        out[4] = B_qv.apply_sqrt_t(sig_qv * adqv)
        B_hyd.apply_sqrt(sig_sr * adsr, out=out[5])
        B_hyd.apply_sqrt(sig_ss * adss, out=out[6])
        B_hyd.apply_sqrt(sig_sg * adsg, out=out[7])
        return out.ravel()

    last_breakdown: Dict[str, float] = {}

    rh_around = quiet_air_humidity(mrms_end, bg.qv / cp.maximum(np.float32(1.0e-5), bg.qvs), bg.z_bg_3d) if (
        mrms_end is not None and cfg.w_cloud_rh > 0.0) else None

    def eval_cost_and_grad(v_flat: cp.ndarray) -> Tuple[float, cp.ndarray]:
        nonlocal last_breakdown
        # Background cost Jb = 0.5 * jb_w * ||v||^2
        jb = 0.5 * cfg.jb_weight * float(cp.sum(v_flat.astype(cp.float64) ** 2).get())
        du, dv, dw, dth, dqv, dsr, dss, dsg = control_to_dx(v_flat)

        # Initial 4D state at step 0 (t_beg) with smooth floor on sr, ss, sg
        sr_raw = bg.sr + dsr
        ss_raw = bg.ss + dss
        sg_raw = bg.sg + dsg
        m_sr = (sr_raw >= sr_min).astype(cp.float32)
        m_ss = (ss_raw >= ss_min).astype(cp.float32)
        m_sg = (sg_raw >= sg_min).astype(cp.float32)
        st0 = (
            bg.u + du, bg.v + dv, bg.w + dw,
            dth, dqv,
            cp.maximum(sr_min, sr_raw),
            cp.maximum(ss_min, ss_raw),
            cp.maximum(sg_min, sg_raw),
        )
        roots0 = st0[5:]                                   # the control moves the roots; the model carries the water itself
        st0 = (*st0[:5], *(s * s for s in roots0))
        floors = (np.float32(Q_EPS_R), np.float32(Q_EPS_S), np.float32(Q_EPS_G))

        def advance(state):
            return traj.step_fwd(state, bg.theta, bg.dth_dz, bg.dqv_dz, wind_bg=(bg.u, bg.v))

        # Reverse adjoint sweep accumulating observation forcing at each step.
        adj = tuple(cp.zeros(shape, dtype=cp.float32) for _ in range(8))
        jo_z = 0.0
        jo_vr = 0.0
        jo_mrms_z = 0.0
        jo_rh = 0.0
        jo_asos = 0.0

        for step_i, st, prior in reverse_states(st0, advance, cfg.n_steps, checkpoint_stride):
            u_s, v_s, w_s, dth_s, dqv_s, *water = st
            au, av, aw, ath, aqv, *a_water = adj
            read = step_i in step_to_slots or step_i == cfg.n_steps
            if step_i == 0:                                # from here on the adjoint is that of the roots
                sr_s, ss_s, sg_s = roots0
                asr, ass, asg = (np.float32(2.0) * s * a for s, a in zip(roots0, a_water))
            elif read:                                     # the reports read the roots, floored as at the start
                sr_s, ss_s, sg_s = (cp.sqrt(cp.maximum(q, f)) for q, f in zip(water, floors))
                asr, ass, asg = (cp.zeros(shape, dtype=cp.float32) for _ in range(3))

            # 1) Multi-radar 3D NEXRAD Z & Vr slots matching this step
            for s_idx in step_to_slots.get(step_i, ()):
                zs = z_slots[s_idx]
                if zs is not None and cfg.w_nexrad_z > 0.0:
                    jo_z += eval_radar_z_slot(
                        zs, sr_s, ss_s, sg_s, bg.rho, bg.temp, bg.n0r, bg.n0g, bg.rhog,
                        asr, ass, asg, huber_delta=cfg.huber_z, hail_share=bg.hail,
                    )
                vrs = vr_slots[s_idx]
                if vrs is not None and cfg.w_nexrad_vr > 0.0:
                    jo_vr += eval_radar_vr_slot(
                        vrs, u_s, v_s, w_s, au, av, aw, huber_delta=cfg.huber_vr,
                    )

            # 2) At t_end (step == n_steps): dense 33-level 3D MRMS + 2D composite + in-cloud RH + core dyn + training ASOS
            if step_i == cfg.n_steps:
                if mrms_end is not None and (cfg.w_mrms_z > 0.0 or cfg.w_mrms_comp > 0.0 or cfg.w_cloud_rh > 0.0):
                    lz, lrh = eval_mrms_3d_grid_and_cloud_rh(
                        mrms_end, sr_s, ss_s, sg_s,
                        bg.qv + dqv_s, bg.qvs, bg.rho, bg.temp, geom.z_agl,
                        bg.n0r, bg.n0g, bg.rhog, bg.z_bg_3d,
                        asr, ass, asg, aqv,
                        sigma_z_echo=cfg.sigma_z_echo, sigma_z_clear=cfg.sigma_z_clear,
                        w_mrms_z=cfg.w_mrms_z, w_mrms_comp=cfg.w_mrms_comp, w_cloud_rh=cfg.w_cloud_rh,
                        sigma_rh_cloud=cfg.sigma_rh_cloud, sigma_rh_clear=cfg.sigma_rh_clear,
                        huber_delta=cfg.huber_z, hail_share=bg.hail, w_bg=bg.w, cloud_base_agl=bg.cloud_base,
                        rh_around=rh_around,
                    )
                    jo_mrms_z += lz
                    jo_rh += lrh
                if mrms_end is not None and cfg.w_core_dyn > 0.0:
                    jo_rh += eval_convective_core_dyn(
                        mrms_end, w_s, dth_s, geom.z_agl, bg.z_bg_3d, aw, ath,
                        w_core_dyn=cfg.w_core_dyn, w_up_scale=cfg.w_up_scale, th_buoy_scale=cfg.th_buoy_scale,
                    )
                if asos_train is not None and cfg.w_asos > 0.0:
                    jo_asos += eval_asos_train_slot(
                        asos_train, u_s, v_s, dth_s, dqv_s, bg.theta, bg.qv, bg.exner_sfc,
                        au, av, ath, aqv, w_asos=cfg.w_asos,
                        t2m_bg=bg.t2m, q2_bg=bg.q2, u10_bg=bg.u10, v10_bg=bg.v10,
                        u_bg_0=bg.u[:, 0], v_bg_0=bg.v[:, 0],
                    )

            if step_i == 0:
                adj = (au, av, aw, ath, aqv, asr, ass, asg)
            else:
                if read:
                    a_water = [a + (q >= f) * g / (np.float32(2.0) * s) for a, q, f, g, s in
                               zip(a_water, water, floors, (asr, ass, asg), (sr_s, ss_s, sg_s))]
                adj = (au, av, aw, ath, aqv, *a_water)
                adj = traj.step_adj(prior, adj, bg.theta, bg.dth_dz, bg.dqv_dz)

        # Adjoint through floor clamp on sr0, ss0, sg0
        adj_dx = (adj[0], adj[1], adj[2], adj[3], adj[4], adj[5] * m_sr, adj[6] * m_ss, adj[7] * m_sg)
        grad_v = np.float32(cfg.jb_weight) * v_flat + adj_dx_to_v(adj_dx)
        j_tot = jb + jo_z + jo_vr + jo_mrms_z + jo_rh + jo_asos
        if cfg.nexrad_only_grid:
            last_breakdown = {
                "J": j_tot, "Jb": jb, "Jo_nexrad_z": jo_z, "Jo_nexrad_vr": jo_vr,
                "Jo_gridded_nexrad_z": jo_mrms_z, "Jo_mrms_z": 0.0,
                "Jo_cloud_rh": jo_rh, "Jo_asos": jo_asos,
            }
        else:
            last_breakdown = {
                "J": j_tot, "Jb": jb, "Jo_nexrad_z": jo_z, "Jo_nexrad_vr": jo_vr,
                "Jo_gridded_nexrad_z": 0.0, "Jo_mrms_z": jo_mrms_z,
                "Jo_cloud_rh": jo_rh, "Jo_asos": jo_asos,
            }
        return j_tot, grad_v

    # Optional end-to-end finite-difference gradient check
    grad_check = None
    if check_direction is not None:
        direction = cp.asarray(check_direction, dtype=cp.float32)
        if direction.shape != (8 * nC * nV,) or not bool(cp.isfinite(direction).all() & direction.any()):
            raise ValueError("check_direction must be a finite nonzero flat control vector")
        if not check_steps or any(not math.isfinite(h) or h <= 0 for h in check_steps):
            raise ValueError("check_steps must be finite and positive")
        f0, g0 = eval_cost_and_grad(cp.zeros_like(direction))
        ad = float(cp.sum(g0.astype(cp.float64) * direction.astype(cp.float64)))
        del g0
        samples = []
        for h in check_steps:
            fp = eval_cost_and_grad(np.float32(h) * direction)[0]
            fm = eval_cost_and_grad(np.float32(-h) * direction)[0]
            row = fd_direction(ad, fp, fm, h)              # fp == fm judges nothing: rel_err None
            samples.append(dict(step=float(h), plus=fp, minus=fm, fd_dir=row["fd"], judged=row["judged"],
                                remainder=abs(fp - f0 - h * ad), rel_err=row["relative"]))
        grad_check = dict(cost=f0, ad_dir=ad, samples=samples)
    elif verify_grad:
        rng = np.random.default_rng(7)
        v_t = cp.asarray(rng.normal(0.0, 0.05, 8 * nC * nV), dtype=cp.float32)
        d_t = cp.asarray(rng.normal(0.0, 1.0, 8 * nC * nV), dtype=cp.float32)
        d_t /= cp.linalg.norm(d_t)
        f0, g0 = eval_cost_and_grad(v_t)
        ad_dir = float(cp.sum(g0.astype(cp.float64) * d_t.astype(cp.float64)).get())
        eps = 1.0e-2
        fp, _ = eval_cost_and_grad(v_t + np.float32(eps) * d_t)
        fm, _ = eval_cost_and_grad(v_t - np.float32(eps) * d_t)
        row = fd_direction(ad_dir, fp, fm, eps)
        grad_check = {
            "ad_dir": ad_dir, "fd_dir": row["fd"], "judged": row["judged"],
            "rel_err": None if not row["judged"] else abs(ad_dir - row["fd"]) / max(1e-12, abs(row["fd"])),
        }

    # --- 100% GPU-Resident L-BFGS Optimizer with Armijo Backtracking ---
    v = cp.zeros(8 * nC * nV, dtype=cp.float32)
    f_cur, g_cur = eval_cost_and_grad(v)
    j0_breakdown = dict(last_breakdown)
    gnorm0 = float(cp.linalg.norm(g_cur.astype(cp.float64)).get())
    history_s: List[cp.ndarray] = []
    history_y: List[cp.ndarray] = []
    history_rho: List[float] = []
    j_hist = [f_cur]

    for it in range(cfg.max_iters):
        gnorm = float(cp.linalg.norm(g_cur.astype(cp.float64)).get())
        if gnorm <= 1e-4 * max(1.0, gnorm0):
            break

        # L-BFGS two-loop recursion on GPU
        q = g_cur.copy()
        alphas: List[float] = []
        for s_k, y_k, rho_k in zip(reversed(history_s), reversed(history_y), reversed(history_rho)):
            a_k = rho_k * float(cp.sum(s_k.astype(cp.float64) * q.astype(cp.float64)).get())
            alphas.append(a_k)
            q -= np.float32(a_k) * y_k

        if history_s:
            sy = float(cp.sum(history_s[-1].astype(cp.float64) * history_y[-1].astype(cp.float64)).get())
            yy = float(cp.sum(history_y[-1].astype(cp.float64) ** 2).get())
            gamma_h = sy / max(1e-20, yy)
        else:
            # First step: dimension-independent max-norm scaling (0.4 sigma max initial step)
            gmax = float(cp.max(cp.abs(g_cur)).get())
            gamma_h = 0.40 / max(1.0e-6, gmax)
        r = np.float32(gamma_h) * q

        for s_k, y_k, rho_k, a_k in zip(history_s, history_y, history_rho, reversed(alphas)):
            b_k = rho_k * float(cp.sum(y_k.astype(cp.float64) * r.astype(cp.float64)).get())
            r += np.float32(a_k - b_k) * s_k

        p_dir = -r
        dg = float(cp.sum(g_cur.astype(cp.float64) * p_dir.astype(cp.float64)).get())
        if dg >= 0.0:
            # Reset L-BFGS memory if non-descent due to FP32 noise
            history_s.clear(); history_y.clear(); history_rho.clear()
            gmax = float(cp.max(cp.abs(g_cur)).get())
            p_dir = -g_cur * np.float32(0.30 / max(1.0e-6, gmax))
            dg = float(cp.sum(g_cur.astype(cp.float64) * p_dir.astype(cp.float64)).get())

        # Armijo backtracking line search (with cap on single-step max |dv| <= 3.0 for stability)
        pmax = float(cp.max(cp.abs(p_dir)).get())
        step = min(1.0, 3.0 / max(1.0e-6, pmax))
        accepted = False
        f_new = f_cur
        g_new = g_cur
        v_new = v
        for _ls in range(8):
            v_try = v + np.float32(step) * p_dir
            f_try, g_try = eval_cost_and_grad(v_try)
            if math.isfinite(f_try) and f_try <= f_cur + 1e-4 * step * dg:
                v_new, f_new, g_new = v_try, f_try, g_try
                accepted = True
                break
            step *= 0.45

        if not accepted:
            if history_s:
                history_s.clear(); history_y.clear(); history_rho.clear()
                continue
            break

        s_vec = v_new - v
        y_vec = g_new - g_cur
        sy = float(cp.sum(s_vec.astype(cp.float64) * y_vec.astype(cp.float64)).get())
        if sy > 1e-12:
            if len(history_s) >= cfg.lbfgs_m:
                history_s.pop(0); history_y.pop(0); history_rho.pop(0)
            history_s.append(s_vec)
            history_y.append(y_vec)
            history_rho.append(1.0 / sy)

        v, f_cur, g_cur = v_new, f_new, g_new
        j_hist.append(f_cur)

    # Extract final analysis state at t_beg and physical increments.
    du, dv, dw, dth, dqv, dsr, dss, dsg = control_to_dx(v)
    sr_a = cp.maximum(sr_min, bg.sr + dsr)
    ss_a = cp.maximum(ss_min, bg.ss + dss)
    sg_a = cp.maximum(sg_min, bg.sg + dsg)
    qr_a, qs_a, qg_a = s_to_q(sr_a, ss_a, sg_a)
    qr_b, qs_b, qg_b = s_to_q(bg.sr, bg.ss, bg.sg)

    analysis_t_beg = {
        "du": cp.asnumpy(du),
        "dv": cp.asnumpy(dv),
        "dw": cp.asnumpy(dw),
        "dtheta": cp.asnumpy(dth),
        "dqv": cp.asnumpy(dqv),
        "qr": cp.asnumpy(qr_a),
        "qs": cp.asnumpy(qs_a),
        "qg": cp.asnumpy(qg_a),
        "dqr": cp.asnumpy(qr_a - qr_b),
        "dqs": cp.asnumpy(qs_a - qs_b),
        "dqg": cp.asnumpy(qg_a - qg_b),
    }

    j_end_breakdown = dict(last_breakdown)
    j0_val = j_hist[0]
    je_val = j_hist[-1]
    diag = {
        "n_iters": len(j_hist) - 1,
        "wall_sec": round(time.time() - t_start, 2),
        "J0": round(j0_val, 2),
        "J_end": round(je_val, 2),
        "J_reduction_pct": round(100.0 * (j0_val - je_val) / max(1e-9, j0_val), 2),
        "J0_breakdown": {k: round(float(val), 2) for k, val in j0_breakdown.items()},
        "J_end_breakdown": {k: round(float(val), 2) for k, val in j_end_breakdown.items()},
        "du_rms_ms": round(float(np.sqrt(np.mean(analysis_t_beg["du"] ** 2))), 4),
        "dv_rms_ms": round(float(np.sqrt(np.mean(analysis_t_beg["dv"] ** 2))), 4),
        "dw_rms_ms": round(float(np.sqrt(np.mean(analysis_t_beg["dw"] ** 2))), 4),
        "dw_max_ms": round(float(np.max(np.abs(analysis_t_beg["dw"]))), 3),
        "dtheta_rms_K": round(float(np.sqrt(np.mean(analysis_t_beg["dtheta"] ** 2))), 4),
        "dqv_rms_gkg": round(float(np.sqrt(np.mean(analysis_t_beg["dqv"] ** 2)) * 1000.0), 4),
        "dqr_rms_gkg": round(float(np.sqrt(np.mean(analysis_t_beg["dqr"] ** 2)) * 1000.0), 5),
        "dqs_rms_gkg": round(float(np.sqrt(np.mean(analysis_t_beg["dqs"] ** 2)) * 1000.0), 5),
        "dqg_rms_gkg": round(float(np.sqrt(np.mean(analysis_t_beg["dqg"] ** 2)) * 1000.0), 5),
        "grad_check": grad_check,
    }
    return analysis_t_beg, diag


WRITER_LIMITS = dict(w_ms=(-10.0, 10.5), qr=0.0036, qs=0.0024, qg=0.0036)


def held(old: np.ndarray, change: np.ndarray, low: float, high: float) -> np.ndarray:
    """``old`` + ``change``, the change stopped at the limits. What the forecast already holds beyond a limit stays: laid on
    the sum, the limits took 3 to 15 % of the rain and 6 to 30 % of the strong upward flow of seven forecasts at a write
    that had nothing to change."""
    return np.clip(old + change, np.minimum(low, old), np.maximum(high, old))


def write_nl4dvar_analysis_to_init(
    bg_init_nc: Path,
    out_init_nc: Path,
    an: Dict[str, np.ndarray],
    bg: BackgroundStateGpu,
    geom: MpasGpuGeometry,
    stamp_mpas: Optional[str] = None,
    limits: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Zero-Shock MPAS Insertion (exact Rv/Rd=461.6/287.0, exact edge wind projection,
    TEMPO-consistent qnrain/qngraupel/qvolg, and updated refl10cm diagnostic, 0 NaNs)."""
    lim = {**WRITER_LIMITS, **(limits or {})}
    out_init_nc.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bg_init_nc, out_init_nc)

    bdy_c = geom.bdyWeight.get()[:, None].astype(np.float64)

    with nc.Dataset(str(bg_init_nc), "r") as db, nc.Dataset(str(out_init_nc), "r+") as do:
        th_bg = np.asarray(db["theta"][0], dtype=np.float64)
        qv_bg = np.asarray(db["qv"][0], dtype=np.float64)
        rho_bg = np.asarray(db["rho"][0], dtype=np.float64)
        u_bg = np.asarray(db["u"][0], dtype=np.float64)

        dth = np.clip(an["dtheta"].astype(np.float64) * bdy_c, -4.5, 4.5)
        dqv = np.clip(an["dqv"].astype(np.float64) * bdy_c, -0.005, 0.004)
        duz = np.clip(an["du"].astype(np.float64) * bdy_c, -12.0, 12.0)
        dvm = np.clip(an["dv"].astype(np.float64) * bdy_c, -12.0, 12.0)
        dw = np.clip(an["dw"].astype(np.float64) * bdy_c, -4.0, 4.0)

        th_new = np.maximum(180.0, th_bg + dth)
        qv_new = np.maximum(np.minimum(1.0e-7, qv_bg), qv_bg + dqv)
        # Exact MPAS EOS zero-shock pressure preservation: rho * theta_m = const at dp=0.
        thm_bg = th_bg * (1.0 + RVORD * qv_bg)
        thm_new = th_new * (1.0 + RVORD * qv_new)
        rho_new = np.maximum(0.01, rho_bg * (thm_bg / np.maximum(1.0e-6, thm_new)))

        # Exact edge-normal wind increment projection
        coe = np.asarray(db["cellsOnEdge"][:], dtype=np.int64) - 1
        ang = np.asarray(db["angleEdge"][:], dtype=np.float64)
        bdy_e = np.asarray(db["bdyMaskEdge"][:], dtype=np.int32) if "bdyMaskEdge" in db.variables else np.zeros(coe.shape[0], dtype=np.int32)
        int_e = np.where(bdy_e == 0, 1.0, np.clip((5.0 - bdy_e) / 5.0, 0.0, 1.0))[:, None]
        v0 = (coe[:, 0] >= 0) & (coe[:, 0] < duz.shape[0])
        v1 = (coe[:, 1] >= 0) & (coe[:, 1] < duz.shape[0])
        c0 = np.where(v0, coe[:, 0], 0)
        c1 = np.where(v1, coe[:, 1], 0)
        w0 = np.where(v0 & v1, 0.5, np.where(v0, 1.0, 0.0))[:, None]
        w1 = np.where(v0 & v1, 0.5, np.where(v1, 1.0, 0.0))[:, None]
        du_edge = np.clip(
            ((w0 * duz[c0] + w1 * duz[c1]) * np.cos(ang)[:, None]
             + (w0 * dvm[c0] + w1 * dvm[c1]) * np.sin(ang)[:, None]) * int_e,
            -12.0, 12.0,
        )
        u_new = u_bg + du_edge

        do["theta"][0] = th_new.astype(do["theta"].dtype)
        do["qv"][0] = qv_new.astype(do["qv"].dtype)
        do["rho"][0] = rho_new.astype(do["rho"].dtype)
        do["u"][0] = u_new.astype(do["u"].dtype)
        if "theta_m" in do.variables:
            do["theta_m"][0] = (np.asarray(db["theta_m"][0], dtype=np.float64) + (thm_new - thm_bg)).astype(do["theta_m"].dtype)
        # Propagate k=0 ASOS-constrained increments consistently into surface diagnostics (t2m, q2, u10, v10, skintemp)
        ex0_np = bg.exner_sfc.get().astype(np.float64)
        dT_sfc = dth[:, 0] * ex0_np
        if "t2m" in do.variables and "t2m" in db.variables:
            do["t2m"][0] = (np.asarray(db["t2m"][0], dtype=np.float64) + dT_sfc).astype(do["t2m"].dtype)
        if "skintemp" in do.variables and "skintemp" in db.variables:
            do["skintemp"][0] = (np.asarray(db["skintemp"][0], dtype=np.float64) + 0.85 * dT_sfc).astype(do["skintemp"].dtype)
        if "q2" in do.variables and "q2" in db.variables:
            do["q2"][0] = np.maximum(1e-6, np.asarray(db["q2"][0], dtype=np.float64) + dqv[:, 0]).astype(do["q2"].dtype)
        if "u10" in do.variables and "u10" in db.variables:
            do["u10"][0] = (np.asarray(db["u10"][0], dtype=np.float64) + duz[:, 0]).astype(do["u10"].dtype)
        if "v10" in do.variables and "v10" in db.variables:
            do["v10"][0] = (np.asarray(db["v10"][0], dtype=np.float64) + dvm[:, 0]).astype(do["v10"].dtype)
        if "uReconstructZonal" in do.variables and "uReconstructMeridional" in do.variables:
            uz_b = np.asarray(db["uReconstructZonal"][0], dtype=np.float64)
            vm_b = np.asarray(db["uReconstructMeridional"][0], dtype=np.float64)
            do["uReconstructZonal"][0] = (uz_b + duz).astype(do["uReconstructZonal"].dtype)
            do["uReconstructMeridional"][0] = (vm_b + dvm).astype(do["uReconstructMeridional"].dtype)
        if "w" in do.variables:
            w_bg = np.asarray(db["w"][0], dtype=np.float64)
            if w_bg.shape[1] == dw.shape[1] + 1:
                dw_if = np.zeros_like(w_bg)
                dw_if[:, 1:-1] = 0.5 * (dw[:, :-1] + dw[:, 1:])
                w_new = held(w_bg, dw_if, *lim["w_ms"])
                w_new[:, 0] = w_bg[:, 0]
                w_new[:, -1] = 0.0
            else:
                w_new = held(w_bg, dw, *lim["w_ms"])
            do["w"][0] = w_new.astype(do["w"].dtype)

        # Hydrometeors + TEMPO-consistent 2-moment number & bulk volume (limits on what is added: no surge of melting echo 15 min later)
        qr_b = np.asarray(db["qr"][0], dtype=np.float64)
        qs_b = np.asarray(db["qs"][0], dtype=np.float64)
        qg_b = np.asarray(db["qg"][0], dtype=np.float64)
        # the search's own change; an analysis that names only the whole water loses the last digit in the difference
        water_change = lambda q, old: an["d" + q].astype(np.float64) if "d" + q in an else an[q].astype(np.float64) - old
        qr_new = held(qr_b, water_change("qr", qr_b) * bdy_c, 0.0, float(lim["qr"]))
        qs_new = held(qs_b, water_change("qs", qs_b) * bdy_c, 0.0, float(lim["qs"]))
        qg_new = held(qg_b, water_change("qg", qg_b) * bdy_c, 0.0, float(lim["qg"]))
        do["qr"][0] = qr_new.astype(do["qr"].dtype)
        do["qs"][0] = qs_new.astype(do["qs"].dtype)
        do["qg"][0] = qg_new.astype(do["qg"].dtype)

        nr_new, ng_new, qb_new = consistent_tempo_moments_from_q(
            qr_new, qg_new, rho_new, bg.n0r_np, bg.n0g_np, bg.rhog_np, bg.hail_np
        )
        own = lambda *names: next((np.asarray(db[n][0], dtype=np.float64) for n in names if n in db.variables), np.zeros_like(qr_b))
        nr_new = carried_moment(qr_new, qr_b, own("nr", "qnrain"), nr_new)
        ng_new = carried_moment(qg_new, qg_b, own("ng", "qngraupel"), ng_new)
        # in the file's unit throughout: the forecast's own volume times 1000 and back moves its last digit, and a restart
        # then takes an untouched column for a changed one
        volume_new = carried_moment(qg_new, qg_b, own("volg", "qvolg", "qbg"), qb_new / file_volume_litres())
        for nrk in ("nr", "qnrain"):
            if nrk in do.variables:
                do[nrk][0] = nr_new.astype(do[nrk].dtype)
        for ngk in ("ng", "qngraupel"):
            if ngk in do.variables:
                do[ngk][0] = ng_new.astype(do[ngk].dtype)
        for qbk in ("volg", "qvolg", "qbg"):
            if qbk in do.variables:
                do[qbk][0] = volume_new.astype(do[qbk].dtype)

        # Also update refl10cm diagnostic cleanly using exact TEMPO 2M formula.
        p_new = (P0 * np.power(np.maximum(1e-6, RD * rho_new * thm_new / P0), GAMMA)).astype(np.float32)
        t_new = (th_new * np.power(np.maximum(100.0, p_new) / P0, RCP)).astype(np.float32)
        litres_new = volume_new * file_volume_litres()
        share_new = forecast_hail_share(qg_new, ng_new, litres_new, rho_new, qr_new, own("qc"), qv_new, t_new, p_new)
        z_diag = cp.asnumpy(tempo_refl_exact_2m(
            cp.asarray(qr_new.astype(np.float32)), cp.asarray(nr_new),
            cp.asarray(qs_new.astype(np.float32)), cp.asarray(qg_new.astype(np.float32)),
            cp.asarray(ng_new), cp.asarray(litres_new.astype(np.float32)),
            cp.asarray(rho_new.astype(np.float32)), cp.asarray(t_new), hail_share=cp.asarray(share_new),
        ))
        # Physical TEMPO cloud-water (qc) & cloud-ice (qi) consistency so initiated convective cores have riming/accretion fuel
        # and cleared false storms lose spurious cloud water.
        z_agl_np = geom.z_agl_np
        in_cloud_z = (z_agl_np >= 1200.0) & (z_agl_np <= 10500.0)
        z_bg_np = bg.z_bg_3d.get()
        # Clear spurious qc/qi in wiped false-storm cells only (zero artificial qc/qi seeding -> prevents +15m riming bloom)
        if "qc" in do.variables and "qc" in db.variables:
            qc_b = np.maximum(0.0, np.asarray(db["qc"][0], dtype=np.float64))
            is_clr = (z_diag < 5.0) & (z_bg_np >= 12.0)
            qc_n = np.where(is_clr, 0.0, qc_b)
            do["qc"][0] = (qc_b + (qc_n - qc_b) * bdy_c).astype(do["qc"].dtype)
            if "nc" in do.variables:                 # the droplets go with their water
                do["nc"][0] = (own("nc") * np.where(is_clr, 1.0 - bdy_c, 1.0)).astype(do["nc"].dtype)
        if "qi" in do.variables and "qi" in db.variables:
            qi_b = np.maximum(0.0, np.asarray(db["qi"][0], dtype=np.float64))
            is_clr = (z_diag < 5.0) & (z_bg_np >= 12.0)
            qi_n = np.where(is_clr, 0.0, qi_b)
            do["qi"][0] = (qi_b + (qi_n - qi_b) * bdy_c).astype(do["qi"].dtype)
            if "ni" in do.variables:
                do["ni"][0] = (own("ni") * np.where(is_clr, 1.0 - bdy_c, 1.0)).astype(do["ni"].dtype)
        write_surface_pressure(do)
        do.setncattr(ANALYSED_NUMBERS_ATTRIBUTE, " ".join(ANALYSED_NUMBERS))
        if "refl10cm" in do.variables:
            do["refl10cm"][0] = z_diag.astype(do["refl10cm"].dtype)
        if "refl10cm_max" in do.variables:
            do["refl10cm_max"][0] = np.nanmax(z_diag, axis=1).astype(do["refl10cm_max"].dtype)

        if stamp_mpas and "xtime" in do.variables:
            do["xtime"][0, :] = np.array(list(stamp_mpas.ljust(64)), dtype="S1")

        n_nan = sum(
            int(np.isnan(np.asarray(do[v][0])).sum())
            for v in ("theta", "qv", "rho", "u", "w", "qr", "qs", "qg")
            if v in do.variables
        )
        if n_nan != 0:
            raise RuntimeError(f"NaN detected in analysis {out_init_nc}: {n_nan}")

    write_two_metre_record(out_init_nc)
    return {
        "nan_count": 0,
        "du_edge_rms_ms": round(float(np.sqrt(np.mean(du_edge ** 2))), 4),
        "z_diag_max_dbz": round(float(np.nanmax(z_diag)), 2),
        "z_diag_ge35_cells": int(np.sum(np.nanmax(z_diag, axis=1) >= 35.0)),
    }


def nearest_report_of_each_station(station: np.ndarray, away_s: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """True for one report per station: of its usable ones, the nearest in time to the analysis.

    Two reports of one station stand at one place with one bias.  Taken as independent they halve that station's error
    variance; the analysis is valid at one time, so the nearest report is the one to compare with it.
    """
    keep = np.zeros(len(station), dtype=bool)
    i = np.flatnonzero(usable)
    i = i[np.argsort(np.asarray(away_s)[i], kind="stable")]
    keep[i[np.unique(np.asarray(station)[i], return_index=True)[1]]] = True
    return keep


def reports_borne_out(x_km: np.ndarray, y_km: np.ndarray, innov: np.ndarray, L_km: float, rb: float, gross: float, floor: float) -> np.ndarray:
    """True for the reports that fit what the others say: the misfit left at a station by an analysis of all the OTHER
    stations is at most four times the usual one (at least ``floor``). The worst goes first, then all are judged again.

    THE BREAKAGE THIS FIXES: a fixed limit of 3 g/kg against the forecast threw out 69 of 419 airports on six Florida summer
    days, 61 of them because the forecast was too dry, which other networks beside them say as well.
    """
    keep = np.abs(innov) <= gross
    while keep.sum() > 1:
        i = np.flatnonzero(keep)
        d2 = (x_km[i, None] - x_km[None, i]) ** 2 + (y_km[i, None] - y_km[None, i]) ** 2
        m = np.linalg.inv(np.exp(-0.5 * d2 / (L_km * L_km)) + rb * np.eye(len(i)))
        left = np.abs(m @ innov[i]) / np.diag(m)
        worst = int(np.argmax(left))
        if left[worst] <= 4.0 * max(floor, 1.4826 * float(np.median(left))):
            break
        keep[i[worst]] = False
    return keep


def apply_meso_asos_dual_3dvar(
    in_nc: Path,
    out_nc: Path,
    asos_train_nc: Path,
    geom: MpasGpuGeometry,
    tree,
    valid_epoch: float,
    half_win_sec: float = 1800.0,
    L_t_km: float = 100.0,
    rb_t: float = 0.60,
    L_q_km: float = 80.0,
    rb_q: float = 6.0,
    L_w_km: float = 100.0,
    rb_w: float = 0.60,
    stamp_mpas: Optional[str] = None,
) -> Dict[str, Any]:
    """Exact Observation-Space Dual 3D-Var Meso-Surface/BL ASOS Analysis (dx = B H^T (H B H^T + R)^{-1} d).
    Assimilates strictly 80%-train ASOS stations (surface_asos.nc4, 0% overlap with holdout),
    spreads cleanly across the mesoscale (L=100 km) & tapers through BL levels k=0..4 with exact
    MPAS RVORD zero-shock EOS + consistent (t2m, q2, u10, v10, skintemp, theta, qv, u)."""
    t0 = time.time()
    out_nc.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(in_nc, out_nc)
    if asos_train_nc is None or not asos_train_nc.is_file():
        return {"n_train_used": 0, "wall_sec": 0.0}

    with nc.Dataset(str(asos_train_nc), "r") as ds:
        md, ov = ds.groups["MetaData"], ds.groups["ObsValue"]
        lats = np.asarray(md["latitude"][:], dtype=np.float64)
        lons = np.asarray(md["longitude"][:], dtype=np.float64)
        ep = np.asarray(md["dateTime"][:], dtype=np.float64)
        elev = np.asarray(md["stationElevation"][:], dtype=np.float64) if "stationElevation" in md.variables else np.full_like(lats, np.nan)
        # a file without names: one place is one station
        name = (np.array([station_key(x) for x in md["stationIdentification"][:]], dtype=str) if "stationIdentification" in md.variables
                else np.array([f"{a:.3f} {b:.3f}" for a, b in zip(lats, lons)], dtype=str))
        t_obs = np.asarray(ov["airTemperature"][:], dtype=np.float64) if "airTemperature" in ov.variables else np.full_like(lats, np.nan)
        q_obs = mixing_ratio(ov["specificHumidity"][:]) if "specificHumidity" in ov.variables else np.full_like(lats, np.nan)
        u_obs = np.asarray(ov["windEastward"][:], dtype=np.float64) if "windEastward" in ov.variables else np.full_like(lats, np.nan)
        v_obs = np.asarray(ov["windNorthward"][:], dtype=np.float64) if "windNorthward" in ov.variables else np.full_like(lats, np.nan)

    # nothing after the analysis time: a file that carries only its hour serves the cycles of that whole hour
    m = (np.abs(ep - valid_epoch) <= half_win_sec) & (ep <= valid_epoch)
    if not np.any(m):
        return {"n_train_used": 0, "wall_sec": 0.0}
    cos_r = math.cos(math.radians(float(np.mean(geom.lat_deg))))
    dists, ci_all = station_cells(geom, tree, lats[m], lons[m], cos_r)
    ok_d = (dists < 0.08) & station_on_model_ground(elev[m], geom, ci_all)
    if not np.any(ok_d):
        return {"n_train_used": 0, "wall_sec": 0.0}
    olat = lats[m][ok_d]; olon = lons[m][ok_d]; ci = ci_all[ok_d]
    to = t_obs[m][ok_d]; qo = q_obs[m][ok_d]; uo = u_obs[m][ok_d]; vo = v_obs[m][ok_d]
    who = name[m][ok_d]; away = np.abs(ep[m][ok_d] - valid_epoch)

    bdy_c = geom.bdyWeight.get().astype(np.float64)
    glat = geom.lat_deg.astype(np.float64)
    glon = geom.lon_deg.astype(np.float64)

    def _dual_3dvar_field(obs_lat, obs_lon, innov, L_km, rb, clip_max):
        if len(innov) == 0:
            return np.zeros(geom.nCells, dtype=np.float64)
        dy = (obs_lat[:, None] - obs_lat[None, :]) * 111.195
        dx = (obs_lon[:, None] - obs_lon[None, :]) * 111.195 * cos_r
        K_oo = np.exp(-0.5 * (dx * dx + dy * dy) / (L_km * L_km))
        w = np.linalg.solve(K_oo + rb * np.eye(len(innov)), innov)
        # Vectorized chunked evaluation across all 142,088 MPAS cells
        out = np.empty(geom.nCells, dtype=np.float64)
        inv2L2 = -0.5 / (L_km * L_km)
        ol_y = obs_lat[None, :] * 111.195
        ol_x = obs_lon[None, :] * 111.195 * cos_r
        gy = glat * 111.195
        gx = glon * 111.195 * cos_r
        for s in range(0, geom.nCells, 16384):
            e = min(geom.nCells, s + 16384)
            dy_g = gy[s:e, None] - ol_y
            dx_g = gx[s:e, None] - ol_x
            out[s:e] = np.exp(inv2L2 * (dx_g * dx_g + dy_g * dy_g)) @ w
        return np.clip(out * bdy_c, -clip_max, clip_max)

    with nc.Dataset(str(in_nc), "r") as db, nc.Dataset(str(out_nc), "r+") as do:
        th_bg = np.asarray(db["theta"][0], dtype=np.float64)
        qv_bg = np.asarray(db["qv"][0], dtype=np.float64)
        rho_bg = np.asarray(db["rho"][0], dtype=np.float64)
        u_bg = np.asarray(db["u"][0], dtype=np.float64)
        t2_bg = np.asarray(db["t2m"][0], dtype=np.float64)
        q2_bg = np.asarray(db["q2"][0], dtype=np.float64)
        u10_bg = np.asarray(db["u10"][0], dtype=np.float64)
        v10_bg = np.asarray(db["v10"][0], dtype=np.float64)

        thm_bg = th_bg * (1.0 + RVORD * qv_bg)
        p0_bg = P0 * np.power(np.maximum(1e-6, RD * rho_bg[:, 0] * thm_bg[:, 0] / P0), GAMMA)
        ex0 = np.power(np.maximum(100.0, p0_bg) / P0, RCP)

        # T2m innovation with 5 K gross-check QC
        ok_t = nearest_report_of_each_station(who, away, (to > 220.0) & (to < 330.0))
        inn_t = to[ok_t] - t2_bg[ci[ok_t]]
        qc_t = np.abs(inn_t) <= 6.0
        dT2 = _dual_3dvar_field(olat[ok_t][qc_t], olon[ok_t][qc_t], inn_t[qc_t], L_t_km, rb_t, 3.5)

        # Q2m innovation, judged by the other stations and not by the forecast
        ok_q = nearest_report_of_each_station(who, away, (qo > 1.0e-5) & (qo < 0.04))
        inn_q = qo[ok_q] - q2_bg[ci[ok_q]]
        qc_q = reports_borne_out(olon[ok_q] * 111.195 * cos_r, olat[ok_q] * 111.195, inn_q, L_q_km, rb_q, 0.010, 0.0015)
        dQ2 = _dual_3dvar_field(olat[ok_q][qc_q], olon[ok_q][qc_q], inn_q[qc_q], L_q_km, rb_q, 0.0040)

        # U10 / V10 innovation with 10 m/s QC
        ok_w = nearest_report_of_each_station(who, away, (np.abs(uo) < 50.0) & (np.abs(vo) < 50.0))
        inn_u = uo[ok_w] - u10_bg[ci[ok_w]]
        inn_v = vo[ok_w] - v10_bg[ci[ok_w]]
        qc_w = (np.abs(inn_u) <= 10.0) & (np.abs(inn_v) <= 10.0)
        dU10 = _dual_3dvar_field(olat[ok_w][qc_w], olon[ok_w][qc_w], inn_u[qc_w], L_w_km, rb_w, 5.0)
        dV10 = _dual_3dvar_field(olat[ok_w][qc_w], olon[ok_w][qc_w], inn_v[qc_w], L_w_km, rb_w, 5.0)

        # Smooth BL vertical taper across k=0..4 (lowest ~350 m AGL, leaves aloft Vr & convective cores untouched)
        bl_w = np.array([1.0, 0.78, 0.55, 0.30, 0.10], dtype=np.float64)[None, :]
        dth_bl = (dT2 / np.maximum(0.5, ex0))[:, None] * bl_w
        dqv_bl = dQ2[:, None] * bl_w
        du_bl = dU10[:, None] * bl_w
        dv_bl = dV10[:, None] * bl_w

        th_new = th_bg.copy(); th_new[:, :5] = np.maximum(180.0, th_bg[:, :5] + dth_bl)
        qv_new = qv_bg.copy(); qv_new[:, :5] = np.maximum(1.0e-7, qv_bg[:, :5] + dqv_bl)
        thm_new = th_new * (1.0 + RVORD * qv_new)
        rho_new = rho_bg.copy()
        rho_new[:, :5] = np.maximum(0.01, rho_bg[:, :5] * (thm_bg[:, :5] / np.maximum(1.0e-6, thm_new[:, :5])))

        # Exact edge-normal wind update on k=0..4
        coe = np.asarray(db["cellsOnEdge"][:], dtype=np.int64) - 1
        ang = np.asarray(db["angleEdge"][:], dtype=np.float64)
        bdy_e = np.asarray(db["bdyMaskEdge"][:], dtype=np.int32) if "bdyMaskEdge" in db.variables else np.zeros(coe.shape[0], dtype=np.int32)
        int_e = np.where(bdy_e == 0, 1.0, np.clip((5.0 - bdy_e) / 5.0, 0.0, 1.0))[:, None]
        v0 = (coe[:, 0] >= 0) & (coe[:, 0] < geom.nCells)
        v1 = (coe[:, 1] >= 0) & (coe[:, 1] < geom.nCells)
        c0 = np.where(v0, coe[:, 0], 0); c1 = np.where(v1, coe[:, 1], 0)
        w0 = np.where(v0 & v1, 0.5, np.where(v0, 1.0, 0.0))[:, None]
        w1 = np.where(v0 & v1, 0.5, np.where(v1, 1.0, 0.0))[:, None]
        du_edge_bl = ((w0 * du_bl[c0] + w1 * du_bl[c1]) * np.cos(ang)[:, None] + (w0 * dv_bl[c0] + w1 * dv_bl[c1]) * np.sin(ang)[:, None]) * int_e
        u_new = u_bg.copy()
        u_new[:, :5] = u_bg[:, :5] + np.clip(du_edge_bl, -6.0, 6.0)

        do["theta"][0] = th_new.astype(do["theta"].dtype)
        do["qv"][0] = qv_new.astype(do["qv"].dtype)
        do["rho"][0] = rho_new.astype(do["rho"].dtype)
        do["u"][0] = u_new.astype(do["u"].dtype)
        if "theta_m" in do.variables:
            do["theta_m"][0] = thm_new.astype(do["theta_m"].dtype)
        do["t2m"][0] = (t2_bg + dT2).astype(do["t2m"].dtype)
        if "skintemp" in do.variables and "skintemp" in db.variables:
            do["skintemp"][0] = (np.asarray(db["skintemp"][0], dtype=np.float64) + 0.85 * dT2).astype(do["skintemp"].dtype)
        do["q2"][0] = np.maximum(1.0e-6, q2_bg + dQ2).astype(do["q2"].dtype)
        do["u10"][0] = (u10_bg + dU10).astype(do["u10"].dtype)
        do["v10"][0] = (v10_bg + dV10).astype(do["v10"].dtype)
        if "uReconstructZonal" in do.variables and "uReconstructMeridional" in do.variables:
            uz = np.asarray(db["uReconstructZonal"][0], dtype=np.float64); uz[:, :5] += du_bl
            vm = np.asarray(db["uReconstructMeridional"][0], dtype=np.float64); vm[:, :5] += dv_bl
            do["uReconstructZonal"][0] = uz.astype(do["uReconstructZonal"].dtype)
            do["uReconstructMeridional"][0] = vm.astype(do["uReconstructMeridional"].dtype)
        write_surface_pressure(do)
        if stamp_mpas and "xtime" in do.variables:
            do["xtime"][0, :] = np.array(list(stamp_mpas.ljust(64)), dtype="S1")

    write_two_metre_record(out_nc)
    return {
        "n_train_T": int(np.sum(qc_t)),
        "n_train_Q": int(np.sum(qc_q)),
        "n_train_W": int(np.sum(qc_w)),
        "dT2_mean_K": round(float(np.mean(dT2)), 3),
        "dT2_rms_K": round(float(np.sqrt(np.mean(dT2 ** 2))), 3),
        "dW10_rms_ms": round(float(np.sqrt(np.mean(dU10 ** 2 + dV10 ** 2))), 3),
        "wall_sec": round(time.time() - t0, 2),
    }


def fp32_hex_env(gpu_id: int, mesh_rows_path: str) -> Dict[str, str]:
    """Strict sm_120 FP32 environment for WOOF-HEX-A --physics-suite hrrrv5."""
    from woof_rda.devices import card_env

    cards = card_env(gpu_id)
    env = dict(os.environ)
    env.update(cards)
    env["WOOF_HEX_MESH_TABLE"] = str(mesh_rows_path)
    env["WOOF_HEX_MESH_ROWS"] = str(mesh_rows_path)
    env["GPUWM_FWD_SPEED"] = "1"
    env["WOOF_SATMEDMF_FAST_FLOAT"] = "1"
    env["WOOF_SATMEDMF_SCALAR_PROMOTE"] = "1"
    env["WOOF_SAS_FAST_FLOAT"] = "1"
    env["OMP_NUM_THREADS"] = "32"
    env["FAST_GEOM_THREADS"] = "8"
    return env


def run_hrrrv5_forecast(
    gpu_id: int,
    gpuwm_hex_bin: str,
    mesh_row: str,
    grid: Path,
    static: Path,
    init_nc: Path,
    lbc_dir: Path,
    mesh_rows_path: Path,
    start_mpas: str,
    hours: float,
    hist_min: int,
    out_dir: Path,
    tag: str,
) -> float:
    """Run full nonlinear WOOF-HEX-A --physics-suite hrrrv5 on the selected GPU."""
    if int(gpu_id) < 0:
        raise ValueError(f"Invalid GPU index: {gpu_id}")
    t0 = time.time()
    sc = out_dir.parent / f"sc_{tag}"
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.rmtree(sc, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        gpuwm_hex_bin, "forecast",
        "--mesh", mesh_row,
        "--grid", str(grid),
        "--static", str(static),
        "--init", str(init_nc),
        "--lbc-dir", str(lbc_dir),
        "--start-time", start_mpas,
        "--init-source", tag,
        "--hours", str(hours),
        "--dt", "18",
        "--history-every-minutes", str(hist_min),
        "--history-codec", "deflate-fast",
        "--no-products", "--no-store", "--waves", "off",
        "--physics-suite", "hrrrv5",
        "--numerics", "fast",
        "--scratch", str(sc),
        "--out", str(out_dir),
    ]
    log_p = out_dir.parent / f"{tag}.log"
    with log_p.open("w") as lf:
        rc = subprocess.call(cmd, env=fp32_hex_env(gpu_id, str(mesh_rows_path)), stdout=lf, stderr=subprocess.STDOUT)
    shutil.rmtree(sc, ignore_errors=True)
    if rc != 0:
        tail = log_p.read_text(errors="ignore")[-1500:]
        raise RuntimeError(f"WOOF-HEX-A hrrrv5 failed ({tag}, rc={rc}):\n{tail}")
    return round(time.time() - t0, 2)
