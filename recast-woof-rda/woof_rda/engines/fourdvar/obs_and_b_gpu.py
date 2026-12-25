#!/usr/bin/env python3
"""Control-variable transform, multi-scale Voronoi B^{1/2}, and multi-radar and ASOS observation
operators of the 4dvar engine (no MRMS).

All arrays are FP32 on the GPU; layouts map between woof.hex (nz, nCells) and the fast engine's
(nCells, nz). No MRMS file is opened during the analysis; the receipt records this.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Tuple

import cupy as cp
import netCDF4 as nc
import numpy as np
from scipy.spatial import cKDTree


from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import MpasGpuGeometry, MultiScaleMpasB
from woof_rda.engines.fourdvar.storm_rules import STANDING, StormRules
from woof_rda.engines.fast.multi_radar_obs_gpu import (
    AsosSlotObs,
    RadarVrSlotObs,
    RadarZSlotObs,
    build_mpas_kdtree,
    start_air,
    build_obs_interp3d,
    huber_loss_and_grad,
    load_asos_train_obs,
    load_nexrad_window_slots,
)
from woof_rda.engines.fast.tempo_refl_gpu import (
    carried_moment,
    N0G_DEFAULT,
    N0R_DEFAULT,
    Q_EPS_G,
    Q_EPS_R,
    Q_EPS_S,
    RHO_G_DEFAULT,
    consistent_tempo_moments_from_q,
    ANALYSED_NUMBERS,
    ANALYSED_NUMBERS_ATTRIBUTE,
    bounded_crystal_number,
    cloud_droplet_number,
    GraupelClosure,
    extract_bg_n0_rhog,
    graupel_closure_of_file,
    graupel_fields_of_file,
    particle_kinds_of_files,
    file_volume_litres,
    forecast_hail_share,
    tempo_refl_exact_2m,
    tempo_refl_fwd_adj_s,
)

from ..det_scatter import add_at_each, edges_to_cells
from .compiled_hrrrv5_model import CP, CV, GAMMA, P0, PROG_KEYS, RCP, RD, RVORD, RegionalCompiledHrrrv5Model


def compute_qvs_gpu(temp: cp.ndarray, pres: cp.ndarray) -> cp.ndarray:
    es = _saturation(temp)[0]
    return cp.clip(np.float32(0.622) * es / cp.maximum(np.float32(100.0), pres - es), np.float32(1e-6), np.float32(0.05))


def moisture_spread_shape(rho_dry, theta, qv, z_agl):
    """Factor (0..1) on the control's water vapour increment, all arguments (nz, nCells).

    The recipe's spread is one number, 1.3 to 1.6 g/kg, chosen for the moist lower troposphere. Air at 15 km holds about
    0.02 g/kg, so an even spread let the solver put vapour there that the microphysics turned into an ice sheet (21 Dec
    2026, 08Z: 0.1 g/kg of ice at 15 km over half the domain, none in the background). The spread follows the saturation
    mixing ratio below 8 g/kg and ends near 16 km, the shape the fast engine uses.
    """
    p = P0 * cp.power(cp.maximum(np.float32(1e-6), RD * rho_dry * theta * (np.float32(1.0) + np.float32(RVORD) * qv) / P0), GAMMA)
    qvs = compute_qvs_gpu(theta * cp.power(p / P0, RCP), p)
    top = np.float32(1.0) / (np.float32(1.0) + cp.exp(cp.clip((z_agl - np.float32(16000.0)) / np.float32(1500.0), np.float32(-20.0), np.float32(20.0))))
    return (cp.minimum(np.float32(1.0), qvs / np.float32(0.008)) * top).astype(cp.float32)


def storm_rules_of(model) -> StormRules:
    """The rules the runner put on the model (storm_rules.py); the standing ones on a model without."""
    return getattr(model, "storm_rules", None) or STANDING


def rain_spread_shape(rho_dry, theta, qv, qr):
    """Factor (0..1) on the control's rain increment, all arguments (nz, nCells): the split the fast engine uses.

    Rain that the forecast does not have is allowed where the air is near or above freezing (half at -1.65 C, under 1 % at
    -10 C); rain it has may be changed at any temperature. Without this an echo seen only high up could be made of rain at
    -38 C: on 22 Dec 2026 04Z over Arizona 2.4 g/kg of it, frozen to graupel within five minutes, which fell
    through the unseen air below the beams and stood as a round spot of 50 dBZ in the analysis.
    """
    p = P0 * cp.power(cp.maximum(np.float32(1e-6), RD * rho_dry * theta * (np.float32(1.0) + np.float32(RVORD) * qv) / P0), GAMMA)
    temp = theta * cp.power(p / P0, RCP)
    warm = np.float32(1.0) / (np.float32(1.0) + cp.exp(cp.clip((np.float32(271.5) - temp) / np.float32(1.8), np.float32(-20.0), np.float32(20.0))))
    return cp.maximum(warm, (qr > np.float32(2.0e-6)).astype(cp.float32)).astype(cp.float32)


def _saturation(temp):
    tc = cp.clip(temp - np.float32(273.15), np.float32(-80.0), np.float32(50.0))
    es_w = np.float32(611.2) * cp.exp(np.float32(17.67) * tc / (tc + np.float32(243.5)))
    es_i = np.float32(611.2) * cp.exp(np.float32(21.875) * tc / (tc + np.float32(265.5)))
    w_liq = cp.clip((temp - np.float32(253.15)) / np.float32(20.0), np.float32(0.0), np.float32(1.0))
    es = w_liq * es_w + (np.float32(1.0) - w_liq) * es_i
    return es, tc, w_liq, es_w, es_i


def _log_qvs_slopes(temp, pres):
    """Partial derivatives of log(compute_qvs_gpu) on the active branch."""
    es, tc, w, water, ice = _saturation(temp)
    dw = ((w > 0) & (w < 1)) * np.float32(0.05)
    ds = w * water * np.float32(17.67 * 243.5) / (tc + np.float32(243.5))**2
    ds += (1 - w) * ice * np.float32(21.875 * 265.5) / (tc + np.float32(265.5))**2
    ds = ds * ((tc > -80) & (tc < 50)) + dw * (water - ice)
    den = cp.maximum(np.float32(100), pres - es)
    raw = np.float32(0.622) * es / den
    live = (raw > np.float32(1.e-6)) & (raw < np.float32(.05))
    inv = (den > 100) / den
    return live * ds * (1 / es + inv), -live.astype(cp.float32) * inv


def _thermo_reverse(rho, rt, raw_qv, temp, pres, exner, at, ap=0, aq=0):
    """Return the density, density-theta and vapour cotangents."""
    r = cp.maximum(np.float32(1.e-5), rho)
    den = 1 + np.float32(RVORD) * cp.maximum(np.float32(1.e-7), raw_qv)
    a_rho = -at * temp / r * (rho > np.float32(1.e-5))
    a_rt = at * exner / r / den
    logp_bar = ap * pres + at * temp * np.float32(RCP) * (pres > 100)
    p_min = np.float32(P0) * cp.power(np.float32(1.e-6), np.float32(GAMMA))
    a_rt += cp.where(pres > p_min, logp_bar * np.float32(GAMMA) / cp.where(rt != 0, rt, 1), 0)
    a_q = (aq - at * temp * np.float32(RVORD) / den) * (raw_qv > np.float32(1.e-7))
    return a_rho, a_rt, a_q


def _add_interface_density(model, dest, rho_if, w_if, aw_if):
    """Transpose the interface velocity denominator and its level interpolation."""
    g = -aw_if * w_if / rho_if * (rho_if > np.float32(1.e-5))
    dest[0] += g[0]
    dest[1:] += g[1:-1] * model.fzm_d[1:model.nz, None]
    dest[:-1] += g[1:-1] * model.fzp_d[1:model.nz, None]
    dest[-1] += g[-1]


@dataclass
class NexradCloudRhSlotObs:
    """3D in-cloud RH pseudo-obs derived 100% from 9-radar Level-II NEXRAD Z >= 20 dBZ (zero MRMS)."""
    cell_idx: cp.ndarray      # (nObs,) int32
    lev_idx: cp.ndarray       # (nObs,) int32
    rh_target: cp.ndarray     # (nObs,) float32 (0.95..1.00)
    inv_sigma: cp.ndarray     # (nObs,) float32
    weight: cp.ndarray        # (nObs,) float32
    n_obs: int


#: Where a no-echo report begins to count, on the operator's scale 10 log10(Z + 1): 5 dBZ, the weakest echo the reports
#: call echo. The breakage this prevents: counted from 0.5 the search took away thin high cloud of 0 to 5 dBZ that no radar
#: sees (Iowa, 21 May 2024 12:15Z: 5.8 of 161 Tg of snow), for reports that were right.
NO_ECHO_FROM = np.float32(10.0 * np.log10(10.0 ** 0.5 + 1.0))


def echo_of_file(path: Path, kinds: Any, cells_at_once: int = 65536) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """10 log10(Z + 1) of a model file, (cells, levels): as the forecast computes it from its own numbers, and as the
    search's operator reads the same water with ``kinds`` (tempo_refl_gpu.ParticleKinds). None without graupel numbers."""
    with nc.Dataset(str(path)) as ds:
        fields = graupel_fields_of_file(ds)
        if fields is None:
            return None
        have = lambda *names: next((np.asarray(ds[n][0], dtype=np.float64) for n in names if n in ds.variables), np.zeros_like(fields[0]))
        nr, qs = have("nr", "qnrain"), have("qs", "qsnow")
    qg, ng, litres, rho, qr, _, _, temp, _ = fields
    share = forecast_hail_share(*fields)
    own, read = np.empty(qg.shape, dtype=np.float32), np.empty(qg.shape, dtype=np.float32)
    for a in range(0, len(qg), cells_at_once):
        s = slice(a, a + cells_at_once)
        dev = lambda x: cp.asarray(np.ascontiguousarray(x[s]), dtype=cp.float32)
        z = tempo_refl_exact_2m(dev(qr), dev(nr), dev(qs), dev(qg), dev(ng), dev(litres), dev(rho), dev(temp), hail_share=dev(share))
        own[s] = 10.0 * np.log10(10.0 ** (0.1 * cp.asnumpy(z).astype(np.float64)) + 1.0)
        root = lambda q, eps: dev(np.sqrt(np.maximum(0.0, q) + eps))
        read[s] = cp.asnumpy(tempo_refl_fwd_adj_s(root(qr, Q_EPS_R), root(qs, Q_EPS_S), root(qg, Q_EPS_G), dev(rho), dev(temp), dev(kinds.n0r),
                                                  dev(kinds.n0g), dev(kinds.density), None, z_floor=1.0, hail_share=dev(kinds.hail))[0])
    return own, read


#: A report within the first of these (dB) of the forecast's own echo takes the whole error of the operator there, from
#: the second on none of it.
AGREES_WITHIN_DB, DIFFERS_FROM_DB = 3.2, 9.6


def read_reports_as_the_operator_does(z_slots: Sequence[Any], slot_mins: Sequence[float], win_min: float, files: Sequence[Path], kinds: Any) -> Dict[str, Any]:
    """Give every echo report the value the search's operator has where the forecast is right (``z_slot.z_target``).

    The operator holds one rain intercept in each cell and blends it to a standing value in thin rain, so it reads light
    rain of 20 to 30 dBZ 3 to 9 dB weaker than the forecast's own echo. The breakage this prevents: a report that agreed
    with the forecast still asked for more, and the search added rain nobody saw (Iowa, 21 May 2024 12:15Z, a forecast
    fitted to its own echo: 2.09 Tg on 31, with this 0.01). A report that agrees with the forecast's own echo is moved by
    the operator's error at that place in the forecast file of the nearer end of the window; one that differs by 9.6 dB or
    more keeps its value. The reports stay what they are for every other use."""
    out = {"reports_of_echo": 0, "reports_moved": 0, "mean_move_db": 0.0}
    if kinds is None:
        return out
    moved_sum = 0.0
    for end, path in enumerate(files):
        slots = [s for s, m in zip(z_slots, slot_mins) if s is not None and s.interp.nObs > 0 and int(2 * m > win_min) == end]
        echo = echo_of_file(path, kinds[end]) if slots else None
        if echo is None:
            continue
        own3d, read3d = (cp.asarray(a, dtype=cp.float32) for a in echo)
        for s in slots:
            z, own, read = (cp.asnumpy(a).astype(np.float64) for a in (s.z_obs, s.interp.fwd(own3d), s.interp.fwd(read3d)))
            agrees = np.clip((DIFFERS_FROM_DB - np.abs(z - own)) / (DIFFERS_FROM_DB - AGREES_WITHIN_DB), 0.0, 1.0) * (own >= 5.0)
            move = np.where((z >= 5.0) & ~cp.asnumpy(s.is_clear_air).astype(bool), agrees * (read - own), 0.0)
            s.z_target = cp.asarray(np.maximum(0.0, z + move).astype(np.float32))
            out["reports_of_echo"] += int(((z >= 5.0) & ~cp.asnumpy(s.is_clear_air).astype(bool)).sum())
            out["reports_moved"] += int((np.abs(move) > 0.5).sum())
            moved_sum += float(move[np.abs(move) > 0.5].sum())
        del own3d, read3d
    out["mean_move_db"] = round(moved_sum / max(1, out["reports_moved"]), 2)
    return out


def mark_bright_band(z_slots: Sequence[Any], slot_mins: Sequence[float], win_min: float, files: Sequence[Path], geom: Any) -> Dict[str, int]:
    """Mark the echo reports that melting snow may have made too strong (``z_slot.in_band``); the cost then leaves such a
    report out as long as it asks for more water. Experimental, off by default (recipe key observations.leave_out_bright_band).

    A radar sees melting snow 4 to 10 dB too strongly and the operator has dry snow at every temperature, so each dB of band
    made the melting level 6.4 % wetter (3,449 columns of layered rain, four storm days). Marked are the reports from 800 m below to
    400 m above 0 C over a place whose strongest report from 1.5 km above 0 C upward has 5 to 32 dBZ: layered rain.
    A report that asks for less water stays, and so do the cores of storms. Not yet run on a cool-season case."""
    out = {"reports_of_echo": 0, "reports_in_the_band": 0}
    high = np.asarray(geom.z_mid_np, dtype=np.float64)
    for end, path in enumerate(files):
        slots = [s for s, m in zip(z_slots, slot_mins) if s is not None and s.interp.nObs > 0 and int(2 * m > win_min) == end]
        if not slots:
            continue
        warm = np.asarray(cp.asnumpy(start_air(path)[0]), dtype=np.float64) - 273.15
        warm = warm if warm.shape == high.shape else warm.T
        k = np.minimum(warm.shape[1] - 2, warm.shape[1] - 1 - np.argmax(warm[:, ::-1] > 0.0, axis=1))     # the highest level over 0 C
        c = np.arange(len(warm))
        up = np.clip(warm[c, k] / np.maximum(1.0e-3, warm[c, k] - warm[c, k + 1]), 0.0, 1.0)
        freezing = np.where((warm > 0.0).any(axis=1), high[c, k] + up * (high[c, k + 1] - high[c, k]), -1.0e9)
        high_d = cp.asarray(high, dtype=cp.float32)
        for s in slots:
            z, cell = cp.asnumpy(s.z_obs).astype(np.float64), cp.asnumpy(s.interp.c0).astype(np.int64)
            echo = (z >= 5.0) & ~cp.asnumpy(s.is_clear_air).astype(bool)
            over = cp.asnumpy(s.interp.fwd(high_d)).astype(np.float64) - freezing[cell]
            top = np.full(len(high), -99.0)
            np.maximum.at(top, cell[echo & (over >= 1500.0)], z[echo & (over >= 1500.0)])
            band = echo & (over >= -800.0) & (over <= 400.0) & (top[cell] >= 5.0) & (top[cell] <= 32.0)
            s.in_band = cp.asarray(band)
            out["reports_of_echo"] += int(echo.sum())
            out["reports_in_the_band"] += int(band.sum())
    return out


def lifting_level_agl(start_nc: Path) -> np.ndarray:
    """Height above ground (m) where the start file's lowest model air reaches saturation when lifted (Bolton 1980)."""
    with nc.Dataset(str(start_nc)) as ds:
        th, qv, rho = (np.asarray(ds[k][0, :, 0], dtype=np.float64) for k in ("theta", "qv", "rho"))
    qv = np.maximum(qv, 1e-6)
    p = P0 * (RD * rho * th * (1.0 + RVORD * qv) / P0) ** GAMMA
    t = th * (p / P0) ** RCP
    e = qv * p / (0.622 + qv)
    rh = np.clip(e / (611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))), 0.02, 1.0)
    return CP / 9.81 * np.maximum(0.0, t - 55.0 - 1.0 / (1.0 / (t - 55.0) - np.log(rh) / 2840.0))


def build_nexrad_cloud_rh_slot(
    z_slot: RadarZSlotObs,
    geom: MpasGpuGeometry,
    *,
    cloud_base_agl: Optional[np.ndarray] = None,
    z_thresh_dbz: float = 20.0,
    sigma_rh: float = 0.08,
) -> Optional[NexradCloudRhSlotObs]:
    """Derive 3D in-cloud RH target purely from NEXRAD Level-II echo gates (Z >= z_thresh_dbz).
    Stratiform-safe: never dries clear air or 10-35 dBZ stratiform rain; only moistens radar echoes.
    Rain below the cloud base (`cloud_base_agl`, metres above ground per cell) falls through unsaturated air and gives no target."""
    if z_slot.n_echo == 0:
        return None
    z_np = cp.asnumpy(z_slot.z_obs)
    ca_np = cp.asnumpy(z_slot.is_clear_air)
    c0_np = cp.asnumpy(z_slot.interp.c0)
    k0_np = cp.asnumpy(z_slot.interp.k0)
    m = (~ca_np) & (z_np >= z_thresh_dbz)
    if not np.any(m):
        return None
    ci = c0_np[m]
    ki = k0_np[m]
    zv = z_np[m]
    # Deduplicate to one (cell, level) bin taking max Z
    flat = ci.astype(np.int64) * geom.nVert + ki.astype(np.int64)
    order = np.argsort(zv)
    flat_s = flat[order]
    z_s = zv[order]
    # Keep last occurrence (max Z) for each (cell, lev)
    _, rev_idx = np.unique(flat_s[::-1], return_index=True)
    keep = (len(flat_s) - 1) - rev_idx
    flat_u = flat_s[keep]
    z_u = z_s[keep]
    c_u = (flat_u // geom.nVert).astype(np.int32)
    k_u = (flat_u % geom.nVert).astype(np.int32)
    # Only where z_agl <= 13 km
    z_agl = geom.z_agl_np[c_u, k_u]
    ok = (z_agl >= 300.0) & (z_agl <= 13000.0)
    if cloud_base_agl is not None:
        ok &= z_agl >= np.asarray(cloud_base_agl)[c_u]
    if not np.any(ok):
        return None
    c_u = c_u[ok]
    k_u = k_u[ok]
    z_u = z_u[ok]
    # Smooth target RH: 0.96 at 20 dBZ -> 1.00 at >= 35 dBZ
    rh_t = np.clip(0.96 + 0.04 * (z_u - 20.0) / 15.0, 0.96, 1.00).astype(np.float32)
    inv_s = np.full(len(c_u), 1.0 / sigma_rh, dtype=np.float32)
    w = np.ones(len(c_u), dtype=np.float32)
    return NexradCloudRhSlotObs(
        cell_idx=cp.asarray(c_u),
        lev_idx=cp.asarray(k_u),
        rh_target=cp.asarray(rh_t),
        inv_sigma=cp.asarray(inv_s),
        weight=cp.asarray(w),
        n_obs=int(len(c_u)),
    )


class EchoKinds:
    """What the reflectivity operator takes the rain and graupel of each cell to be, through the window.

    With ``model.echo_kinds`` (tempo_refl_gpu.particle_kinds_of_files of the forecast at both ends of the window) each
    slot is read with the kinds of the nearer end. Without it: the state's rain and one kind of graupel for the region.
    The end's fields wait in main memory and come to the card for their slots."""

    def __init__(self, model: Any, qr: np.ndarray, nr: np.ndarray, qg: np.ndarray, rho_dry: np.ndarray) -> None:
        kinds = getattr(model, "echo_kinds", None)
        added = getattr(model, "graupel_closure", None) or GraupelClosure()
        n0r, n0g, density = extract_bg_n0_rhog(qr, nr, qg, None, None, rho_dry, added)
        hail = np.full(qg.shape, added.hail, dtype=np.float32)
        self.late: Optional[Tuple[np.ndarray, ...]] = None
        if kinds is not None:
            if kinds[0].n0g.shape != qg.shape:
                raise ValueError(f"the kinds of graupel are of {kinds[0].n0g.shape} (cells, levels), the state is {qg.shape}")
            _, n0g, density, hail = kinds[0]
            self.late = tuple(np.ascontiguousarray(a, dtype=np.float32) for a in kinds[-1])
        self.start = tuple(cp.asarray(np.ascontiguousarray(a), dtype=cp.float32) for a in (n0r, n0g, density, hail))

    def at(self, step: int, n_steps: int) -> Dict[str, cp.ndarray]:
        """The operator's arguments for the reports after ``step`` of ``n_steps`` steps."""
        use = self.start if self.late is None or 2 * step <= n_steps else tuple(cp.asarray(a) for a in self.late)
        return dict(zip(("n0r_cnz", "n0g_cnz", "rhog_cnz", "hail_cnz"), use))


def eval_prog_state_obs_and_cotangent(
    model: RegionalCompiledHrrrv5Model,
    state_pad: Mapping[str, cp.ndarray],
    *,
    z_slot: Optional[RadarZSlotObs],
    vr_slot: Optional[RadarVrSlotObs],
    rh_slot: Optional[NexradCloudRhSlotObs],
    asos_slot: Optional[AsosSlotObs],
    n0r_cnz: cp.ndarray,
    n0g_cnz: cp.ndarray,
    rhog_cnz: cp.ndarray,
    hail_cnz: Optional[cp.ndarray] = None,
    w_z: float = 0.60,
    w_clear: float = 0.80,
    w_vr: float = 1.50,
    w_rh: float = 1.00,
    w_asos: float = 25.0,
    huber_z: float = 3.5,
    huber_vr: float = 3.0,
    z_clear_max_dbz: float = 5.0,
    pos_z_mult: float = 1.0,
    neg_z_mult: float = 1.0,
) -> Tuple[Dict[str, float], Dict[str, cp.ndarray]]:
    """Evaluate exact multi-radar (Z + stratiform-safe clear-air + Vr + NEXRAD-only RH) + ASOS
    cost and exact cotangents wrt MPAS prognostic arrays (rho, rho_theta, rho_u, rho_w, scalars).

    Exact chain rule:
      - Z(s_r, s_s, s_g) where s = sqrt(max(0, q) + q_eps) -> dJ/dq = (dJ/ds) / (2 * s)
      - Vr = u_c * sinAz*cosEl + v_c * cosAz*cosEl + w_mid * sinEl
        where u_e = rho_u / rho_edge, (u_c, v_c) = edge_to_cell_uv(u_e),
              w_if = rho_w / rho_if, w_mid = 0.5*(w_if[:-1] + w_if[1:])
      - RH = qv / qvs(T, p) -> include saturation, temperature and pressure
      - ASOS T2m/Q2m/U10/V10 at k=0 -> dJ/d(rho_theta, qv, rho_u)
    """
    nC = model.n_cells
    nE = model.n_edges
    nz = model.nz

    # Unpadded views (nz, nCells) and (nz, nEdges)
    rho_zz = state_pad["rho"][:, :nC]                 # (nz, nC)
    rt = state_pad["rho_theta"][:, :nC]               # (nz, nC)
    ru = state_pad["rho_u"][:, :nE]                   # (nz, nE)
    rw = state_pad["rho_w"][:, :nC]                   # (nz+1, nC)
    sc = state_pad["scalars"][:, :, :nC]              # (nSc, nz, nC)

    qv = cp.maximum(np.float32(1e-7), sc[0])
    qr = cp.maximum(np.float32(0.0), sc[2])
    qs = cp.maximum(np.float32(0.0), sc[4])
    qg = cp.maximum(np.float32(0.0), sc[5])

    rho_dry = cp.maximum(np.float32(0.02), rho_zz * model.zz_d)
    p = np.float32(P0) * cp.power(cp.maximum(np.float32(1e-6), np.float32(RD) * model.zz_d * rt / np.float32(P0)), np.float32(GAMMA))
    exner = cp.power(cp.maximum(np.float32(100.0), p) / np.float32(P0), np.float32(RCP))
    thm = rt / cp.maximum(np.float32(1e-5), rho_zz)
    denom_q = np.float32(1.0) + np.float32(RVORD) * qv
    theta = thm / denom_q
    temp = theta * exner

    # Initialize padded cotangents
    cot_rho = cp.zeros_like(state_pad["rho"])
    cot_rt = cp.zeros_like(state_pad["rho_theta"])
    cot_ru = cp.zeros_like(state_pad["rho_u"])
    cot_rw = cp.zeros_like(state_pad["rho_w"])
    cot_sc = cp.zeros_like(state_pad["scalars"])

    costs = {
        "Jo_nexrad_z": 0.0,
        "Jo_nexrad_clear": 0.0,
        "Jo_nexrad_vr": 0.0,
        "Jo_nexrad_rh": 0.0,
        "Jo_asos": 0.0,
        "Jo_mrms_z": 0.0,  # always 0.0 (strictly zero MRMS)
    }

    # --- 1. 3D 9-Radar NEXRAD Reflectivity Z + Stratiform-Safe Clear-Air ---
    if z_slot is not None and z_slot.interp.nObs > 0 and (w_z > 0.0 or w_clear > 0.0):
        # Transpose to (nCells, nz) for GpuObsInterp3D & tempo_refl_fwd_adj_s
        qr_cnz = cp.ascontiguousarray(qr.T)
        qs_cnz = cp.ascontiguousarray(qs.T)
        qg_cnz = cp.ascontiguousarray(qg.T)
        rho_cnz = cp.ascontiguousarray(rho_dry.T)
        temp_cnz = cp.ascontiguousarray(temp.T)

        sr_cnz = cp.sqrt(qr_cnz + np.float32(Q_EPS_R))
        ss_cnz = cp.sqrt(qs_cnz + np.float32(Q_EPS_S))
        sg_cnz = cp.sqrt(qg_cnz + np.float32(Q_EPS_G))

        z3d_cnz, _, _, _ = tempo_refl_fwd_adj_s(
            sr_cnz, ss_cnz, sg_cnz, rho_cnz, temp_cnz, n0r_cnz, n0g_cnz, rhog_cnz, None, z_floor=1.0, hail_share=hail_cnz
        )
        z_mod = z_slot.interp.fwd(z3d_cnz)

        # Stratiform-safe gating:
        #   - Echo obs: (~is_clear_air) & (z_obs >= 5 dBZ) -> weight = w_z
        #   - Weak echo: (~is_clear_air) & (z_obs < 5 dBZ) says "not over 5 dBZ here": the same weight where the model is over
        #     5 dBZ, measured from 5 dBZ, and nothing below. Read by no term, such a box let the analysis draw a ring of 10 to
        #     20 dBZ round every storm: on four Florida days 53 to 60 % of these boxes within 5 km of 20 dBZ echo held 10 dBZ
        #     or more in the start, 4 to 24 % in the first guess
        #   - True clear air only: is_clear_air & (z_obs < 5 dBZ) -> weight = w_clear, only penalize z_mod > NO_ECHO_FROM (5 dBZ)
        is_ca = z_slot.is_clear_air & (z_slot.z_obs < np.float32(z_clear_max_dbz))
        # an echo report the forecast agrees with is held to what this operator reads there (read_reports_as_the_operator_does)
        target = getattr(z_slot, "z_target", None)
        z_ref = cp.maximum(z_slot.z_obs, np.float32(z_clear_max_dbz)) if target is None else cp.where(
            z_slot.z_obs >= np.float32(z_clear_max_dbz), target, np.float32(z_clear_max_dbz))
        is_echo = (~z_slot.is_clear_air) & ((z_slot.z_obs >= np.float32(z_clear_max_dbz)) | (z_mod > z_ref))
        if getattr(z_slot, "in_band", None) is not None:       # mark_bright_band: such a report may take water away, not ask for it
            is_echo &= ~(z_slot.in_band & (z_mod < z_ref))

        g_obs_tot = cp.zeros_like(z_mod)
        if w_z > 0.0:
            if pos_z_mult != 1.0 or neg_z_mult != 1.0:
                asym = cp.where(z_mod > z_ref, np.float32(pos_z_mult), np.float32(neg_z_mult))
                wt_e = cp.where(is_echo, z_slot.weight * np.float32(w_z) * asym, np.float32(0.0))
            else:
                wt_e = cp.where(is_echo, z_slot.weight * np.float32(w_z), np.float32(0.0))
            j_e, g_e = huber_loss_and_grad(z_mod, z_ref, z_slot.inv_sigma, wt_e, huber_z)
            costs["Jo_nexrad_z"] += j_e
            g_obs_tot += g_e
        if w_clear > 0.0:
            # Asymmetric clear-air penalty: only push down echo a radar would have reported (NO_ECHO_FROM), measured from
            # there so that cost and slope both start from zero. Measured from 0, each report added 0.018 of its weight to
            # the cost the moment the model passed the limit, which no gradient shows and the line search reads as a failed step.
            wt_c = cp.where(is_ca & (z_mod > NO_ECHO_FROM), z_slot.weight * np.float32(w_clear), np.float32(0.0))
            j_c, g_c = huber_loss_and_grad(z_mod, cp.full_like(z_slot.z_obs, NO_ECHO_FROM), z_slot.inv_sigma, wt_c, huber_z)
            costs["Jo_nexrad_clear"] += j_c
            g_obs_tot += g_c

        dJ_dZ_cnz = cp.zeros_like(z3d_cnz)
        z_slot.interp.adj(g_obs_tot, dJ_dZ_cnz)
        ar = cp.empty_like(rho_cnz)
        at = cp.empty_like(temp_cnz)
        _, g_sr_cnz, g_ss_cnz, g_sg_cnz = tempo_refl_fwd_adj_s(
            sr_cnz, ss_cnz, sg_cnz, rho_cnz, temp_cnz, n0r_cnz, n0g_cnz, rhog_cnz,
            dJ_dZ_cnz, z_floor=1.0, hail_share=hail_cnz, thermo_grads=(ar, at),
        )
        dr, drt, dq = _thermo_reverse(rho_zz, rt, sc[0], temp, p, exner, at.T)
        cot_rho[:, :nC] += dr + ar.T * model.zz_d
        cot_rt[:, :nC] += drt
        cot_sc[0, :, :nC] += dq
        del ar, at, dr, drt, dq
        # Exact chain rule: dJ/dq = (dJ/ds) / (2 * s) (smooth & non-zero even at q=0 because Q_EPS > 0)
        # Mask where sc < 0 (active clamp)
        mr = (sc[2] >= np.float32(0.0)).astype(np.float32)
        ms = (sc[4] >= np.float32(0.0)).astype(np.float32)
        mg = (sc[5] >= np.float32(0.0)).astype(np.float32)
        cot_sc[2, :, :nC] += (g_sr_cnz / (np.float32(2.0) * sr_cnz)).T * mr
        cot_sc[4, :, :nC] += (g_ss_cnz / (np.float32(2.0) * ss_cnz)).T * ms
        cot_sc[5, :, :nC] += (g_sg_cnz / (np.float32(2.0) * sg_cnz)).T * mg

    # --- 2. 3D 9-Radar NEXRAD Multi-Doppler Radial Velocity Vr ---
    if vr_slot is not None and vr_slot.interp.nObs > 0 and w_vr > 0.0:
        # Compute u_e = rho_u / rho_edge, (u_c, v_c) = edge_to_cell_uv(u_e)
        rho_e = cp.maximum(
            np.float32(1e-5),
            model.w0_e_d[None, :] * rho_zz[:, model.coe_c0_d] + model.w1_e_d[None, :] * rho_zz[:, model.coe_c1_d],
        )
        u_e_pad = cp.zeros((nz, model.n_edges_pad), dtype=cp.float32)
        u_e_pad[:, :nE] = ru / rho_e
        u_c, v_c = model.edge_to_cell_uv(u_e_pad)  # (nz, nC)

        # Compute w_if = rho_w / rho_if, w_mid = 0.5*(w_if[:-1] + w_if[1:])
        rho_if = cp.empty((nz + 1, nC), dtype=cp.float32)
        rho_if[0] = rho_zz[0]
        rho_if[1:nz] = model.fzm_d[1:nz, None] * rho_zz[1:nz] + model.fzp_d[1:nz, None] * rho_zz[0:nz - 1]
        rho_if[nz] = rho_zz[nz - 1]
        rho_if = cp.maximum(np.float32(1e-5), rho_if)
        w_if = rw / rho_if
        w_mid = np.float32(0.5) * (w_if[:-1] + w_if[1:])  # (nz, nC)

        u_cnz = cp.ascontiguousarray(u_c.T)
        v_cnz = cp.ascontiguousarray(v_c.T)
        w_cnz = cp.ascontiguousarray(w_mid.T)
        u_o = vr_slot.interp.fwd(u_cnz)
        v_o = vr_slot.interp.fwd(v_cnz)
        w_o = vr_slot.interp.fwd(w_cnz)
        vr_mod = u_o * vr_slot.sin_az_cos_el + v_o * vr_slot.cos_az_cos_el + w_o * vr_slot.sin_el

        j_vr, g_vr = huber_loss_and_grad(
            vr_mod, vr_slot.vr_obs, vr_slot.inv_sigma, vr_slot.weight * np.float32(w_vr), huber_vr
        )
        costs["Jo_nexrad_vr"] += j_vr

        au_cnz = cp.zeros_like(u_cnz)
        av_cnz = cp.zeros_like(v_cnz)
        aw_cnz = cp.zeros_like(w_cnz)
        vr_slot.interp.adj(g_vr * vr_slot.sin_az_cos_el, au_cnz)
        vr_slot.interp.adj(g_vr * vr_slot.cos_az_cos_el, av_cnz)
        vr_slot.interp.adj(g_vr * vr_slot.sin_el, aw_cnz)

        # Backprop through edge_to_cell_uv and u_e = rho_u / rho_e
        adj_ue_pad = model.edge_to_cell_uv_adj(cp.ascontiguousarray(au_cnz.T), cp.ascontiguousarray(av_cnz.T))
        adj_ue = adj_ue_pad[:, :nE]
        cot_ru[:, :nE] += adj_ue / rho_e
        # Exact rho contribution from u_e = rho_u / rho_e: d(u_e)/d(rho_e) = -u_e / rho_e
        adj_rho_e = -adj_ue * u_e_pad[:, :nE] / rho_e * (rho_e > np.float32(1.e-5))
        # adj_rho_e to its two cells, each cell summing its edges in a fixed order (det_scatter)
        edges_to_cells(model, cp.ascontiguousarray(adj_rho_e), model.w0_e_d, model.w1_e_d, cot_rho[:, :nC], "w0w1")

        # Backprop through w_mid = 0.5*(w_if[:-1] + w_if[1:]), w_if = rho_w / rho_if
        aw_mid = cp.ascontiguousarray(aw_cnz.T)
        aw_if = cp.zeros((nz + 1, nC), dtype=cp.float32)
        aw_if[:-1] += np.float32(0.5) * aw_mid
        aw_if[1:] += np.float32(0.5) * aw_mid
        cot_rw[:, :nC] += aw_if / rho_if
        _add_interface_density(model, cot_rho[:, :nC], rho_if, w_if, aw_if)

    # --- 3. NEXRAD-only 3D In-Cloud Moisture RH (where NEXRAD Z >= 20 dBZ, zero MRMS) ---
    if rh_slot is not None and rh_slot.n_obs > 0 and w_rh > 0.0:
        qvs = compute_qvs_gpu(temp, p)
        ci = rh_slot.cell_idx
        ki = rh_slot.lev_idx
        qv_o = qv[ki, ci]
        qvs_o = qvs[ki, ci]
        rh_mod = qv_o / qvs_o
        # Asymmetric in-cloud moistening: only pull up when rh_mod < rh_target
        wt_rh = cp.where(rh_mod < rh_slot.rh_target, rh_slot.weight * np.float32(w_rh), np.float32(0.0))
        j_rh, g_rh = huber_loss_and_grad(rh_mod, rh_slot.rh_target, rh_slot.inv_sigma, wt_rh, 3.0)
        costs["Jo_nexrad_rh"] += j_rh
        obs = (ki, ci)
        st, sp = _log_qvs_slopes(temp[obs], p[obs])
        dlog = -g_rh * rh_mod
        dr, drt, dq = _thermo_reverse(rho_zz[obs], rt[obs], sc[0][obs], temp[obs], p[obs],
                                      exner[obs], dlog * st, dlog * sp, g_rh / qvs_o)
        add_at_each(obs, (cot_rho, dr), (cot_rt, drt), (cot_sc[0], dq))

    # --- 4. Strictly 80% Training ASOS Surface Obs (20% Holdout never Touched) ---
    if asos_slot is not None and asos_slot.n_obs > 0 and w_asos > 0.0:
        ci = asos_slot.cell_idx
        t0 = temp[0, ci]
        q0 = qv[0, ci]
        # Reconstruct level-0 cell winds
        rho_e0 = cp.maximum(
            np.float32(1e-5),
            model.w0_e_d * rho_zz[0, model.coe_c0_d] + model.w1_e_d * rho_zz[0, model.coe_c1_d],
        )
        u_e_pad = cp.zeros((nz, model.n_edges_pad), dtype=cp.float32)
        u_e_pad[0, :nE] = ru[0] / rho_e0
        u_c0, v_c0 = model.edge_to_cell_uv(u_e_pad)
        u0 = u_c0[0, ci]
        v0 = v_c0[0, ci]

        wt_t = asos_slot.valid_t * np.float32(w_asos)
        wt_q = asos_slot.valid_qv * np.float32(w_asos)
        wt_uv = asos_slot.valid_uv * np.float32(w_asos)

        jt, gt = huber_loss_and_grad(t0, asos_slot.t_obs, cp.full_like(t0, np.float32(1.0 / 1.5)), wt_t, 3.0)
        jq, gq = huber_loss_and_grad(q0, asos_slot.qv_obs, cp.full_like(q0, np.float32(1.0 / 0.0012)), wt_q, 3.0)
        ju, gu = huber_loss_and_grad(u0, asos_slot.u_obs, cp.full_like(u0, np.float32(1.0 / 2.0)), wt_uv, 3.0)
        jv, gv = huber_loss_and_grad(v0, asos_slot.v_obs, cp.full_like(v0, np.float32(1.0 / 2.0)), wt_uv, 3.0)
        costs["Jo_asos"] += jt + jq + ju + jv

        dr, drt, dq = _thermo_reverse(rho_zz[0, ci], rt[0, ci], sc[0, 0, ci], t0,
                                      p[0, ci], exner[0, ci], gt, aq=gq)
        add_at_each(ci, (cot_rt[0, :nC], drt), (cot_rho[0, :nC], dr), (cot_sc[0, 0, :nC], dq))

        au_cell = cp.zeros((nz, nC), dtype=cp.float32)
        av_cell = cp.zeros((nz, nC), dtype=cp.float32)
        add_at_each(ci, (au_cell[0], gu), (av_cell[0], gv))
        adj_ue_pad = model.edge_to_cell_uv_adj(au_cell, av_cell)
        adj_ue0 = adj_ue_pad[0, :nE]
        cot_ru[0, :nE] += adj_ue0 / rho_e0
        adj_re0 = -adj_ue0 * u_e_pad[0, :nE] / rho_e0 * (rho_e0 > np.float32(1.e-5))
        edges_to_cells(model, cp.ascontiguousarray(adj_re0), model.w0_e_d, model.w1_e_d, cot_rho[0, :nC], "w0w1")

    return costs, {
        "rho": cot_rho,
        "rho_theta": cot_rt,
        "rho_u": cot_ru,
        "rho_w": cot_rw,
        "scalars": cot_sc,
    }


@dataclass
class ControlConfig:
    sigma_u: float = 2.5
    sigma_v: float = 2.5
    sigma_w: float = 0.8
    sigma_th: float = 1.0
    sigma_qv: float = 0.0018
    sigma_sr: float = 0.024
    sigma_ss: float = 0.020
    sigma_sg: float = 0.024
    scales_dyn: Tuple[Tuple[float, int, int], ...] = ((0.35, 3, 1), (0.35, 10, 2), (0.30, 36, 3))
    scales_hyd: Tuple[Tuple[float, int, int], ...] = ((0.60, 2, 1), (0.30, 6, 1), (0.10, 16, 2))
    jb_weight: float = 1.0
    couple_nr_to_qr: bool = True
    true_spread: bool = False  # the sigmas are the spread itself (true_spread.py)


def coupled_rain_number(qr_new: cp.ndarray, qr0: cp.ndarray, nr0: cp.ndarray, n0r: cp.ndarray, rho: cp.ndarray) -> Tuple[cp.ndarray, cp.ndarray]:
    """The drop number (per kg) that goes with rain the control changed, and its slope d nr / d qr.

    Added rain gets the drops the reflectivity operator reads it with (intercept ``n0r``), the forecast's own rain keeps
    its drops, and rain taken away takes its drops along. The breakage this prevents: the number was the difference of two
    values each read at 1e-4 kg/kg more rain than there is, to keep the slope finite, and that difference holds few drops:
    0.19 of the right number at 0.1 g/kg of new rain, 0.46 at 1 g/kg. The rain fell at 6.3 m/s for 4.3 and evaporated at
    half its rate inside the window. Here 1e-5 is enough, because the added part starts at zero with the added mass (0.93
    and 0.99 of the right number)."""
    eps = np.float32(1.0e-5)
    pref = cp.power(n0r, np.float32(0.75)) / np.float32((math.pi * 1000.0) ** 0.25)
    full = pref * cp.power(rho * (qr_new + eps), np.float32(0.25)) / rho
    more = (qr_new > qr0) | (qr0 <= np.float32(0.0))
    old_share = cp.where(more, (qr0 + eps) / (qr_new + eps), np.float32(1.0))
    kept = cp.where(more, np.float32(1.0), (qr_new + eps) / (qr0 + eps))
    raw = nr0 * kept + full * (np.float32(1.0) - old_share)
    ok = ((raw >= np.float32(0.0)) & (raw <= np.float32(1.0e6))).astype(np.float32)
    slope = cp.where(more, full / (qr_new + eps) * (np.float32(0.25) * (np.float32(1.0) - old_share) + old_share), nr0 / (qr0 + eps)) * ok
    return cp.clip(raw, np.float32(0.0), np.float32(1.0e6)), slope


class ControlToMpasTransform:
    """Smooth, invertible, zero-shock transform v -> dx0 -> MPAS prognostic x0_pad
    plus its exact analytical adjoint.

    Control vector v has 8 fields of shape (nCells, nz) in pure FP32:
      [v_u, v_v, v_w, v_th, v_qv, v_sr, v_ss, v_sg]
    Zero-shock invariant: at v == 0, x0_pad == bg_pad bitwise (0.000e+00 increment).
    """

    def __init__(
        self,
        model: RegionalCompiledHrrrv5Model,
        geom: MpasGpuGeometry,
        cfg: ControlConfig,
    ) -> None:
        self.model = model
        self.geom = geom
        self.cfg = cfg
        self.nC = model.n_cells
        self.nz = model.nz
        self.n_fields = 8
        self.field_size = self.nC * self.nz
        self.total_size = self.n_fields * self.field_size

        self.B_dyn = MultiScaleMpasB(geom, cfg.scales_dyn)
        self.B_hyd = MultiScaleMpasB(geom, cfg.scales_hyd)
        if cfg.true_spread:
            from .true_spread import ScaledAverages

            self.B_dyn, self.B_hyd = ScaledAverages(self.B_dyn), ScaledAverages(self.B_hyd)

        # Background padded state and extracted unpadded physical fields
        self.bg_pad = model.get_bg_padded_gpu()
        rho_zz0 = self.bg_pad["rho"][:, :self.nC]
        rt0 = self.bg_pad["rho_theta"][:, :self.nC]
        sc0 = self.bg_pad["scalars"][:, :, :self.nC]

        self.rho_zz0 = rho_zz0.copy()
        self.qv0 = cp.maximum(np.float32(1e-7), sc0[0]).copy()
        self.th0 = (rt0 / cp.maximum(np.float32(1e-5), rho_zz0)) / (np.float32(1.0) + np.float32(RVORD) * self.qv0)
        self.qr0 = cp.maximum(np.float32(0.0), sc0[2]).copy()
        self.qs0 = cp.maximum(np.float32(0.0), sc0[4]).copy()
        self.qg0 = cp.maximum(np.float32(0.0), sc0[5]).copy()
        self.sr0 = cp.sqrt(self.qr0 + np.float32(Q_EPS_R))
        self.ss0 = cp.sqrt(self.qs0 + np.float32(Q_EPS_S))
        self.sg0 = cp.sqrt(self.qg0 + np.float32(Q_EPS_G))

        # Background 2-moment TEMPO closure parameters (N0r, N0g, rhog) in (nCells, nz)
        rho_dry0_np = cp.asnumpy((rho_zz0 * model.zz_d).T)
        qr0_np = cp.asnumpy(self.qr0.T)
        nr0_np = cp.asnumpy(sc0[7].T)
        qg0_np = cp.asnumpy(self.qg0.T)
        self.echo_kinds = EchoKinds(model, qr0_np, nr0_np, qg0_np, rho_dry0_np)
        self.n0r_cnz, self.n0g_cnz, self.rhog_cnz, self.hail_cnz = self.echo_kinds.start
        self.n0r_nzc = cp.ascontiguousarray(self.n0r_cnz.T)
        self.rho_dry0 = (rho_zz0 * model.zz_d).copy()
        self.qv_shape = moisture_spread_shape(self.rho_dry0, self.th0, self.qv0, cp.asarray(geom.z_agl)[:self.nC].T)
        near_freezing = storm_rules_of(model).rain_added_near_freezing_or_warmer_only
        self.qr_shape = rain_spread_shape(self.rho_dry0, self.th0, self.qv0, self.qr0) if near_freezing else cp.ones_like(self.qr0)

        # Interior mask in (nz, nCells)
        self.int_mask_nzc = model.cell_keep_d[:self.nC][None, :]  # (1, nC)

    def _unpack_v(self, v_flat: cp.ndarray) -> List[cp.ndarray]:
        return [v_flat[i * self.field_size:(i + 1) * self.field_size].reshape(self.nC, self.nz) for i in range(self.n_fields)]

    def forward(self, v_flat: cp.ndarray) -> Tuple[Dict[str, cp.ndarray], Dict[str, Any]]:
        """Map control vector v_flat -> MPAS padded prognostic state x0_pad + cache for exact adjoint."""
        vs = self._unpack_v(v_flat)
        c = self.cfg

        # Apply multi-scale Voronoi B^{1/2} in (nCells, nz), then transpose to (nz, nCells) & apply interior mask
        du = self.B_dyn.apply_sqrt(vs[0]).T * np.float32(c.sigma_u) * self.int_mask_nzc
        dv = self.B_dyn.apply_sqrt(vs[1]).T * np.float32(c.sigma_v) * self.int_mask_nzc
        dw = self.B_dyn.apply_sqrt(vs[2]).T * np.float32(c.sigma_w) * self.int_mask_nzc
        dth = self.B_dyn.apply_sqrt(vs[3]).T * np.float32(c.sigma_th) * self.int_mask_nzc
        dqv = self.B_dyn.apply_sqrt(vs[4]).T * np.float32(c.sigma_qv) * self.int_mask_nzc * self.qv_shape
        dsr = self.B_hyd.apply_sqrt(vs[5]).T * np.float32(c.sigma_sr) * self.int_mask_nzc * self.qr_shape
        dss = self.B_hyd.apply_sqrt(vs[6]).T * np.float32(c.sigma_ss) * self.int_mask_nzc
        dsg = self.B_hyd.apply_sqrt(vs[7]).T * np.float32(c.sigma_sg) * self.int_mask_nzc

        # Build padded prognostic state starting from exact bg_pad (guarantees 0.000e+00 at v==0)
        x0 = {k: self.bg_pad[k].copy() for k in PROG_KEYS}

        # 1. Horizontal wind: du_edge = cell_uv_to_edge(du, dv), drho_u = rho_edge0 * du_edge * edge_keep
        du_edge_pad = self.model.cell_uv_to_edge(cp.ascontiguousarray(du), cp.ascontiguousarray(dv))
        x0["rho_u"][:, :self.model.n_edges] += (
            du_edge_pad[:, :self.model.n_edges] * self.model.rho_edge0_d * self.model.edge_keep_d[None, :self.model.n_edges]
        )

        # 2. Vertical velocity: map cell-mid dw (nz, nC) -> interior interfaces (1..nz-1) linearly
        #    dw_if[1:nz] = 0.5*(dw[0:nz-1] + dw[1:nz]), drho_w = rho_if0 * dw_if
        dw_if = cp.zeros((self.nz + 1, self.nC), dtype=cp.float32)
        dw_if[1:self.nz] = np.float32(0.5) * (dw[0:self.nz - 1] + dw[1:self.nz])
        x0["rho_w"][:, :self.nC] += dw_if * self.model.rho_if0_d

        # 3. Moisture & potential temperature (exact Rv/Rd = 461.6/287.0, zero-shock at dth=dqv=0)
        qv_raw = self.qv0 + dqv
        qv_mask = (qv_raw >= np.float32(1e-7)) & (qv_raw <= np.float32(0.035))
        qv_new = cp.clip(qv_raw, np.float32(1e-7), np.float32(0.035))
        th_new = self.th0 + dth
        # Note: exact increment delta(rho_theta) = rho_zz0 * (th_new*(1+RVORD*qv_new) - th0*(1+RVORD*qv0))
        # Using explicit difference guarantees exact bitwise 0.0 at v == 0.
        d_thm = (th_new * (np.float32(1.0) + np.float32(RVORD) * qv_new)) - (self.th0 * (np.float32(1.0) + np.float32(RVORD) * self.qv0))
        x0["rho_theta"][:, :self.nC] += self.rho_zz0 * d_thm
        x0["scalars"][0, :, :self.nC] = qv_new

        # 4. Non-singular sqrt(q) hydrometeor transform:
        #    s_new = max(s_min, s0 + ds); q_new = max(0, s_new^2 - q_eps)
        #    At ds == 0: s_new == s0 -> s_new^2 - q_eps == q0 (exact zero-shock)
        s_min_r = np.float32(math.sqrt(Q_EPS_R))
        s_min_s = np.float32(math.sqrt(Q_EPS_S))
        s_min_g = np.float32(math.sqrt(Q_EPS_G))

        sr_raw = self.sr0 + dsr
        ss_raw = self.ss0 + dss
        sg_raw = self.sg0 + dsg
        sr_pos = (sr_raw > s_min_r).astype(np.float32)
        ss_pos = (ss_raw > s_min_s).astype(np.float32)
        sg_pos = (sg_raw > s_min_g).astype(np.float32)

        sr_new = cp.maximum(s_min_r, sr_raw)
        ss_new = cp.maximum(s_min_s, ss_raw)
        sg_new = cp.maximum(s_min_g, sg_raw)

        qr_new = cp.maximum(np.float32(0.0), sr_new * sr_new - np.float32(Q_EPS_R))
        qs_new = cp.maximum(np.float32(0.0), ss_new * ss_new - np.float32(Q_EPS_S))
        qg_new = cp.maximum(np.float32(0.0), sg_new * sg_new - np.float32(Q_EPS_G))

        # Only overwrite where ds != 0 so bitwise 0.0 holds at v == 0
        x0["scalars"][2, :, :self.nC] = cp.where(dsr != np.float32(0.0), qr_new, x0["scalars"][2, :, :self.nC])
        x0["scalars"][4, :, :self.nC] = cp.where(dss != np.float32(0.0), qs_new, x0["scalars"][4, :, :self.nC])
        x0["scalars"][5, :, :self.nC] = cp.where(dsg != np.float32(0.0), qg_new, x0["scalars"][5, :, :self.nC])

        dnr_dqr = cp.zeros_like(qr_new)
        if c.couple_nr_to_qr:
            nr_new, dnr_dqr = coupled_rain_number(qr_new, self.qr0, self.bg_pad["scalars"][7, :, :self.nC], self.n0r_nzc, self.rho_dry0)
            x0["scalars"][7, :, :self.nC] = cp.where(dsr != np.float32(0.0), nr_new, x0["scalars"][7, :, :self.nC])

        cache = {
            "th_new": th_new,
            "qv_new": qv_new,
            "qv_mask": qv_mask.astype(np.float32),
            "sr_new": sr_new,
            "ss_new": ss_new,
            "sg_new": sg_new,
            "sr_pos": sr_pos,
            "ss_pos": ss_pos,
            "sg_pos": sg_pos,
            "dnr_dqr": dnr_dqr,
        }
        return x0, cache

    def adjoint(self, xbar_pad: Mapping[str, cp.ndarray], cache: Mapping[str, Any]) -> cp.ndarray:
        """Exact adjoint of forward(): maps xbar_pad -> grad_v_flat."""
        c = self.cfg
        nC = self.nC
        nE = self.model.n_edges

        # 1. rho_u -> (du, dv)
        adj_ue_pad = cp.zeros((self.nz, self.model.n_edges_pad), dtype=cp.float32)
        adj_ue_pad[:, :nE] = xbar_pad["rho_u"][:, :nE] * self.model.rho_edge0_d * self.model.edge_keep_d[None, :nE]
        adj_du, adj_dv = self.model.cell_uv_to_edge_adj(adj_ue_pad)

        # 2. rho_w -> dw
        adj_dw_if = xbar_pad["rho_w"][:, :nC] * self.model.rho_if0_d
        adj_dw = cp.zeros((self.nz, nC), dtype=cp.float32)
        adj_dw[0:self.nz - 1] += np.float32(0.5) * adj_dw_if[1:self.nz]
        adj_dw[1:self.nz] += np.float32(0.5) * adj_dw_if[1:self.nz]

        # 3. rho_theta & qv -> (dth, dqv)
        adj_rt = xbar_pad["rho_theta"][:, :nC]
        th_new = cache["th_new"]
        qv_new = cache["qv_new"]
        adj_dth = adj_rt * self.rho_zz0 * (np.float32(1.0) + np.float32(RVORD) * qv_new)
        adj_dqv = (xbar_pad["scalars"][0, :, :nC] + adj_rt * self.rho_zz0 * th_new * np.float32(RVORD)) * cache["qv_mask"] * self.qv_shape

        # 4. Hydrometeors (qr, qs, qg, + coupled nr) -> (dsr, dss, dsg)
        adj_qr = xbar_pad["scalars"][2, :, :nC] + xbar_pad["scalars"][7, :, :nC] * cache["dnr_dqr"]
        adj_qs = xbar_pad["scalars"][4, :, :nC]
        adj_qg = xbar_pad["scalars"][5, :, :nC]

        adj_dsr = adj_qr * (np.float32(2.0) * cache["sr_new"]) * cache["sr_pos"]
        adj_dss = adj_qs * (np.float32(2.0) * cache["ss_new"]) * cache["ss_pos"]
        adj_dsg = adj_qg * (np.float32(2.0) * cache["sg_new"]) * cache["sg_pos"]

        # Mask interior, transpose to (nCells, nz), multiply sigma, apply the transpose of B^{1/2}
        g_fields = [
            self.B_dyn.apply_sqrt_t(cp.ascontiguousarray((adj_du * self.int_mask_nzc).T)) * np.float32(c.sigma_u),
            self.B_dyn.apply_sqrt_t(cp.ascontiguousarray((adj_dv * self.int_mask_nzc).T)) * np.float32(c.sigma_v),
            self.B_dyn.apply_sqrt_t(cp.ascontiguousarray((adj_dw * self.int_mask_nzc).T)) * np.float32(c.sigma_w),
            self.B_dyn.apply_sqrt_t(cp.ascontiguousarray((adj_dth * self.int_mask_nzc).T)) * np.float32(c.sigma_th),
            self.B_dyn.apply_sqrt_t(cp.ascontiguousarray((adj_dqv * self.int_mask_nzc).T)) * np.float32(c.sigma_qv),
            self.B_hyd.apply_sqrt_t(cp.ascontiguousarray((adj_dsr * self.int_mask_nzc * self.qr_shape).T)) * np.float32(c.sigma_sr),
            self.B_hyd.apply_sqrt_t(cp.ascontiguousarray((adj_dss * self.int_mask_nzc).T)) * np.float32(c.sigma_ss),
            self.B_hyd.apply_sqrt_t(cp.ascontiguousarray((adj_dsg * self.int_mask_nzc).T)) * np.float32(c.sigma_sg),
        ]
        return cp.concatenate([g.ravel() for g in g_fields]).astype(cp.float32)


def trace_rain_number(qr: np.ndarray, nr: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Drop number (per kg) for the analysis file: raised to the standard spectrum where trace rain has almost no drops.

    THE BREAKAGE THIS PREVENTS: the inner model's smoothed switches leave about 2e-6 kg/kg of rain with 0.1 drops per kg
    over most dry columns. So few drops for that rain are very large ones, and a map of the analysis showed 15 to
    30 dBZ over dry land. Where rain is under 1e-5 kg/kg and its intercept N0 is under 1e6 m^-4, the number becomes that
    of N0 = 8e6 m^-4 (Marshall and Palmer). The rain amount and every other point stay as analysed. On two model
    states of a summer case no column over 30 dBZ changed; at a limit of 1e-4 the edges of real storms did.
    """
    q, n, r = (np.asarray(x, dtype=np.float64) for x in (qr, nr, rho))
    water = np.maximum(r * q, 1.0e-15)
    per_m3 = np.maximum(n * r, 1.0e-12)
    n0 = per_m3 * np.cbrt(np.pi * 1000.0 * per_m3 / water)
    standard = 8.0e6 / (np.pi * 1000.0 * 8.0e6 / water) ** 0.25 / r
    thin = (q > 1.0e-12) & (q < 1.0e-5) & (n0 < 1.0e6)
    return np.where(thin, np.maximum(n, standard), n).astype(np.asarray(nr).dtype)


def file_vertical_wind(model: Any, rho_zz: np.ndarray, rho_u: np.ndarray, rho_w: np.ndarray) -> np.ndarray:
    """Vertical wind in m/s on the level faces, from the model's own momenta (all host arrays, levels first).

    MPAS holds rho_w = zz (rho_zz w - sum over the cell's edges of rho_u times the slope term zb + or - zb3), and every
    reader of a start file applies that to the file's w (atm_init_coupled_diagnostics). The file therefore needs the
    inverse, atm_recover_large_step_variables, which the engine has; rho_w / rho_zz alone leaves out the wind blowing up
    the slope and the layer metric zz.
    """
    from types import SimpleNamespace

    from woof.hex.moving_velocity import recover_vertical_velocity

    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
    v = model.vertical
    vertical = SimpleNamespace(
        fzm=f32(v.fzm), fzp=f32(v.fzp), zz=f32(v.zz), cf1=float(v.cf1), cf2=float(v.cf2), cf3=float(v.cf3)
    )
    state = SimpleNamespace(rho=f32(np.maximum(1e-6, rho_zz)), rho_u=f32(rho_u), rho_w=f32(rho_w))
    return recover_vertical_velocity(state, vertical, model.mesh.arrays, model.terrain).astype(np.float64)


def write_trajectory_endpoint_to_init_nc(
    model: RegionalCompiledHrrrv5Model,
    endpoint_pad: Mapping[str, cp.ndarray],
    template_init_nc: Path,
    out_nc: Path,
    stamp_mpas: str,
) -> Dict[str, Any]:
    """Write the converged nonlinear trajectory endpoint directly into MPAS init/analysis NetCDF.
    zero post-hoc hydrometeor painting. Preserves exact Rv/Rd = 461.6/287.0 and exact TEMPO 2M moments."""
    import shutil
    out_nc.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(template_init_nc, out_nc)

    nC = model.n_cells
    nE = model.n_edges
    nz = model.nz

    rho_zz = cp.asnumpy(endpoint_pad["rho"][:, :nC]).astype(np.float64)        # (nz, nC)
    rt = cp.asnumpy(endpoint_pad["rho_theta"][:, :nC]).astype(np.float64)     # (nz, nC)
    ru = cp.asnumpy(endpoint_pad["rho_u"][:, :nE]).astype(np.float64)         # (nz, nE)
    rw = cp.asnumpy(endpoint_pad["rho_w"][:, :nC]).astype(np.float64)         # (nz+1, nC)
    sc = cp.asnumpy(endpoint_pad["scalars"][:, :, :nC]).astype(np.float64)    # (8, nz, nC)
    zz = np.asarray(model.vertical.zz, dtype=np.float64)                      # (nz, nC)

    qv = np.clip(sc[0], 1e-7, 0.035)
    qc = np.maximum(0.0, sc[1])
    qr = np.maximum(0.0, sc[2])
    qi = np.maximum(0.0, sc[3])
    qs = np.maximum(0.0, sc[4])
    qg = np.maximum(0.0, sc[5])
    ni = np.maximum(0.0, sc[6])
    nr = np.maximum(0.0, sc[7])

    rho_dry = np.maximum(0.02, rho_zz * zz)
    thm = rt / np.maximum(1e-6, rho_zz)
    theta = thm / (1.0 + RVORD * qv)

    # Edge velocity u = rho_u / rho_edge
    coe_c0 = cp.asnumpy(model.coe_c0_d)
    coe_c1 = cp.asnumpy(model.coe_c1_d)
    w0 = cp.asnumpy(model.w0_e_d)
    w1 = cp.asnumpy(model.w1_e_d)
    # Inverse of the reader (atm_init_coupled_diagnostics: ru = u * half the sum of the two densities). An outermost edge has
    # one cell and gets half of its density there; with the whole density here the file held half the wind on that ring.
    rho_e = np.maximum(1e-6, 0.5 * ((w0 > 0)[None, :] * rho_zz[:, coe_c0] + (w1 > 0)[None, :] * rho_zz[:, coe_c1]))
    u_edge = ru / rho_e

    # The file's w is the wind along the true vertical; rho_w is the mass flux through the model's sloping levels.
    w_if = file_vertical_wind(model, rho_zz, ru, rw)

    # Reconstruct cell winds for diagnostics
    u_e_pad = cp.zeros((nz, model.n_edges_pad), dtype=cp.float32)
    u_e_pad[:, :nE] = cp.asarray(u_edge.astype(np.float32))
    u_c_d, v_c_d = model.edge_to_cell_uv(u_e_pad)
    u_cell = cp.asnumpy(u_c_d).T  # (nC, nz)
    v_cell = cp.asnumpy(v_c_d).T

    # The forecast's own rain and graupel in the file keep their number (and volume); what the analysis adds gets those of
    # the reflectivity operator, whose rain intercept is the forecast's. The breakage this prevents, for rain: the number
    # the inner model carried went into the file. Its smoothed microphysics loses drops, so the added rain stood there in
    # drops of 2 mm where the forecast's are 0.8 mm. The solver, which reads a fixed intercept, had fitted 20 dBZ; the
    # forecast began with 35 (21 Dec 2026 04Z: 772 columns of 30 dBZ, the radar 2, with this rule 13).
    with nc.Dataset(str(out_nc)) as ds:
        old = lambda *names: next((np.asarray(ds[n][0], dtype=np.float64) for n in names if n in ds.variables), np.zeros_like(qg.T))
        qr_old, nr_old, qg_old = old("qr"), old("nr", "qnrain"), old("qg")
        # The kinds the solver read at the window's end. A caller without them has the one law the solver fitted added graupel
        # with (the start of the window); only a caller with neither gets those of the file itself. Breakage prevented: on
        # 20 Aug 2026 the solver took 1e5 m^-4 and 800 kg/m3, the file 3.7e6 and 600: 14 times the particles, and the
        # forecast drew the same graupel 7 dB weaker than it had been fitted.
        fitted = getattr(model, "graupel_closure", None)
        kinds = getattr(model, "echo_kinds", None) or (particle_kinds_of_files(ds) if fitted is None else None)
        if kinds is not None:
            n0r_np, n0g_np, rhog_np, hail = kinds[-1]
        else:
            added = fitted or graupel_closure_of_file(ds)
            n0r_np, n0g_np, rhog_np = extract_bg_n0_rhog(qr_old, nr_old, qg_old, None, None, rho_dry.T, added)
            hail = added.hail
        nr_new, ng_new, qb_new = consistent_tempo_moments_from_q(qr.T, qg.T, rho_dry.T, n0r_np, n0g_np, rhog_np, hail)
        if storm_rules_of(model).added_rain_has_forecast_drops:
            nr = carried_moment(qr.T, qr_old, nr_old, nr_new).T
        ng_cons = carried_moment(qg.T, qg_old, old("ng", "qngraupel"), ng_new)
        qb_cons = carried_moment(qg.T, qg_old, old("volg", "qvolg"), qb_new / file_volume_litres())

        qc_old = old("qc")
        aerosol, xland = old("nwfa"), np.asarray(ds["xland"][0], dtype=np.float64) if "xland" in ds.variables else np.ones(nC)
        nc_cons = cloud_droplet_number(qc.T, qc_old, old("nc"), rho_dry.T, aerosol, xland)
        kelvin = theta * np.power(np.maximum(1e-6, RD * rho_dry * thm / P0), GAMMA * RCP)
        ni = bounded_crystal_number(qi.T, ni.T, old("qi"), old("ni", "qnice"), rho_dry.T, kelvin.T).T

    nr = trace_rain_number(qr, nr, rho_dry)

    # Transpose all cell/edge arrays from (nz, n) -> (n, nz) for MPAS NetCDF layout
    with nc.Dataset(str(out_nc), "r+") as ds:
        def _put(name: str, arr_cnz: np.ndarray) -> None:
            if name in ds.variables:
                ds[name][0] = arr_cnz.astype(np.float32)

        _put("theta", theta.T)
        _put("rho", rho_dry.T)
        _put("rho_zz", rho_zz.T)
        _put("u", u_edge.T)
        _put("w", w_if.T)
        _put("qv", qv.T)
        _put("qc", qc.T)
        _put("qr", qr.T)
        _put("qi", qi.T)
        _put("qs", qs.T)
        _put("qg", qg.T)
        _put("nc", nc_cons)
        _put("ni", ni.T)
        _put("nr", nr.T)
        _put("qnrain", nr.T)
        _put("qnice", ni.T)
        _put("ng", ng_cons)
        _put("qngraupel", ng_cons)
        _put("volg", qb_cons)
        _put("qvolg", qb_cons)
        ds.setncattr(ANALYSED_NUMBERS_ATTRIBUTE, " ".join(ANALYSED_NUMBERS))
        _put("uReconstructZonal", u_cell)
        _put("uReconstructMeridional", v_cell)

        # Update derived 3D pressure & exner consistently (zero-shock MPAS EOS)
        pres = P0 * np.power(np.maximum(1e-6, RD * rho_dry * theta * (1.0 + RVORD * qv) / P0), GAMMA)
        exner = np.power(np.maximum(100.0, pres) / P0, RCP)
        if "pressure" in ds.variables:
            ds["pressure"][0] = pres.T.astype(np.float32)
        if "exner" in ds.variables:
            ds["exner"][0] = exner.T.astype(np.float32)
        if "pressure_p" in ds.variables and "pressure_base" in ds.variables:
            pb = np.asarray(ds["pressure_base"][0], dtype=np.float64)
            ds["pressure_p"][0] = (pres.T - pb).astype(np.float32)
        if "exner_base" in ds.variables and "exner" in ds.variables:
            pass
        if "xtime" in ds.variables:
            ds["xtime"][0, :] = np.array(list(stamp_mpas.ljust(64)), dtype="S1")

    n_nan = int(
        np.sum(~np.isfinite(theta)) + np.sum(~np.isfinite(rho_dry))
        + np.sum(~np.isfinite(u_edge)) + np.sum(~np.isfinite(w_if))
        + np.sum(~np.isfinite(qv)) + np.sum(~np.isfinite(qr))
        + np.sum(~np.isfinite(qs)) + np.sum(~np.isfinite(qg))
    )
    return {
        "nan_count": n_nan,
        "w_max_ms": round(float(np.max(w_if)), 3),
        "w_min_ms": round(float(np.min(w_if)), 3),
        "qr_max_gkg": round(float(np.max(qr) * 1000.0), 3),
        "qs_max_gkg": round(float(np.max(qs) * 1000.0), 3),
        "qg_max_gkg": round(float(np.max(qg) * 1000.0), 3),
        "theta_min_K": round(float(np.min(theta)), 2),
        "theta_max_K": round(float(np.max(theta)), 2),
    }
