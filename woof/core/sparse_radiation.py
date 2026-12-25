"""Switch 3: Physics-Gated Sparse-Column Radiation (``WOOF_SPARSE_RADIATION=1``).

Delta-Rad: evaluates full radiative transfer only on columns whose liquid/ice
water path, skin temperature, albedo, solar terminator/low-sun geometry, or
refresh age changed since the reference snapshot, while analytically scaling
cached shortwave heating and surface fluxes by ``coszen_now / ref_coszen``.

Strictly OFF by default (100% bitwise-untouched baseline). Refused by name under
strict numerics, ``GPUWM_WRF_EXACT=1``, regional adjoint, nested trees, and
``[devices]`` / ``tilestream.radiation_halo`` split runs.
"""
from __future__ import annotations

import json
import os
import time
import weakref
from datetime import timedelta
from typing import Mapping

import cupy as cp
import numpy as np

from woof.core import storm_scale_fast as ssf
from woof.core.radiation_columns import active as _rank_halo_active, call_radiation


def sparse_radiation_enabled() -> bool:
    return ssf.sparse_radiation_enabled()


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw is not None and raw.strip() != "" else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw is not None and raw.strip() != "" else default


def _compute_coszen_now(rad_callable, state, cfg) -> cp.ndarray:
    """Compute exact midpoint coszen on GPU matching RRTMGLegacyRadiation."""
    from woof.core.rrtmg_legacy import radconst, calc_coszen
    F = np.float32
    ny, nx = rad_callable.latitude_deg.shape
    lat_flat = rad_callable.latitude_deg.reshape(-1)
    lon_flat = rad_callable.longitude_deg.reshape(-1)
    valid_time = rad_callable.start_time + timedelta(seconds=float(state.elapsed_seconds))
    julday = int(valid_time.timetuple().tm_yday)
    hour = (valid_time.hour + valid_time.minute / 60.0
            + valid_time.second / 3600.0
            + valid_time.microsecond / 3.6e9)
    julian = F((julday - 1) + hour / 24.0)
    generation = getattr(cfg, "solar_generation", "wrf_480")
    if generation != "wrf_461":
        from woof.core.solar import radiation_calendar, solar_geometry_device
        julian, xtime, gmt = radiation_calendar(
            rad_callable.start_time, float(state.elapsed_seconds))
        radt_minutes = F(cfg.radt if cfg.radt > 0.0 else cfg.radt_minutes)
        xt_mid = xtime + radt_minutes * F(0.5)
        _ds, coszen_d, _hrang = solar_geometry_device(
            julian, xt_mid, gmt, lat_flat, lon_flat,
            generation=generation, year=valid_time.year)
        return coszen_d.reshape(ny, nx)
    gmt = F(rad_callable.start_time.hour + rad_callable.start_time.minute / 60.0
            + rad_callable.start_time.second / 3600.0
            + rad_callable.start_time.microsecond / 3.6e9)
    xtime = F(float(state.elapsed_seconds) / 60.0)
    radt_minutes = F(cfg.radt if cfg.radt > 0.0 else cfg.radt_minutes)
    xt_mid = xtime + radt_minutes * F(0.5)
    declin, _solcon = radconst(julian)
    coszen = calc_coszen(julian, xt_mid, gmt, lat_flat, lon_flat,
                         declin, generation="wrf_461")
    return cp.asarray(coszen, dtype=cp.float32).reshape(ny, nx)


def _compute_cwp_iwp(atmosphere: Mapping[str, cp.ndarray], state) -> tuple[cp.ndarray, cp.ndarray]:
    """Column liquid water path (CWP) and ice water path (IWP) in kg/m^2 on GPU."""
    p_int = atmosphere["p_interface"]
    dp_over_g = (p_int[:-1] - p_int[1:]) * np.float32(1.0 / 9.80665)

    ny, nx = p_int.shape[1], p_int.shape[2]
    cwp = cp.zeros((ny, nx), dtype=cp.float32)
    iwp = cp.zeros((ny, nx), dtype=cp.float32)

    qc = getattr(state, "qc", None)
    qr = getattr(state, "qr", None)
    qi = getattr(state, "qi", None)
    qs = getattr(state, "qs", None)
    qg = getattr(state, "qg", None)

    liq = None
    if qc is not None:
        liq = qc if qr is None else (qc + qr)
    elif qr is not None:
        liq = qr
    if liq is not None:
        cwp = cp.sum(cp.maximum(liq, 0.0) * dp_over_g, axis=0, dtype=cp.float32)

    ice = None
    for arr in (qi, qs, qg):
        if arr is not None:
            ice = arr if ice is None else (ice + arr)
    if ice is not None:
        iwp = cp.sum(cp.maximum(ice, 0.0) * dp_over_g, axis=0, dtype=cp.float32)

    return cwp, iwp


class SparseRadiationController:
    """GPU-resident sparse-column radiation controller with analytic SW cosine scaling."""

    def __init__(self):
        self.cwp_eps = np.float32(_env_float("WOOF_SPARSE_RADIATION_CWP_EPS", 0.010))
        self.iwp_eps = np.float32(_env_float("WOOF_SPARSE_RADIATION_IWP_EPS", 0.010))
        self.rel_eps = np.float32(_env_float("WOOF_SPARSE_RADIATION_REL", 0.20))
        self.tsk_eps = np.float32(_env_float("WOOF_SPARSE_RADIATION_TSK_EPS", 1.5))
        self.alb_eps = np.float32(_env_float("WOOF_SPARSE_RADIATION_ALB_EPS", 0.02))
        self.max_age = max(1, _env_int("WOOF_SPARSE_RADIATION_MAX_AGE", 5))
        self.low_sun = np.float32(_env_float("WOOF_SPARSE_RADIATION_LOW_SUN", 0.06))
        self.log_path = os.environ.get("WOOF_SPARSE_RADIATION_LOG", "").strip() or None

        self.initialized = False
        self.call_idx = 0
        self.stats: list[dict] = []

        self.ref_cwp = None
        self.ref_iwp = None
        self.ref_tsk = None
        self.ref_albedo = None
        self.ref_coszen = None
        self.age_calls = None

        self.ref_rthratenlw = None
        self.ref_rthratensw = None
        self.ref_swdown = None
        self.ref_glw = None
        self.ref_gsw = None
        self.ref_olr = None
        self.ref_cldfra = None
        self.ref_boundary_fluxes: dict[str, cp.ndarray] = {}
        self.ref_spectral: dict[str, cp.ndarray] | None = None
        self.ref_swddir = None
        self.ref_swddif = None

    def _log_record(self, rec: dict) -> None:
        self.stats.append(rec)
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    def invoke(self, rad_callable, *, atmosphere, fields, state, cfg):
        """Run sparse-column radiation wrapped around ``call_radiation``."""
        if _rank_halo_active() is not None:
            ssf.refuse_if_split_or_streamed(ssf.SPARSE_RADIATION_ENV, road="[devices]")
        if bool(getattr(cfg, "nested", False)):
            ssf.refuse_if_nested(ssf.SPARSE_RADIATION_ENV, context="nested domain")

        t0 = time.perf_counter()
        cwp, iwp = _compute_cwp_iwp(atmosphere, state)
        tsk = fields["tsk"]
        albedo = fields["albedo"]
        ny, nx = tsk.shape
        ncol = ny * nx

        if not self.initialized or not hasattr(rad_callable, "computing_columns"):
            t_rad0 = time.perf_counter()
            res = call_radiation(
                rad_callable, atmosphere=atmosphere, fields=fields,
                state=state, cfg=cfg)
            t_rad1 = time.perf_counter()

            self.ref_cwp = cwp.copy()
            self.ref_iwp = iwp.copy()
            self.ref_tsk = tsk.copy()
            self.ref_albedo = albedo.copy()
            self.ref_coszen = res.coszen.copy()
            if self.max_age > 1:
                jj = cp.arange(ny, dtype=cp.int32)[:, None]
                ii = cp.arange(nx, dtype=cp.int32)[None, :]
                self.age_calls = ((jj + ii) % np.int32(self.max_age)).astype(cp.int32)
            else:
                self.age_calls = cp.zeros((ny, nx), dtype=cp.int32)

            self.ref_rthratenlw = res.rthratenlw.copy()
            self.ref_rthratensw = res.rthratensw.copy()
            self.ref_swdown = res.swdown.copy()
            self.ref_glw = res.glw.copy()
            self.ref_gsw = res.gsw.copy()
            self.ref_olr = None if res.olr is None else res.olr.copy()
            self.ref_cldfra = None if res.cldfra is None else res.cldfra.copy()
            self.ref_boundary_fluxes = (
                {k: v.copy() for k, v in res.boundary_fluxes.items()}
                if res.boundary_fluxes is not None else {}
            )
            self.ref_spectral = (
                {k: v.copy() for k, v in res.spectral_surface.items()}
                if res.spectral_surface is not None else None
            )
            self.ref_swddir = None if res.swddir is None else res.swddir.copy()
            self.ref_swddif = None if res.swddif is None else res.swddif.copy()

            self.initialized = True
            day_cols = int(cp.count_nonzero(res.coszen > 0.0))
            self._log_record({
                "call": self.call_idx,
                "sim_time_s": float(state.elapsed_seconds),
                "ncol": ncol,
                "dirty_cols": ncol,
                "dirty_frac": 1.0,
                "day_cols": day_cols,
                "day_dirty_cols": day_cols,
                "rad_ms": (t_rad1 - t_rad0) * 1000.0,
                "total_ms": (time.perf_counter() - t0) * 1000.0,
                "cold_start": True,
            })
            self.call_idx += 1
            return res

        coszen_now = _compute_coszen_now(rad_callable, state, cfg)
        next_age = self.age_calls + np.int32(1)

        d_cwp = cp.abs(cwp - self.ref_cwp) > (self.cwp_eps + self.rel_eps * self.ref_cwp)
        d_iwp = cp.abs(iwp - self.ref_iwp) > (self.iwp_eps + self.rel_eps * self.ref_iwp)
        d_tsk = cp.abs(tsk - self.ref_tsk) > self.tsk_eps
        d_alb = cp.abs(albedo - self.ref_albedo) > self.alb_eps
        d_term = (coszen_now > 0.0) != (self.ref_coszen > 0.0)
        d_lowsun = (
            (coszen_now > 0.0)
            & ((self.ref_coszen < self.low_sun) | (coszen_now < self.low_sun))
            & (cp.abs(coszen_now - self.ref_coszen) > np.float32(0.03))
        )
        d_age = next_age >= np.int32(self.max_age)

        dirty = d_cwp | d_iwp | d_tsk | d_alb | d_term | d_lowsun | d_age
        dirty_flat = cp.flatnonzero(dirty.ravel())
        if dirty_flat.size == 0:
            dirty[0, 0] = True
            dirty_idx = np.array([0], dtype=np.int64)
        else:
            dirty_idx = cp.asnumpy(dirty_flat).astype(np.int64)

        n_dirty = int(dirty_idx.size)
        day_mask = coszen_now > 0.0
        n_day = int(cp.count_nonzero(day_mask))
        n_day_dirty = int(cp.count_nonzero(day_mask & dirty))

        reasons = None
        if self.log_path:
            reasons = {
                "cwp": int(cp.count_nonzero(d_cwp)),
                "iwp": int(cp.count_nonzero(d_iwp)),
                "tsk": int(cp.count_nonzero(d_tsk)),
                "alb": int(cp.count_nonzero(d_alb)),
                "term": int(cp.count_nonzero(d_term)),
                "lowsun": int(cp.count_nonzero(d_lowsun)),
                "age": int(cp.count_nonzero(d_age)),
            }

        t_rad0 = time.perf_counter()
        if n_dirty >= ncol:
            res = call_radiation(
                rad_callable, atmosphere=atmosphere, fields=fields,
                state=state, cfg=cfg)
        else:
            with rad_callable.computing_columns(dirty_idx):
                res = call_radiation(
                    rad_callable, atmosphere=atmosphere, fields=fields,
                    state=state, cfg=cfg)
        t_rad1 = time.perf_counter()

        cos_out = res.coszen
        cp.copyto(self.ref_cwp, cwp, where=dirty)
        cp.copyto(self.ref_iwp, iwp, where=dirty)
        cp.copyto(self.ref_tsk, tsk, where=dirty)
        cp.copyto(self.ref_albedo, albedo, where=dirty)
        cp.copyto(self.ref_coszen, cos_out, where=dirty)
        self.age_calls = cp.where(dirty, np.int32(0), next_age)

        dirty3 = dirty[None, :, :]
        cp.copyto(self.ref_rthratenlw, res.rthratenlw, where=dirty3)
        cp.copyto(self.ref_glw, res.glw, where=dirty)
        if self.ref_olr is not None and res.olr is not None:
            cp.copyto(self.ref_olr, res.olr, where=dirty)
        if self.ref_cldfra is not None and res.cldfra is not None:
            cp.copyto(self.ref_cldfra, res.cldfra, where=dirty3)

        cp.copyto(self.ref_rthratensw, res.rthratensw, where=dirty3)
        cp.copyto(self.ref_swdown, res.swdown, where=dirty)
        cp.copyto(self.ref_gsw, res.gsw, where=dirty)
        if self.ref_swddir is not None and res.swddir is not None:
            cp.copyto(self.ref_swddir, res.swddir, where=dirty)
        if self.ref_swddif is not None and res.swddif is not None:
            cp.copyto(self.ref_swddif, res.swddif, where=dirty)
        if self.ref_spectral is not None and res.spectral_surface is not None:
            for k in self.ref_spectral:
                cp.copyto(self.ref_spectral[k], res.spectral_surface[k], where=dirty)
        if res.boundary_fluxes is not None:
            for k, v in res.boundary_fluxes.items():
                if k in self.ref_boundary_fluxes:
                    cp.copyto(self.ref_boundary_fluxes[k], v, where=dirty)
                else:
                    self.ref_boundary_fluxes[k] = v.copy()

        valid_sw = (cos_out > np.float32(0.0)) & (self.ref_coszen > np.float32(1.0e-4))
        sw_scale = cp.where(
            valid_sw,
            cos_out / cp.maximum(self.ref_coszen, np.float32(1.0e-4)),
            np.float32(0.0),
        ).astype(cp.float32)
        cp.clip(sw_scale, np.float32(0.0), np.float32(2.5), out=sw_scale)
        sw_scale = cp.where(dirty & (cos_out > np.float32(0.0)), np.float32(1.0), sw_scale)

        sw_scale3 = sw_scale[None, :, :]
        out_rthratenlw = self.ref_rthratenlw.copy()
        out_rthratensw = self.ref_rthratensw * sw_scale3
        out_swdown = self.ref_swdown * sw_scale
        out_gsw = out_swdown * (np.float32(1.0) - albedo)
        cp.copyto(out_gsw, self.ref_gsw, where=dirty)

        out_bdy = None
        if res.boundary_fluxes is not None:
            out_bdy = {}
            for k, ref_v in self.ref_boundary_fluxes.items():
                if k.startswith("sw"):
                    out_bdy[k] = ref_v * sw_scale
                else:
                    out_bdy[k] = ref_v.copy()

        out_spectral = None
        if self.ref_spectral is not None:
            out_spectral = {k: v * sw_scale for k, v in self.ref_spectral.items()}

        out_swddir = None if self.ref_swddir is None else (self.ref_swddir * sw_scale)
        out_swddif = None if self.ref_swddif is None else (self.ref_swddif * sw_scale)
        out_total = (out_rthratenlw + out_rthratensw) if res.rthraten_total is not None else None

        res.rthratenlw = out_rthratenlw
        res.rthratensw = out_rthratensw
        res.rthraten_total = out_total
        res.swdown = out_swdown
        res.glw = self.ref_glw.copy()
        res.gsw = out_gsw
        if self.ref_olr is not None:
            res.olr = self.ref_olr.copy()
        if self.ref_cldfra is not None:
            res.cldfra = self.ref_cldfra.copy()
        if out_bdy is not None:
            res.boundary_fluxes = out_bdy
        if out_spectral is not None:
            res.spectral_surface = out_spectral
        if out_swddir is not None:
            res.swddir = out_swddir
        if out_swddif is not None:
            res.swddif = out_swddif

        rec = {
            "call": self.call_idx,
            "sim_time_s": float(state.elapsed_seconds),
            "ncol": ncol,
            "dirty_cols": n_dirty,
            "dirty_frac": n_dirty / ncol,
            "day_cols": n_day,
            "day_dirty_cols": n_day_dirty,
            "rad_ms": (t_rad1 - t_rad0) * 1000.0,
            "total_ms": (time.perf_counter() - t0) * 1000.0,
            "cold_start": False,
        }
        if reasons is not None:
            rec["reasons"] = reasons
        self._log_record(rec)
        self.call_idx += 1
        return res


_CONTROLLERS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def get_controller(driver) -> SparseRadiationController:
    ctl = _CONTROLLERS.get(driver)
    if ctl is None:
        ctl = SparseRadiationController()
        _CONTROLLERS[driver] = ctl
    return ctl


_SR_ARRAY_ATTRS = (
    "ref_cwp", "ref_iwp", "ref_tsk", "ref_albedo", "ref_coszen", "age_calls",
    "ref_rthratenlw", "ref_rthratensw", "ref_swdown", "ref_glw", "ref_gsw",
    "ref_olr", "ref_cldfra", "ref_swddir", "ref_swddif",
)


def checkpoint_payload(driver) -> tuple[dict | None, dict[str, object]]:
    """Serialize SparseRadiationController state for bit-exact restart continuation."""
    ctl = _CONTROLLERS.get(driver)
    if ctl is None or not ctl.initialized:
        return None, {}
    present = []
    arrays: dict[str, object] = {}
    for attr in _SR_ARRAY_ATTRS:
        val = getattr(ctl, attr, None)
        if val is not None:
            present.append(attr)
            arrays[f"longstep/sr/{attr}"] = val
    bdy_keys = sorted(ctl.ref_boundary_fluxes.keys())
    for k in bdy_keys:
        arrays[f"longstep/sr/bdy/{k}"] = ctl.ref_boundary_fluxes[k]
    spec_keys = sorted(ctl.ref_spectral.keys()) if ctl.ref_spectral is not None else None
    if spec_keys is not None:
        for k in spec_keys:
            arrays[f"longstep/sr/spec/{k}"] = ctl.ref_spectral[k]
    meta = {
        "initialized": True,
        "call_idx": int(ctl.call_idx),
        "attrs": present,
        "bdy_keys": bdy_keys,
        "spec_keys": spec_keys,
    }
    return meta, arrays


def restore_payload(driver, meta: dict | None, stored: dict, asarray) -> None:
    """Restore SparseRadiationController state from a checkpoint."""
    if not meta or not meta.get("initialized"):
        return
    ctl = SparseRadiationController()
    ctl.initialized = True
    ctl.call_idx = int(meta["call_idx"])
    for attr in meta.get("attrs", []):
        k = f"sr/{attr}"
        if k in stored:
            setattr(ctl, attr, asarray(stored[k]).copy())
    ctl.ref_boundary_fluxes = {}
    for bk in meta.get("bdy_keys", []):
        k = f"sr/bdy/{bk}"
        if k in stored:
            ctl.ref_boundary_fluxes[bk] = asarray(stored[k]).copy()
    spec_keys = meta.get("spec_keys")
    if spec_keys is not None:
        ctl.ref_spectral = {}
        for sk in spec_keys:
            k = f"sr/spec/{sk}"
            if k in stored:
                ctl.ref_spectral[sk] = asarray(stored[k]).copy()
    else:
        ctl.ref_spectral = None
    _CONTROLLERS[driver] = ctl
