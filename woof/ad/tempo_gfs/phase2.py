# SPDX-License-Identifier: Apache-2.0
"""TEMPO as gfs_v17's phase two runs it on MPAS columns, with its tangent-linear and adjoint.

The forward is the column seam's own call (woof.core.mpas_column_suite.run_phase2 -> woof.core.tempo.apply under
``tempo_profile = "gfs_v17"`` -> WRF's moist_physics_finish), run here on the caller's float32 arrays: the dry
potential temperature, the EOS pressure, the interface heights and vertical velocity, and the eight TEMPO species
(qv qc qr qi qs qg ni nr, dry mixing ratios and numbers).  Exactly as there:

* Exner from the float32 pressure (TempoRuntime.exner); layer depths from the interface heights as the seam forms
  them (php = z * g, z8w = php / g, dz = z8w[1:] - z8w[:-1], float32); the vertical velocity at each layer's lower
  interface;
* ``n`` TEMPO calls of the GFS v17 driver's length (woof.core.tempo_profile.gfs_inner_steps), each packing the
  float32 fields to binary64 (temperature = theta * Exner) and unpacking to float32 (theta = temperature / Exner);
* moist_physics_finish: the theta change clamped to +/- mp_tend_lim * dt and added to the pre-call theta once.

The derivative of each TEMPO call is the generated column twin (:class:`woof.ad.tempo_gfs.runtime.TempoGfsTwin`,
branch-held, compensated sweeps), the one to a condensate that is absent or a trace taken at a small amount of it
(:mod:`woof.ad.tempo_gfs.clear_air`); the hand-over (Exner, temperature, depths, the float32 rounding between calls,
the clamp) is differentiated here line by line.  Nothing in the forecast imports this module.
"""
from __future__ import annotations

import numpy as np

from . import clear_air as CA
from . import runtime as R

SPECIES = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
SURFACE = ("rain_precip", "ice_liquid_equiv_precip", "snow_liquid_equiv_precip", "graupel_liquid_equiv_precip",
           "frozen_fraction")
AD_MODES = ("full", "damped", "passthrough")

#: Reference per-step activity scales for ``ad_mode="damped"`` trajectory-frozen
#: smooth damping ``w = 1 / (1 + sum_k (dq_k / (s_k * scale))^2)`` (pure FP32).
DEFAULT_AD_DAMPING_SCALES: tuple[tuple[str, float], ...] = (
    ("theta", 0.5),
    ("qv", 3.0e-4),
    ("qc", 1.0e-4),
    ("qr", 5.0e-5),
    ("qi", 5.0e-5),
    ("qs", 1.0e-4),
    ("qg", 1.0e-4),
    ("ni", 1.0e5),
    ("nr", 1.0e5),
)


def _xp_of(arr):
    """Return cupy if ``arr`` is a cupy ndarray, else numpy (without eagerly importing cupy)."""
    if type(arr).__module__.startswith("cupy"):
        import cupy as cp
        return cp
    return np


def _safe_mul(w, x, xp):
    """Multiply ``w * x`` while guaranteeing exact ``0`` wherever ``w == 0`` (no ``0 * Inf = NaN``)."""
    z_w = xp.zeros((), dtype=w.dtype)
    z_x = xp.zeros((), dtype=x.dtype)
    mask = (w == z_w)
    x_safe = xp.where(mask, z_x, x)
    return xp.where(mask, z_x, w * x_safe)


def compute_ad_damping_weights(
    theta0,
    theta_out,
    species_in: dict,
    species_out: dict,
    *,
    scale: float = 1.0,
    scales: tuple[tuple[str, float], ...] = DEFAULT_AD_DAMPING_SCALES,
):
    """Compute pure-FP32 trajectory-frozen smooth activity weights ``w = 1 / (1 + r^2)``.

    Weights depend strictly on the nonlinear forward trajectory (never on ``dx`` or cotangents),
    so ``L = (1 - W) I + W J`` and ``L^T y = (1 - W) y + J^T (W y)`` are exact linear transposes.
    """
    sc = float(scale)
    if not np.isfinite(sc) or sc <= 0.0:
        raise ValueError(f"Invalid ad_damping_scale={scale!r}; expected finite > 0")
    xp = _xp_of(theta0)
    f32 = xp.float32
    sc32 = f32(sc)
    scale_map = dict(scales)
    dth = xp.asarray(theta_out, dtype=f32) - xp.asarray(theta0, dtype=f32)
    s_th = f32(scale_map["theta"]) * sc32
    r2 = (dth / s_th) ** f32(2.0)
    for name in SPECIES:
        if name in species_in and name in species_out and name in scale_map:
            s_q = f32(scale_map[name]) * sc32
            dq = xp.asarray(species_out[name], dtype=f32) - xp.asarray(species_in[name], dtype=f32)
            r2 = r2 + (dq / s_q) ** f32(2.0)
    r2_safe = xp.where(xp.isfinite(r2) & (r2 >= f32(0.0)), r2, f32(np.inf))
    w_mp = f32(1.0) / (f32(1.0) + r2_safe)
    w_mp = xp.where(xp.isfinite(w_mp), w_mp, f32(0.0)).astype(f32, copy=False)
    w_sfc = xp.min(w_mp, axis=0) if w_mp.ndim >= 2 else w_mp
    return w_mp, w_sfc


class TempoPhase2:
    """Forward, tangent-linear and adjoint of gfs_v17's phase-two TEMPO on ``(nz, ncol)`` float32 columns."""

    def __init__(self, nz: int, dt: float, *, inner_seconds: float = 0.0, mp_tend_lim: float = 10.0,
                 tile: int = 512, runtime=None, stabilize_policy=None,
                 ad_mode: str = "full", ad_damping_scale: float = 1.0,
                 clear_air_amount: float = CA.CLEAR_AIR_AMOUNT):
        if ad_mode not in AD_MODES:
            raise ValueError(f"Invalid ad_mode={ad_mode!r}; expected one of {AD_MODES}")
        damping_scale = float(ad_damping_scale)
        if not np.isfinite(damping_scale) or damping_scale <= 0.0:
            raise ValueError(f"Invalid ad_damping_scale={ad_damping_scale!r}; expected finite > 0")
        self.clear_air_amount = CA.checked_amount(clear_air_amount)
        self.ad_mode = str(ad_mode)
        self.ad_damping_scale = damping_scale
        from types import SimpleNamespace
        from woof.ad.gfs_v17.stabilize import AdStabilizationPolicy
        from woof.core import constants as c
        from woof.core.tempo_profile import gfs_inner_steps
        from woof.core.tempo_runtime import TempoRuntime
        from woof.tempo_assets import ensure_tempo_tables
        self.nz = int(nz)
        self.dt = float(dt)
        self.n_sub, self.sub_dt = gfs_inner_steps(self.dt, SimpleNamespace(tempo_inner_seconds=float(inner_seconds)))
        self.mp_tend_lim = float(mp_tend_lim)
        self.tile = int(tile)
        self.stabilize_policy = (
            AdStabilizationPolicy.from_env() if stabilize_policy is None else stabilize_policy
        )
        # woof.core.tempo._runtime's gfs_v17 runtime: tempo_init without hail awareness, GFS host constants
        # the twin reads only the runtime's blob; the runtime's own column work area serves forward_runtime (the
        # identity check) alone, so it is kept small
        self.rt = runtime if runtime is not None else TempoRuntime(
            table_dir=ensure_tempo_tables(), nz_max=self.nz, hailaware=False, version="v3.2.5",
            precision="auto", host_constants="gfs", max_work_bytes=256 << 20,
            snow_moments="upstream")  # the twins linearize TEMPO v3.2.5's own snow moments
        # the stabilisation policy decides the twin (R.twin_choice): held precipitation takes the regularized twin
        # with or without WOOF_GFS_V17_ANALYTICAL_AD
        self.tw, self.twin_choice = R.build_twin(self.rt, self.nz, self.stabilize_policy)
        if self.twin_choice == "analytical":
            self.tile = max(self.tile, 163842)
        self.cfg = R.gfs_v17_config()
        self.ctx = R.ctx_for(self.rt, self.cfg, self.sub_dt)
        self.g = np.float32(c.G)
        self.rcp = float(np.float32(c.RCP))
        self.p0 = float(np.float32(c.P0))

    def release(self) -> None:
        """Give back the twin's tape and scratch buffers (kept between calls for speed); the compiled module stays.
        The coupled step calls this after each phase two, so the dynamics' derivative engine finds the room."""
        import cupy as cp
        if hasattr(self.tw, "release"):
            self.tw.release()
            return
        for name in ("_states", "_work", "_scratch_av", "_scratch_dd_h", "_scratch_dd_l", "_live_buf", "_remap_buf",
                     "_slab_tag", "_slab_b", "_slab_p"):
            if hasattr(self.tw, name):
                setattr(self.tw, name, None)
        self.tw._slab_ops = self.tw._slab_nb = self.tw._slab_np = 0
        cp.get_default_memory_pool().free_all_blocks()

    def _resolve_ad_damping_weights(self, rec: dict):
        w_mp = rec.get("ad_damping_w_mp")
        w_sfc = rec.get("ad_damping_w_sfc")
        if w_mp is not None:
            if w_sfc is None:
                xp = _xp_of(w_mp)
                w_sfc = xp.min(w_mp, axis=0) if w_mp.ndim >= 2 else w_mp
            return w_mp, w_sfc
        calls = rec.get("calls")
        species_in = calls[0][0] if calls else rec["species"]
        return compute_ad_damping_weights(
            rec["theta0"],
            rec["theta"],
            species_in,
            rec["species"],
            scale=getattr(self, "ad_damping_scale", 1.0),
        )

    # -- the forward ------------------------------------------------------------------------------------------
    def _exner(self, p32):
        cp = _xp_of(p32)
        pii = cp.empty_like(p32)
        self.rt.exner(cp.ascontiguousarray(p32), pii)
        return pii

    def _dz(self, z32):
        cp = _xp_of(z32)
        php = cp.multiply(z32, self.g)                   # run_phase2: state.php = z * G
        z8w = cp.divide(cp.add(cp.float32(0.0), php), self.g)   # tempo.apply: (phb + php) / G, phb = 0
        return cp.ascontiguousarray(z8w[1:] - z8w[:-1])

    def forward(self, theta, pressure, z_interface, w_interface, species: dict, *, held=None,
                log_branches: bool = False) -> dict:
        """Phase two on float32 ``(nz, ncol)`` arrays (``z_interface``/``w_interface`` ``(nz+1, ncol)``).  Returns the
        record: the inputs, every call's packed binary64 inputs, the new theta and species (float32) and the summed
        surface amounts (mm; the frozen fraction of the last call).  Gates only: ``log_branches`` keeps every call's
        branch and integer logs in the record (``logs``); ``held`` (such a record's ``logs``) imposes them, the
        house's branch-held forward."""
        cp = _xp_of(theta)
        nz, ncol = theta.shape
        th0 = cp.ascontiguousarray(theta, dtype=cp.float32).copy()
        p32 = cp.ascontiguousarray(pressure, dtype=cp.float32).copy()
        pii = self._exner(p32)
        dz32 = self._dz(cp.ascontiguousarray(z_interface, dtype=cp.float32))
        w32 = cp.ascontiguousarray(w_interface[:-1], dtype=cp.float32)
        q32_in = {k: cp.ascontiguousarray(species[k], dtype=cp.float32).copy() for k in SPECIES}
        q32 = dict(q32_in)
        th = th0.copy()
        calls = []
        sfc = {k: cp.zeros(ncol, dtype=cp.float64) for k in SURFACE}
        pii64 = pii.astype(cp.float64)
        logs = []
        for i in range(self.n_sub):
            f = {"t": th.astype(cp.float64) * pii64, "p": p32.astype(cp.float64), "w": w32.astype(cp.float64),
                 "dz": dz32.astype(cp.float64)}
            for k in SPECIES:
                f[k] = q32[k].astype(cp.float64)
            y = self._run(f, held=None if held is None else held[i], log=log_branches)
            logs.append(y.pop("logs", None))
            calls.append((f, y))
            th = (y["t"] / pii64).astype(cp.float32)          # tempo_unpack_adapter: t / (double) pii, float32
            for k in SPECIES:
                q32[k] = y[k].astype(cp.float32)
            for k in SURFACE[:4]:
                sfc[k] += y["sfc"][k]
            sfc["frozen_fraction"] = y["sfc"]["frozen_fraction"]
        # moist_physics_finish (no_mp_heating = 0): thp + clamp(th_phy - thp, +/- f32(f32(lim) * f32(dt)))
        lim = np.float32(np.float32(self.mp_tend_lim) * np.float32(self.dt))
        mpten = cp.maximum(-lim, cp.minimum(lim, th - th0))
        theta_out = th0 + mpten
        w_mp, w_sfc = None, None
        pol = getattr(self, "stabilize_policy", None)
        if pol is not None and pol.enabled and pol.tempo_increment_damping:
            from woof.ad.gfs_v17.stabilize import compute_phase2_weights
            w_mp, w_sfc = compute_phase2_weights(th0, theta_out, q32_in, q32, pol)
        rec = {"theta0": th0, "p": p32, "pii": pii, "dz": dz32, "w": w32, "calls": calls, "theta_phy": th,
               "inside": cp.abs(th - th0) <= lim, "theta": theta_out, "species": q32, "surface": sfc,
               "stab_w_mp": w_mp, "stab_w_sfc": w_sfc,
               "stab_policy_key": pol.cache_key() if pol is not None else None,
               "logs": logs if (log_branches or held is not None) else None}
        if getattr(self, "ad_mode", "full") == "damped":
            dw_mp, dw_sfc = compute_ad_damping_weights(
                th0, theta_out, q32_in, q32, scale=getattr(self, "ad_damping_scale", 1.0)
            )
            rec["ad_damping_w_mp"] = dw_mp
            rec["ad_damping_w_sfc"] = dw_sfc
        return rec

    def _run(self, f: dict, held=None, log: bool = False) -> dict:
        """One TEMPO call on binary64 packed fields, through the twin's record (its primal is the forward's own,
        word for word: G1 of tools/ad_tempo_gfs/gate.py)."""
        cp = _xp_of(f["t"])
        nz, ncol = f["t"].shape
        out = {k: cp.empty((nz, ncol), dtype=cp.float64) for k in R.OUT_FIELDS}
        sfc = {k: cp.empty(ncol, dtype=cp.float64) for k in R.OUT_SURFACE}
        fields = {k: cp.ascontiguousarray(f[k]) for k in R.IN_FIELDS}
        logs = []
        for ti, c0 in enumerate(range(0, ncol, self.tile)):
            c1 = min(ncol, c0 + self.tile)
            if held is not None:
                rec = self.tw.record(fields, self.ctx, np.arange(c0, c1, dtype=np.int32), keep=False,
                                     replay=held[ti], log_branches=True)
            elif log:
                rec = self.tw.record(fields, self.ctx, np.arange(c0, c1, dtype=np.int32), log_branches=True,
                                     prune=False)
                logs.append({"br": rec["br"], "il": rec["il"], "bcap": rec["bcap"], "icap": rec["icap"]})
            else:
                rec = self.tw.record(fields, self.ctx, np.arange(c0, c1, dtype=np.int32), keep=False)
            yv = rec["yout"]
            for m, k in enumerate(R.OUT_FIELDS):
                out[k][:, c0:c1] = yv[m * nz:(m + 1) * nz]
            for m, k in enumerate(R.OUT_SURFACE):
                sfc[k][c0:c1] = yv[len(R.OUT_FIELDS) * nz + m]
        out["sfc"] = sfc
        if log:
            out["logs"] = logs
        return out

    def forward_runtime(self, theta, pressure, z_interface, w_interface, species: dict) -> dict:
        """The same phase two through the forecast's own TempoRuntime.step (the float32 theta interface), for the
        identity check against :meth:`forward`: new theta (after moist_physics_finish) and species."""
        import cupy as cp
        nz, ncol = theta.shape
        v3 = lambda a: cp.ascontiguousarray(a, dtype=cp.float32).reshape(nz, 1, ncol).copy()
        th0 = v3(theta)
        p32 = v3(pressure)
        pii = self._exner(p32)
        fields = {"t": th0.copy(), "p": p32, "w": v3(w_interface[:-1]),
                  "dz": self._dz(cp.ascontiguousarray(z_interface, dtype=cp.float32)).reshape(nz, 1, ncol)}
        for k in SPECIES:
            fields[k] = v3(species[k])
        for k in ("nc", "nwfa", "nifa", "ng", "qb"):
            fields[k] = cp.zeros((nz, 1, ncol), dtype=cp.float32)
        self.rt.first_call = False
        for _ in range(self.n_sub):
            self.rt.step(fields, self.sub_dt, self.cfg, exner=pii)
        lim = np.float32(np.float32(self.mp_tend_lim) * np.float32(self.dt))
        theta_out = th0 + cp.maximum(-lim, cp.minimum(lim, fields["t"] - th0))
        return {"theta": theta_out.reshape(nz, ncol), "species": {k: fields[k].reshape(nz, ncol) for k in SPECIES}}

    # -- tangent-linear ---------------------------------------------------------------------------------------
    def _sweep(self, f, x: dict, adjoint: bool):
        """One call's twin sweep over tiles: tangent (x = input tangents, returns output tangents) or adjoint
        (x = output adjoints incl. 'sfc', returns input adjoints)."""
        cp = _xp_of(f["t"])
        nz, ncol = f["t"].shape
        fields = {k: cp.ascontiguousarray(f[k]) for k in R.IN_FIELDS}
        res = ({k: cp.empty((nz, ncol), dtype=cp.float64) for k in R.IN_FIELDS} if adjoint else
               {k: cp.empty((nz, ncol), dtype=cp.float64) for k in R.OUT_FIELDS})
        if not adjoint:
            res["sfc"] = {k: cp.empty(ncol, dtype=cp.float64) for k in R.OUT_SURFACE}
        for c0 in range(0, ncol, self.tile):
            c1 = min(ncol, c0 + self.tile)
            rec = self.tw.record(fields, self.ctx, np.arange(c0, c1, dtype=np.int32))
            if adjoint:
                yb = cp.zeros((rec["nout"], c1 - c0), dtype=cp.float64)
                for m, k in enumerate(R.OUT_FIELDS):
                    yb[m * nz:(m + 1) * nz] = x[k][:, c0:c1]
                for m, k in enumerate(R.OUT_SURFACE):
                    if k in x["sfc"]:
                        yb[len(R.OUT_FIELDS) * nz + m] = x["sfc"][k][c0:c1]
                xb = self.tw.adj(rec, yb)
                for j, k in enumerate(R.IN_FIELDS):
                    res[k][:, c0:c1] = xb[j * nz:(j + 1) * nz]
            else:
                xd = cp.concatenate([x[k][:, c0:c1] for k in R.IN_FIELDS], axis=0)
                yd = self.tw.tl(rec, cp.ascontiguousarray(xd))
                for m, k in enumerate(R.OUT_FIELDS):
                    res[k][:, c0:c1] = yd[m * nz:(m + 1) * nz]
                for m, k in enumerate(R.OUT_SURFACE):
                    res["sfc"][k][c0:c1] = yd[len(R.OUT_FIELDS) * nz + m]
            del rec
        return res

    def _derivative(self, f, x: dict, adjoint: bool):
        """:meth:`_sweep`, the derivative to a condensate that is absent or a trace taken at a small amount (:mod:`.clear_air`)."""
        return CA.derivative(_xp_of(f["t"]), self._sweep, f, x, adjoint, getattr(self, "clear_air_amount", 0.0))

    def tl(self, rec: dict, dtheta, dpressure, dz_interface, dw_interface, dspecies: dict) -> dict:
        cp = _xp_of(rec["pii"])
        pol = getattr(self, "stabilize_policy", None)
        if pol is not None and "stab_policy_key" in rec and rec["stab_policy_key"] != pol.cache_key():
            raise ValueError("TempoPhase2.tl received a trajectory record built under a different AdStabilizationPolicy")
        ad_mode = getattr(self, "ad_mode", "full")
        if ad_mode not in AD_MODES:
            raise ValueError(f"Invalid ad_mode={ad_mode!r}; expected one of {AD_MODES}")
        if ad_mode == "passthrough":
            dth_in = cp.asarray(dtheta)
            ncol = rec["pii"].shape[1]
            return {
                "theta": dth_in.copy(),
                "species": {k: cp.asarray(dspecies[k]).copy() for k in SPECIES},
                "surface": {k: cp.zeros(ncol, dtype=dth_in.dtype) for k in SURFACE},
            }
        pii = rec["pii"].astype(cp.float64)
        p = rec["p"].astype(cp.float64)
        dp = cp.asarray(dpressure, dtype=cp.float64)
        dpii = self.rcp * pii / p * dp
        dzi = cp.asarray(dz_interface, dtype=cp.float64)
        ddz = dzi[1:] - dzi[:-1]
        dw = cp.asarray(dw_interface, dtype=cp.float64)[:-1]
        dth0 = cp.asarray(dtheta, dtype=cp.float64)
        dth = dth0
        dq = {k: cp.asarray(dspecies[k], dtype=cp.float64) for k in SPECIES}
        dsfc = {k: cp.zeros(rec["pii"].shape[1], dtype=cp.float64) for k in SURFACE}
        th = rec["theta0"].astype(cp.float64)
        for f, y in rec["calls"]:
            x = {"t": dth * pii + th * dpii, "p": dp, "w": dw, "dz": ddz}
            for k in SPECIES:
                x[k] = dq[k]
            yd = self._derivative(f, x, adjoint=False)
            th = (y["t"] / pii).astype(cp.float32).astype(cp.float64)
            dth = yd["t"] / pii - y["t"] * dpii / (pii * pii)
            for k in SPECIES:
                dq[k] = yd[k]
            for k in SURFACE[:4]:
                dsfc[k] += yd["sfc"][k]
            dsfc["frozen_fraction"] = yd["sfc"]["frozen_fraction"]
        dtheta_out = cp.where(rec["inside"], dth, dth0)
        raw_out = {"theta": dtheta_out, "species": dq, "surface": dsfc}
        w_mp = rec.get("stab_w_mp")
        if pol is not None and pol.enabled and pol.tempo_increment_damping and w_mp is None:
            raise ValueError("TempoPhase2.tl expected trajectory-frozen stab_w_mp weights under active damping")
        if w_mp is not None:
            from woof.ad.gfs_v17.stabilize import apply_phase2_damping_tl
            dq0 = {k: cp.asarray(dspecies[k], dtype=cp.float64) for k in SPECIES}
            raw_out = apply_phase2_damping_tl(dth0, dq0, raw_out, w_mp, rec.get("stab_w_sfc"),
                                              gains=dict(pol.species_gains) if pol is not None else None)
        if ad_mode == "damped":
            dw_mp, dw_sfc = self._resolve_ad_damping_weights(rec)
            w_f = cp.asarray(dw_mp, dtype=cp.float32)
            om_f = cp.float32(1.0) - w_f
            ws_f = cp.asarray(dw_sfc, dtype=cp.float32)
            w = w_f.astype(cp.float64)
            om = om_f.astype(cp.float64)
            ws = ws_f.astype(cp.float64)
            dq0 = {k: cp.asarray(dspecies[k], dtype=cp.float64) for k in SPECIES}
            return {
                "theta": _safe_mul(om, dth0, cp) + _safe_mul(w, raw_out["theta"], cp),
                "species": {k: _safe_mul(om, dq0[k], cp) + _safe_mul(w, raw_out["species"][k], cp) for k in SPECIES},
                "surface": {k: _safe_mul(ws, raw_out["surface"][k], cp) for k in SURFACE},
            }
        return raw_out

    # -- adjoint ----------------------------------------------------------------------------------------------
    def ad(self, rec: dict, atheta, aspecies: dict, asurface: dict | None = None) -> dict:
        cp = _xp_of(rec["pii"])
        pol = getattr(self, "stabilize_policy", None)
        if pol is not None and "stab_policy_key" in rec and rec["stab_policy_key"] != pol.cache_key():
            raise ValueError("TempoPhase2.ad received a trajectory record built under a different AdStabilizationPolicy")
        ad_mode = getattr(self, "ad_mode", "full")
        if ad_mode not in AD_MODES:
            raise ValueError(f"Invalid ad_mode={ad_mode!r}; expected one of {AD_MODES}")
        if ad_mode == "passthrough":
            at_in = cp.asarray(atheta)
            nz, ncol = rec["pii"].shape
            return {
                "theta": at_in.copy(),
                "pressure": cp.zeros((nz, ncol), dtype=at_in.dtype),
                "z_interface": cp.zeros((nz + 1, ncol), dtype=at_in.dtype),
                "w_interface": cp.zeros((nz + 1, ncol), dtype=at_in.dtype),
                "species": {k: cp.asarray(aspecies[k]).copy() for k in SPECIES},
            }
        pii = rec["pii"].astype(cp.float64)
        p = rec["p"].astype(cp.float64)
        ncol = pii.shape[1]
        asurface = asurface or {}
        d_at_byp = None
        d_aq_byp: dict = {}
        if ad_mode == "damped":
            dw_mp, dw_sfc = self._resolve_ad_damping_weights(rec)
            w_f = cp.asarray(dw_mp, dtype=cp.float32)
            om_f = cp.float32(1.0) - w_f
            ws_f = cp.asarray(dw_sfc, dtype=cp.float32)
            w = w_f.astype(cp.float64)
            om = om_f.astype(cp.float64)
            ws = ws_f.astype(cp.float64)
            at_in64 = cp.asarray(atheta, dtype=cp.float64)
            aq_in64 = {k: cp.asarray(aspecies[k], dtype=cp.float64) for k in SPECIES}
            d_at_byp = _safe_mul(om, at_in64, cp)
            d_aq_byp = {k: _safe_mul(om, v, cp) for k, v in aq_in64.items()}
            atheta = _safe_mul(w, at_in64, cp)
            aspecies = {k: _safe_mul(w, v, cp) for k, v in aq_in64.items()}
            asurface = {k: _safe_mul(ws, cp.asarray(v, dtype=cp.float64), cp) for k, v in asurface.items()}
        w_mp = rec.get("stab_w_mp")
        if pol is not None and pol.enabled and pol.tempo_increment_damping and w_mp is None:
            raise ValueError("TempoPhase2.ad expected trajectory-frozen stab_w_mp weights under active damping")
        at_byp = None
        aq_byp: dict = {}
        if w_mp is not None:
            from woof.ad.gfs_v17.stabilize import apply_phase2_damping_ad_split
            at, aq, asurface, at_byp, aq_byp = apply_phase2_damping_ad_split(
                atheta, {k: aspecies[k] for k in SPECIES}, asurface, w_mp, rec.get("stab_w_sfc"),
                gains=dict(pol.species_gains) if pol is not None else None,
            )
        else:
            at = cp.asarray(atheta, dtype=cp.float64)
            aq = {k: cp.asarray(aspecies[k], dtype=cp.float64).copy() for k in SPECIES}
        inside = rec["inside"]
        ath = cp.where(inside, at, 0.0)          # into the last call's theta
        ath0 = cp.where(inside, 0.0, at)         # the clamped points keep the pre-call theta
        apii = cp.zeros_like(pii)
        adz = cp.zeros_like(pii)
        aw = cp.zeros_like(pii)
        ap = cp.zeros_like(pii)
        last = len(rec["calls"]) - 1
        for i in range(last, -1, -1):
            f, y = rec["calls"][i]
            # theta_i = t_new / pii
            yb = {"t": ath / pii}
            apii += -ath * y["t"] / (pii * pii)
            for k in SPECIES:
                yb[k] = aq[k]
            _z_sfc = cp.zeros(ncol, dtype=cp.float64)
            yb["sfc"] = {k: (cp.asarray(asurface[k], dtype=cp.float64) if k in asurface else _z_sfc) for k in SURFACE[:4]}
            if i == last and "frozen_fraction" in asurface:
                yb["sfc"]["frozen_fraction"] = cp.asarray(asurface["frozen_fraction"], dtype=cp.float64)
            xb = self._derivative(f, yb, adjoint=True)
            # t_in = theta_{i-1} * pii
            th_prev = (rec["calls"][i - 1][1]["t"] / pii).astype(cp.float32).astype(cp.float64) if i > 0 \
                else rec["theta0"].astype(cp.float64)
            ath = xb["t"] * pii
            apii += xb["t"] * th_prev
            ap += xb["p"]
            aw += xb["w"]
            adz += xb["dz"]
            for k in SPECIES:
                aq[k] = xb[k]
        ath0 = ath0 + ath
        if at_byp is not None:
            ath0 = ath0 + at_byp
            for k in SPECIES:
                aq[k] = aq[k] + aq_byp[k]
        if d_at_byp is not None:
            ath0 = ath0 + d_at_byp
            for k in SPECIES:
                aq[k] = aq[k] + d_aq_byp[k]
        ap += apii * self.rcp * pii / p
        az = cp.zeros((pii.shape[0] + 1, ncol), dtype=cp.float64)
        az[1:] += adz
        az[:-1] -= adz
        awi = cp.zeros((pii.shape[0] + 1, ncol), dtype=cp.float64)
        awi[:-1] = aw
        return {"theta": ath0, "pressure": ap, "z_interface": az, "w_interface": awi, "species": aq}
