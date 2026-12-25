# SPDX-License-Identifier: Apache-2.0
"""GFS v17 TEMPO microphysics (mp_tempo, mp_tempo_post) as SlotTwins of the gfs_v17 step twin.

``MpTempo`` is the tangent-linear and adjoint of the bound slot :meth:`woof.core.gfs_v17_bind.GfsV17Bindings.mp_tempo`
as it is written: GFS's moist-to-dry hand-over (specific humidity to the vapour mixing ratio, the species divided by
1 - q only when the run converts them), the layer depths from the interface geopotential, the vertical velocity from
omega and the layer density, ``ndt`` chained TEMPO calls of ``dtp / ndt`` seconds each (the generated column twin,
:class:`woof.ad.tempo_gfs.runtime.TempoGfsTwin`, one record per call), the precipitation increments ``max(0, x)``
added to the five accumulations, the frozen fraction of the last call, and the tendencies the slot writes (the
tracer tendency array zeroed, then vapour, the seven species and temperature over ``dtp``; the wind tendencies
zero).  The runtime is built as the slot builds its own (GFS host constants, the four TEMPO tables), so the twin
differentiates the same arithmetic the slot runs.

THE BREAKAGE THIS PREVENTS: the earlier adapter fed the GFS moist mass fractions to TEMPO as if they were mixing
ratios, overwrote the state instead of writing the tendencies the slot writes, built its runtime with TEMPO's own
constants instead of GFS's, made one call however many the slot makes, and wrote a precipitation rate the slot never
writes: its tangent was the derivative of another function.
"""
from __future__ import annotations

import numpy as np

from woof.ad.gfs_v17.interstitials import SlotTwin
from woof.core import gfs_v17_bind as B
from . import clear_air as CA
from . import runtime as R

#: TEMPO input name -> the slot's tracer-index setting and its default (gfs_v17_bind.mp_tempo's idx_map).
_IDX = (
    ("qv", "index_of_specific_humidity_in_tracer_concentration_array", 1),
    ("qc", "index_of_cloud_liquid_water_mixing_ratio_in_tracer_concentration_array", 2),
    ("qr", "index_of_rain_mixing_ratio_in_tracer_concentration_array", 3),
    ("qi", "index_of_cloud_ice_mixing_ratio_in_tracer_concentration_array", 4),
    ("qs", "index_of_snow_mixing_ratio_in_tracer_concentration_array", 5),
    ("qg", "index_of_graupel_mixing_ratio_in_tracer_concentration_array", 6),
    ("ni", "index_of_mass_number_concentration_of_cloud_ice_in_tracer_concentration_array", 7),
    ("nr", "index_of_mass_number_concentration_of_rain_in_tracer_concentration_array", 8),
)
SPECIES = ("qc", "qr", "qi", "qs", "qg", "ni", "nr")
SPECIES_TENDENCY = {
    "qc": "tendency_of_cloud_liquid_water_mixing_ratio",
    "qr": "tendency_of_rain_mixing_ratio",
    "qi": "tendency_of_cloud_ice_mixing_ratio",
    "qs": "tendency_of_snow_mixing_ratio",
    "qg": "tendency_of_graupel_mixing_ratio",
    "ni": "tendency_of_mass_number_concentration_of_cloud_ice_water_crystals_in_air",
    "nr": "tendency_of_mass_number_concentration_of_rain_water_in_air",
}
#: The slot's accumulations and the TEMPO surface outputs that feed each (mm a call, added in metres).
ACCUMULATIONS = (
    ("lwe_thickness_of_explicit_precipitation_amount", ("rain_precip", "ice_liquid_equiv_precip",
                                                        "snow_liquid_equiv_precip", "graupel_liquid_equiv_precip")),
    ("lwe_thickness_of_explicit_rain_amount", ("rain_precip",)),
    ("lwe_thickness_of_graupel_amount", ("graupel_liquid_equiv_precip",)),
    ("lwe_thickness_of_ice_amount", ("ice_liquid_equiv_precip",)),
    ("lwe_thickness_of_snow_amount", ("snow_liquid_equiv_precip",)),
)
SR = "ratio_of_snowfall_to_rainfall"
T_TEND = "tendency_of_air_temperature"
Q_TEND = "tendency_of_specific_humidity"
TRACER_TEND = "tendency_of_tracer_concentration"
WIND_TEND = ("tendency_of_x_wind", "tendency_of_y_wind")
OMEGA = "lagrangian_tendency_of_air_pressure"


def _dv(pool, std):
    try:
        return pool(std)
    except KeyError:
        return None


def _surface_row(name: str, nz: int) -> int:
    return len(R.OUT_FIELDS) * nz + R.OUT_SURFACE.index(name)


class MpTempo(SlotTwin):
    """mp_tempo: the bound slot, its GFS hand-over and its ``ndt`` TEMPO calls (binary64 strict column twin)."""
    slot = "mp_tempo"
    forward = (
        "GfsV17Bindings.mp_tempo",
        "file:core/tempo_runtime.py",
        "file:core/tempo_profile.py",
        "file:core/kernels/tempo325/tempo_common.cuh",
        "file:core/kernels/tempo325/tempo_processes.cuh",
        "file:core/kernels/tempo325/tempo_column.cuh",
        "file:core/kernels/tempo325/tempo_diags.cuh",
    )
    reads = ("air_temperature", "air_pressure", "geopotential_at_interface", OMEGA, "tracer_concentration")
    inputs = ("air_temperature", "air_pressure", "geopotential_at_interface", OMEGA, "tracer_concentration",
              *(a for a, _ in ACCUMULATIONS))
    outputs = (TRACER_TEND, Q_TEND, *SPECIES_TENDENCY.values(), T_TEND, *WIND_TEND, *(a for a, _ in ACCUMULATIONS), SR)
    switches = ("executed-branch tape of every TEMPO call (each comparison, threshold, saturation test and integer "
                "table index of the trajectory held); max(0, x) of each call's precipitation held at its sign; "
                "the vertical velocity reaches TEMPO only through its cloud-water fall gate (derivative exactly 0)")

    def __init__(self, *, runtime=None, tile: int = 512, stabilize_policy=None,
                 clear_air_amount: float = CA.CLEAR_AIR_AMOUNT):
        from woof.ad.gfs_v17.stabilize import AdStabilizationPolicy
        self.clear_air_amount = CA.checked_amount(clear_air_amount)
        self._rt = runtime
        self._twin = None
        self._nz = None
        self.tile = int(tile)
        self.stabilize_policy = (
            AdStabilizationPolicy.from_env() if stabilize_policy is None else stabilize_policy
        )

    # -- the slot's own setup -----------------------------------------------------------------------
    def _get_twin(self, nz: int):
        if self._twin is None or self._nz != nz:
            if self._rt is None:
                from woof.core.tempo_runtime import TempoRuntime
                from woof.tempo_assets import ensure_tempo_tables
                # exactly the slot's runtime (gfs_v17_bind.mp_tempo): GFS host constants, the TEMPO tables
                self._rt = TempoRuntime(table_dir=ensure_tempo_tables(), hailaware=False, nz_max=nz,
                                        version="v3.2.5", precision="auto", host_constants="gfs",
                                        snow_moments="upstream")  # the twins linearize v3.2.5's own
            # the stabilisation policy decides the twin (R.twin_choice): held precipitation takes the regularized
            # twin with or without WOOF_GFS_V17_ANALYTICAL_AD
            self._twin, self.twin_choice = R.build_twin(self._rt, nz, self.stabilize_policy)
            if self.twin_choice == "analytical":
                self.tile = max(self.tile, 163842)
            self._nz = nz
        return self._twin

    def _stab_weights(self, tgrs, calls, final):
        pol = getattr(self, "stabilize_policy", None)
        if pol is None or not (pol.enabled and pol.tempo_increment_damping):
            return None, None
        from woof.ad.gfs_v17.stabilize import compute_phase2_weights
        fi0 = calls[0][0]
        sp_in = {"qv": fi0["qv"], **{k: fi0[k] for k in SPECIES}}
        sp_out = {"qv": final["qv"], **{k: final[k] for k in SPECIES}}
        return compute_phase2_weights(tgrs, final["t"], sp_in, sp_out, pol)

    @staticmethod
    def _setup(f):
        from woof.core import tempo_runtime as tr
        from woof.core.tempo_profile import fortran_nint
        dtp = float(B.scalar(f, "timestep_for_physics"))
        dt_inner = float(B.scalar(f, "time_step_for_inner_loop", dtp))
        ndt = max(fortran_nint(dtp / dt_inner), 1)
        dt = dtp / ndt
        if dt <= dt_inner:
            dt = dt_inner
        rdry = tr.GFS_HOST_CONSTANTS["rdry"]
        return {
            "dtp": dtp, "ndt": ndt, "dt": dt,
            "g": float(B.scalar(f, "gravitational_acceleration", 9.80665)),
            "convert_dry": bool(B.scalar(f, "flag_for_converting_hydrometeors_from_moist_to_dry_air", False)),
            "rdry": rdry, "roverrv": rdry / tr.GFS_HOST_CONSTANTS["rv"],
            "idx": {k: int(B.scalar(f, s, dflt)) - 1 for k, s, dflt in _IDX},
        }

    def _trajectory(self, f):
        """The slot's inputs on the trajectory and, per tile and per call, the twin's record and the call's
        inputs (the forward run again, call after call: each record's primal is the forward's own)."""
        import cupy as cp
        S = self._setup(f)
        gq0 = B.need(f, "tracer_concentration", self.slot)
        tgrs = cp.ascontiguousarray(B.need(f, "air_temperature", self.slot), dtype=cp.float64)
        prsl = cp.ascontiguousarray(B.need(f, "air_pressure", self.slot), dtype=cp.float64)
        phii = cp.ascontiguousarray(B.need(f, "geopotential_at_interface", self.slot), dtype=cp.float64)
        omega = cp.ascontiguousarray(B.need(f, OMEGA, self.slot), dtype=cp.float64)
        sh0 = cp.ascontiguousarray(gq0[S["idx"]["qv"]], dtype=cp.float64)
        orig = {k: cp.ascontiguousarray(gq0[S["idx"][k]], dtype=cp.float64) for k in SPECIES}
        one_m = 1.0 - sh0
        nz, ncol = tgrs.shape
        fields = {"t": tgrs.copy(), "p": prsl, "dz": (phii[1:] - phii[:-1]) / S["g"], "qv": sh0 / one_m}
        for k in SPECIES:
            fields[k] = orig[k] / one_m if S["convert_dry"] else orig[k].copy()
        tw = self._get_twin(nz)
        ctx = R.ctx_for(tw.rt, R.gfs_v17_config(), S["dt"])
        calls = []                 # calls[i] = (fields_i (with w), rho_i)
        cur = fields
        for _ in range(S["ndt"]):
            rho = S["roverrv"] * prsl / (S["rdry"] * cur["t"] * (cur["qv"] + S["roverrv"]))
            fi = dict(cur)
            fi["w"] = -omega / (rho * S["g"])
            calls.append((fi, rho))
            # the call's outputs, from the forward runtime (the twin's record reproduces them bitwise)
            nxt = {k: fi[k] for k in ("p", "dz")}
            recs = []
            outs = {k: cp.empty_like(tgrs) for k in R.OUT_FIELDS}
            sfc = {k: cp.empty(ncol, dtype=cp.float64) for k in R.OUT_SURFACE}
            for c0 in range(0, ncol, self.tile):
                c1 = min(ncol, c0 + self.tile)
                rec = tw.record({k: cp.ascontiguousarray(fi[k]) for k in R.IN_FIELDS}, ctx,
                                np.arange(c0, c1, dtype=np.int32), keep=False)
                y = rec["yout"]
                for m, k in enumerate(R.OUT_FIELDS):
                    outs[k][:, c0:c1] = y[m * nz:(m + 1) * nz]
                for k in R.OUT_SURFACE:
                    sfc[k][c0:c1] = y[_surface_row(k, nz)]
            for k in R.OUT_FIELDS:
                nxt[k] = outs[k]
            calls[-1] = (fi, rho, sfc)
            cur = nxt
        return S, tgrs, prsl, omega, sh0, orig, one_m, calls, cur, tw, ctx

    def _sweep(self, tw, ctx, fi, x: dict, adjoint: bool) -> dict:
        """One TEMPO call's tangent (``x``: input tangents) or adjoint (``x``: output adjoints and ``sfc``) over tiles,
        the derivative to a condensate that is absent or a trace taken at a small amount (:mod:`.clear_air`)."""
        import cupy as cp
        nz, ncol = fi["t"].shape

        def sweep(f, x, adjoint):
            fields = {k: cp.ascontiguousarray(f[k]) for k in R.IN_FIELDS}
            res = {k: cp.empty((nz, ncol), dtype=cp.float64) for k in (R.IN_FIELDS if adjoint else R.OUT_FIELDS)}
            if not adjoint:
                res["sfc"] = {k: cp.empty(ncol, dtype=cp.float64) for k in R.OUT_SURFACE}
            for c0 in range(0, ncol, self.tile):
                c1 = min(ncol, c0 + self.tile)
                rec = tw.record(fields, ctx, np.arange(c0, c1, dtype=np.int32))
                if adjoint:
                    yb = cp.zeros((rec["nout"], c1 - c0), dtype=cp.float64)
                    for m, k in enumerate(R.OUT_FIELDS):
                        yb[m * nz:(m + 1) * nz] = x[k][:, c0:c1]
                    for k in R.OUT_SURFACE:
                        yb[_surface_row(k, nz)] = x["sfc"][k][c0:c1]
                    xbar = tw.adj(rec, yb)
                    for j, k in enumerate(R.IN_FIELDS):
                        res[k][:, c0:c1] = xbar[j * nz:(j + 1) * nz]
                else:
                    ydot = tw.tl(rec, cp.ascontiguousarray(cp.concatenate([x[k][:, c0:c1] for k in R.IN_FIELDS],
                                                                          axis=0)))
                    for m, k in enumerate(R.OUT_FIELDS):
                        res[k][:, c0:c1] = ydot[m * nz:(m + 1) * nz]
                    for k in R.OUT_SURFACE:
                        res["sfc"][k][c0:c1] = ydot[_surface_row(k, nz)]
                del rec
            return res
        return CA.derivative(cp, sweep, fi, x, adjoint, self.clear_air_amount)

    # -- tangent-linear -------------------------------------------------------------------------------
    def tl(self, f, d):
        import cupy as cp
        S, tgrs, prsl, omega, sh0, orig, one_m, calls, final, tw, ctx = self._trajectory(f)
        nz, ncol = tgrs.shape
        g = S["g"]
        dgq = d("tracer_concentration")
        dsh0 = dgq[S["idx"]["qv"]].copy()
        dorig = {k: dgq[S["idx"][k]].copy() for k in SPECIES}
        dtg = d("air_temperature").copy()
        dps = d("air_pressure").copy()
        dphii = d("geopotential_at_interface").copy()
        dom = _dv(d, OMEGA)
        dom = cp.zeros_like(omega) if dom is None else dom.copy()
        cur = {"t": dtg, "p": dps, "dz": (dphii[1:] - dphii[:-1]) / g, "qv": dsh0 / (one_m * one_m)}
        for k in SPECIES:
            cur[k] = (dorig[k] / one_m + orig[k] * dsh0 / (one_m * one_m)) if S["convert_dry"] else dorig[k]
        dinc = {k: cp.zeros(ncol, dtype=cp.float64) for k in R.OUT_SURFACE}
        dff = None
        for i, (fi, rho, sfc) in enumerate(calls):
            ro = S["roverrv"]
            drho = rho * (cur["p"] / prsl - cur["t"] / fi["t"] - cur["qv"] / (fi["qv"] + ro))
            dw = -dom / (rho * g) + omega * drho / (rho * rho * g)
            xin = dict(cur)
            xin["w"] = dw
            ydot_all = self._sweep(tw, ctx, fi, xin, False)
            ys = ydot_all["sfc"]
            for k in ("rain_precip", "ice_liquid_equiv_precip", "snow_liquid_equiv_precip",
                      "graupel_liquid_equiv_precip"):
                dinc[k] += cp.where(sfc[k] > 0.0, ys[k], 0.0) / 1000.0
            dff = ys["frozen_fraction"]
            nxt = {"p": cur["p"], "dz": cur["dz"]}
            for k in R.OUT_FIELDS:
                nxt[k] = ydot_all[k]
            cur = nxt
        # outputs, in the slot's order of writing
        qv_n = final["qv"]
        one_p = 1.0 + qv_n
        dsh_new = cur["qv"] / (one_p * one_p)
        out = {Q_TEND: (dsh_new - dsh0) / S["dtp"], T_TEND: (cur["t"] - dtg) / S["dtp"]}
        for k in SPECIES:
            if S["convert_dry"]:
                dvn = cur[k] / one_p - final[k] * cur["qv"] / (one_p * one_p)
            else:
                dvn = cur[k]
            out[SPECIES_TENDENCY[k]] = (dvn - dorig[k]) / S["dtp"]
        w_mp, w_sfc = self._stab_weights(tgrs, calls, final)
        if w_mp is not None:
            pol = self.stabilize_policy
            out[Q_TEND] = out[Q_TEND] * (w_mp if pol.gain("qv") == 1.0 else pol.gain("qv") * w_mp)
            out[T_TEND] = out[T_TEND] * w_mp
            for k in SPECIES:
                g = pol.gain(k)
                out[SPECIES_TENDENCY[k]] = out[SPECIES_TENDENCY[k]] * (w_mp if g == 1.0 else g * w_mp)
            for p_k in dinc:
                dinc[p_k] = dinc[p_k] * w_sfc
            if dff is not None:
                dff = dff * w_sfc
        d(TRACER_TEND)[...] = 0.0
        d(Q_TEND)[...] = out[Q_TEND]
        for k in SPECIES:
            d(SPECIES_TENDENCY[k])[...] = out[SPECIES_TENDENCY[k]]
        d(T_TEND)[...] = out[T_TEND]
        for w in WIND_TEND:
            dw_ = _dv(d, w)
            if dw_ is not None:
                dw_[...] = 0.0
        for acc, parts in ACCUMULATIONS:
            da = _dv(d, acc)
            if da is not None:
                da += sum(dinc[p] for p in parts)
        dsr = _dv(d, SR)
        if dsr is not None:
            dsr[...] = dff

    # -- adjoint --------------------------------------------------------------------------------------
    def ad(self, f, a):
        import cupy as cp
        S, tgrs, prsl, omega, sh0, orig, one_m, calls, final, tw, ctx = self._trajectory(f)
        nz, ncol = tgrs.shape
        g, ro = S["g"], S["roverrv"]
        # read every output's adjoint first (species tendencies may be rows of the tracer tendency array)
        a_sr = _dv(a, SR)
        a_sr = cp.zeros(ncol, dtype=cp.float64) if a_sr is None else a_sr.copy()
        a_acc = {}
        for acc, _ in ACCUMULATIONS:
            v = _dv(a, acc)
            a_acc[acc] = cp.zeros(ncol, dtype=cp.float64) if v is None else v.copy()   # identity: kept in a
        a_T = a(T_TEND).copy()
        a_sp = {k: a(SPECIES_TENDENCY[k]).copy() for k in SPECIES}
        a_q = a(Q_TEND).copy()
        w_mp, w_sfc = self._stab_weights(tgrs, calls, final)
        if w_mp is not None:
            pol = self.stabilize_policy
            a_T = a_T * w_mp
            a_q = a_q * (w_mp if pol.gain("qv") == 1.0 else pol.gain("qv") * w_mp)
            a_sp = {k: v * (w_mp if pol.gain(k) == 1.0 else pol.gain(k) * w_mp) for k, v in a_sp.items()}
            a_sr = a_sr * w_sfc
            a_acc = {k: v * w_sfc for k, v in a_acc.items()}
        # the overwritten outputs carry no adjoint past the slot
        if _dv(a, SR) is not None:
            a(SR)[...] = 0.0
        for w in WIND_TEND:
            v = _dv(a, w)
            if v is not None:
                v[...] = 0.0
        a(T_TEND)[...] = 0.0
        for k in SPECIES:
            a(SPECIES_TENDENCY[k])[...] = 0.0
        a(Q_TEND)[...] = 0.0
        a(TRACER_TEND)[...] = 0.0
        # back through the tendencies to the last call's outputs
        dtp = S["dtp"]
        qv_n = final["qv"]
        one_p = 1.0 + qv_n
        ybar = {k: cp.zeros_like(tgrs) for k in R.OUT_FIELDS}
        ybar["t"] = a_T / dtp
        a_tgrs = -a_T / dtp
        a_sh0 = -a_q / dtp
        ybar["qv"] = (a_q / dtp) / (one_p * one_p)
        a_orig = {}
        for k in SPECIES:
            g_ = a_sp[k] / dtp
            a_orig[k] = -g_
            if S["convert_dry"]:
                ybar[k] = g_ / one_p
                ybar["qv"] = ybar["qv"] - g_ * final[k] / (one_p * one_p)
            else:
                ybar[k] = g_
        a_inc = {"rain_precip": a_acc["lwe_thickness_of_explicit_precipitation_amount"]
                 + a_acc["lwe_thickness_of_explicit_rain_amount"],
                 "graupel_liquid_equiv_precip": a_acc["lwe_thickness_of_explicit_precipitation_amount"]
                 + a_acc["lwe_thickness_of_graupel_amount"],
                 "ice_liquid_equiv_precip": a_acc["lwe_thickness_of_explicit_precipitation_amount"]
                 + a_acc["lwe_thickness_of_ice_amount"],
                 "snow_liquid_equiv_precip": a_acc["lwe_thickness_of_explicit_precipitation_amount"]
                 + a_acc["lwe_thickness_of_snow_amount"]}
        a_p = cp.zeros_like(tgrs)
        a_dz = cp.zeros_like(tgrs)
        a_om = cp.zeros_like(omega)
        last = len(calls) - 1
        for i in range(last, -1, -1):
            fi, rho, sfc = calls[i]
            sb = {k: cp.zeros(ncol, dtype=cp.float64) for k in R.OUT_SURFACE}
            for k in a_inc:
                sb[k] = cp.where(sfc[k] > 0.0, a_inc[k], 0.0) / 1000.0
            if i == last:
                sb["frozen_fraction"] = a_sr
            xb = self._sweep(tw, ctx, fi, {**ybar, "sfc": sb}, True)
            # w = -omega / (rho g), rho = ro p / (rdry t (qv + ro))
            a_w = xb["w"]
            a_om += -a_w / (rho * g)
            a_rho = a_w * omega / (rho * rho * g)
            a_p += xb["p"] + a_rho * rho / prsl
            a_dz += xb["dz"]
            nb = {k: xb[k] for k in R.OUT_FIELDS}
            nb["t"] = nb["t"] - a_rho * rho / fi["t"]
            nb["qv"] = nb["qv"] - a_rho * rho / (fi["qv"] + ro)
            ybar = nb
        # back through the hand-over
        a_tgrs = a_tgrs + ybar["t"]
        a_sh0 = a_sh0 + ybar["qv"] / (one_m * one_m)
        for k in SPECIES:
            if S["convert_dry"]:
                a_orig[k] = a_orig[k] + ybar[k] / one_m
                a_sh0 = a_sh0 + ybar[k] * orig[k] / (one_m * one_m)
            else:
                a_orig[k] = a_orig[k] + ybar[k]
        a("air_temperature")[...] += a_tgrs
        a("air_pressure")[...] += a_p
        aphii = a("geopotential_at_interface")
        aphii[1:] += a_dz / g
        aphii[:-1] -= a_dz / g
        ao = _dv(a, OMEGA)
        if ao is not None:
            ao += a_om
        agq = a("tracer_concentration")
        agq[S["idx"]["qv"]] += a_sh0
        for k in SPECIES:
            agq[S["idx"][k]] += a_orig[k]


class MpTempoPost(SlotTwin):
    """mp_tempo_post: temperature-tendency limiter (inactive in GFS v17 when ttendlim < 0; linear clamp otherwise)."""
    slot = "mp_tempo_post"
    forward = ("GfsV17Bindings.mp_tempo_post",)
    reads = ("tendency_of_air_temperature", "dimensionless_exner_function",
             "max_tendency_of_air_potential_temperature_due_to_large_scale_precipitation")
    inputs = ("tendency_of_air_temperature", "dimensionless_exner_function")
    outputs = ("tendency_of_air_temperature",)
    switches = "ttendlim temperature-tendency clamp (inactive in GFS v17 when ttendlim < 0)"

    @staticmethod
    def _lim(f):
        return float(B.scalar(f, "max_tendency_of_air_potential_temperature_due_to_large_scale_precipitation",
                              -999.0))

    def tl(self, f, d):
        import cupy as cp
        lim = self._lim(f)
        if lim < 0.0:
            return
        dtgrs = B.need(f, "tendency_of_air_temperature", self.slot)
        prslk = B.need(f, "dimensionless_exner_function", self.slot)
        x = dtgrs / prslk
        ddt = d("tendency_of_air_temperature")
        dpr = d("dimensionless_exner_function")
        # mp_tend = clamp(dtgrs / prslk); out = mp_tend * prslk
        dx = ddt / prslk - dtgrs * dpr / (prslk * prslk)
        inside = (x <= lim) & (x >= -lim)
        clamped = cp.where(x > lim, lim, cp.where(x < -lim, -lim, x))
        ddt[...] = cp.where(inside, dx, 0.0) * prslk + clamped * dpr

    def ad(self, f, a):
        import cupy as cp
        lim = self._lim(f)
        if lim < 0.0:
            return
        dtgrs = B.need(f, "tendency_of_air_temperature", self.slot)
        prslk = B.need(f, "dimensionless_exner_function", self.slot)
        x = dtgrs / prslk
        inside = (x <= lim) & (x >= -lim)
        clamped = cp.where(x > lim, lim, cp.where(x < -lim, -lim, x))
        g = a("tendency_of_air_temperature").copy()
        gx = cp.where(inside, g * prslk, 0.0)
        a("tendency_of_air_temperature")[...] = gx / prslk
        a("dimensionless_exner_function")[...] += g * clamped - gx * dtgrs / (prslk * prslk)


TWINS = {"mp_tempo": MpTempo, "mp_tempo_post": MpTempoPost}
