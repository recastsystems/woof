# SPDX-License-Identifier: Apache-2.0
"""Adjoints of the regional engine's named seams (``woof.core.ad_seams``).

Each handler below is called in place of the seam it is registered for while
a window is being recorded.  It runs the engine's own function unchanged
(``_orig_*``) and records the transpose of the array moves that function
makes outside CUDA kernels: copies, sums, map-factor scalings, the Exner
power, radiation packing and unpacking, cloud fraction, hydrometeor paths and
the flux-to-heating step.  The derivative formulas are written from the
engine's own Python functions they sit on.

Held at the forward's values (zero derivative): the cloud-fraction regime
switches (a cell's fraction below 0.01 or relative humidity at or above 1),
the radius bounds of the radiation optics, and the ozone profile outside its
table.

With ``Regularisation(cloud_fraction="held")`` (an option, off by default;
options.py) the cloud fraction itself is held too: ``rrtmgp.cal_cldfra1`` gets
no derivative and the in-cloud water paths are differentiated with cloud
fraction fixed, so the sensitivity of radiation to cloud fraction is omitted.
"""
from __future__ import annotations

try:  # the handlers run on a card; the table of seam names is read without one
    import cupy as cp
except ImportError:  # pragma: no cover - CPU-only installs
    cp = None

from woof.core import constants as c
from woof.core import dycore as gdycore
from woof.ingest import lateral_bc  # noqa: F401  (seam owners are imported for their names)

from woof.ad.regional.precision import W
from woof.ad.regional.recorder import det_sum_axis

__all__ = ["SEAMS", "SeamDispatch", "set_recorder"]

#: seam name -> handler(original function, *args, **kwargs)
SEAMS: dict = {}

_CURRENT = [None]


def set_recorder(recorder) -> None:
    _CURRENT[0] = recorder


def _eng():
    e = _CURRENT[0]
    if e is not None and e.active and not e._in_hook:
        return e
    return None


def _cloud_fraction_held() -> bool:
    """Regularisation.cloud_fraction == "held" (an approximation, off by default; options.py)."""
    from woof.ad.regional.options import current
    return current().cloud_fraction == "held"


def _seam(name):
    def register(handler):
        if name in SEAMS:
            raise ValueError(f"seam {name!r} has two handlers")
        SEAMS[name] = handler
        return handler
    return register


#: Seams whose handler records the transpose of the whole function.  Kernels
#: the function launches through woof's IEEE loader (``woof.core.ieee_module``,
#: libm-exact helpers such as ``nmp_slab_expf``) are covered by that transpose
#: and are not recorded again; any other such launch stops the window.
WHOLE_TRANSPOSE = frozenset({
    "rrtmgp.cal_cldfra1", "rrtmgp.hydrometeor_paths", "rrtmgp._interface_temperatures",
    "rrtmgp._fluxes_to_radiation", "rrtmgp.cloudy_background_radii", "rrtmgp.ozone_interp",
    "rrtmgp.RRTMGPRadiation._columns", "physics._physics_exner", "physics._radiation_theta_total",
    "surface_humidity.cap_surface_q2",
})


#: Seams whose function only launches kernels the launch observer sees (each counts its own outputs as
#: written), so the arrays they are handed are not counted as written again (``SeamDispatch``): the
#: input copies of the mass fluxes, map factors and coefficients they read stay shared.
_LAUNCH_ONLY_SEAMS = frozenset({
    "moist.launch_flux_div_scalar", "moist.launch_pd_fluxes", "moist.launch_pd_renorm_apply",
    "dycore.launch_wrf_smag2d_hd", "dycore.add_diff6_row", "ysu.launch_ysu", "thompson.launch_adapter_prepare",
})


class SeamDispatch:
    """The ``woof.core.ad_seams`` handler: a seam's adjoint while recording, the seam itself otherwise."""

    def __call__(self, name, function, args, kwargs):
        e = _eng()
        if e is None:
            return function(*args, **kwargs)
        handler = SEAMS.get(name)
        if handler is None:
            return function(*args, **kwargs)
        if name not in WHOLE_TRANSPOSE:
            out = handler(function, *args, **kwargs)
        else:
            e.whole_transpose_depth += 1
            try:
                out = handler(function, *args, **kwargs)
            finally:
                e.whole_transpose_depth -= 1
        # a seam may write the arrays it is handed or returns with array operations no launch observer
        # sees: no input copy taken before it is shared after it (Recorder._input_copy)
        if name not in _LAUNCH_ONLY_SEAMS:
            e.mark_reachable(*args, *kwargs.values(), out)
        return out

@_seam('state.DomainState.scratch')
def _hook_scratch(_orig_scratch, self, *args, **kwargs):
    out = _orig_scratch(self, *args, **kwargs)
    e = _eng()
    if e is not None and isinstance(out, cp.ndarray):
        e.pin(out)
    return out


@_seam('state.DomainState.total_mu')
def _hook_total_mu(_orig_total_mu, self, *args, **kwargs):
    out = _orig_total_mu(self, *args, **kwargs)
    e = _eng()
    if e is not None and isinstance(out, cp.ndarray):
        e.record_copy(self.mup, out, "seam::total_mu")
    return out


@_seam('state.DomainState.total_theta')
def _hook_total_theta(_orig_total_theta, self, *args, **kwargs):
    out = _orig_total_theta(self, *args, **kwargs)
    e = _eng()
    if e is not None and isinstance(out, cp.ndarray):
        e.record_copy(self.thp, out, "seam::total_theta")
    return out


@_seam('physics._physics_exner')
def _hook_phys_exner(_orig_phys_exner, p, **kwargs):
    out = _orig_phys_exner(p, **kwargs)
    e = _eng()
    if e is not None and isinstance(p, cp.ndarray) and isinstance(out, cp.ndarray):
        p_snap = p.copy()
        out_snap = out.copy()
        e.pin(p); e.pin(out)
        rcp = float(c.RCP)
        def _bwd_exner():
            cot = e.take_and_zero_grad(out)
            if cot is not None:
                e.add_grad(p, cot * (rcp * out_snap.astype(W.dtype) / p_snap.astype(W.dtype)))
        e.record_custom_op("seam::physics_exner", _bwd_exner)
    return out


@_seam('physics._checked_array')
def _hook_checked_arr(_orig_checked_arr, value, shape, name):
    out = _orig_checked_arr(value, shape, name)
    e = _eng()
    if (e is not None and isinstance(value, cp.ndarray) and isinstance(out, cp.ndarray)
            and value.dtype in (cp.float32, cp.float64) and out is not value):
        e.record_copy(value, out, f"seam::checked_{name}")
    return out


@_seam('physics._prepare_atmosphere_fused')
def _hook_prep_atm_fused(_orig_prep_atm_fused, state):
    e = _eng()
    if e is None:
        return _orig_prep_atm_fused(state)
    pending_dec = getattr(e, "_ad_pending_wrf_rth_decouple", None)
    if pending_dec is not None:
        e._ad_pending_wrf_rth_decouple = None
        src_out, dst_wrf = pending_dec
        e.record_copy(src_out, dst_wrf, "seam::wrf_rthraten_decouple_copy")
    res = _orig_prep_atm_fused(state)
    if res is None:
        return None
    u_out, v_out = res["u"], res["v"]
    z_out, dz_out = res["z_interface"], res["dz"]
    u_src, v_src, php_src = state.u, state.v, state.php
    e.pin(u_out); e.pin(v_out); e.pin(z_out); e.pin(dz_out)
    e.pin(u_src); e.pin(v_src); e.pin(php_src)

    def _bwd_atm_geom():
        c_dz = e.take_and_zero_grad(dz_out)
        if c_dz is not None:
            gz = e.grad_view(z_out)
            gz[1:] += c_dz
            gz[:-1] -= c_dz
        c_z = e.take_and_zero_grad(z_out)
        if c_z is not None:
            e.add_grad(php_src, c_z / float(c.G))
        c_u = e.take_and_zero_grad(u_out)
        if c_u is not None:
            gu = e.grad_view(u_src)
            gu[:, :, :-1] += 0.5 * c_u
            gu[:, :, 1:] += 0.5 * c_u
        c_v = e.take_and_zero_grad(v_out)
        if c_v is not None:
            gv = e.grad_view(v_src)
            gv[:, :-1, :] += 0.5 * c_v
            gv[:, 1:, :] += 0.5 * c_v

    e.record_custom_op("seam::prepare_atmosphere_geom", _bwd_atm_geom)
    return res


@_seam('physics.PhysicsTendencies.add_to_slow')
def _hook_add_to_slow(_orig_add_to_slow, self, state):
    res = _orig_add_to_slow(self, state)
    e = _eng()
    if e is not None:
        e.record_add_inplace(self.ru, state.ru_t, "seam::add_to_slow_ru")
        e.record_add_inplace(self.rv, state.rv_t, "seam::add_to_slow_rv")
        e.record_add_inplace(self.rtheta, state.rth_t, "seam::add_to_slow_rth")
        if self.rw is not None:
            e.record_add_inplace(self.rw, state.rw_t, "seam::add_to_slow_rw")
    return res


@_seam('surface_humidity.cap_surface_q2')
def _hook_cap_q2(_orig_cap_q2, q2, qv1, xland, *, xp, include_water=False):
    e = _eng()
    if e is None:
        return _orig_cap_q2(q2, qv1, xland, xp=xp, include_water=include_water)
    q2_pre = q2.copy()
    qv1_pre = qv1.copy()
    xland_pre = xland.copy()
    e.pin(q2); e.pin(qv1)
    res = _orig_cap_q2(q2, qv1, xland, xp=xp, include_water=include_water)
    def _bwd_cap_q2():
        cot = e.take_and_zero_grad(q2)
        if cot is None:
            return
        cap_val = 1.05 * qv1_pre.astype(W.dtype)
        q2_64 = q2_pre.astype(W.dtype)
        clamped = (q2_64 > cap_val) if include_water else ((xland_pre < 1.5) & (q2_64 > cap_val))
        e.add_grad(q2, cp.where(clamped, 0.0, cot))
        e.add_grad(qv1, cp.where(clamped, 1.05 * cot, 0.0))
    e.mark_written(q2)
    e.record_custom_op("seam::cap_surface_q2", _bwd_cap_q2)
    return res


@_seam('physics._radiation_theta_total')
def _hook_rad_total(_orig_rad_total, longwave, shortwave):
    out = _orig_rad_total(longwave, shortwave)
    e = _eng()
    if e is not None and isinstance(out, cp.ndarray):
        srcs = []
        if isinstance(longwave, cp.ndarray):
            srcs.append((longwave, 1.0))
        if isinstance(shortwave, cp.ndarray):
            srcs.append((shortwave, 1.0))
        if srcs:
            e.record_linear(srcs, out, "seam::radiation_theta_total")
    return out


@_seam('physics.couple_column_tendencies')
def _hook_couple_col(_orig_couple_col, state, cfg, *args, **kwargs):
    e = _eng()
    if e is not None:
        rad_drv = getattr(e, "_ad_in_run_radiation", None)
        rtheta = kwargs.get("rtheta", None)
        if rad_drv is not None and isinstance(rtheta, cp.ndarray):
            if isinstance(rad_drv.rthraten, cp.ndarray) and rad_drv.rthraten is not rtheta:
                e.record_copy(rtheta, rad_drv.rthraten, "seam::copy_rthraten")
            wrf_rth = getattr(rad_drv, "_wrf_rthraten", None)
            if isinstance(wrf_rth, cp.ndarray) and wrf_rth is not rtheta:
                e.record_copy(rtheta, wrf_rth, "seam::copy_wrf_rthraten")
        # At physics.py:7904, advance() calls couple_column_tendencies(state, cfg, rtheta=self._wrf_rthraten)
        # immediately before self._wrf_rthraten *= mass and self._compose_tendencies(cfg)!
        phys_drv = getattr(state, "physics", None)
        wrf_rth_adv = getattr(phys_drv, "_wrf_rthraten", None) if phys_drv is not None else None
        if rad_drv is None and isinstance(rtheta, cp.ndarray) and rtheta is wrf_rth_adv:
            e._ad_pending_wrf_rth_mul = (rtheta, rtheta.astype(W.dtype), state)
    return _orig_couple_col(state, cfg, *args, **kwargs)


@_seam('rrtmgp.RRTMGPRadiation.__call__')
def _hook_rad_call(_orig_rad_call, self, *args, **kwargs):
    res = _orig_rad_call(self, *args, **kwargs)
    e = _eng()
    state_arg = kwargs.get("state", args[0] if args else None)
    if e is not None and state_arg is not None and getattr(state_arg, "physics", None) is not None:
        state_arg.physics._ad_last_rad_res = res
    return res


@_seam('physics.PhysicsDriver._run_radiation')
def _hook_run_rad(_orig_run_rad, self, atmosphere, *args, **kwargs):
    e = _eng()
    if e is None:
        return _orig_run_rad(self, atmosphere, *args, **kwargs)
    self._ad_last_rad_res = None
    if "p_hyd" in self.fields and "pressure" in atmosphere:
        e.record_copy(atmosphere["pressure"], self.fields["p_hyd"], "seam::copy_p_hyd")
    e._ad_in_run_radiation = self
    held = bool(getattr(e, "hold_radiation_calls", False))
    if held:
        e.held_block += 1    # Adjoint(radiation="held"): every launch of the call is a hold
    try:
        out = _orig_run_rad(self, atmosphere, *args, **kwargs)
    finally:
        e._ad_in_run_radiation = None
        if held:
            e.held_block -= 1
    res = getattr(self, "_ad_last_rad_res", None)
    if res is not None:
        # Note: physics.py:3216-3217 copies _checked_array(res.swdown) -> self.fields["swdown"],
        # and _checked_array already linked res.swdown -> checked_swdown; linking res.swdown -> fields["swdown"]
        # directly bypasses the dead temporary checked_swdown (which had zero readers after line 3216!).
        if isinstance(res.swdown, cp.ndarray) and "swdown" in self.fields:
            e.record_copy(res.swdown, self.fields["swdown"], "seam::copy_swdown")
        if isinstance(res.glw, cp.ndarray) and "glw" in self.fields:
            e.record_copy(res.glw, self.fields["glw"], "seam::copy_glw")
    return out


@_seam('physics.PhysicsDriver.radiation_theta_forcing')
def _hook_rad_forcing(_orig_rad_forcing, self):
    e = _eng()
    if e is None:
        return _orig_rad_forcing(self)
    out = _orig_rad_forcing(self)
    if isinstance(out, cp.ndarray):
        if getattr(self, "_wrf_rthraten", None) is None:
            srcs = []
            if isinstance(self.rthratenlw, cp.ndarray):
                srcs.append((self.rthratenlw, 1.0))
            if isinstance(self.rthratensw, cp.ndarray):
                srcs.append((self.rthratensw, 1.0))
            if srcs:
                e.record_linear(srcs, out, "seam::rad_theta_forcing_sum")
        elif getattr(self, "_wrf_rthraten_coupled", False):
            # out = _wrf_rthraten / mass; mass = c1h * mut + c2h
            wrf_r = self._wrf_rthraten
            st = self.state
            mut = st.total_mu()
            c1h64 = st.c1h.astype(W.dtype).reshape(-1, 1, 1)
            c2h64 = st.c2h.astype(W.dtype).reshape(-1, 1, 1)
            mass64 = c1h64 * mut.astype(W.dtype)[None] + c2h64
            out64 = out.astype(W.dtype)
            e.pin(wrf_r); e.pin(st.mup); e.pin(out)
            def _bwd_rtf_div():
                cot = e.take_and_zero_grad(out)
                if cot is not None:
                    e.add_grad(wrf_r, cot / mass64)
                    g_mass = -cot * out64 / mass64
                    e.add_grad(st.mup, det_sum_axis(g_mass * c1h64, axis=0))
            e.record_custom_op("seam::rad_theta_forcing_div", _bwd_rtf_div)
            # At physics.py:7435, advance() immediately executes self._wrf_rthraten[...] = out!
            e._ad_pending_wrf_rth_decouple = (out, wrf_r)
        e._ad_last_rad_forcing = out
    return out


@_seam('ysu.launch_ysu')
def _hook_launch_ysu(_orig_launch_ysu, *args, **kwargs):
    e = _eng()
    if e is not None:
        rthraten = kwargs.get("rthraten", None)
        last_rtf = getattr(e, "_ad_last_rad_forcing", None)
        if isinstance(rthraten, cp.ndarray) and isinstance(last_rtf, cp.ndarray) and rthraten is not last_rtf:
            e.record_copy(last_rtf, rthraten, "seam::ysu_rthraten_contig")
    out = _orig_launch_ysu(*args, **kwargs)
    if e is not None and isinstance(out, dict):
        e._ad_last_ysu_out = out
    return out


@_seam('physics.PhysicsDriver._run_ysu')
def _hook_run_ysu(_orig_run_ysu, self, atmosphere, cfg, *args, **kwargs):
    e = _eng()
    if e is None:
        return _orig_run_ysu(self, atmosphere, cfg, *args, **kwargs)
    e._ad_last_ysu_out = None
    res = _orig_run_ysu(self, atmosphere, cfg, *args, **kwargs)
    yout = getattr(e, "_ad_last_ysu_out", None)
    if isinstance(yout, dict):
        f = self.fields
        if "hpbl" in yout and "pblh" in f:
            e.record_copy(yout["hpbl"], f["pblh"], "seam::ysu_copy_pblh")
        if "exch_h" in yout and "exch_h" in f:
            e.record_copy(yout["exch_h"], f["exch_h"], "seam::ysu_copy_exch_h")
        if "exch_m" in yout and "exch_m" in f:
            e.record_copy(yout["exch_m"], f["exch_m"], "seam::ysu_copy_exch_m")
    return res


@_seam('physics.PhysicsDriver._compose_tendencies')
def _hook_compose_tend(_orig_compose_tend, self, cfg):
    e = _eng()
    if e is not None:
        pending_mul = getattr(e, "_ad_pending_wrf_rth_mul", None)
        if pending_mul is not None:
            e._ad_pending_wrf_rth_mul = None
            wrf_r, wrf_pre64, st = pending_mul
            c1h64 = st.c1h.astype(W.dtype).reshape(-1, 1, 1)
            c2h64 = st.c2h.astype(W.dtype).reshape(-1, 1, 1)
            mass64 = c1h64 * (st.mub + st.mup).astype(W.dtype)[None] + c2h64
            e.pin(wrf_r); e.pin(st.mup)
            def _bwd_wrf_mul():
                cot = e.take_and_zero_grad(wrf_r)
                if cot is not None:
                    e.add_grad(wrf_r, cot * mass64)
                    e.add_grad(st.mup, det_sum_axis(cot * wrf_pre64 * c1h64, axis=0))
            e.mark_written(wrf_r)
            e.record_custom_op("seam::wrf_rthraten_couple_mul", _bwd_wrf_mul)
    res = _orig_compose_tend(self, cfg)
    if e is not None and self.pbl_tendencies is not None and self.tendencies is not None:
        pbl = self.pbl_tendencies
        tgt = self.tendencies
        if isinstance(pbl.ru, cp.ndarray) and isinstance(tgt.ru, cp.ndarray) and pbl.ru is not tgt.ru:
            e.record_copy(pbl.ru, tgt.ru, "seam::compose_ru")
        if isinstance(pbl.rv, cp.ndarray) and isinstance(tgt.rv, cp.ndarray) and pbl.rv is not tgt.rv:
            e.record_copy(pbl.rv, tgt.rv, "seam::compose_rv")
        for name in ("rqr", "rqi", "rqs"):
            src = getattr(pbl, name, None)
            dst = getattr(tgt, name, None)
            if isinstance(src, cp.ndarray) and isinstance(dst, cp.ndarray) and src is not dst:
                e.record_copy(src, dst, f"seam::compose_{name}")
    return res


@_seam('physics.PhysicsDriver._run_sfclay')
def _hook_run_sfclay(_orig_run_sfclay, self, atmosphere, cfg, *args, **kwargs):
    e = _eng()
    if e is not None and "psfc" in self.fields and "p_interface" in atmosphere:
        e.record_copy(atmosphere["p_interface"][0], self.fields["psfc"], "seam::copy_psfc")
    return _orig_run_sfclay(self, atmosphere, cfg, *args, **kwargs)


@_seam('physics.PhysicsDriver.accept_microphysics')
def _hook_accept_mp(_orig_accept_mp, self, result, *args, **kwargs):
    e = _eng()
    if e is None:
        return _orig_accept_mp(self, result, *args, **kwargs)
    rainncv = getattr(result, "rainncv", None)
    r_snap = rainncv.copy() if isinstance(rainncv, cp.ndarray) else None
    if r_snap is not None:
        e.pin(rainncv); e.pin(self._pending_rainbl)
    res = _orig_accept_mp(self, result, *args, **kwargs)
    if r_snap is not None:
        def _bwd_accept():
            gv = e.grad_view(self._pending_rainbl)
            if gv is not None:
                e.add_grad(rainncv, cp.where(r_snap > 0.0, gv, 0.0))
        e.record_custom_op("seam::accept_microphysics_rainbl", _bwd_accept)
    return res


@_seam('physics.PhysicsDriver._run_noah')
def _hook_run_noah(_orig_run_noah, self, atmosphere, cfg, itimestep):
    e = _eng()
    if e is not None:
        pend = self._pending_rainbl
        rbl = self.fields["rainbl"]
        e.pin(pend); e.pin(rbl)
        e.record_add_inplace(pend, rbl, "seam::noah_add_pending_rainbl")
        e.record_zero(pend, "seam::noah_zero_pending_rainbl")
    return _orig_run_noah(self, atmosphere, cfg, itimestep)


@_seam('thompson.launch_adapter_prepare')
def _hook_th_prep(_orig_th_prep, thb, thp, phb, php, th, pii, *args, **kwargs):
    e = _eng()
    if e is not None and isinstance(pii, cp.ndarray):
        p_ref = getattr(e, "_ad_current_state_p", None)
        if p_ref is not None:
            p_snap = p_ref.copy()
            pii_snap = pii.copy()
            e.pin(p_ref); e.pin(pii)
            rcp = float(c.RCP)
            def _bwd_pii():
                cot = e.take_and_zero_grad(pii)
                if cot is not None:
                    e.add_grad(p_ref, cot * (rcp * pii_snap.astype(W.dtype) / p_snap.astype(W.dtype)))
            e.record_custom_op("seam::thompson_pii_exner", _bwd_pii)
    return _orig_th_prep(thb, thp, phb, php, th, pii, *args, **kwargs)


@_seam('microphysics.apply')
def _hook_mp_apply(_orig_mp_apply, state, cfg, *args, **kwargs):
    e = _eng()
    if e is not None:
        e._ad_current_state_p = state.p
    return _orig_mp_apply(state, cfg, *args, **kwargs)


@_seam('rrtmgp.ozone_interp')
def _hook_cp_interp(_orig_cp_interp, x, xp, fp, *args, **kwargs):
    out = _orig_cp_interp(x, xp, fp, *args, **kwargs)
    e = _eng()
    if e is not None and isinstance(out, cp.ndarray):
        oz_ctx = getattr(e, "_ad_ozone_interp_ctx", None)
        if oz_ctx is not None:
            play_ref, oz_logp, oz_vmr = oz_ctx
            e._ad_ozone_interp_ctx = None
            # out = cp.interp(cp.log(play).ravel(), oz_logp, oz_vmr)
            lp = cp.log(play_ref.astype(W.dtype)).ravel()
            xp64 = cp.asarray(oz_logp, dtype=W.dtype)
            fp64 = cp.asarray(oz_vmr, dtype=W.dtype)
            # Compute exact piecewise-linear derivative d(ozone)/d(log_p)
            idx = cp.searchsorted(xp64, lp, side="right") - 1
            in_range = (lp >= xp64[0]) & (lp <= xp64[-1]) & (idx >= 0) & (idx < xp64.size - 1)
            idx_c = cp.clip(idx, 0, xp64.size - 2)
            dx_seg = xp64[idx_c + 1] - xp64[idx_c]
            df_seg = fp64[idx_c + 1] - fp64[idx_c]
            slope = cp.where(in_range & (dx_seg != 0.0), df_seg / cp.where(dx_seg != 0.0, dx_seg, 1.0), 0.0)
            play64 = play_ref.astype(W.dtype)
            d_oz_d_play = (slope / play64.ravel()).reshape(play_ref.shape)
            e.pin(play_ref); e.pin(out)
            def _bwd_ozone_interp():
                cot = e.take_and_zero_grad(out)
                if cot is not None:
                    e.add_grad(play_ref, cot.reshape(play_ref.shape) * d_oz_d_play)
            e.record_custom_op("seam::rrtmgp_ozone_interp", _bwd_ozone_interp)
    return out


@_seam('rrtmgp.RRTMGPRadiation._gas_vmr')
def _hook_gas_vmr(_orig_gas_vmr, self, tables, play, qv, *args, **kwargs):
    e = _eng()
    if e is not None and isinstance(play, cp.ndarray):
        e._ad_ozone_interp_ctx = (play, self._ozone_logp, self._ozone_vmr)
    try:
        return _orig_gas_vmr(self, tables, play, qv, *args, **kwargs)
    finally:
        if e is not None:
            e._ad_ozone_interp_ctx = None


@_seam('rrtmgp.RRTMGPRadiation._columns')
def _hook_columns(_orig_columns, array):
    out = _orig_columns(array)
    e = _eng()
    if e is not None and isinstance(array, cp.ndarray) and isinstance(out, cp.ndarray) and array.dtype in (cp.float32, cp.float64):
        nz, ny, nx = array.shape
        e.pin(array); e.pin(out)
        def _bwd_cols():
            cot = e.take_and_zero_grad(out)
            if cot is not None:
                e.add_grad(array, cot.reshape(ny, nx, nz).transpose(2, 0, 1))
        e.record_custom_op("seam::rrtmgp_columns", _bwd_cols)
    return out


@_seam('rrtmgp._bound_to_gas_tables')
def _hook_bound_gas_tables(_orig_bound, play, temperature, tables):
    """The bound of the radiation column to its gas tables (``rrtmgp._bound_to_gas_tables``): the identity inside the
    tables' range, the edge outside it.

    THE BREAKAGE THIS PREVENTS: the bound returns its layer pressures and temperatures (and, called again, the level
    temperatures) as new arrays (``cupy.maximum`` / ``cupy.minimum``), which no launch observer sees.  Unrecorded, the
    radiation's derivative with respect to layer pressure and temperature stopped at those copies: on
    ``storm48calm-real``'s radiation step the surface longwave handed to Noah (GLW) had no derivative at all (finite
    differences +12 along the gate's geopotential direction), so the skin temperature read 5 % low against
    geopotential and theta and the white ``php`` row read a steady +2.1 % (``tests/test_ad_regional_gpu.py``,
    ``test_regional_gates_real_domain_one_step[storm48calm-real]``).  A value inside the range is returned word for
    word and passes its gradient on; a value moved onto an edge has none.
    """
    out = _orig_bound(play, temperature, tables)
    e = _eng()
    if e is None:
        return out
    for label, src, dst in (("play", play, out[0]), ("temperature", temperature, out[1])):
        if not (isinstance(src, cp.ndarray) and isinstance(dst, cp.ndarray)) or dst is src:
            continue
        inside = dst == src
        e.pin(src)
        e.pin(dst)
        e.mark_written(dst)

        def _bwd_bound(src=src, dst=dst, inside=inside):
            cot = e.take_and_zero_grad(dst)
            if cot is not None:
                e.add_grad(src, cp.where(inside, cot, cot.dtype.type(0)))
        e.record_custom_op(f"seam::rrtmgp_bound_{label}", _bwd_bound)
    return out


@_seam('rrtmgp._interface_temperatures')
def _hook_interp_tlev(_orig_interp_tlev, play, plev, tlay):
    out = _orig_interp_tlev(play, plev, tlay)
    e = _eng()
    if e is not None and isinstance(out, cp.ndarray):
        pl = play.astype(W.dtype)
        pe = plev.astype(W.dtype)
        tl = tlay.astype(W.dtype)
        e.pin(play); e.pin(plev); e.pin(tlay); e.pin(out)
        def _bwd_tlev():
            cot = e.take_and_zero_grad(out)
            if cot is None:
                return
            g_pl = cp.zeros_like(pl)
            g_pe = cp.zeros_like(pe)
            g_tl = cp.zeros_like(tl)
            c0 = cot[:, 0]
            d0 = pl[:, 1] - pl[:, 0]
            num0 = pe[:, 0] - pl[:, 0]
            w0 = num0 / d0
            dt0 = tl[:, 1] - tl[:, 0]
            g_tl[:, 0] += c0 * (1.0 - w0)
            g_tl[:, 1] += c0 * w0
            g_pe[:, 0] += c0 * dt0 / d0
            g_pl[:, 0] += c0 * dt0 * (-1.0 / d0 + num0 / (d0 * d0))
            g_pl[:, 1] += c0 * dt0 * (-num0 / (d0 * d0))
            cN = cot[:, -1]
            dN = pl[:, -1] - pl[:, -2]
            numN = pe[:, -1] - pl[:, -1]
            wN = numN / dN
            dtN = tl[:, -1] - tl[:, -2]
            g_tl[:, -1] += cN * (1.0 + wN)
            g_tl[:, -2] += cN * (-wN)
            g_pe[:, -1] += cN * dtN / dN
            g_pl[:, -1] += cN * dtN * (-1.0 / dN - numN / (dN * dN))
            g_pl[:, -2] += cN * dtN * (numN / (dN * dN))
            ci = cot[:, 1:-1]
            p0, p1, pm = pl[:, :-1], pl[:, 1:], pe[:, 1:-1]
            t0, t1 = tl[:, :-1], tl[:, 1:]
            dp = p0 - p1
            denom = pm * dp
            A = p0 * t0 * (pm - p1) + p1 * t1 * (p0 - pm)
            val = A / denom
            inv_d = 1.0 / denom
            g_tl[:, :-1] += ci * p0 * (pm - p1) * inv_d
            g_tl[:, 1:]  += ci * p1 * (p0 - pm) * inv_d
            g_pl[:, :-1] += ci * (t0 * (pm - p1) + p1 * t1 - val * pm) * inv_d
            g_pl[:, 1:]  += ci * (-p0 * t0 + t1 * (p0 - pm) + val * pm) * inv_d
            g_pe[:, 1:-1] += ci * (p0 * t0 - p1 * t1 - val * dp) * inv_d
            e.add_grad(play, g_pl)
            e.add_grad(plev, g_pe)
            e.add_grad(tlay, g_tl)
        e.record_custom_op("seam::rrtmgp_interface_temperatures", _bwd_tlev)
    return out


@_seam('rrtmgp.cal_cldfra1')
def _hook_cldfra1(_orig_cldfra1, qv, qc, qi, qs, tlay, play, *args, **kwargs):
    out = _orig_cldfra1(qv, qc, qi, qs, tlay, play, *args, **kwargs)
    e = _eng()
    if e is not None:
        res_arr = out[0] if isinstance(out, tuple) else out
        if isinstance(res_arr, cp.ndarray):
            inputs = tuple(a.astype(W.dtype) if a is not None else cp.zeros(qv.shape, dtype=W.dtype)
                           for a in (qv, qc, qi, qs, tlay, play))
            f_qi = kwargs.get("f_qi", True)
            f_qs = kwargs.get("f_qs", True)
            for a in (qv, qc, qi, qs, tlay, play, res_arr):
                if isinstance(a, cp.ndarray):
                    e.pin(a)
            def _bwd_cldfra1():
                cot = e.take_and_zero_grad(res_arr)
                if cot is None or _cloud_fraction_held():
                    return          # held (an option, off by default): cloud fraction gets no derivative
                # Double in the single-precision derivative too.  The fraction goes with the saturation deficit to
                # the power 0.49, and single precision loses that difference in air that is all but saturated: three
                # such cells of a 192 x 192 x 50 domain, 30 per cent off, held the whole snow gradient 19 per cent from
                # the double one.
                qv64, qc64, qi64, qs64, tl64, pl64, cot = (a.astype(cp.float64, copy=False) for a in (*inputs, cot))
                qcldmin = 1.0e-12
                tc = tl64 - 273.15
                dw = tl64 - 35.86
                di = tl64 - 7.66
                esw = 610.78 * cp.exp(17.2693882 * tc / dw)
                esi = 610.78 * cp.exp(21.8745584 * tc / di)
                desw_dt = esw * 17.2693882 * (273.15 - 35.86) / (dw * dw)
                desi_dt = esi * 21.8745584 * (273.15 - 7.66) / (di * di)
                ep2 = 287.0 / 461.6
                qvsw = ep2 * esw / (pl64 - esw)
                qvsi = ep2 * esi / (pl64 - esi)
                qcld = (qi64 + qc64 + qs64) if (f_qi and f_qs) else ((qi64 + qc64) if f_qi else qc64)
                safe_q = cp.maximum(qcld, qcldmin)
                weight = cp.where(qcld < qcldmin, 0.0, ((qi64 + qs64) if (f_qi and f_qs) else (qi64 if f_qi else 0.0)) / safe_q)
                qvs_w = (1.0 - weight) * qvsw + weight * qvsi
                rhum = qv64 / qvs_w
                subsat = cp.maximum(1.0e-10, qvs_w - qv64)
                arg_raw = -100.0 * qcld / (subsat ** 0.49)
                arg = cp.maximum(-6.9, arg_raw)
                rh_safe = cp.maximum(1.0e-10, rhum)
                fac1 = rh_safe ** 0.25
                fac2 = 1.0 - cp.exp(arg)
                frac = fac1 * fac2
                active = (qcld >= qcldmin) & (rhum < 1.0) & (frac >= 0.01)
                c_act = cp.where(active, cot, 0.0)
                g_rh = cp.where(rhum > 1.0e-10, c_act * fac2 * 0.25 * fac1 / rh_safe, 0.0)
                g_arg = cp.where(arg_raw > -6.9, c_act * fac1 * (-cp.exp(arg)), 0.0)
                g_qcld = g_arg * (-100.0 / (subsat ** 0.49))
                g_subsat = cp.where((qvs_w - qv64) > 1.0e-10, g_arg * (49.0 * qcld / (subsat ** 1.49)), 0.0)
                g_qv = g_rh / qvs_w - g_subsat
                g_qvs_w = -g_rh * rhum / qvs_w + g_subsat
                g_w = g_qvs_w * (qvsi - qvsw)
                g_qvsw = g_qvs_w * (1.0 - weight)
                g_qvsi = g_qvs_w * weight
                inv_pw = 1.0 / (pl64 - esw)
                inv_pi = 1.0 / (pl64 - esi)
                g_esw = g_qvsw * ep2 * pl64 * inv_pw * inv_pw
                g_esi = g_qvsi * ep2 * pl64 * inv_pi * inv_pi
                g_pl = -g_qvsw * qvsw * inv_pw - g_qvsi * qvsi * inv_pi
                g_tl = g_esw * desw_dt + g_esi * desi_dt
                g_qc = g_qcld - g_w * weight / safe_q
                g_qi = g_qcld + g_w * (1.0 - weight) / safe_q
                g_qs = g_qi
                e.add_grad(qv, g_qv)
                e.add_grad(qc, g_qc)
                if qi is not None and f_qi: e.add_grad(qi, g_qi)
                if qs is not None and f_qs: e.add_grad(qs, g_qs)
                e.add_grad(tlay, g_tl)
                e.add_grad(play, g_pl)
            e.record_custom_op("seam::rrtmgp_cal_cldfra1", _bwd_cldfra1)
    return out


@_seam('rrtmgp.hydrometeor_paths')
def _hook_hydro_paths(_orig_hydro_paths, plev, qc, qr=None, qi=None, qs=None, **kwargs):
    out = _orig_hydro_paths(plev, qc, qr=qr, qi=qi, qs=qs, **kwargs)
    e = _eng()
    if e is not None:
        cldfra = kwargs.get("cldfra", None)
        effc = kwargs.get("effc", None)
        effi = kwargs.get("effi", None)
        effs = kwargs.get("effs", None)
        pe64 = plev.astype(W.dtype)
        qc64 = qc.astype(W.dtype)
        qi64 = qi.astype(W.dtype) if qi is not None else cp.zeros_like(qc64)
        qs64 = qs.astype(W.dtype) if qs is not None else cp.zeros_like(qc64)
        cf64 = cldfra.astype(W.dtype) if cldfra is not None else None
        for a in (plev, qc, out.clwp, out.ciwp, out.reliq, out.dgice, qi, qs, cldfra, effc, effi, effs):
            if isinstance(a, cp.ndarray):
                e.pin(a)
        scale = 1000.0 / 9.80665
        def _bwd_paths():
            c_clwp = e.take_and_zero_grad(out.clwp)
            c_ciwp = e.take_and_zero_grad(out.ciwp)
            c_reliq = e.take_and_zero_grad(out.reliq)
            c_deice = e.take_and_zero_grad(out.dgice)
            dp_raw = pe64[:, 1:] - pe64[:, :-1]
            sgn = cp.where(dp_raw >= 0.0, 1.0, -1.0)
            mass_path = cp.abs(dp_raw) * scale
            if cf64 is not None:
                incloud = cp.maximum(0.01, cf64)
                inv_ic = 1.0 / incloud
                active_cf = cf64 > 0.01
            else:
                inv_ic = 1.0
                active_cf = None
            g_mp = cp.zeros_like(qc64)
            g_cf = cp.zeros_like(qc64) if cf64 is not None else None
            if c_clwp is not None:
                e.add_grad(qc, c_clwp * mass_path * inv_ic)
                g_mp += c_clwp * qc64 * inv_ic
                if g_cf is not None:
                    g_cf += cp.where(active_cf, -c_clwp * qc64 * mass_path * inv_ic * inv_ic, 0.0)
            if c_ciwp is not None:
                if qi is not None:
                    e.add_grad(qi, c_ciwp * mass_path * inv_ic)
                if qs is not None:
                    e.add_grad(qs, c_ciwp * mass_path * inv_ic)
                g_mp += c_ciwp * (qi64 + qs64) * inv_ic
                if g_cf is not None:
                    g_cf += cp.where(active_cf, -c_ciwp * (qi64 + qs64) * mass_path * inv_ic * inv_ic, 0.0)
            if g_cf is not None and cldfra is not None and not _cloud_fraction_held():
                e.add_grad(cldfra, g_cf)
            g_pe = cp.zeros_like(pe64)
            g_pe[:, 1:] += g_mp * sgn * scale
            g_pe[:, :-1] -= g_mp * sgn * scale
            e.add_grad(plev, g_pe)
            if c_reliq is not None and effc is not None:
                ec64 = effc.astype(W.dtype)
                act = (qc64 > 1e-20) & (ec64 > 2.5) & (ec64 < 21.5)
                e.add_grad(effc, cp.where(act, c_reliq, 0.0))
            if c_deice is not None and effi is not None and effs is not None:
                ei64 = effi.astype(W.dtype)
                es64 = effs.astype(W.dtype)
                frozen = qi64 + qs64
                tiny = 1e-20
                reice = cp.where(frozen > tiny, (qi64 * ei64 + qs64 * es64) / cp.maximum(frozen, tiny), 25.0)
                de = 2.0 * reice
                act = (frozen > tiny) & (de > 10.0) & (de < 180.0)
                g_re = cp.where(act, 2.0 * c_deice, 0.0)
                inv_f = 1.0 / cp.maximum(frozen, tiny)
                e.add_grad(effi, g_re * qi64 * inv_f)
                e.add_grad(effs, g_re * qs64 * inv_f)
                if qi is not None:
                    e.add_grad(qi, g_re * (ei64 - reice) * inv_f)
                if qs is not None:
                    e.add_grad(qs, g_re * (es64 - reice) * inv_f)
        e.record_custom_op("seam::rrtmgp_hydrometeor_paths", _bwd_paths)
    return out


@_seam('rrtmgp._fluxes_to_radiation')
def _hook_flux_to_rad(_orig_flux_to_rad, lw_up, lw_dn, sw_up, sw_dn, plev, exner, *, ny, nx, **kwargs):
    res = _orig_flux_to_rad(lw_up, lw_dn, sw_up, sw_dn, plev, exner, ny=ny, nx=nx, **kwargs)
    e = _eng()
    if e is not None:
        lw_u64 = lw_up.astype(W.dtype)
        lw_d64 = lw_dn.astype(W.dtype)
        sw_u64 = sw_up.astype(W.dtype)
        sw_d64 = sw_dn.astype(W.dtype)
        pe64 = plev.astype(W.dtype)
        ex64 = exner.astype(W.dtype)
        for a in (lw_up, lw_dn, sw_up, sw_dn, plev, exner,
                  res.rthratenlw, res.rthratensw, res.swdown, res.glw, res.gsw):
            if isinstance(a, cp.ndarray):
                e.pin(a)
        g_over_cp = float(c.G / c.CP)
        ncol, nlay = exner.shape
        def _bwd_f2r():
            dp_raw = pe64[:, 1:] - pe64[:, :-1]
            sgn = cp.where(dp_raw >= 0.0, 1.0, -1.0)
            dp = cp.abs(dp_raw)
            g_lwu = cp.zeros_like(lw_u64)
            g_lwd = cp.zeros_like(lw_d64)
            g_swu = cp.zeros_like(sw_u64)
            g_swd = cp.zeros_like(sw_d64)
            g_dp = cp.zeros_like(dp)
            g_ex = cp.zeros_like(ex64)
            def _bwd_heat(cot_3d, fu, fd, g_fu, g_fd):
                if cot_3d is None:
                    return
                nonlocal g_dp, g_ex
                c_pk = cot_3d.transpose(1, 2, 0).reshape(ncol, nlay)
                net = fd - fu
                conv = net[:, 1:] - net[:, :-1]
                factor = g_over_cp / (dp * ex64)
                g_conv = c_pk * factor
                g_fd[:, 1:] += g_conv
                g_fd[:, :-1] -= g_conv
                g_fu[:, 1:] -= g_conv
                g_fu[:, :-1] += g_conv
                val = conv * factor
                g_dp += -c_pk * val / dp
                g_ex += -c_pk * val / ex64
            _bwd_heat(e.take_and_zero_grad(res.rthratenlw), lw_u64, lw_d64, g_lwu, g_lwd)
            _bwd_heat(e.take_and_zero_grad(res.rthratensw), sw_u64, sw_d64, g_swu, g_swd)
            c_swdn = e.take_and_zero_grad(res.swdown)
            if c_swdn is not None:
                g_swd[:, 0] += c_swdn.reshape(ncol)
            c_glw = e.take_and_zero_grad(res.glw)
            if c_glw is not None:
                g_lwd[:, 0] += c_glw.reshape(ncol)
            c_gsw = e.take_and_zero_grad(res.gsw)
            if c_gsw is not None:
                cg = c_gsw.reshape(ncol)
                g_swd[:, 0] += cg
                g_swu[:, 0] -= cg
            g_pe = cp.zeros_like(pe64)
            g_pe[:, 1:] += g_dp * sgn
            g_pe[:, :-1] -= g_dp * sgn
            e.add_grad(lw_up, g_lwu)
            e.add_grad(lw_dn, g_lwd)
            e.add_grad(sw_up, g_swu)
            e.add_grad(sw_dn, g_swd)
            e.add_grad(plev, g_pe)
            e.add_grad(exner, g_ex)
        e.record_custom_op("seam::rrtmgp_fluxes_to_radiation", _bwd_f2r)
    return res


@_seam('moist._exclude_specified_ring_advection')
def _hook_excl_ring(_orig_excl_ring, tend, spec_zone):
    res = _orig_excl_ring(tend, spec_zone)
    e = _eng()
    sz = int(spec_zone)
    if e is not None and sz > 0 and isinstance(tend, cp.ndarray):
        e.pin(tend)
        def _bwd_ring():
            gv = e.grad_view(tend)
            if gv is not None:
                gv[:, :sz, :] = 0.0
                gv[:, -sz:, :] = 0.0
                gv[:, sz:-sz, :sz] = 0.0
                gv[:, sz:-sz, -sz:] = 0.0
        e.record_custom_op("seam::moist_exclude_spec_ring", _bwd_ring)
    return res


def _link_moist_mu_once(e, arr, src_mup, tag):
    if not isinstance(arr, cp.ndarray) or not isinstance(src_mup, cp.ndarray):
        return
    r = arr
    while isinstance(r.base, cp.ndarray):
        r = r.base
    rptr = int(r.data.ptr)
    linked = getattr(e, "_ad_moist_mu_linked", None)
    if linked is not None and rptr not in linked:
        linked.add(rptr)
        e.record_copy(src_mup, r.reshape(src_mup.shape), tag)


@_seam('moist.launch_flux_div_scalar')
def _hook_fds_moist(_orig_fds_moist, q, ru, rv, ww, tend, *args, **kwargs):
    e = _eng()
    if e is not None and isinstance(tend, cp.ndarray):
        e.record_zero(tend, "seam::moist_zero_tend")
    return _orig_fds_moist(q, ru, rv, ww, tend, *args, **kwargs)


@_seam('moist.launch_pd_fluxes')
def _hook_pd_flux(_orig_pd_flux, q, q0, ru, rv, rw, mut, *args, **kwargs):
    e = _eng()
    cur_state = getattr(e, "_ad_moist_state", None) if e is not None else None
    if e is not None and cur_state is not None:
        nz, ny, nx = cur_state.p.shape
        tend = cur_state.scratch((nz, ny, nx), "moist_rq_t")
        e.record_zero(tend, "seam::moist_zero_tend_pd")
        _link_moist_mu_once(e, mut, cur_state.mup, "seam::moist_mu_from_mup")
    return _orig_pd_flux(q, q0, ru, rv, rw, mut, *args, **kwargs)


@_seam('moist.launch_pd_renorm_apply')
def _hook_pd_renorm(_orig_pd_renorm, q0, mu_old, *args, **kwargs):
    e = _eng()
    cur_state = getattr(e, "_ad_moist_state", None) if e is not None else None
    if e is not None and cur_state is not None:
        _link_moist_mu_once(e, mu_old, cur_state.mup0, "seam::moist_mu0_from_mup0")
    return _orig_pd_renorm(q0, mu_old, *args, **kwargs)


@_seam('moist.advance_scalars_stage')
def _hook_adv_scalars(_orig_adv_scalars, state, cfg, *args, **kwargs):
    e = _eng()
    if e is not None:
        e._ad_moist_state = state
        e._ad_moist_cfg = cfg
        e._ad_chm0_linked_ptrs = set()
        e._ad_moist_mu_linked = set()
    return _orig_adv_scalars(state, cfg, *args, **kwargs)


@_seam('moist._pd_fold_sources')
def _hook_pd_fold_sources(_orig_pd_fold_sources, state, cfg, name, q0, chm0, dt_eff, *args, **kwargs):
    e = _eng()
    if e is not None and isinstance(chm0, cp.ndarray):
        cptr = int(chm0.data.ptr)
        linked = getattr(e, "_ad_chm0_linked_ptrs", None)
        if linked is not None and cptr not in linked:
            linked.add(cptr)
            c1h64 = state.c1h.astype(W.dtype).reshape(-1, 1, 1)
            mup0_ref = state.mup0
            e.pin(chm0); e.pin(mup0_ref)
            def _bwd_chm0():
                cot = e.take_and_zero_grad(chm0)
                if cot is not None:
                    e.add_grad(mup0_ref, det_sum_axis(cot * c1h64, axis=0))
            e.record_custom_op("seam::moist_chm0_from_mup0", _bwd_chm0)
    return _orig_pd_fold_sources(state, cfg, name, q0, chm0, dt_eff, *args, **kwargs)


@_seam('moist._update_scalar_in_place')
def _hook_upd_scalar(_orig_upd_scalar, q, q0, tend, c1h, c2h, mu0, mu, dt_eff, *args, **kwargs):
    e = _eng()
    if e is not None:
        st = getattr(e, "_ad_moist_state", None)
        cfg_m = getattr(e, "_ad_moist_cfg", None)
        if st is not None:
            _link_moist_mu_once(e, mu0, st.mup0, "seam::moist_mu0_from_mup0")
            _link_moist_mu_once(e, mu, st.mup, "seam::moist_mu_from_mup")
        # On non-PD stages (clamp=False), qv adds lbc_qv_held into tend with spec-zone replace right before _update_scalar_in_place!
        if (st is not None and cfg_m is not None and cfg_m.specified
                and not kwargs.get("clamp", False) and q is st.qv):
            nz, ny, nx = st.p.shape
            held = st.scratch((nz, ny, nx), "lbc_qv_held")
            sz = int(cfg_m.spec_zone)
            e.pin(tend); e.pin(held)
            def _bwd_qv_held():
                gt = e.grad_view(tend)
                if gt is None:
                    return
                e.add_grad(held, gt)
                if sz > 0:
                    gt[:, :sz, :] = 0.0
                    gt[:, -sz:, :] = 0.0
                    gt[:, sz:-sz, :sz] = 0.0
                    gt[:, sz:-sz, -sz:] = 0.0
            e.mark_written(tend)
            e.record_custom_op("seam::moist_qv_add_held_lbc", _bwd_qv_held)
    return _orig_upd_scalar(q, q0, tend, c1h, c2h, mu0, mu, dt_eff, *args, **kwargs)


@_seam('lateral_outflow.hold_frame')
def _hook_hold_frame(_orig_hold_frame, value, tendency, t, out, out_t):
    e = _eng()
    if e is not None:                        # the frame is a constant: the old words' cotangents end here
        e.record_zero(out, "seam::lbc_outflow_frame")
        e.record_zero(out_t, "seam::lbc_outflow_frame")
    return _orig_hold_frame(value, tendency, t, out, out_t)


@_seam('lateral_bc.apply_state_scalar_lateral_boundary')
def _hook_app_scal_lbc(_orig_app_scal_lbc, state, cfg, name, target, *args, **kwargs):
    e = _eng()
    if e is not None and kwargs.get("apply_relax", False) and isinstance(target, cp.ndarray):
        e.record_zero(target, f"seam::lbc_zero_held_{name}")
    return _orig_app_scal_lbc(state, cfg, name, target, *args, **kwargs)


@_seam('lateral_bc.apply_specified_relaxation')
def _hook_spec_relax(_orig_spec_relax, field, tendency, *a, **kw):
    e = _eng()
    if e is not None and kw.get("clear_specified", False) and isinstance(tendency, cp.ndarray):
        fname = kw.get("field_name", "fld")
        e.record_zero(tendency, f"seam::lbc_zero_relax_{fname}")
    return _orig_spec_relax(field, tendency, *a, **kw)


@_seam('lateral_bc.carry_relaxed_mass_heat')
def _hook_relaxed_mass_heat(_orig_carry, rth_top, rmu, thb_top, thp_top, rdnw_top, msft, spec_zone):
    e = _eng()
    if e is not None:
        ny, nx = rth_top.shape[-2:]
        gain = cp.zeros((ny, nx), dtype=W.dtype)
        inner = (slice(spec_zone, ny - spec_zone), slice(spec_zone, nx - spec_zone))
        gain[inner] = (-rdnw_top.astype(W.dtype) / msft.astype(W.dtype)
                       * cp.ones((ny, nx), dtype=W.dtype))[inner]
        by_mass = gain * (thb_top.astype(W.dtype) + thp_top.astype(W.dtype))
        by_theta = gain * rmu.astype(W.dtype)
        for array in (rth_top, rmu, thp_top):
            e.pin(array)

        def _bwd_relaxed_mass_heat():
            if not e.has_dirty_grad(rth_top):
                return
            g = e.grad_view(rth_top)
            if g is None:
                return
            e.add_grad(rmu, by_mass * g)
            e.add_grad(thp_top, by_theta * g)

        _orig_carry(rth_top, rmu, thb_top, thp_top, rdnw_top, msft, spec_zone)
        e.mark_written(rth_top)
        e.record_custom_op("seam::relaxed_mass_heat", _bwd_relaxed_mass_heat)
        return
    _orig_carry(rth_top, rmu, thb_top, thp_top, rdnw_top, msft, spec_zone)


@_seam('lateral_bc._apply_legacy_held_interior')
def _hook_lbc_int(_orig_lbc_int, tendency, held, msft, active_width, *a, **kw):
    res = _orig_lbc_int(tendency, held, msft, active_width, *a, **kw)
    e = _eng()
    divide_msf = bool(kw.get("divide_msf", a[0] if len(a) > 0 else False))
    add_held = bool(kw.get("add_held", a[1] if len(a) > 1 else False))
    if e is not None and (divide_msf or add_held):
        aw = int(active_width)
        ny, nx = tendency.shape[-2:]
        e.pin(tendency)
        if add_held and held is not None:
            e.pin(held)
        inv_msf_int = None
        if divide_msf and msft is not None:
            cache = getattr(e, "_inv_msf_cache", None)
            if cache is None:
                cache = {}
                e._inv_msf_cache = cache
            # by buffer id and its write count: an address the recorder lets go of can be reused
            mref = e.ref(msft)
            ckey = (mref.key(), e._write_ver.get(mref.bid, 0), aw, ny, nx)
            inv_msf_int = cache.get(ckey)
            if inv_msf_int is None:
                inv_msf_int = cp.ascontiguousarray(1.0 / msft[aw:ny - aw, aw:nx - aw].astype(W.dtype))[None]
                cache[ckey] = inv_msf_int
        def _bwd_lbc_int():
            if not e.has_dirty_grad(tendency):
                return
            gt = e.grad_view(tendency)
            if gt is None:
                return
            sl = (slice(None), slice(aw, ny - aw), slice(aw, nx - aw))
            if add_held and held is not None:
                e.add_grad(held[sl], gt[sl])
            if divide_msf and inv_msf_int is not None:
                gt[sl] *= inv_msf_int
        e.mark_written(tendency)
        e.record_custom_op("seam::lbc_interior_tend", _bwd_lbc_int)
    return res


@_seam('dycore.step')
def _hook_dycore_step(_orig_dycore_step, state, cfg, *args, **kwargs):
    e = _eng()
    if e is not None:
        e._ad_emdiv_stage_idx = 0
    return _orig_dycore_step(state, cfg, *args, **kwargs)


@_seam('dycore._prepare_emdiv_filter_launch')
def _hook_prep_emdiv(_orig_prep_emdiv, state, cfg, mudf, *args, **kwargs):
    res = _orig_prep_emdiv(state, cfg, mudf, *args, **kwargs)
    e = _eng()
    if e is not None and isinstance(mudf, cp.ndarray):
        sidx = getattr(e, "_ad_emdiv_stage_idx", 0)
        if sidx == 0:
            e.record_zero(mudf, "seam::zero_emdiv_mudf_stage0")
        e._ad_emdiv_stage_idx = sidx + 1
    return res


@_seam('dycore._zero_open_strips')
def _hook_zero_open(_orig_zero_open, buf, cfg, width, stag_high_extra=0):
    res = _orig_zero_open(buf, cfg, width, stag_high_extra=stag_high_extra)
    e = _eng()
    if e is not None and isinstance(buf, cp.ndarray) and buf.dtype in (cp.float32, cp.float64):
        bx = bool(gdycore._boundary_x(cfg))
        by = bool(gdycore._boundary_y(cfg))
        if bx or by:
            w = int(width)
            x_hi = w + (int(stag_high_extra) if buf.shape[-1] == cfg.nx + 1 else 0)
            y_hi = w + (int(stag_high_extra) if buf.shape[-2] == cfg.ny + 1 else 0)
            e.pin(buf)
            def _bwd_zero_open():
                if not e.has_dirty_grad(buf):
                    return
                gv = e.grad_view(buf)
                if gv is None:
                    return
                if bx:
                    gv[..., :w] = 0.0
                    gv[..., -x_hi:] = 0.0
                if by:
                    gv[..., :w, :] = 0.0
                    gv[..., -y_hi:, :] = 0.0
            e.mark_written(buf)
            e.record_custom_op("seam::zero_open_strips", _bwd_zero_open)
    return res


@_seam('dycore._couple_dry_mixing_map_factor')
def _hook_couple_dry_msf(_orig_couple_dry_msf, state, specs):
    res = _orig_couple_dry_msf(state, specs)
    e = _eng()
    if e is not None and state.has_msf:
        msf_map = {"x": state.msfu, "y": state.msfv, "z": state.msft, "": state.msft}
        entries = []
        for f0, tend, _xk, _c1, _c2, slot, stag in specs:
            if tend is not None:
                buf = state.scratch(f0.shape, slot)
                e.pin(buf)
                if gdycore.BIGSTEP_ENABLED and stag == "y":
                    fac = state.msfv_inv.astype(W.dtype)[None]
                else:
                    fac = (1.0 / msf_map[stag].astype(W.dtype))[None]
                entries.append((buf, fac))
        if entries:
            def _bwd_dry_msf():
                for buf, fac in entries:
                    gv = e.grad_view(buf)
                    if gv is not None:
                        gv *= fac
            for buf, _fac in entries:
                e.mark_written(buf)
            e.record_custom_op("seam::couple_dry_mixing_msf", _bwd_dry_msf)
    return res


@_seam('dycore.prepare_fixed_tendencies')
def _hook_prep_fixed(_orig_prep_fixed, state, cfg, *args, **kwargs):
    e = _eng()
    if e is not None:
        e._ad_fixed_state = state
        e._ad_mut_linked_ptrs = set()
        # Zero ALL carrying slots (dry + ALL moist/scalar species!)
        specs = gdycore._smag2d_specs(state, None, None, time_t=True)
        for f0, _tend, _xk, _c1, _c2, slot, _stag in specs:
            e.record_zero(state.scratch(f0.shape, slot), f"seam::zero_{slot}")
        if getattr(cfg, "km_opt", 0) in (2, 5):
            e.record_zero(state.scratch(state.p.shape, "smag_rtke"), "seam::zero_smag_rtke")
    return _orig_prep_fixed(state, cfg, *args, **kwargs)


@_seam('dycore.launch_wrf_smag2d_hd')
def _hook_smag_hd(_orig_smag_hd, state, cfg, f, xk, tend, *args, **kwargs):
    e = _eng()
    if e is not None:
        stag = kwargs.get("stagger", "")
        nz, ny, nx = state.p.shape
        if stag == "z":
            # Right before w (stagger="z"), u/v finished into diff6_x/diff6_y (plus _zero_open_strips)
            # and were copied into smag_ru/smag_rv!
            dx_buf = state.scratch((nz, ny, nx + 1), "diff6_x")
            dy_buf = state.scratch((nz, ny + 1, nx), "diff6_y")
            sru = state.scratch((nz, ny, nx + 1), "smag_ru")
            srv = state.scratch((nz, ny + 1, nx), "smag_rv")
            e.record_copy(dx_buf, sru, "seam::smag_copy_diff6x_to_ru")
            e.record_copy(dy_buf, srv, "seam::smag_copy_diff6y_to_rv")
        if isinstance(tend, cp.ndarray):
            e.record_zero(tend, f"seam::smag_zero_tend_{stag or 's'}")
    return _orig_smag_hd(state, cfg, f, xk, tend, *args, **kwargs)


@_seam('dycore.add_diff6_row')
def _hook_add_diff6(_orig_add_diff6, cfg, slot, f0, target, mut, *args, **kwargs):
    e = _eng()
    if e is not None and isinstance(mut, cp.ndarray):
        mptr = int(mut.data.ptr)
        linked = getattr(e, "_ad_mut_linked_ptrs", None)
        st = getattr(e, "_ad_fixed_state", None)
        if linked is not None and mptr not in linked and st is not None:
            linked.add(mptr)
            e.record_copy(st.mup0, mut, "seam::diff6_mut_from_mup0")
        if (slot == "smag_rth" and st is not None and isinstance(f0, cp.ndarray)
                and int(f0.data.ptr) != int(st.thp0.data.ptr)):
            # theta - 300 K over terrain: thp0 plus a base that does not vary with it.
            e.record_copy(st.thp0, f0, "seam::diff6_theta_from_thp0")
    return _orig_add_diff6(cfg, slot, f0, target, mut, *args, **kwargs)


@_seam('rrtmgp.cloudy_background_radii')
def _hook_bg_radii(_orig_bg_radii, effc, effi, cldfra, tlay, xland, *args, **kwargs):
    ec_out, ei_out = _orig_bg_radii(effc, effi, cldfra, tlay, xland, *args, **kwargs)
    e = _eng()
    if e is not None:
        from woof.core import rrtmgp as rad

        # Save the predicates. A prescribed radius may equal the input by
        # coincidence, and the input buffers can be reused before reverse.
        cloudy = cp.asarray(cldfra, dtype=rad.DTYPE) > 0
        land = cp.asarray(xland, dtype=rad.DTYPE).reshape(-1, 1)
        liquid = effc.astype(rad.DTYPE, copy=False) <= rad._CLOUDY_BACKGROUND_LIQUID_MAX_UM
        if kwargs.get("supplied_liquid") is not None:
            liquid |= cp.asarray(kwargs["supplied_liquid"])
        liquid &= cloudy & ((land > 1.5) | (land < 1.5))
        redo = None
        if kwargs["scheme"] != "p3":
            redo = effi.astype(rad.DTYPE, copy=False) <= rad._CLOUDY_BACKGROUND_ICE_MAX_UM
            if kwargs.get("supplied_ice") is not None:
                redo |= cp.asarray(kwargs["supplied_ice"])
            redo &= cloudy
            t = cp.asarray(tlay, dtype=rad.DTYPE)
            idx = cp.clip(cp.trunc(t - rad.DTYPE(179)).astype(cp.int32), 1, 75)
            active = redo & (ei_out > 5)
            e.pin(tlay)
        for a in (effc, effi, ec_out, ei_out):
            e.pin(a)

        def _bwd_bg():
            c_ec = e.take_and_zero_grad(ec_out)
            if c_ec is not None:
                e.add_grad(effc, cp.where(liquid, 0.0, c_ec))
            c_ei = e.take_and_zero_grad(ei_out)
            if c_ei is not None:
                if redo is None:
                    e.add_grad(effi, c_ei)
                else:
                    e.add_grad(effi, cp.where(redo, 0.0, c_ei))
                    table = rad._cloud_ice_radius_table().astype(W.dtype)
                    slope = table[idx] - table[idx - 1]
                    e.add_grad(tlay, cp.where(active, c_ei * slope, 0.0))

        e.record_custom_op("seam::rrtmgp_cloudy_bg_radii", _bwd_bg)
    return ec_out, ei_out



# -----------------------------------------------------------------------------------------------------------
# The large-eddy configuration (family ``les``; experimental, opt-in): the 1.5-order TKE carrier's update and
# bound, its self-diffusion sums, and Kessler's preparation and finish.  Written from moist.advance_tke_stage,
# moist.bound_tke, dycore.py's TKE self-diffusion (``rtke += 2.0 * tmp`` before each tke_budget.term call) and
# microphysics._apply_kessler / moist_physics_finish.
# -----------------------------------------------------------------------------------------------------------
@_seam('moist.advance_tke_stage')
def _hook_adv_tke(_orig_adv_tke, state, cfg, ru, rv, ww, dt_eff, final=False, fixed_tendency=None,
                  implicit=None):
    e = _eng()
    if e is None:
        return _orig_adv_tke(state, cfg, ru, rv, ww, dt_eff, final, fixed_tendency=fixed_tendency,
                             implicit=implicit)
    e._ad_moist_state = state
    e._ad_moist_cfg = cfg
    e._ad_chm0_linked_ptrs = set()
    e._ad_moist_mu_linked = set()
    nz, ny, nx = state.p.shape
    q, q0 = state.tke, state.tke0
    tend = state.scratch((nz, ny, nx), "moist_rq_t")
    for a in (q, q0, state.mup0, state.mup, tend):
        e.pin(a)
    if fixed_tendency is not None:
        e.pin(fixed_tendency)
    # read by the bound_tke seam, which records the update q = (chm0 * q0_eff + dt * tend) / chm first
    e._les_tke_update = {
        "state": state, "q": q, "q0": q0, "tend": tend, "ft": fixed_tendency, "dt": float(dt_eff),
        "pd": bool(final and not (cfg.open_x or cfg.open_y)),
        "q0_snap": q0.copy(), "mup0_snap": state.mup0.copy(), "mup_snap": state.mup.copy(),
        "ft_snap": fixed_tendency.copy() if fixed_tendency is not None else None,
    }
    try:
        return _orig_adv_tke(state, cfg, ru, rv, ww, dt_eff, final, fixed_tendency=fixed_tendency,
                             implicit=implicit)
    finally:
        e._les_tke_update = None


def _record_tke_update(e, ctx) -> None:
    st, q, q0, tend, ft = ctx["state"], ctx["q"], ctx["q0"], ctx["tend"], ctx["ft"]
    dt = ctx["dt"]
    c1h = st.c1h.astype(W.dtype)[:, None, None]
    c2h = st.c2h.astype(W.dtype)[:, None, None]
    mub = st.mub2d.astype(W.dtype)
    chm0 = c1h * (mub + ctx["mup0_snap"].astype(W.dtype))[None] + c2h
    chm = c1h * (mub + ctx["mup_snap"].astype(W.dtype))[None] + c2h
    inv_chm = 1.0 / chm
    q0s = ctx["q0_snap"].astype(W.dtype)
    # tend holds the advective tendency (plus fixed_tendency on a non-PD stage, added outside any kernel);
    # in both forms chm * q = chm0 * q0 + dt * (advective tendency + fixed_tendency)
    if ctx["pd"] and ctx["ft_snap"] is not None:
        num = chm0 * q0s + dt * (ctx["ft_snap"].astype(W.dtype) + tend.astype(W.dtype))
    else:
        num = chm0 * q0s + dt * tend.astype(W.dtype)
    q_pre = num * inv_chm
    mup0_ref, mup_ref = st.mup0, st.mup

    def _bwd_tke_update():
        cot = e.take_and_zero_grad(q)
        if cot is None:
            return
        g_num = cot * inv_chm
        e.add_grad(q0, g_num * chm0)
        e.add_grad(tend, g_num * dt)
        if ft is not None:
            e.add_grad(ft, g_num * dt)
        e.add_grad(mup0_ref, det_sum_axis(g_num * q0s * c1h, axis=0))
        e.add_grad(mup_ref, det_sum_axis(-g_num * q_pre * c1h, axis=0))
    e.record_custom_op("seam::les_tke_update", _bwd_tke_update)


@_seam('moist.bound_tke')
def _hook_bound_tke(_orig_bound_tke, tke, upper_bound):
    e = _eng()
    if e is None:
        return _orig_bound_tke(tke, upper_bound)
    ctx = getattr(e, "_les_tke_update", None)
    if ctx is not None and ctx["q"] is tke:
        e._les_tke_update = None
        _record_tke_update(e, ctx)
    e.pin(tke)
    pre = tke.copy()
    _orig_bound_tke(tke, upper_bound)
    inside = ((pre > 0.0) & (pre < float(upper_bound))).astype(W.dtype)

    def _bwd_bound_tke():
        cot = e.take_and_zero_grad(tke)
        if cot is not None:
            e.add_grad(tke, cot * inside)
    e.record_custom_op("seam::les_bound_tke", _bwd_bound_tke)


@_seam('tke_budget.term')
def _hook_tke_term(_orig_tke_term, state, cfg, name):
    # dycore.py calls tke_budget.term right after each ``rtke += 2.0 * tmp`` of the TKE self-diffusion
    # (horizontal, then vertical); the vertical pass zeroes ``tmp`` before wrf_smag_vd_s writes it.
    e = _eng()
    if e is not None and name in ("diffusion_h", "diffusion_v"):
        rtke = state._scratch.get("smag_rtke")
        tmp = state._scratch.get("smag_tke_tmp")
        if rtke is not None and tmp is not None:
            e.pin(rtke)
            e.pin(tmp)

            def _bwd_add2(_rtke=rtke, _tmp=tmp):
                cot = e.grad_view(_rtke)
                if cot is not None:
                    e.add_grad(_tmp, 2.0 * cot)
            e.record_custom_op(f"seam::les_tke_{name}_add2", _bwd_add2)
            if name == "diffusion_h":
                def _bwd_zero_tmp(_tmp=tmp):
                    e.take_and_zero_grad(_tmp)
                e.record_custom_op("seam::les_tke_tmp_zero", _bwd_zero_tmp)
    return _orig_tke_term(state, cfg, name)


@_seam('microphysics.launch_kessler')
def _hook_launch_kessler(_orig_launch_kessler, th, qv, qc, qr, rho, pii, zh, dz8w, rainnc, rainncv, dt):
    e = _eng()
    st = getattr(e, "_les_kessler_state", None) if e is not None else None
    from woof.core.microphysics import kessler_closed_fall
    closed_fall = kessler_closed_fall()
    if e is not None and st is not None:
        for a in (th, rho, pii, zh, dz8w, rainnc, rainncv, st.thp, st.alt, st.p, st.php):
            e.pin(a)
        rcp = float(c.RD / c.CP)
        inv_g = 1.0 / float(c.G)
        alt_snap = st.alt.astype(W.dtype)
        p_snap = st.p.astype(W.dtype)
        pii_snap = pii.astype(W.dtype)

        def _bwd_kessler_prep():
            cth = e.take_and_zero_grad(th)                # th = thb + thp
            if cth is not None:
                e.add_grad(st.thp, cth)
            crho = e.take_and_zero_grad(rho)              # rho = 1 / alt
            if crho is not None:
                e.add_grad(st.alt, -crho / (alt_snap ** 2))
            cpii = e.take_and_zero_grad(pii)              # pii = (p / p0) ** (Rd / cp)
            if cpii is not None:
                e.add_grad(st.p, cpii * (rcp * pii_snap / p_snap))
            czh = e.take_and_zero_grad(zh)                # zh, dz8w from z8w = (phb + php) / g
            cdz = e.take_and_zero_grad(dz8w)
            if czh is not None or cdz is not None:
                gphp = cp.zeros(st.php.shape, dtype=W.dtype)
                if czh is not None and closed_fall:       # zh is each layer's lower face
                    gphp[:-1] += inv_g * czh
                elif czh is not None:
                    gphp[:-1] += 0.5 * inv_g * czh
                    gphp[1:] += 0.5 * inv_g * czh
                if cdz is not None:
                    gphp[1:] += inv_g * cdz
                    gphp[:-1] -= inv_g * cdz
                e.add_grad(st.php, gphp)
            e.take_and_zero_grad(rainnc)
            e.take_and_zero_grad(rainncv)
        e.record_custom_op("seam::les_kessler_prep", _bwd_kessler_prep)
    out = _orig_launch_kessler(th, qv, qc, qr, rho, pii, zh, dz8w, rainnc, rainncv, dt)
    if e is not None and st is not None and closed_fall:
        def _bwd_kessler_rainncv():                       # rainncv = rainnc after - before, set after the kernel
            cot = e.take_and_zero_grad(rainncv)
            if cot is not None:
                e.add_grad(rainnc, cot)                   # the "before" half ends in _bwd_kessler_prep's zero
        e.record_custom_op("seam::les_kessler_rainncv", _bwd_kessler_rainncv)
    return out


@_seam('microphysics._apply_kessler')
def _hook_apply_kessler(_orig_apply_kessler, state, cfg, dt, *, refl_10cm_due=False):
    e = _eng()
    if e is None:
        return _orig_apply_kessler(state, cfg, dt, refl_10cm_due=refl_10cm_due)
    e._les_kessler_state = state
    thp_pre = state.thp.copy()
    nz, ny, nx = state.p.shape
    th = state.scratch((nz, ny, nx), "mp_th")
    e.pin(state.thp)
    hd = getattr(state, "h_diabatic", None)
    if hd is not None:
        e.pin(hd)
    pre_marker = cp.empty_like(state.thp)        # stands for the pre-microphysics theta perturbation
    e.pin(pre_marker)
    e.record_copy(state.thp, pre_marker, "seam::les_kessler_pre_thp")
    try:
        res = _orig_apply_kessler(state, cfg, dt, refl_10cm_due=refl_10cm_due)
    finally:
        e._les_kessler_state = None
    # moist_physics_finish: mpten = clamp(th - (thb + thp_pre), +-mp_tend_lim * dt); thp = thp_pre + mpten;
    # h_diabatic = mpten / dt
    e.pin(th)
    thb = state.thb if state.thb.ndim == 3 else state.thb[:, None, None]
    raw = th.astype(W.dtype) - (thb.astype(W.dtype) + thp_pre.astype(W.dtype))
    lim = float(cfg.mp_tend_lim) * float(dt)
    unclamped = (cp.abs(raw) < lim).astype(W.dtype)
    inv_dt = 1.0 / float(dt)

    def _bwd_kessler_finish():
        cthp = e.take_and_zero_grad(state.thp)
        chd = e.take_and_zero_grad(hd) if hd is not None else None
        g_mpten = cp.zeros(th.shape, dtype=W.dtype)
        if cthp is not None:
            e.add_grad(pre_marker, cthp)
            g_mpten += cthp
        if chd is not None:
            g_mpten += chd * inv_dt
        g_raw = g_mpten * unclamped
        e.add_grad(th, g_raw)
        e.add_grad(pre_marker, -g_raw)
    e.record_custom_op("seam::les_kessler_finish", _bwd_kessler_finish)
    return res


@_seam('dycore.close_periodic_alias')
def _hook_close_periodic_alias(_orig_close_alias, state, cfg):
    # u[..., nx] = u[..., 0] and v[:, ny, :] = v[:, 0, :] on a periodic axis (the alias face is face 0)
    e = _eng()
    if e is not None:
        bx, by = gdycore._boundary_x(cfg), gdycore._boundary_y(cfg)
        u, v = state.u, state.v
        e.pin(u)
        e.pin(v)

        def _bwd_alias():
            if not bx:
                g = e.grad_view(u)
                if g is not None:
                    g[..., 0] += g[..., -1]
                    g[..., -1] = 0.0
            if not by:
                g = e.grad_view(v)
                if g is not None:
                    g[..., 0, :] += g[..., -1, :]
                    g[..., -1, :] = 0.0
        e.record_custom_op("seam::periodic_alias", _bwd_alias)
    return _orig_close_alias(state, cfg)
