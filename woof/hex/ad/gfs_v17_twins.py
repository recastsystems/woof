# SPDX-License-Identifier: Apache-2.0
"""gfs_v17 slot twins that live in hex, for the engine's step twin (woof.ad.gfs_v17.step.TWIN_MODULES).

``satmedmfvdifq``: the slot as woof.core.gfs_v17_bind.GfsV17Bindings.satmedmfvdifq binds it (SA-TKE-EDMF, unit
``satmedmf_gfsv17_tempo``, run_device's packing) plus the interface TKE it hands SAMF, through the live tape's
generated tangent and adjoint kernels (woof.hex.ad.livetape.gfs_v17_pbl, generated from the column source
and pinned there). This module only moves the pool's CCPP-named arrays into the binding's packing and back, exactly
as the binding does (the same names, transposes and slices); the binding's source is pinned in the engine's
PINS.json, the kernels' in the live tape's MANIFEST.json. The linearisation holds the trajectory's branches (the PBL
top level, the triggers, the TKE floor), as the live tape differentiates the column code along the path it took.
"""
from __future__ import annotations

import os

from woof.ad.gfs_v17.interstitials import SlotTwin
from woof.core import gfs_v17_bind as B

TVD = "tendency_of_vertically_diffused_tracer_concentration"
VD = "vertically_diffused_tracer_concentration"
TKEI = "vertical_turbulent_kinetic_energy_at_interface"
SFC = (("psk", "surface_dimensionless_exner_function"), ("rbsoil", "bulk_richardson_number_at_lowest_model_level"),
       ("zorl", "surface_roughness_length"), ("tsea", "surface_skin_temperature"),
       ("heat", "kinematic_surface_upward_sensible_heat_flux_reduced_by_surface_roughness_and_vegetation"),
       ("evap", "surface_upward_specific_humidity_flux"), ("stress", "surface_wind_stress"),
       ("spd1", "wind_speed_at_lowest_model_layer"), ("u10m", "x_wind_at_10m"), ("v10m", "y_wind_at_10m"),
       ("fm", "Monin_Obukhov_similarity_function_for_momentum"), ("fh", "Monin_Obukhov_similarity_function_for_heat"),
       ("xmu", "zenith_angle_temporal_adjustment_factor_for_shortwave_fluxes"), ("garea", "cell_area"),
       ("zvfun", "function_of_surface_roughness_length_and_green_vegetation_fraction"),
       ("sigmaf", "bounded_vegetation_area_fraction"))
COLS = (("u", "x_wind"), ("v", "y_wind"), ("t", "air_temperature"),
        ("swh", "tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep"),
        ("hlw", "tendency_of_air_temperature_due_to_longwave_heating_on_radiation_timestep"),
        ("prsi", "air_pressure_at_interface"), ("prsl", "air_pressure"), ("prslk", "dimensionless_exner_function"),
        ("phii", "geopotential_at_interface"), ("phil", "geopotential"))
OUTS = (("du", "tendency_of_x_wind"), ("dv", "tendency_of_y_wind"), ("tdt", "tendency_of_air_temperature"),
        ("dkt", "atmosphere_heat_diffusivity"), ("dku", "atmosphere_momentum_diffusivity"))
FLUX = ("instantaneous_surface_x_momentum_flux", "instantaneous_surface_y_momentum_flux",
        "instantaneous_surface_upward_sensible_heat_flux", "instantaneous_surface_upward_latent_heat_flux")


def _sfc_order():
    from woof.core.satmedmf import GFS_V17_SURFACE_SLOTS
    names = [n for n, _ in GFS_V17_SURFACE_SLOTS]
    have = dict(SFC)
    assert names == [n for n, _ in SFC], f"run_device's surface slots moved: {names}"
    return [(n, have[n]) for n in names]


def _pack(get):
    """run_device's inputs from a getter of CCPP names (the forward pool or a derivative pool), as the binding packs."""
    import cupy as cp
    inp = {k: cp.asarray(get(std), dtype=cp.float64).T for k, std in COLS}
    inp["q"] = cp.ascontiguousarray(get(VD), dtype=cp.float64).T
    inp["sfc"] = cp.asfortranarray(cp.stack([cp.asarray(get(std), dtype=cp.float64).reshape(-1)
                                             for _, std in _sfc_order()], axis=1))
    return inp


def _fit(cur, value):
    """The part of ``value`` the pool array ``cur`` holds (gfs_v17_bind.put's rule for a longer buffer)."""
    if value.shape != cur.shape and value.ndim == cur.ndim and value.shape[1:] == cur.shape[1:] \
            and value.shape[0] > cur.shape[0]:
        return value[: cur.shape[0]]
    return value


def _use_analytical_f32() -> bool:
    return os.environ.get("WOOF_GFS_V17_ANALYTICAL_AD", "").strip().lower() in ("1", "true", "yes", "on")


class Satmedmfvdifq(SlotTwin):
    slot = "satmedmfvdifq"
    forward = ("GfsV17Bindings.satmedmfvdifq",)
    reads = tuple(std for _, std in COLS) + (VD,) + tuple(std for _, std in SFC)
    inputs = reads
    outputs = tuple(std for _, std in OUTS) + (TVD, "atmosphere_boundary_layer_thickness", TKEI) + FLUX
    switches = ("SA-TKE-EDMF along the trajectory's branches (PBL top level and kpbl, mass-flux and stratocumulus "
                "triggers and cloud levels, fpvs table bins, every max/min), the interface-TKE floor 1e-9 held")

    def __init__(self, *, stabilize_policy=None):
        from woof.ad.gfs_v17.stabilize import AdStabilizationPolicy
        self.stabilize_policy = (
            AdStabilizationPolicy.from_env() if stabilize_policy is None else stabilize_policy
        )

    def _pbl_column_weight(self, f):
        pol = getattr(self, "stabilize_policy", None)
        if pol is None or not (pol.enabled and pol.satmedmf_damping):
            return None
        from woof.ad.gfs_v17.stabilize import compute_pbl_column_weight
        return compute_pbl_column_weight(f, pol)

    @staticmethod
    def _ntke(f):
        ntke = int(B.scalar(f, "index_of_turbulent_kinetic_energy_in_tracer_concentration_array"))
        if ntke != f[VD].shape[0] - 1:
            raise NotImplementedError(f"satmedmfvdifq twin: TKE at {ntke} of {f[VD].shape[0]} is not GFS v17 TEMPO's")
        return ntke

    def forward_difference_hp(self, f, name, v, sizes=(1e-6, 1e-8), side=0):
        """Centred differences of the slot's forward along ``v`` in the input ``name`` (a CCPP standard name), from
        the column's own source evaluated in binary128 on the processor (the engine's
        woof.ad.gfs_v17.satmedmf_host_probe): {size: {output standard name: host array}}.  For a gate to consult
        where the binary64 forward keeps fewer bits of a word than a difference needs: the temperature tendency
        is (f1 - t1) * rdt plus the dissipative heating, and keeps ulp(T) / dt.  ``side`` +1 or -1: the forward or
        backward one-sided slopes instead.  The interface TKE is no output of the column and is not returned.
        Raises the probe's HostProbeUnavailable, with the reason, where it cannot be built; it never answers in
        binary64."""
        import cupy as cp
        import numpy as np
        from woof.ad.gfs_v17 import satmedmf_host_probe as SP
        if name not in self.inputs:
            raise KeyError(f"{name} is not an active input of {self.slot}")
        self._ntke(f)
        host = lambda a: cp.asnumpy(a) if isinstance(a, cp.ndarray) else np.asarray(a)  # noqa: E731
        inp = {k: host(a) for k, a in _pack(lambda s: f[s]).items()}
        v = cp.asarray(v, dtype=cp.float64).reshape(f[name].shape)
        din = {k: host(a) for k, a in _pack(lambda s: v if s == name else cp.zeros_like(f[s], dtype=cp.float64)).items()}
        probe = SP.SatmedmfHostProbe()
        dt = float(B.scalar(f, "timestep_for_physics"))
        out = {}
        for h in sizes:
            d = probe.difference(inp, dt, din, h, side=side)
            r = {std: np.ascontiguousarray(d[k].T) for k, std in OUTS}
            r[TVD] = np.ascontiguousarray(d["rtg"].transpose(2, 1, 0))
            r["atmosphere_boundary_layer_thickness"] = d["hpbl"].reshape(-1)
            for j, std in enumerate(FLUX):
                r[std] = np.ascontiguousarray(d["sflux"][:, j])
            out[h] = r
        return out

    def tl(self, f, d):
        import cupy as cp
        from woof.hex.ad.livetape import gfs_v17_pbl as P
        ntke = self._ntke(f)
        inp = _pack(lambda s: f[s])
        din = _pack(d)
        dt_s = float(B.scalar(f, "timestep_for_physics"))
        pol = getattr(self, "stabilize_policy", None)
        if _use_analytical_f32():
            _, dout, _ = P.satmedmf_tangent_f32(inp, din, dt=dt_s)
            w_pbl = self._pbl_column_weight(f)
            if w_pbl is not None:
                w2 = w_pbl[:, None]
                for k, _ in OUTS:
                    dout[k] = dout[k] * w2
                dout["rtg"] = dout["rtg"] * w_pbl[:, None, None]
                dout["hpbl"] = dout["hpbl"] * w_pbl
                dout["sflux"] = dout["sflux"] * w2
        else:
            pbl_opt = (
                "gfs_v17_tempo_held_massflux"
                if (pol is not None and pol.enabled and pol.satmedmf_held_massflux)
                else P.OPTIONS
            )
            _, dout, _ = P.satmedmf_tangent(inp, din, dt=dt_s, options=pbl_opt)
        for k, std in OUTS:
            cur = d(std)
            cur[...] = _fit(cur, dout[k].T)
        cur = d(TVD)
        cur[...] = _fit(cur, cp.ascontiguousarray(dout["rtg"].transpose(2, 1, 0)))
        d("atmosphere_boundary_layer_thickness")[...] = dout["hpbl"].reshape(-1)
        for j, std in enumerate(FLUX):
            d(std)[...] = dout["sflux"][:, j]
        tke = f[VD][ntke - 1]
        dtk = P.interface_tke_tangent(tke, d(VD)[ntke - 1])
        tk = d(TKEI)
        if tk.shape[0] != dtk.shape[0]:
            tk[: dtk.shape[0]] = dtk
        else:
            tk[...] = dtk

    def ad(self, f, a):
        import cupy as cp
        from woof.hex.ad.livetape import gfs_v17_pbl as P
        ntke = self._ntke(f)
        inp = _pack(lambda s: f[s])
        n, k, nt = inp["u"].shape[0], inp["u"].shape[1], inp["q"].shape[2]

        def take(std, full_rows):
            cur = a(std)
            g = cp.zeros((full_rows,) + cur.shape[1:], dtype=cp.float64)
            r = min(full_rows, cur.shape[0])
            g[:r] = cur[:r]
            cur[:r] = 0.0
            return g
        gy = {}
        for key, std in OUTS:
            gy[key] = take(std, k).T
        gy["rtg"] = cp.ascontiguousarray(take(TVD, nt).transpose(2, 1, 0))
        gy["hpbl"] = a("atmosphere_boundary_layer_thickness").reshape(n).copy()
        a("atmosphere_boundary_layer_thickness")[...] = 0.0
        sfl = cp.zeros((n, 4), dtype=cp.float64)
        for j, std in enumerate(FLUX):
            sfl[:, j] = a(std)
            a(std)[...] = 0.0
        gy["sflux"] = sfl
        tke = f[VD][ntke - 1]
        g_tkeh = take(TKEI, tke.shape[0])
        dt_s = float(B.scalar(f, "timestep_for_physics"))
        pol = getattr(self, "stabilize_policy", None)
        if _use_analytical_f32():
            w_pbl = self._pbl_column_weight(f)
            if w_pbl is not None:
                w2 = w_pbl[:, None]
                for key, _ in OUTS:
                    gy[key] = gy[key] * w2
                gy["rtg"] = gy["rtg"] * w_pbl[:, None, None]
                gy["hpbl"] = gy["hpbl"] * w_pbl
                gy["sflux"] = gy["sflux"] * w2
            g = P.satmedmf_adjoint_f32(inp, gy, dt=dt_s)
        else:
            pbl_opt = (
                "gfs_v17_tempo_held_massflux"
                if (pol is not None and pol.enabled and pol.satmedmf_held_massflux)
                else P.OPTIONS
            )
            g = P.satmedmf_adjoint(inp, gy, dt=dt_s, options=pbl_opt)
        for key, std in COLS:
            a(std)[...] += g[key].T
        a(VD)[...] += cp.ascontiguousarray(g["q"].T)
        for j, (_, std) in enumerate(_sfc_order()):
            a(std)[...] += g["sfc"][:, j].reshape(a(std).shape)
        a(VD)[ntke - 1] += P.interface_tke_adjoint(tke, g_tkeh)


TWINS = {"satmedmfvdifq": Satmedmfvdifq}
