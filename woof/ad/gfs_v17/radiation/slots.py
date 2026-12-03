# SPDX-License-Identifier: Apache-2.0
"""GFS v17 dcyc2t3 as a SlotTwin of the gfs_v17 step twin (GFS_radiation is :mod:`.step`).

Wraps ``woof.ad.gfs_v17.radiation.twin.GfsRadiationTwin`` (dcyc2t3_tl/_ad and tangent_linear/adjoint),
matching ``GfsV17Bindings.dcyc2t3`` and ``GfsV17Host._radiation``.
"""
from __future__ import annotations

import os
import numpy as np

from woof.ad.gfs_v17.interstitials import SlotTwin
from woof.core import gfs_v17_bind as B
from . import twin as T


def _dv(pool, std):
    try:
        return pool(std)
    except KeyError:
        return None


_DCYC_IN_MAP = (
    ("coszen", "cosine_of_solar_zenith_angle_for_daytime_points_on_radiation_timestep"),
    ("tf", "physics_timestep_initial_air_temperature_at_surface_adjacent_layer"),
    ("tsflw", "air_temperature_at_surface_adjacent_layer_on_radiation_timestep"),
    ("sfcdlw", "surface_downwelling_longwave_flux_on_radiation_timestep"),
    ("tsfc_lnd", "surface_skin_temperature_over_land"),
    ("tsfc_ice", "surface_skin_temperature_over_ice"),
    ("tsfc_wat", "surface_skin_temperature_over_water"),
    ("emis_lnd", "surface_longwave_emissivity_over_land"),
    ("emis_ice", "surface_longwave_emissivity_over_ice"),
    ("emis_wat", "surface_longwave_emissivity_over_water"),
    ("sfcnsw", "surface_net_downwelling_shortwave_flux_on_radiation_timestep"),
    ("sfcdsw", "surface_downwelling_shortwave_flux_on_radiation_timestep"),
    ("sfcdswc", "surface_downwelling_shortwave_flux_on_radiation_timestep_assuming_clear_sky"),
    ("nirbmu", "surface_upwelling_direct_nir_shortwave_flux_on_radiation_timestep"),
    ("nirdfu", "surface_upwelling_diffuse_nir_shortwave_flux_on_radiation_timestep"),
    ("visbmu", "surface_upwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep"),
    ("visdfu", "surface_upwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep"),
    ("nirbmd", "surface_downwelling_direct_nir_shortwave_flux_on_radiation_timestep"),
    ("nirdfd", "surface_downwelling_diffuse_nir_shortwave_flux_on_radiation_timestep"),
    ("visbmd", "surface_downwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep"),
    ("visdfd", "surface_downwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep"),
    ("swh", "tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep"),
    ("hlw", "tendency_of_air_temperature_due_to_longwave_heating_on_radiation_timestep"),
)

_DCYC_OUT_MAP = (
    ("xcosz", "instantaneous_cosine_of_zenith_angle"),
    ("xmu", "zenith_angle_temporal_adjustment_factor_for_shortwave_fluxes"),
    ("adjsfcdlw", "surface_downwelling_longwave_flux"),
    ("adjulw_lnd", "surface_upwelling_longwave_flux_over_land"),
    ("adjulw_ice", "surface_upwelling_longwave_flux_over_ice"),
    ("adjulw_wat", "surface_upwelling_longwave_flux_over_water"),
    ("adjsfcnsw", "surface_net_downwelling_shortwave_flux"),
    ("adjsfcdsw", "surface_downwelling_shortwave_flux"),
    ("adjsfcdswc", "surface_downwelling_shortwave_flux_assuming_clear_sky"),
    ("adjnirbmu", "surface_upwelling_direct_near_infrared_shortwave_flux"),
    ("adjnirdfu", "surface_upwelling_diffuse_near_infrared_shortwave_flux"),
    ("adjvisbmu", "surface_upwelling_direct_ultraviolet_and_visible_shortwave_flux"),
    ("adjvisdfu", "surface_upwelling_diffuse_ultraviolet_and_visible_shortwave_flux"),
    ("adjnirbmd", "surface_downwelling_direct_near_infrared_shortwave_flux"),
    ("adjnirdfd", "surface_downwelling_diffuse_near_infrared_shortwave_flux"),
    ("adjvisbmd", "surface_downwelling_direct_ultraviolet_and_visible_shortwave_flux"),
    ("adjvisdfd", "surface_downwelling_diffuse_ultraviolet_and_visible_shortwave_flux"),
)

_DCYC_PASSIVE_READS = (
    "flag_nonzero_land_surface_fraction",
    "flag_nonzero_sea_ice_surface_fraction",
    "flag_nonzero_wet_surface_fraction",
    "latitude",
    "sine_of_latitude",
    "longitude",
    "forecast_utc_hour",
    "equation_of_time",
    "sine_of_solar_declination_angle",
    "cosine_of_solar_declination_angle",
    "timestep_for_dynamics",
    "period_of_shortwave_radiation_calls",
    "control_for_application_method_of_radiation_timescaler_tendencies",
)

_TWIN_CACHE = {}


def _get_rad_twin(nlay: int, mode: str, data_dir=None):
    dd = data_dir or os.environ.get("WOOF_GFS_RADIATION_DATA") or None
    if dd is None:
        # the folder the forecast host reads (the packaged tables are fetched, not shipped): with none named the twin
        # stopped with TableAssetError on every install without the old packaged folder (dcyc2t3 in the step)
        from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
        dd = str(ensure_radiation_data_dir(None))
    use_fast = os.environ.get("WOOF_GFS_V17_ANALYTICAL_AD", "").strip().lower() in ("1", "true", "yes", "on")
    key = (int(nlay), mode, dd, use_fast)
    tw = _TWIN_CACHE.get(key)
    if tw is None:
        if use_fast:
            from woof.ad.gfs_v17.analytical.rrtmgp_ad_fast import RrtmgpAnalyticalF32Twin
            tw = RrtmgpAnalyticalF32Twin(int(nlay), mode=mode, data_dir=dd)
        else:
            tw = T.GfsRadiationTwin(int(nlay), mode=mode, data_dir=dd)
        _TWIN_CACHE[key] = tw
    return tw


class Dcyc2t3(SlotTwin):
    """dcyc2t3_run (every-step solar-zenith and surface-T scaling) + tend_opt_rad_scaler=2 accumulation."""
    slot = "dcyc2t3"
    forward = ("file:core/kernels/gfs_rrtmgp.cu", "file:core/gfs_radiation.py", "GfsV17Bindings.dcyc2t3")
    reads = tuple(dict.fromkeys([std for _, std in _DCYC_IN_MAP] + list(_DCYC_PASSIVE_READS) + [
        "process_split_cumulative_tendency_of_air_temperature",
    ]))
    inputs = tuple(std for _, std in _DCYC_IN_MAP) + ("process_split_cumulative_tendency_of_air_temperature",)
    outputs = tuple(std for _, std in _DCYC_OUT_MAP) + (
        "tendency_of_air_temperature",
        "process_split_cumulative_tendency_of_air_temperature",
    )
    switches = "day/night solar zenith threshold (0.0001) and surface-type presence mask held along trajectory"

    def _pack(self, f):
        import cupy as cp
        s = self.slot
        opt = int(B.scalar(f, "control_for_application_method_of_radiation_timescaler_tendencies", 2))
        if opt != 2:
            raise NotImplementedError(f"dcyc2t3 twin: tend_opt_rad_scaler {opt} is not GFS v17's 2")
        surf = (B.need(f, "flag_nonzero_land_surface_fraction", s).astype(cp.int32)
                + 2 * B.need(f, "flag_nonzero_sea_ice_surface_fraction", s).astype(cp.int32)
                + 4 * B.need(f, "flag_nonzero_wet_surface_fraction", s).astype(cp.int32))
        lat = B.get(f, "latitude")
        if lat is None:
            lat = cp.arcsin(B.need(f, "sine_of_latitude", s))
        inp = {"lon": B.need(f, "longitude", s), "lat": lat, "surf": surf}
        for k, std in _DCYC_IN_MAP:
            inp[k] = B.need(f, std, s)
        nlay = int(inp["swh"].shape[0])
        scal = (
            float(B.scalar(f, "forecast_utc_hour")),
            float(B.scalar(f, "equation_of_time")),
            float(B.scalar(f, "sine_of_solar_declination_angle")),
            float(B.scalar(f, "cosine_of_solar_declination_angle")),
            float(B.scalar(f, "timestep_for_dynamics")),
            float(B.scalar(f, "period_of_shortwave_radiation_calls")),
        )
        return inp, scal, nlay

    def tl(self, f, d):
        inp, scal, nlay = self._pack(f)
        tw = _get_rad_twin(nlay, "tl")
        dinp = {k: d(std) for k, std in _DCYC_IN_MAP}
        _, tan = T.dcyc2t3_tl(tw, inp, dinp, *scal)
        for k, std in _DCYC_OUT_MAP:
            v = _dv(d, std)
            if v is not None:
                v[...] = tan[k]
        d("tendency_of_air_temperature")[...] = tan["ten_t"]
        d("process_split_cumulative_tendency_of_air_temperature")[...] += tan["ten_t"]

    def ad(self, f, a):
        inp, scal, nlay = self._pack(f)
        tw = _get_rad_twin(nlay, "ad")
        seeds = {}
        for k, std in _DCYC_OUT_MAP:
            v = _dv(a, std)
            if v is not None:
                seeds[k] = v.copy()
                v[...] = 0.0
        g_ten_t = a("tendency_of_air_temperature").copy()
        a("tendency_of_air_temperature")[...] = 0.0
        g_dtdt = a("process_split_cumulative_tendency_of_air_temperature")
        seeds["ten_t"] = g_ten_t + g_dtdt
        _, grads = T.dcyc2t3_ad(tw, inp, seeds, *scal)
        for k, std in _DCYC_IN_MAP:
            if k in grads:
                a(std)[...] += grads[k]


# GFS_radiation is the host step of .step (RadiationStep): RRTMGP with its aerosol, surface and upwelling links.
TWINS = {"dcyc2t3": Dcyc2t3}
