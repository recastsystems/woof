# SPDX-License-Identifier: Apache-2.0
"""The GFS v17 radiation step as the forecast runs it, and its tangent-linear and adjoint (experimental, opt-in).

The forward is ``GfsV17Host._radiation`` itself (woof/core/gfs_v17_host.py), run in strict numerics over the pool:
the surface albedo and emissivity (``gfs_sfc_alb_emis``), RRTMGP's prep on the layer state, the MERRA-2 aerosol
mixing ratios interpolated to the layer pressures (``merra2_vinterp``) and their GOCART optics on prep's layer state
(``gocart_optics``: relative humidity, virtual temperature, layer thickness), the RRTMGP call, and the upwelling
surface fluxes (downwelling times albedo).  :meth:`RadiationStep.record` runs that code (the host's own method, on a
view of the pool) and keeps the inputs; ``tl`` and ``ad`` run it again on the record and differentiate every link:

* RRTMGP (prep, gas and cloud optics, McICA, the LW and SW solvers, post): :mod:`.twin`, generated from
  ``gfs_rrtmgp.cu`` by substituting its real type (dual numbers for the tangent, a taped reverse scalar for the
  adjoint).
* ``gfs_sfc_alb_emis``, ``merra2_vinterp``, ``gocart_optics``: generated from ``gfs_radiation_inputs.cu`` by the same
  substitution (``REAL`` -> ``ad::Dual<double>``).  Each is pointwise (one column; or one layer of one column and the
  interface above it), so its adjoint is the transpose of its generated tangent, taken one unit input direction at a
  time (a level-parity mask separates a layer's own interface from the one above it): exact, no hand derivative.
* The host's two products, ``tv = T (1 + fvirt q)`` for the optics and ``upwelling = downwelling x albedo``: the
  product rule, as the host's lines read.

Switches are held where the trajectory took them (the house rule): the McICA masks, the gas-optics and cloud-table
bins, the night mask and the solvers' limits (:mod:`.twin`); the relative-humidity bin of the GOCART tables, the
MERRA-2 layer bracketing a pressure, ``max(aerosol, 0)``, the sea-ice and snow branches of the albedo and emissivity,
the land-albedo clamps to [0.01, 0.99].

ONE RULE WHERE A LEVEL HOLDS NONE OF A CONDENSATE: it is held at none, and the derivative with respect to that
condensate is zero there.  The forward says so itself for cloud water, cloud ice and snow (the cloud optics run
only on a path above zero; the snow optics only on snow above zero).  Rain has no such test: its path is clamped
at zero and then used, and the substituted real type passes a tangent through a clamp it sits on, so a level
with no rain answered with the adding side's slope (twice the centred difference) where the other three answered
zero.  The step holds rain as the forward holds the others (:func:`hold_none`): a rain word that is not above zero
takes no tangent and gives no adjoint.  Convective condensate is not held: it enters the same sums as cloud water
and ice, which are smooth through its zero wherever those are present.

The cloud optics' own guards are switches too: a layer whose
condensate is a trace with an optical depth under the binary64 epsilon (2.2e-16; mixing ratios of 1e-20 and less,
which real starts carry beside every cloud) keeps the optics' epsilon branch, where single-scattering albedo and
asymmetry are divided by the epsilon and the trace acts as an absorber.  At those words the tangent is that
branch's and is NOT the response to a finite amount of cloud put there (a real 60 km column, cloud water 4.8e-38
in a rain layer, surface downwelling longwave: -4.8e3 W m-2 per kg/kg from the tangent, +6.3e2 from any
perturbation over 1e-19 kg/kg; with the word lifted to 1e-9 the two agree to seven digits).  The gates count them as ties
(tools/ad_gfs_v17/check_radiation_step.py names how many words).

Effective radii come from TEMPO (``seam_state.effc``, ``effi``, ``effs`` in the forecast); the derivative pool carries
them under the CCPP names in :data:`RADII`.

Nothing in a forecast imports this module; with it present or absent every forward is the same bytes.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np

from woof.ad.gfs_v17.interstitials import SlotTwin
from woof.core import gfs_v17_bind as B
from . import twin as T

TRC = "tracer_concentration"
RADII = (("effc", "effective_radius_of_stratiform_cloud_liquid_water_particle"),
         ("effi", "effective_radius_of_stratiform_cloud_ice_particle"),
         ("effs", "effective_radius_of_stratiform_cloud_snow_particle"))
#: (cols key of the radiation call, tracer index) as GfsV17Host._radiation hands them
_TRACER_COLS = (("q", 0), ("qc", 1), ("qr", 2), ("qi", 3), ("qs", 4), ("o3", 9))
_LEV_COLS = (("prsl", "air_pressure"), ("tgrs", "air_temperature"),
             ("cnvw", "convective_cloud_condensate_mixing_ratio"))
#: the surface kernel's active inputs: (argument position in gfs_sfc_alb_emis, pool name)
_SFC_ACTIVE = ((3, "sea_ice_area_fraction_of_sea_area_fraction"),
               (5, "surface_snow_thickness_water_equivalent_over_ice"),
               (6, "surface_roughness_length"),
               (8, "surface_skin_temperature"),
               (9, "surface_skin_temperature_over_ice"),
               (10, "surface_snow_area_fraction_over_ice"),
               (11, "surface_albedo_direct_visible_over_land"),
               (12, "surface_albedo_direct_NIR_over_land"),
               (13, "surface_albedo_diffuse_visible_over_land"),
               (14, "surface_albedo_diffuse_NIR_over_land"),
               (15, "surface_longwave_emissivity_over_land"),
               (16, "surface_longwave_emissivity_over_ice"))
_SFC_PASSIVE = ("land_area_fraction", "lake_area_fraction", "statistical_measures_of_subgrid_orography_collection_array",
                "latitude", "longitude")
#: radiation-call outputs written into the pool: (pool name, key of the call's result)
_RAD_OUT = (("tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep", "htrsw"),
            ("tendency_of_air_temperature_due_to_longwave_heating_on_radiation_timestep", "htrlw"),
            ("surface_downwelling_longwave_flux_on_radiation_timestep", "sfcdlw"),
            ("surface_upwelling_longwave_flux_on_radiation_timestep", "sfculw"),
            ("surface_downwelling_shortwave_flux_on_radiation_timestep", "sfcdsw"),
            ("surface_net_downwelling_shortwave_flux_on_radiation_timestep", "sfcnsw"),
            ("surface_downwelling_shortwave_flux_on_radiation_timestep_assuming_clear_sky", "sfcdswc"),
            ("air_temperature_at_surface_adjacent_layer_on_radiation_timestep", "tsfa"),
            ("surface_downwelling_direct_nir_shortwave_flux_on_radiation_timestep", "nirbm"),
            ("surface_downwelling_diffuse_nir_shortwave_flux_on_radiation_timestep", "nirdf"),
            ("surface_downwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep", "visbm"),
            ("surface_downwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep", "visdf"))
#: upwelling surface fluxes: (pool name, call key, albedo column of the surface kernel's sfcalb)
_UP_OUT = (("surface_upwelling_direct_nir_shortwave_flux_on_radiation_timestep", "nirbm", 0),
           ("surface_upwelling_diffuse_nir_shortwave_flux_on_radiation_timestep", "nirdf", 1),
           ("surface_upwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep", "visbm", 2),
           ("surface_upwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep", "visdf", 3))
#: condensates of the radiation call whose path is clamped at zero and then used with no test of its own (see the
#: module note): held at none where the level holds none
HELD_AT_NONE = ("qr",)


def hold_none(cols, dcols):
    """The one rule at a level that holds none of a condensate, applied to the tangents (or the adjoints) of the
    radiation call's columns: for each key of :data:`HELD_AT_NONE`, a word whose forward value is not above zero
    is set to zero.  Its own transpose.  Returns ``dcols`` (changed in place where it holds the key)."""
    for k in HELD_AT_NONE:
        if k in dcols and k in cols:
            dcols[k] = dcols[k] * (cols[k] > 0.0)
    return dcols


#: the call's albedo inputs (cols keys) in sfcalb column order
_ALB_COLS = ("alb_nir_dir", "alb_nir_dif", "alb_vis_dir", "alb_vis_dif")
#: emissivities the step writes: (pool name, surface-kernel output)
_EMIS_OUT = (("surface_longwave_emissivity_over_water", "semis_wat"),
             ("surface_longwave_emissivity_over_ice", "semis_ice"),
             ("surface_longwave_emissivity", "semis"))
#: outputs that depend on the clock only (no derivative; overwritten, so their derivative is zero after the step)
_PASSIVE_OUT = ("cosine_of_solar_zenith_angle_for_daytime_points_on_radiation_timestep",)

INPUTS = (("air_pressure", "air_pressure_at_interface", "air_temperature", TRC,
           "convective_cloud_condensate_mixing_ratio") + tuple(n for _, n in RADII)
          + tuple(n for _, n in _SFC_ACTIVE))
OUTPUTS = (tuple(n for n, _ in _RAD_OUT) + tuple(n for n, _, _ in _UP_OUT) + tuple(n for n, _ in _EMIS_OUT)
           + _PASSIVE_OUT)
READS = tuple(dict.fromkeys(INPUTS + _SFC_PASSIVE + ("surface_longwave_emissivity_over_water",
                                                      "surface_longwave_emissivity")))

_INPUTS_CU = "woof/core/kernels/gfs_radiation_inputs.cu"
_DUAL_REAL = "#ifndef REAL\n#define REAL double\n#endif\n"
import os as _os

def _rad_step_f32() -> bool:
    return _os.environ.get('WOOF_GFS_V17_ANALYTICAL_AD', '').strip().lower() in ('1', 'true', 'yes', 'on')

_MOD = {}


def _inputs_dual_module():
    """gfs_radiation_inputs.cu with REAL = ad::Dual<double> (default) or ad::Dual<float> (opt-in fast)."""
    import cupy as cp
    f32 = _rad_step_f32()
    key = "m_f32" if f32 else "m"
    if key not in _MOD:
        src = (T._ROOT / _INPUTS_CU).read_text()
        if src.count(_DUAL_REAL) != 1:
            raise RuntimeError(f"gfs_v17 radiation step twin: {_INPUTS_CU} no longer declares its real type as "
                               "the twin expects; re-prove the twin")
        hsha = hashlib.sha256((T._HEADERS / "ad_dual_rev.cuh").read_bytes()).hexdigest()
        if f32:
            hdr = (f'// ad_dual_rev.cuh sha256 {hsha}\n#include "ad_dual_rev.cuh"\n'
                   "using ad_scalar_t = float;\nusing namespace ad;\nAD_DECLARE_FP64_LITERAL_SHIMS()\n")
            src = hdr + src.replace(_DUAL_REAL, "#define REAL ad::Dual<float>\n")
            opts = ("-std=c++17", "--fmad=true", "-DAD_PURE_FP32=1", f"-I{T._HEADERS}")
        else:
            src = (f'// ad_dual_rev.cuh sha256 {hsha}\n#include "ad_dual_rev.cuh"\n'
                   + src.replace(_DUAL_REAL, "#define REAL ad::Dual<double>\n"))
            opts = ("-std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1", f"-I{T._HEADERS}")
        _MOD[key] = cp.RawModule(code=src, options=opts)
    return _MOD[key]


def _z(a, t=None):
    """A float device array (or scalar) as dual numbers (complex64 in fast FP32 mode, complex128 in strict FP64)."""
    import cupy as cp
    f32 = _rad_step_f32()
    cdt = cp.complex64 if f32 else cp.complex128
    rdt = cp.float32 if f32 else cp.float64
    if isinstance(a, (np.floating, float)):
        return (np.complex64 if f32 else np.complex128)(complex(float(a), 0.0 if t is None else float(t)))
    z = cp.asarray(a, dtype=cdt).copy()
    if t is not None:
        z.imag[...] = cp.asarray(t, dtype=rdt)
    return z


def _dualize(args, tangents=None, outs=()):
    """The forward kernel's captured arguments as dual arguments: float arrays and float scalars become duals (with
    the given tangents by position), output positions become fresh dual arrays, integers stay."""
    import cupy as cp
    cdt = cp.complex64 if _rad_step_f32() else cp.complex128
    tangents = tangents or {}
    out = []
    for j, a in enumerate(args):
        if j in outs:
            out.append(cp.zeros(a.shape, dtype=cdt))
        elif isinstance(a, cp.ndarray) and a.dtype in (cp.float32, cp.float64):
            out.append(_z(a, tangents.get(j)))
        elif isinstance(a, (np.floating, float)) and not isinstance(a, (bool, np.integer)):
            out.append(_z(a))
        else:
            out.append(a)
    return out


# ------------------------------------------------------------------------------------- the forward, recorded
def _freeze_value(v):
    import cupy as cp
    if isinstance(v, cp.ndarray):
        return v.copy()
    if isinstance(v, tuple):
        return tuple(_freeze_value(x) for x in v)
    if isinstance(v, list):
        return [_freeze_value(x) for x in v]
    if isinstance(v, dict):
        return {kk: _freeze_value(vv) for kk, vv in v.items()}
    return v


class _Capture:
    """Wraps a kernel (or method) of the host's radiation objects and keeps frozen arguments of every call."""

    def __init__(self, fn, keep):
        self.fn, self.keep = fn, keep

    def __call__(self, *a, **k):
        # Freeze device arrays BEFORE self.fn runs so in-out args and later pool mutations never alias!
        self.keep.append((_freeze_value(a), _freeze_value(k)))
        return self.fn(*a, **k)


class _HostView:
    """The attributes GfsV17Host._radiation reads, over a pool ``f`` (strict numerics)."""

    def __init__(self, f, *, start_time, dt, radiation_data, cells, nmesh, rad=None, rad_inputs=None):
        import cupy as cp
        self.cp = cp
        self.f = f
        tr = f[TRC]
        self.nlev, self.ncol = int(tr.shape[1]), int(tr.shape[2])
        self.numerics = "fast" if _rad_step_f32() else "strict"
        self.start_time = start_time
        self.dt = float(dt)
        self.radiation_data = radiation_data
        self.cells = np.arange(self.ncol, dtype=np.int64) if cells is None else np.asarray(cells, np.int64)
        self.nmesh = self.ncol if nmesh is None else int(nmesh)
        self._rad, self._rad_inputs = rad, rad_inputs


class HeldSampling:
    """The McICA subcolumn masks of one radiation step, kept from the trajectory and handed back to later runs.

    The twin holds the sampled subcolumns where the trajectory sampled them (cloud fraction decides them through a
    comparison with a random number, so a forward that samples again is a staircase in every input that moves the
    cloud fraction: temperature, pressure, vapour and the condensates).  A check of the tangent against differences
    of the forward therefore differences THE FORWARD THE TANGENT LINEARISES: the same step with the trajectory's
    masks.  ``run_forward(..., sampling=hold)`` records the masks of the first run (every ``gfs_rad_mask`` launch,
    in order) and hands the same masks to every later run instead of sampling again; a later run whose launches
    differ in number or shape is refused.  Nothing else of the forward is held or changed.

    THE BREAKAGE THIS PREVENTS (2,048 real 60 km columns, 2 Dec): with the forward sampling again, 915 of the
    916 daytime columns were switch columns of air temperature -> surface shortwave at the size the gate read, so
    the pair was judged on what was left (1.055e-06 from one direction, not resolved at all from another) and a
    wrong tangent in any cloudy column could not have been seen."""

    def __init__(self):
        self.masks = []
        self.recorded = False
        self._next = 0

    def _begin(self):
        self._next = 0

    def _end(self):
        if self.recorded and self._next != len(self.masks):
            raise RuntimeError(f"gfs_v17 radiation step: a run with held sampling launched {self._next} mask "
                               f"kernels, the trajectory {len(self.masks)}")
        self.recorded = True

    def _launch(self, fn, grid, block, args):
        out = args[-1]
        if not self.recorded:
            fn(grid, block, args)
            self.masks.append(out.copy())
            return
        if self._next >= len(self.masks) or self.masks[self._next].shape != out.shape:
            raise RuntimeError("gfs_v17 radiation step: a run with held sampling does not launch the mask kernel as "
                               f"the trajectory did (launch {self._next}, shape {getattr(out, 'shape', None)})")
        out[...] = self.masks[self._next]
        self._next += 1


class _SamplingModule:
    """The radiation object's kernel module with its mask kernel routed through a :class:`HeldSampling`."""

    def __init__(self, mod, hold):
        self._mod, self._hold = mod, hold

    def get_function(self, name):
        fn = self._mod.get_function(name)
        if name != "gfs_rad_mask":
            return fn
        hold = self._hold
        return lambda grid, block, args: hold._launch(fn, grid, block, args)

    def __getattr__(self, name):
        return getattr(self._mod, name)


import threading as _threading

_OBJ = {}
_RAD_CACHE = {}
_INP_BASE_CACHE = {}
_INP_GEOM_CACHE = {}
_MERRA2_GRID_CACHE = {}
_RAD_LOCKS: dict = {}
_RAD_LOCKS_GUARD = _threading.Lock()


def _rad_lock(key):
    with _RAD_LOCKS_GUARD:
        lk = _RAD_LOCKS.get(key)
        if lk is None:
            lk = _threading.RLock()
            _RAD_LOCKS[key] = lk
        return lk


def clear_caches() -> None:
    """Release cached RRTMGP/MERRA-2 device objects and geometry caches (emergency VRAM reclaim or tests)."""
    _OBJ.clear()
    _RAD_CACHE.clear()
    _INP_BASE_CACHE.clear()
    _INP_GEOM_CACHE.clear()
    _MERRA2_GRID_CACHE.clear()


def _merra2_1d_grid(inp):
    """Cached 1D MERRA-2 lat/lon device arrays read ONLY from the active loaded month (never hardcoded month 1)."""
    import os
    import cupy as cp
    from netCDF4 import Dataset
    from woof.io.netcdf_serialization import netcdf4_session
    months = getattr(inp, "_months", None)
    if not months or not months[0]:
        raise RuntimeError("_merra2_1d_grid called before active MERRA-2 months were loaded")
    active_month = int(months[0][0])
    mpath = inp._merra2_path(active_month)
    st = os.stat(mpath)
    key = (int(cp.cuda.Device().id), str(mpath), int(st.st_mtime_ns), int(st.st_size))
    g = _MERRA2_GRID_CACHE.get(key)
    if g is None:
        with netcdf4_session(), Dataset(mpath) as ds:
            # P1-01: Match gfs_radiation_inputs.read_merra2_month (disable NetCDF auto-mask & auto-scale)
            ds.set_auto_maskandscale(False)
            mlat = np.ascontiguousarray(ds.variables["lat"][:], dtype=np.float64)
            mlon = np.ascontiguousarray(ds.variables["lon"][:], dtype=np.float64)
        grid_sig = hashlib.sha256(mlat.tobytes() + mlon.tobytes()).hexdigest()
        g = (cp.asarray(mlat), cp.asarray(mlon), int(mlat.size), int(mlon.size), grid_sig)
        if len(_MERRA2_GRID_CACHE) >= 32:
            _MERRA2_GRID_CACHE.clear()
        _MERRA2_GRID_CACHE[key] = g
    return g


def _chunk_merra2_idx(inp, lat_dev, lon_dev):
    import cupy as cp
    from woof.core.gfs_radiation_inputs import CON_PI, _grid
    d_lat, d_lon, nlat, nlon, grid_sig = _merra2_1d_grid(inp)
    n = int(lat_dev.size)
    idx = [cp.empty(n, cp.int32), cp.empty(n, cp.int32), cp.empty(n, cp.float64),
           cp.empty(n, cp.int32), cp.empty(n, cp.int32), cp.empty(n, cp.float64)]
    # Match woof/core/gfs_radiation_inputs.py:551-552 EXACT FP64 op order (never factor 180.0/CON_PI!).
    lat_d = lat_dev * 180.0 / CON_PI
    lon_d = lon_dev * 180.0 / CON_PI
    g, b = _grid(n)
    inp.k["merra2_setindx"](g, b, (lat_d, lon_d, np.int32(n), d_lat, np.int32(nlat), d_lon, np.int32(nlon), *idx))
    return idx, grid_sig


def _objects(nlev, lat, lon, radiation_data, year):
    """The host's radiation objects, sharing column-independent RRTMGP & MERRA-2 tables across chunks."""
    import math as _math
    import cupy as cp
    from woof.core.gfs_radiation import GfsRadiation
    from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
    from woof.core.gfs_radiation_inputs import GfsRadiationInputs
    rad_dir = ensure_radiation_data_dir(radiation_data, year=year)
    dev_id = int(cp.cuda.Device().id)
    f32 = _rad_step_f32()
    rad_key = (dev_id, int(nlev), str(rad_dir), f32)
    rad = _RAD_CACHE.get(rad_key)
    if rad is None:
        rad = GfsRadiation(int(nlev), precision=("single" if f32 else "double"), data_dir=rad_dir)
        _RAD_CACHE[rad_key] = rad

    lat_h = np.ascontiguousarray(cp.asnumpy(lat), dtype=np.float64)
    lon_h = np.ascontiguousarray(cp.asnumpy(lon), dtype=np.float64)
    geom_digest = hashlib.sha256(lat_h.tobytes() + lon_h.tobytes()).hexdigest()
    base_key = (dev_id, str(rad.dir), f32)
    inp = _INP_BASE_CACHE.get(base_key)
    if inp is None:
        inp = GfsRadiationInputs(lat_h, lon_h, rad.dir, fast=f32)
        _INP_BASE_CACHE[base_key] = inp
        _INP_GEOM_CACHE[(base_key, geom_digest)] = {
            "lat": inp.lat, "lon": inp.lon, "sinlat": inp.sinlat, "coslat": inp.coslat,
            "ncol": inp.ncol, "idx": None,
        }
        inp._t9_geom_key = (base_key, geom_digest)
        return rad, inp

    gkey = (base_key, geom_digest)
    # Persist computed MERRA-2 index of the previous chunk back into its geometry entry before switching
    prev_key = getattr(inp, "_t9_geom_key", None)
    if prev_key is not None and prev_key in _INP_GEOM_CACHE and inp._idx is not None:
        _INP_GEOM_CACHE[prev_key]["idx"] = inp._idx

    if prev_key == gkey:
        return rad, inp

    geom = _INP_GEOM_CACHE.get(gkey)
    if geom is None:
        if len(_INP_GEOM_CACHE) >= 256:
            _INP_GEOM_CACHE.clear()
        lon_norm = np.mod(lon_h, 2.0 * _math.pi)
        lat_dev = cp.asarray(lat_h, dtype=cp.float64)
        lon_dev = cp.asarray(lon_norm, dtype=cp.float64)
        sinlat = cp.asarray(np.array([_math.sin(v) for v in lat_h]))
        coslat = cp.asarray(np.array([_math.cos(v) for v in lat_h]))
        geom = {"lat": lat_dev, "lon": lon_dev, "sinlat": sinlat, "coslat": coslat,
                "ncol": int(lat_dev.size), "idx": None}
        _INP_GEOM_CACHE[gkey] = geom

    inp.lat = geom["lat"]
    inp.lon = geom["lon"]
    inp.sinlat = geom["sinlat"]
    inp.coslat = geom["coslat"]
    inp.ncol = geom["ncol"]
    if inp._months is not None:
        _, _, _, _, active_grid_sig = _merra2_1d_grid(inp)
        if geom["idx"] is None or geom.get("grid_sig") != active_grid_sig:
            geom["idx"], geom["grid_sig"] = _chunk_merra2_idx(inp, inp.lat, inp.lon)
    inp._idx = geom["idx"]
    inp._t9_geom_key = gkey
    return rad, inp


_FACTORED_BEAM_MODS = {}
_SW_BEAM_FWD_OLD = (
    "    D Rdir = RT * (((D)1 - k_mu) * (alpha2 + kg3) - ((D)1 + k_mu) * (alpha2 - kg3) * e2 -\n"
    "                   (D)2.0 * (kg3 - alpha2 * k_mu) * e1 * Tn);\n"
    "    D Tdir = -RT * (((D)1 + k_mu) * (alpha1 + kg4) * Tn - ((D)1 - k_mu) * (alpha1 - kg4) * e2 * Tn -\n"
    "                    (D)2.0 * (kg4 + alpha1 * k_mu) * e1);"
)
_SW_BEAM_FWD_NEW = (
    "    D Rdir, Tdir;\n"
    "    if (gsb::near(k_mu)) {\n"
    "      gsb::J jr, jt;\n"
    "      gsb::beam(ts, w0, gs, mu, jr, jt);\n"
    "      Rdir = jr.v;\n"
    "      Tdir = jt.v;\n"
    "    } else {\n"
    "      Rdir = RT * (((D)1 - k_mu) * (alpha2 + kg3) - ((D)1 + k_mu) * (alpha2 - kg3) * e2 -\n"
    "                   (D)2.0 * (kg3 - alpha2 * k_mu) * e1 * Tn);\n"
    "      Tdir = -RT * (((D)1 + k_mu) * (alpha1 + kg4) * Tn - ((D)1 - k_mu) * (alpha1 - kg4) * e2 * Tn -\n"
    "                    (D)2.0 * (kg4 + alpha1 * k_mu) * e1);\n"
    "    }"
)


def _factored_sw_beam_mod(rad):
    """Build (and cache) the pinned forward ``gfs_rrtmgp.cu`` module with ONLY the removable 0/0 direct-beam
    singularity near ``|1 - k mu0| < 1/64`` evaluated through the algebraically identical factored form in
    ``gfs_rad_sw_beam.cuh`` (identical in 60-digit exact arithmetic to < 1e-45; removes binary64 cancellation noise
    of ~eps/|1 - k mu0| during finite-difference probing without touching the forward kernel file)."""
    import cupy as cp
    from . import twin as TW
    TW.check_pins()
    cu_path = TW._ROOT / "woof" / "core" / "kernels" / "gfs_rrtmgp.cu"
    beam_path = TW._HERE / TW.BEAM
    cu_bytes = cu_path.read_bytes()
    beam_bytes = beam_path.read_bytes()
    key = (int(rad.nlay), int(rad.lw["ngpt"]), int(rad.sw["ngpt"]),
           hashlib.sha256(cu_bytes).hexdigest(), hashlib.sha256(beam_bytes).hexdigest())
    if key not in _FACTORED_BEAM_MODS:
        src = cu_bytes.decode("utf-8")
        if src.count(_SW_BEAM_FWD_OLD) != 1:
            raise RuntimeError("gfs_v17 radiation step: sw_2stream direct-beam lines changed; cannot build factored FD probe")
        code = f'// {TW.BEAM} sha256 {key[4]}\n#include "{TW.BEAM}"\n' + src.replace(_SW_BEAM_FWD_OLD, _SW_BEAM_FWD_NEW, 1)
        opts = ("-std=c++17", f"-DMAXLAY={int(rad.nlay)}", f"-DNGPT_LW={int(rad.lw['ngpt'])}",
                f"-DNGPT_SW={int(rad.sw['ngpt'])}", "-DGFS_FP64", "--fmad=false", f"-I{TW._HERE}")
        _FACTORED_BEAM_MODS[key] = cp.RawModule(code=code, options=opts)
    return _FACTORED_BEAM_MODS[key]


def run_forward(f, *, ctx, radii, capture=False, sampling=None, factored_sw_beam=False):
    """The host's radiation step on pool ``f`` (written in place, as the forecast writes it).  ``ctx``: start_time,
    valid, dt, cells, nmesh, radiation_data.  With ``capture`` returns the arguments of every kernel call of the
    chain (the trajectory of the tangent and adjoint).  ``sampling``: a :class:`HeldSampling`; its first run
    records the McICA masks and every later run is given them (the forward the tangent linearises).
    ``factored_sw_beam``: opt-in finite-difference probe mode evaluating the direct-beam terms near ``k mu0 = 1``
    via the algebraically identical factored form in ``gfs_rad_sw_beam.cuh`` (off by default)."""
    import cupy as cp
    from woof.core.gfs_v17_host import GfsV17Host
    from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
    rad_dir = ensure_radiation_data_dir(ctx["radiation_data"], year=ctx["valid"].year)
    try:
        dev_id = int(cp.cuda.Device().id)
    except cp.cuda.runtime.CUDARuntimeError:
        dev_id = -1   # no card in this process (host stand-ins in the CPU tests): one lock for all
    lock_key = (dev_id, str(rad_dir))
    with _rad_lock(lock_key):
        rad, inp = _objects(int(f[TRC].shape[1]), f["latitude"], f["longitude"], ctx["radiation_data"],
                            ctx["valid"].year)
        host = _HostView(f, start_time=ctx["start_time"], dt=ctx["dt"], radiation_data=ctx["radiation_data"],
                         cells=ctx.get("cells"), nmesh=ctx.get("nmesh"), rad=rad, rad_inputs=inp)
        # Validate radii and prepare optional factored module BEFORE mutating any cached object
        seam = SimpleNamespace(**{k: radii[n] for k, n in RADII})
        cap = {"sfc": [], "vinterp": [], "gocart": [], "run": []}
        saved_k = dict(inp.k)
        saved_run = rad.__dict__.get("run")
        saved_mod = rad.mod
        base_mod = _factored_sw_beam_mod(rad) if factored_sw_beam else saved_mod
        try:
            if sampling is not None:
                sampling._begin()
                rad.mod = _SamplingModule(base_mod, sampling)
            elif factored_sw_beam:
                rad.mod = base_mod
            if capture:
                for name, key in (("gfs_sfc_alb_emis", "sfc"), ("merra2_vinterp", "vinterp"), ("gocart_optics", "gocart")):
                    inp.k[name] = _Capture(saved_k[name], cap[key])

                def run(cols, ts, cells, nmesh, aer=None, **kw):
                    # Freeze cols/aer before rad.run and before later slots mutate the pool in place.
                    cols_frozen = _freeze_value(cols)
                    aer_frozen = _freeze_value(aer)
                    o = type(rad).run(rad, cols, ts, cells, nmesh, aer=aer, **kw)
                    cap["run"].append({
                        "cols": cols_frozen,
                        "ts": ts,
                        "cells": np.asarray(cells).copy(),
                        "nmesh": nmesh,
                        "aer": aer_frozen,
                        "o": {k: _freeze_value(o[k]) for k in ("nirbm", "nirdf", "visbm", "visdf")},
                    })
                    return o
                rad.run = run
            from woof.core import gfs_v17_lid, ice_size
            gfs_v17_lid.refuse_in_derivative("GFS_radiation twin")
            ice_size.refuse_in_gfs_v17_derivative("GFS_radiation twin")
            GfsV17Host._radiation(host, seam, ctx["valid"])
        finally:
            rad.mod = saved_mod
            inp.k.clear()
            inp.k.update(saved_k)
            if "run" in rad.__dict__:
                del rad.run
            if saved_run is not None:
                rad.run = saved_run
        if sampling is not None:
            sampling._end()
    return cap if capture else None


def _context(snap):
    return snap["__radiation_context__"]


def _radii(f, given):
    """TEMPO's radii of the step: the caller's, else the pool's own arrays; never a made-up value."""
    out = {}
    for _, n in RADII:
        if given and n in given:
            out[n] = given[n]
        elif n in f:
            out[n] = f[n]
        else:
            raise KeyError(f"GFS_radiation: no {n} (TEMPO's effective radius the radiation step reads)")
    return out


def _ensure_shapes(snap, d):
    """Radii and inputs the recorded pool may not have had: the derivative pool's layout from the record."""
    for n in INPUTS:
        if n in snap and hasattr(snap[n], "shape") and n not in d.shapes:
            d.shapes[n] = tuple(snap[n].shape)


def _rebuild(snap):
    """A scratch pool holding the record (the radiation step reads only these) for a replay."""
    import cupy as cp
    return {k: (v.copy() if isinstance(v, cp.ndarray) else v) for k, v in snap.items() if k != "__radiation_context__"}


# ------------------------------------------------------------------------------------- the twin
class RadiationStep(SlotTwin):
    """GFS_radiation as GfsV17Host._radiation runs it (on its cadence, before the physics group)."""
    slot = "GFS_radiation"
    forward = ("file:core/kernels/gfs_rrtmgp.cu", "file:core/gfs_radiation.py", "file:core/gfs_v17_host.py",
               "file:core/kernels/gfs_radiation_inputs.cu", "file:core/gfs_radiation_inputs.py")
    reads = READS
    inputs = INPUTS
    outputs = OUTPUTS
    switches = ("McICA masks, gas-optics and cloud-table bins, night mask and solver limits (RRTMGP); a level "
                "that holds none of a condensate is held at none (cloud water, ice and snow by the forward's own "
                "tests, rain by the step); the cloud optics' epsilon guard (a trace under an optical "
                "depth of 2.2e-16 keeps that branch); relative-humidity "
                "bin of the GOCART tables, MERRA-2 layer bracketing, max(aerosol, 0); sea-ice and snow branches and "
                "land-albedo clamps of the surface albedo and emissivity: all held on the trajectory")

    # -- recording ---------------------------------------------------------------------------------------------
    @staticmethod
    def record(f, *, start_time, valid, dt, radii=None, cells=None, nmesh=None, radiation_data=None,
               keep_record: bool = True):
        """Run the radiation step on pool ``f`` (in place, as the forecast does) and return its record.  ``radii``:
        {CCPP radius name: (lev, col) microns} from the step's TEMPO state (the pool's own arrays when absent)."""
        import cupy as cp
        nlev, ncol = int(f[TRC].shape[1]), int(f[TRC].shape[2])
        rr = _radii(f, radii)
        ctx = {"start_time": start_time, "valid": valid, "dt": float(dt), "cells": cells, "nmesh": nmesh,
               "radiation_data": radiation_data}
        if not keep_record:
            rr_view = {n: cp.asarray(a, dtype=cp.float64).reshape(nlev, ncol) for n, a in rr.items()}
            run_forward(f, ctx=ctx, radii=rr_view, capture=False)
            return None
        snap = {k: v for k, v in f.items() if not hasattr(v, "shape") or getattr(v, "ndim", 1) == 0}
        for n in READS:
            a = B.get(f, n)
            if a is not None:
                snap[n] = cp.array(a, copy=True)
        for n, a in rr.items():
            snap[n] = cp.array(cp.asarray(a, dtype=cp.float64).reshape(nlev, ncol), copy=True)
        snap["__radiation_context__"] = ctx
        if _rad_step_f32():
            snap["__radiation_cap__"] = run_forward(f, ctx=ctx, radii={n: snap[n] for _, n in RADII}, capture=True)
        else:
            run_forward(f, ctx=ctx, radii={n: snap[n] for _, n in RADII})
        return snap

    @staticmethod
    def context_from_pool(f, start_time):
        """The clock of a pool written by GfsV17Host._clock: (valid time, dt)."""
        sec = float(B.scalar(f, "forecast_time_in_seconds"))
        return start_time + timedelta(seconds=sec), float(B.scalar(f, "timestep_for_physics"))

    def _trace(self, snap):
        if _rad_step_f32() and "__radiation_cap__" in snap:
            return None, snap["__radiation_cap__"]
        pool = _rebuild(snap)
        cap = run_forward(pool, ctx=_context(snap), radii={n: snap[n] for _, n in RADII}, capture=True)
        if len(cap["sfc"]) != 1 or not (len(cap["vinterp"]) == len(cap["gocart"]) == len(cap["run"])):
            raise RuntimeError("gfs_v17 radiation step twin: the host's radiation chain changed shape "
                               f"({ {k: len(v) for k, v in cap.items()} }); re-prove the twin")
        return pool, cap

    # -- surface albedo and emissivity -------------------------------------------------------------------------
    @staticmethod
    def _sfc_args(snap, cap):
        """The surface kernel's arguments: the captured call with its in/out emissivity at the recorded input."""
        (g, b, args), _ = cap["sfc"][0]
        args = list(args)
        args[16] = B.need(snap, "surface_longwave_emissivity_over_ice", "GFS_radiation").astype(np.float64)
        return g, b, args

    def _sfc_tl(self, snap, cap, d):
        import cupy as cp
        g, b, args = self._sfc_args(snap, cap)
        tan = {j: d(n) for j, n in _SFC_ACTIVE}
        za = _dualize(args, tan, outs=(17, 21, 22, 23))
        _inputs_dual_module().get_function("gfs_sfc_alb_emis")(g, b, tuple(za))
        return {"semis_ice": za[16].imag.copy(), "semis_wat": za[17].imag.copy(), "semis": za[21].imag.copy(),
                "sfcalb": cp.ascontiguousarray(za[22].imag), "sfcalb_val": za[22].real.copy()}

    def _sfc_ad(self, snap, cap, bars, a):
        """bars: {'semis', 'semis_ice', 'sfcalb' (col, 4)}; adds into the pool's input adjoints."""
        g, b, args = self._sfc_args(snap, cap)
        fn = _inputs_dual_module().get_function("gfs_sfc_alb_emis")
        # Pre-dualize invariant inputs & allocate outputs ONCE across all 12 unit sweeps (exact 0-diff).
        za = _dualize(args, outs=(17, 21, 22, 23))
        semis_ice_orig = za[16].copy()
        za_tup = tuple(za)
        for j, n in _SFC_ACTIVE:
            za[16][...] = semis_ice_orig
            for out_idx in (17, 21, 22, 23):
                za[out_idx].fill(0)
            za[j].imag[...] = 1.0
            fn(g, b, za_tup)
            s = bars["semis"] * za[21].imag + bars["semis_ice"] * za[16].imag + (bars["sfcalb"] * za[22].imag).sum(axis=1)
            a(n)[...] += s
            if j != 16:
                za[j].imag[...] = 0.0

    # -- aerosol mixing ratios and optics ----------------------------------------------------------------------
    @staticmethod
    def _rad(snap):
        return _objects(int(snap[TRC].shape[1]), snap["latitude"], snap["longitude"],
                        _context(snap)["radiation_data"], _context(snap)["valid"].year)[0]

    def tl(self, snap, d):
        import cupy as cp
        from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
        ctx = _context(snap)
        rad_dir = ensure_radiation_data_dir(ctx["radiation_data"], year=ctx["valid"].year)
        with _rad_lock((int(cp.cuda.Device().id), str(rad_dir))):
            return self._tl_locked(snap, d)

    def _tl_locked(self, snap, d):
        import cupy as cp
        from woof.core.gfs_v17_host import _rad_prep_only
        _ensure_shapes(snap, d)
        pool, cap = self._trace(snap)
        m = _inputs_dual_module()
        sfc = self._sfc_tl(snap, cap, d)
        from woof.core.gfs_radiation import CON_FVIRT
        from .slots import _get_rad_twin
        nlev = int(snap[TRC].shape[1])
        rad = self._rad(snap)
        ttl = _get_rad_twin(nlev, "tl", rad.dir)
        dtr = d(TRC)
        col0 = 0
        out_tan = {k: [] for _, k in _RAD_OUT}
        up_tan = {n: [] for n, _, _ in _UP_OUT}
        for call, vcall, gcall in zip(cap["run"], cap["vinterp"], cap["gocart"]):
            cc = call["cols"]
            nc = int(cc["tsfc"].size)
            sl = slice(col0, col0 + nc)
            col0 += nc
            dcc = {}
            for k, j in _TRACER_COLS:
                dcc[k] = dtr[j][:, sl]
            hold_none(cc, dcc)
            for k, n in _LEV_COLS:
                if k == "cnvw" and B.get(snap, n) is None:
                    continue
                dcc[k] = d(n)[:, sl]
            dcc["prsi"] = d("air_pressure_at_interface")[:, sl]
            for k, n in RADII:
                dcc[k] = d(n)[:, sl]
            dcc["tsfc"] = d("surface_skin_temperature")[sl]
            dcc["semis"] = sfc["semis"][sl]
            for jj, k in enumerate(_ALB_COLS):
                dcc[k] = sfc["sfcalb"][sl, jj]
            # RRTMGP prep's layer state as dual numbers (the twin's prep kernel), for the optics' inputs
            zc = {k: T._complexify(v, dcc.get(k)) for k, v in cc.items()}
            w = _rad_prep_only(ttl, zc, call["ts"])
            prs_tan = {k: w[k].imag for k in ("p_lev", "p_lay", "t_lay", "relhum")}
            t_lay = _rad_prep_only(rad, cc, call["ts"])["t_lay"]         # the forward's own layer temperature
            # merra2_vinterp (layer pressure -> mixing ratios)
            (vg, vb, vargs), _ = vcall
            zv = _dualize(vargs, {0: d("air_pressure")[:, sl].T}, outs=(5,))
            m.get_function("merra2_vinterp")(vg, vb, tuple(zv))
            damix = zv[5].imag
            # gocart_optics on the captured forward values, with the chain's tangents
            (gg, gb, gargs), _ = gcall
            dtv = prs_tan["t_lay"] * (1.0 + CON_FVIRT * cc["q"]) + t_lay * CON_FVIRT * dtr[0][:, sl]
            tans = {2: prs_tan["p_lev"].T, 3: prs_tan["p_lay"].T, 4: dtv.T, 5: prs_tan["relhum"].T, 6: damix}
            zg = _dualize(gargs, tans, outs=tuple(range(20, 28)))
            m.get_function("gocart_optics")(gg, gb, tuple(zg))
            B3 = lambda x: cp.ascontiguousarray(x.transpose(2, 1, 0))
            daer = {"lw_tau": B3(zg[23].imag), "sw_tau": B3(zg[20].imag), "sw_ssa": B3(zg[21].imag),
                    "sw_g": B3(zg[22].imag)}
            _, tan = T.tangent_linear(ttl, cc, dcc, call["ts"], call["cells"], call["nmesh"], aer=call["aer"],
                                      daer=daer)
            for _, k in _RAD_OUT:
                out_tan[k].append(tan[k])
            for n, k, jj in _UP_OUT:
                alb = cc[_ALB_COLS[jj]]
                up_tan[n].append(tan[k] * alb + call["o"][k] * dcc[_ALB_COLS[jj]])
        for n, k in _RAD_OUT:
            v = cp.concatenate(out_tan[k], axis=-1)
            d(n)[...] = v
        for n, _, _ in _UP_OUT:
            d(n)[...] = cp.concatenate(up_tan[n], axis=-1)
        for n, k in _EMIS_OUT:
            # the forward writes an emissivity only where the pool holds one (GfsV17Host._radiation: if std in f);
            # THE BREAKAGE THIS PREVENTS: on the forecast host's own start pool (no surface_longwave_emissivity)
            # the tangent stopped on 'the derivative pool has no shape' at the first radiation step (doors, 1 Dec)
            if n in d.shapes:
                d(n)[...] = sfc[k]
        for n in _PASSIVE_OUT:
            if n in d.shapes:
                d(n)[...] = 0.0

    def ad(self, snap, a):
        import cupy as cp
        from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
        ctx = _context(snap)
        rad_dir = ensure_radiation_data_dir(ctx["radiation_data"], year=ctx["valid"].year)
        with _rad_lock((int(cp.cuda.Device().id), str(rad_dir))):
            return self._ad_locked(snap, a)

    def _ad_locked(self, snap, a):
        import cupy as cp
        from woof.core.gfs_radiation import CON_FVIRT
        from woof.core.gfs_v17_host import _rad_prep_only
        from .slots import _get_rad_twin
        _ensure_shapes(snap, a)
        pool, cap = self._trace(snap)
        m = _inputs_dual_module()
        nlev = int(snap[TRC].shape[1])
        rad = self._rad(snap)
        tad =_get_rad_twin(nlev, "ad", rad.dir)
        # output adjoints (every output is overwritten by the step: its adjoint is consumed)
        seeds_all = {}
        for n, k in _RAD_OUT:
            seeds_all[k] = a(n).copy()
            a(n)[...] = 0.0
        up_bar = {}
        for n, k, jj in _UP_OUT:
            up_bar[n] = a(n).copy()
            a(n)[...] = 0.0
        emis_bar = {}
        for n, k in _EMIS_OUT:
            if n in a.shapes:   # as in tl: only an emissivity the forward wrote has an adjoint
                emis_bar[k] = a(n).copy()
                a(n)[...] = 0.0
            else:
                emis_bar[k] = cp.zeros(int(snap[TRC].shape[2]), dtype=cp.float64)
        for n in _PASSIVE_OUT:
            if n in a.shapes:
                a(n)[...] = 0.0
        ncol = int(snap[TRC].shape[2])
        alb_bar = cp.zeros((ncol, 4))
        semis_bar = emis_bar["semis"].copy()
        atr = a(TRC)
        col0 = 0
        for call, vcall, gcall in zip(cap["run"], cap["vinterp"], cap["gocart"]):
            cc = call["cols"]
            nc = int(cc["tsfc"].size)
            sl = slice(col0, col0 + nc)
            col0 += nc
            seeds = {k: seeds_all[k][..., sl] for _, k in _RAD_OUT}
            # upwelling = downwelling x albedo
            for n, k, jj in _UP_OUT:
                ub = up_bar[n][sl]
                seeds[k] = seeds[k] + ub * cc[_ALB_COLS[jj]]
                alb_bar[sl, jj] += ub * call["o"][k]
            (gg, gb, gargs), _ = gcall
            (vg, vb, vargs), _ = vcall
            extra = {}

            def cw_seeds(agrads, gargs=gargs, cc=cc, extra=extra, nc=nc, call=call):
                """The optics' adjoint (transpose of the generated tangent, one input direction at a time) from
                the aerosol fields' adjoints; returns seeds for prep's layer state."""
                T3 = lambda x: cp.ascontiguousarray(x.transpose(2, 1, 0))      # (band, lev, col) -> (col, lev, band)
                ybar = {20: T3(agrads["sw_tau"]), 21: T3(agrads["sw_ssa"]), 22: T3(agrads["sw_g"]),
                        23: T3(agrads["lw_tau"])}
                fn = m.get_function("gocart_optics")
                L = nlev
                kk = cp.arange(L)
                xb = {j: cp.zeros((nc, L)) for j in (3, 4, 5)}
                xb_plev = cp.zeros((nc, L + 1))
                xb_af = cp.zeros((nc, L, 15))

                # Pre-dualize all 20 constant primal inputs/tables & 8 output buffers ONCE (exact 0-diff).
                zg = _dualize(gargs, outs=tuple(range(20, 28)))
                zg_tup = tuple(zg)

                def _eval_and_contract():
                    for out_idx in range(20, 28):
                        zg[out_idx].fill(0)
                    fn(gg, gb, zg_tup)
                    return sum((ybar[j] * zg[j].imag).sum(axis=2) for j in ybar)      # (col, lev)

                for par in (0, 1):
                    zg[2].imag[:, par::2] = 1.0
                    s = _eval_and_contract()
                    zg[2].imag[:, par::2] = 0.0
                    own = (kk % 2) == par
                    xb_plev[:, :L] += cp.where(own[None, :], s, 0.0)
                    xb_plev[:, 1:L + 1] += cp.where(own[None, :], 0.0, s)
                for j in (3, 4, 5):
                    zg[j].imag[...] = 1.0
                    xb[j] += _eval_and_contract()
                    zg[j].imag[...] = 0.0
                for ii in range(15):
                    zg[6].imag[:, :, ii] = 1.0
                    xb_af[:, :, ii] = _eval_and_contract()
                    zg[6].imag[:, :, ii] = 0.0
                extra["af"] = xb_af
                tv_bar = xb[4].T
                q = cc["q"]
                t_lay = _rad_prep_only(rad, cc, call["ts"])["t_lay"]   # the forward's own layer temperature
                extra["q"] = tv_bar * t_lay * CON_FVIRT
                return {"p_lev": cp.ascontiguousarray(xb_plev.T), "p_lay": cp.ascontiguousarray(xb[3].T),
                        "t_lay": cp.ascontiguousarray(tv_bar * (1.0 + CON_FVIRT * q)),
                        "relhum": cp.ascontiguousarray(xb[5].T)}
            _, grads = T.adjoint(tad, cc, call["ts"], call["cells"], call["nmesh"], seeds, aer=call["aer"],
                                 cw_seeds_fn=cw_seeds)
            tad._reset_ad()
            # merra2_vinterp's adjoint (pointwise in the layer pressure)
            zv = _dualize(vargs, {0: cp.ones_like(vargs[0])}, outs=(5,))
            m.get_function("merra2_vinterp")(vg, vb, tuple(zv))
            prsl_bar = (extra["af"] * zv[5].imag).sum(axis=2).T
            a("air_pressure")[:, sl] += grads["prsl"] + prsl_bar
            a("air_pressure_at_interface")[:, sl] += grads["prsi"]
            a("air_temperature")[:, sl] += grads["tgrs"]
            hold_none(cc, grads)
            for k, j in _TRACER_COLS:
                atr[j][:, sl] += grads[k]
            atr[0][:, sl] += extra["q"]
            if B.get(snap, "convective_cloud_condensate_mixing_ratio") is not None:
                a("convective_cloud_condensate_mixing_ratio")[:, sl] += grads["cnvw"]
            for k, n in RADII:
                a(n)[:, sl] += grads[k]
            a("surface_skin_temperature")[sl] += grads["tsfc"]
            semis_bar[sl] += grads["semis"]
            for jj, k in enumerate(_ALB_COLS):
                alb_bar[sl, jj] += grads[k]
        self._sfc_ad(snap, cap, {"semis": semis_bar, "semis_ice": emis_bar["semis_ice"], "sfcalb": alb_bar}, a)


TWINS = {"GFS_radiation": RadiationStep}
