"""RP17; SW4 and LW2 on the RRFS route: cloud ice, snow and droplets keep the area their scheme gives them in RRTMG.

MPAS hands RRTMG the radii its microphysics computes (re_cloud, re_ice, re_snow) and RRTMG looks them up as they are.  Its
droplet table is laid out in a radius, its ice table (Fu 1996, ``extice3``/``absice3``) in the generalized effective size
Dge = 2/sqrt(3) * ice volume / projected area.  With r the radius of the solid ice (917 kg m-3) that has the particles'
mass and projected area, r = 3 volume/(4 area), Dge = 8/(3 sqrt 3) r = 1.54 r.  So cloud ice went in 1.54 times too thick.
Snow went in as spheres of solid ice of its own diameter, cut at 130 um with its mass reduced by (130/r)^2: a flake of
300 um came out six times too thin, one of 60 um nearly twice too thick.  WSM6's droplets are handed 1.82 times their radius.

One row per scheme holds what its three radii are.  :func:`convert` rewrites the radii and masses of one radiation call
before MPAS's own preparation reads them, so that kernel keeps its text; exact mode never calls it.  A size past the end of
the table takes the end and the mass that keeps the area.  A layer without a size of its own (MPAS's background radius,
or cloud from the boundary layer alone) takes the temperature table of the same wrapper, in Dge as its scheme-less branch does.
WOOF-ArWen has the same rows (woof.core.ice_size); tests/test_ice_size_v842.py holds the two together.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, NamedTuple

import numpy as np

#: The finding on the MPAS suites, and on the RRFS route's two radiation slots.
FINDING, FORK_SHORTWAVE, FORK_LONGWAVE = "RP17", "SW4", "LW2"

SOLID_ICE = 917.0
#: Dge of solid ice of radius r (Fu 1996, eq. 3.10 and 3.12: the area-equivalent sphere).
DGE_PER_RADIUS = 8.0 / (3.0 * math.sqrt(3.0))


class Sizes(NamedTuple):
    """r in terms of the handed radius: droplets, ice, snow (0: one size, ``flake``, whatever is handed)."""

    droplet: float
    ice: float
    snow: float
    background: float = 5.0          # an ice radius (um) up to here was never computed


#: Thompson's flakes weigh 0.069 D^2 kg and collect with the disc pi/4 D^2: one r at every size, um.
FLAKE_UM = 1.0e6 * 3.0 * 0.069 / (math.pi * SOLID_ICE)

#: Ice of 890 kg m-3, half of M3/M2.
THOMPSON = Sizes(1.0, 890.0 / SOLID_ICE, 0.0)
ROWS: Mapping[str, Sizes] = {
    "mp_thompson": THOMPSON,
    "mp_thompson_aerosols": THOMPSON,
    "mp_tempo": THOMPSON,
    # Ice: 3V/(4A) of bullet rosettes.  Snow: 0.5/slope of spheres of 100 kg m-3 whose half M3/M2 is 1.5/slope.  Droplets:
    # 1.5/slope with the slope of drops all of one size, 6^(1/3) times too large.
    "mp_wsm6": Sizes(6.0 ** (-1.0 / 3.0), 1.0, 3.0 * 100.0 / SOLID_ICE),
    # Half of M3/M2 of spheres: ice of 900 kg m-3, snow of 100.  10.01 um is both its smallest ice and its "no ice".
    "mp_nssl2m": Sizes(1.0, 900.0 / SOLID_ICE, 100.0 / SOLID_ICE, 10.02),
}

SOURCE = r"""
// hexcore/mpasphys/ice_size_v842.py.  x holds the radiation sounding: value (field f, column c, layer k) at f*fs + c*cs + k;
// field 1 is temperature, q cloud ice, q+1 snow, q+3, q+4, q+5 the radii of droplets, ice and snow (m).
extern "C" __global__ void hex_cloud_sizes(int nc, int nz, long long cs, long long fs, int q, float droplet, float ice, float snow,
    float flake, float background, const float* table, float* x) {
    long long i = (long long)blockIdx.x*blockDim.x + threadIdx.x;       // layers side by side, as they lie in memory
    if (i >= (long long)nc*nz) return;
    float* v = x + (i / nz)*cs + i % nz;
    float t = v[fs], *qi = v + q*fs, *qs = qi + fs, *rc = qs + 2*fs, *ri = rc + fs, *rs = ri + fs;
    if (*rc > 2.5e-6f) *rc = fmaxf(2.51e-6f, droplet * *rc);
    float um = *ri * 1.0e6f, size;
    if (um > background) size = ice * um;
    else {
        // MPAS module_ra_rrtmg_lw.F:12079-12084, the wrapper's own radius by temperature, in Dge (:12087).
        int j = (int)(t - 179.0f); j = j < 1 ? 1 : (j > 75 ? 75 : j);
        float w = t - (float)((int)t);
        size = 1.0315f * (table[j-1]*(1.0f - w) + table[j]*w);
    }
    if (size > 139.99f) { *qi *= 139.99f / size; size = 139.99f; }
    *ri = fmaxf(size, 5.01f) * 1.0e-6f;                      // above MPAS's mark of a layer without a size
    um = *rs * 1.0e6f;
    size = (snow > 0.0f && um > 10.1f) ? snow * um : flake;
    if (size > 129.99f) { *qs *= 129.99f / size; size = 129.99f; }
    if (size < 10.0f) { *qs *= 10.0f / fmaxf(size, 5.0f); size = 10.0f; }
    *rs = size * 1.0e-6f;
}
"""
#: The unit's strict options (woof.hex.numerics turns them into the run's); ``cuda_backend.aot_build`` ships it in the packs.
OPTIONS = ("-std=c++17", "--ftz=false", "--fmad=false", "--prec-div=true", "--prec-sqrt=true")
FILENAME = "hex_cloud_sizes.cu"

_MODULES: dict = {}


def active(call: Any, *findings: str) -> Sizes | None:
    """The row of the call's microphysics where one of ``findings`` is applied and the scheme's radii are read; else None."""
    if not set(findings) & set(getattr(call, "corrections", None) or ()):
        return None
    options = call.options
    scheme = str(options["config_microp_scheme"]).strip()
    return ROWS.get(scheme) if options["config_microp_re"] else None


def _kernel():
    import cupy as cp
    device = int(cp.cuda.Device().id)
    if device not in _MODULES:
        from woof import nvrtc_ptx_cache
        from woof.core.rrtmg_legacy_prep import _RETAB
        from woof.hex import numerics
        ptx, _ = nvrtc_ptx_cache.compile_using_nvrtc(SOURCE, numerics.options(OPTIONS), None, FILENAME)
        module = cp.cuda.function.Module()
        module.load(ptx.encode() if isinstance(ptx, str) else ptx)
        _MODULES[device] = module, cp.asarray(np.asarray(_RETAB, np.float32))
    module, table = _MODULES[device]
    return module.get_function("hex_cloud_sizes"), table


def convert(sizes: Sizes | None, sounding: Any, *, fields_first: bool) -> None:
    """Rewrite the ice and snow masses and the three radii of one call's packed sounding in place.

    ``sounding``: the longwave wrapper's (columns, 12, layers), or with ``fields_first`` the shortwave's
    (12, columns, layers), whose exner field stands before the vapour."""
    if sizes is None or not sounding.size:
        return
    kernel, table = _kernel()
    if fields_first:
        _, nc, nz = sounding.shape
        column, field, ice = nz, nc * nz, 6
    else:
        nc, count, nz = sounding.shape
        column, field, ice = count * nz, nz, 5
    f = np.float32
    kernel(((nc * nz + 255) // 256,), (256,),
           (np.int32(nc), np.int32(nz), np.int64(column), np.int64(field), np.int32(ice), f(sizes.droplet),
            f(DGE_PER_RADIUS * sizes.ice), f(DGE_PER_RADIUS * sizes.snow), f(DGE_PER_RADIUS * FLAKE_UM),
            f(sizes.background), table, sounding))
