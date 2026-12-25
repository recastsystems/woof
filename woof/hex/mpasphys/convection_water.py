# SPDX-License-Identifier: Apache-2.0
"""WB6: a mass-flux scheme's water tendencies, per unit of its own moist air, handed to the dynamics per unit of dry air.

Every cumulus scheme of the MPAS suites moves water between layers of mass M = dp/g, with p the hydrostatic pressure MPAS
builds from rho_dry (1 + qv) (mpas_atmphys_interface.F), or M = rho_p dz with rho_p = rho_dry (1 + qv), which is the same
number, and its budget closes on that mass:

    sum_k M_k (dq_v + dq_c + dq_i + dq_r + dq_s)_k / dt + rain rate = 0.

The dynamics multiplies a mixing-ratio tendency by the dry layer mass Md = rho_dry dz = M / (1 + qv), which convection
does not change.  A change dq per unit of moist air is therefore dr = dq (1 + qv) per unit of dry air.  MPAS-A v8.4.2
and NOAA's RRFS fork add the scheme's number as it is:

* Grell-Freitas and GF-Li hand back dq/dt (cu_grell_freitas: rqvcuten = outqs + subq + outq): each tendency is short
  by the factor 1 + qv;
* Kain-Fritsch hands back dq/dt too, of vapour, cloud water, rain, cloud ice and snow (module_cu_kfeta.F:2281-2318:
  DQDT = (QG-Q0)/TIMEC), and closes its budget on EMS = DP*DXSQ/G with DP = rho_p*g*dz (F:574, 1291, 2194-2203): all five
  are short by the factor 1 + qv.  It works out new rates only for the columns whose cloud life has run out (cu_act_flag)
  and lets the others keep the rates of an earlier call, so only the columns of this call are rescaled
  (:func:`per_dry_air_packed`);
* New Tiedtke and the older Tiedtke hand back cloud water and ice the same way (cu_ntiedtke.F90 and module_cu_tiedtke.F:
  pqc = pqc + fliq*pcte*ztmst), and vapour as the change of q/(1-q) with the NEW q (pqv = zqp1/(1-zqp1)), which is
  dq/((1-q_old)(1-q_new)): too large by 1/(1-q_new).

The same mass is due on the way in.  Both Tiedtke schemes set their shallow convection so that the layer under cloud base
loses what the winds and the boundary layer supply, summed as M dq, and are handed MPAS's dr/dt (the older one also weighs
that sum against the evaporation at the ground to tell deep convection from shallow); the vapour supplied is Md dr = M dq, so
dq = dr / (1 + r) (:func:`supply_per_moist_air`).  On 223 real shallow columns the moist energy left under cloud base missed
the supply by 1.04 % (1.44 % above 12 g/kg) as MPAS hands it over, and by 0.11 % and 0.09 % with the factor.  It is one
factor and not the (1 + r)^2 of d(r/(1+r)): the closure is a budget of mass, and the squared form misses by 1.25 %.
Both generations of Grell-Freitas set the strength of one of their shallow clouds, and Grell-Freitas-Li that of its mid-level
cloud, from the same budget: M (cp dT + Lv dr) of the boundary layer, summed under cloud base, over what a unit of plume takes
out there.  The heat is a change of the air itself; the vapour is Md dr, so its term takes the same 1 / (1 + r)
(:func:`plume_supply_per_moist_air`, in the scheme's own text).  The forced profiles stay mixing ratios.

THE BREAKAGE THIS PREVENTS: the column's water and the rain gauge part by 1 to 2 % of the convective rain (more vapour
taken than rained out with the two Tiedtke schemes, less with Kain-Fritsch and the two Grell-Freitas schemes).  Heating and
winds are not touched: they are changes of the air itself, whatever mass it is counted by.
The arithmetic is applied once to each scheme call's own output, after the call; held tendencies between two calls of a
convection interval are the corrected ones."""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import numpy as np

FINDING = "WB6"
CORRECTIONS = (FINDING,)
SOURCE = r'''
extern "C" __global__ void convection_water_per_dry_air(int n, int nz, int new_dry_share, float dt,
    const float* __restrict__ qv, long long qk, long long qc,
    float* __restrict__ rqv, long long vk, long long vc,
    float* __restrict__ rql, long long lk, long long lc,
    float* __restrict__ rqi, long long ik, long long ic)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)n * nz) return;
    const long long c = at % n, k = at / n;
    const float q = fmaxf(qv[k * qk + c * qc], 0.0f), frame = 1.0f + q;
    float* v = rqv + k * vk + c * vc;
    // The Tiedtke schemes: (q_new/(1-q_new) - q)/dt back to (dq/dt)(1 + q) = rate/(1 + q + rate dt)
    *v = new_dry_share ? *v / (frame + *v * dt) : *v * frame;
    rql[k * lk + c * lc] *= frame;
    rqi[k * ik + c * ic] *= frame;
}

// Kain-Fritsch: rates (field, padded level, cell); a column it did not compute at this call keeps what it was handed then
extern "C" __global__ void convection_rates_per_dry_air(int n, int nz, int padded, int fields,
    const unsigned char* __restrict__ computed, const float* __restrict__ qv, float* __restrict__ rates)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)n * nz) return;
    const long long c = at % n, k = at / n;
    if (!computed[c]) return;
    const float frame = 1.0f + fmaxf(qv[at], 0.0f);
    for (int f = 0; f < fields; ++f) rates[((long long)f * padded + k) * n + c] *= frame;
}

extern "C" __global__ void convection_supply_per_moist_air(int n, int nz, const float* __restrict__ qv, long long qk,
    long long qc, float* __restrict__ supply, long long sk, long long sc)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)n * nz) return;
    const long long c = at % n, k = at / n;
    const float frame = 1.0f + fmaxf(qv[k * qk + c * qc], 0.0f);
    supply[k * sk + c * sc] /= frame;
}
'''


@lru_cache(maxsize=None)
def _module(device: int) -> Any:
    from .precip_window_v842 import compile_strict
    return compile_strict(SOURCE)


def per_dry_air(call: Any, tend: Any, qv: Any, n: int, nz: int, *, new_dry_share_dt: float | None = None) -> None:
    """Rescale rqvcuten, rqccuten and rqicuten in place when the run applies WB6; exact mode launches nothing.

    ``qv`` is the mixing ratio the scheme was handed, (level, cell) as the tendencies are.  ``new_dry_share_dt`` is the
    seconds a Tiedtke scheme's change was divided by (its vapour carries the new dry share); None for the others."""
    if FINDING not in tuple(getattr(call, "corrections", ()) or ()) or not n:
        return
    import cupy as cp
    arguments = [np.int32(n), np.int32(nz), np.int32(new_dry_share_dt is not None),
                 np.float32(new_dry_share_dt or 0.0)]
    for field in (qv, *(tend[name] for name in ("rqvcuten", "rqccuten", "rqicuten"))):
        if field.dtype != np.float32:
            raise TypeError("the convective water tendencies are binary32")
        arguments.extend((field, np.int64(field.strides[0] // 4), np.int64(field.strides[1] // 4)))
    _module(cp.cuda.runtime.getDevice()).get_function("convection_water_per_dry_air")(
        ((n * nz + 127) // 128,), (128,), tuple(arguments))


def per_dry_air_packed(call: Any, rates: Any, qv: Any, computed: Any) -> None:
    """Rescale Kain-Fritsch's water rates in place, the columns of this call only, when the run applies WB6.

    ``rates`` is (field, level + 1, cell), ``qv`` (level + 1, cell), both contiguous binary32 with one unused level on top;
    ``computed`` is the scheme's cu_act_flag, one byte a cell."""
    if FINDING not in tuple(getattr(call, "corrections", ()) or ()) or not computed.size:
        return
    import cupy as cp
    fields, padded, n = rates.shape
    for field, shape, kind in ((rates, (fields, padded, n), np.float32), (qv, (padded, n), np.float32),
                               (computed, (n,), np.uint8)):
        if field.dtype != kind or field.shape != shape or not field.flags.c_contiguous:
            raise TypeError("the packed convective rates, their mixing ratio and the column flags are contiguous arrays")
    _module(cp.cuda.runtime.getDevice()).get_function("convection_rates_per_dry_air")(
        ((n * (padded - 1) + 127) // 128,), (128,),
        (np.int32(n), np.int32(padded - 1), np.int32(padded), np.int32(fields), computed, qv, rates))


_AT = r"\[\(\(long long\) k \* stride_\d+ \+ offset_\d+\) \+ \(long long\) i\]"
_BOUNDARY_LAYER_HEAT = re.compile(rf"(?P<head>\bdhdt{_AT} = \(\*cp \* rthblten\[[^;]*?\]\) \* pi\[[^;]*?\] \+ \*xlv \* )"
                                  r"(?P<vapour>rqvblten\[[^;]*?\]);")


def plume_supply_per_moist_air(source: str, where: str) -> str:
    """The lowered text of a Grell-Freitas driver with the vapour of its boundary-layer supply on the scheme's layer mass.

    THE BREAKAGE THIS PREVENTS: the boundary-layer closure takes 1 to 2 % more moist energy from the air under cloud base than
    the boundary layer gave it, on the vapour's share of the supply."""
    found, humidity = _BOUNDARY_LAYER_HEAT.findall(source), set(re.findall(rf"\bq2d{_AT}", source))
    if len(found) != 1 or len(humidity) != 1:
        raise RuntimeError(f"{where}: the boundary layer's supply is not where {FINDING} expects it")
    return _BOUNDARY_LAYER_HEAT.sub(lambda m: f"{m['head']}({m['vapour']} / (1.0f + {next(iter(humidity))}));", source)


def supply_per_moist_air(corrections: Any, supply: Any, qv: Any) -> None:
    """Put a Tiedtke scheme's vapour supply on its own layer mass, dq = dr/(1+r), in place when the run applies WB6."""
    if FINDING not in tuple(corrections or ()) or not supply.size:
        return
    import cupy as cp
    nz, n = supply.shape
    arguments = [np.int32(n), np.int32(nz)]
    for field in (qv, supply):
        if field.dtype != np.float32 or field.shape != supply.shape:
            raise TypeError("the vapour supply and the mixing ratio are binary32 (level, cell) arrays of one shape")
        arguments.extend((field, np.int64(field.strides[0] // 4), np.int64(field.strides[1] // 4)))
    _module(cp.cuda.runtime.getDevice()).get_function("convection_supply_per_moist_air")(
        ((n * nz + 127) // 128,), (128,), tuple(arguments))
