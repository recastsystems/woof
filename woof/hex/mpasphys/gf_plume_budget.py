# SPDX-License-Identifier: Apache-2.0
"""WB7: MPAS's Grell-Freitas moves water and heat between layers and makes none.

A mass-flux scheme changes a layer by what its plumes carry through the layer's two faces and by the air that sinks or
rises to replace them.  With zu, zd the plumes' mass at cloud level k (the face below layer k), h and q what the plume
holds there, E the downdraft's share, and rain formed (pw > 0) or evaporated (pwd < 0) at level k,

    layer k gains  g/dp { zu_k q_k - zu_k+1 q_k+1 - pw_k+1  +  E (zd_k+1 qd_k+1 - zd_k qd_k - pwd_k)
                          + (zu_k+1 - E zd_k+1) qe_k+1 - (zu_k - E zd_k) qe_k },

no plume term at the ground, and the same with moist static energy h and no rain terms.  Over the column the faces
cancel: water taken = rain, heat gained = latent heat of the rain.

module_cu_gf.mpas.F (MPAS-A v8.4.2) writes the same budget as entrainment and detrainment.  That form equals the one
above only where the plume's own content follows from what it entrained, and it does not

* below cloud base, where the updraft is given the richest air under the source level plus the surface layer's excess
  (hkbo, qkbo) while each layer is charged with its own mean air (- entup*qo), and the lowest layer with nothing at all;
* where rain falls out below cloud base, in the cloud water detrained at cloud base (shallow), in the layers the
  downdraft moistens by evaporating rain, and at the downdraft's start, which leaves with saturated air (heso_cup) and
  is charged for the layer's own (heo_cup).

THE BREAKAGE THIS PREVENTS: shallow convection, which gives no rain, made 0.11 mm/h of water and 57 W/m2 of heat in the
columns where it ran, 0.44 to 0.47 mm a day averaged over 13,654 real columns; deep
convection made 30 to 51 W/m2, and its water was off by up to 0.65 mm/h either way.  With the faces the same columns
close to rounding.  Exact mode compiles MPAS's text unchanged.

The scheme's authors write the budget at the faces in their later versions (WRF v4.7.1 module_cu_gf_deep.F:1456-1490,
module_cu_gf_sh.F:697-717).

The scheme's layers lie between the middles of the model's pressures, its first one 12 % deeper than the model's:
:func:`on_model_layers` hands the change of each scheme layer to the mass of the model's.  Grell-Freitas-Li uses the same
function under GL2 and has it give the heat of fusion of the ice it hands out; Grell-Freitas's own text does that under CU2."""
from __future__ import annotations

from functools import lru_cache
import re
from typing import Any

import numpy as np

FINDING = "WB7"
ICE_FINDING = "CU2"
#: Heat of fusion Grell-Freitas-Li melts with, J/kg (module_cu_gfl_deep.F90:50): GL2 gives its ice this heat.
XLF = 3.33e5

#: array -> (stride, offset) of the lowered text's Fortran dope words in cup_gf_sh and cup_gf.
_SHALLOW = dict(zuo=(610, 611), hco=(136, 137), qco=(306, 307), heo_cup=(164, 165), qo_cup=(352, 353),
                po_cup=(281, 282), dellah=(52, 53), dellaq=(59, 60), dellaqc=(66, 67), dsubt=(101, 102), dsubq=(94, 95),
                ktop=(233,), ierr=(205,))
_DEEP = dict(zuo=(3172, 3173), hco=(2452, 2453), qco=(2737, 2738), pwo=(2700, 2701), zdo=(3132, 3133),
             hcdo=(2445, 2446), qrcdo=(2786, 2787), pwdo=(2689, 2690), heo_cup=(2480, 2481), qo_cup=(2779, 2780),
             po_cup=(2653, 2654), dellah=(2309, 2310), dellaq=(2316, 2317), dellaqc=(2332, 2333), dsubt=(2378, 2379),
             dsubq=(2371, 2372), ktop=(2573,), ierr=(2521,), jmin=(2537,), edto=(2399,))


def _text(template: str, names: dict[str, tuple[int, ...]]) -> str:
    """``name@k@`` or ``name@k+1@`` as the lowered text writes a level array, ``name@@`` a column word."""
    def put(match):
        name, level = match.group(1), match.group(2)
        at = names[name]
        if not level:
            return f"{name}[(long long) i + offset_{at[0]}]"
        level = level if level == "k" or level.isdigit() else f"({level.replace('+', ' + ')})"
        return f"{name}[((long long) {level} * stride_{at[0]} + offset_{at[1]}) + (long long) i]"
    return re.sub(r"(\w+)@([k+\d]*)@", put, template)


_LOOP = """      for (i = *its; i <= *itf; ++i)
        if (ierr@@ == 0)
          for (k = 1; k < ktop@@; ++k)
            {
              const GFReal wb7_scale = *g / ((po_cup@k@ - po_cup@k+1@) * 1.0e+2f);
%s            }
"""

_SHALLOW_FACES = _text(_LOOP % """              GFReal wb7_h = -(zuo@k+1@ * hco@k+1@), wb7_q = -(zuo@k+1@ * qco@k+1@);
              if (k > 1)
                {
                  wb7_h = zuo@k@ * hco@k@ + wb7_h;
                  wb7_q = zuo@k@ * qco@k@ + wb7_q;
                }
              else
                {
                  dsubt@k@ = zuo@k+1@ * heo_cup@k+1@ * wb7_scale;
                  dsubq@k@ = zuo@k+1@ * qo_cup@k+1@ * wb7_scale;
                }
              dellah@k@ = wb7_h * wb7_scale;
              dellaq@k@ = wb7_q * wb7_scale - dellaqc@k@;
""", _SHALLOW)

_DEEP_FACES = _text(_LOOP % """              const GFReal wb7_e = edto@@;
              GFReal wb7_h = -(zuo@k+1@ * hco@k+1@), wb7_q = -(zuo@k+1@ * qco@k+1@) - pwo@k+1@;
              GFReal wb7_dh = zdo@k+1@ * (hcdo@k+1@ - heo_cup@k+1@), wb7_dq = zdo@k+1@ * (qrcdo@k+1@ - qo_cup@k+1@);
              if (k >= jmin@@)
                wb7_dh = wb7_dq = 0.0f;
              if (k <= jmin@@)
                wb7_dq = wb7_dq - pwdo@k@;
              if (k > 1)
                {
                  wb7_h = zuo@k@ * hco@k@ + wb7_h;
                  wb7_q = zuo@k@ * qco@k@ + wb7_q;
                  if (k <= jmin@@)
                    {
                      wb7_dh = wb7_dh - zdo@k@ * (hcdo@k@ - heo_cup@k@);
                      wb7_dq = wb7_dq - zdo@k@ * (qrcdo@k@ - qo_cup@k@);
                    }
                }
              else
                {
                  dsubt@k@ = zuo@k+1@ * heo_cup@k+1@ * wb7_scale;
                  dsubq@k@ = zuo@k+1@ * qo_cup@k+1@ * wb7_scale;
                }
              dellah@k@ = (wb7_h + wb7_e * wb7_dh) * wb7_scale;
              dellaq@k@ = (wb7_q + wb7_e * wb7_dq) * wb7_scale - dellaqc@k@;
""", _DEEP)

_SHALLOW_AT = "      mbdt = 3.000000142492353916168212890625e-4f;\n"
_DEEP_AT = "              mbdt = mbdt_ens[0];\n"


def _from_the_lowest_layer(source: str) -> str:
    """cup_gf_sh's checks and final tendencies start at the lowest layer, which now has one."""
    top = source.index(_SHALLOW_AT)
    end = source.index("\n// MPAS module_cu_gf.mpas.F:", top)
    body = source[top:end]
    first = body.rindex("trash = 0.0f;", 0, body.rindex("trash = 0.0f;"))
    head, tail = body[:first], body[first:]
    if len(re.findall(r"\bk = 2;", tail)) != 4:
        raise RuntimeError("gf_mpas_v842: the four loops of the shallow part's final tendencies are not where WB7 expects them")
    return source[:top] + head + re.sub(r"\bk = 2;", "k = 1;", tail) + source[end:]


def corrected(source: str) -> str:
    """The lowered text of the scheme with the layers' budgets written at the plumes' faces."""
    from .driver_v842 import correct_source
    rows = {FINDING: ((_SHALLOW_AT, _SHALLOW_FACES + _SHALLOW_AT, 1), (_DEEP_AT, _DEEP_FACES + _DEEP_AT, 1))}
    return correct_source(_from_the_lowest_layer(source), rows, (FINDING,), "gf_mpas_v842")


#: CU2, the ice.  In air colder than 258 K the driver hands the cloud the plume leaves behind over as ice
#: (module_cu_gf.mpas.F: rqicuten = outqcs + outqc), but the scheme condensed all of it as water: the ice reaches the model
#: without its heat of fusion, and the microphysics takes that heat out of the air when it melts.  Corrected, the layer it
#: is left in warms by lfus / cp for it, with the microphysics' own lfus (module_mp_thompson.F: 2.834e6 - 2.5e6).
_at = "[(((long long) j * stride_%d + offset_%d) + (long long) k * stride_%d) + (long long) i]"
_ICE = "rqicuten" + _at % (3667, 3668, 3664)
_HEAT = "rthcuten" + _at % (3717, 3718, 3714)
_ICE_ROW = (_ICE + " = outqcs[((long long) k * stride_3486 + offset_3487) + (long long) i] + "
            "outqc[((long long) k * stride_3479 + offset_3480) + (long long) i] * cuten[(long long) i + offset_3288];")
_ICE_HEAT = (f"\n                                  {_HEAT} = {_HEAT} + (3.34e+5f / *cp) * {_ICE} / pi"
             + _at % (3551, 3552, 3548) + ";")


def with_heat_of_fusion(source: str) -> str:
    """The lowered text of the driver with the heat that freezes the cloud it leaves as ice."""
    from .driver_v842 import correct_source
    return correct_source(source, {ICE_FINDING: ((_ICE_ROW, _ICE_ROW + _ICE_HEAT, 1),)}, (ICE_FINDING,), "gf_mpas_v842")


SOURCE = r'''
extern "C" __global__ void gf_on_model_layers(int n, int nz, const float* __restrict__ p, long long pk, long long pc,
    const float* __restrict__ face, long long fk, long long fc,
    float* __restrict__ a, long long ak, long long ac, float* __restrict__ b, long long bk, long long bc,
    float* __restrict__ c, long long ck, long long cc, float* __restrict__ d, long long dk, long long dc,
    const float* __restrict__ pi, long long pik, long long pic, float fusion_over_cp, float gravity_ratio)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)n * (nz - 1)) return;
    const long long i = at % n, k = at / n;
    // cup_env_clev: the scheme's faces are the ground and the middles between the model's pressures
    const float low = k ? 0.5f * (p[(k - 1) * pk + i * pc] + p[k * pk + i * pc]) : face[i * fc];
    const float high = 0.5f * (p[k * pk + i * pc] + p[(k + 1) * pk + i * pc]);
    const float share = (low - high) / (face[k * fk + i * fc] - face[(k + 1) * fk + i * fc]) * gravity_ratio;
    a[k * ak + i * ac] = (a[k * ak + i * ac] + d[k * dk + i * dc] * fusion_over_cp / pi[k * pik + i * pic]) * share;
    b[k * bk + i * bc] *= share; c[k * ck + i * cc] *= share; d[k * dk + i * dc] *= share;
}
'''


@lru_cache(maxsize=None)
def _module(device: int) -> Any:
    from .precip_window_v842 import compile_strict
    return compile_strict(SOURCE)


def on_model_layers(call: Any, tend: Any, p: Any, faces: Any, n: int, nz: int, exner: Any = None, cp_air: float = 1004.5,
                    gravity: float = 9.80616, finding: str = FINDING,
                    ice_heat: float = 0.0) -> None:
    """Scale the scheme's rates in place from its own layers to the model's; exact mode launches nothing.

    ``p`` is the pressure the scheme was handed, ``faces`` the hydrostatic pressure of the model's nz + 1 faces, ``exner`` the
    factor between temperature and potential temperature, ``cp_air`` and ``gravity`` the scheme's own heat capacity of air and
    gravity: it weighs a layer dp/gravity and the model dp/9.80616.  ``ice_heat`` (J/kg) warms the layer that gets ice; it is
    zero for a scheme whose text gives that heat itself (CU2)."""
    if finding not in tuple(getattr(call, "corrections", ()) or ()) or not n:
        return
    import cupy as cp
    if faces.shape[0] < nz + 1:
        raise ValueError("the model's layers need the pressure of all nz + 1 faces")
    arguments = [np.int32(n), np.int32(nz)]
    for field in (p, faces, *(tend[name] for name in ("rthcuten", "rqvcuten", "rqccuten", "rqicuten"))):
        if field.dtype != np.float32:
            raise TypeError("the convective tendencies are binary32")
        arguments.extend((field, np.int64(field.strides[0] // 4), np.int64(field.strides[1] // 4)))
    if exner.dtype != np.float32:
        raise TypeError("the Exner function is binary32")
    arguments.extend((exner, np.int64(exner.strides[0] // 4), np.int64(exner.strides[1] // 4), np.float32(ice_heat / cp_air),
                      np.float32(9.80616 / gravity)))
    _module(cp.cuda.runtime.getDevice()).get_function("gf_on_model_layers")(
        ((n * nz + 127) // 128,), (128,), tuple(arguments))
