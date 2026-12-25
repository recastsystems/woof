# SPDX-License-Identifier: Apache-2.0
"""GL2: Grell-Freitas-Li closes the heat of its column and hands each model layer what it booked for it.

Moist enthalpy cp T + Lv qv - Lf qi cannot be made inside a column. With rain that leaves as liquid, the scheme's rates must give

    sum(cp dT + Lv dqv) = Lf sum(dqi)

over its layers. The RRFS fork's scheme (GFL bf6a4b0, the text WRF v4.8.0 ships) misses it in three places, all one-sided:

1. Melting without freezing. dellah = dellah - xlf*melting*g/dp (module_cu_gfl_deep.F90:1759, 1848) cools the melting layer by the
   heat that melts all the precipitation formed as ice. The heat that froze it is only added to the updraft's own hco (:1170), and
   the updraft reaches the column as the divergence of a flux, whose sum is zero. The heat of freezing never arrives.
2. Condensate colder than 258 K is handed out as ice (MPAS/module_cu_gfl_mpas.F90, rqicuten) with the heat of a liquid. The
   microphysics later takes the heat of sublimation or melting out of the air. MPAS's own Grell-Freitas does the same
   (gf_plume_budget gives that heat under CU2).
3. The wind's lost energy is added as heat (module_cu_gfl_deep.F90:2582-2605, module_cu_gfl_sh.F90:1018-1040), but
   mpas_atmphys_todynamics.F gives the winds the tendencies of the two Tiedtke schemes only. No wind energy was lost.

It also cuts the column at the mean pressure of neighbouring levels (po_cup), so its lowest layer holds 4 to 5 % more air than the
model's, and weighs them with 9.81 m/s2 where MPAS has 9.80616; its rates close on its own layers and were added to the model's.

THE BREAKAGE THIS PREVENTS: on 1,300 raining columns of a real 120 km globe the scheme's column lost 28 W/m2 of 1,021, at worst
436 W/m2, and gave 0.24 % more rain than it took water.

:func:`close_column_heat` edits the transcription for 1 and 3: the freezing heat goes to the layers where the solid precipitation
forms, and the melting heat is scaled to the same total (the fork's profile drops a ratio of layer thicknesses, and has no melting at
all when no level lies inside its 3 K layer). Over a ground below freezing nothing melts and the freezing heat of the snow that
lands stays; what evaporates on the way takes its frozen share back.
:func:`woof.hex.mpasphys.gf_plume_budget.on_model_layers` does 2 and the layers, where the rates are published. WOOF-ArWen carries the same
closure as gf_closed_column (woof/core/gf_closed_column.py). Exact mode compiles the fork's text and launches nothing."""
from __future__ import annotations

from ..convection_water import FINDING as WATER

FINDING = "GL2"

_WIND_HEAT = " + ((fp * dts) * 9.81000041961669921875e+0f) / 1.004e+3f;"
_MELTING_LINE = "melting[((long long) k * stride_183 + offset_184) + (long long) i] = melting_layer["
#: The rain that evaporates below the cloud (module_cu_gfl_deep.F90, the loop of qevap) cools the air by the heat of a liquid. Over
#: frozen ground a share of it is snow: the freezing heat the melting profile left in the column, over the precipitation that lands.
_EVAPORATION = "(qevap[(long long) i + offset_3036] * elocp) / *dtime;"
_SUBLIMATION = "(qevap[(long long) i + offset_3036] * (elocp + snow * (3.33e+5f / 1.004e+3f))) / *dtime;"
_RAIN_LOOP = """                    int D_14917;

"""
_SNOW_SHARE = """                    GFReal snow = 0.0f;
                    if (p_liq_ice[((long long) *kts * stride_2866 + offset_2867) + (long long) i] < 1.0f)
                      {
                        GFReal lands = 0.0f;
                        for (k = *kts; k < *ktf; k = k + 1)
                          {
                            if (k > *kts) snow = snow - melting[((long long) k * stride_2796 + offset_2797) + (long long) i];
                            lands = lands + (pwo[((long long) k * stride_2942 + offset_2943) + (long long) i] + edto[(long long) i + offset_2502] * pwdo[((long long) k * stride_2924 + offset_2925) + (long long) i]);
                          }
                        snow = snow > 0.0f && lands > 0.0f ? gf_min (snow / lands, 1.0f) : 0.0f;
                      }
"""

_FREEZING = r"""
            // GL2 (hexcore.mpasphys.rrfs.gfl_closed_column): melting less freezing, both of the same mass.
            for (i = *its; i <= *itf; i = i + 1)
              {
                if (ierr[(long long) i + offset_177] != 0) continue;
                GFReal frozen = 0.0f;
                GFReal melted = 0.0f;
                for (k = *kts; k < *ktf; k = k + 1)
                  frozen = frozen + pwo_solid_phase[((long long) k * stride_232 + offset_233) + (long long) i];
                for (k = *kts + 1; k < *ktf; k = k + 1)
                  melted = melted + melting[((long long) k * stride_183 + offset_184) + (long long) i];
                // No level inside the 3 K melting layer over a warm ground: melt in the topmost warm layer.
                if (!(melted > 0.0f) && !(p_liq_ice[((long long) *kts * stride_197 + offset_198) + (long long) i] < 1.0f))
                  {
                    int warm = *kts + 1;
                    while (warm + 1 < *ktf && !(p_liq_ice[((long long) (warm + 1) * stride_197 + offset_198) + (long long) i] < 1.0f))
                      warm = warm + 1;
                    melted = 1.0f;
                    melting[((long long) warm * stride_183 + offset_184) + (long long) i] = 1.0f;
                  }
                // Over frozen ground nothing melts.  What the downdraft evaporates counts with the ice share of the level where it does, so
                // the frozen sum can be more than all that lands; no more than that keeps its heat.
                GFReal kept = 1.0f;
                if (!(melted > 0.0f) && frozen > 0.0f)
                  {
                    GFReal lands = 0.0f;
                    for (k = *kts; k < *ktf; k = k + 1)
                      lands = lands + (pwo[((long long) k * stride_218 + offset_219) + (long long) i] + edto[(long long) i + offset_173] * pwdo[((long long) k * stride_211 + offset_212) + (long long) i]);
                    if (lands < frozen) kept = lands > 0.0f ? lands / frozen : 0.0f;
                  }
                GFReal share = 0.0f;
                if (melted > 0.0f) share = frozen / melted;
                for (k = *kts + 1; k < *ktf; k = k + 1)
                  {
                    GFReal solid = pwo_solid_phase[((long long) k * stride_232 + offset_233) + (long long) i];
                    if (k == *kts + 1) solid = solid + pwo_solid_phase[((long long) *kts * stride_232 + offset_233) + (long long) i];
                    melting[((long long) k * stride_183 + offset_184) + (long long) i] = melting[((long long) k * stride_183 + offset_184) + (long long) i] * share - solid * kept;
                  }
              }
"""


def close_column_heat(scheme: str) -> str:
    """The transcription with its column heat closed; every anchor must be there exactly as often as expected."""
    if scheme.count(_WIND_HEAT) != 2:
        raise RuntimeError("cu_gfl_bf6a4b0: the two wind-heat statements are not where GL2 expects them")
    scheme = scheme.replace(_WIND_HEAT, ";")
    if scheme.count(_EVAPORATION) != 1 or scheme.count(_RAIN_LOOP) != 1:
        raise RuntimeError("cu_gfl_bf6a4b0: the evaporation below the cloud is not where GL2 expects it")
    scheme = scheme.replace(_EVAPORATION, _SUBLIMATION).replace(_RAIN_LOOP, _RAIN_LOOP + _SNOW_SHARE)
    if scheme.count(_MELTING_LINE) != 1:
        raise RuntimeError("cu_gfl_bf6a4b0: the melting profile is not where GL2 expects it")
    end = scheme.index("L_46:;", scheme.index(_MELTING_LINE)) + len("L_46:;")
    return scheme[:end] + _FREEZING + scheme[end:]


def requested(call) -> tuple[str, ...]:
    """The corrections of this launch that change the compiled text: GL2 here, WB6 in convection_water."""
    return tuple(name for name in (FINDING, WATER) if name in tuple(getattr(call, "corrections", ()) or ()))
