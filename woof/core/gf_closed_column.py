"""The column heat of Grell-Freitas-Li, closed (``gf_closed_column``, correct-mode GF1; exact mode and strict numerics keep
WRF v4.8.0's words).

Moist enthalpy ``cp T + Lv qv - Lf qi`` cannot be made inside a column, so the scheme's own layer masses must give

    sum(cp dT + Lv dqv) = Lf sum(dqi)            (all rates; rain leaves the column as liquid)

WRF v4.8.0 (phys/GFL 873b414) misses it in three places, each one-sided:

1. Melting without freezing. ``dellah = dellah - xlf*melting*g/dp`` (module_cu_gfl_deep.F90:1759, 1848) cools the melting
   layer by the heat that melts all the precipitation formed as ice. The heat that froze it is only added to the updraft's
   own ``hco`` (:1170), and the updraft reaches the column as the divergence of a flux, whose sum is zero. The heat of
   freezing never arrives.
2. ``rqicuten`` (module_cu_gfl_wrf.F90:723-725) hands condensate colder than 258 K out as ice, with the heat of a liquid.
   The microphysics later takes the heat of sublimation or melting out of the air.
3. The wind's lost energy is added as heat (module_cu_gfl_deep.F90:2582-2605, module_cu_gfl_sh.F90:1018-1040), but
   neither WRF's phy_cu_ten (module_physics_addtendc.F, CASE GDSCHEME, G3SCHEME, GFLSCHEME) nor this engine gives the
   scheme's wind tendencies to the wind. No wind energy was lost.

The closure that lets shallow convection carry away what the boundary layer brings (blqe) sums ``cp dT + Lv dr`` over dp/g, the
moist air, while the boundary layer gives ``dr`` per dry air: 1/(1+r) of it reaches the layer, about 1 % less in humid air. The
same line stands in kernels/gf.cu and kernels/g3.cu.

:func:`close_column_heat` edits the text of the pinned transcription for 1 and 3: the freezing heat goes to the layers where
the solid precipitation forms, and the melting heat is scaled to the same total (WRF's profile drops a factor of the ratio of
layer thicknesses, and has no melting at all when no level lies inside its 3 K layer). Over a ground below freezing nothing
melts and the freezing heat of the snow that lands stays; what evaporates on the way takes its frozen share back. :func:`ice_heat` is 2, applied where the rates are published.

Both generations also cut the column at the mean pressure of neighbouring levels (``po_cup``), not at the model's layer
faces: the scheme's lowest layer holds 4 to 5 % more air than the model's. Its rates close on its own layers and were added
to the model's. :func:`onto_model_layers` hands each layer the same heat and water, not the same rate.
"""

from __future__ import annotations

#: The scheme's own latent heat of freezing (module_cu_gfl_deep.F90:50), J/kg.
XLF = 3.33e5

_AT = "[(((long long) j * stride_983 + offset_984) + (long long) k * stride_980) + (long long) i]"
_VAPOUR_SUPPLY = f" + *xlv * rqvblten{_AT};"
_SUPPLY_PER_MOIST_AIR = (f" + *xlv * (rqvblten{_AT} / (1.0f + q2d[((long long) k * stride_830 + offset_831) + (long long) i]));")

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
            // Closed column heat (gpuwm/core/gf_closed_column.py): melting less freezing, both of the same mass.
            for (i = *its; i <= *itf; i = i + 1)
              {
                if (ierr[(long long) i + offset_177] != 0) continue;
                GFReal frozen = 0.0f;
                GFReal melted = 0.0f;
                for (k = *kts; k < *ktf; k = k + 1)
                  frozen = frozen + pwo_solid_phase[((long long) k * stride_232 + offset_233) + (long long) i];
                for (k = *kts + 1; k < *ktf; k = k + 1)
                  melted = melted + melting[((long long) k * stride_183 + offset_184) + (long long) i];
                // No level inside WRF's 3 K melting layer over a warm ground: melt in the topmost warm layer.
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
    """The pinned transcription with its column heat closed; every anchor must be there exactly as often as expected."""
    if scheme.count(_WIND_HEAT) != 2:
        raise ValueError("GFL wind-heat statements moved: the closed column heat has to be placed again")
    scheme = scheme.replace(_WIND_HEAT, ";")
    if scheme.count(_EVAPORATION) != 1 or scheme.count(_RAIN_LOOP) != 1:
        raise ValueError("GFL evaporation below the cloud moved: the closed column heat has to be placed again")
    if scheme.count(_VAPOUR_SUPPLY) != 1:
        raise ValueError("GFL boundary-layer supply moved: the closed column has to be placed again")
    scheme = scheme.replace(_VAPOUR_SUPPLY, _SUPPLY_PER_MOIST_AIR)
    scheme = scheme.replace(_EVAPORATION, _SUBLIMATION).replace(_RAIN_LOOP, _RAIN_LOOP + _SNOW_SHARE)
    at = scheme.find(_MELTING_LINE)
    if at < 0 or scheme.find(_MELTING_LINE, at + 1) >= 0:
        raise ValueError("GFL melting profile moved: the closed column heat has to be placed again")
    end = scheme.index("L_46:;", at) + len("L_46:;")
    return scheme[:end] + _FREEZING + scheme[end:]


def ice_heat(rthcuten, rqicuten, exner):
    """``rthcuten`` with the heat that freezes the condensate handed out as ice."""
    from woof.core.constants import CP
    import numpy as np
    return rthcuten + rqicuten * np.float32(XLF / CP) / exner


def onto_model_layers(rates, pressure, p_interface, half_first_layer=False):
    """The rates times (scheme layer mass / model layer mass), so each layer receives what the scheme booked for it.

    Grell-Freitas's lowest layer starts at the surface (module_cu_gf_deep.F:2364). With ``half_first_layer`` it starts
    halfway between the surface and the first level, as in Grell-Devenyi (module_cu_gd.F:2568) and Grell 3D
    (module_cu_g3.F:3011).
    """
    import cupy as cp
    foot = 0.5 * (p_interface[:1] + pressure[:1]) if half_first_layer else p_interface[:1]
    edges = cp.concatenate([foot, 0.5 * (pressure[1:] + pressure[:-1]), pressure[-1:]])
    share = (edges[:-1] - edges[1:]) / (p_interface[:-1] - p_interface[1:])
    return tuple(None if rate is None else rate * share for rate in rates)


def closes_column(cfg) -> bool:
    """The run's ``gf_closed_column`` (correct-mode GF1); strict numerics keeps WRF's own words."""
    from woof.core.gf import wrf_publication
    return bool(getattr(cfg, "gf_closed_column", False)) and not wrf_publication()
