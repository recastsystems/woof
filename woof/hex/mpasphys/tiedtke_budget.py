# SPDX-License-Identifier: Apache-2.0
"""TK1: the older Tiedtke scheme rains what it takes from the column, and warms the column by what that water gives off.

module_cu_tiedtke.F books each layer by the fluxes through its two faces (cudtdq), so its water closes on dp/g wherever the
rain at the ground is the sum of what formed (pdmfup) and what evaporated (pdmfdp, negative) above it.  Four statements of
cuflx and one of cudtdq break that:

* the downdraft's evaporation is worked out with the first guess of the cloud and scaled with the mass flux afterwards
  (cumastr 5.2), so it can take more rain than the final cloud makes; the rain that would then be negative is set to zero
  (F:2383-2384), and the difference is water made from nothing.  Here a downdraft evaporates no more than falls into and
  forms in the layer;
* rain is used up in a layer while snow falls through it, or the other way round, and the phase that went negative is set to
  zero (the same lines).  Here the other phase supplies the rest, with its heat of fusion;
* rain and snow are both cut by the evaporation under cloud base, but the snow by a share of the already reduced rain
  (F:2415-2417).  Here both are cut by one share, and what is evaporated in the other phase's temperature range carries its
  heat of fusion;
* cloud water that the updraft carries from a layer above 273.16 K into one below it is counted as ice there, and the heat
  its freezing gives off is taken from the layer in place of being given to it: the latent heat of the layer is applied to
  the water that comes in at its lower face (F:2490).  Here the water comes in with the latent heat of the layer it left.

THE BREAKAGE THIS PREVENTS: on 27,308 real columns of a 120 km globe the scheme rained 3.5 % more water than the columns
lost, all of it in 64 of the 1,512 with deep convection, and the freezing of its cloud water cooled the deep columns by
2.2 W/m2 on average, 120 W/m2 at worst, where it should have warmed them (the latent heat of their rain is 40 W/m2).
Water, rain and heat then close to rounding.  Exact mode compiles MPAS's text unchanged."""
from __future__ import annotations

FINDING = "TK1"

_RAIN_FORMED = "                prain(jl) = tk_add(prain(jl), pdmfup(jl, jk)); TK_TRACE(2365, prain(jl));\n"
_LIMIT = """                {   // TK1: a downdraft evaporates no more than falls into this layer and forms in it
                    const float falls = (prfl(jl) + psfl(jl)) + pdmfup(jl, jk);
                    if (pdmfdp(jl, jk) < -falls) pdmfdp(jl, jk) = tk_min(-falls, 0.f);
                }
"""
_COLD = "                    psfl(jl) = tk_add(tk_add(psfl(jl), pdmfup(jl, jk)), pdmfdp(jl, jk)); TK_TRACE(2376, psfl(jl));\n                // F:2377\n                }\n"
_OTHER_PHASE = """                // TK1: a phase that is used up is supplied by the other, with its heat of fusion
                if (prfl(jl) < 0.f) {
                    const float moved = tk_min(-prfl(jl), tk_max(psfl(jl), 0.f));
                    prfl(jl) += moved; psfl(jl) -= moved; pdpmel(jl, jk) += moved;
                } else if (psfl(jl) < 0.f) {
                    const float moved = tk_min(-psfl(jl), prfl(jl));
                    psfl(jl) += moved; prfl(jl) -= moved; pdpmel(jl, jk) -= moved;
                }
"""
_CUT = "                pdmfup(jl, jk) = tk_add(pdmfup(jl, jk), zdrfl); TK_TRACE(2407, pdmfup(jl, jk));\n"
_CUT_HEAT = """                {   // TK1: rain and snow are cut by one share; the phase that is not the layer's brings its heat of fusion
                    const float snow = psfl(jl) / tk_max(1.e-20f, prfl(jl) + psfl(jl));
                    pdpmel(jl, jk) -= zdrfl * (pten(jl, jk) > tk_tmelt ? snow : snow - 1.f);
                }
"""
_SHARE_AT = "        zdpevap = tk_sub(zpsubcl(jl), tk_add(prfl(jl), psfl(jl))); TK_TRACE(2414, zdpevap);\n"
_SHARE = "        const float tk1_total = tk_max(1.e-20f, prfl(jl) + psfl(jl));\n"
_SNOW = "        psfl(jl) = tk_add(psfl(jl), tk_mul(tk_mul(zdpevap, psfl(jl)), tk_div(1.f, tk_max(1.e-20f, tk_add(prfl(jl), psfl(jl)))))); TK_TRACE(2417, psfl(jl));\n"
_SNOW_CUT = "        psfl(jl) = psfl(jl) + zdpevap * psfl(jl) / tk1_total;\n"

_HEAT = "tk_mul(zalv, tk_sub(tk_sub(tk_sub(pmful(jl, (jk + 1)), pmful(jl, jk)), pldfd), tk_add(pdmfup(jl, jk), pdmfdp(jl, jk))))"
_HEAT_IN = ("(((pten(jl, (jk + 1)) > tk_tmelt ? tk_alv : tk_als) * pmful(jl, (jk + 1)) - zalv * pmful(jl, jk))"
            " - zalv * (pldfd + (pdmfup(jl, jk) + pdmfdp(jl, jk))))")

_DETRAINED = "                    ptte(j, k) = tk_sub(ptte(j, k), tk_mul(tk_mul(tk_mul(zalf, tk_rcpd), fliq), pcte(j, k))); TK_TRACE(671, ptte(j, k));\n"
_DETRAINED_HEAT = """                    // TK1: cudtdq condensed it with the latent heat of the layer's temperature before convection
                    ptte(j, k) += (pt(j, k) > tk_tmelt ? tk_alf * fice : -(tk_alf * fliq)) * tk_rcpd * pcte(j, k);
"""

SUBSTITUTIONS = {FINDING: ((_RAIN_FORMED, _RAIN_FORMED + _LIMIT, 1), (_COLD, _COLD + _OTHER_PHASE, 1),
                           (_CUT, _CUT + _CUT_HEAT, 1), (_SHARE_AT, _SHARE_AT + _SHARE, 1), (_SNOW, _SNOW_CUT, 1),
                           (_HEAT, _HEAT_IN, 1), (_DETRAINED, _DETRAINED_HEAT, 1))}


def corrected(source: str) -> str:
    """The scheme's text with its rain, snow and heat booked as above."""
    from .driver_v842 import correct_source
    return correct_source(source, SUBSTITUTIONS, (FINDING,), "tiedtke_v842")
