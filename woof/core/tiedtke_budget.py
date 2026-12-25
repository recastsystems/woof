"""Correct mode, finding TK1 (RunConfig.tiedtke_closed_budget): the original Tiedtke rains what it takes from the column.

module_cu_tiedtke.F books each layer by the fluxes through its two faces (cudtdq), so its water closes on dp/g wherever the
rain at the ground is the sum of what formed (pdmfup) and what evaporated (pdmfdp, negative) above it.  Four statements of
cuflx, one of cudtdq and one of tiecnv break that; WRF, MPAS-A and NOAA's fork carry the same text:

* the downdraft's evaporation is worked out with the first guess of the cloud and scaled with the mass flux afterwards, so
  it can take more rain than the final cloud makes; the rain that would then be negative is set to zero, and the
  difference is water made from nothing.  Here a downdraft evaporates no more than falls into and forms in the layer;
* rain is used up in a layer while snow falls through it, or the other way round, and the phase that went negative is set
  to zero.  Here the other phase supplies the rest, with its heat of fusion;
* rain and snow are both cut by the evaporation under cloud base, but the snow by a share of the already reduced rain.
  Here both are cut by one share, and what is evaporated in the other phase's temperature range carries its heat of fusion;
* cloud water that the updraft carries from a layer above 273.16 K into one below it is counted as ice there, and the heat
  its freezing gives off is taken from the layer in place of being given to it: the latent heat of the layer is applied to
  the water that comes in at its lower face.  Here the water comes in with the latent heat of the layer it left.

THE BREAKAGE THIS PREVENTS: on 27,308 real columns of a 120 km globe the scheme rained 3.5 % more water than the columns
lost, all of it in 64 of the 1,512 with deep convection, and the freezing of its cloud water cooled the deep columns by
2.2 W/m2 on average, 120 W/m2 at worst, where it should have warmed them (the latent heat of their rain is 40 W/m2).
Water, rain and heat then close to rounding.

The transcription (kernels/tiedtke_routines.cuh) stays WRF's word for word; the statements are replaced in the composed
source of the one unit a run with the key compiles.  woof hex carries the same replacements (mpasphys/tiedtke_budget.py)."""
from __future__ import annotations

import re
import threading

_RAIN_FORMED = "                prain(jl) = tk_add(prain(jl), pdmfup(jl, jk)); TK_TRACE(@, prain(jl));\n"
_LIMIT = """                {   // TK1: a downdraft evaporates no more than falls into this layer and forms in it
                    const float falls = (prfl(jl) + psfl(jl)) + pdmfup(jl, jk);
                    if (pdmfdp(jl, jk) < -falls) pdmfdp(jl, jk) = tk_min(-falls, 0.f);
                }
"""
_COLD = ("                    psfl(jl) = tk_add(tk_add(psfl(jl), pdmfup(jl, jk)), pdmfdp(jl, jk)); TK_TRACE(@, psfl(jl));\n"
         "                // F:@\n                }\n")
_OTHER_PHASE = """                // TK1: a phase that is used up is supplied by the other, with its heat of fusion
                if (prfl(jl) < 0.f) {
                    const float moved = tk_min(-prfl(jl), tk_max(psfl(jl), 0.f));
                    prfl(jl) += moved; psfl(jl) -= moved; pdpmel(jl, jk) += moved;
                } else if (psfl(jl) < 0.f) {
                    const float moved = tk_min(-psfl(jl), prfl(jl));
                    psfl(jl) += moved; prfl(jl) -= moved; pdpmel(jl, jk) -= moved;
                }
"""
_CUT = "                pdmfup(jl, jk) = tk_add(pdmfup(jl, jk), zdrfl); TK_TRACE(@, pdmfup(jl, jk));\n"
_CUT_HEAT = """                {   // TK1: rain and snow are cut by one share; the phase that is not the layer's brings its heat of fusion
                    const float snow = psfl(jl) / tk_max(1.e-20f, prfl(jl) + psfl(jl));
                    pdpmel(jl, jk) -= zdrfl * (pten(jl, jk) > tk_tmelt ? snow : snow - 1.f);
                }
"""
_SHARE_AT = "        zdpevap = tk_sub(zpsubcl(jl), tk_add(prfl(jl), psfl(jl))); TK_TRACE(@, zdpevap);\n"
_SHARE = "        const float tk1_total = tk_max(1.e-20f, prfl(jl) + psfl(jl));\n"
_SNOW = ("        psfl(jl) = tk_add(psfl(jl), tk_mul(tk_mul(zdpevap, psfl(jl)), tk_div(1.f, tk_max(1.e-20f, "
         "tk_add(prfl(jl), psfl(jl)))))); TK_TRACE(@, psfl(jl));\n")
_SNOW_CUT = "        psfl(jl) = psfl(jl) + zdpevap * psfl(jl) / tk1_total;\n"
_HEAT = ("tk_mul(zalv, tk_sub(tk_sub(tk_sub(pmful(jl, (jk + 1)), pmful(jl, jk)), pldfd), "
         "tk_add(pdmfup(jl, jk), pdmfdp(jl, jk))))")
_HEAT_IN = ("(((pten(jl, (jk + 1)) > tk_tmelt ? tk_alv : tk_als) * pmful(jl, (jk + 1)) - zalv * pmful(jl, jk))"
            " - zalv * (pldfd + (pdmfup(jl, jk) + pdmfdp(jl, jk))))")
_DETRAINED = ("                    ptte(j, k) = tk_sub(ptte(j, k), tk_mul(tk_mul(tk_mul(zalf, tk_rcpd), fliq), "
              "pcte(j, k))); TK_TRACE(@, ptte(j, k));\n")
_DETRAINED_HEAT = """                    // TK1: cudtdq condensed it with the latent heat of the layer's temperature before convection
                    ptte(j, k) += (pt(j, k) > tk_tmelt ? tk_alf * fice : -(tk_alf * fliq)) * tk_rcpd * pcte(j, k);
"""

#: ``(WRF's statement, what the closed budget puts there)``; ``@`` is the line number of module_cu_tiedtke.F.
STATEMENTS = ((_RAIN_FORMED, "{}" + _LIMIT), (_COLD, "{}" + _OTHER_PHASE), (_CUT, "{}" + _CUT_HEAT),
              (_SHARE_AT, "{}" + _SHARE), (_SNOW, _SNOW_CUT), (_HEAT, _HEAT_IN), (_DETRAINED, _DETRAINED_HEAT))

#: The entry of the compile manifest and of the compile notice this unit is known by.
TIER = "tiedtke[TK1]"
_MODULES: dict = {}
_LOCK = threading.Lock()


def corrected(source: str) -> str:
    """The composed unit with its rain, snow and heat booked as above; refuses a text whose statements moved."""
    for statement, replacement in STATEMENTS:
        pattern = re.compile(re.escape(statement).replace("@", "[0-9]+"))
        found = pattern.findall(source)
        if len(found) != 1:
            raise ValueError(f"cu6's closed budget expects this statement once in the unit and found it {len(found)} times: "
                             f"{statement.strip()[:90]}")
        source = source.replace(found[0], replacement.replace("{}", found[0], 1), 1)
    return source


def unit_source(fast: bool) -> str:
    """What a run with the key compiles: the ordinary unit, or its fast form (woof.core.physics_fast), corrected."""
    if fast:
        from woof.core import physics_fast
        return corrected(physics_fast.unit_source("tiedtke", (("TIEDTKE_FAST_MATH", 1),)))
    from woof.core import kernels
    return corrected(kernels.module_source("tiedtke"))


def get_kernel(fast: bool):
    """``tiedtke_column`` with the closed budget, compiled once a card with the ordinary unit's own options."""
    import cupy as cp
    from woof.core import kernels
    key = (int(cp.cuda.Device().id), bool(fast))
    module = _MODULES.get(key)
    if module is None:
        with _LOCK:
            module = _MODULES.get(key)
            if module is None:
                from woof.certify.kernel_manifest import record_module
                from woof.kernel_compile_notice import observe_module_compile
                source, options = unit_source(fast), tuple(kernels.module_options("tiedtke"))
                name = f"{kernels.MODULE_KEY_ROOT}:{TIER}" + (":physics_fast" if fast else "")
                with observe_module_compile(name):
                    module = cp.RawModule(code=source, options=options)
                    module.compile()
                record_module(name, source=source, options=options, module=module)
                _MODULES[key] = module
    return module.get_function("tiedtke_column")
