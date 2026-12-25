"""The heat of rain and snowfall is taken from a snow surface once (WRF's Noah takes it twice).

THE BREAKAGE THIS PREVENTS. Precipitation of rate P and heat capacity c reaches the ground at the air's temperature Ta and
leaves it at the surface's own, T1, so it brings c P (Ta - T1). The balance of a snow surface (SNOPAC, module_sf_noahlsm.F) is

    FDOWN - e s T1^4 - rch (T1 - TH2) - ETANRG - FLX2 - c P (T1 - Ta) - FLX3 = DF1 (T1 - STC1) / DTOT.

Noah solves it for T1 - Ta with the longwave made linear about Ta, and its factor RR = 1 + 4 e s Ta^3 / rch + c P / rch holds
the precipitation's term at the new temperature already (PENMAN). T12A then subtracts FLX1 = c P (T1 - Ta) again, at the step's
old temperature. With air 1.65 C warmer than the snow, 6 mm of rain an hour gave the snow 11.6 W/m2 too much, 0.12 mm of
melt an hour; with air 7 C warmer 50 W/m2. Snowfall colder than the pack cools it twice in the same way. NOPAC, the branch
without snow, takes the heat once: it has no FLX1 in its balance and forms FLX1 afterwards from the new temperature.

The cure is NOPAC's own order. FLX1 leaves T12A, and it is formed from the new T1 before the melting energy FLX3 and the
residual NOAHRES read it. Ordinary land, land ice and sea ice (three columns of noah.cu, two of the mosaic) have the same text.

The kernel files hold WRF's text. A fast run through one of WOOF-ArWen's doors compiles it with :data:`EDITS`. Strict numerics,
``GPUWM_WRF_EXACT=1``, a run with the regional adjoint attached and ``WOOF_NOAH_PRECIP_HEAT=0`` compile it as it is.
"""
from __future__ import annotations

import os

#: ``0`` keeps WRF's doubled heat in a fast run. The regional adjoint's reference process sets it (woof.ad.regional.gates).
ENV = "WOOF_NOAH_PRECIP_HEAT"
#: Every unit that runs one of Noah's snow surfaces: land, land ice and sea ice, plain, with UA physics and in the mosaic.
UNITS = frozenset({"noah", "noah_ua", "noah_seaice_options", "noah_mosaic", "noah_mosaic_ua"})

_HEAT = "flx1 = (snowng ? NCPICE : NCPH2O) * prcp * (t1 - sfctmp);   // gpuwm.core.noah_precip_heat: once, at the new T1\n"
_MOSAIC_HEAT = " flx1=(snowng?NCPICE:NCPH2O)*prcp*(t1-sfctmp);   // gpuwm.core.noah_precip_heat: once, at the new T1\n"
#: kernel -> ((WRF's text, the text with the heat taken once, how often WRF's text stands there), ...). Land first, then ice.
EDITS = {
    "noah": (
        ("        real t12a = ((fdown - flx1 - flx2 - emissi * NSIGMA * t24)\n",
         "        real t12a = ((fdown - flx2 - emissi * NSIGMA * t24)\n", 1),
        ("            t1 = t12;\n            ssoil_pac = df1 * ",
         "            t1 = t12;\n            " + _HEAT + "            ssoil_pac = df1 * ", 1),
        ("                 + t12 * (1.0f - fmaxf(0.01f, gfk_pow(sncovr, snoexp)));\n",
         "                 + t12 * (1.0f - fmaxf(0.01f, gfk_pow(sncovr, snoexp)));\n            " + _HEAT, 1),
        ("            reslin = (AD_WIDEN(fdown) - AD_WIDEN(flx1) - AD_WIDEN(flx2)\n"
         "                      - AD_WIDEN(emissi) * AD_WIDEN(NSIGMA) * AD_WIDEN(t24)\n",
         "            reslin = (AD_WIDEN(fdown) - AD_WIDEN(flx2)\n"
         "                      - AD_WIDEN(emissi) * AD_WIDEN(NSIGMA) * AD_WIDEN(t24)\n", 1),
        ("                    __fsub_rn(__fsub_rn(__fsub_rn(fdown, flx1), flx2),\n"
         "                              __fmul_rn(__fmul_rn(emissi, NSIGMA), t24)), rch),\n",
         "                    __fsub_rn(__fsub_rn(fdown, flx2),\n"
         "                              __fmul_rn(__fmul_rn(emissi, NSIGMA), t24)), rch),\n", 2),
        ("\n        t1 = t12;\n", "\n        t1 = t12;\n        " + _HEAT, 2),
        ("\n        t1 = NTFREEZ;\n", "\n        t1 = NTFREEZ;\n        " + _HEAT, 2),
        ("        reslin = (AD_WIDEN(fdown) - AD_WIDEN(flx1) - AD_WIDEN(flx2)\n"
         "                  - AD_WIDEN(emissi) * AD_WIDEN(NSIGMA) * AD_WIDEN(t24)\n",
         "        reslin = (AD_WIDEN(fdown) - AD_WIDEN(flx2)\n"
         "                  - AD_WIDEN(emissi) * AD_WIDEN(NSIGMA) * AD_WIDEN(t24)\n", 1),
    ),
    "noah_mosaic": (
        ("FSUB(FSUB(FSUB(fdown, flx1), flx2), FMUL(FMUL(emissi, NSIGMA), t24))",
         "FSUB(FSUB(fdown, flx2), FMUL(FMUL(emissi, NSIGMA), t24))", 2),
        ("            t1 = t12;\n            ssoil_pac = FDIV(",
         "            t1 = t12;\n           " + _MOSAIC_HEAT + "            ssoil_pac = FDIV(", 1),
        ("            t1 = FADD(FMUL(NTFREEZ, fmaxf(0.01f, gfk_pow(sncovr, snoexp))), "
         "FMUL(t12, (FSUB(1.0f, fmaxf(0.01f, gfk_pow(sncovr, snoexp))))));\n",
         "            t1 = FADD(FMUL(NTFREEZ, fmaxf(0.01f, gfk_pow(sncovr, snoexp))), "
         "FMUL(t12, (FSUB(1.0f, fmaxf(0.01f, gfk_pow(sncovr, snoexp))))));\n           " + _MOSAIC_HEAT, 1),
        ("  t1=t12;ssoil=", "  t1=t12;\n " + _MOSAIC_HEAT + "  ssoil=", 1),
        ("  t1=NTFREEZ;if(dtot>", "  t1=NTFREEZ;\n " + _MOSAIC_HEAT + "  if(dtot>", 1),
    ),
}


def applies() -> bool:
    """Whether this process takes the heat once: ``0`` or ``1`` by name, else a fast run through one of WOOF-ArWen's doors."""
    from woof.core import regional_speed

    raw = os.environ.get(ENV, "").strip()
    exact = regional_speed.wrf_exact_requested() or regional_speed._mode_now() == "strict"
    if raw not in ("", "0", "1"):
        raise ValueError(f"{ENV} takes 1 or 0, got {raw!r}")
    if raw == "1" and exact:
        raise ValueError(f"{ENV}=1 is refused under strict numerics and WRF-exact: those runs are WRF's Noah word for word")
    if raw:
        return raw == "1"
    if not os.environ.get(regional_speed.FAST_DEFAULTS_ENV, "").strip("0 "):
        return False
    return not (exact or regional_speed._adjoint_attached())


def counted_once(name: str, source: str) -> str:
    """The composed text of the unit ``name`` with the precipitation's heat taken once, where :func:`applies` says so."""
    if name not in UNITS or not applies():
        return source
    done = 0
    for kernel, edits in EDITS.items():
        found = [source.count(old) for old, _, _ in edits]
        if not any(found):
            continue
        if found != [count for _, _, count in edits]:
            raise RuntimeError(f"{name}: {kernel}.cu's snow-surface text is there {found} times, "
                               f"expected {[count for _, _, count in edits]}")
        for old, new, _ in edits:
            source = source.replace(old, new)
        done += 1
    if not done:
        raise RuntimeError(f"{name}: no Noah snow surface to correct")
    return source
