"""Rain on ground below freezing: no more of it freezes in a step than brings Noah's ground to 0 C.

WRF's Noah freezes all the rain that falls on ground at or below freezing, whatever the rate, and gives its latent heat to the
surface (``FLX2 = -LSUBF*PRCP``). THE BREAKAGE THIS PREVENTS: 10 mm an hour is 900 W/m2, and where a little patchy snow lies on
that ground the bare part took nearly all of it, so spots of the 2 m temperature map stood 10 to 20 C over their surroundings in
winter rain. (Found in woof hex, whose Noah is the same scheme: eastern Alps, 20 December 2026 12Z, 3 km, IFS start; the
warmest ground under 10 mm of snow water or more was 24.5 C after six hours, and 7.4 C with this.)

Freezing rain warms a surface to 0 C and no further. So the surface balance limits what freezes, in PENMAN and in SNOPAC, and
the rest of the rain leaves the snow as water and goes into the soil. Ground that stays below freezing with all of the rain
frozen, a column without rain and the land-ice and sea-ice columns keep their arithmetic.

The kernel files hold WRF's text. Strict numerics, ``GPUWM_WRF_EXACT=1`` and a run with the regional adjoint attached compile it
as it is, and so does ``WOOF_NOAH_RAIN_LIMIT=0``; any other run compiles it with :data:`EDITS`. ``noah`` (plain and UA physics)
and ``noah_mosaic`` have one each.
"""
from __future__ import annotations

import os

#: ``0`` keeps WRF's freezing rain in a fast run. The regional adjoint's reference process sets it (woof.ad.regional.gates).
ENV = "WOOF_NOAH_RAIN_LIMIT"
UNITS = frozenset({"noah", "noah_ua", "noah_mosaic", "noah_mosaic_ua"})

_LIMIT = """        real held = -fminf(-flx2, fmaxf(rch * ((rr + delta) * (NTFREEZ - sfctmp) + elcp1 * (q2sat - q2)
                                              - (th2 - sfctmp)) - fnet, 0.0f));
"""
_SNOW = """        if (!snowng && prcp > 0.0f && prcpf == 0.0f) {
            // gpuwm.core.noah_rain: the freezing rain warms the surface to 0 C at most, the rest stays water.
            if (t12 > NTFREEZ) {
                real per_k = rr * rch * denom;
                real over = per_k * (t12 - NTFREEZ);
                if (over < -flx2) { flx2 = flx2 + over; t12 = NTFREEZ; }
                else { t12 = t12 + flx2 / per_k; flx2 = 0.0f; }
            }
            real water = prcp + flx2 / NLSUBF;
            if (water > 0.0f) {
                real snow0 = esd;
                esd = fmaxf(0.0f, esd - water * dt * 0.001f);
                snowhk = snow0 > 0.0f ? snowhk * esd / snow0 : 0.0f;
                prcp1 = prcp1 + water * 0.001f;
            }
        }
"""
#: (WRF's text, the text with the limit): noah.cu's two places, then noah_mosaic.cu's two.
EDITS = {
    "noah": (
        ("        flx2 = -NLSUBF * prcp;\n        fnet = fnet - flx2;\n",
         "        flx2 = -NLSUBF * prcp;\n" + _LIMIT + "        fnet = fnet - held;\n"),
        ("        fnetn=__fsub_rn(fnetn,flx2);\n", "        fnetn=__fsub_rn(fnetn,held);\n"),
        ("        real t12 = (sfctmp + t12a + t12b) / denom;\n",
         "        real t12 = (sfctmp + t12a + t12b) / denom;\n" + _SNOW),
    ),
    "noah_mosaic": (
        ("        flx2 = FMUL(-NLSUBF, prcp);\n        fnet = FSUB(fnet, flx2);\n",
         "        flx2 = FMUL(-NLSUBF, prcp);\n" + _LIMIT + "        fnet = FSUB(fnet, held);\n"),
        ("        real t12 = FDIV((FADD(FADD(sfctmp, t12a), t12b)), denom);\n",
         "        real t12 = FDIV((FADD(FADD(sfctmp, t12a), t12b)), denom);\n" + _SNOW),
    ),
}


def applies() -> bool:
    """Whether this process compiles the limit: any run but strict numerics, ``GPUWM_WRF_EXACT=1``, an attached
    adjoint and ``WOOF_NOAH_RAIN_LIMIT=0``."""
    from woof import numerics
    from woof.core.regional_speed import _adjoint_attached
    from woof.wrf_exact import ENABLED
    raw = os.environ.get(ENV, "").strip()
    if raw not in ("", "0", "1"):
        raise ValueError(f"{ENV} takes 1 or 0, got {raw!r}")
    return not (raw == "0" or ENABLED or numerics.peek() == "strict" or _adjoint_attached())


def limited(name: str, source: str) -> str:
    """The composed text of the unit ``name`` with the limit, where :func:`applies` says so."""
    if name not in UNITS or not applies():
        return source
    done = 0
    for kernel, edits in EDITS.items():
        found = [source.count(old) for old, _ in edits]
        if not any(found):
            continue
        if set(found) != {1}:
            raise RuntimeError(f"{name}: {kernel}.cu's freezing-rain text is there {found} times, expected once each")
        for old, new in edits:
            source = source.replace(old, new)
        done += 1
    if not done:
        raise RuntimeError(f"{name}: no Noah freezing-rain text to limit")
    return source
