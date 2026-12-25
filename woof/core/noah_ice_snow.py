"""New snow leaves the pack on land ice and sea ice the density its mass gives (WRF's Noah sets the whole pack to 200 kg/m3).

THE BREAKAGE THIS PREVENTS. SFLX_GLACIAL and SFLX_SEAICE work out the density of the pack with the new snow in it
(SNOW_NEW, the mean by mass) and then replace it: on a covered cell, any snowfall in the cold, 0.1 mm too, sets the density
of the whole pack to 200 kg/m3. The water stays, so a pack of 330 kg/m3 is 1.65 times as deep after one step and holds
back 3.2 times as much of the ground's heat (1.65 in depth, 1.96 in conductivity). Over Antarctic sea ice the 2 m
temperature was 0.46 K too cold after 6 hours (woof hex, whose sea ice is the same scheme). Ordinary land has no such lines.

The cure leaves the mean. The kernel files hold WRF's text; a fast run through one of WOOF-ArWen's doors compiles it with
:data:`EDITS`. Strict numerics, ``GPUWM_WRF_EXACT=1``, a run with the regional adjoint attached and ``WOOF_NOAH_ICE_SNOW=0``
compile it as it is.
"""
from __future__ import annotations

import os

#: ``0`` keeps WRF's 200 kg/m3 in a fast run. The regional adjoint's reference process sets it (woof.ad.regional.gates).
ENV = "WOOF_NOAH_ICE_SNOW"
#: Every unit that runs Noah's land ice or sea ice: plain, with UA physics, with the sea-ice options and in the mosaic.
UNITS = frozenset({"noah", "noah_ua", "noah_seaice_options", "noah_mosaic", "noah_mosaic_ua"})

_KEPT = "// gpuwm.core.noah_ice_snow: the pack keeps the density SNOW_NEW gave it\n"
#: kernel -> (WRF's text, the text without the reset, how often WRF's text stands there): land ice and sea ice, the mosaic's ice.
EDITS = {
    "noah": ("""        if (sncovr > 0.99f) {
            if (stc[0] < __fsub_rn(NTFREEZ, 5.0f)) sndens = 0.2f;
            if (snowng && t1 < 273.0f && sfctmp < 273.0f) sndens = 0.2f;
        }
""", "        " + _KEPT, 2),
    "noah_mosaic": ("""  if(sncovr>0.99f){
   if(stc[0]<(__uint_as_float(0x43861333u) /* gfortran15.2 fold_012 */))sndens=0.2f;
   if(snowng && t1<273.0f && sfctmp<273.0f)sndens=0.2f;
  }
""", "  " + _KEPT, 1),
}


def applies() -> bool:
    """Whether this process keeps the pack's density: ``0`` or ``1`` by name, else a fast run through one of WOOF-ArWen's doors."""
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


def density_kept(name: str, source: str) -> str:
    """The composed text of the unit ``name`` without the reset, where :func:`applies` says so."""
    if name not in UNITS or not applies():
        return source
    found = {kernel: source.count(old) for kernel, (old, _, _) in EDITS.items()}
    if not any(found.values()) or any(n not in (0, EDITS[kernel][2]) for kernel, n in found.items()):
        raise RuntimeError(f"{name}: Noah's snow density on ice is there {found} times, expected "
                           f"{ {kernel: count for kernel, (_, _, count) in EDITS.items()} }")
    for old, new, _ in EDITS.values():
        source = source.replace(old, new)
    return source
