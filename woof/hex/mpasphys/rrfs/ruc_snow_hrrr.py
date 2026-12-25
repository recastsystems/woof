"""RUC's snow on land as the operational HRRR runs it, by name, as edits to the pinned RUC source.

The pinned RUC (NOAA-GSL/RUCLSM 8c9f1a8) has WRF 4.6.1's snow. Where a thin snow cover melts, its second pass holds the
skin of the whole snow tile at freezing, and a few per cent of snow take most of the cell's warmth: 3 mm of snow on 5 %
of the ground cool the skin by 0.9 C in an hour. The HRRR's WRF branch (WRF 4.0 to 4.5) has neither that hold nor the
cover, conductivity, albedo floor and melt limits that came with it, and the same snow cools the skin by 0.15 C.

The branch's form is the default of every RUC suite since 0.7.15. ``WOOF_HEX_RUC_SNOW=ruclsm`` brings
the pinned form back; strict numerics, which matches the pinned Fortran, runs it unless the setting names the other.
Snow on sea ice is the same in both. The run total of melted snow keeps its earlier hours: the branch scales the whole total by
the cover on each step.
"""
from __future__ import annotations

import os
import re

FORMS = ("ruclsm", "hrrr")
FORM_ENV = "WOOF_HEX_RUC_SNOW"

_PREPARE = {                                                # land_sfctmp, by the pinned source's line
    "1559": "",
    "1637": """snhei_crit = __fdiv_rn(__fmul_rn(0.01601f, rhowater), rhosn);
    snhei_crit_newsn = __fdiv_rn(__fmul_rn(0.0005f, rhowater), rhosn);
    snowfrac = ruc_min<float>(1.f, __fdiv_rn(snhei, __fmul_rn(2.f, snhei_crit)));
    if ((snowfrac < 0.75f)) { snow_mosaic = 1.f; }
    if ((newsn > 0.f)) {""",
    "1672": "if (true) {",
    "1698": "snowfracnewsn = ruc_min<float>(1.f, __fdiv_rn(snhei, snhei_crit_newsn));",
    "1716": "if (((newsn > 0.f) && (snowfracnewsn > 0.99f))) {",
    "1748": "if (false) {",
    "1761": "if (false) {",
    "1865": """const float snom_before = snom;
    if ((snow_mosaic == 1.f)) {""",
    "1946": """smelt = __fmul_rn(smelt, snowfrac);
    snoh = __fmul_rn(snoh, snowfrac);
    snflx = __fmul_rn(snflx, snowfrac);
    snom = __fadd_rn(snom_before, __fmul_rn(__fsub_rn(snom, snom_before), snowfrac));
    mavail = __fadd_rn(__fmul_rn(mavails, __fsub_rn(1.f, snowfrac)), __fmul_rn(1.f, snowfrac));""",
    "1964": "if (true) {",
    "1965": "",
    "1991": "",
    "1995": """snowfallac = __fadd_rn(snowfallac, ruc_max<float>(0.f, __fsub_rn(newsn,
        __fmul_rn(__fmul_rn(__fmul_rn(__fdiv_rn(rhowater, rhonewsn), smelt), delt), newsnowratio))));""",
}
_TEMPERATURE = {                                            # land_snowtemp
    "3891": "if (true) {",
    "4181": "if (false) {",
    "4220": "if (false) {",
    "4261": """if ((((soilt > 273.15f) && (__fsub_rn(snwepr, __fmul_rn(__fmul_rn(__fmul_rn(beta, epot), ras), delt)) > 0.f))
        && (snhei > 0.f))) {""",
    "4265": "qvg = qsg;",
    "4334": """smelt = ruc_min<float>(smelt, __fsub_rn(__fdiv_rn(snwepr, delt), __fmul_rn(__fmul_rn(beta, epot), ras)));
    if (false) {""",
    "4352": "if (true) {",
    "4354": "smelt = ruc_min<float>(smelt, __fmul_rn(__fmul_rn(5.6e-8f, meltfactor), "
            "ruc_max<float>(1.f, __fsub_rn(soilt, 273.15f))));",
    "4367": "",
    "4389": "if ((snhei > 0.01f)) {",
    "4410": "if (true) {",
    "4419": "if ((snhei != 0.f)) {",
    "4425": "",
    "4451": "if (true) {",
    "4521": "if (true) {",
    "4538": "",
}


def form(named=None, numerics="fast") -> str:
    """The snow form: the caller's word, then the environment's, then the HRRR's (the pinned source's in strict numerics)."""
    word = named or os.environ.get(FORM_ENV) or ("ruclsm" if numerics == "strict" else "hrrr")
    if word not in FORMS:
        raise ValueError(f"{FORM_ENV} {word!r} is not one of {', '.join(FORMS)}")
    return word


def apply(source: str) -> str:
    """The pinned RUC source with the HRRR branch's snow on land."""
    for name, edits in (("land_sfctmp", _PREPARE), ("land_snowtemp", _TEMPERATURE)):
        begin = re.search(rf"^RUCDEV void {name}\([^\n]*\{{$", source, re.M)
        if begin is None:
            raise ValueError(f"RUC snow source changed: {name} is not where the HRRR form expects it")
        end = source.index("\n}\n", begin.end())
        body = source[begin.end():end]
        for line, text in edits.items():
            body, count = re.subn(rf"^ *[^\n]*// L{line}$", lambda _: f"    {text} // L{line}, the HRRR branch's snow", body,
                                  flags=re.M)
            if count != 1:
                raise ValueError(f"RUC snow source changed: line {line} of {name} found {count} times")
        source = source[:begin.end()] + body + source[end:]
    return source
