"""RUC's water on land, closed: what the snow and the air give up is what the soil, the air and the snow receive.

The pinned RUC (NOAA-GSL/RUCLSM 8c9f1a8, and WRF 4.6.1's) loses or makes water in four places, and leaves some out of its
totals in two:

- Patchy snow (cover under 0.75) leaves the snow at the whole cell's melt, and the soil of the covered part receives it
  weighed by the cover: of 5 mm that melt under a cover of 0.16, 0.4 mm reached the ground or the runoff.
- A pack under plants loses the vapour of its whole area, and gains the frost of its whole area, while the air is charged
  for the part the plants leave free (and, for patchy snow, that part's cover).
- Dew enters the soil twice, as water that infiltrates and again in the top level's own balance.
- Bare soil past field capacity gives up to twice the vapour the air receives.
- The deepest level keeps its moisture, and what the solve moves into it is in no total: wet sand loses some ten millimetres
  an hour. Of a layer held at saturation, ``udrunoff`` lacks what that layer then gives less to the one below, and a layer the
  solve would leave with less than nothing is filled without a word.
- ``sfcevp`` adds each step's evaporation twice.

``whole`` gives the soil all the snow that melts, takes from the pack and from bare soil what the air receives, and gives
the soil its dew once. ``udrunoff`` holds what leaves the soil at the bottom (it falls where water is drawn up from below) and
``sfcevp`` the evaporation once, so rain equals evaporation, the two runoffs and the change of the water in soil, snow and
canopy. It is the default of every suite that runs this RUC. ``WOOF_HEX_RUC_WATER=ruclsm`` brings the pinned form back;
strict numerics, which matches the pinned Fortran, runs it unless the setting names another. The pace of the melt itself
is the snow form's (ruc_snow_hrrr) and does not change.
"""
from __future__ import annotations

import os
import re

FORMS = ("ruclsm", "whole")
FORM_ENV = "WOOF_HEX_RUC_WATER"

_SHARE = "const float snow_ras = __fmul_rn(__fmul_rn(ras, umveg), snow_cover);"
#: The depth of a layer, and what a layer held at a limit gives less (or more) to the one below than the solve let it give.
_DEPTH = "__fsub_rn(zshalf((k + 1)), zshalf(k))"
_HELD = (f"__fmul_rn({_DEPTH}, __fadd_rn(1.f, __fadd_rn(__fmul_rn(__fmul_rn(__fmul_rn(2.f, dtdzs(((2 * k) - 2))), diffu(k)), "
         "__fsub_rn(1.f, cosmc((kk - 1)))), __fmul_rn(dtdzs2((k - 1)), "
         "__fadd_rn(hydro(k), __fmul_rn(hydro((k + 1)), cosmc((kk - 1))))))))")
#: By function: the pinned source's line, the text there and the text in its place (None: the whole statement).
_EDITS = {
    "land_sfctmp": (
        ("1870", "infiltr);", "infiltr, (snow_mosaic == 1.f) ? snowfrac : 1.f);"),),
    "land_snowsoil": (
        ("3106", None, "umveg = __fsub_rn(1.f, vegfrac);\n    " + _SHARE),
        ("3118", ", ras)", ", snow_ras)"),
        ("3152", ", x);", ", x, snow_cover);"),
        ("3226", " smelt, soilice,", " (snow_cover > 0.f) ? __fdiv_rn(smelt, snow_cover) : smelt, soilice,")),
    "land_snowtemp": (
        ("4057", None, "umveg = __fsub_rn(1.f, vegfrac);\n    " + _SHARE),
        *((line, ", ras)", ", snow_ras)") for line in ("4334", "4336", "4337", "4364", "4411", "4421")),
        ("4538", None, "smelt = __fadd_rn(smelt, smeltg);")),
    "land_soilmoist": (
        # The whole dew of the bare part: the resistance to evaporation in umveg is not in the flux the air gives.
        ("4791", "__fmul_rn(__fmul_rn(umveg, dew), ras)", "__fmul_rn(__fmul_rn(__fsub_rn(1.f, vegfrac), dew), ras)"),
        # Dew is in totliq above, and where snow lies the pack takes the frost and gives the vapour. Bare ground gives what the
        # air receives (land_soil's edir1): the pinned share of the new moisture has no limit at field capacity.
        ("4896", None, "r10 = __fsub_rn(qtot, qsg);\n    if ((snowfrac <= 0.f) && (qvatm < qsg)) "
         "{ flx = __fadd_rn(flx, __fmul_rn(r8, __fsub_rn(qvg, qvatm))); }\n    r8 = 0.f;"),
        # A layer held at saturation gives up its surplus; one the solve would leave with less than nothing is filled from below.
        ("4911", "soilmois(1) = 1.e-8f;", "soilmois(1) = 1.e-8f;\n    runoff2 = __fmul_rn(__fsub_rn(qq, 1.e-8f), "
         "__fsub_rn(r4, __fmul_rn(r5, r1)));"),
        ("4940", "soilmois(k) = 1.e-8f;", "soilmois(k) = 1.e-8f;\n    if ((k < nzs)) { runoff2 = __fadd_rn(runoff2, __fdiv_rn("
         f"__fmul_rn(__fsub_rn(qq, 1.e-8f), {_HELD}), delt)); }}"),
        ("4952", _DEPTH, _HELD),
        # rhsmc(1) is the moisture the deepest level keeps: what the solve moves into it leaves the soil.
        ("4963", "mavail = ", "runoff2 = __fadd_rn(runoff2, __fadd_rn(__fmul_rn(__fdiv_rn(diffu(nzs1), "
         "__fsub_rn(zsmain(nzs), zsmain(nzs1))), __fsub_rn(soilmois(nzs1), rhsmc(1))), __fmul_rn(0.5f, "
         "__fadd_rn(__fmul_rn(hydro(nzs1), soilmois(nzs1)), __fmul_rn(hydro(nzs), rhsmc(1))))));\n    mavail = ")),
    "land_ruc_land": (
        ("1194", None, ";"),),                                     # L1173 added this step's evaporation
}
#: The HRRR branch's snow (ruc_snow_hrrr) weighs the melt it reports by the cover, and names the pack's vapour once more.
_HRRR = {
    "land_sfctmp": (
        ("1946", "smelt = __fmul_rn(smelt, snowfrac);\n", "\n"),
        ("1946", "snom = __fadd_rn(snom_before, __fmul_rn(__fsub_rn(snom, snom_before), snowfrac));\n", "\n")),
    "land_snowtemp": (("4261", ", ras)", ", snow_ras)"),),
}


def form(named=None, numerics="fast") -> str:
    """The form: the caller's word, then the environment's, then ``whole`` (the pinned source's in strict numerics)."""
    word = named or os.environ.get(FORM_ENV) or ("ruclsm" if numerics == "strict" else "whole")
    if word not in FORMS:
        raise ValueError(f"{FORM_ENV} {word!r} is not one of {', '.join(FORMS)}")
    return word


def apply(source: str) -> str:
    """The RUC source, with either snow form, with its water closed."""
    for name in ("land_snowsoil", "land_snowtemp"):            # both take the cover the pack's share of the cell is
        source, count = re.subn(rf"^(RUCDEV void {name}\([^\n]*)\)( \{{|;)$", r"\1, float  snow_cover)\2", source, flags=re.M)
        if count != 2:
            raise ValueError(f"RUC water source changed: {name} is declared or defined {count} times")
    hrrr = "the HRRR branch's snow" in source
    for name, edits in _EDITS.items():
        begin = re.search(rf"^RUCDEV void {name}\([^\n]*\{{$", source, re.M)
        if begin is None:
            raise ValueError(f"RUC water source changed: {name} is not where it was")
        end = source.index("\n}\n", begin.end())
        body = source[begin.end():end]
        for line, before, after in (*edits, *(_HRRR.get(name, ()) if hrrr else ())):
            marks = list(re.finditer(rf"// L{line}\b", body))
            if len(marks) != 1:
                raise ValueError(f"RUC water source changed: line {line} of {name} found {len(marks)} times")
            stop = marks[0].start()                           # a statement begins where the line before it ends
            start = [mark.end() for mark in re.finditer(r"// L\d+[^\n]*\n", body[:stop])][-1]
            text = body[start:stop]
            if before is not None and text.count(before) != 1:
                raise ValueError(f"RUC water source changed: {before!r} in line {line} of {name} found {text.count(before)} times")
            body = body[:start] + (f"    {after} " if before is None else text.replace(before, after)) + body[stop:]
        source = source[:begin.end()] + body + source[end:]
    return source
