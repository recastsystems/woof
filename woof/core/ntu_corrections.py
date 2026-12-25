"""NTU microphysics (mp_physics=56): the statements that lose or make water, or heat, corrected outside strict numerics.

module_mp_ntu.F of WRF 4.7.1 and 4.8.0 carries each fault below, so does the word-exact transcription in
``kernels/ntu.cu``, and strict numerics (GPUWM_WRF_EXACT=1) compiles exactly that.  A default run compiles the same source
with these edits: :data:`CORRECTIONS` names each one, says what it prevents and holds its text.  An edit whose text is
not found as often as it says stops the build, so a changed transcription cannot silently drop a correction.  (Twice:
once in the level kernels a forecast runs, once in the column form kept for audits.)

``WOOF_NTU_WITHOUT=NAME[,NAME]`` leaves the named ones out, for comparing a run with and without one of them.
"""
from __future__ import annotations

import os

_AT = "[(K) - (KTS)]"


def _solve(category: str, call: str) -> tuple[str, str, int]:
    head = f"        if (((Q{category}3D{_AT} >= NTU_QSMALL) && (N{category}3D{_AT} >= NTU_NSMALL))) {{\n            {call}("
    return head, f"        if ((Q{category}3D{_AT} >= NTU_QSMALL)) {{\n            {call}(", 2


def _keeps(category: str) -> tuple[str, str, int]:
    return (f"        if (((Q{category}3D{_AT} < NTU_QSMALL) || (N{category}3D{_AT} < NTU_NSMALL))) {{\n",
            f"        if ((Q{category}3D{_AT} < NTU_QSMALL)) {{\n", 2)


_WET_FROM = "            MCORE = (((QH1D * IDT) + QCLIH) + QCLSH);\n"
_WET_TO = "                NHWSH = (QHWSH / (NTU_AMW * NTU_K8));\n            }\n"

#: name -> (what goes wrong without it, ((old text, new text[, how often it occurs]), ...)).  Where the old text is a
#: (first, last) pair, everything from the first through the last is replaced.
CORRECTIONS = {
    "NTU_DRY_FALL": (
        "precipitation falls through the dry air its mixing ratios are per kg of.  WRF weighs the falling water with the "
        "moist air's density after the step's heating, so what the column loses is not what reaches the ground: 2 % of the "
        "rain of 256 real soundings",
        (("    NtuStride RHO={work+2*count+top,stride};\n", "    NtuStride RHO={f3[NTU_F_W+1]+top,stride};  // dry air\n"),)),
    "NTU_KEEPS_ITS_LAST_DROPS": (
        "water whose particles are too few to count after the fallout stays, with the number the scheme's own size relation "
        "gives it.  WRF deletes it",
        (_solve("C", "ntu_solve_afac"), _solve("R", "ntu_solve_afar"), _solve("I", "ntu_solve_afai"),
         _solve("S", "ntu_solve_afas"), _solve("G", "ntu_solve_afag"), _solve("H", "ntu_solve_afah"))),
    "NTU_WATER_WITHOUT_NUMBER_STAYS": (
        "cloud, rain or ice whose particle number the step has brought to zero stays, and gets the number the scheme's own size "
        "relation gives its mass.  WRF turns all of it into vapour at once: up to 1.9 g/kg of rain, in saturated air, which "
        "cools by 4.4 K",
        tuple(_keeps(category) for category in "CRISGH")),
    "NTU_STEP_ENDS_ON_TIME": (
        "a cell whose last cloud or ice evaporates within the step is carried to the end of the step and no further.  WRF goes on "
        "with the length of the last short step, passes the end, and the air keeps a lift it never had: 0.1 K for each 1 m/s of "
        "wind up or down and 10 s too many",
        ((f"            TAIR{_AT} = (TAIR{_AT} + (DTAIR{_AT} * DTS));\n",
          f"            DTS = ntu_fmin(DTS, (DTL - SDTS));\n            TAIR{_AT} = (TAIR{_AT} + (DTAIR{_AT} * DTS));\n", 2),)),
    "NTU_GRAUPEL_GETS_WHAT_IS_GIVEN": (
        "rain that collides with ice, snow or graupel gives graupel what the four of them can give.  WRF hands graupel the "
        "amounts formed before they were limited to what is there, and makes water",
        (("    QGSOUR = (QG1D + ((((((((((QHORG + QNMRG) + QCLIG) + QCLSG) + QINIG) + QINSG) + QRMCG) + QCLIRG) + QCLSRG) + QCLGRG) * DT));\n"
          "    QGSINK = ((((-QMLGR) + QCNGH) + QCLGR) * DT);\n",
          "    {\n"
          "        const float ICE_GAVE = (QRMRI + QCLIR), SNOW_GAVE = (QRMRS + QCLSR), GRAUPEL_GAVE = (QRMRG + QCLGR);\n"
          "        const float IR = (QCLIRG > ICE_GAVE) ? (ICE_GAVE / QCLIRG) : 1.0f;\n"
          "        const float SR = (QCLSRG > SNOW_GAVE) ? (SNOW_GAVE / QCLSRG) : 1.0f;\n"
          "        const float GR = (QCLGRG > GRAUPEL_GAVE) ? (GRAUPEL_GAVE / QCLGRG) : 1.0f;\n"
          "        QCLIRG = ICE_GAVE; NCLIRG = (NCLIRG * IR); VCLIRG = (VCLIRG * IR); ACLIRG = (ACLIRG * IR);\n"
          "        QCLSRG = SNOW_GAVE; NCLSRG = (NCLSRG * SR); VCLSRG = (VCLSRG * SR); ACLSRG = (ACLSRG * SR);\n"
          "        QCLGRG = GRAUPEL_GAVE; NCLGRG = (NCLGRG * GR); VCLGRG = (VCLGRG * GR); ACLGRG = (ACLGRG * GR);\n"
          "    }\n"
          "    // QCLGR leaves graupel and comes back in QCLGRG: only the rain in it, QRMRG, changes what graupel holds\n"
          "    QGSOUR = (QG1D + ((((((((((QHORG + QNMRG) + QCLIG) + QCLSG) + QINIG) + QINSG) + QRMCG) + QCLIRG) + QCLSRG) + QRMRG) * DT));\n"
          "    QGSINK = (((-QMLGR) + QCNGH) * DT);\n"),
         ("        QCNGH = (QCNGH * RATIO);\n        QCLGR = (QCLGR * RATIO);\n", "        QCNGH = (QCNGH * RATIO);\n"))),
    "NTU_HAIL_KEEPS_OR_SHEDS": (
        "the water hail collects freezes on it as far as the heat balance allows and the rest is shed as rain.  In wet growth "
        "WRF gives it to neither, and in dry growth hail keeps the amount formed before cloud and rain were limited",
        (("    DMWDT = (QRMCH + QRMRH);\n", "    DMWDT = (QRMCH + QRMRH);\n    float SHED = 0.0f;  // the part of it that cannot freeze\n"),
         ((_WET_FROM, _WET_TO), "            SHED = ntu_fmin(1.0f, (HHDTT / (XXLF * DMWDT)));\n"),
         ("    QRSOUR = (QR1D + ((((((((QCLCR + QCNCR) - QMLIR) - QMLSR) - QMLGR) - QMLHR) + QHWSH) - QHWML) * DT));\n"
          "    QRSINK = (((((((((QHORG + QNMRG) + QRMRI) + QRMRS) + QRMRG) + QRMRH) + QBKRC) + QIMRSI) + QIMRGI) * DT);\n",
          "    QRSOUR = (QR1D + (((((((QCLCR + QCNCR) - QMLIR) - QMLSR) - QMLGR) - QMLHR) + (SHED * QRMCH)) * DT));\n"
          "    QRSINK = (((((((((QHORG + QNMRG) + QRMRI) + QRMRS) + QRMRG) + ((1.0f - SHED) * QRMRH)) + QBKRC) + QIMRSI) + QIMRGI) * DT);\n"),
         ("    NRSOUR = (NR1D + ((((((((NCNCR + NBKRR) - NMLIR) - NMLSR) - NMLGR) - NMLHR) + NCLCR) + NHWSH) * DT));\n",
          "    {\n"
          "        const float TOOK = (QRMCH + QRMRH), KEPT = (1.0f - SHED);\n"
          "        QHDRM = (KEPT * TOOK);\n"
          "        AHDRM = (DMWDT > 0.0f) ? (((ARMCH + ARMRH) * KEPT) * ntu_fmin(1.0f, (TOOK / DMWDT))) : 0.0f;\n"
          "        QHWSH = (SHED * TOOK);\n"
          "        NHWSH = (QHWSH / (NTU_AMW * NTU_K8));\n"
          "    }\n"
          "    NRSOUR = (NR1D + ((((((((NCNCR + NBKRR) - NMLIR) - NMLSR) - NMLGR) - NMLHR) + NCLCR) + NHWSH) * DT));\n"))),
    "NTU_NO_HEAT_WITHOUT_PHASE_CHANGE": (
        "small raindrops that become cloud droplets take no heat from the air.  WRF cools it as if they had evaporated",
        (("TK1D = (TK1D + ((((((((((((QACCV + QACRC) + QVDVC) + QVDVR)", "TK1D = (TK1D + (((((((((((QACCV + QVDVC) + QVDVR)"),)),
    "NTU_RIMING_ONLY_ADDS_SPLINTERS": (
        "riming makes ice splinters from -8 C up.  WRF tests for 265 K, which is -8.15 C: in the 0.15 K between, the number is "
        "below zero, riming takes crystals away, and their area becomes a value that is not a number",
        (("        FF = ((TC1D + 8.0f) * NTU_THRD);\n", "        FF = ntu_fmax(0.0f, ((TC1D + 8.0f) * NTU_THRD));\n"),)),
    "NTU_GROUND_GETS_ALL": (
        "the step's precipitation (RAINNCV), which the land surface and the climate means take, is all of it, and its snow "
        "(SNOWNCV) has the cloud ice in it, as the totals RAINNC and SNOWNC have.  WRF hands over the raindrops alone: snow, "
        "graupel and hail never reach the land",
        (("+ HAILNCV) + 1.0E-12f));\n",
          "+ HAILNCV) + 1.0E-12f));\n"
          "    RAINNCV = (((((CLODNCV + RAINNCV) + ICENCV) + SNOWNCV) + GRAPNCV) + HAILNCV);\n"
          "    SNOWNCV = (ICENCV + SNOWNCV);\n", 2),)),
}

WITHOUT_ENV = "WOOF_NTU_WITHOUT"


def left_out() -> frozenset[str]:
    names = frozenset(n.strip() for n in os.environ.get(WITHOUT_ENV, "").split(",") if n.strip())
    if names - CORRECTIONS.keys():
        raise ValueError(f"{WITHOUT_ENV} names {sorted(names - CORRECTIONS.keys())}; NTU's corrections are {', '.join(CORRECTIONS)}")
    return names


def corrected(source: str, without: frozenset[str] | None = None) -> str:
    """The composed CUDA source with every correction not named in ``without`` (default: the environment's)."""
    without = left_out() if without is None else without
    for name, (_, edits) in CORRECTIONS.items():
        if name in without:
            continue
        for old, new, *often in edits:
            first, last = old if isinstance(old, tuple) else (old, None)
            if source.count(first) != (often[0] if often else 1):
                raise ValueError(f"{name}: its text is in NTU's source {source.count(first)} times, not {often[0] if often else 1}: {first[:90]!r}")
            if last is None:
                source = source.replace(first, new)
            else:
                start = source.index(first)
                source = source[:start] + new + source[source.index(last, start) + len(last):]
    return source


__all__ = ["CORRECTIONS", "WITHOUT_ENV", "corrected", "left_out"]
