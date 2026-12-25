"""Four corrections to the Noah land surface over snow, on land ice and in cities, for correct mode (exact mode keeps MPAS-A's text).

LB1, rain and snowfall give the snow surface their heat once. Precipitation of rate P and heat capacity c brings c P (Ta - T1):
it falls at the air's temperature Ta and leaves at the surface's own, T1. The factor RR of the surface balance holds that already,
at the new T1 (PENMAN: RR = 1 + 4 e s Ta^3 / RCH + c P / RCH). SNOPAC and its glacial twin subtract FLX1 = c P (T1 - Ta)
again in T12A, at the step's old T1. FLX1 now leaves T12A and is formed from the new T1 before the melt FLX3 and the residual
NOAHRES read it, as NOPAC, the branch without snow, has always done.

RP12, the snow surface holds heat. MPAS-A's Noah gives the surface of a snow cover no heat capacity: its temperature is
whatever balances the fluxes of this one step. On a calm clear night the balance lies far below the start's temperature,
and the surface goes there in the first step. Over 44,944 snow cells of northern New York, 3 February 2026 00Z at 3 km, it
fell 7.4 C in the first 18 s. The top 5 cm of the snow (all of a thinner cover) now hold their heat:

    c (T_new - T_old) / dt = net flux,   c = ice's heat capacity * the snow's mass in the top 5 cm * the snow cover

5 cm is the depth that gives a slab the same fall as a deep snowpack after about an hour and a half of steady cooling:
half of sqrt(pi * k * t), with the snow's thermal diffusivity k near 6e-7 m2/s at every density. Heat used to warm that
layer is not used again to melt it.

SD1, the pack on land ice keeps its density. SFLX_GLACIAL works out the density of the pack with the new snow in it (SNOW_NEW)
and then sets it to 200 kg/m3 on a covered cell in the cold; those lines are left out. seaice_v842 has the same (SD2).

RP10, a city cell is a town and not one slab. MPAS-A's Noah sets a city's ground to a conductivity of 3.24 W/m/K, more
than twice that of any soil here, so the surface stays tied to the warm ground below and cannot cool at night; and it
sets the green cover to 5 % with a leaf resistance of 400 s/m, so nothing shades or evaporates by day. The ground now
conducts as its own soil does, and the cell keeps the green cover of its own map with a lawn's leaf resistance and the
soil's own water limits. The ground between the green stays built over: it evaporates only when nearly full of water.
The city also gives off the heat of its buildings and traffic, which MPAS-A leaves out: per resident of a hectare
0.308 W/m2, and more for every kelvin of heating or cooling (Jarvi, Grimmond and Christen 2011, J. Hydrology 411, table 2),
for 20 residents per hectare. The land-use map used here gives five United States cities 17 to 23, from the residents of
the 2020 census and the area of the city cells. That is 6 W/m2 on a mild day and 15 W/m2 at -25 C.
"""
from __future__ import annotations

#: Depth of the snow that takes part in the surface's heat balance, m (binary32 literal).
SNOW_HEAT_DEPTH = "0.05f"

_T12 = "T12 = DV(AD(AD(SFCTMP,T12A),T12B),DENOM); // module_sf_noahlsm.F:3253\n"
_FLX3 = ("FLX3 = SU(SU(SU(SU(SU(SU(FDOWN,FLX1),FLX2),MU(MU(EMISSI,SIGMA),T14)),SSOIL),SEH),ETANRG); "
         "// module_sf_noahlsm.F:3310\n")
_GL_T12 = "T12 = DV(AD(AD(SFCTMP,T12A),T12B),DENOM); // module_sf_noahlsm_glacial_only.F:963\n"
_GL_FLX3 = ("FLX3 = SU(SU(SU(SU(SU(SU(FDOWN,FLX1),FLX2),MU(MU(EMISSI,SIGMA),T14)),SSOIL),SEH),ETANRG); "
            "// module_sf_noahlsm_glacial_only.F:1019\n")


def _held(mass_m: str, cover: str) -> str:
    """The heat the top of the snow holds, in W/m2 per K of change in this step, and the temperature it leads to."""
    return ("float SNOW_T1 = T1, SNOW_HELD = 0.0f;\n"
            f"if ({mass_m} > 0.0f && SNOWH > 0.0f) {{\n"
            f"SNOW_HELD = 1000.0f * {mass_m} * fminf(1.0f, {SNOW_HEAT_DEPTH} / SNOWH) * CPICE * {cover} / DT;\n"
            "T12 += (SNOW_T1 - T12) * (SNOW_HELD / (SNOW_HELD + DENOM * RR * RCH));\n"
            "}\n")


_WARMED = "FLX3 -= SNOW_HELD * (T1 - SNOW_T1);\n"

#: The precipitation's heat at the surface's new temperature (LB1); a dry step keeps its zero.
_ONCE = "if ((PRCP > 0x0.0p+0f)) { FLX1 = MU(MU((SNOWNG ? CPICE : CPH2O),PRCP),SU(T1,SFCTMP)); }\n"
_T12A = "T12A = DV(SU(SU(AD(DV(SU(SU(%s,FLX2),MU(MU(EMISSI,SIGMA),T24)),RCH),TH2),SFCTMP),DV(ETANRG,RCH)),RR); // %s\n"
_FROZEN = "T1 = T12; // module_sf_noahlsm.F:3255\n"
_MELTING = ("T1 = AD(MU(TFREEZ,noah_max(0x1.47ae140000000p-7f,MU(SNCOVR,SNCOVR))),MU(T12,SU(0x1.0000000000000p+0f,"
            "noah_max(0x1.47ae140000000p-7f,MU(SNCOVR,SNCOVR))))); // module_sf_noahlsm.F:3282\n")
_GL_FROZEN = "T1 = T12; // module_sf_noahlsm_glacial_only.F:978\n"
_GL_MELTING = "T1 = TFREEZ; // module_sf_noahlsm_glacial_only.F:1000\n"

_CITY = """SHDFAC = 0x1.99999a0000000p-5f; // module_sf_noahlsm.F:438
RSMIN = 0x1.9000000000000p+8f; // module_sf_noahlsm.F:439
SMCMAX = 0x1.cccccc0000000p-2f; // module_sf_noahlsm.F:440
SMCREF = 0x1.ae147a0000000p-2f; // module_sf_noahlsm.F:441
SMCWLT = 0x1.99999a0000000p-2f; // module_sf_noahlsm.F:442
SMCDRY = 0x1.99999a0000000p-2f; // module_sf_noahlsm.F:443
"""
#: A city's own heat, W/m2, joins the light and the sky's radiation at its surface (18.2 C needs neither heating nor cooling).
_FDOWN = "FDOWN = AD(SOLNET,LWDN); // module_sf_noahlsm.F:720\n"
_CITY_HEAT = ("if (VEGTYP == ISURBAN) { FDOWN += 20.0f * (0.308f + 0.0102f * fmaxf(291.35f - SFCTMP, 0.0f)"
              " + 0.0099f * fmaxf(SFCTMP - 291.35f, 0.0f)); }\n")
#: The leaf resistance, light and humidity limits and rooting depth of Noah's grassland.
_TOWN = ("RSMIN = 40.0f; RGL = 100.0f; HS = 36.25f; SMCDRY = 0.9f * SMCMAX; NROOT = 3;\n"
         "for (KZ=1; KZ<=NROOT; KZ+=1) { RTDIS[KZ-1] = -SLDPTH[KZ-1] / ZSOIL[NROOT-1]; }\n")

#: The land-ice column sets the density of a covered pack to 200 kg/m3 after it has worked it out (SD1).
_ICE_SNOW = """if ((SNCOVR > 0x1.fae1480000000p-1f)) { // module_sf_noahlsm_glacial_only.F:279
if ((STC[(1)-(1)] < SU(TFREEZ,0x1.4000000000000p+2f))) { SNDENS = 0x1.99999a0000000p-3f; } // module_sf_noahlsm_glacial_only.F:280
if (((SNOWNG && (T1 < 0x1.1100000000000p+8f)) && (SFCTMP < 0x1.1100000000000p+8f))) { SNDENS = 0x1.99999a0000000p-3f; } // module_sf_noahlsm_glacial_only.F:281
} // module_sf_noahlsm_glacial_only.F:282
"""

#: Finding id -> ((text in noah_v842, its replacement, how often it stands there), ...), as driver_v842.correct_source reads.
CORRECT_MODE_SOURCE = {
    "LB1": (*((_T12A % ("SU(FDOWN,FLX1)", line), _T12A % ("FDOWN", line), 1)
              for line in ("module_sf_noahlsm.F:3236", "module_sf_noahlsm_glacial_only.F:959")),
            *((text, text + _ONCE, 1) for text in (_FROZEN, _MELTING, _GL_FROZEN, _GL_MELTING))),
    "SD1": ((_ICE_SNOW, "", 1),),
    "RP12": ((_T12, _T12 + _held("ESD", "SNCOVR"), 1), (_FLX3, _FLX3 + _WARMED, 1),
            (_GL_T12, _GL_T12 + _held("(SNEQV)", "1.0f"), 1), (_GL_FLX3, _GL_FLX3 + _WARMED, 1)),
    "RP10": ((_CITY, _TOWN, 1), (_FDOWN, _FDOWN + _CITY_HEAT, 1),
             ("if ((VEGTYP == ISURBAN)) { DF1 = 0x1.9eb8520000000p+1f; }", "/* the city's ground conducts as its soil */", 2),
             ("if ((VEGTYP == ISURBAN)) { DF1N = 0x1.9eb8520000000p+1f; }", "/* the city's ground conducts as its soil */", 2)),
}
