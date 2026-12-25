"""Four statements of RUC's ground, put right (``WOOF_HEX_RUC_GROUND_STEP``).

The pinned RUC (NOAA-GSL/RUCLSM 8c9f1a8; WRF 4.6.1 and the HRRR have the same words):

- takes 0.622 e/p for the vapour of saturated air at the skin, where 0.622 e/(p - e) stands against the mixing ratio of the air
  above. It is 1.8 % short at 15 C, 4.4 % at 30 C and 8 % at 40 C on high ground, and since only the difference to the air
  evaporates, wet ground under a sunny sky gives 5 to 10 % too little vapour. Snow, ice and the first guess take the same words.
- divides the heat that crosses a layer by that layer's own heat capacity, not by the capacity of the level that receives
  it. Where dry soil lies on wet soil, one level gains more than the other gives.
- charges the air for all the dew that falls and heats the skin only with the part that falls on bare soil and through the
  leaves' pores. The same with frost on snow, where the part on the leaves is lost: 5 of 21 W/m2 at 30 % green and 14 of 23
  at 80 %.
- solves for the whole temperature of a level in 32 bits: a kelvin near 290 keeps steps of 3e-5 C and 1 + a layer's exchange two
  digits of it, so 1.6 m down, where a 20 s step changes 1e-6 C, the soil drifts by its rounding: up to 0.1 C a day, 0.2 to 0.6 after ten.
  Below the surface each level now takes its change, and what a kelvin cannot hold stays with the level's freezing flag, 0 or 1
  and that rest, as in the closed heat step. The equations are the pinned ones.

A column with frost in any level keeps the pinned heat between its levels, but for that rounding: there the capacity holds the heat of
freezing as well, and the same division belongs to the closed step (``ruc_heat``), which is an option because it scored worse
against stations on calm winter nights (docs/physics-suites.md).

``corrected`` is the default of every suite that runs this RUC. ``ruclsm`` brings the pinned words back; strict numerics and
``--noaa-settings`` run them. The closed heat step (``ruc_heat``) has the others right by itself and takes the first here.
"""
from __future__ import annotations

import os
import re

FORMS = ("ruclsm", "corrected")
FORM_ENV = "WOOF_HEX_RUC_GROUND_STEP"

#: The mixing ratio of saturated air times the pressure, from RUC's table of 0.62198 e and the pressure in the same unit.
#: THE BREAKAGE THE FLOOR PREVENTS: the search for the skin's temperature may step past the boiling point on its way, where
#: e is more than p; the ratio then changes its sign, the search leaves the table and the run stops.
_SATURATED = """// 0.62198 e / (p - e) times p, from the table's 0.62198 e: what saturated air holds for each kg of dry air
RUCDEV float ruc_saturated(float vapour, float pressure) {
    return vapour / ruc_max<float>(.1f, 1.f - vapour / (0.62198f * pressure));
}
"""
_THAWED = """
    bool thawed = true;   // no frost in the column
    for (int at = 1; at <= nzs; at += 1) { thawed = thawed && tso(at) >= 273.15f; }"""
_LEVEL = """
    if (thawed) {   // the level between the two layers holds the heat of a half of each
        const float up = zsmain(kn) - zsmain(kn - 1), down = zsmain(kn + 1) - zsmain(kn);
        const float level = (cap(kn - 1) * up + cap(kn) * down) / (up + down);
        x1 = x1 * (cap(kn - 1) / level);
        x2 = x2 * (cap(kn) / level);
    }"""
_REST = """// What the 32-bit kelvin of a level could not hold, kept with the level's freezing flag (0 or 1)
RUCDEV float ruc_rest(float flag) {
    const float rest = flag > .5f ? flag - 1.f : flag;
    return rest > -1.e-4f && rest < 1.e-4f ? rest : 0.f;
}
// A level a little warmer or colder than at the start of the step
RUCDEV void ruc_warm(float before, float change, float &kelvin, float &flag) {
    const float t = (before - 273.15f) + (ruc_rest(flag) + change);
    kelvin = 273.15f + t;
    flag = (flag > .5f ? 1.f : 0.f) + (t - (kelvin - 273.15f));
}
"""
_BEFORE = """
    FArray<float> before = arena.alloc<float>(1, nzs), kept = arena.alloc<float>(1, nzs);   // the start of the step
    FArray<float> rise = arena.alloc<float>(1, nzs), change = arena.alloc<float>(1, nzs);
    for (int at = 1; at <= nzs; at += 1) { before(at) = tso(at); kept(at) = keepfr(at); rise(at) = 0.f; }"""
_RISE = """
    // the same line for the change of the level: twice the heat that comes in at the start of the step
    rise(k + 1) = (2.f * (x1 * ((tso(kn - 1) - tso(kn)) + (ruc_rest(keepfr(kn - 1)) - ruc_rest(keepfr(kn))))
        - x2 * ((tso(kn) - tso(kn + 1)) + (ruc_rest(keepfr(kn)) - ruc_rest(keepfr(kn + 1))))) + x2 * rise(k)) / denom;"""
#: Snow that melts brings the solve here a second time with another skin: every value is formed from the start of the step.
_WARM = """
    if (k == @FIRST@) {   // the levels above were set with the skin
        for (int at = 1; at < k; at += 1) { change(at) = tso(at) - before(at); keepfr(at) = kept(at) > .5f ? 1.f : 0.f; }
    }
    change(k) = rise(kk) + cotso(kk) * change(k - 1);
    keepfr(k) = kept(k);
    ruc_warm(before(k), change(k), tso(k), keepfr(k));"""
_DEW = """
    if (qvatm > qs1) {   // dew falls on all of the cell, and the skin receives the heat of all of it
        const float leaves = @WET@ + c)) / tdenom;
        land_vilka(tb, arena, tn, aa1 + leaves / pp, bare + leaves * qvatm, pp, qs1, ts1, tbq, ktau, i, j, iland, isoil);
        q1 = tx2 + h * qs1;
    }"""


def form(named=None, numerics="fast") -> str:
    """The form: the caller's word, then the environment's, then ``corrected`` (the pinned source's in strict numerics)."""
    word = named or os.environ.get(FORM_ENV) or ("ruclsm" if numerics == "strict" else "corrected")
    if word not in FORMS:
        raise ValueError(f"{FORM_ENV} {word!r} is not one of {', '.join(FORMS)}")
    return word


def _once(source: str, pattern: str, text, times: int = 1) -> str:
    source, count = re.subn(pattern, text, source, flags=re.M)
    if count != times:
        raise ValueError(f"RUC ground source changed: {pattern!r} found {count} times, not {times}")
    return source


def _inside(source: str, name: str, edit) -> str:
    begin = re.search(rf"^RUCDEV void {name}\([^\n]*\{{$", source, re.M)
    if begin is None:
        raise ValueError(f"RUC ground source changed: {name} is not where it was")
    end = source.index("\n}\n", begin.end())
    return source[:begin.end()] + edit(source[begin.end():end]) + source[end:]


def _search(body: str) -> str:
    """The search for the skin on the table of saturation, land's and the sea ice's."""
    if len(re.findall(r"\btt\(", body)) != 9:
        raise ValueError("RUC ground source changed: the search for the skin reads its table in other places")
    return re.sub(r"\btt\((\(i \+ 1\)|i)\)", r"ruc_saturated(tt(\1), pp)", body)


#: The line that ends the skin's balance, and the heat that the part of the dew it holds sets free: soil, and snow's frost.
_WET = {"land_soiltemp": ("3589", "xlv * (fkq - (fkq * umveg"), "land_snowtemp": ("4143", "xlvm * (fkq - (beta * fkq * umveg")}


def _dew(body: str, name: str) -> str:
    line, wet = _WET[name]
    body = _once(body, rf"^    bb = [^\n]*; // L{line}$", lambda found: found[0] + "\n    const float bare = bb;")
    return _once(body, r"^    label_90: ;$", lambda found: found[0] + _DEW.replace("@WET@", wet))


def apply(source: str) -> str:
    """The RUC source, with either heat form, with its ground put right."""
    source = _once(source, r"^template<class T> RUCDEV T ruc_min\([^\n]*$", lambda found: found[0] + "\n" + _SATURATED.rstrip())
    source = re.sub(r"__fdiv_rn\(((?:land|ice)_qsn\(tb, arena, [^\n]*?, tbq\)), (patmb|pp)\)",
                    r"__fdiv_rn(ruc_saturated(\1, \2), \2)", source)
    if re.search(r"__fdiv_rn\((?:land|ice)_qsn\(", source):
        raise ValueError("RUC ground source changed: a saturation without the pressure of its line")
    for name in ("land_vilka", "ice_vilka"):
        if re.search(rf"^RUCDEV void {name}\([^\n]*\{{$", source, re.M):
            source = _inside(source, name, _search)
    if "#define RUC_HEAT_TABLE(i) tbq(i)" in source:           # the closed heat step reads the table by this name
        return _once(source, r"^#define RUC_HEAT_TABLE\(i\) tbq\(i\)$",
                     "#define RUC_HEAT_TABLE(i) ruc_saturated(tbq(i), h.pressure)")
    for name, line in (("land_soiltemp", "3547"), ("land_snowtemp", "3950")):
        source = _inside(source, name, lambda body: _once(body, r"^    rhtso\(1\) = [^\n]*$", lambda found: found[0] + _THAWED))
        source = _inside(source, name, lambda body: _once(body, rf"^    x2 = [^\n]*; // L{line}$", lambda found: found[0] + _LEVEL))
    source = _keep_the_rest(source)
    for name in _WET:
        source = _inside(source, name, lambda body: _dew(body, name))
    return source


def _keep_the_rest(source: str) -> str:
    """The levels under the surface take their change, and their flags keep what a 32-bit kelvin drops."""
    source = _once(source, r"^template<class T> RUCDEV T ruc_min\([^\n]*$", lambda found: found[0] + "\n" + _REST.rstrip())
    source = _once(source, r"\(keepfr\(k\) == 1\.f\)", "(keepfr(k) > .5f)", 7)
    source = _once(source, r"^    keepfr\(k\) = ([01])\.f; // L(2578|2580|3263|3265)$", r"    keepfr(k) = \1.f + ruc_rest(keepfr(k)); // L\2", 4)
    for name, solved, backs in (("land_soiltemp", "3552", (("3650", 2),)), ("land_snowtemp", "3955", (("4233", 3), ("4239", 2)))):
        source = _once(source, rf"^(RUCDEV void {name}\([^\n]*FArray<float> tso)(, float & soilt)", r"\1, FArray<float> keepfr\2", 2)
        source = _once(source, rf"^(    {name}\(tb, arena, [^\n]*, tso)(, soilt, )", r"\1, keepfr\2")

        def edit(body, solved=solved, backs=backs):
            body = _once(body, r"^    FArray<float> rhtso = [^\n]*$", lambda found: found[0] + _BEFORE)
            body = _once(body, rf"^    rhtso\(\(k \+ 1\)\) = [^\n]*; // L{solved}$", lambda found: found[0] + _RISE)
            for line, first in backs:
                body = _once(body, rf"^    tso\(k\) = [^\n]*; // L{line}$", lambda found, first=first: _WARM[1:].replace("@FIRST@", str(first)))
            return body
        source = _inside(source, name, edit)
    return source
