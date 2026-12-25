"""The melting-level search of the reflectivity kernels asks its question in one test.

Each scheme's reflectivity looks downward for the highest warm level with rain under snow or graupel and leaves the loop
there.  Written as ``if (warm && rain && (snow || graupel)) { ...; break; }`` the compiler makes a skip inside the loop and
leaves the loop from within it.  Columns of one group of 32 that find the level at different heights can then stay apart:
each part runs the rest of the kernel by itself, and an address the compiler keeps once for the whole group is moved once
by each part.

THE BREAKAGE THIS PREVENTS (3.0.20, a 3 km start over the Alps): nine columns of a group stayed behind at the exit, the
address of the reflectivity's own work arrays was moved a second time, and the forecast stopped after 16 minutes with an
illegal address.

:func:`one_test_exits` writes the same condition without short cuts.  Every part of it only reads arrays at levels the loop
always covers, so the answer is the same.  Every compile passes through it (:func:`woof.fp32.source_for`), in
strict and exact runs too.  ``tools/kernel_lane_exits.py`` looks for the pattern in the machine code of every kernel a
release packs.
"""
from __future__ import annotations

import re

#: Searches in units an adjoint is built from, whose files keep their bytes: unit, then (as written, with one way out).  The flag
#: ends the loop where the ``break`` did, before anything after it in the body, so every value is the one the ``break`` gave.
ONE_WAY_OUT = {
    # The fall speed of a level without graupel is that of the next level above that holds some.
    "thompson": (("""            for (int above = k + 1; above < nz; ++above) {
                if (defined[above][c]) {
                    mass_velocity = defined_mass[above][c];
                    number_velocity = defined_number[above][c];
                    break;
""", """            bool found = false;
            for (int above = k + 1; above < nz && !found; ++above) {
                if (defined[above][c]) {
                    mass_velocity = defined_mass[above][c];
                    number_velocity = defined_number[above][c];
                    found = true;
"""),),
    # The power of ten of a value, for the rows of the collision tables.
    "thompson#decade": (("""    for (int candidate = center - 1; candidate <= center + 1; ++candidate) {
""", """    bool searching = true;
    for (int candidate = center - 1; candidate <= center + 1 && searching; ++candidate) {
"""), ("""            exponent = candidate;
            break;
""", """            exponent = candidate;
            searching = false;
""")),
    # The latitude bracket and the pressure bracket.
    "gfs_photochem": (("""    for (int i = 1; i <= nlat; ++i) {
        if (lat < flat[i - 1]) { i2 = i; break; }
""", """    for (int i = 1; i <= nlat && i2 > nlat; ++i) {
        if (lat < flat[i - 1]) i2 = i;
"""), ("""    for (int k = 1; k <= nlevf - 1; ++k) {
        if (wk1 < plog[k - 1] && wk1 >= plog[k]) {
""", """    bool found = false;
    for (int k = 1; k <= nlevf - 1 && !found; ++k) {
        if (wk1 < plog[k - 1] && wk1 >= plog[k]) {
"""), ("""k + 1, c, n1, n2, tx1, tx2);
            }
            break;
""", """k + 1, c, n1, n2, tx1, tx2);
            }
            found = true;
""")),
    # The half and full levels around each asked pressure.
    "level_diagnostics": (("""        for (int k=mass_begin;k<nz-1;++k) {
""", """        bool half_open = true, full_open = true;
        for (int k=mass_begin;k<nz-1&&half_open;++k) {
"""), ("""                out[6*plane+dst] = ld_dewpoint(qm,pm);
                break;
""", """                out[6*plane+dst] = ld_dewpoint(qm,pm);
                half_open = false;
"""), ("""pu,pd,pu,pm,pd,pm);
                half = k;
                break;
""", """pu,pd,pu,pm,pd,pm);
                half = k;
                half_open = false;
"""), ("""        for (int k=full_begin;k<nz;++k) {
""", """        for (int k=full_begin;k<nz&&full_open;++k) {
"""), ("""ld_mix(zu,zd,pu,middle,pd);
                full = k;
                break;
""", """ld_mix(zu,zd,pu,middle,pd);
                full = k;
                full_open = false;
""")),
    # The height bracket of the fire start's soundings.
    "sfire_ideal_atmos": (("""        for(int k=n-1;k>=1;--k) {
            if((inc&&""", """        bool found=false;
        for(int k=n-1;k>=1&&!found;--k) {
            if((inc&&"""), ("""a=k;b=k-1;break;
""", """a=k;b=k-1;found=true;
""")),
    # Cloud base, the dry layers below it, the first-guess top and the overshooting top.
    "shcu_nscv": (("""            for (int k = 2; k <= km1; ++k) {
                if (k < kbm && k > kb && hkb > WS(NS_HESO, k)) {
                    kbcon = k;
                    break;
""", """            bool found = false;
            for (int k = 2; k <= km1 && !found; ++k) {
                if (k < kbm && k > kb && hkb > WS(NS_HESO, k)) {
                    kbcon = k;
                    found = true;
"""), ("""        for (int k = 2; k <= km1; ++k) {
            if (k < kbm && k >= kbcon && WS(NS_DBYO, k) > 0.0f) {
                kbcon1 = k;
                break;
""", """        bool found = false;
        for (int k = 2; k <= km1 && !found; ++k) {
            if (k < kbm && k >= kbcon && WS(NS_DBYO, k) > 0.0f) {
                kbcon1 = k;
                found = true;
"""), ("""        for (int k = 2; k <= km1; ++k) {
            if (k < kbm && k > kbcon1 && WS(NS_DBYO, k) < 0.0f) {
                ktcon = k;
                break;
""", """        bool found = false;
        for (int k = 2; k <= km1 && !found; ++k) {
            if (k < kbm && k > kbcon1 && WS(NS_DBYO, k) < 0.0f) {
                ktcon = k;
                found = true;
"""), ("""        int ktcon1 = kbm;
        for (int k = 2; k <= km1; ++k) {
""", """        int ktcon1 = kbm;
        bool found = false;
        for (int k = 2; k <= km1 && !found; ++k) {
"""), ("""                    ktcon1 = k;
                    break;
""", """                    ktcon1 = k;
                    found = true;
""")),
    # The Noah-MP of the GFS counts its loops down beside their variable: the last turn is this one, and the variable stays.
    "noahmp_gfs/noahmp_gfs_gen": (("""          isnow = (isnow+1);
          if ((isnow>=(-1))) {
            break;
""", """          isnow = (isnow+1);
          if ((isnow>=(-1))) {
            _n1_2 = 1; i -= (1);
"""), ("""      if ((liter==1)) {
        break;
""", """      if ((liter==1)) {
        _n1_1 = 1; iter -= (1);
"""), ("""        zwt = zfine[((k)-(1))];
        break;
""", """        zwt = zfine[((k)-(1))];
        _n1_1 = 1; k -= (1);
"""), ("""        if ((dztot>=RL(2.0))) {
          break;
""", """        if ((dztot>=RL(2.0))) {
          _n1_2 = 1; k -= (1);
"""), ("""        iwt = (iz-1);
        break;
""", """        iwt = (iz-1);
        _n1_1 = 1; iz -= (1);
"""), ("""      if (((wtd+RL(1.0e-6))<zsoil0[((iz)-(0))])) {
        break;
""", """      if (((wtd+RL(1.0e-6))<zsoil0[((iz)-(0))])) {
        _n1_1 = 1; iz -= ((-1));
""")),
    # The level where a parcel's energy is used up, upward and downward.
    "km5": (("""        for(int iz=k;dir>0?iz<nz-1:iz>0;iz+=dir) {
""", """        bool found=false;
        for(int iz=k;(dir>0?iz<nz-1:iz>0)&&!found;iz+=dir) {
"""), ("""dlu=zzz-dz+tl;else dld=zzz-dz+tl;
                break;
""", """dlu=zzz-dz+tl;else dld=zzz-dz+tl;
                found=true;
""")),
    # Thin snow layers over ice are joined until one or two are left.
    "noahmp_glacier": (("""                            for (int i2 = isnow_old2 + 1; i2 <= 0; ++i2) {
""", """                            bool joining = true;
                            for (int i2 = isnow_old2 + 1; i2 <= 0 && joining; ++i2) {
"""), ("""                                    isnow = isnow + 1;
                                    if (isnow >= -1) break;
                                } else {
""", """                                    isnow = isnow + 1;
                                    if (isnow >= -1) joining = false;
                                } else {
"""), ("""                                for (int i2 = isnow_old2 + 1; i2 <= 0;
                                     ++i2) {
""", """                                bool joining = true;
                                for (int i2 = isnow_old2 + 1; i2 <= 0 && joining;
                                     ++i2) {
"""), ("""                                        isnow = isnow + 1;
                                        if (isnow >= -1) break;
                                    } else {
""", """                                        isnow = isnow + 1;
                                        if (isnow >= -1) joining = false;
                                    } else {
""")),
}

_FOUND = re.compile(r"\bmelti\s*=\s*true\s*;")
_IF = re.compile(r"\bif\s*(?=\()")
#: What a part of the condition may hold: names, numbers, array places, comparisons.  No assignment, and no call but the ones
#: that only count an array place (``tc_sub`` and ``tc_add`` are the Thompson translator's minus and plus).
_PLAIN = re.compile(r"[\w\s.\[\]()+\-*,<>&]*\Z")
_CALL = re.compile(r"\b(?!I3\b|IDX3\b|AT\b|tc_sub\b|tc_add\b|double\b|float\b|int\b)[A-Za-z_]\w*\s*\(")


def _close(text: str, at: int) -> int:
    depth = 0
    for place in range(at, len(text)):
        if text[place] == "(":
            depth += 1
        elif text[place] == ")":
            depth -= 1
            if depth == 0:
                return place
    raise ValueError("loop_exits: a parenthesis does not close")


def _split(text: str, word: str) -> list[str]:
    parts, depth, last, place = [], 0, 0, 0
    while place < len(text):
        if text[place] in "([":
            depth += 1
        elif text[place] in ")]":
            depth -= 1
        elif depth == 0 and text.startswith(word, place):
            parts.append(text[last:place])
            place += len(word)
            last = place
            continue
        place += 1
    return parts + [text[last:]]


def _one_test(text: str) -> str:
    text = text.strip()
    for word, single in (("||", " | "), ("&&", " & ")):
        parts = _split(text, word)
        if len(parts) > 1:
            return "(" + single.join(_one_test(part) for part in parts) + ")"
    if text.startswith("(") and _close(text, 0) == len(text) - 1:
        return _one_test(text[1:-1])
    if not _PLAIN.match(text) or _CALL.search(text):
        raise ValueError(f"loop_exits: a part of a search's condition does more than read: {text[:80]}")
    return f"(int)(({text}) != 0)"


def one_way_out(text: str) -> str:
    """``text`` with the searches of the :data:`ONE_WAY_OUT` unit it is ended by their flags; another text is returned as it is."""
    for searches in ONE_WAY_OUT.values():
        if all(written in text for written, _ in searches):
            for written, single in searches:
                text = text.replace(written, single)
    return text


def one_test_exits(text: str) -> str:
    """``text`` with the condition of every melting-level search in one test; a text without one is returned as it is."""
    out, last = [], 0
    for found in _FOUND.finditer(text):
        start = None
        for match in _IF.finditer(text, max(last, found.start() - 700), found.start()):
            start = match
        if start is None:
            raise ValueError("loop_exits: a melting-level search without its condition")
        opening = start.end()
        closing = _close(text, opening)
        rest = text[closing + 1:found.start()]
        leaves = re.match(r"[^{}]*?\b(?:break|goto\s+\w+)\s*;", text[found.end():found.end() + 200])
        if not re.match(r"\s*\{[^{}]*\Z", rest):
            raise ValueError("loop_exits: a melting-level search whose condition is not the one just before it")
        if leaves is None:
            continue                                        # it does not leave the loop here: nothing to part the columns
        condition = re.sub(r"//[^\n]*", "", text[opening + 1:closing])
        if "&&" not in condition and "||" not in condition:
            continue
        out += [text[last:opening], "(", _one_test(condition), ")"]
        last = closing + 1
    return "".join(out) + text[last:] if out else text
