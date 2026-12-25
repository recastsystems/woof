# SPDX-License-Identifier: Apache-2.0
"""MYNN's heat solve asked for the change of temperature, and the heat of friction paid in full (MY9, PB6).

The boundary layer solves (1 + mixing) theta_new = theta + sources for the whole temperature.  In 32 bits 1 + mixing keeps two
or three digits of a mixing number of 1e-5, and the rounding leans one way: a column warms by 1.8 to 2.0 W/m2 in the first half
hour and by up to 0.45 W/m2 after it.  Asked for the change, mixing (theta_new - theta) = sources - fluxes of theta, the one is
never added to what has to be kept.  The heat of friction was cut by exp(-100 hPa / p), 10 percent at the ground and 18 at
500 hPa where the word was meant for the air above 100 hPa, and was added to potential temperature as if it were temperature:
1.2 to 1.9 W/m2 short.  The two errors half cancel, so they are repaired together."""
from __future__ import annotations

import re


def _split(line: str, begin: str) -> tuple[str, str, str]:
    """``line`` around the innermost ``add(one, X)`` that starts with ``begin``: text before it, X, text after it."""
    at = line.index(begin)
    depth, end = 1, at + len(begin)
    while depth:
        depth += {"(": 1, ")": -1}.get(line[end], 0)
        end += 1
    return line[:at], line[at + len(begin):end - 1], line[end:]


def heat_pair(source: str, *, word: str, plumes: tuple[str, str], explicit: bool, neg: str, one: str) -> tuple[str, str]:
    """The lines of ``source`` that build and solve theta's matrix, and the same lines solving for its change.

    ``word`` is the module's prefix of add, sub and mul, ``plumes`` its arrays of plume and downdraught mass flux, ``explicit``
    whether it has the branch that takes their fluxes explicitly (bl_mynn_edmf > 1)."""
    last = source.index("thl(k) = x(k);")
    if source.count("thl(k) = x(k);") != 1:
        raise ValueError("MYNN: the end of theta's solve is not where it was")
    sources = [m.start() for m in re.finditer(r"^d\((?:k|1)\) = [^\n]*thl\(k\)", source[:last], re.M)]
    if len(sources) != (4 if explicit else 2):
        raise ValueError(f"MYNN: {len(sources)} source lines of theta's solve")
    begin = source.rindex("k = kts;", 0, sources[0])
    end = last + len("thl(k) = x(k);")
    block = source[begin:end]
    out = []
    for line in block.split("\n"):
        if re.match(r"b\((?:k|1)\) = ", line):
            for start in (f"{word}_add(one, ", f"{word}_add(1.f, "):
                if start in line:
                    line = "".join(_split(line, start))
                    break
            else:
                raise ValueError("MYNN: a diagonal of theta's solve without its one")
        elif re.match(r"d\((?:k|1)\) = ", line):
            if f"{word}_add(thl(k), " in line:
                line = "".join(_split(line, f"{word}_add(thl(k), "))
            else:
                before, rest, after = _split(line, f"{word}_sub(thl(k), ")
                line = f"{before}{neg}({rest}){after}"
        elif re.match(r"b\(kte\) = ", line):
            line = "b(kte) = 0.f;"
        elif re.match(r"d\(kte\) = ", line):
            line = "d(kte) = 0.f;"
        out.append(line)
    text = "\n".join(out)
    solve = text.rindex("f_tridiag2(")
    head = text[text.index("\n", solve) + 1:text.rindex("thl(k) = x(k);")]           # the loop over every level
    tail = source[end:source.index("\n", source.index("}", end))]
    up, down = plumes
    a, s, m = (f"{word}_{name}" for name in ("add", "sub", "mul"))
    plume = (f"k == kte ? 0.f : {m}({m}(dtz(k), rhoinv(k)), {s}(k == kts ? 0.f : {a}({up}(k), {down}(k)), "
             f"{a}({up}(((k) + (1))), {down}(((k) + (1))))))")
    if explicit:
        plume = f"bl_mynn_edmf > 1 ? 0.f : {plume}"
    change = (f"{{ const float from_below = k == kts ? 0.f : {m}(a(k), {s}(thl(((k) - (1))), thl(k)));\n"
              f"const float from_above = k == kte ? 0.f : {m}(c(k), {s}(thl(((k) + (1))), thl(k)));\n"
              f"const float leaves = {m}({plume}, thl(k));   // with the plumes; what mixing takes and gives cancels\n"
              f"d(k) = {s}(d(k), {a}({a}(from_below, from_above), leaves));\n"
              f"b(k) = {a}({one}, b(k)); }}")
    text = text[:solve] + "// Correct mode: solve for the change of theta (mynn_heat_solve)\n" + head + change + tail + "\n" + text[solve:]
    text = text[:text.rindex("thl(k) = x(k);")] + f"thl(k) = {a}(thl(k), x(k));"
    return block, text


def friction_pair(source: str, *, word: str, rate: str, pressure: str, exner: str) -> tuple[str, str]:
    """The line that cuts the heat of friction, and the same line cutting it above 100 hPa only and turned into theta's."""
    found = [line for line in source.split("\n") if line.startswith(f"{rate}(k) = {word}_mul({rate}(k), mynn_exp(")]
    if len(found) != 1:
        raise ValueError(f"MYNN: {len(found)} lines cut the heat of friction")
    return found[0], (f"{rate}(k) = {word}_div({pressure}(k) < 10000.f ? {word}_mul({rate}(k), mynn_exp({word}_sub(1.f, "
                      f"{word}_div(10000.f, mynn_max((float)({pressure}(k)), (float)(1.f)))))) : {rate}(k), {exner}(k));")
