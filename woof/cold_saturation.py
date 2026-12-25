# SPDX-License-Identifier: Apache-2.0
"""The saturation pressure fits of the column schemes, written so that binary32 holds them in the cold.

Two pairs of eighth-degree polynomials in the temperature (Flatau, Walko and Cotton 1992) serve nearly every scheme of WRF:
RSLF and RSIF in Pa (Thompson, TEMPO, MYNN, RUC, SBU-YLin, RCON, the cloud fraction of icloud = 3) and POLYSVP in hPa (Morrison,
Milbrandt-Yau, P3, Ishmael, NTU).  They are written about 0 C.  At -75 C their terms of up to 4,000 Pa cancel to less than
0.1 Pa, more than binary32 coefficients hold.

THE BREAKAGE THIS PREVENTS (22 Dec 2026): in a plain run saturation over ice came out 0.94 % too high on average at 193 to
200 K (5.3 % at most) and 0.18 % at 200 to 210 K, always the same way, so ice near the tropopause took up too little vapour.
WRF built with 4-byte reals has the same error.

:func:`cold_saturation` writes the same polynomials about -60 C, where the binary32 sum is right to 2 parts in a million at
every temperature.  Every compile of a plain run passes through it (:func:`woof.fp32.source_for`); strict numerics,
``GPUWM_WRF_EXACT=1`` and the adjoint keep the native words, and no ``.cu`` file changes on disk.  ``WOOF_COLD_SATURATION=0``
keeps them in a plain run; the adjoint's reference forecast sets it.
"""
from __future__ import annotations

import functools
import re
from fractions import Fraction
from math import comb

ENV = "WOOF_COLD_SATURATION"

#: By fit: the nine coefficients about 0 C, as the native sources print them.
FITS = {
    "RSLF, Pa": (".611583699E03", ".444606896E02", ".143177157E01", ".264224321E-1", ".299291081E-3", ".203154182E-5",
                 ".702620698E-8", ".379534310E-11", "-.321582393E-13"),
    "RSIF, Pa": (".609868993E03", ".499320233E02", ".184672631E01", ".402737184E-1", ".565392987E-3", ".521693933E-5",
                 ".307839583E-7", ".105785160E-9", ".161444444E-12"),
    "POLYSVP over water, hPa": ("6.11239921", ".443987641", ".142986287E-1", ".264847430E-3", ".302950461E-5", ".206739458E-7",
                                ".640689451E-10", "-.952447341E-13", "-.976195544E-15"),
    "POLYSVP over ice, hPa": ("6.11147274", ".503160820", ".188439774E-1", ".420895665E-3", ".615021634E-5", ".602588177E-7",
                              ".385852041E-9", ".146898966E-11", ".252751365E-14"),
}
#: Where the polynomials are written now, degrees C.
CENTRE = -60
_SHIFT = f"{-CENTRE}.0f"
#: What the constant term of every one of them holds, however its exponent is written.
_MARK = re.compile("583699|868993|239921|147274")
_FLOAT = re.compile(r"(?<![\w.])(-\s*)?((?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?)[fF]\b")
#: The statements that make the temperature in Celsius a fit is read at, besides ``x = max(-80, t - 273.16)``.
_CLAMP = re.compile(r"if\s*\(\s*(\w+)\s*<\s*-80\.0?f\s*\)\s*\1\s*=\s*-80\.0?f\s*;")
_BARE = re.compile(r"(\b\w+\s*=\s*\w+\s*-\s*273\.1[56]f)(\s*;\s*(?:const\s+)?(?:float\s+|real\s+)?\w+\s*=\s*6\.11(?:239921|147274)f)")
_TAKES_IT = re.compile(r"\(\s*(?:real|float)\s+(\w+)\s*\)\s*\Z")       # a fit that is handed the Celsius temperature
_TRANSLATED = re.compile(r"(=\s*-\s*\w+\s*,\s*r__2\s*=\s*\*t\s*-\s*t0c\s*;\s*xc\s*=\s*max\(r__1\s*,\s*r__2\))(\s*;)")
_CALL = re.compile(r"\b\w+\s*=\s*\w+\s*\(")


@functools.lru_cache(maxsize=1)
def about_the_centre() -> dict[Fraction, float]:
    """``{coefficient about 0 C: the same polynomial's coefficient about CENTRE}``; the eighth is the same."""
    out = {}
    for fit in FITS.values():
        about_0 = [Fraction(c) for c in fit]
        for k in range(8):
            out[about_0[k]] = float(sum(comb(n, k) * about_0[n] * Fraction(CENTRE) ** (n - k) for n in range(k, 9)))
    return out


def holds_the_fit_about_0c(text: str) -> bool:
    """Whether a binary32 fit about 0 C is left in ``text``."""
    return bool(_MARK.search(text)) and any(Fraction(m.group(2)) in _constants() for m in _FLOAT.finditer(text))


@functools.lru_cache(maxsize=1)
def _constants() -> frozenset:
    return frozenset(Fraction(fit[0]) for fit in FITS.values())


def _closing(text: str, at: int) -> int:
    """The position after the parenthesis that closes the one at ``at``."""
    depth = 0
    for i in range(at, len(text)):
        depth += (text[i] == "(") - (text[i] == ")")
        if not depth:
            return i + 1
    raise ValueError("cold_saturation: a parenthesis does not close")


def _taken_from_the_centre(head: str, body: str) -> str:
    """The ``body`` of a function that holds a fit, with the Celsius temperature taken from CENTRE.  ``t - 273.16f`` is exact
    in binary32 between 137 and 546 K and so is adding 60, so no digit of the temperature is lost."""
    out, last = [], 0
    for match in _CALL.finditer(body):
        end = _closing(body, match.end() - 1)
        call = body[match.end():end]
        if match.start() >= last and re.search(r"-80\.0?f", call) and re.search(r"273\.1[56]f", call):
            out += [body[last:end], " + ", _SHIFT]
            last = end
    new = "".join(out) + body[last:]
    new = _CLAMP.sub(lambda m: f"{m.group(0)} {m.group(1)} += {_SHIFT};", new)
    new = _BARE.sub(rf"\1 + {_SHIFT}\2", new)
    new = _TRANSLATED.sub(rf"\1 + {_SHIFT}\2", new)
    if new == body:
        handed = _TAKES_IT.search(head)
        if handed is None:
            raise ValueError(f"cold_saturation: the fit in {head.split('(')[0].split()[-1]} takes its temperature in a way "
                             "not known here")
        new = f"{{ {handed.group(1)} += {_SHIFT};" + body[1:]
    return new


def _function(text: str, at: int) -> tuple[int, int, int]:
    """Where the head, the body and the end of the function that holds position ``at`` are."""
    depth, start = 0, None
    for i in range(at, -1, -1):
        if text[i] == "}":
            depth += 1
        elif text[i] == "{":
            if depth:
                depth -= 1
            elif text[:i].rstrip().endswith(")"):
                start = i                                   # the outermost block that follows a parameter list
    if start is None:
        raise ValueError("cold_saturation: a saturation fit stands outside a function")
    depth = 0
    for end in range(start, len(text)):
        depth += (text[end] == "{") - (text[end] == "}")
        if not depth:
            break
    return max(text.rfind(c, 0, start) for c in ";}") + 1, start, end + 1


def cold_saturation(text: str) -> str:
    """``text`` with every binary32 saturation fit written about -60 C; a text without one is returned as it is.

    A fit whose temperature this does not find is a ``ValueError``: the coefficients never move without it."""
    if not _MARK.search(text) or not holds_the_fit_about_0c(text):
        return text
    table = about_the_centre()

    def coefficient(match):
        minus, digits = match.groups()
        value = Fraction(digits)
        if -value in table:                                 # a negative coefficient: its sign belongs to it
            if not minus:
                raise ValueError(f"cold_saturation: {digits} stands without its sign")
            value, minus = -value, None
        new = table.get(value)
        return match.group(0) if new is None else f"{minus or ''}{new:.9e}f"

    out, last = [], 0
    for match in _FLOAT.finditer(text):
        if match.start() < last or Fraction(match.group(2)) not in _constants():
            continue
        head, start, end = _function(text, match.start())
        out += [text[last:start], _FLOAT.sub(coefficient, _taken_from_the_centre(text[head:start], text[start:end]))]
        last = end
    return "".join(out) + text[last:]
