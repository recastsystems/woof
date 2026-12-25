# SPDX-License-Identifier: Apache-2.0
"""Water books of the GFS v17 SAMF convection in the fast forms (on by default there; strict keeps NOAA's lines).

The updraft leaves its starting level ``kb`` with the environment's content at that level's top, ``qo(kb)``, and the
downdraft leaves ``jmin`` with ``qo(jmin)``.  The subsidence that replaces them carries a flux-limited content
(``tem1``, ccpp-physics 8b1a0085 samfdeepcnv.f 2542-2587).  The layer each plume starts from must lose what the plume
took.  NOAA's deep scheme takes off ``tem1`` instead, and its shallow scheme leaves the starting level out, so
``eta * (qo - tem1)`` of water appears or vanishes wherever the limiter differs from the centred value.  Rain, detrained
cloud and vapour then do not add up: on real 60 km columns the deep scheme made 1.0 to 1.3 % more water than it took, and
up to 36 mm a day in one column.  With these lines the sum closes to rounding, for the tracers too.  Heat is not touched:
its fluxes are centred and close as written.

``WOOF_GFS_V17_SAMF_WATER=0`` keeps NOAA's lines."""
from __future__ import annotations

import os

SAMF_WATER_ENV = "WOOF_GFS_V17_SAMF_WATER"

_K = "(((k)-(1)))*NT+ct"
_KN = "(((k)-(1))+((n)-(1))*(((km)-(1)+1)))*NT+ct"


def samf_water() -> bool:
    """On in fast numerics; ``WOOF_GFS_V17_SAMF_WATER=0`` and strict numerics keep NOAA's lines."""
    from woof.core.regional_speed import _FALSY, fast_default_holds
    if os.environ.get(SAMF_WATER_ENV, "").strip().lower() in _FALSY:
        return False
    return fast_default_holds(SAMF_WATER_ENV)


def _swap(text: str, old: str, new: str, count: int, what: str) -> str:
    if text.count(old) != count:
        raise RuntimeError(f"SAMF water books: {what}: {text.count(old)} places in the source, {count} expected")
    return text.replace(old, new)


def close_deep(text: str) -> str:
    """samfdeepcnv: the starting levels lose the plume's own content (moisture, then every tracer)."""
    lines = text.split("\n")
    n = 0
    for i, line in enumerate(lines):
        s = line.lstrip()
        for var, start in (("dellaq[", f"qo[{_K}]"), ("dellae[", f"ctro[{_KN}]")):
            if s.startswith(var) and "* tem1) * grav) / dp" in s and ("etad[" in s or "(eta[" in s):
                lines[i] = line.replace("* tem1) * grav) / dp", f"* {start}) * grav) / dp")
                n += 1
    if n != 4:
        raise RuntimeError(f"SAMF water books: {n} starting-level lines in samfdeepcnv, 4 expected")
    return "\n".join(lines)


def close_shallow(text: str) -> str:
    """samfshalcnv: the starting level takes the subsidence and gives the plume its content."""
    for acc, start, pad, what in (("dellaq[" + _K + "]", f"qo[{_K}]", " " * 12, "moisture"),
                                  ("dellae[" + _KN + "]", f"ctro[{_KN}]", " " * 20, "tracers")):
        test = f"{pad}if ((cnvflg[ct] && (((k > kb[ct]) && (k <= ktcon[ct]))))) {{\n{pad}    dp = (1000.0 * del[{_K}]);\n{pad}    {acc} = ("
        add = (f"{pad}if ((cnvflg[ct] && (k == kb[ct]))) {{\n"
               f"{pad}    dp = (1000.0 * del[{_K}]);\n"
               f"{pad}    {acc} = ({acc} + (((flxtvd[{_K}] - (eta[{_K}] * {start})) * grav) / dp));\n"
               f"{pad}}}\n")
        text = _swap(text, test, add + test, 1, "samfshalcnv " + what)
        # the loops start at 2; a plume may start at the lowest level
        head = text.rindex("for (k = 2; ", 0, text.index(add))
        text = text[:head] + "for (k = 1; " + text[head + len("for (k = 2; "):]
    # NOAA's update, and its borrowing for negative content, leave the starting level out as well
    layers = "((k > kb[ct]) && (k <= ktcon[ct]))"
    cut = text.index(layers, text.rindex("(k == kb[ct])")) + len(layers)  # after the last flux loop, which reads k - 1
    return text[:cut] + _swap(text[cut:], layers, "((k >= kb[ct]) && (k <= ktcon[ct]))", 8, "samfshalcnv update")


def close(text: str, *, deep: bool) -> str:
    """The scheme's binary64 kernel text with closed water books, or as it is when the switch keeps NOAA's lines."""
    if not samf_water():
        return text
    return close_deep(text) if deep else close_shallow(text)
