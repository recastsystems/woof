"""TEMPO's existence test for precipitating species at a tiny mass instead of R1: an opt-in of fast numerics.

TEMPO keeps a species on a level when its mixing ratio exceeds R1 = 1e-12 kg/kg (the ``*_check_and_update``
routines set ``l_q*`` and, below R1, zero the mass and its numbers). ``WOOF_HEX_TEMPO_TINY_MASS=graupel`` tests graupel
against ``QMIN`` (1e-9 kg/kg) instead, ``precip`` rain, snow and graupel; below it the species is treated as TEMPO treats
sub-R1 amounts (zeroed with its number and volume, no process, no sedimentation).

It was the default of every fast TEMPO run before 0.7.15, and it is not TEMPO's science. Where graupel melts, TEMPO slows
the evaporation of rain (eva_factor: a hundredth at 0 C, the full rate near 20 C), and a trace of graupel is enough. On a
real hrrrv5 step (step 2, 10,739 columns at 3 km, Iowa, 21 May 2024 12Z) 2.4 % of points held such a trace after
transport. Dropped, rain evaporated 55 % too fast at the warm ones that held rain, and those points carry all of the
difference in vapour and heating: the domain's heating by microphysics moved by -0.28 % and its rain tendency by -0.34 %
of their root mean square, and echo differed by up to 32 dBZ at single points. With TEMPO's own test the fast column is
the ordinary one to rounding. The threshold no longer saves time: 3.94 ms a call with it, 3.93 ms without (medians of 36
calls, a 24 GB card, 59 levels).

Knob: ``WOOF_HEX_TEMPO_TINY_MASS`` = ``off`` (default) | ``graupel`` | ``precip``. Strict numerics never reads it.
"""
from __future__ import annotations

import os

#: kg/kg. Below this a named species is absent (TEMPO's R1 is 1e-12).
QMIN = "1.0e-9f"
DEFAULT = "off"

_TESTS = {
    "graupel": "if (qg1d[k] + qgten[k] * C.global_dt > PS(r1)) {",
    "rain": "if (qr1d[k] + qrten[k] * C.global_dt > PS(r1)) {",
    "snow": "if (qs1d[k] + qsten[k] * dt_ > PS(r1)) {",
}
SETS = {"graupel": ("graupel",), "precip": ("rain", "snow", "graupel"), "off": ()}


def named() -> str:
    """The word of this process."""
    return os.environ.get("WOOF_HEX_TEMPO_TINY_MASS", DEFAULT).strip().lower()


def species(setting: str | None = None) -> tuple[str, ...]:
    """The species whose existence test uses QMIN (WOOF_HEX_TEMPO_TINY_MASS, default none)."""
    value = named() if setting is None else setting.strip().lower()
    if value not in SETS:
        raise ValueError(f"WOOF_HEX_TEMPO_TINY_MASS must be one of {sorted(SETS)}, not {value!r}")
    return SETS[value]


def tiny_mass_source(column: str, setting: str | None = None) -> str:
    """The fast column with the named species' existence test at QMIN."""
    for name in species(setting):
        test = _TESTS[name]
        if column.count(test) != 1:
            raise ValueError(f"TEMPO {name} check_and_update test drifted from the tiny-mass edit")
        column = column.replace(test, test.replace("PS(r1)", QMIN))
    return column
