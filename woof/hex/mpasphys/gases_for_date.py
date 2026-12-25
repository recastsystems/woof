"""Carbon dioxide for the forecast's own year, for correct mode's RRTMG calls.

MPAS writes 379 ppm, the air of 2005, into both of its RRTMG drivers whatever the date (module_ra_rrtmg_lw.F:11674,
module_ra_rrtmg_sw.F:10147).  The global mean was 425.6 ppm in 2025.  On real 3 km columns the old amount lets 0.5 W
m-2 more longwave out to space and sends 0.3 (July) to 0.6 (December) W m-2 less down to the ground.  The amounts are the engine's
own table, NOAA GML's annual global means (doi:10.15138/9N0H-ZH07), as WOOF-ArWen's RRTMGP takes them.  Methane and nitrous
oxide keep the drivers' 2005 values, as WRF 4.8 and WOOF-ArWen keep them.
"""
from __future__ import annotations


def co2(year: int, corrections=(), finding: str = "RP15") -> float | None:
    """The mole fraction for ``year`` where ``finding`` is applied; None keeps the driver's 379 ppm."""
    if finding not in (corrections or ()):
        return None
    from datetime import date

    from woof.core.rrtmgp import trace_gases
    return trace_gases(date(int(year), 7, 1))["co2"]
