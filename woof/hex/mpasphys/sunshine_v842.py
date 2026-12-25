"""RP13, SW3: the sunshine at the ground follows the sun between radiation calls (correct mode).

MPAS holds the shortwave at the ground from one radiation call to the next, 10 to 30 minutes, so the ground warms in
steps: with 30 minute calls the sun stands still at its half-interval angle, up to 3.75 degrees from where it is.
WRF rescales it by the cosine of the sun's zenith angle (swint_opt = 1, module_radiation_driver.F) and so does GFS
(dcyc2t3); this is the same step for the MPAS suites (RP13) and the RRFS route (SW3).  Clouds stay as the last radiation call saw them.

Every physics step the surface shortwave fields are multiplied by cosz(now) / coszr and ``coszr`` becomes cosz(now),
so the fields and ``coszr`` always belong together: a restart, a rate class or another card carries nothing new.  A
column the radiation call left dark stays dark until the next call, and one whose sun sets between calls falls to
nothing.  Heating rates aloft and the fluxes at the top of the atmosphere keep the call's words.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np

from . import almanac_sun

#: The driver glue this module supplies (driver_v842.begin_step, right after the radiation calls).
OPERATION = "scale_surface_sunshine"
#: Surface shortwave, W m-2 on a horizontal plane.  Not swddni, which is on a plane facing the sun.
FIELDS = ("gsw", "swdnb", "swdnbc", "swupb", "swupbc", "swddir", "swddif")
#: The finding that asks for it, on the MPAS suites and on the RRFS route.
FINDINGS = ("RP13", "SW3")
#: The lowest cosine a lit column is scaled to; it keeps coszr positive, so the next step still divides by it.
FLOOR = 1.0e-3


def wanted(config: Any) -> bool:
    """Whether this run scales the sunshine every step."""
    correct = getattr(config, "correct", None)
    return correct is not None and config.active("radiation_sw") and any(correct(finding) for finding in FINDINGS)


def sun_of(corrections: Any) -> frozenset[str]:
    """The MPAS suites' findings that name the sun this run's shortwave call took.  The RRFS route's kernel has an equation
    of time of its own (RP9's), and with SW1 the call takes the almanac's sun (RP9 and RP14)."""
    if "SW3" not in corrections:
        return frozenset(corrections)
    return frozenset(("RP9", "RP14") if "SW1" in corrections else ("RP9",))


def declination(julian: float, year: int | None = None) -> float:
    """The sun's declination in radians: MPAS radconst (mpas_atmphys_driver_radiation_sw.F), or with a ``year`` the
    almanac's (RP14), whichever the shortwave call itself took."""
    if year is not None:
        return almanac_sun.sun(julian, year)[0]
    day = float(julian)
    longitude = np.radians(360.0 / 365.0 * (day - 80.0 if day >= 80.0 else day + 285.0))
    return float(np.arcsin(np.sin(np.radians(23.5)) * np.sin(longitude)))


def sun_terms(gmt: float, julian: float, seconds: float, year: int | None = None) -> tuple[float, float, float]:
    """(sin d, cos d cos h, cos d sin h) with h the hour angle at Greenwich, ``seconds`` after the run's start.

    ``gmt`` is the start hour the shortwave scheme itself counts from (rrtmg_sw_v842.solar_clock)."""
    declin = declination(julian, year)
    hour = np.radians(15.0 * (float(gmt) + (float(seconds) / 3600.0) % 24.0 - 12.0))
    return float(np.sin(declin)), float(np.cos(declin) * np.cos(hour)), float(np.cos(declin) * np.sin(hour))


class SurfaceSunshine:
    """The solve cells' sun angle, and the surface shortwave scaled to it every physics step."""

    def __init__(self, native: Any, layout: Any, cp: Any):
        self.native, self.cp, self.cells = native, cp, int(layout.dimensions["nCellsSolve"])
        self.fields = tuple(name for name in FIELDS
                            if any(row["pool"] == "diag_physics" and row["name"] == name for row in layout.fields))
        self.device_pools = None

    def _words(self, pool: str, name: str) -> Any:
        if self.device_pools is None:
            return self.cp.asarray(self.native.get_field(pool, name)[:self.cells])
        pools = self.device_pools
        previous, pools.level = pools.level, 1
        try:
            return pools.field(pool, name)[:self.cells]
        finally:
            pools.level = previous

    def __call__(self, call: Any) -> None:
        from .rrtmg_sw_v842 import solar_clock

        cp, native = self.cp, self.native
        calendar = {name: float(native.get_table("mpas_atmphys_manager." + name)[0][()])
                    for name in ("curr_julday", "gmt")}
        corrections = sun_of(call.corrections)
        year = int(native.get_table("mpas_atmphys_manager.year")[0][()]) if "RP14" in corrections else None
        dt = float(getattr(call, "dt", 0.0) or 0.0)
        clock = float(solar_clock(calendar["gmt"], calendar["curr_julday"], corrections, year))
        sind, east, north = sun_terms(clock, calendar["curr_julday"], float(call.time_seconds) + 0.5 * dt, year)
        lat = self._words("mesh", "latCell").astype(np.float32)
        lon = self._words("mesh", "lonCell").astype(np.float32)
        # cos(h + lon) = cos h cos lon - sin h sin lon
        now = (np.float32(sind) * cp.sin(lat)
               + cp.cos(lat) * (np.float32(east) * cp.cos(lon) - np.float32(north) * cp.sin(lon)))
        coszr = self._words("diag_physics", "coszr")
        lit = coszr > np.float32(0.0)
        now = cp.where(lit, cp.maximum(now, np.float32(FLOOR)), coszr)
        ratio = cp.where(lit, now / cp.where(lit, coszr, np.float32(1.0)), np.float32(1.0))
        for name in self.fields:
            words = self._words("diag_physics", name)
            words *= ratio
            self._put(name, words)
        coszr[...] = now
        self._put("coszr", coszr)

    def _put(self, name: str, words: Any) -> None:
        if self.device_pools is not None:
            self.device_pools.write_field("diag_physics", name, words, level=1)
            return
        host = self.native.get_field("diag_physics", name)
        host[:self.cells] = words.get() if hasattr(words, "get") else words
        _, _, levels = self.native._fields["diag_physics", name]
        self.native.put_field("diag_physics", name, host, level=1, nlevels=levels)

    def operations(self) -> Mapping[str, Callable[[Any], None]]:
        return {OPERATION: self}
