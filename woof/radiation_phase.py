"""Which step of each radiation interval computes radiation.

Radiation runs every ``radt`` minutes and its fields (outgoing longwave,
cloud cover, surface radiation) are held in between.  WRF's phase computes
them on the step that BEGINS each interval.  A frame is written when a step
ends, so a frame on the hour then carries the clouds and the outgoing
longwave of 15 minutes earlier beside the radar and rain of the hour: a storm
jumps about 30 km back when a reader flips from one map to the other.

A run that does not choose a phase computes radiation on the step that ENDS
each interval, which is WRF's own ``ra_call_offset = -1``.  A frame on a
radiation interval, every frame of an hourly or quarter-hourly history at the
usual 15 minutes, then shows clouds one model step old.  The number of
radiation calls, and their cost, is the same.

An exact-physics run and a strict-numerics run keep WRF's default phase
(``ra_call_offset = 0``, Registry.EM_COMMON), and ``ra_call_offset`` written
in the configuration is always kept.
"""
from __future__ import annotations

from dataclasses import replace

LANDS_ON_OUTPUT = -1

#: GFDL (Eta) longwave and shortwave keep their own call calendar.
_OWN_CALENDAR = frozenset({99})


def unstated_phase(settings) -> int:
    """The ``ra_call_offset`` of a run whose configuration names none.

    ``settings`` is a run's settings by name.  The public run document
    leaves the key out at exactly this value, so a document without it and
    a configuration without it mean the same run.
    """

    from woof import correct_mode
    from woof.config import radiation_scheme_ids_from_settings
    from woof.numerics import strict_promised

    corrections = [settings[key] for key in correct_mode.CORRECTION_KEYS if key in settings]
    # Strict numerics promises WRF's computation for the same namelist, and a
    # namelist that names no ra_call_offset runs WRF's 0 (radiation on the
    # first step of each interval, module_radiation_driver.F).
    if (correct_mode.STRICT or strict_promised()
            or (corrections and not any(value is True for value in corrections))):
        return 0
    schemes = set(radiation_scheme_ids_from_settings(settings)) - {0}
    minutes = float(settings.get("radt") or 0.0) or float(settings.get("radt_minutes") or 0.0)
    return LANDS_ON_OUTPUT if schemes and not schemes & _OWN_CALENDAR and minutes > 0.0 else 0


def with_default_phase(run, chosen: bool):
    """``run`` on the phase its configuration leaves to it, unless one was ``chosen``."""

    from dataclasses import asdict

    wanted = 0 if chosen or run.ra_call_offset else unstated_phase(asdict(run))
    return replace(run, ra_call_offset=wanted) if wanted else run


def call_on_the_first_step(driver, cfg, written_phase: int) -> bool:
    """Ask a resumed driver for radiation at once when its last call was of the earlier phase.

    That run's next call was the step after the interval ended, which this
    one takes on the step that ends the next: without a call here the held
    radiation would be used for two intervals.  Returns whether it was asked.
    """

    from woof import correct_mode

    if (correct_mode.STRICT or driver is None or not getattr(driver, "radiation_active", False)
            or int(getattr(cfg, "ra_call_offset", 0) or 0) != LANDS_ON_OUTPUT
            or int(written_phase or 0) == LANDS_ON_OUTPUT):
        return False
    driver.force_radiation_next_step = True
    return True


def default_phase(domains, raw) -> tuple:
    """``domains`` with the output phase wherever the configuration names none.

    ``raw`` is the configuration as written: its ``[shared]`` table speaks
    for every domain and a ``[[domain]]`` row for its own.
    """

    shared = "ra_call_offset" in (raw.get("shared") or {})
    rows = {int(row.get("grid_id", index + 1)): row for index, row in enumerate(raw.get("domain") or ())}
    return tuple(
        replace(dc, run=with_default_phase(dc.run, shared or "ra_call_offset" in rows.get(int(dc.grid_id), {})))
        for dc in domains)
