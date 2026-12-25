"""``--radiation-seconds`` on gfs_v17: the period GFS v17's own physics group calls its radiation on.

THE BREAKAGE THIS PREVENTS (0.7.0 to 0.7.13): the engine's GFS host reads the period from its own table (fhswr = fhlwr =
3600 s) and takes no argument for it, so ``--radiation-seconds 1800`` ran hourly radiation whatever the run named.

The host keeps the period as a value of its pool, read again at every step by the call test (``radiation_due``), the solar
time (``time_scalars``) and the between-calls sun correction (``dcyc2t3``), so setting that one value moves all three
together.  The host is built at the seam's first step and again on a resume; the period is therefore set before each call.
At the default 3600 s nothing is installed and the run is the one it was.
"""
from __future__ import annotations

from typing import Any

#: GFS v17's own period, seconds (fhswr = fhlwr).
OWN_SECONDS = 3600.0
_PERIODS = ("period_of_shortwave_radiation_calls", "period_of_longwave_radiation_calls")
_STEPS = ("number_of_timesteps_between_shortwave_radiation_calls", "number_of_timesteps_between_longwave_radiation_calls")


def set_period(host: Any, seconds: float) -> None:
    """Give a GFS host the period, as the nearest whole number of its steps (the sun is averaged over the time a call
    stands for, so the period is the time between two calls); a no-op when it holds it already."""
    fields = host.f
    steps = max(int(round(float(seconds) / float(host.dt))), 1)
    held = steps * float(host.dt)
    if float(fields[_PERIODS[0]]) == held:
        return
    for name in _PERIODS:
        if name in fields:
            fields[name] = held
    for name in _STEPS:
        fields[name] = steps


def install(seam: Any, seconds: float) -> bool:
    """Hold ``seam``'s GFS physics group to a radiation call every ``seconds``; whether anything was installed."""
    if not getattr(seam, "_gfs_group", False) or float(seconds) == OWN_SECONDS:
        return False
    from .moving_gfs_v17 import build_host

    run = seam._run_gfs_group

    def with_period(**inputs: Any) -> Any:
        set_period(build_host(seam), seconds)
        return run(**inputs)

    seam._run_gfs_group = with_period
    return True
