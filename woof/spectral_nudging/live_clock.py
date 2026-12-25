"""Nudging under the adaptive time step: the operator's clock is the step the run just took.

A fixed-step run counts its steps on the card: the kernels read the step number
from the time over dt.  An adaptive run's step changes, so that quotient is not a
step number, and nudging refused the adaptive clock altogether.  Here the host
writes each step's start and length into the operator's clock before the captured
graph is launched, with whether the step refreshes the tendency (fgdt) and
whether it clears it (fgdtzero).  The analyses are interpolated to that time by
the kernels as on a fixed step.  A fixed-step run uses none of this.
"""
from __future__ import annotations

import math

#: The two functions of kernels.cu that derive a step number from a fixed dt, and what they are here.
KERNEL_EDITS = (
    ("""    long long step = llround(clock[0] / clock[1]) + 1;
    return step == 1 || step % cadence == 0;
""", """    return clock[4] != 0.;
"""),
    ("""    return llround(clock[0]/clock[1]) % cadence == 0;
""", """    return clock[5] != 0.;
"""),
)


#: surface_forecast.cu (surface nudging): its step number, step length and refresh
#: schedule, and what they are here.  The host writes the clock as ``[start of the
#: step, its length, refresh, clear]`` before each launch.
SURFACE_EDITS = (
    ("""    double now=clock[0]; int step=(int)llround(now/dt)+1;
""", """    double now=clock[0]; dt=clock[1];
"""),
    ("""    control[0]=step==1 || step%cadence==0;
    control[1]=zero && (step-1)%cadence==0;
""", """    control[0]=clock[2]!=0.;
    control[1]=clock[3]!=0.;
"""),
    ("""    double now=clock[0]-dt;
""", """    double now=clock[0]-clock[1];
"""),
)


def kernel_source(source: str, edits=KERNEL_EDITS) -> str:
    """The kernels with the refresh schedule read from the clock instead of the step number."""
    for old, new in edits:
        if source.count(old) != 1:
            raise RuntimeError("the nudging kernels no longer hold the fixed-step schedule the adaptive clock replaces")
        source = source.replace(old, new)
    return source


def on_record(elapsed: float, times) -> float:
    """``elapsed``, or the analysis time it falls short of by a rounding of the summed steps.

    The kernels pick the analysis pair with ``time <= now``; a step that starts
    1e-9 s before a new pair would take the old pair's start at the new pair's
    time, a jump of a whole analysis interval.
    """
    for time in times:
        if 0. < float(time) - elapsed < 1.e-3:
            return float(time)
    return elapsed


def largest_step(cfg) -> float:
    """The longest step the adaptive clock may take (max_time_step, or WRF's 8 s per km when unset)."""
    top = float(getattr(cfg, "max_time_step", -1) or -1)
    den = int(getattr(cfg, "max_time_step_den", 0) or 0)
    if top > 0:
        return top / den if den > 0 else top
    from woof.core.adaptive_clock import wrf_default_clamps
    return float(max(wrf_default_clamps(cfg.dx, cfg.dy)[1], cfg.dt))


def schedule(elapsed: float, dt: float, fgdt_minutes: float, last_dt: float | None = None) -> tuple[bool, bool]:
    """``(refresh, clear)`` of the step from ``elapsed`` to ``elapsed + dt``; ``last_dt`` is the step before it.

    A refresh every ``fgdt`` minutes, on the first step and on each step that
    reaches a multiple of it: WRF's step 1 and every STEPFG steps, by time.
    The step after such a regular refresh is the one ``fgdtzero`` clears.
    """
    if fgdt_minutes <= 0.:
        return True, False
    period = fgdt_minutes * 60.
    periods = lambda t: math.floor(t / period + 1.e-9)
    done = periods(elapsed)
    return (elapsed <= 1.e-9 or periods(elapsed + dt) > done,
            done > 0 and elapsed - done * period < (last_dt or dt) * (1. - 1.e-9))


def bracketed(elapsed: float, dt: float, start: float, end: float) -> tuple[float, float]:
    """The step inside its analysis interval when only the sum of many uneven steps is off by a rounding.

    The clock ends a step exactly on every analysis time, in whole ticks; the
    model's own elapsed seconds add up floats, so they can pass it by 1e-9 s,
    which the kernels read as a step that left the interval.
    """
    if start - 1.e-3 < elapsed < start:
        elapsed = start
    if end < elapsed + dt < end + 1.e-3:
        dt = end - elapsed
        while elapsed + dt > end:
            dt = math.nextafter(dt, 0.)
    return elapsed, dt
