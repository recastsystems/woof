"""TEMPO over a long model step on the column route, EXPERIMENTAL and OPT-IN: semi-Lagrangian sedimentation,
one call per inner step, or TEMPO sub-cycled inside the step.

WHAT IT IS FOR: the column route calls TEMPO once over the whole model step, and TEMPO picked over an
ArWen-route suite went non-physical at long steps (120 km globe, 9 Nov 2026: stopped at 600 s, rain water
still growing at 300 s, bounded at 150 s), so the hex door caps such suites at 150 s.  The cause, measured
1 Dec 2026 by replaying one dumped call of the 120 km globe at 720 s: the explicit sedimentation.  It
sub-steps by the fall-speed Courant number but holds every fall speed at its value from the start of the
call, so over a long call the rain that falls into a level holding only drizzle (slow fall speed) cannot
leave it: rain water 0.20 -> 20.95 g/kg in level 2 of one column in one 720 s call.  The same call with the
semi-Lagrangian sedimentation (fall speeds recomputed from the moved mass after every sub-step) gives
2.17 g/kg, and five 144 s calls give 3.20 g/kg.

THE OPTIONS (RunConfig words; the hex door's ``--physics`` words of the same names):

* ``tempo_sedi_semi``: 1 turns on the forward semi-Lagrangian, mass-conserving sedimentation of Juang and
  Hong (2010, Mon. Wea. Rev. 138, 1778-1791) that TEMPO carries for rain and graupel (and hail), the GFS
  ``sedi_semi`` option, here applied to snow and cloud ice as well (kernel flag 2), with sub-steps of up to
  ``decfl`` fall-speed Courant numbers.  A model step of ``dt`` then makes ``max(nint(dt / inner), 1)``
  calls of ``dt / n``, ``inner`` 300 s (GFS ``dt_inner``), as the GFS physics driver counts them: 360 s is
  one call, 720 s two.  -1 (the default) and 0 keep the explicit sedimentation.
* ``tempo_decfl``: the Courant number one semi-Lagrangian sub-step may span; 0 (default) is TEMPO's 10
  (GFS ``decfl``, TEMPO's ``semi_sedi_factor``).
* ``tempo_inner_seconds``: the inner step.  Above 0 with the explicit sedimentation, a step longer than it
  calls TEMPO ``ceil(dt / inner)`` times at ``dt / n`` seconds, the state carried in place between the calls
  on the GPU, surface precipitation summed, hail maxima folded, reflectivity formed on the last call only
  (the inner microphysics step of the GFS physics driver and of MPAS-A's ``n_microp``, written here from that
  description).  0 (default) is off with the explicit sedimentation, 300 s with the semi-Lagrangian one.

THE DEFAULT IS UNCHANGED: with none of these words set, every step, however long, takes the one explicit
TEMPO call per model step the engine always made; no process-environment word turns any of it on.
``tempo_profile = "gfs_v17"`` (woof.core.tempo_profile) sets its own sedimentation and inner-step rule, as
GFS v17 runs TEMPO, and does not read this module's defaults.

This module deliberately publishes no "long-step" identity and no default inner step.  THE BREAKAGE THAT
PREVENTS: a hex door that finds ``tempo-arwen-column-long-step-v1`` retires its 150 s TEMPO whole-step cap,
and one that finds a default inner step hands the engine its table's inner step on any step above it; either
would move ``tempo_edmf``'s default step and TEMPO call count without anyone asking.  It publishes
:data:`SEMI_LAGRANGIAN_IDENTITY`, which only says the engine reads ``tempo_sedi_semi`` and ``tempo_decfl``.
"""
from __future__ import annotations

import math

#: The longest single TEMPO call with the explicit sedimentation measured bounded on the column route (120 km
#: globe, 9 Nov 2026).
EXPLICIT_LONGEST_SECONDS = 150.0
#: The inner step with the semi-Lagrangian sedimentation: the GFS v17 physics driver's ``dt_inner``.
SEMI_INNER_SECONDS = 300.0
#: TEMPO's own ``semi_sedi_factor`` (the GFS ``decfl``): the Courant number one sub-step may span.
DEFAULT_DECFL = 10
#: The kernel's ``semi_sedi_flag`` for rain, graupel, hail, snow and cloud ice (1 is TEMPO's rain, graupel and
#: hail only).
SEMI_KERNEL_FLAG = 2
#: The RunConfig word (and the hex door's ``--physics`` word) that sets the inner step.
INNER_WORD = "tempo_inner_seconds"
#: An engine that publishes this reads ``tempo_sedi_semi`` and ``tempo_decfl`` and, when asked, takes a long
#: step in one semi-Lagrangian call per inner step (the door passes those words only to such an engine).
SEMI_LAGRANGIAN_IDENTITY = "tempo-arwen-column-semi-lagrangian-v1"


def _positive_seconds(raw, what: str) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{what}={raw!r} is not a number of seconds") from None
    if not (value > 0.0) or not math.isfinite(value):
        raise ValueError(f"{what}={raw!r} must be a positive finite number of seconds")
    return value


def sedi_semi_flag(dt: float, cfg=None) -> int:
    """The kernel's ``semi_sedi_flag`` for a model step of ``dt`` seconds: :data:`SEMI_KERNEL_FLAG` only when
    RunConfig ``tempo_sedi_semi`` is 1, else 0 (the explicit sedimentation, the default)."""
    word = int(getattr(cfg, "tempo_sedi_semi", -1))
    return SEMI_KERNEL_FLAG if word > 0 else 0


def decfl(cfg=None) -> int:
    """The semi-Lagrangian sub-step's Courant limit: RunConfig ``tempo_decfl`` when above 0, else TEMPO's 10."""
    value = int(getattr(cfg, "tempo_decfl", 0) or 0)
    return value if value > 0 else DEFAULT_DECFL


def inner_seconds(cfg=None, *, semi: bool = False) -> float | None:
    """The inner TEMPO step this run takes: RunConfig ``tempo_inner_seconds`` when above 0, else
    :data:`SEMI_INNER_SECONDS` with the semi-Lagrangian sedimentation, else None (off: one TEMPO call per
    model step)."""
    configured = float(getattr(cfg, INNER_WORD, 0.0) or 0.0)
    if configured > 0.0:
        return _positive_seconds(configured, INNER_WORD)
    if semi:
        return SEMI_INNER_SECONDS
    return None


def substep_count(dt: float, seconds: float | None = None, *, cfg=None) -> int:
    """How many TEMPO calls a step of ``dt`` seconds makes.

    With the semi-Lagrangian sedimentation (:func:`sedi_semi_flag`): ``max(nint(dt / inner), 1)``, the GFS
    physics driver's count (inner 300 s: one call up to 449 s).  With the explicit sedimentation: 1 when the
    inner step is off or ``dt`` is at or under it, else ``ceil(dt / inner)``."""
    semi = seconds is None and sedi_semi_flag(dt, cfg) != 0
    limit = inner_seconds(cfg, semi=semi) if seconds is None else _positive_seconds(seconds, "seconds")
    if semi:
        return max(int(math.floor(float(dt) / limit + 0.5)), 1)
    if limit is None or float(dt) <= limit:
        return 1
    return int(math.ceil(float(dt) / limit - 1.0e-9))
