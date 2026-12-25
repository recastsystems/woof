"""One domain's own step count, from the model clock.

WRF counts ITIMESTEP per domain: ``start_em.F`` sets ``grid%itimestep = 0``
when a domain starts, so it is 1 on that domain's first step whenever the
domain starts.  Schemes key their cold start on it (MYNN's turbulent kinetic
energy, the surface layers' first guess, P3's first-step saturation).  A
digital filter restarts the count at each of its phases and at the forecast.
"""
from __future__ import annotations

import numpy as np


def domain_epoch(state) -> float:
    """Model second at which this domain's own step count began."""
    epoch = getattr(state, "_dfi_physics_epoch", None)
    if epoch is None:
        epoch = getattr(state, "domain_start_offset", None)
    return float(epoch or 0.0)


def domain_elapsed(state) -> float:
    """Seconds this domain has run at the start of the step being taken."""
    return float(state.elapsed_seconds) - domain_epoch(state)


def interval_origin(state) -> float:
    """Model second the interval totals, means and extremes of this domain count from.

    WRF counts them from the domain's own start (``curr_secs2``, solve_em.F),
    where the domain's history frames count from too, so a frame closes the
    interval it reports.  A nest that starts by itself during the run writes
    its frames on the run's hours instead (``DomainTicks.interval_origin_ticks``):
    its intervals end there, and the first one opens on its first step.
    Strict numerics keeps WRF's clock.
    """
    own = domain_epoch(state)
    origin = getattr(state, "_interval_origin", None)
    if origin is None or getattr(state, "_dfi_physics_epoch", None) is not None:
        return own
    from woof.core.nwp_diagnostics import native_window
    return own if native_window() else float(origin)


def interval_seconds(state) -> float:
    """Seconds from :func:`interval_origin` to the start of the step being taken."""
    return float(state.elapsed_seconds) - interval_origin(state)


def domain_itimestep(state, dt) -> int:
    """WRF's one-based ITIMESTEP of the step being taken."""
    return int(np.floor(domain_elapsed(state) / float(dt) + 0.5)) + 1
