"""Radiation over a rank's own columns, its halo filled by the neighbours.

A split run ([devices], tilestream.ranks.RankedRun) steps each rank over its
compute window: the columns it owns plus a halo of its neighbours' columns.
Radiation is per column, so the halo columns of one rank's radiation call
compute the same words its neighbours compute for the columns they own, and
compute them again.  The rank's step instead runs inside :func:`rank_halo`,
and :func:`call_radiation` then asks the adapter for the owned columns only
and has the ranks hand each other the halo columns of every result array
before the driver reads the result (tilestream.radiation_halo).

Nothing changes when no rank halo is active: one card, the [tiles] road, a
sequential ranked step, a capture, or an adapter that cannot compute a column
subset all make the whole-window call exactly as before.
"""
from contextlib import contextmanager
from contextvars import ContextVar

_RANK = ContextVar("gpuwm_radiation_rank_halo", default=None)


def active():
    """The rank halo the current step runs under, or ``None``."""
    return _RANK.get()


@contextmanager
def rank_halo(halo):
    """Run the block (one rank's step) under ``halo``; ``None`` runs it
    without one."""
    token = _RANK.set(halo)
    try:
        yield
    finally:
        _RANK.reset(token)


def call_radiation(radiation, *, atmosphere, fields, state, cfg):
    """One radiation call: the owned columns and a halo exchange under an
    active rank halo that takes this adapter, the whole window otherwise."""
    halo = _RANK.get()
    if halo is not None and halo.owns(radiation):
        return halo.call(radiation, atmosphere=atmosphere, fields=fields,
                         state=state, cfg=cfg)
    return radiation(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg)
