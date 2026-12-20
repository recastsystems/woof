"""The declared card's budget, carried from a door to the processes it starts.

Kept out of :mod:`woof.core.resident_admission` on purpose: that module is
staged in the RW-WPS preparation wheel (``woof.afwa_config`` needs it), and
this scope reads the domain wizard's card table, which the preparation wheel
does not carry.  With it there the wheel's import closure failed to stage
(``tools/build_rw_wps_release.py``: unresolved ``woof.domain_wizard``).
"""
from __future__ import annotations

import contextlib
import os

from woof.core.resident_admission import TILE_BUDGET_ENV

__all__ = ["TILE_BUDGET_ENV", "tile_budget_scope"]


@contextlib.contextmanager
def tile_budget_scope(args):
    """Carry an explicit capacity to supervised workers and prepared stages."""
    card = getattr(args, "card", None)
    gib = getattr(args, "vram_gib", None)
    if args.command not in ("run", "go") or (card is None and gib is None):
        yield
        return
    from woof.domain_wizard import resolve_sizing_budget

    limit = resolve_sizing_budget(card, gib).free_bytes
    previous = os.environ.get(TILE_BUDGET_ENV)
    if previous is not None:
        limit = min(limit, int(previous))
    os.environ[TILE_BUDGET_ENV] = str(limit)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(TILE_BUDGET_ENV, None)
        else:
            os.environ[TILE_BUDGET_ENV] = previous
