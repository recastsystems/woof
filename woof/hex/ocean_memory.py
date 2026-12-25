"""Card memory of the coupled ocean (``--ocean-mode coupled``), for the checks that admit a run to its card.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.6 to 0.7.13): a coupled run was priced as the same run uncoupled. A 120 km
``gfs_v17`` run with the 1 degree ocean held 13,674 MiB against 11,573 MiB predicted and a 1,539 MiB margin, so a card
with little room past the ask was admitted and could run out part way."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

MIB = 1 << 20

#: What the ocean added on the card per ocean grid point. Measured at 120 km with ``gfs_v17`` in binary32 (0.7.6):
#: 13,674 MiB coupled to the 1 degree ocean (360 x 270 x 75 points) against 11,734 MiB for the same mesh uncoupled. The
#: 60 km ``tempo_edmf`` pair of 30 Nov 2026 added 991 MiB, and the 1/4 degree ocean (1440 x 1080 x 75) ran out under a
#: 28 GiB limit where this asks 30.3 GiB.
MEASURED_ADDED_MIB = 13_674 - 11_734
MEASURED_POINTS = 360 * 270 * 75
BYTES_PER_POINT = MEASURED_ADDED_MIB * MIB / MEASURED_POINTS


def grid_points(path: Any) -> int:
    """Levels x rows x columns of an ocean grid file (``gpuwm-global ocean build-grid``)."""

    import numpy as np

    with np.load(Path(path), allow_pickle=False) as grid:
        rows, columns = grid["kmt"].shape
        levels = int(grid["z_edges_m"].shape[0]) - 1
    return int(rows) * int(columns) * levels


def ocean_bytes(points: int, *, margin: float | None = None) -> int:
    """What an ocean of ``points`` grid points asks of its card, the door's run margin included."""

    from .device_admission import ROUTE_RUN_MARGIN

    fraction = ROUTE_RUN_MARGIN if margin is None else float(margin)
    return int(math.ceil(points * BYTES_PER_POINT * (1.0 + fraction)))


def selected(environ: Mapping[str, str] | None = None) -> tuple[int | None, int]:
    """(the card named for the ocean or None for the atmosphere's, bytes it asks) of this run; (None, 0) uncoupled."""

    env = os.environ if environ is None else environ
    if env.get("WOOF_HEX_OCEAN_MODE") != "coupled":
        return None, 0
    from .ocean_coupled import ENV
    try:
        options = json.loads(env.get(ENV) or "{}")
        points = grid_points(options["grid"])
    except (ValueError, KeyError, OSError, TypeError):   # the coupled ocean's own preflight says what is wrong
        return None, 0
    device = options.get("device")
    return (None if device is None else int(device)), ocean_bytes(points)


def on_card(device: int, first: int = 0, environ: Mapping[str, str] | None = None) -> int:
    """What the ocean asks of ``device`` in a run whose first rank is on card ``first``; 0 where it runs elsewhere."""

    named, need = selected(environ)
    return need if (first if named is None else named) == int(device) else 0


def own_card_refusal(devices: Any, free_of: Any, environ: Mapping[str, str] | None = None) -> str | None:
    """Why the card the run names for the ocean alone does not hold it, or None. ``free_of(card)``: its free bytes."""

    named, need = selected(environ)
    if named is None or not need or named in {int(device) for device in devices}:
        return None
    free = free_of(named)
    if free is None or free >= need:
        return None
    return (f"--coupled-ocean-device {named}: the coupled ocean needs about {need / MIB:,.0f} MiB free on its card and "
            f"card {named} has {free / MIB:,.0f} MiB. Name a card with more free memory, or give a coarser ocean grid.")


__all__ = ["BYTES_PER_POINT", "grid_points", "ocean_bytes", "on_card", "own_card_refusal", "selected"]
