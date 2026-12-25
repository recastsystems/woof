# SPDX-License-Identifier: Apache-2.0
"""LT1: the limited step of the scalars writes every ring of a region that the boundary only nudges.

A region's outer rings are 1 to 5, nudged toward the boundary files, and 6 to 7, set from them. Water, cloud and rain
take three Runge-Kutta stages; the third, the limited one, starts again from the values at the start of the step.
MPAS-A copies its result back into the cells with ``bdyMaskCell <= nSpecZone`` (atm_advance_scalars_mono,
mpas_atm_time_integration.F:5771 of v8.4.2). nSpecZone is 2, the WIDTH of the specified zone; the rings the specified
zone does not cover are those up to nRelaxZone, 5. Rings 3 to 5 therefore keep the second stage's values: they have
moved half a step, by a step without a limiter, and what crosses from ring 3 to ring 2 in the limited step was never
taken from ring 3.

The pull toward the boundary file has a second fault of the same kind. Its filter term evens out scalars - driving between
neighbours (atm_bdy_adjust_scalars_work, :8305-8416), so where the file holds a cloud the model does not have, the dry
cells beside it are asked for cloud they do not hold, go below zero and are set back to zero: water from nothing. LT1 gives
the neighbours the part a cell can give (``regional_bdy_adjust_scalars_held_v841``); a cell that can give all of it has the
native words.

THE BREAKAGE THIS PREVENTS: 0.137 mm/h of water made over a 3 km box of Iowa (21 May 2024 12Z, 6 h, HRRR edges), 56 % of it by
the pull; an even source in rings 3 to 5 arrived at half its size. With both the source arrives whole and no water is made.

One number carries the first: the last ring the limited step writes, handed to the kernels as their ``regional`` argument, so
both forms run the same kernel text. 5 is the default. 2, the native number, and the native pull are kept by an exact run
(:func:`follow_native_exact`), by strict numerics (the proof mode against native MPAS-A) and by a recording for the
derivative kernels, whose copy-back is of the native rings (data/record-routes.v1.json). ``WOOF_HEX_MPAS_LT1=0`` keeps the native
rings in any run and ``=1`` asks for the corrected ones.
"""
from __future__ import annotations

import os

from .regional_v841 import N_RELAX_ZONE, N_SPEC_ZONE

FINDING = "LT1"
ENV = "WOOF_HEX_MPAS_LT1"


def corrected() -> bool:
    """Whether this run's limited step writes rings 3 to 5."""
    word = os.environ.get(ENV, "").strip()
    if word in ("0", "1"):
        return word == "1"
    if word:
        raise ValueError(f"{ENV} must be 0 or 1, got {word!r}")
    from . import numerics
    return not numerics.is_strict()


def last_ring() -> int:
    """The last ring (``bdyMaskCell``) the limited scalar step writes."""
    return int(N_RELAX_ZONE if corrected() else N_SPEC_ZONE)


def pull_kernel() -> str:
    """The kernel of the pull toward the boundary file: LT1's, which takes from a cell no more than it holds, or the native one."""
    return "regional_bdy_adjust_scalars_held_v841" if corrected() else "regional_bdy_adjust_scalars_compute_v841"


def follow_native_exact() -> bool:
    """An exact run keeps native MPAS-A's rings: sets ``WOOF_HEX_MPAS_LT1=0`` for this process and those it starts, unless
    the user set the word. Returns whether it set it."""
    if os.environ.get(ENV, "").strip():
        return False
    os.environ[ENV] = "0"
    return True


def receipt() -> dict:
    """What a limited-area run's receipt says of it."""
    on = corrected()
    return dict(applied=on, last_ring=last_ring(),
                what="the limited step of water, cloud and rain writes the nudged rings 1 to 5 of the region's edge, and the "
                     "pull toward the boundary file takes from a cell no more than it holds",
                why="native MPAS-A v8.4.2 stops at ring 2, rings 3 to 5 keep the half step before it, and its pull takes cloud "
                    "from cells that have none: both make water",
                off=None if on else f"{ENV}=0 (an exact run sets it)" if os.environ.get(ENV, "").strip() else "strict numerics")
