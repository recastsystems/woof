"""The scratch the default physics holds on the card, and the smaller one a run takes where the card is short.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.8 to 0.7.13): the plain 60 km globe asked 31,600 MiB free, all an idle 32 GB card
has, so a card that also drives a display was refused.

The fast ``gfs_v17`` physics keeps one block of scratch for its boundary layer and its convection
(``woof.core.gfs_v17_fast_kernels.SharedScratchArena``). With room it is large enough for every column at once: 23,976
bytes a column at 55 levels, 3,746 MiB at 60 km. A card runs about 256 threads a multiprocessor at a time in these
kernels, 43,520 on a 32 GB card, so columns past that wait for a thread and their scratch buys nothing. Where the card has
no room for the large block, the run holds :data:`COMPACT_MIB` (44,700 columns at a time) and works through the rest in
turn: the same arithmetic on every column, so the same forecast. A card with room keeps the large block.
"""
from __future__ import annotations

import os
import sys
from typing import MutableMapping

MIB = 1 << 20
#: The engine's own word for the block's size (MiB).
ENV = "WOOF_FAST_ARENA_CAP_MIB"
#: The price key of the runs that hold the block: the binary32 state of ``gfs_v17``.
SUITE = "gfs_v17:binary32"
#: Bytes a column takes at 55 levels, the larger of the boundary layer's (23,976) and the convection's (20,120), and what
#: each further level adds (``satmedmf_f32_fast_capacity``: 54,792 bytes at 127 levels).
BYTES_55, BYTES_PER_LEVEL = 23_976, 428
#: The block a run short of memory holds.
COMPACT_MIB = 1024
#: Above 64 levels, and past this many values, the engine bounds and releases the block by its own rule.
MAX_LEVELS, MAX_VALUES = 64, 20_000_000
#: The largest size whose price is a run that held the whole block (60 km); a larger mesh is priced on from there.
PRICED_CELLS = 163_842


def full_bytes(cells: int, levels: int) -> int:
    """The block's size when every one of ``cells`` columns has its own scratch."""

    columns = -(-int(cells) // 32) * 32
    return columns * (BYTES_55 + (int(levels) - 55) * BYTES_PER_LEVEL)


def saving_bytes(cells: int, levels: int, suite: str | None) -> int:
    """What the compact block leaves of the card's memory against the runs the price of ``suite`` is read from; 0 for
    another suite, and where the engine's own rule or the user's word sets the size."""

    if suite != SUITE or int(levels) > MAX_LEVELS or int(cells) * int(levels) > MAX_VALUES:
        return 0
    named = os.environ.get(ENV, "").strip()
    if named and not _ours():
        return 0
    return max(0, full_bytes(min(int(cells), PRICED_CELLS), levels) - COMPACT_MIB * MIB)


_MARK = "WOOF_HEX_COMPACT_SCRATCH"   # set beside ENV by this module, so a process it starts prices the run the same way


def _ours() -> bool:
    return os.environ.get(_MARK, "") == "1"


def settle(cells: int, levels: int, suite: str | None, *, required_bytes: int, free_bytes: int,
           environ: MutableMapping[str, str] | None = None) -> str | None:
    """Give this run the block its card has room for: the compact one where ``free_bytes`` does not hold the price
    (``required_bytes``, stated with the compact block) and the rest of the large one. Returns the words, or None."""

    env = os.environ if environ is None else environ
    saving = saving_bytes(cells, levels, suite)
    if not saving or env.get(ENV, "").strip() or int(free_bytes) >= int(required_bytes) + saving:
        return None
    env[ENV], env[_MARK] = str(COMPACT_MIB), "1"
    return (f"woof hex: {free_bytes / MIB:,.0f} MiB is free on the card, so the physics keeps {COMPACT_MIB:,} MiB of scratch "
            f"instead of {(saving + COMPACT_MIB * MIB) / MIB:,.0f} MiB: the same forecast, its columns taken in turns")


def say(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


__all__ = ["COMPACT_MIB", "ENV", "full_bytes", "say", "saving_bytes", "settle"]
