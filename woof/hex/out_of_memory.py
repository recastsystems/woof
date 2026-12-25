"""What a forecast that ran out of memory says: where it was, what it held, and what to change.

THE BREAKAGE THIS PREVENTS (to woof hex 0.7.13): an allocation that failed inside the run was reported as another
program having taken the card between two checks, or as "the physics seam is retired", and on the MPAS suites it was a
bare traceback; none of the three said what to do."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

MIB = 1 << 20

#: The start-time floor's own error: the card never held the run (forecast_door.driver_floor_refusal).
FLOOR = re.compile(r"requires at least (\d+) free device bytes")
_CARD = re.compile(r"OutOfMemoryError|Out of memory allocating|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation|"
                   r"out of memory", re.I)
_HOST = re.compile(r"Unable to allocate|ArrayMemoryError|Cannot allocate memory")
_STAMP = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})[.:](\d{2})[.:](\d{2})")


def find(error: BaseException | None) -> tuple[str, BaseException] | None:
    """('card' or 'host', the error) of an allocation that failed anywhere under ``error``; None for every other error
    and for the start-time floor's."""

    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        text = f"{type(error).__name__}: {error}"
        if FLOOR.search(text):
            return None
        if _HOST.search(text):
            return "host", error
        if _CARD.search(text):
            return "card", error
        if isinstance(error, MemoryError) and not str(error).strip():   # Python's own, which says nothing
            return "host", error
        error = error.__cause__ or error.__context__
    return None


def last_frame(out: Any) -> str | None:
    """The valid time of the newest history file under ``out`` ('2026-12-08 03:00 UTC'), or None."""

    try:
        stamps = [match.groups() for path in Path(out).glob("history*") if (match := _STAMP.search(path.name))]
    except (OSError, TypeError):
        return None
    if not stamps:
        return None
    day, hour, minute, _ = max(stamps)
    return f"{day} {hour}:{minute} UTC"


def _card_use() -> tuple[int, int, int] | None:
    """(this process's pool, everything else held on the card, the card) in bytes, or None where no card answers."""

    try:
        import cupy as cp
        own = int(cp.get_default_memory_pool().total_bytes())
        free, total = cp.cuda.runtime.memGetInfo()
        return own, max(0, int(total) - int(free) - own), int(total)
    except Exception:  # the card may be in no state to answer after the failure
        return None


def _mib(value: int) -> str:
    return f"{value / MIB:,.0f} MiB"


def words(found: tuple[str, BaseException], *, out: Any = None, mpas_suites: bool = False, cards: int = 1,
          regional: bool = False, use: Any = _card_use) -> str:
    """The sentence for :func:`find`'s answer: what ran out and when, what was held, what to change."""

    kind, error = found
    reached = last_frame(out) if out is not None else None
    where = (f"The last history file it wrote is valid at {reached}." if reached is not None
             else "It had written no history file yet.")
    if kind == "host":
        return (f"The forecast ran out of this computer's memory (not the card's): {error}. {where} Close other "
                "programs, run it on a machine with more memory, or run fewer forecasts beside it.")
    held = use()
    holding = ""
    if held is not None:
        own, other, total = held
        holding = f" The forecast held {_mib(own)} of the card's {_mib(total)}."
        if other > 2048 * MIB:
            holding += (f" {_mib(other)} more was held outside its own pool: `nvidia-smi` lists the programs on the "
                        "card.")
    changes = [f"more cards (--devices {','.join(map(str, range(max(2, 2 * cards))))})",
               "a smaller region (--radius-km) or a wider spacing" if regional else "a coarser mesh"]
    if mpas_suites and os.environ.get("GPUWM_FWD_SPEED", "").strip() == "1":
        changes.insert(0, "GPUWM_FWD_SPEED=0, which holds less on the card and is slower")
    return (f"The forecast ran out of card memory while it ran: {str(error).rstrip('.')}.{holding} {where} What makes "
            f"it fit: {'; '.join(changes)}. A run with --checkpoint-hours goes on from its last checkpoint with "
            "--restart-from.")


__all__ = ["FLOOR", "find", "last_frame", "words"]
