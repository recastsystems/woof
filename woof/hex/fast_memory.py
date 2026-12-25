"""What fast mode's memory adds to a price on the MPAS suite route, and what a run gives back when only that does not fit.

A default run computes in binary32 on every card. The fast path holds work memory that buys speed and changes no result:
the work area of the MYNN-EDMF column and the tracers its transport carries at a time. A run whose card is short of that
memory alone keeps the fast path with small work areas (:data:`SMALL_WORK`). One line of the log says which a run took
and why, and every price (a plan's, a door's, a refusal's) follows the same rule: full areas where the run fits with
them, then full areas with the radiation's narrow batches where such a run was measured, else small ones. A run that
does not fit even then is refused; the refusal names what fits."""
from __future__ import annotations

import os
import sys
from typing import Any, MutableMapping

from . import device_admission as admission

#: ``1``: small work areas; ``0``: never. Unset, a door sets it where the card needs it, for every process of the run.
SMALL_WORK = "WOOF_HEX_FAST_SMALL_WORK"
SWITCH = "GPUWM_FWD_SPEED"


def small_work(environ: Any = None) -> bool:
    """Whether this run's fast path keeps small work areas."""

    env = os.environ if environ is None else environ
    return str(env.get(SMALL_WORK, "") or "").strip().lower() in ("1", "true", "yes", "on")


def narrow_radiation(environ: Any = None) -> bool:
    """Whether the radiation takes 1,024 columns at a time (:data:`woof.hex.compact_memory.RADIATION_WIDE` off)."""

    env = os.environ if environ is None else environ
    return str(env.get("WOOF_HEX_RADIATION_WIDE", "") or "").strip().lower() in ("0", "off", "false", "no")


def radiation_open(environ: Any = None) -> bool:
    """Whether nobody has named the radiation's width yet, neither the user nor :func:`give_back`."""

    env = os.environ if environ is None else environ
    return not str(env.get("WOOF_HEX_RADIATION_WIDE", "") or "").strip()


def automatic(environ: Any = None) -> bool:
    """Whether the card decides the work areas: nobody named :data:`SMALL_WORK`."""

    env = os.environ if environ is None else environ
    return not str(env.get(SMALL_WORK, "") or "").strip()


def planned(suite: str | None, configuration: str) -> tuple[float, Any]:
    """(factor, row) of a run that has not started, in the state its forecast door will give it."""

    return admission.planned_fast_memory(suite, configuration)


def with_fast(required_bytes: int, suite: str | None, *, regional: bool, run_margin: float | None = 0.0,
              small: bool = False, narrow: bool = False, card: Any = None, cells: int | None = None,
              levels: int | None = None) -> int:
    """A binary64 price as the run's own state asks it (unchanged where that state is not fast). ``small``: with small
    work areas; ``narrow``: with full ones and the radiation's narrow batches, where such a run was measured. ``cells``
    and ``levels``: one run alone on its card."""

    factor, row = planned(suite, "limited-area" if regional else "global")
    if row is not None:
        row = (row.small() if small and not small_work() else row.narrow() if narrow and automatic() else row).for_card(card)
    return admission.apply_fwd_speed_memory(int(required_bytes), factor, row, run_margin=run_margin, cells=cells,
                                            levels=levels)


def forms(row: Any) -> tuple[Any, ...]:
    """The forms a run may take of ``row``, the fastest first: full work areas, the same with the radiation's narrow
    batches (where such a run was measured), small work areas. The first the card holds is the run's."""

    if row is None or not automatic():
        return (row,)
    return (row, row.narrow(), row.small()) if row.narrow_runs and radiation_open() else (row, row.small())


def give_back(environ: MutableMapping[str, str] | None = None, row: Any = None) -> bool:
    """Take the next smaller form of this run (every process it starts reads the same word); False when the run is not in
    fast mode, holds small work areas already or the user named the word. ``row``: the price of one run alone on its card;
    where it was measured with narrow radiation batches, those are taken first and small work areas at the next call,
    which leaves the radiation to the card again.

    THE BREAKAGE THIS PREVENTS (0.7.15's candidate): such a run set the whole binary32 default off, so the size of the
    card decided whether a plain run computed in binary64."""

    env = os.environ if environ is None else environ
    if not admission._switch_on(env.get(SWITCH)) or not automatic(env):
        return False
    if row is not None and row.narrow_runs and radiation_open(env):
        env["WOOF_HEX_RADIATION_WIDE"] = "0"
        _NARROWED.append(True)
        return True
    if _NARROWED:
        _NARROWED.clear()
        env.pop("WOOF_HEX_RADIATION_WIDE", None)
    env[SMALL_WORK] = "1"
    return True


#: Holds a word while the narrow radiation batches of this process are :func:`give_back`'s, not the user's.
_NARROWED: list[bool] = []


def narrow_words(asked_bytes: int, narrow_bytes: int, free_bytes: int) -> str:
    mib = 1 << 20
    return (f"woof hex: work areas: full, with radiation batches of 1,024 columns: with batches of 4,096 the run asks "
            f"{asked_bytes / mib:,.0f} MiB free on a card and {free_bytes / mib:,.0f} MiB is free; so it asks "
            f"{narrow_bytes / mib:,.0f} MiB: the same forecast, value for value")


def small_words(asked_bytes: int, small_bytes: int, free_bytes: int) -> str:
    mib = 1 << 20
    return (f"woof hex: work areas: small, because full ones ask {asked_bytes / mib:,.0f} MiB free on a card and "
            f"{free_bytes / mib:,.0f} MiB is free; with small ones the run asks {small_bytes / mib:,.0f} MiB: the same "
            "forecast, a little slower")


def full_words(asked_bytes: int, free_bytes: int) -> str:
    mib = 1 << 20
    if small_work():
        return f"woof hex: work areas: small, as {SMALL_WORK}=1 says"
    return (f"woof hex: work areas: full, because the run asks {asked_bytes / mib:,.0f} MiB free on a card with them and "
            f"{free_bytes / mib:,.0f} MiB is free")


_SAID: list[str] = []


def say(line: str) -> None:
    """The run's one line on its work areas: two gates price a run, the first to know says it."""

    if not _SAID:
        print(line, file=sys.stderr, flush=True)
        _SAID.append(line)


__all__ = ["SMALL_WORK", "SWITCH", "automatic", "forms", "full_words", "give_back", "narrow_radiation", "narrow_words", "planned",
           "radiation_open", "say", "small_words", "small_work", "with_fast"]
