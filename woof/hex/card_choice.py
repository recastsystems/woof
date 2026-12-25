"""How many of a machine's cards a run takes when nobody names them: the measured speed of a split, then the memory.

THE BREAKAGE IT PREVENTS (woof hex 0.7.6 to 0.7.13): the plain 60 km globe took every card a machine had. On eight
96 GB cards it stepped a forecast hour in 1.68 s against 3.26 s on one, so seven cards bought 1.9 times the speed. A 3 km
region did the opposite: it ran on one card (248 s a forecast hour) while seven others sat idle (45 s on eight), and a
region over one card's memory was refused without saying how many cards hold it.

What the runs in :data:`SPLIT_SPEED_ROWS` say: a card with about 80,000 columns does about 70 % of the work it does
alone, one with 20,000 about a quarter. A run takes the most cards that still give each one
:data:`COLUMNS_PER_CARD` columns, and more only where the memory of that many does not hold it. ``--devices`` always
wins.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import sys
from typing import Any, Callable, Mapping, Sequence

MIB = 1024**2
#: The fewest columns a card gets when a split is made for speed alone (at 55 levels; see :func:`useful_cards`).
COLUMNS_PER_CARD = 65_536
#: The card counts a run chooses between by itself: every one. THE BREAKAGE IT PREVENTS (0.7.13 and earlier): 1, 2, 4
#: and 8 were the only counts, so a machine with three cards ran on two and one with five to seven ran on four.
COUNTS = (1, 2, 3, 4, 5, 6, 7, 8)
#: A card already holding this share of its memory is somebody else's: a run never takes it by itself.
BUSY_SHARE = 0.15
#: The levels COLUMNS_PER_CARD is stated at: a taller column is more work.
LEVELS = 55


#: Forecast words whose part runs on one card, or changes what several cards hold: a run that gives one keeps one card
#: unless --devices names more.
ONE_CARD_WORDS = ("--fullstep-local-timestep", "--local-timestep", "--stochastic", "--sppt", "--skeb",
                  "--iau-window-seconds", "--iau-increment", "--balance-series", "--jedi-background", "--da-analysis",
                  "--analysis", "--restart-from", "--ocean-mode", "--chemistry-config", "--wind-farms",
                  "--nest-triggers", "--wave-input", "--members", "--tc-climate", "--native-physics-library", "--hosts",
                  "--samehost-devices", "--devices", "--stream-input", "--stop-on-refusal")


def one_card_word(forecast_argv: Sequence[Any]) -> str | None:
    """The first of :data:`ONE_CARD_WORDS` a forecast command gives (either spelling), or None. ``--host-memory on`` is
    one too: the rest of such a run stays in the machine's memory beside one card (woof.hex.host_memory).

    THE BREAKAGE ``--host-memory on`` PREVENTS HERE (0.7.15): a region over its card asked for it through
    ``--forecast-arg`` and was refused before the mesh on the cards it would not use."""

    items = [str(item) for item in forecast_argv]
    for index, item in enumerate(items):
        word, _, value = item.partition("=")
        if word in ONE_CARD_WORDS:
            return word
        if word == "--host-memory" and (value or (items[index + 1] if index + 1 < len(items) else "")).strip() == "on":
            return word
    return None


@dataclass(frozen=True)
class SplitSpeedRow:
    """One measured split: seconds of stepping a forecast hour on ``cards`` cards."""

    mesh: str
    cells: int
    levels: int
    cards: int
    seconds_per_hour: float
    receipt: str

    @property
    def columns_per_card(self) -> int:
        return round(self.cells / self.cards)


_R6 = "woof hex 0.7.6, one host of eight 96 GB cards, 9 Dec 2026"
_REGION = "a 3 km hrrrv5 region of 1,100 km radius, 18 s step, the fast path, 2 h; " + _R6
#: Splits timed on one build and one host.
SPLIT_SPEED_ROWS: tuple[SplitSpeedRow, ...] = (
    SplitSpeedRow("60 km globe", 163_842, 55, 1, 3.256, "gfs_v17, the fast path, 48 h; " + _R6),
    SplitSpeedRow("60 km globe", 163_842, 55, 8, 1.68, "gfs_v17, the default, hours 2 to 4; " + _R6),
    SplitSpeedRow("30 km globe", 655_362, 55, 8, 4.64, "gfs_v17, the default, hours 2 to 4; " + _R6),
    SplitSpeedRow("3 km region", 558_999, 59, 1, 182.12, _REGION),
    SplitSpeedRow("3 km region", 558_999, 59, 2, 94.63, _REGION),
    SplitSpeedRow("3 km region", 558_999, 59, 4, 51.13, _REGION),
    SplitSpeedRow("3 km region", 558_999, 59, 8, 32.45, _REGION),
)


def split_efficiency(row: SplitSpeedRow) -> float:
    """What each card of a split did against the same mesh on one card (1.0: the split is perfect)."""

    alone = next(other for other in SPLIT_SPEED_ROWS if other.mesh == row.mesh and other.cards == 1)
    return alone.seconds_per_hour / row.seconds_per_hour / row.cards


def useful_cards(cells: int, visible: int, *, levels: int = LEVELS, counts: Sequence[int] = COUNTS) -> int:
    """The most cards that each still get :data:`COLUMNS_PER_CARD` columns of 55 levels' work, one at the least."""

    work = float(cells) * max(1.0, float(levels) / LEVELS)
    return max([count for count in counts if count <= int(visible) and (count == 1 or work / count >= COLUMNS_PER_CARD)],
               default=1)


def choose(cells: int, visible: int, *, levels: int = LEVELS, fits: Callable[[int], bool] | None = None,
           several: tuple[bool, str] = (True, ""), counts: Sequence[int] = COUNTS) -> dict[str, Any]:
    """The card count of a run on ``visible`` cards that names none, and why.

    ``fits(count)``: whether each of ``count`` cards holds its share (None: not known here). ``several``: whether this
    host runs one process per card (:func:`woof.hex.rank_processes.supported`); where it does not, ranks are threads of
    one process, slower than one card, so the run stays on one card unless only a split fits."""

    if int(cells) < 1 or int(visible) < 1:
        raise ValueError(f"a run needs a mesh and a card, got {cells} cells on {visible} cards")
    ladder = sorted(count for count in counts if count <= int(visible)) or [1]
    fast = useful_cards(cells, visible, levels=levels, counts=ladder)
    start, reason = fast, "speed"
    if not several[0] and fast > 1:
        start, reason = 1, "one process per card is not available here"
    chosen = start
    if fits is not None:
        chosen = next((count for count in ladder if count >= start and fits(count)), None)
        if chosen is None:
            chosen, reason = ladder[-1], "no count holds it"
        elif chosen > start:
            reason = "memory"
    return {"selected_cards": int(chosen), "visible_cards": int(visible), "columns_per_card": round(int(cells) / chosen),
            "for_speed": int(fast), "reason": reason, "several": several[1]}


def words(choice: Mapping[str, Any], *, cells: int, flag: str = "--devices") -> str:
    """One line for the terminal: the count, why, and how to name another."""

    count, visible = int(choice["selected_cards"]), int(choice["visible_cards"])
    text = f"woof hex: this mesh of {int(cells):,} cells runs on {count} of the {visible} cards here"
    if choice["reason"] == "one process per card is not available here":
        text += (f": several cards run as threads of one process on this host ({choice['several']}), which is slower than "
                 "one card; fast runs on several cards need Linux")
    elif choice["reason"] == "memory":
        text += f": the fewest that hold it ({choice['columns_per_card']:,} columns a card)"
        if choice["several"]:
            text += (f". Ranks are threads of one process on this host ({choice['several']}), which is slow; fast runs on "
                     "several cards need Linux")
    elif count < visible:
        text += (f" ({choice['columns_per_card']:,} columns a card): past that a further card adds little, the 60 km globe "
                 "stepped 1.9 times as fast on eight cards as on one")
    else:
        text += f" ({choice['columns_per_card']:,} columns a card)"
    return text + f". {flag} names the cards yourself."


def free_cards(memory: Mapping[int, Sequence[int]]) -> list[int]:
    """The ordinals of the cards nobody else is using, the freest first. ``memory``: ordinal -> (free, total) bytes.
    Where every card is in use, the one with most room."""

    order = sorted(memory, key=lambda card: (-int(memory[card][0]), card))
    idle = [card for card in order if int(memory[card][1]) - int(memory[card][0]) <= BUSY_SHARE * int(memory[card][1])]
    return idle or order[:1]


def door_cards(cells: int, levels: int, suite: str | None, *, regional: bool,
               memory: Mapping[int, Sequence[int]], several: tuple[bool, str] | None = None) -> dict[str, Any]:
    """The cards a door of the MPAS suite route gives a run that names none, before anything is downloaded.

    Priced by the rank ledger the forecast door admits its ranks with (:func:`woof.hex.mpasphys.rank_ledger.cards_needed`)
    at the free memory of the cards nobody else uses. ``devices`` is the ``--devices`` value, None for one card."""

    from .mpasphys.rank_ledger import cards_needed

    if several is None:
        from .rank_processes import supported
        ok, why = supported()
        several = (ok, "" if ok else why)
    everything = sorted(memory, key=lambda card: (-int(memory[card][0]), card))
    for cards in (free_cards(memory), everything):   # a card somebody else uses is taken only where the others do not do
        free = [int(memory[card][0]) for card in cards]
        need = cards_needed(int(cells), int(levels), suite, free, regional=regional)
        held = {int(row["cards"]) for row in need["by_cards"] if row["fits"]}
        if held:
            break
    choice = choose(cells, len(cards), levels=levels, fits=held.__contains__, several=several)
    count = choice["selected_cards"]
    row = next((row for row in need["by_cards"] if int(row["cards"]) == count), None)
    chosen = sorted(cards[:count])
    return {**choice, "fits": count in held, "cards_needed": need["cards"], "cards_here": len(memory),
            "devices": None if count == 1 else ",".join(map(str, chosen)),
            "required_mib": None if row is None else round(int(row.get("admit_bytes", row["required_bytes"])) / MIB),
            "free_mib": [round(value / MIB) for value in free], "suite": suite, "levels": int(levels),
            "total_mib": [round(int(memory[card][1]) / MIB) for card in cards],
            "cells": int(cells)}


def cards_that_would_do(cells: int, levels: int, suite: str | None, card_bytes: int, *, regional: bool,
                        most: int = 8) -> dict[str, Any] | None:
    """The fewest cards of ``card_bytes`` that hold this mesh on the MPAS suite route: ``{cards, required_mib}``."""

    from .mpasphys.rank_ledger import cards_needed

    need = cards_needed(int(cells), int(levels), suite, int(card_bytes), max_cards=most, regional=regional)
    if not need["cards"]:
        return None
    row = next(row for row in need["by_cards"] if row["cards"] == need["cards"])
    return {"cards": int(need["cards"]), "required_mib": round(int(row.get("admit_bytes", row["required_bytes"])) / MIB)}


def visible_memory() -> dict[int, tuple[int, int]]:
    """Each visible card's (free, total) bytes by the ordinal ``--devices`` takes, read without CUDA; {} when unknown."""

    from .global_door import _visible_card_free, _visible_cards

    for name in ("WOOF_HEX_NO_LOCAL_GPU", "GPUWM_NO_LOCAL_GPU"):
        if os.environ.get(name, "") not in ("", "0"):
            return {}
    total = _visible_cards()
    free = _visible_card_free() if total else []
    return {card: (free[card], total[card]) for card in range(len(total))} if len(free) == len(total) else {}


def say(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


__all__ = ["BUSY_SHARE", "COLUMNS_PER_CARD", "COUNTS", "ONE_CARD_WORDS", "SPLIT_SPEED_ROWS", "SplitSpeedRow", "cards_that_would_do",
           "choose", "door_cards", "free_cards", "one_card_word", "say", "split_efficiency", "useful_cards", "visible_memory", "words"]


#: The runs that ended in a restart of the whole machine: a 15 km globe (2,621,442 cells) on four cards, three times,
#: each time with other cards of the machine at work; the same runs completed with those cards idle.
RESTART_CELLS, RESTART_CARDS = 2_000_000, 4
#: A card at least this busy (percent), or holding :data:`BUSY_SHARE` of its memory, is at work.
WORKING_PERCENT = 20


def machine_cards() -> list[dict[str, Any]]:
    """Every card of this machine, the ones hidden from this process included; [] where nvidia-smi does not answer."""

    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,name",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    cards = []
    for line in out.splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        try:
            cards.append({"index": cells[0], "uuid": cells[1], "percent": int(cells[2]), "used": int(cells[3]),
                          "total": int(cells[4]), "name": ",".join(cells[5:])})
        except (IndexError, ValueError):
            continue
    return cards


def restart_warning(cells: int, devices: Sequence[Any], *, machine: Sequence[Mapping[str, Any]] | None = None,
                    visible: str | None = None) -> str | None:
    """One sentence for a run of the size that restarted a machine whose other cards were at work, or None."""

    ours = [int(card) for card in devices]
    if len(ours) < RESTART_CARDS or int(cells) < RESTART_CELLS:
        return None
    machine = machine_cards() if machine is None else machine
    visible = os.environ.get("CUDA_VISIBLE_DEVICES") if visible is None else visible
    from .card_order import Card, visible_cards
    listed = [Card(int(card["index"]), str(card["uuid"]), (), str(card.get("name", ""))) for card in machine]
    names = visible_cards(listed, {**os.environ, "CUDA_VISIBLE_DEVICES": visible} if visible else
                          {key: value for key, value in os.environ.items() if key != "CUDA_VISIBLE_DEVICES"})
    taken = {names[card].uuid for card in ours if card < len(names)}
    busy = [card["index"] for card in machine
            if str(card["uuid"]) not in taken
            and (card["percent"] >= WORKING_PERCENT or card["used"] >= BUSY_SHARE * card["total"])]
    if not busy:
        return None
    return (f"woof hex: warning: card{'s' if len(busy) > 1 else ''} {', '.join(busy)} of this machine "
            f"{'are' if len(busy) > 1 else 'is'} at work. A 15 km globe on four cards restarted a whole machine three "
            "times while its other cards were at work, and completed with them idle; the cause is not known "
            "(docs/known-issues.md). Finish the other work first where a restart would cost it.")
