"""How many cards wrote a checkpoint, so a resumed run takes the same ones without being told.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.8 to 0.7.13): on the route of the default global physics a checkpoint holds
each card's own columns, so it resumes on the count that wrote it. The door picked that count afresh, from the cards free
at the time: a run that had stopped on two cards was refused on a machine with four, with a message about its partition,
after its kernels were ready. A checkpoint of 0.7.15 names the columns of every card and is cut again for another count
(:mod:`woof.hex.restart_resplit`); an older one resumes on its own. The MPAS suite route's checkpoints hold the whole mesh.
"""
from __future__ import annotations

import pickletools
from pathlib import Path
from typing import Any

#: The key a checkpoint of several ranks carries ahead of its arrays (0.7.15).
KEY = "rank_count"
#: The key of a checkpoint that resumes on any count (:data:`woof.hex.restart_resplit.KEY`).
ANY = "any_count"
_HEAD_BYTES = 1 << 16


def _head(path: Path) -> dict[str, Any]:
    """The first plain key and value pairs of the pickled dict, read from the file's first bytes alone."""

    with path.open("rb") as stream:
        first = stream.read(_HEAD_BYTES)
    found: dict[str, Any] = {}
    key = None
    try:
        for opcode, value, _ in pickletools.genops(first):
            if not isinstance(value, (str, int)) or "UNICODE" not in opcode.name and "INT" not in opcode.name:
                continue
            if key is None:
                if value not in ("schema", KEY, ANY):
                    break
                key = value
            else:
                found[key], key = value, None
    except (ValueError, UnicodeDecodeError):   # the first bytes end inside an item, or this is no pickle
        pass
    return found


def written_on(path: str | Path) -> int | None:
    """The ranks that wrote the checkpoint: 0 for a run on one card without ranks, else their count; None where it is
    no checkpoint of this route."""

    from .drivers.run_cuda_v841_forecast import CHECKPOINT_SCHEMA as ONE_CARD
    from .drivers.samehost_restart_v841 import SCHEMA as RANKS

    path = Path(path)
    head = _head(path)
    if head.get("schema") == ONE_CARD:
        return 0
    if head.get("schema") != RANKS:
        return None
    if KEY not in head:   # written before 0.7.15: the count is the length of the list the arrays are in
        import pickle
        with path.open("rb") as stream:
            return len(pickle.load(stream).get("ranks", ()))
    return int(head[KEY])


def any_count(path: str | Path) -> bool:
    """Whether this checkpoint resumes on another number of cards than wrote it."""

    return bool(_head(Path(path)).get(ANY))


def count_words(written: int, asked: int) -> str:
    """What is wrong and what runs it, for a checkpoint of ``written`` ranks (0: one card) asked to resume on
    ``asked``."""

    names = ",".join(str(card) for card in range(written))
    how = ("leave --samehost-devices (the global door's --devices) out" if written < 2 else
           f"name {written} cards (--samehost-devices {names}, or the global door's --devices), or none, and the run "
           f"takes {written} by itself")
    return (f"this checkpoint was written on {max(written, 1)} card{'s' if written > 1 else ''} and this run has {asked}: with "
            f"this physics one written before 0.8.0 holds each card's own columns and does not say which they are, so it "
            f"resumes on the same count. To resume it {how}. Checkpoints written from 0.8.0 on, and those of the MPAS "
            "physics suites, resume on any count")


__all__ = ["ANY", "KEY", "any_count", "count_words", "written_on"]
