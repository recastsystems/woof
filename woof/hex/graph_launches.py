"""How many CUDA graphs this process launched, by kind: what a rank's receipt says ran (``graphs``).

THE BREAKAGE THIS PREVENTS (audit of woof hex 0.7.13): the rank receipt said ``graphs: False`` as a literal, whatever
ran, so it could not show whether the acoustic segment graphs replayed on several cards."""
from __future__ import annotations

_LAUNCHES: dict[str, int] = {}


def launched(kind: str) -> None:
    """One launch of a graph of ``kind``."""
    _LAUNCHES[kind] = _LAUNCHES.get(kind, 0) + 1


def launches() -> dict[str, int]:
    """The launches so far in this process, by kind; empty where none ran."""
    return dict(_LAUNCHES)
