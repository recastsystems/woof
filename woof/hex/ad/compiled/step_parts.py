"""One dynamics step's reverse in parts that fit the card, each part recorded by a forward of its own.

THE COST THIS REMOVES (hex 0.7.12, ``sensitivity --suite gfs_v17``, 120 km, a 32 GB card, 19 Dec 2026): the step's tape
does not fit the card beside the physics, so every array the reverse reads went to the host and, from 4 MiB up, to a
file, and came back one at a time. That was 186 s of a step's 255 s reverse. A forward of the dynamics alone takes a few
seconds, so the step runs forward once for each part instead, keeps on the card only what that part's reverse reads, and
reverses the part before the next forward starts. The last part goes first, as in any reverse.

The engine (``NativeCompiledAdjointEngine``, host offload) names a buffer by the order in which the step first touched
it. The same step from the same start touches its buffers in the same order, so the gradients one part leaves are found
by the next. :class:`StepParts` holds that order to it: each operation of a forward is compared with the measured one.
"""
from __future__ import annotations

from typing import Any, Hashable

ALIGN = 256   # the arena's alignment (engine._TAPE_ARENA_ALIGN)


class StepParts:
    """The operations of one step's forward in order, and what each keeps for its reverse.

    ``base`` is the first buffer number a step may give; those below it are the arrays that never change. With
    ``part`` None a forward is measured: nothing is kept. With ``part`` (lo, hi) the operations lo to hi - 1 are kept
    and every operation is compared with ``measured``."""

    def __init__(self, base: int):
        self.base = int(base)
        self.part: tuple[int, int] | None = None
        self.measured: list[tuple[Hashable, dict]] | None = None
        self.start(None)

    def start(self, part: tuple[int, int] | None, measured: list | None = None) -> None:
        """Before a forward from the step's start."""
        if measured is not None:
            self.measured = measured
        self.part, self.no, self.differs = part, 0, None
        self._ops: list[tuple[Hashable, dict]] = []
        self._touched: list[int] = []
        self._keeps: dict[Hashable, int] = {}
        self._version: dict[int, int] = {}

    # ---- what the engine says while the forward runs
    def keeping(self) -> bool:
        """Whether the operation being recorded belongs to the part this forward keeps."""
        return self.part is not None and self.part[0] <= self.no < self.part[1]

    def touched(self, bid: int) -> None:
        self._touched.append(bid - self.base if bid >= self.base else -1)

    def wrote(self, bid: int) -> None:
        self._version[bid] = self._version.get(bid, 0) + 1

    def keeps(self, bid: int, elem_off: int, shape: tuple, strides: tuple, nbytes: int) -> None:
        """The operation reads this array in its reverse: its values until the next write of the buffer count once."""
        if self.part is None:
            key = (bid, self._version.get(bid, 0), elem_off, tuple(shape), tuple(strides))
            self._keeps[key] = -(-int(nbytes) // ALIGN) * ALIGN

    def takes(self, name: str) -> bool:
        """The operation is complete: True when its reverse is kept."""
        mine, no = (name, tuple(self._touched)), self.no
        kept = self.keeping()
        if self.part is None:
            self._ops.append((mine, self._keeps))
            self._keeps = {}
        elif self.differs is None and (no >= len(self.measured) or self.measured[no][0] != mine):
            self.differs = (no, name)
        self._touched = []
        self.no += 1
        return kept

    def finish(self) -> bool:
        """After a forward: True when it was the measured step, operation for operation (a measuring one always is)."""
        if self.part is None:
            self.measured = self._ops
            return True
        if self.differs is None and self.no != len(self.measured):
            self.differs = (self.no, "the end of the step")
        return self.differs is None


def split(measured: list[tuple[Hashable, dict]], room: int) -> list[tuple[int, int, int]]:
    """(lo, hi, bytes) of the parts, last part first: as many operations as ``room`` bytes hold, from the end. An
    operation larger than ``room`` is a part of its own."""
    parts, hi = [], len(measured)
    while hi > 0:
        seen: set = set()
        used, lo = 0, hi
        while lo > 0:
            new = {k: n for k, n in measured[lo - 1][1].items() if k not in seen}
            more = sum(new.values())
            if lo < hi and used + more > room:
                break
            seen.update(new)
            used += more
            lo -= 1
        parts.append((lo, hi, used))
        hi = lo
    return parts
