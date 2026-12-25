"""One block of card memory that the work areas of the column schemes share.

THE WASTE IT REMOVES (hrrrv5 at 3 km, 59,327 columns, RTX 5090, 21 Dec 2026). A ledger of every CuPy allocation put the
fullest moment of a default run inside the shortwave radiation. Its batch was live there beside two work areas no kernel was
using: the fused MYNN column's (3.3 GB) and the TEMPO phases' (1.2 GB), each held from its first call to the end of the
run. The shortwave batch itself came from CuPy's pool, where a small array that landed in the freed space made the next
call take new memory, so a 12 h run ended with two of them. The three run one after the other on one stream, so they borrow
the same bytes here. Only the addresses the kernels are given change; every result is the same word.

The block is the engine's (:class:`woof.core.transient_block.TransientBlock`): one borrower at a time, and it grows, when
nothing borrows it, to the most any borrower has asked. There is one per card and stream, so rank threads that share a card
keep their own. Strict numerics, the 0.7.13 default (``WOOF_HEX_FAST_DEFAULT=0``) and recordings of the forward run keep the
separate areas; ``GPUWM_HEX_PHYSICS_BLOCK=0`` does the same for any run."""
from __future__ import annotations

import contextlib
import os
import threading
from typing import Any, Iterator

KNOB = "GPUWM_HEX_PHYSICS_BLOCK"
_BLOCKS: dict[tuple[int, int], Any] = {}
_LOCK = threading.Lock()


def enabled(environ: Any = None) -> bool:
    """Whether this run's schemes borrow one block."""

    env = os.environ if environ is None else environ
    if str(env.get(KNOB, "1") or "1").strip().lower() in ("0", "off", "false", "no"):
        return False
    from .mpasphys.binary32_source import form
    return form() == "fast"


def _block(cp: Any, make: bool) -> Any:
    key = (int(cp.cuda.Device().id), int(cp.cuda.get_current_stream().ptr))
    with _LOCK:
        found = _BLOCKS.get(key)
        if found is None and make:
            from woof.core.transient_block import TransientBlock
            found = _BLOCKS[key] = TransientBlock(cp)
    return found


@contextlib.contextmanager
def work_area(cp: Any, owner: str, need: int = 0) -> Iterator[Any]:
    """The block, lent to ``owner`` for one call: carve arrays with ``lease.array(shape, dtype)``. None where this run's
    schemes keep their own areas. What a borrower finds in it is another scheme's: it writes before it reads."""

    if not enabled():
        yield None
        return
    lease = _block(cp, True).lease(owner, int(need))
    try:
        yield lease
    finally:
        lease.close()


@contextlib.contextmanager
def radiation(cp: Any, need: int = 0) -> Iterator[Any]:
    """The engine's radiation solvers borrow the block inside this scope, ``need`` bytes of it. None, and their batches come
    from the pool as before, until a scheme that would otherwise hold its own area has made the block: a suite without one
    keeps no memory between radiation calls."""

    block = _block(cp, False) if enabled() else None
    if block is None:
        yield None
        return
    from woof.core.transient_block import borrowing
    block.high_water = max(int(block.high_water), int(need))
    try:
        with borrowing(block):
            yield block
    finally:
        if block.active is not None:
            block.active.close()


def receipt() -> list[dict[str, int]]:
    """What each block of this process holds (bytes) and how often it grew."""

    with _LOCK:
        return [{"device": device, **block.receipt()} for (device, _), block in sorted(_BLOCKS.items())]


def release() -> None:
    """Give every block back to the pool; the run is over."""

    with _LOCK:
        _BLOCKS.clear()


__all__ = ["KNOB", "enabled", "radiation", "receipt", "release", "work_area"]
