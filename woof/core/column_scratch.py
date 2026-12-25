"""One device scratch arena shared by the column schemes that run one after another inside a physics step.

The SA-TKE-EDMF launch workspace (satmedmf), the GFS SAS workspace (sas) and the NSCV shallow-convection workspace
(shcu_nscv) are pure scratch: each kernel writes every slot it reads within its own launch, and nothing outside the
launch reads them.  Each scheme used to keep its own cached buffer for the life of the run, so the card held all
three at once although only one is ever in use: on the 60 km globe at 127 levels (x1.163842, tempo_edmf, plain)
4.0 GiB + 3.5 GiB + 0.5 GiB of the 38.6 GiB the pool held at its peak (MEASURED 1 Dec 2026, CuPy pool census by
call site).  They now borrow one buffer per card, as large as the largest request and never copied: a borrow hands
out the first ``nbytes`` of it, and a larger request replaces it (the old contents are not kept: scratch).

The schemes run in order on one stream, so a later scheme's launch is queued behind the earlier one's; the words
every scheme computes are the ones it computed with its own buffer.  ``held_bytes`` lets the SA-TKE-EDMF budget count
the arena as memory it may reuse, as it counted its own cached buffer.

One card may step more than one window at a time: the tile buffers of a ``[tiles]`` run each have a stream, and two
ranks of ``[devices]`` may share a card, each with a thread and a stream.  Kept scratch is safe there only when no
two launches use it at once.  A thread keeps an arena of its own, and a thread that comes back on another stream
queues that stream behind the one it borrowed on last (:func:`take_turn`).  THE BREAKAGE THIS PREVENTS (MEASURED
21 Dec 2026, 150 x 150 x 49 at 3 km, two ranks on one card): WSM6 columns of both ranks shared one kept workspace, and
after its second call potential temperature was up to 11.9 K and vapour up to 8.8 g/kg off.
"""
from __future__ import annotations

import threading

_ARENA: dict[tuple[int, int], object] = {}
#: (scratch, card, thread) -> the stream that thread last used the scratch on.
_LAST_STREAM: dict[tuple, object] = {}


def take_turn(scratch, *, every_thread: bool = False) -> None:
    """Queue the current stream behind the last one that used ``scratch`` on this card.

    ``every_thread`` orders the threads of the card as well; the caller must then hold one lock from here until its
    launches are issued.  Nothing is queued on the usual single stream, nor inside a graph capture, whose caller has
    already ordered the capturing stream."""
    import cupy as cp
    stream = cp.cuda.get_current_stream()
    if stream.ptr and stream.is_capturing():
        return
    key = (scratch, _device(), None if every_thread else threading.get_ident())
    last = _LAST_STREAM.get(key)
    if last is stream:
        return
    if last is not None and last.ptr != stream.ptr:
        stream.wait_event(last.record())
    _LAST_STREAM[key] = stream


def _forget_finished_threads() -> None:
    alive = {thread.ident for thread in threading.enumerate()}
    for key in [key for key in tuple(_ARENA) if key[1] not in alive]:
        _ARENA.pop(key, None)


def _device() -> int:
    import cupy as cp
    return int(cp.cuda.Device().id)


def borrow(nbytes: int):
    """A uint8 device view of ``nbytes`` from this thread's arena on this card, growing it when it is smaller."""
    import cupy as cp
    need = max(1, int(nbytes))
    key = (_device(), threading.get_ident())
    take_turn("column arena")
    buf = _ARENA.get(key)
    if buf is not None and buf.nbytes >= need:
        return buf[:need]
    _ARENA.pop(key, None)
    del buf
    _forget_finished_threads()
    buf = cp.empty(need, dtype=cp.uint8)
    _ARENA[key] = buf
    return buf[:need]


def held_bytes() -> int:
    """Bytes this thread's arena holds on this card now (0 when none, or no card answers)."""
    try:
        buf = _ARENA.get((_device(), threading.get_ident()))
    except Exception:
        return 0
    return 0 if buf is None else int(buf.nbytes)


def release(device: int | None = None) -> int:
    """Drop this thread's arena on one card (``device``), or every arena; returns the bytes dropped."""
    if device is None:
        freed = sum(int(buf.nbytes) for buf in tuple(_ARENA.values()))
        _ARENA.clear()
        _LAST_STREAM.clear()
        return freed
    buf = _ARENA.pop((int(device), threading.get_ident()), None)
    return 0 if buf is None else int(buf.nbytes)
