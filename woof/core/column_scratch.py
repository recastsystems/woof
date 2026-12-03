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
"""
from __future__ import annotations

_ARENA: dict[int, object] = {}


def _device() -> int:
    import cupy as cp
    return int(cp.cuda.Device().id)


def borrow(nbytes: int):
    """A uint8 device view of ``nbytes`` from this card's arena, growing the arena when it is smaller."""
    import cupy as cp
    need = max(1, int(nbytes))
    dev = _device()
    buf = _ARENA.get(dev)
    if buf is not None and buf.nbytes >= need:
        return buf[:need]
    _ARENA.pop(dev, None)
    del buf
    buf = cp.empty(need, dtype=cp.uint8)
    _ARENA[dev] = buf
    return buf[:need]


def held_bytes() -> int:
    """Bytes this card's arena holds now (0 when none, or no card answers)."""
    try:
        buf = _ARENA.get(_device())
    except Exception:
        return 0
    return 0 if buf is None else int(buf.nbytes)


def release(device: int | None = None) -> int:
    """Drop the arena of one card (``device``) or of every card; returns the bytes dropped."""
    if device is None:
        freed = sum(int(buf.nbytes) for buf in _ARENA.values())
        _ARENA.clear()
        return freed
    buf = _ARENA.pop(int(device), None)
    return 0 if buf is None else int(buf.nbytes)
