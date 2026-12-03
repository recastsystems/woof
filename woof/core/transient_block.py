"""One device byte buffer that scheme-local scratch of disjoint lifetimes borrows.

THE WASTE IT REMOVES (perf/308-hrrr-suite-memory, 26 Nov 2026).  A pool ledger of
the HRRR suite (Thompson mp28, MYNN gsd_41, RUC, legacy RRTMG) at 316 x 306 x 49 on
an RTX PRO 6000, every CuPy allocation by its call site, put the forecast's pool peak
at 16.6 GiB, and two scheme workspaces held 11.9 GiB of it at the same moment:

* MYNN's declared workspace, 5.27 GiB (37 slots from ``DomainState.scratch``), held
  for the whole run although every slot in it is written before it is read inside
  one ``mynn_pbl_step`` (preflight ``ScratchSlotLifetime`` "write_before_read",
  enforced by ``MynnPblScratch.poison``);
* the legacy RRTMG batched chain's per-call workspace (``SWBatchScratch`` and
  ``LWBatchScratch`` ``take`` slots, 5.0 GiB for the shortwave at the 4-wave width),
  which lives only inside one engine call.

The two never run at once: they are issued one after the other on the domain's one
stream.  So both now borrow the same bytes: the peak holds the larger of the two,
not their sum.  The arithmetic is untouched -- only the addresses the kernels are
handed change -- so the forecast is byte for byte the same.

HOW.  ``DomainState.transient_block()`` returns this object.  A scheme opens a
:class:`Lease` for the length of its call and carves its slots from offset 0 with
:meth:`Lease.take`.  One lease at a time: a second ``lease`` while one is open
raises, which is the breakage the guard names (two schemes writing one buffer,
silent corruption).  A lease that asks for more than the block holds gets the rest
from the pool for that call and the block is grown to the high-water mark at the
next lease, when nothing borrows it; growing frees the cached pool blocks once
(``free_all_blocks``) so the old block and the overflow go back to the driver
instead of staying in the pool's cache.

Stream rule: a lease's kernels and the next lease's kernels must be ordered on one
stream (a domain's physics is).  ``TRANSIENT_BLOCK`` is set per call by the legacy
radiation adapter, so the radiation engines borrow from the calling domain's block.
"""
from __future__ import annotations

import contextlib
import threading

import numpy as np

#: Byte alignment of every carved slot (the CuPy pool's own allocation unit).
ALIGN = 512
#: The block grows in whole MiB, so a few bytes of drift do not reallocate it.
GROW_QUANTUM = 1 << 20


def _round_up(n: int, unit: int) -> int:
    return -(-int(n) // unit) * unit


class TransientBlock:
    """The borrowed device buffer of one domain (see the module docstring)."""

    def __init__(self, xp):
        self.xp = xp
        self.buffer = None
        #: The most bytes any lease has asked for (carved plus overflow).
        self.high_water = 0
        self.active = None
        #: Receipt counters: block reallocations and bytes served from the pool.
        self.grows = 0
        self.overflow_bytes = 0

    @property
    def capacity(self) -> int:
        return 0 if self.buffer is None else int(self.buffer.nbytes)

    def lease(self, owner: str, need: int = 0) -> "Lease":
        if self.active is not None and self.active.owner == owner:
            # A scheme never nests its own calls: a lease of the same owner
            # still open is one an exception left behind; its views are dead.
            self.active.close()
        if self.active is not None:
            raise RuntimeError(
                f"transient block: {owner!r} asked for a lease while "
                f"{self.active.owner!r} holds it; two schemes would write the "
                "same bytes (woof.core.transient_block)")
        want = max(int(self.high_water), int(need))
        if want > self.capacity:
            self.buffer = None
            if self.xp.__name__ == "cupy":
                self.xp.get_default_memory_pool().free_all_blocks()
            self.buffer = self.xp.empty(_round_up(want, GROW_QUANTUM), dtype=np.uint8)
            self.grows += 1
        lease = Lease(self, owner)
        self.active = lease
        return lease

    def receipt(self) -> dict:
        return {"capacity_bytes": self.capacity, "high_water_bytes": int(self.high_water),
                "grows": int(self.grows), "overflow_bytes": int(self.overflow_bytes)}


class Lease:
    """One scheme call's borrowing of a :class:`TransientBlock`."""

    def __init__(self, block: TransientBlock, owner: str):
        self.block = block
        self.owner = owner
        self.offset = 0
        self.closed = False

    def take(self, nbytes: int) -> object:
        """``nbytes`` (uint8) carved after everything this lease took before."""
        if self.closed:
            raise RuntimeError(f"transient block: {self.owner!r} took from a closed lease")
        nbytes = int(nbytes)
        start = _round_up(self.offset, ALIGN)
        self.offset = start + nbytes
        block = self.block
        if self.offset <= block.capacity:
            return block.buffer[start:start + nbytes]
        block.overflow_bytes += nbytes
        return block.xp.empty(nbytes, dtype=np.uint8)

    def array(self, shape, dtype):
        shape = tuple(int(s) for s in shape)
        count = 1
        for s in shape:
            count *= s
        dtype = np.dtype(dtype)
        return self.take(count * dtype.itemsize).view(dtype).reshape(shape)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        block = self.block
        block.high_water = max(int(block.high_water), int(self.offset))
        if block.active is self:
            block.active = None

    def __del__(self):  # a lease dropped without close (an exception path) frees the block
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter teardown
            pass


_CURRENT = threading.local()


def mynn_borrows(state, bl_mynn_version: str) -> bool:
    """MYNN's split solver on a domain with no shared scratch arena (a
    single-domain run): its write-before-read slots borrow the block.  The
    nested runs' arena already shares those slots between domains, and the
    generated whole-column solvers (wrf_471, wrf_480) own their workspace."""
    return (bl_mynn_version in ("wrf_461", "gsd_41")
            and hasattr(state, "transient_block")
            and getattr(state, "_scratch_arena", None) is None)


def radiation_borrows_config(run, *, domains: int) -> bool:
    """:func:`radiation_borrows` from a run's configuration alone (the memory
    estimator's side of the same rule): one domain, MYNN's split solver."""
    return (int(domains) == 1
            and int(getattr(run, "bl_pbl_physics", 0) or 0) == 5
            and getattr(run, "bl_mynn_version", "wrf_461") in ("wrf_461", "gsd_41"))


def radiation_borrows(state, cfg) -> bool:
    """The legacy RRTMG engines borrow the block only where MYNN does, so the
    bytes they borrow are bytes the domain already holds for MYNN; every other
    configuration keeps its per-call pool workspace exactly as before."""
    return (int(getattr(cfg, "bl_pbl_physics", 0) or 0) == 5
            and mynn_borrows(state, getattr(cfg, "bl_mynn_version", "wrf_461")))


def current_block() -> TransientBlock | None:
    """The block the radiation engines borrow from on this thread, if any.
    Never while the stream captures a graph: a graph would keep the block's
    addresses after the block regrows."""
    block = getattr(_CURRENT, "block", None)
    if block is not None:
        try:
            import cupy as cp
            if cp.cuda.get_current_stream().is_capturing():
                return None
        except Exception:  # noqa: BLE001 - no capture API means no capture
            pass
    return block


def current_window() -> "Lease | None":
    """The engine window's lease on this thread (:func:`open_window`), if any."""
    return getattr(_CURRENT, "window", None)


def open_window(owner: str) -> "Lease | None":
    """Lease the borrowing call's block for one engine window.

    The legacy adapter opens one per window: the window's McICA slabs
    (rrtmg_mcica) and the engine's take slots (SWBatchScratch,
    LWBatchScratch) carve from it one after another, so they share the
    block with MYNN as the engine's slots alone did, and the next window
    starts again at offset 0 (its kernels are ordered after this window's on
    the stream).  ``None`` outside a borrowing call."""
    block = current_block()
    if block is None:
        return None
    lease = block.lease(owner)
    _CURRENT.window = lease
    return lease


def close_window(lease: "Lease | None") -> None:
    if lease is None:
        return
    if getattr(_CURRENT, "window", None) is lease:
        _CURRENT.window = None
    lease.close()


def scratch_lease(owner: str):
    """``(lease, owned)`` for an engine's take slots: the open window's
    lease (not the engine's to close), else a lease of its own on the
    borrowing call's block, else ``(None, False)``."""
    window = current_window()
    if window is not None and not window.closed:
        return window, False
    block = current_block()
    if block is None:
        return None, False
    return block.lease(owner), True


def device_empty(shape, dtype):
    """``cupy.empty`` or, inside an engine window, the window's bytes."""
    import cupy as cp
    window = current_window()
    if window is not None and not window.closed:
        return window.array(shape, dtype)
    return cp.empty(shape, dtype=dtype)


@contextlib.contextmanager
def borrowing(block: TransientBlock | None):
    """Make ``block`` the radiation engines' block for the length of a call."""
    previous = getattr(_CURRENT, "block", None)
    previous_window = getattr(_CURRENT, "window", None)
    _CURRENT.block = block
    _CURRENT.window = None
    try:
        yield block
    finally:
        stale = getattr(_CURRENT, "window", None)
        if stale is not None:
            stale.close()
        _CURRENT.block = previous
        _CURRENT.window = previous_window
