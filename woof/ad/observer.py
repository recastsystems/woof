"""Watch kernel launches of a real run, and capture a kernel's arguments.

Attaches to the one launch-observer slot of ``woof.core.launch_observer``;
nothing else in woof is patched.  Attach before the run fetches its kernels
(a fresh process, before the first step): handles fetched earlier are not
watched.  With nothing attached the slot is empty and the engine is unchanged.

:class:`Capture` copies the arguments of chosen kernels at chosen launches,
before and after the launch, so derivative checks can run on the states a
model run really passed (``woof.ad.gates`` G2 and G3).
"""
from __future__ import annotations

from contextlib import contextmanager

from woof.core import launch_observer

__all__ = ["attach", "detach", "observing", "Capture"]


def attach(callback) -> None:
    """Attach ``callback(phase, kernel, args, kwargs)``; refuses a second observer.

    The loaders' handle caches are emptied so handles fetched from now on (a
    kernel's next lookup) come back watched.  The compiled modules stay
    cached: nothing recompiles.  Handles an engine module keeps in its own
    variables from before this call are not watched.
    """
    if launch_observer.OBSERVER is not None and launch_observer.OBSERVER is not callback:
        raise RuntimeError("a launch observer is already attached; detach it first")
    launch_observer.OBSERVER = callback
    from woof.core import kernels
    for cached in (kernels.get_kernel, kernels.get_kernel_int_defines, kernels.get_kernel_unflushed):
        cached.cache_clear()


def detach() -> None:
    """Empty the slot; handles fetched from now on are the loaders' own again."""
    launch_observer.OBSERVER = None
    from woof.core import kernels
    for cached in (kernels.get_kernel, kernels.get_kernel_int_defines, kernels.get_kernel_unflushed):
        cached.cache_clear()


@contextmanager
def observing(callback):
    attach(callback)
    try:
        yield callback
    finally:
        detach()


def _launch_parts(args, kwargs):
    """(grid, block, kernel_args) of a CuPy or driver-style launch call."""
    grid = args[0] if len(args) > 0 else kwargs.get("grid")
    block = args[1] if len(args) > 1 else kwargs.get("block")
    kargs = args[2] if len(args) > 2 else kwargs.get("args", ())
    return grid, block, tuple(kargs)


class Capture:
    """Copy the arguments of kernel ``name`` at launches ``calls`` (0-based).

    Each record holds the grid, block, and per argument either a host copy of
    a device array taken before the launch (``before``) and after it
    (``after``), or the scalar value.  ``counts`` tallies every launch seen,
    by kernel name, so a capture says what the run launched.
    """

    def __init__(self, name: str, calls=(0,)):
        self.name = name
        self.calls = set(int(c) for c in calls)
        self.records: list[dict] = []
        self.counts: dict[str, int] = {}
        self._pending = None

    def __call__(self, phase, kernel, args, kwargs):
        if phase == "before":
            n = self.counts.get(kernel.name, 0)
            self.counts[kernel.name] = n + 1
            if kernel.name != self.name or n not in self.calls:
                return
            grid, block, kargs = _launch_parts(args, kwargs)
            self._pending = {"call": n, "grid": tuple(grid), "block": tuple(block),
                             "before": [self._copy(a) for a in kargs], "raw": kargs}
        elif phase == "after" and self._pending is not None and kernel.name == self.name:
            rec = self._pending
            self._pending = None
            rec["after"] = [self._copy(a) for a in rec.pop("raw")]
            self.records.append(rec)

    @staticmethod
    def _copy(a):
        if hasattr(a, "get") and hasattr(a, "dtype") and hasattr(a, "shape"):
            return a.get()          # a device array: host copy at this moment
        if hasattr(a, "copy") and getattr(a, "ndim", 0) > 0:
            return a.copy()         # a host array
        return a                    # a scalar (NumPy scalars keep their dtype)
