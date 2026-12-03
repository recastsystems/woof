"""Named seams in the regional engine's Python code. Empty by default.

A handful of the engine's Python functions move numbers between arrays
outside any CUDA kernel: copies, sums, map-factor scalings, Exner powers,
radiation packing.  A tangent-linear or adjoint recorder has to see those
moves as well as the kernel launches (``woof.core.launch_observer``).  Each
such function is marked here with :func:`seam` and a name, in its own source
file, so the list of what the recorder sees is written in the engine and not
patched in from outside.

With the slot empty (``HANDLER is None``, the default and every forecast's
state) a marked function runs its own body and nothing else: the marker adds
one attribute read per call and changes no number.  ``woof.ad.regional``
fills the slot for the length of a recorded window and empties it after.

No CuPy import, so the CPU tests and source inventories can read it.
"""
from __future__ import annotations

import functools

__all__ = ["HANDLER", "CALL_SITES", "seam", "call", "names", "attach", "detach"]

#: The attached handler, or None.  Called as ``handler(name, function, args,
#: kwargs)``; it must call ``function(*args, **kwargs)`` itself and return its
#: result.
HANDLER = None

_NAMES: dict[str, str] = {}

#: Seams that are one call site rather than a whole function.
CALL_SITES = {
    "rrtmgp.ozone_interp": "woof.core.rrtmgp.RRTMGPRadiation._gas_vmr: the cupy.interp of ozone",
}


def seam(name: str):
    """Mark a function as the seam ``name``."""
    def mark(function):
        if name in _NAMES and _NAMES[name] != function.__qualname__:
            raise ValueError(f"seam {name!r} is already marked on {_NAMES[name]}")
        _NAMES[name] = function.__qualname__

        @functools.wraps(function)
        def marked(*args, **kwargs):
            handler = HANDLER
            if handler is None:
                return function(*args, **kwargs)
            return handler(name, function, args, kwargs)

        marked.__ad_seam__ = name
        return marked
    return mark


def call(name: str, function, *args, **kwargs):
    """Call ``function`` at a seam that is a single call site, not a function."""
    handler = HANDLER
    if handler is None:
        return function(*args, **kwargs)
    return handler(name, function, args, kwargs)


def names() -> dict[str, str]:
    """Seam name -> what it marks, for every seam imported so far and every call site."""
    return {**_NAMES, **CALL_SITES}


def attach(handler) -> None:
    """Fill the slot; refuses a second handler."""
    global HANDLER
    if HANDLER is not None and HANDLER is not handler:
        raise RuntimeError("a seam handler is already attached; detach it first")
    HANDLER = handler


def detach() -> None:
    global HANDLER
    HANDLER = None
