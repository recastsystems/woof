"""What the gfs_v17 hosts of one card hold once instead of once per host.

Local time stepping gives every rate class its own GFS host over its own columns, and a card may also hold several
ranks. Two things each host kept for itself do not depend on its columns or are scratch between two classes' steps:

* the aerosol climatology of radiation: two months of 15 species on 72 levels of the whole globe, read from the
  same two files by every host (``GfsRadiationInputs._load_months``). :func:`share_aerosol_months` keeps one copy
  per card and pair of files; a host still finds its own columns' places in it.
* the scratch buffer of the boundary-layer, convection and drag kernels (``SharedScratchArena``), which is kept
  from step to step. :func:`share_scratch` gives the hosts one thread steps, one after another on one stream,
  one buffer between them.

THE BREAKAGE THIS PREVENTS: a 192 to 3 km mesh (40,418 cells, 55 levels, five rate classes) held 23,740 MiB with
local time stepping and 14,304 MiB with the fixed step, so meshes that fit a card with the fixed step ran out of
memory with local time stepping. Only where the numbers are kept changes; no number does.
"""
from __future__ import annotations

import threading
import weakref
from typing import Any, Mapping, Sequence

import numpy as np

_LOCK = threading.Lock()


class AerosolMonths:
    """One card's copy of the two bracketing months of the aerosol climatology."""

    def __init__(self, cp: Any, inputs: Any, first: str, second: str) -> None:
        p1, a1, lat, lon = inputs.read_merra2_month(first)
        p2, a2, _, _ = (p1, a1, lat, lon) if second == first else inputs.read_merra2_month(second)
        self.aer_pres = cp.asarray(np.stack([p1, p2]))
        self.aerin = cp.asarray(np.stack([a1, a2]))
        self.lat, self.lon = lat, lon
        # another thread of this card may read the arrays next, on its own stream
        cp.cuda.get_current_stream().synchronize()


#: (card, first file, second file) -> the copy, kept while a host uses it
_MONTHS: "weakref.WeakValueDictionary[tuple, AerosolMonths]" = weakref.WeakValueDictionary()


def _load_shared_months(self: Any, n1: int, n2: int) -> None:
    """``GfsRadiationInputs._load_months`` with the arrays taken from the card's one copy."""
    if self._months is not None and self._months[0] == (n1, n2):
        return
    from woof.core import gfs_radiation_inputs as inputs

    cp = inputs.cp
    first, second = self._merra2_path(n1), self._merra2_path(n2)
    key = (int(cp.cuda.Device().id), str(first), str(second))
    # The old pair is let go before the new one is read: the last host to move on frees it.
    self.aer_pres = self.aerin = self._aerosol_months = None
    with _LOCK:
        months = _MONTHS.get(key)
        if months is None:
            months = AerosolMonths(cp, inputs, first, second)
            _MONTHS[key] = months
    self._aerosol_months = months
    self.aer_pres, self.aerin = months.aer_pres, months.aerin
    self.nlat, self.nlon = months.lat.size, months.lon.size
    self._months = ((n1, n2),)
    if self._idx is None:
        n = self.ncol
        index = [cp.empty(n, cp.int32), cp.empty(n, cp.int32), cp.empty(n, cp.float64),
                 cp.empty(n, cp.int32), cp.empty(n, cp.int32), cp.empty(n, cp.float64)]
        grid, block = inputs._grid(n)
        self.k["merra2_setindx"](grid, block, (
            self.lat * 180.0 / inputs.CON_PI, self.lon * 180.0 / inputs.CON_PI, np.int32(n),
            cp.asarray(months.lat), np.int32(self.nlat), cp.asarray(months.lon), np.int32(self.nlon), *index))
        self._idx = index


def share_aerosol_months() -> bool:
    """Make every GFS radiation host of this process read the card's one copy; whether the engine has the reader."""
    try:
        from woof.core import gfs_radiation_inputs as inputs
    except Exception:  # noqa: BLE001 - an engine without the GFS radiation has nothing to share
        return False
    owner = getattr(inputs, "GfsRadiationInputs", None)
    if owner is None or not hasattr(owner, "_load_months") or not hasattr(inputs, "read_merra2_month"):
        return False
    owner._load_months = _load_shared_months
    return True


def _scratch_cap(seams: Sequence[Any]) -> int | None:
    """The smallest scratch cap the engine gives any of these hosts, or None when it caps none."""
    from woof.core.gfs_v17_pool_f32 import _persistent_fast_arena_cap_bytes as cap

    caps = [value for value in (cap(True, int(seam._ncol), int(seam._nz)) for seam in seams) if value]
    return min(caps) if caps else None


def share_scratch(stacks: Sequence[Mapping[str, Any]], threads: Sequence[int] | None = None) -> int:
    """Give the GFS hosts one thread steps one scratch buffer; the number of hosts that share one.

    ``threads[i]`` names the thread that steps ``stacks[i]`` (one thread for all when omitted). A host is built at
    its first step, so the buffer is handed over there; a host rebuilt by a restart gets it again. The binary64 host
    of strict numerics keeps no such buffer."""
    from .moving_gfs_v17 import build_host

    groups: dict[int, list[Any]] = {}
    for index, stack in enumerate(stacks):
        seam = getattr(stack["backend"], "_seam", None)
        if getattr(seam, "_gfs_group", False):
            groups.setdefault(0 if threads is None else int(threads[index]), []).append(seam)
    shared = 0
    for seams in groups.values():
        if len(seams) < 2:
            continue
        box: dict[str, Any] = {}
        for seam in seams:
            def with_scratch(run=seam._run_gfs_group, seam=seam, seams=seams, box=box, **inputs: Any) -> Any:
                binder = getattr(build_host(seam), "binder", None)
                if getattr(binder, "_fast_arena", box) is None:
                    if "arena" not in box:
                        from woof.core.gfs_v17_fast_kernels import SharedScratchArena

                        box["arena"] = SharedScratchArena(cap_bytes=_scratch_cap(seams))
                    binder._fast_arena = box["arena"]
                return run(**inputs)

            seam._run_gfs_group = with_scratch
            shared += 1
    return shared
