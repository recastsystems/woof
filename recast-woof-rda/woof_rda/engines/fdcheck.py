"""Derivatives against centred differences: a difference that is exactly 0 judges nothing.

When a forward returns the same value at x + h and at x - h (the step is under the forward's rounding, or the point
sits on a flat piece of it), the centred difference is exactly 0. That is no evidence about the derivative. A check
that lets 0 pass against 0, or keeps such a point as a trusted difference, hides a wrong derivative there; in binary32
most cells of a microphysics column can be of this kind. Every difference check in this package therefore counts these
points as not judged, reports how many it judged and how many it did not, and passes only when it judged at least one
point and every judged point agrees.

Works on NumPy and CuPy arrays alike.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional

import numpy as np


def _xp(a):
    if type(a).__module__.split(".")[0] == "cupy":
        import cupy
        return cupy
    return np


def judged(*differences):
    """Elementwise: True where every given difference (the forward's up minus down, or the step taken) is nonzero and
    finite. A point any of them leaves at exactly 0 is not judged."""
    out = None
    for d in differences:
        xp = _xp(d)
        d = xp.asarray(d)
        m = (d != 0) & xp.isfinite(d)
        out = m if out is None else (out & m)
    return out


def direction(ad: float, plus: float, minus: float, step: float, rtol: Optional[float] = None) -> Dict[str, Any]:
    """One directional check: the adjoint's directional derivative ``ad`` against (plus - minus) / (2 step).

    Returns ``judged``, ``fd``, ``relative`` |ad - fd| / max(|ad|, |fd|) and ``passed`` (relative < rtol). When
    plus == minus, or either is not finite, the direction is not judged: relative and passed are None. passed is also
    None when no rtol is given."""
    ad, plus, minus = float(ad), float(plus), float(minus)
    ok = plus != minus and math.isfinite(plus) and math.isfinite(minus)
    fd = (plus - minus) / (2.0 * float(step))
    rel = abs(ad - fd) / max(abs(ad), abs(fd)) if ok else None
    return {"judged": ok, "fd": fd, "relative": rel,
            "passed": None if rel is None or rtol is None else bool(rel < rtol)}


def points(ad, diff, den, rtol: float, also: Iterable = ()) -> Dict[str, Any]:
    """Point by point: ``ad[i]`` against ``diff[i] / den[i]``, with diff the forward's up minus down and den the step
    actually taken (x_up - x_down). Points where diff or den is 0 or not finite, or where any difference in ``also``
    (the same difference at other steps) is 0, are not judged.

    Returns counts ``judged``, ``not_judged`` and ``failed`` (judged points with relative error above rtol),
    ``max_relative`` over the judged points (None when none), ``passed`` (judged > 0 and failed == 0), and the masks
    ``judged_mask`` and ``failed_mask``."""
    xp = _xp(diff)
    ad = xp.asarray(ad, dtype=xp.float64)
    diff = xp.asarray(diff, dtype=xp.float64)
    den = xp.asarray(den, dtype=xp.float64)
    j = judged(diff, den, *also)
    fd = xp.where(j, diff / xp.where(j, den, 1.0), 0.0)
    rel = xp.abs(ad - fd) / xp.maximum(xp.maximum(xp.abs(ad), xp.abs(fd)), 1e-300)
    bad = j & (rel > rtol)
    n_j, n_bad = int(j.sum()), int(bad.sum())
    return {"judged": n_j, "not_judged": int(j.size) - n_j, "failed": n_bad,
            "max_relative": float(rel[j].max()) if n_j else None,
            "passed": n_j > 0 and n_bad == 0, "judged_mask": j, "failed_mask": bad}
