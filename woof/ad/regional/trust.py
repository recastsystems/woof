# SPDX-License-Identifier: Apache-2.0
"""Does the forecast do what its gradient says?  Two nudged forecasts answer it for the window at hand.

A gradient is the slope of the forecast at one start.  On a day with
convection the forecast leaves that slope after minutes, on a quiet day after
hours, and nothing in the gradient itself says which: over 15 minutes of a
convective 3 km domain the exact derivative once predicted 271 times the
change the forecast made, and the command printed it without a word.  So
``woof sensitivity`` runs the engine again from a start moved along the
gradient, both ways, and compares.

The start is moved where the gradient says it matters most, smoothly, by no
more than :data:`SIZE` anywhere: 1.5 m/s of wind, 0.6 K, 8 % of the vapour (the
size of the error of an analysis), and once more by a tenth of that.  The
change of J that the engine makes over the change the gradient predicted is
the ratio printed.  It costs four plain forecasts of the window, a small part
of the reverse sweep.
"""
from __future__ import annotations

import math

__all__ = ["SIZE", "SIZES", "GOOD", "ROUGH", "direction", "ratio_words", "check"]

#: The largest move of each field: m/s, m/s, K, and a fraction of the vapour in the cell.
SIZE = {"u": 1.5, "v": 1.5, "thp": 0.6, "qv": 0.08}
#: Fractions of :data:`SIZE` the check runs.
SIZES = (1.0, 0.1)
#: The gradient predicts the forecast's change to within this fraction: it can be used.
GOOD = 0.25
#: ... to within this fraction: the sign and the pattern hold, the amount is rough.
ROUGH = 0.5
#: Half-width, in cells, of the running mean (applied twice) that smooths the move: about 25 km at 3 km.
HALF_WIDTH = 4


def _running_mean(a, half: int, xp):
    """The mean over ``2 half + 1`` cells along each horizontal axis, zero outside the domain (its own transpose)."""
    n = 2 * half + 1
    for ax in (-1, -2):
        size = a.shape[ax]
        out = xp.zeros_like(a)
        for s in range(-half, half + 1):
            if abs(s) >= size:
                continue
            src, dst = [slice(None)] * a.ndim, [slice(None)] * a.ndim
            src[ax] = slice(max(0, -s), size - max(0, s))
            dst[ax] = slice(max(0, s), size - max(0, -s))
            out[tuple(dst)] += a[tuple(src)]
        a = out / n
    return a


def direction(grads: dict, start: dict, *, edge: int = 5, half: int = HALF_WIDTH, xp=None) -> dict:
    """The move of the start: field -> increment, at most :data:`SIZE` anywhere, zero on the outer ``edge`` columns.

    With s the field's size and B the running mean, the increment is s B B (s g), scaled: the gradient's own
    prediction for it, <g, s B B s g>, is a sum of squares, so it is never a small difference of large terms.
    """
    if xp is None:
        import cupy as xp
    moved, big = {}, 0.0
    for f, size in SIZE.items():
        if f not in grads or f not in start:
            continue
        s = xp.asarray(start[f], dtype=xp.float64) * size if f == "qv" else xp.full(start[f].shape, float(size))
        if f == "qv":
            s = xp.maximum(s, 0.0)
        if edge > 0:
            mask = xp.zeros(start[f].shape[-2:], dtype=xp.float64)
            mask[edge:-edge, edge:-edge] = 1.0
            s = s * mask
        q = _running_mean(_running_mean(s * xp.asarray(grads[f], dtype=xp.float64), half, xp), half, xp)
        moved[f] = (s, q)
        big = max(big, float(xp.abs(q).max()))
    if not (big > 0.0 and math.isfinite(big)):
        return {}
    return {f: s * (q / big) for f, (s, q) in moved.items()}


def not_finite(grads: dict) -> dict:
    """field -> how many of its gradient values are not finite (fields with none left out)."""
    import numpy as np
    out = {}
    for f, g in grads.items():
        if type(g).__module__.startswith("cupy"):
            import cupy as xp
        else:
            xp = np
        n = int(g.size) - int(xp.isfinite(g).sum())
        if n:
            out[f] = n
    return out


def not_finite_words(bad: dict, grads: dict) -> str:
    total = sum(int(getattr(g, "size", 0)) for g in grads.values())
    fields = ", ".join(f"{f} {n:,}" for f, n in sorted(bad.items(), key=lambda kv: -kv[1])[:6])
    return (f"DO NOT USE THIS GRADIENT: {sum(bad.values()):,} of its {total:,} values are not finite ({fields}): "
            "the derivative overflowed or divided by zero in this window; take a shorter window, or hold fewer "
            "switches (--held)")


def ratio_words(rows: list, more: str = "") -> tuple[str, str]:
    """(verdict, one line) for the check's rows: ``good``, ``rough``, ``bad`` or ``none``; ``more`` ends the bad one."""
    full = next((r for r in rows if r["size"] == 1.0), None)
    if full is None or not full.get("predicted"):
        return "none", "the gradient is zero over the winds, temperature and vapour: nothing to check"
    r = full["ratio"]
    small = next((x["ratio"] for x in rows if x["size"] != 1.0), None)
    also = "" if small is None else f", {small:.2f} for a tenth of it"
    head = (f"moving the start along the gradient by at most {SIZE['u']:g} m/s, {SIZE['thp']:g} K and "
            f"{100 * SIZE['qv']:g} % of the vapour changed the forecast's J by {r:.2f} times what the gradient "
            f"predicts{also}")
    if not math.isfinite(r) or abs(r - 1.0) > ROUGH:
        return "bad", (f"DO NOT USE THIS GRADIENT for changes of that size: {head}. The window is longer than the "
                       "forecast stays near its slope: take a shorter one, or hold more switches (--held)" + more)
    if abs(r - 1.0) > GOOD:
        return "rough", f"rough: {head}. The pattern and sign are usable, the amounts are not"
    return "good", f"holds: {head}"


def check(state, cfg, slot, steps: int, grads: dict, start: dict, measure, j0: float, *, edge: int = 5,
          sizes=SIZES, trace_ice: float = 0.0) -> dict:
    """Run the engine from the moved starts; ``{"verdict", "line", "rows"}``.

    ``state`` is a model state of the window (it is left at the end of the last run), ``slot`` a
    ``cases.StateCheckpointSlot`` holding the window's start, ``measure(state)`` the value of J.
    """
    import cupy as cp
    from woof.ad.regional.session import get_field
    from woof.core import dycore
    bad = not_finite(grads)
    if bad:
        return {"verdict": "bad", "line": not_finite_words(bad, grads), "rows": [], "not_finite": bad,
                "largest_move": dict(SIZE)}
    move = direction(grads, start, edge=edge)
    rows = []
    for e in sizes if move else ():
        got, lin = {}, {}
        for sign in (1.0, -1.0):
            if not slot.restore_into(state):
                raise RuntimeError("the start of the window could not be restored for the check")
            lin[sign] = 0.0
            for f, d in move.items():
                x = get_field(state, f)
                old = x.astype(cp.float64)
                x[...] = (old + sign * e * d).astype(x.dtype)
                lin[sign] += float(cp.sum(cp.asarray(grads[f], dtype=cp.float64) * (x.astype(cp.float64) - old)))
            for _ in range(int(steps)):
                dycore.step(state, cfg)
            cp.cuda.Stream.null.synchronize()
            got[sign] = float(measure(state))
        predicted = lin[1.0] - lin[-1.0]
        made = got[1.0] - got[-1.0]
        rows.append({"size": float(e), "predicted": 0.5 * predicted, "made": 0.5 * made,
                     "made_plus": got[1.0] - j0, "made_minus": got[-1.0] - j0,
                     "ratio": made / predicted if predicted and math.isfinite(predicted) else float("nan")})
    thompson = int(getattr(cfg, "mp_physics", 0) or 0) == 8
    verdict, line = ratio_words(rows, ", or take Thompson's derivative to traces of ice at a finite amount (--trace-ice 1e-6)"
                                if thompson and not trace_ice else "")
    return {"verdict": verdict, "line": line, "rows": rows, "largest_move": dict(SIZE)}
