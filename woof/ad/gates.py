"""The four checks every woof adjoint is judged by, as functions.

One definition for every engine package, so each is judged the same way.

G1  forward identity.  The forward a run records is the engine's own kernel.
    Per kernel, the primal the tangent-linear or adjoint kernel computes is
    compared word for word with the engine kernel built with the engine's own
    compiler options; the number of differing words and the largest relative
    difference are reported, and the check holds at <= 1e-4 relative
    (``G1_MAX_RELATIVE``).  Whole runs are compared byte for byte by the
    caller (``words_differing`` on every output field must be 0).
G2  dot product.  <TL(dx), w> against <dx, AD(w)> on inputs captured from a
    model run, both sides non-zero; relative difference <= 1e-12 when the
    derivative kernels run in float64, <= 2e-5 in float32 (``G2_TOLERANCE``).
G3  finite differences of the released kernel against the directional
    derivative, over at least 8 perturbation sizes spanning at least 4 decades,
    fixed before the run and all reported (:func:`taylor_test`).  Outcomes:
      "taylor"       the one-sided remainder falls with slope >= 1.8 over at
                     least two consecutive decades above the noise floor;
      "first-order"  central difference / derivative within 2 % at >= 3
                     consecutive sizes spanning >= 1 decade, the difference
                     itself varying < 2 % across them (for float32 kernels,
                     whose rounding hides the second-order range); recorded as
                     first-order agreement, never as a Taylor pass;
      "not-judgeable" the central difference varies > 5 % in every window: the
                     forward is not smooth at these sizes.  The caller names the
                     switch (a count of regime or level changes per size).  It
                     is never a pass;
      "fail"         anything else, including a steady remainder slope near 1
                     (a derivative wrong by a steady fraction) and a zero
                     derivative that is not on a declared held list.
    A remainder of exactly zero carries no information: it is neither slope 2
    nor a pass, and it breaks any window it falls in.
G4  repeatability: two runs in deterministic scatter mode give the same bytes,
    and a zero seed gives exactly zero.

These functions take host arrays and numbers; the launching lives in
``woof.ad.kernels``.  NumPy only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

__all__ = [
    "G1_MAX_RELATIVE", "G2_TOLERANCE", "DEFAULT_SIZES", "forward_identity", "dot_test",
    "taylor_test", "TaylorResult", "repeatable", "zero_in_zero_out", "noise_floor",
]

#: G1 per kernel: the derivative kernel's primal against the engine kernel.
G1_MAX_RELATIVE = 1e-4
#: G2 by the precision the derivative kernels run in.
G2_TOLERANCE = {"float64": 1e-12, "float32": 2e-5}
#: G3 sizes: 1e-1 down to 1e-8 in half decades (15 sizes, 7 decades).
DEFAULT_SIZES = tuple(10.0 ** (-k / 2.0) for k in range(2, 17))

TAYLOR_SLOPE = 1.8
TAYLOR_DECADES = 2.0
FIRST_ORDER_BAND = 0.02
FIRST_ORDER_STEADY = 0.02
FIRST_ORDER_MIN_SIZES = 3
FIRST_ORDER_DECADES = 1.0
NOT_SMOOTH_VARIATION = 0.05
WRONG_SLOPE_BAND = (0.8, 1.2)


def _host(a):
    if hasattr(a, "get") and callable(a.get):
        a = a.get()
    return np.ascontiguousarray(np.asarray(a))


def forward_identity(engine, derivative) -> dict:
    """Words differing between the engine's output and a derivative kernel's primal."""
    a, b = _host(engine), _host(derivative)
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f"shape/dtype mismatch: {a.dtype}{a.shape} against {b.dtype}{b.shape}")
    differ = a.view(np.uint8).reshape(a.size, -1) != b.view(np.uint8).reshape(b.size, -1)
    words = int(np.count_nonzero(differ.any(axis=1))) if a.size else 0
    with np.errstate(divide="ignore", invalid="ignore"):
        af, bf = a.astype(np.float64), b.astype(np.float64)
        scale = np.maximum(np.abs(af), np.abs(bf))
        rel = np.where(scale > 0, np.abs(af - bf) / np.where(scale > 0, scale, 1.0), 0.0)
        both_nan = np.isnan(af) & np.isnan(bf)
        rel = np.where(both_nan, 0.0, rel)
    max_rel = float(np.nanmax(rel)) if rel.size else 0.0
    if np.isnan(rel).any():
        max_rel = math.inf
    return {"words": int(a.size), "words_differing": words, "max_relative": max_rel,
            "holds": max_rel <= G1_MAX_RELATIVE}


def dot_test(tl_dot_w: float, dx_dot_adj: float, precision: str) -> dict:
    """G2: relative difference of the two inner products, both required non-zero."""
    a, b = float(tl_dot_w), float(dx_dot_adj)
    tol = G2_TOLERANCE[precision]
    scale = max(abs(a), abs(b))
    rel = abs(a - b) / scale if scale > 0 else math.inf
    nonzero = a != 0.0 and b != 0.0 and math.isfinite(a) and math.isfinite(b)
    return {"tl_side": a, "adjoint_side": b, "relative": rel, "tolerance": tol,
            "both_nonzero": nonzero, "holds": bool(nonzero and rel <= tol)}


def noise_floor(weighted_terms, dtype) -> float:
    """The change in J = sum(w * y) that rounding of the outputs alone can make.

    Each output word is rounded to within one unit of the output type's
    precision; between two evaluations those roundings change independently,
    so their effect on J adds like a random walk: eps * sqrt(sum((w * y)^2)).
    The floor is eight times that.  Remainders below it are not used for
    slopes.  A floor set too low only lets noisy points into the slope test,
    which breaks windows: it cannot make a wrong derivative pass.
    """
    terms = _host(weighted_terms).astype(np.float64)
    return float(8.0 * np.finfo(dtype).eps * math.sqrt(float(np.sum(terms * terms))))


@dataclass
class TaylorResult:
    outcome: str
    sizes: list
    remainders: list
    central: list
    ratios: list
    slopes: list
    derivative: float
    floor: float
    window: tuple | None = None
    reason: str = ""
    switches: list | None = None
    extra: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.outcome in ("taylor", "first-order")

    def as_dict(self) -> dict:
        return {"outcome": self.outcome, "passed": self.passed, "reason": self.reason,
                "derivative": self.derivative, "noise_floor": self.floor,
                "window": list(self.window) if self.window else None,
                "sizes": self.sizes, "remainders": self.remainders, "central": self.central,
                "ratios": self.ratios, "slopes": self.slopes, "switches": self.switches,
                **self.extra}


def _decades(a: float, b: float) -> float:
    return abs(math.log10(a) - math.log10(b))


def taylor_test(j0: float, j_plus, j_minus, sizes, derivative: float, *, floor: float,
                switches=None, held: bool = False, plus_derivatives=None,
                central_derivatives=None) -> TaylorResult:
    """Classify finite differences of J against the directional derivative.

    j0          J(x)
    j_plus[i]   J(x + sizes[i] dx), from the released kernel
    j_minus[i]  J(x - sizes[i] dx), from the released kernel
    derivative  <grad J, dx> from the adjoint (or J'(x) dx from the tangent-linear)
    floor       the noise floor of J (:func:`noise_floor`)
    switches    optional per-size count of the forward's discrete switches that
                changed (regime flags, levels); recorded with a not-judgeable result
    held        the direction is on a declared held list (a zero derivative is expected)
    plus_derivatives, central_derivatives
                optional per-size derivatives along the steps the inputs really
                took after rounding to the kernel's precision:
                <grad J, x_plus - x> / e and <grad J, x_plus - x_minus> / (2 e).
                The remainder and the central ratio then use these.
    """
    sizes = [float(e) for e in sizes]
    if len(sizes) < 8:
        raise ValueError(f"G3 needs at least 8 perturbation sizes, got {len(sizes)}")
    if _decades(max(sizes), min(sizes)) < 4.0 - 1e-9:
        raise ValueError("G3 sizes must span at least 4 decades")
    if sorted(sizes, reverse=True) != sizes or len(set(sizes)) != len(sizes):
        raise ValueError("G3 sizes must be distinct and in decreasing order")
    jp = [float(v) for v in j_plus]
    jm = [float(v) for v in j_minus]
    d = float(derivative)
    dp = [float(v) for v in plus_derivatives] if plus_derivatives is not None else [d] * len(sizes)
    dc = [float(v) for v in central_derivatives] if central_derivatives is not None else [d] * len(sizes)
    if len(dp) != len(sizes) or len(dc) != len(sizes):
        raise ValueError("one derivative per size is needed")
    rem = [abs(p - j0 - e * de) for p, e, de in zip(jp, sizes, dp)]
    cen = [(p - m) / (2.0 * e) for p, m, e in zip(jp, jm, sizes)]
    ratios = [c / de if de != 0.0 else (math.nan if c == 0.0 else math.inf) for c, de in zip(cen, dc)]
    slopes = []
    for i in range(len(sizes) - 1):
        r0, r1 = rem[i], rem[i + 1]
        if r0 > floor and r1 > floor and r0 > 0.0 and r1 > 0.0:
            slopes.append(math.log(r0 / r1) / math.log(sizes[i] / sizes[i + 1]))
        else:
            slopes.append(None)    # at or below the noise floor, or exactly zero
    result = TaylorResult("fail", sizes, rem, cen, ratios, slopes, d, floor, switches=switches)

    finite = all(math.isfinite(v) for v in jp + jm + [j0, d])
    if not finite:
        result.reason = "a forward evaluation or the derivative is not finite"
        return result
    if d == 0.0:
        if held:
            result.outcome = "held"
            result.reason = "zero derivative on a declared held direction"
        else:
            result.reason = "zero derivative on a direction that is not held"
        return result

    def windows(predicate, min_decades):
        """Runs of consecutive slope entries satisfying predicate spanning >= min_decades."""
        best = None
        start = 0
        while start < len(slopes):
            if not predicate(slopes[start]):
                start += 1
                continue
            end = start
            while end + 1 < len(slopes) and predicate(slopes[end + 1]):
                end += 1
            span = _decades(sizes[start], sizes[end + 1])
            if span >= min_decades - 1e-9 and (best is None or span > best[2]):
                best = (start, end + 1, span)
            start = end + 1
        return best

    taylor = windows(lambda s: s is not None and s >= TAYLOR_SLOPE, TAYLOR_DECADES)
    if taylor:
        result.outcome = "taylor"
        result.window = (sizes[taylor[0]], sizes[taylor[1]])
        result.reason = f"remainder slope >= {TAYLOR_SLOPE} over {taylor[2]:.1f} decades above the noise floor"
        return result

    def steady(i0, i1):
        vals = [abs(c) for c in cen[i0:i1 + 1]]
        return min(vals) > 0 and max(vals) / min(vals) - 1.0 < FIRST_ORDER_STEADY

    wrong = windows(lambda s: s is not None and WRONG_SLOPE_BAND[0] <= s <= WRONG_SLOPE_BAND[1],
                    TAYLOR_DECADES)
    if wrong and steady(wrong[0], wrong[1]):
        result.outcome = "fail"
        result.window = (sizes[wrong[0]], sizes[wrong[1]])
        result.reason = ("remainder falls at slope ~1 with a steady difference: the derivative "
                         "is wrong by a steady fraction")
        return result

    # First-order agreement: >= 3 consecutive sizes spanning >= 1 decade.
    n = len(sizes)
    best = None
    for i0 in range(n):
        for i1 in range(i0 + FIRST_ORDER_MIN_SIZES - 1, n):
            if _decades(sizes[i0], sizes[i1]) < FIRST_ORDER_DECADES - 1e-9:
                continue
            ok = all(math.isfinite(r) and abs(r - 1.0) <= FIRST_ORDER_BAND for r in ratios[i0:i1 + 1])
            if ok and steady(i0, i1):
                if best is None or (i1 - i0) > (best[1] - best[0]):
                    best = (i0, i1)
    if best:
        result.outcome = "first-order"
        result.window = (sizes[best[0]], sizes[best[1]])
        result.reason = (f"central difference within {FIRST_ORDER_BAND:.0%} of the derivative at "
                         f"{best[1] - best[0] + 1} consecutive sizes (first-order agreement, not a Taylor pass)")
        return result

    # Not judgeable: the central difference varies > 5 % in every window of
    # three consecutive sizes spanning >= 1 decade.
    every_window_rough = True
    for i0 in range(n):
        for i1 in range(i0 + FIRST_ORDER_MIN_SIZES - 1, n):
            if _decades(sizes[i0], sizes[i1]) < FIRST_ORDER_DECADES - 1e-9:
                continue
            vals = [abs(c) for c in cen[i0:i1 + 1]]
            if min(vals) > 0 and max(vals) / min(vals) - 1.0 <= NOT_SMOOTH_VARIATION:
                every_window_rough = False
            break
    if every_window_rough:
        result.outcome = "not-judgeable"
        result.reason = ("the central difference varies by more than 5 % in every window: the forward "
                         "is not smooth at these sizes" + ("" if switches is not None else
                                                           " (no switch count given)"))
        return result
    result.reason = "no Taylor range, no first-order agreement, and the forward is smooth somewhere"
    return result


def repeatable(first, second) -> dict:
    """G4: bytes differing between two runs."""
    a, b = _host(first), _host(second)
    if a.shape != b.shape or a.dtype != b.dtype:
        return {"bytes_differing": None, "holds": False, "reason": "shape or dtype differ"}
    diff = int(np.count_nonzero(a.view(np.uint8) != b.view(np.uint8)))
    return {"bytes_differing": diff, "holds": diff == 0}


def zero_in_zero_out(*arrays) -> dict:
    """G4: every word of every array is exactly zero (signed zeros included)."""
    nonzero = sum(int(np.count_nonzero(_host(a))) for a in arrays)
    return {"nonzero_words": nonzero, "holds": nonzero == 0}
