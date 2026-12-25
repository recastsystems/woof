# SPDX-License-Identifier: Apache-2.0
"""The verdict of the gfs_v17 derivative doors: the house Taylor test on a centred ladder, the dot test in roundings,
and five outcomes.

Each door's derivative is compared with the window's own forward run again from x0 + h d and from x0 - h d at a
ladder of step sizes h, classified by the engine's house test (:func:`woof.ad.gates.taylor_test`, the G3 check
every woof adjoint is judged by): at least 8 sizes over at least 4 decades, the one-sided remainder
|J(x0 + h d) - J0 - h J'd| and the centred difference (J(x0 + h d) - J(x0 - h d)) / 2h read at every size.

The ladder (:func:`ladder_sizes`) runs from the door's largest size down, two sizes a decade, to the size where the
first-order change h |J'd| meets the measure's noise floor in the window state's precision (the dynamics' state is
binary32: eight float32 roundings of the measure's terms, :func:`woof.ad.gates.noise_floor`), and never fewer than
4 decades nor more than 6. Where the door has the gradient (adjoint-test, sensitivity), the derivative at each size
is read along the step the binary32 start really took (<g, x(h) - x0>), so the rounding of a small step into the
start state is not counted as an error of the derivative.

Five outcomes:

  PASS           the remainder falls at second order (slope >= 1.8) over at least two decades of h above the noise
                 floor, the centred ratio is within the door's bar at the smallest size of that range, and (for
                 adjoint-test) the dot test holds within single-precision roundings and a zero direction gives zero;
  AGREES TO FIRST ORDER
                 no second-order range, but the centred difference is steady and within the door's bar (the same
                 bar PASS uses) of the derivative at three or more consecutive sizes over a decade or more, anywhere
                 on the ladder where the first-order change is at or above the noise floor, and the dot and zero
                 checks hold. The change up and the change down agree too, to 2 % at two of those sizes (:func:`answers_one_way`).
                 The sizes above the floor that fall outside the bar are printed beside it. Either the remainder sits at the noise floor (a binary32 window state
                 leaves it about one decade), or it falls at first order: the derivative differs from the forward's
                 by a steady fraction under the bar, as a linear model that holds a branch or a coefficient does.
                 The door says which, prints the range and the ratios, keeps its files under their own names,
                 writes the agreement in receipt.json and exits 0: offered with that stated agreement, never
                 called PASS. With --proof (the exact path: a result is offered only on PASS) this outcome does
                 not exist and the two cases read NOT JUDGEABLE and FAIL, as below;
  RIGHT DERIVATIVE, THE FORWARD BENDS
                 sensitivity only: the forward meets the gradient at 1e-5 K and below, read in binary64, and answers a
                 change of the size of an edit by another amount. Offered, exit 0, with the share of its prediction a 1 K
                 edit gets (:func:`reach`), which decides whether it places one (:func:`places_edits`);
  HOLDS AT THE SIZE OF AN EDIT
                 sensitivity only: the small sizes cannot judge the derivative, and at the size of an edit the forward gives a
                 share of the temperature gradient's prediction inside :data:`REACH_RANGE`, up and down. Offered, exit 0, for
                 placing edits, with that share and what could not be judged beside it; it does not say the derivative is right;
  FAIL           a wrong derivative: the house test's fail (no agreement where the forward is smooth, and no run
                 inside the house's band that nothing resolved contradicts), a remainder
                 falling at slope near 1 with a steady centred ratio OUTSIDE the bar (or any such remainder under
                 --proof: a derivative off by a steady fraction), a centred ratio off the bar inside a second-order
                 range, a dot over the bar, or a nonzero word from a zero direction;
  NOT JUDGEABLE  the ladder cannot tell a right derivative from a wrong one: the centred difference itself is not
                 steady (the forward is not smooth along the direction at these sizes), or it agrees to first order
                 only inside the house's 2 % and not inside the door's bar (or, under --proof, to first order at
                 all), or it is inside the bar only at the smallest sizes above the noise floor, too few for the
                 house's minimum, with every larger size outside it (:func:`agrees_only_near_floor`), or the house
                 names no range only because ratios inside its 2 % band vary between sizes by more than its 2 % and
                 no resolved finer size contradicts them (:func:`agrees_in_band_unsettled`). The door says
                 why, keeps its files under NAME.NOT-JUDGEABLE.ext and exits 4: not offered, never a pass.

Under woof's adjoint stabilisation (WOOF_AD_STABILIZE=1) adjoint-test has one more, STABILISED AGREES: its gradient
is the derivative of the held and damped model, and the forward agrees with it, steady, inside the band its window's
exact tangent sets (:func:`stabilised_band`); offered with that band and exit 0, never PASS. Outside the band it is a
FAIL as above.

THE BREAKAGE THIS PREVENTS: the doors judged one-sided differences at four or five sizes against a 1 % band. So
adjoint-test printed PASS with ratios near 1.006 and remainder orders near 1 (a first-order remainder: the
derivative off by a steady 0.6 %, 120 km, 1 Dec 2026), and sensitivity printed FAIL where its forward difference
itself was not steady (dJ/h 0.1802, 0.1955, 0.1928, 0.2275 at h 1, 0.3, 0.1, 0.03 K): the check could not judge, and
said FAIL; the dot was held to 2e-5 relative, 168 single-precision roundings, where the hrrrv5 doors hold 4.

THE BREAKAGE THE FOURTH OUTCOME PREVENTS: a PASS needs the remainder above the noise floor over two decades at slope
1.8, so about 4,000 times the floor at the top of that range. On the 120 km window the floor of a box-mean measure
in the binary32 state is 3e-6 to 5e-6 K and the whole first-order change at the largest size is about 5e-2 K: a PASS
would need a forward that is a quarter nonlinear there. A right derivative read first-order agreement at best, and
the door withheld it exactly like a wrong one (NOT JUDGEABLE, or FAIL where the linear model's held branches left a
steady fraction of a few parts in a thousand): no gfs_v17 window could be offered at all.
"""
from __future__ import annotations

import math

import numpy as np

PASS, AGREES, FAIL, NOT_JUDGEABLE = "PASS", "AGREES TO FIRST ORDER", "FAIL", "NOT JUDGEABLE"
#: prefix of the smooth-columns verdict when <= 5% of columns change branch in the forward
AGREES_SMOOTH_PREFIX = "AGREES ON "
#: maximum share of a measure's columns that may change branch in the forward before reading NOT JUDGEABLE
MAX_SET_ASIDE_FRACTION = 0.05
#: adjoint-test's verdict under woof's adjoint stabilisation (WOOF_AD_STABILIZE=1): the gradient is the derivative
#: of the held and damped model, and the forward agrees with it inside the band that the stabilisation's own change
#: of the slope sets (:func:`stabilised_band`, :func:`stabilised_verdict`)
STABILISED_AGREES = "STABILISED AGREES"
#: the verdict of sensitivity, and of a multiplier of param-grad (:func:`multiplier_settled`), when the derivative is right
#: (it meets the forward's own response at sizes small enough for that
#: to be linear) and the forward answers a change of the size of an edit by another amount. Offered: it is the derivative.
#: How much of its prediction such an edit gets is the receipt's ``check.reach`` (:func:`reach`), and whether an edit may be
#: placed by it is :func:`places_edits`.
#: THE BREAKAGE THIS PREVENTS (120 km, 19 Dec 2026): the forward gave 0.90 of the prediction at 0.1 to 1 K and the gradient read
#: FAIL, a wrong derivative. It was right: GFS v17's boundary layer, run alone in quadruple precision on the worst columns,
#: had the derivative the gradient gave to four digits, and answered 0.1 to 1 K by almost nothing.
RIGHT = "RIGHT DERIVATIVE, THE FORWARD BENDS"
#: sensitivity's verdict when the small sizes cannot judge the derivative and the forward, read at the size of an edit, gives a
#: share of its prediction inside REACH_RANGE both ways (:func:`holds`; a multiplier of param-grad: :func:`multiplier_holds`).
#: The temperature gradient is offered for placing edits,
#: whose own reruns are the answer; the reading that could not be judged is said beside it.
#: THE BREAKAGE THIS PREVENTS (120 km, 19 Dec 2026): the forward gave 0.933 and 0.936 of the prediction at 1 and 0.316 K, up and
#: down within 0.7 %, and the gradient was withheld because switches in the microphysics moved J at every small size.
HOLDS = "HOLDS AT THE SIZE OF AN EDIT"
#: what the verdict line says of the policy when the stabilisation is on
STABILISED_POLICY = ("WOOF_AD_STABILIZE=1: the gradient is the derivative of the held and damped model (mass fluxes "
                     "and precipitation held, physics increments damped on the trajectory), not of the forward")
#: the door's exit code by verdict (2 stays a refusal before anything runs)
EXIT = {PASS: 0, AGREES: 0, STABILISED_AGREES: 0, RIGHT: 0, HOLDS: 0, FAIL: 3, NOT_JUDGEABLE: 4}
#: the verdicts whose result keeps its own name (AGREES with its stated agreement; never with --proof)
OFFERED = (PASS, AGREES, STABILISED_AGREES, RIGHT, HOLDS)
#: the share of the gradient's prediction the forward may give a 1 K change for the gradient to place an edit by it. The four
#: windows read so far (2 steps, surface pressure, Dec 2026) gave 0.90 and 0.93 at 120 km and 0.95 and 1.00 at 240 km. The range
#: is wider, because the gradient only says where the edit goes: its target has the largest gradient and the decoy the smallest,
#: so 0.7 of a prediction does not turn their order round, and the edit's own rerun is the number anyone is told. Outside it the
#: model answers by a third more or less than the gradient says, which none of those windows did, and nothing here has shown
#: that an edit placed by such a gradient lands where the model is most sensitive.
REACH_RANGE = (0.7, 1.3)
#: the sizes of an edit :func:`holds` reads, from this many K up: the full check's ladder also has the small ones
EDIT_SIZES_FROM = 0.3
#: the sizes of a multiplier's change :func:`multiplier_holds` reads, from this up: ``hillclimb investigate`` changes one by 0.1
MULTIPLIER_SIZES_FROM = 0.1
#: what a field file is renamed to when its door's verdict is not PASS
MARK = {FAIL: "FAILED-CHECK", NOT_JUDGEABLE: "NOT-JUDGEABLE"}


def agrees_on_smooth(smooth_count: int, total_columns: int, changed_count: int) -> str:
    """Exact verdict wording when smooth columns agree and <= 5% of columns change branch in the forward."""
    return f"AGREES ON {int(smooth_count)} OF {int(total_columns)} COLUMNS; {int(changed_count)} COLUMNS CHANGE BRANCH"


def is_offered(verdict: str) -> bool:
    """True when the door keeps its output file names and exits 0 (never used for --proof)."""
    return verdict in OFFERED or (isinstance(verdict, str) and verdict.startswith(AGREES_SMOOTH_PREFIX))


def exit_code(verdict: str) -> int:
    """Exit code for any door verdict (0 offered, 3 FAIL, 4 NOT JUDGEABLE)."""
    if verdict in EXIT:
        return EXIT[verdict]
    if is_offered(verdict):
        return 0
    return EXIT[NOT_JUDGEABLE]
#: the window state's precision word (Run.precision) -> its NumPy type (the noise floor's rounding)
DTYPES = {"f32": np.float32, "f64": np.float64}
#: ladder sizes a decade, and its span in decades (the house test needs at least 8 sizes over at least 4 decades)
PER_DECADE = 2
MIN_DECADES = 4.0
MAX_DECADES = 6.0


def _finite_or_none(v):
    """Return float(v) when finite, else None (keeps strict JSON serialization free of NaN/Inf)."""
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def sanitize_json(obj):
    """Recursively replace non-finite floats (NaN/Inf) with None for strict JSON receipts."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj



def noise_floor(seed: dict, x: dict, precision: str) -> float:
    """The change of J that rounding of the window-end state alone can make: the house floor
    (woof.ad.gates.noise_floor: eight roundings of the state's precision, summed like a random walk) of the terms
    seed * x of a measure whose derivative at x is ``seed``, field by field (the same sum as over one array)."""
    from woof.ad import gates as G
    dtype = DTYPES[precision]
    parts = []
    for key, s in seed.items():
        s = np.asarray(s, np.float64)
        if not np.any(s):
            continue
        parts.append(G.noise_floor(s * np.asarray(x[key], np.float64), dtype))
    return float(math.sqrt(sum(p * p for p in parts)))


def ladder_sizes(top: float, slope: float, floor: float, *, per_decade: int = PER_DECADE,
                 min_decades: float = MIN_DECADES, max_decades: float = MAX_DECADES) -> tuple[list[float], dict]:
    """The centred ladder's sizes: from ``top`` down, ``per_decade`` a decade, to where h |slope| meets ``floor``,
    spanning at least ``min_decades`` and at most ``max_decades``. Returns (sizes, how they were chosen)."""
    top = float(top)
    if not (top > 0 and math.isfinite(top)):
        raise ValueError(f"the ladder's largest size must be a positive number, got {top!r}")
    if floor > 0 and slope and math.isfinite(slope):
        reach = math.log10(top * abs(float(slope)) / float(floor))
    else:
        reach = max_decades if floor == 0 else min_decades
    decades = min(max(math.ceil(reach * per_decade - 1e-9) / per_decade, min_decades), max_decades)
    n = int(round(decades * per_decade)) + 1
    sizes = [top * 10.0 ** (-j / per_decade) for j in range(n)]
    return sizes, {"top": top, "bottom": sizes[-1], "sizes": len(sizes), "decades": decades,
                   "decades_above_floor": reach, "noise_floor": floor,
                   "rule": (f"{per_decade} sizes a decade from {top:g} down to where h |J'd| meets the noise floor "
                            f"of the state's precision, at least {min_decades:g} and at most {max_decades:g} "
                            "decades")}


def sizes_given(text: str | None) -> list[float] | None:
    """--taylor H1,H2,...: the user's own sizes, largest first (the house test then judges whether they suffice)."""
    hs = [float(x) for x in (text or "").split(",") if x.strip()]
    return sorted(set(abs(h) for h in hs if h), reverse=True) or None


def centred_ladder(j_at, j0: float, derivative: float, sizes: list[float], floor: float, bar: float, *,
                   realised=None, proof: bool = False) -> dict:
    """Run the ladder and judge it. ``j_at(h)`` is J at x0 + h d (h of either sign); ``realised(h)``, when the door
    has the gradient, is <g, x(h) - x0> for the start the window really ran (rounded to its state); ``proof`` is
    the door's --proof (only PASS is offered). Returns the house test's result with the door's verdict and reason."""
    from woof.ad import gates as G
    sizes = [float(h) for h in sizes]
    jp, jm, dp, dc = [], [], [], []
    for h in sizes:
        jp.append(float(j_at(h)))
        jm.append(float(j_at(-h)))
        if realised is not None:
            rp, rm = float(realised(h)), float(realised(-h))
            dp.append(rp / h)
            dc.append((rp - rm) / (2.0 * h))
    rows = [{"h": h, "J_plus": a, "J_minus": b, "dJ_plus": a - j0, "dJ_minus": b - j0, "centred": (a - b) / (2 * h),
             "predicted": h * derivative} for h, a, b in zip(sizes, jp, jm)]
    if realised is not None:
        for k, row in enumerate(rows):
            row["derivative_along_step"] = dp[k]
            row["central_derivative"] = dc[k]
    try:
        res = G.taylor_test(j0, jp, jm, sizes, derivative, floor=floor,
                            plus_derivatives=dp or None, central_derivatives=dc or None)
    except ValueError as error:   # sizes the house test cannot judge (fewer than 8, under 4 decades)
        return {"verdict": NOT_JUDGEABLE, "reason": f"the ladder cannot be judged: {error}", "outcome": None,
                "rows": rows, "derivative": derivative, "noise_floor": floor, "bar": bar}
    # the part of each size's reading that is even in h: |dJ(+h) + dJ(-h)| / (2 h |J'd|). For a smooth forward it is
    # the second-order term and falls with h; where it is over the bar the reading at that size is not a first-order
    # reading (agrees_in_band_unsettled)
    res.extra["asymmetry"] = [abs((a - j0) + (b - j0)) / (2.0 * h * abs(de)) if de else math.inf
                              for h, a, b, de in zip(sizes, jp, jm, dc or [derivative] * len(sizes))]
    doc = res.as_dict()
    for k, row in enumerate(rows):
        row["ratio"] = res.ratios[k]
        row["remainder"] = res.remainders[k]
        row["asymmetry"] = res.extra["asymmetry"][k]      # half of how far the change up and the change down lie apart (reach, holds)
        if k:
            row["order"] = res.slopes[k - 1]
    verdict, reason = verdict_of(res, bar, proof=proof)
    doc.update({"verdict": verdict, "reason": reason, "rows": rows, "bar": bar,
                "test": "woof.ad.gates.taylor_test on centred differences (the house G3 check)",
                "realised_steps": realised is not None, "proof_only": bool(proof)})
    if verdict == AGREES:
        doc["agreement"] = {**agreement(res, bar), "steady_fraction": _steady_fraction(res)}
    if verdict == NOT_JUDGEABLE and res.outcome == "fail" and not res.window:
        doc["near_floor"] = agrees_only_near_floor(res, bar)
        doc["in_band"] = agrees_in_band_unsettled(res, bar)
    return doc


def _inside(ratio: float, bar: float) -> bool:
    return math.isfinite(ratio) and abs(ratio - 1.0) <= bar


def _above_floor(res, k: int) -> bool:
    """The first-order change h |J'd| at size ``k`` is at or above the measure's noise floor."""
    return res.sizes[k] * abs(res.derivative) >= res.floor


def agreement(res, bar: float) -> dict | None:
    """The longest run of consecutive sizes of the ladder whose centred ratios are ALL within ``bar`` of 1 and steady
    among themselves (the house's FIRST_ORDER_STEADY), counting only sizes whose first-order change h |J'd| is at or
    above the noise floor; None unless the house test read agreement somewhere and the run has the house's own
    minimum (woof.ad.gates: FIRST_ORDER_MIN_SIZES sizes over FIRST_ORDER_DECADES). Of two runs of one length the
    one at the smaller sizes is taken. The ratio is the centred difference over the derivative along the step the
    start really took, so steadiness is read on the same quantity the bar is. Where the house test read a steady
    fraction (its fail), the run is looked for inside that range only. ``outside`` names the sizes above the floor
    that are not inside the bar.

    THE BREAKAGE THIS PREVENTS: the run was looked for only inside the one range the house test names, which is its
    LONGEST range inside 2 % with the difference over the NOMINAL step steady. On the 120 km two-step sensitivity
    (2 Dec 2026) that range was h 0.1 to 0.001 with 1.0158 at h 0.01 in its middle, and the four sizes h 0.00316 to
    0.0001 reading 0.9955 to 0.9996 (a decade and a half, every one inside the bar) were never looked at: the
    binary32 start rounds a step of 3e-4 K by 4 %, which took the nominal difference out of the house's range while
    the ratio along the realised step stayed inside half a per cent. The door said NOT JUDGEABLE of a gradient that
    agrees with the forward to half a per cent wherever the forward is linear in the step."""
    from woof.ad import gates as G
    if not res.window:
        return None
    sizes, ratios = res.sizes, res.ratios
    lo, hi = 0, len(sizes) - 1
    if res.outcome == "fail":
        lo, hi = sizes.index(res.window[0]), sizes.index(res.window[1])
    counted = [lo <= k <= hi and _above_floor(res, k) for k in range(len(sizes))]
    ok = [counted[k] and _inside(ratios[k], bar) for k in range(len(sizes))]
    best, a = None, 0
    while a < len(sizes):
        if not ok[a]:
            a += 1
            continue
        b = a
        while b + 1 < len(sizes) and ok[b + 1]:
            b += 1
        run = ratios[a:b + 1]
        enough = (b - a + 1 >= G.FIRST_ORDER_MIN_SIZES
                  and math.log10(sizes[a] / sizes[b]) >= G.FIRST_ORDER_DECADES - 1e-9
                  and min(run) > 0.0 and max(run) / min(run) - 1.0 < G.FIRST_ORDER_STEADY)
        if enough and (best is None or b - a >= best[1] - best[0]):
            best = (a, b)
        a = b + 1
    if best is None:
        return None
    rs = ratios[best[0]:best[1] + 1]
    out = [k for k in range(len(sizes)) if counted[k] and not ok[k]]
    outside = None
    if out:
        ro = [ratios[k] for k in out]
        outside = {"sizes": len(out), "h_largest": sizes[out[0]], "h_smallest": sizes[out[-1]],
                   "ratio_min": min(ro), "ratio_max": max(ro)}
    return {"h_largest": sizes[best[0]], "h_smallest": sizes[best[1]], "sizes": len(rs), "ratio_min": min(rs),
            "ratio_max": max(rs), "ratio_mean": sum(rs) / len(rs), "worst": max(abs(r - 1.0) for r in rs),
            "bar": bar, "outside": outside}


def _steady_fraction(res) -> bool:
    """True when the remainder falls at slope near 1 over the range the house test read (a derivative that differs
    from the forward's by a steady fraction), false when it sits at the noise floor there."""
    from woof.ad import gates as G
    if res.outcome == "fail":       # the house's own steady-fraction fail (two decades at slope near 1)
        return bool(res.window)
    if res.outcome != "first-order" or not res.window:
        return False
    i0, i1 = res.sizes.index(res.window[0]), res.sizes.index(res.window[1])
    inside = [s for s in res.slopes[i0:i1] if s is not None]
    band = G.WRONG_SLOPE_BAND
    return bool(inside) and all(band[0] <= s <= band[1] for s in inside)


def contradicted(res, k_last: int, bar: float) -> tuple[str, str] | None:
    """(FAIL or NOT JUDGEABLE, why) when sizes FINER than ``k_last`` (the smallest size of the range a PASS or an
    agreement rests on) say the derivative is outside the bar, else None.

    A finer size speaks when it is resolved: its share of rounding in the ratio, floor / (h |J'd|), is under the
    bar. It reads outside when |ratio - 1| less that share is still over the bar. When the FINEST resolved size reads
    outside, the range is contradicted: two or more such sizes at the fine end, on one side and steady among
    themselves (the house's FIRST_ORDER_STEADY), are a centred difference converging outside the bar, a FAIL; one
    such size is evidence against the range that the ladder cannot settle, NOT JUDGEABLE. Either way it is not
    offered.

    THE BREAKAGE THIS PREVENTS: the verdict read only the range the house test named. For
    J(x) = x (1.03 - 0.03 exp(-(x / 0.001)^2)) + x^2, whose slope at 0 is 1, a supplied 1.03 printed PASS on the
    second-order range at h 1 to 0.003 while every resolved size from 3e-4 down read 0.971 to 0.974 (a floor of
    1e-15); with the change at h 3e-6 the same derivative was offered as AGREES (12 sizes inside the bar) over a
    finest size reading 0.974."""
    return _finer_against(res.sizes, res.ratios, res.floor, res.derivative, k_last, bar)


def _finer_against(sizes, ratios, floor, derivative, k_last: int, bar: float) -> tuple[str, str] | None:
    """The rule of :func:`contradicted` on plain readings (``sizes`` largest first, ``ratios`` the centred
    difference over ``derivative``), one rule for the ladder and for a multiplier checked alone."""
    from woof.ad import gates as G
    deriv = abs(float(derivative))
    floor = float(floor or 0.0)
    if not deriv:
        return None
    rows = []
    for k in range(k_last + 1, len(sizes)):
        r = ratios[k]
        share = floor / (sizes[k] * deriv)
        if math.isfinite(r) and share < bar:
            rows.append((k, float(r), share))
    tail = []
    for k, r, share in reversed(rows):
        if abs(r - 1.0) - share > bar and (not tail or (r > 1.0) == (tail[0][1] > 1.0)):
            tail.insert(0, (k, r, share))
        else:
            break
    if not tail:
        return None
    rs = [r for _, r, _ in tail]
    hs = [sizes[k] for k, _, _ in tail]
    said = (f"{len(tail)} finer size{'s' if len(tail) != 1 else ''} resolved above the noise floor (h {hs[0]:g} to "
            f"{hs[-1]:g}) read centred ratio {min(rs):.6f} to {max(rs):.6f}, outside {bar:g} by more than their "
            f"rounding share; the range at h {sizes[0]:g} to {sizes[k_last]:g} is contradicted")
    if len(tail) >= 2 and min(rs) > 0.0 and max(rs) / min(rs) - 1.0 < G.FIRST_ORDER_STEADY:
        return FAIL, (f"{said}: the centred difference converges outside the bar as h falls, so the derivative is off "
                      "by a steady fraction where the forward is resolved")
    return NOT_JUDGEABLE, f"{said}: the finer evidence is against it and the ladder cannot settle it, so not offered"


def answers_one_way(res, i0: int, i1: int) -> str | None:
    """Why the sizes ``i0`` to ``i1`` of the ladder show no derivative although their centred ratio is right: the change up and the
    change down differ by more than the house's FIRST_ORDER_STEADY of it (half their difference, less the size's share of rounding)
    at all of them but one at most; None otherwise. Two sizes have to be even, as in :func:`one_direction_verdict`: what a smooth
    forward leaves there falls with the step.
    THE BREAKAGE THIS PREVENTS (20 Dec 2026, a model made for the test): one that answers 1.6 of the prediction upward and 0.4
    downward has the centred ratio 1.000 at every size, and the door offered its gradient as AGREES TO FIRST ORDER with a share of
    100 %, for an edit that gets 160 % or 40 % of it."""
    from woof.ad import gates as G
    asym, deriv = res.extra.get("asymmetry"), abs(float(res.derivative))
    if not asym or not deriv:
        return None
    net = {k: float(asym[k]) - float(res.floor or 0.0) / (res.sizes[k] * deriv) for k in range(i0, i1 + 1)}
    if sum(v <= G.FIRST_ORDER_STEADY for v in net.values()) >= 2:
        return None
    k = min(net, key=net.get)
    return (f"the centred difference is inside the bar at h {res.sizes[i0]:g} to {res.sizes[i1]:g}, but the change up and the change "
            f"down differ there: at h {res.sizes[k]:g}, where they lie closest, one gets {res.ratios[k] + asym[k]:.3f} of the prediction "
            f"and the other {res.ratios[k] - asym[k]:.3f}, so the forward has no one derivative at these sizes")


def _agrees(res, bar: float) -> tuple[str, str] | None:
    """(AGREES, its sentence) when ``res`` has an agreement inside the bar that no finer resolved size contradicts;
    (FAIL or NOT JUDGEABLE, why) when one does (:func:`contradicted`); else None."""
    doc = agreement(res, bar)
    if doc is None:
        return None
    against = contradicted(res, res.sizes.index(doc["h_smallest"]), bar)
    if against:
        return against
    one_way = answers_one_way(res, res.sizes.index(doc["h_largest"]), res.sizes.index(doc["h_smallest"]))
    if one_way:
        return NOT_JUDGEABLE, one_way
    head = (f"the centred difference is within {bar:g} of the derivative at {doc['sizes']} consecutive sizes "
            f"(h {doc['h_largest']:g} to {doc['h_smallest']:g}): centred ratio {doc['ratio_min']:.6f} to "
            f"{doc['ratio_max']:.6f}, mean {doc['ratio_mean']:.6f}")
    if doc.get("outside"):
        o = doc["outside"]
        head += (f"; outside the bar at {o['sizes']} other size{'s' if o['sizes'] != 1 else ''} above the noise "
                 f"floor (h {o['h_largest']:g} to {o['h_smallest']:g}: {o['ratio_min']:.6f} to {o['ratio_max']:.6f})")
    if _steady_fraction(res):
        return AGREES, (f"{head}; the remainder falls at first order, so the derivative differs from the forward's "
                        f"by a steady {abs(doc['ratio_mean'] - 1.0):.2%}")
    return AGREES, (f"{head}; no range of sizes where the remainder falls at second order above the noise floor of "
                    f"the window state, so an error under {bar:g} is not excluded")


def agrees_only_near_floor(res, bar: float) -> dict | None:
    """The ladder is inside ``bar`` only at its smallest sizes above the noise floor: two or more consecutive sizes
    whose centred ratio is inside the bar, every larger size outside it, and every smaller size above the floor
    within the bar plus what the floor allows at that size (floor / (h |J'd|): a reading there is the rounding of
    the window state, not the derivative). For the house's own 'smooth somewhere' fail, which has no range: such a
    ladder cannot tell a right derivative from a wrong one (the larger sizes are not a derivative of the step, the
    smaller ones are too few for the house's minimum), so the verdict is NOT JUDGEABLE, never FAIL and never
    offered. The bar and the house's minimum are unchanged. None for any other ladder.

    THE BREAKAGE THIS PREVENTS: the 120 km sensitivity over ONE step (2 Dec 2026, its own printed rows) read
    0.952 / 0.980 / 0.977 / 1.060 / 1.017 / 1.031 / 1.062 at h 1 to 0.001 K, where the forward's difference moves
    with the size, and 1.0001 / 1.0044 at h 3.2e-4 and 1e-4, the two smallest sizes clear of the floor; the house's
    last case said FAIL ('the forward is smooth somewhere'), a wrong gradient, of a gradient that the binary64
    comparison forward judges at sizes the binary32 state cannot resolve. A gradient 3 per cent off reads outside
    the bar at those sizes too and still FAILs."""
    sizes, ratios = res.sizes, res.ratios
    counted = [k for k in range(len(sizes)) if _above_floor(res, k)]
    inside = [k for k in counted if _inside(ratios[k], bar)]
    if len(inside) < 2 or inside != list(range(inside[0], inside[-1] + 1)):
        return None
    a, b = inside[0], inside[-1]
    reach = {}
    for k in counted:
        if k <= b:
            continue
        allow = bar + res.floor / (sizes[k] * abs(res.derivative))
        if not (math.isfinite(ratios[k]) and abs(ratios[k] - 1.0) <= allow):
            return None
        reach[sizes[k]] = allow
    rs = ratios[a:b + 1]
    above = [ratios[k] for k in counted if k < a]
    doc = {"h_largest": sizes[a], "h_smallest": sizes[b], "sizes": len(rs), "ratio_min": min(rs), "ratio_max": max(rs),
           "bar": bar, "below": {"sizes": len(reach), "allowed": reach},
           "outside": ({"sizes": len(above), "h_largest": sizes[counted[0]], "h_smallest": sizes[a - 1],
                        "ratio_min": min(above), "ratio_max": max(above)} if above else None)}
    words = (f"the centred ratio is inside {bar:g} only at the smallest sizes above the noise floor (h "
             f"{sizes[a]:g} to {sizes[b]:g}: {min(rs):.6f} to {max(rs):.6f}), {len(rs)} sizes, under the house's "
             "minimum for agreement")
    if reach:
        words += (f", and the {len(reach)} smaller size{'s' if len(reach) != 1 else ''} above the floor read inside "
                  "what the floor allows there")
    if above:
        words += (f"; at the {len(above)} larger size{'s' if len(above) != 1 else ''} (h {sizes[counted[0]]:g} to "
                  f"{sizes[a - 1]:g}) it reads {min(above):.6f} to {max(above):.6f}, where the forward's own "
                  "difference is not a derivative of the step")
    doc["reason"] = (words + ": this ladder cannot tell a right derivative from a wrong one (--check-precision f64 "
                     "runs the comparison forwards in binary64 and judges at smaller sizes)")
    return doc


def agrees_in_band_unsettled(res, bar: float) -> dict | None:
    """For the house's 'smooth somewhere' fail, which has no range: the ladder's finest run of
    FIRST_ORDER_MIN_SIZES or more consecutive sizes over FIRST_ORDER_DECADES or more, every one above the noise floor
    and its centred ratio inside the house's own first-order band (FIRST_ORDER_BAND) of 1, and no finer size that
    speaks against it. A finer size speaks when its share, the floor's (floor / (h |J'd|)) plus its measured
    asymmetry (|dJ(+h) + dJ(-h)| / (2 h |J'd|), the part of the reading that is not odd in h), is under the bar; it
    speaks against when |ratio - 1| less that share is still over the bar. Such a ladder reads where the house reads
    first-order agreement but its ratios vary between sizes by more than the house's FIRST_ORDER_STEADY, so the house
    names no range: it neither shows the derivative right to the bar nor contradicts it. The verdict is NOT
    JUDGEABLE (not offered), never FAIL. The band, the bar and the house's minimum are unchanged. None for any other
    ladder: no such run, or a finer size against it, stays FAIL.

    THE BREAKAGE THIS PREVENTS: the 120 km two-step tangent's rho_w_tl (the same derivative on 0.7.0 and 0.7.1, its
    rows equal to 0.1 % or better from h 1 to 3.2e-4) read 1.0178 / 0.9988 / 1.0152 at h 3.2e-3 to 3.2e-4 on 0.7.0
    (varying 1.90 %, a house first-order range: NOT JUDGEABLE) and 1.0183 / 0.9972 / 1.0138 on 0.7.1 (2.11 %, no
    range: FAIL). The two finer sizes, 0.93 and 0.62, carry asymmetries of 0.06 and 0.08. One field's FAIL fails the
    whole door, so the documented command exited 3 and withheld theta_m_tl and rho_tl, which agree to first order
    on both runs. The same forwards against a derivative 3 per cent off still FAIL."""
    from woof.ad import gates as G
    sizes, ratios = res.sizes, res.ratios
    n = len(sizes)
    asym = list(res.extra.get("asymmetry") or [0.0] * n)
    ok = [_above_floor(res, k) and math.isfinite(ratios[k]) and abs(ratios[k] - 1.0) <= G.FIRST_ORDER_BAND
          for k in range(n)]
    run, a = None, 0
    while a < n:
        if not ok[a]:
            a += 1
            continue
        b = a
        while b + 1 < n and ok[b + 1]:
            b += 1
        if b - a + 1 >= G.FIRST_ORDER_MIN_SIZES and math.log10(sizes[a] / sizes[b]) >= G.FIRST_ORDER_DECADES - 1e-9:
            run = (a, b)          # the finest such run is kept
        a = b + 1
    if run is None:
        return None
    a, b = run
    deriv = abs(float(res.derivative))
    if not deriv:
        return None
    silent = {}
    for k in range(b + 1, n):
        share = float(res.floor or 0.0) / (sizes[k] * deriv) + float(asym[k])
        if not math.isfinite(ratios[k]):
            if share < bar:
                return None
            silent[sizes[k]] = share
            continue
        if share < bar:
            if abs(ratios[k] - 1.0) - share > bar:
                return None       # a resolved finer size reads outside the bar: the derivative is contradicted
        else:
            silent[sizes[k]] = share
    rs = ratios[a:b + 1]
    spread = max(rs) / min(rs) - 1.0 if min(rs) > 0 else math.inf
    words = (f"the centred ratio is inside the house's {G.FIRST_ORDER_BAND:.0%} at {b - a + 1} consecutive sizes (h "
             f"{sizes[a]:g} to {sizes[b]:g}: {min(rs):.6f} to {max(rs):.6f}) but varies by {spread:.2%} between them, "
             f"over the house's {G.FIRST_ORDER_STEADY:.0%}, so no first-order range is named")
    if silent:
        words += (f"; the {len(silent)} finer size{'s' if len(silent) != 1 else ''} (h {max(silent):g} to "
                  f"{min(silent):g}) carry a rounding and asymmetry share over {bar:g} and do not speak")
    others = [k for k in range(a) if math.isfinite(ratios[k])]
    if others:
        ro = [ratios[k] for k in others]
        words += (f"; at the {len(others)} larger size{'s' if len(others) != 1 else ''} it reads {min(ro):.6f} to "
                  f"{max(ro):.6f}, where the forward's own difference is not a derivative of the step")
    return {"h_largest": sizes[a], "h_smallest": sizes[b], "sizes": b - a + 1, "ratio_min": min(rs),
            "ratio_max": max(rs), "spread": spread, "silent": silent,
            "reason": words + ": nothing resolved contradicts the derivative and the ladder cannot show it inside "
                              f"{bar:g}, so not offered (--check-precision f64 judges at smaller sizes)"}


def verdict_of(res, bar: float, *, proof: bool = False) -> tuple[str, str]:
    """The door's verdict from a :class:`woof.ad.gates.TaylorResult`. ``proof`` (the door's --proof) leaves only
    PASS, FAIL and NOT JUDGEABLE: no result is offered on first-order agreement."""
    from woof.ad import gates as G
    sizes = res.sizes
    if res.outcome == "taylor":
        lo = sizes.index(res.window[1])
        ratio = res.ratios[lo]
        if math.isfinite(ratio) and abs(ratio - 1.0) <= bar:
            against = contradicted(res, lo, bar)
            if against:
                return against
            return PASS, (f"{res.reason} (h {res.window[0]:g} to {res.window[1]:g}); centred ratio {ratio:.6f} at "
                          f"h {sizes[lo]:g}")
        return FAIL, (f"the remainder falls at second order (h {res.window[0]:g} to {res.window[1]:g}) but the "
                      f"centred ratio there is {ratio:.6f}, outside {bar:g}")
    if res.outcome == "first-order":
        i0, i1 = sizes.index(res.window[0]), sizes.index(res.window[1])
        inside = [s for s in res.slopes[i0:i1] if s is not None]
        band = G.WRONG_SLOPE_BAND
        mean = sum(res.ratios[i0:i1 + 1]) / (i1 - i0 + 1)
        agrees = None if proof else _agrees(res, bar)
        if agrees:
            return agrees
        if inside and all(band[0] <= s <= band[1] for s in inside):
            return FAIL, (f"the remainder is first order (slopes {', '.join(f'{s:.2f}' for s in inside)} at h "
                          f"{res.window[0]:g} to {res.window[1]:g}) with a steady centred ratio {mean:.6f}: the "
                          "derivative is off by a steady fraction")
        return NOT_JUDGEABLE, (f"first-order agreement only ({res.reason}, mean centred ratio {mean:.6f}): no range "
                               "of sizes where the remainder falls at second order above the noise floor, so a "
                               "derivative off by under 2 % cannot be told from a right one here")
    if res.outcome == "not-judgeable":
        spread = [abs(c) for c in res.central if c]
        words = (f" (centred difference {min(spread):.6g} to {max(spread):.6g} over the ladder)" if spread else "")
        return NOT_JUDGEABLE, res.reason + words
    if res.outcome == "held":
        return NOT_JUDGEABLE, res.reason
    if res.outcome == "fail" and res.window and not proof:
        # the house's steady-fraction fail (the remainder at slope near 1 over two decades): inside the bar it is
        # the stated agreement of a linear model, outside it a wrong derivative
        agrees = _agrees(res, bar)
        if agrees:
            return agrees
    if res.outcome == "fail" and not res.window:
        # the house's last case ('smooth somewhere', no range): inside the bar only near the floor is not judged
        near = agrees_only_near_floor(res, bar)
        if near:
            return NOT_JUDGEABLE, near["reason"]
        band = agrees_in_band_unsettled(res, bar)
        if band:
            return NOT_JUDGEABLE, band["reason"]
    return FAIL, res.reason


def dot_verdict(pairs: list[tuple[float, float]], table: dict) -> dict:
    """The dot test in single-precision roundings (woof.hex.dot_bar, the bar the hrrrv5 doors use): each pair is
    (<M d, w>, <d, M* w>); every one within the bar, and over enough directions no one-signed drift."""
    from .. import dot_bar as DB
    bar = DB.bar_of(table)
    if not pairs:   # zero comparisons are not a check
        return {"pass": False, "readings": [], "each_within_roundings": bar["each_within_roundings"],
                "no_drift": None, "no_drift_why": "no pair was read", "bar_words": bar["words"],
                "setting": bar["setting"]}
    many = DB.judge_many([DB.roundings(a, b) for a, b in pairs], bar)
    return {"pass": bool(many["pass"]), "readings": many["readings"], "each_within_roundings":
            bar["each_within_roundings"], "no_drift": many["no_drift"], "no_drift_why": many["no_drift_why"],
            "bar_words": bar["words"], "setting": bar["setting"]}


def multiplier_verdict(rows: list[dict], bar: float, *, proof: bool = False, floor: float = 0.0) -> dict:
    """One tendency multiplier of param-grad checked alone. ``rows`` are its centred readings, largest size first,
    each with 'h', 'centred' (the centred difference of the measure) and 'ratio' (that over the gradient).
    ``floor`` is the measure's noise floor: a size whose rounding share is over the bar does not speak against an
    agreement (with no floor given every size speaks).

    AGREES TO FIRST ORDER  two or more consecutive sizes inside ``bar`` whose centred differences are steady (the
                           house's FIRST_ORDER_STEADY), and no finer size resolved outside the bar against them
                           (the ladder's own rule, :func:`contradicted`; such a multiplier is NOT JUDGEABLE, or FAIL
                           where two or more finer sizes settle outside the bar);
    FAIL                   the centred difference is steady over every size and outside the bar at every size: a
                           gradient off by a steady fraction (the gap it leaves shrinks with the size);
    NOT JUDGEABLE          anything else: the forward's own difference moves with the size (columns changing branch
                           in a later step's physics leave a gap of one absolute size, so the ratio gets worse as
                           the size falls), and one size cannot tell that from a wrong gradient.

    With ``proof`` (the door's --proof) the rule before stands: the smallest size alone, PASS inside the bar, FAIL
    outside. THE BREAKAGE THIS PREVENTS: at 120 km over two steps the vapour multiplier read 0.950, 0.946 and 0.906 at
    1 +/- 1, 0.1 and 0.03 with the gradient right outside 30 of 596 columns, and the door, reading 0.03 alone,
    printed FAIL for the gradient. THE BREAKAGE THE FINER SIZES PREVENT: readings of 1.000, 1.000 and 1.030 at 1 +/-
    0.3, 0.1 and 0.03 were offered as AGREES, the two coarse sizes clearing the size nearest the derivative."""
    from woof.ad import gates as G
    ratios = [float(row["ratio"]) for row in rows]
    cen = [float(row["centred"]) for row in rows]
    sizes = [float(row["h"]) for row in rows]
    said = ", ".join(f"{r:.6f}" for r in ratios) + " at 1 +/- " + ", ".join(f"{h:g}" for h in sizes)
    if not rows or not all(math.isfinite(v) for v in ratios + cen):
        return {"verdict": FAIL, "reason": f"a reading is not finite ({said})", "rows": rows}
    if proof:
        ok = _inside(ratios[-1], bar)
        return {"verdict": PASS if ok else FAIL, "rows": rows,
                "reason": f"centred ratio {ratios[-1]:.6f} at 1 +/- {sizes[-1]:g} ({'inside' if ok else 'outside'} "
                          f"{bar:g}; one size, the --proof rule)"}

    def steady(i0, i1):
        vals = cen[i0:i1 + 1]
        if min(vals) * max(vals) <= 0.0:
            return False
        mags = [abs(v) for v in vals]
        return max(mags) / min(mags) - 1.0 < G.FIRST_ORDER_STEADY

    best = None
    for i0 in range(len(rows)):
        for i1 in range(i0 + 1, len(rows)):
            if all(_inside(r, bar) for r in ratios[i0:i1 + 1]) and steady(i0, i1):
                if best is None or i1 - i0 > best[1] - best[0]:
                    best = (i0, i1)
    if best:
        against = _finer_against(sizes, ratios, floor, cen[best[0]] / ratios[best[0]], best[1], bar)
        if against:
            return {"verdict": against[0], "rows": rows, "reason": f"centred ratio {said}: {against[1]}"}
        return {"verdict": AGREES, "rows": rows, "agreement": {"h_largest": sizes[best[0]],
                "h_smallest": sizes[best[1]], "sizes": best[1] - best[0] + 1, "bar": bar,
                "worst": max(abs(r - 1.0) for r in ratios[best[0]:best[1] + 1])},
                "reason": f"centred ratio {said}: inside {bar:g} and steady at {best[1] - best[0] + 1} consecutive "
                          f"sizes (1 +/- {sizes[best[0]]:g} to {sizes[best[1]]:g})"}
    if len(rows) >= 2 and steady(0, len(rows) - 1) and not any(_inside(r, bar) for r in ratios):
        return {"verdict": FAIL, "rows": rows,
                "reason": f"centred ratio {said}: steady and outside {bar:g} at every size: the gradient is off by "
                          "a steady fraction"}
    return {"verdict": NOT_JUDGEABLE, "rows": rows,
            "reason": f"centred ratio {said}: the forward's own difference is not steady along this multiplier at "
                      "these sizes, so its gradient cannot be judged here"}


def multiplier_holds(doc: dict, predicted: float, *, at_least: int = 2) -> dict:
    """``doc``, a multiplier's verdict (:func:`multiplier_verdict`) or that of the offered ones moved together, read at the size
    of a change someone makes where its sizes could not judge the derivative: HOLDS when the forward gives a share of
    ``predicted`` (the gradient) inside REACH_RANGE at every size from MULTIPLIER_SIZES_FROM up, the change up and the change
    down each on its own, over ``at_least`` sizes. Every other verdict is returned as it is; a FAIL stays a refusal.
    THE BREAKAGE THIS PREVENTS (240 km, 2 steps, 19 Dec 2026): theta's multiplier read 0.998, 1.038 and 1.021 at 1 +/- 0.3, 0.1 and
    0.03 and was withheld, and u's, with a gradient eleven times smaller, was offered: a question about the physics would have
    changed u and called it the term the measure depends on most."""
    if doc.get("verdict") != NOT_JUDGEABLE or not predicted:
        return doc
    low, high = REACH_RANGE
    seen, said = _multiplier_shares(doc, predicted)
    if len(seen) < at_least or not all(low <= r[way] <= high for r in seen for way in ("up", "down")):
        return doc
    return {**doc, "verdict": HOLDS, "at_its_own_sizes": NOT_JUDGEABLE, "reach": seen,
            "reason": f"{said}; whether it is the exact derivative could not be judged ({doc.get('reason')})"}


def _multiplier_shares(doc: dict, predicted: float) -> tuple[list[dict], str]:
    """What the forward gives of a multiplier's prediction at each size from MULTIPLIER_SIZES_FROM up, up and down, and in words."""
    seen = [{"h": h, "up": float(r["dJ_plus"]) / (h * predicted), "down": -float(r["dJ_minus"]) / (h * predicted)}
            for r in doc.get("rows") or [] for h in (float(r["h"]),) if h >= MULTIPLIER_SIZES_FROM * (1.0 - 1.0e-9)]
    return seen, (", ".join(f"1 + {r['h']:g} gets {100.0 * r['up']:.0f} % and 1 - {r['h']:g} {100.0 * r['down']:.0f} %" for r in seen)
                  + " of what this predicts")


def multiplier_settled(doc: dict, small: dict, predicted: float) -> dict:
    """A multiplier its own sizes could not judge (``doc``), with ``small``, its reading in binary64 with the model's switches held
    (gfs_v17_door.multipliers_right): right there, RIGHT, with what a change someone makes gets beside it; wrong there, FAIL;
    unjudged there too, :func:`multiplier_holds`.
    THE BREAKAGE THIS PREVENTS (240 km, 2 steps, 19 Dec 2026): theta's multiplier read 0.998, 1.038 and 1.021 at 1 +/- 0.3, 0.1 and
    0.03 and was withheld. Its derivative was right: 0.999962 at 1 +/- 1e-6. The switches of the microphysics moved the rest."""
    if doc.get("verdict") != NOT_JUDGEABLE:
        return doc
    kept = {"at_its_own_sizes": NOT_JUDGEABLE, "small_sizes": small}
    if small["verdict"] == FAIL:
        return {**doc, **kept, "verdict": FAIL, "reason": small["reason"]}
    if small["verdict"] == AGREES:
        seen, said = _multiplier_shares(doc, predicted)
        return {**doc, **kept, "verdict": RIGHT, "reach": seen, "reason": f"{small['reason']}" + (f"; {said}" if seen else "")}
    read = multiplier_holds(doc, predicted)
    return {**read, "small_sizes": small, "reason": f"{read['reason']}; {small['reason']}"}


def follows_a_change(doc: dict) -> bool:
    """Whether the model follows a multiplier when it is changed by as much as someone would change it: every share of the
    prediction read at MULTIPLIER_SIZES_FROM and up (``doc["reach"]``), up and down, inside REACH_RANGE. A multiplier its own
    sizes judged has no such reading and follows: it was read at 1 +/- 0.3, 0.1 and 0.03.
    THE BREAKAGE THIS PREVENTS (120 km, 2 steps, 20 Dec 2026): the derivative of turbulence energy's multiplier was exact at
    1 +/- 1e-6 and the second largest of all, and the model gave -4 % to 11 % of it at 0.1 and 0.3. It was offered, so a
    question about the physics could have changed it."""
    low, high = REACH_RANGE
    return all(low <= r[way] <= high for r in doc.get("reach") or [] for way in ("up", "down"))


def multipliers_overall(alone: dict) -> tuple[str, list[str], list[str]]:
    """From the multipliers checked alone ({name: {'verdict': ...}}): (their verdict together, the names offered, the
    names not offered because they could not be judged). FAIL if any failed; NOT JUDGEABLE if none can be offered,
    none checked included (zero comparisons are not a check); HOLDS if any offered one was read only at the size of a change
    (:func:`multiplier_holds`); RIGHT if any was judged only at the small sizes (:func:`multiplier_settled`); PASS when all
    passed; else AGREES TO FIRST ORDER. When one or more offered
    multipliers used smooth-columns judging (param-grad --branch-judge), takes the UNION of excluded columns across
    all offered multipliers (a union over 5 % reads NOT JUDGEABLE)."""
    failing = [f for f, doc in alone.items() if doc["verdict"] == FAIL]
    offered = [f for f, doc in alone.items() if is_offered(doc["verdict"])]
    withheld = [f for f, doc in alone.items() if doc["verdict"] == NOT_JUDGEABLE]
    if failing:
        return FAIL, offered, withheld
    if not offered:
        return NOT_JUDGEABLE, offered, withheld
    smooth_docs = [alone[f] for f in offered if str(alone[f]["verdict"]).startswith(AGREES_SMOOTH_PREFIX)]
    if smooth_docs:
        brs = [doc.get("branch_record") for doc in smooth_docs if isinstance(doc.get("branch_record"), dict)]
        if len(brs) == len(smooth_docs):
            comb_v, _, _, _ = combine_branch_records(brs, require_common_set=True)
            if comb_v is not None:
                return comb_v, offered, withheld
        if len(smooth_docs) == 1:
            return smooth_docs[0]["verdict"], offered, withheld
        return NOT_JUDGEABLE, offered, withheld
    seen = {alone[f]["verdict"] for f in offered}
    return next((word for word in (HOLDS, RIGHT, AGREES) if word in seen), PASS), offered, withheld


def directional_field_verdict(rows: list[dict], bar: float) -> dict:
    """Judge one secondary sensitivity field from its resolved directional observations.

    Each resolved row carries ``h``, ``ratio`` (centred difference over realised displacement derivative ``D``),
    ``asymmetry`` (``|((dJ_+ - p_+) + (dJ_- - p_-))| / (2 |D|)``), ``q`` (``floor / |D|``), and (when provided)
    ``state_digest`` identifying the represented ``(x_+, x_-)`` input pair.
    Judges the **two smallest evaluated resolved sizes with distinct represented input pairs**, retaining all
    observations:
    - Fewer than 2 distinct resolved finite sizes -> ``NOT JUDGEABLE``;
    - Requires ``asymmetry <= FIRST_ORDER_STEADY`` (0.02) at both, and ``|r_1 - r_2| <= FIRST_ORDER_STEADY``;
    - Both intervals ``[r - q, r + q]`` inside ``[1 - bar, 1 + bar]`` -> ``AGREES TO FIRST ORDER``;
    - Both intervals strictly outside ``[1 - bar, 1 + bar]`` on the same side -> ``FAIL``;
    - Otherwise -> ``NOT JUDGEABLE``.
    """
    from woof.ad import gates as G
    steady_lim = float(G.FIRST_ORDER_STEADY)
    resolved = []
    seen_digests: set[str] = set()
    seen_hs: list[float] = []
    for row in sorted(rows, key=lambda r: abs(float(r["h"])) if r.get("h") is not None else math.inf):
        if not row.get("resolved", True):
            continue
        vals = (row.get("h"), row.get("ratio"), row.get("q"), row.get("asymmetry"))
        if any(v is None or not math.isfinite(float(v)) for v in vals):
            continue
        dig = row.get("state_digest")
        if not isinstance(dig, str) or not dig:
            continue
        h_val = abs(float(row["h"]))
        if dig in seen_digests or any(abs(h_val - sh) <= 1e-9 * max(h_val, sh, 1e-300) for sh in seen_hs):
            continue
        seen_digests.add(dig)
        seen_hs.append(h_val)
        resolved.append(row)
    if len(resolved) < 2:
        return {"verdict": NOT_JUDGEABLE, "rows": rows, "judged_sizes": [float(r["h"]) for r in resolved],
                "reason": (f"only {len(resolved)} distinct resolved finite size{'s' if len(resolved) != 1 else ''} "
                           "available (need 2 distinct represented resolved sizes to offer a secondary field)")}
    pair = resolved[:2]
    hs = [float(row["h"]) for row in pair]
    rs = [float(row["ratio"]) for row in pair]
    qs = [float(row["q"]) for row in pair]
    asyms = [float(row["asymmetry"]) for row in pair]
    said = ", ".join(f"{r:.6f} (+/-{q:.4f}, asym {a:.4f}) at h={h:g}" for h, r, q, a in zip(hs, rs, qs, asyms))
    if any(a > steady_lim for a in asyms):
        return {"verdict": NOT_JUDGEABLE, "rows": rows, "judged_sizes": hs,
                "reason": (f"directional readings {said}: asymmetry exceeds {steady_lim:g}, so the forward is not "
                           "locally smooth/linear at these sizes")}
    if abs(rs[0] - rs[1]) > steady_lim:
        return {"verdict": NOT_JUDGEABLE, "rows": rows, "judged_sizes": hs,
                "reason": (f"directional readings {said}: centred ratio moves by {abs(rs[0] - rs[1]):.4f} (> "
                           f"{steady_lim:g}) between sizes, so the forward difference is not steady")}
    lo = [r - q for r, q in zip(rs, qs)]
    hi = [r + q for r, q in zip(rs, qs)]
    in_bar = all(l >= 1.0 - bar and u <= 1.0 + bar for l, u in zip(lo, hi))
    if in_bar:
        return {"verdict": AGREES, "rows": rows, "judged_sizes": hs,
                "agreement": {"h_largest": max(hs), "h_smallest": min(hs), "sizes": 2, "ratio_min": min(rs),
                              "ratio_max": max(rs), "worst": max(abs(r - 1.0) for r in rs), "bar": bar},
                "reason": f"directional readings {said}: both intervals inside {bar:g} and steady across two sizes"}
    above = all(l > 1.0 + bar for l in lo)
    below = all(u < 1.0 - bar for u in hi)
    if above or below:
        return {"verdict": FAIL, "rows": rows, "judged_sizes": hs,
                "reason": (f"directional readings {said}: steady and strictly outside {bar:g} on the same side "
                           "across two sizes: the sensitivity is off by a steady fraction")}
    return {"verdict": NOT_JUDGEABLE, "rows": rows, "judged_sizes": hs,
            "reason": (f"directional readings {said}: intervals straddle the {bar:g} bar or disagree in sign, "
                       "so neither agreement nor a steady miss is established")}


def one_direction_verdict(rows: list[dict], bar: float, what: str = "one direction over every field") -> dict:
    """Is the derivative right? One direction that moves every field, read at two sizes, largest first, and at a third
    when the first two do not decide. The door reads it in binary64 at sizes small enough for the forward to be linear
    (gfs_v17_door.RIGHT_SIZES); how the forward answers a change of the size of an edit is another question (:func:`reach`).

    Each row carries ``h``, ``ratio``, ``asymmetry`` and ``q`` as :func:`directional_field_verdict`'s. Neighbouring
    sizes are judged in the order they were run, and the first pair that decides gives the verdict:
    - both readings must be even-free to FIRST_ORDER_STEADY (asymmetry) and within it of each other;
    - both intervals ``[r - q, r + q]`` inside the bar -> ``AGREES TO FIRST ORDER``;
    - both outside it on the same side, and the reading carried on to a step of nothing (in proportion to h) outside it
      too -> ``FAIL``: a forward that only bends at these sizes comes back to the bar as h falls;
    - otherwise the pair does not decide.
    THE BREAKAGE THIS PREVENTS (120 km, 19 Dec 2026): read at 1, 0.316 and 0.1 K in binary32, this rule failed a right
    derivative: the boundary layer bends below 0.1 K in some columns and below 0.00001 K in others, and two sizes past the
    bend agree with each other (0.8967 and 0.8956)."""
    from woof.ad import gates as G
    steady = float(G.FIRST_ORDER_STEADY)
    seen = [r for r in rows if r.get("resolved", True)
            and all(r.get(k) is not None and math.isfinite(float(r[k])) for k in ("h", "ratio", "asymmetry", "q"))]
    seen.sort(key=lambda r: -abs(float(r["h"])))
    said = ", ".join(f"{float(r['ratio']):.6f} (+/-{float(r['q']):.4f}, asym {float(r['asymmetry']):.4f}) at h={float(r['h']):g}"
                     for r in seen)
    why = "fewer than two sizes resolved above the noise floor"
    for big, small in zip(seen, seen[1:]):
        pair = (big, small)
        hs, rs, qs = ([float(r[k]) for r in pair] for k in ("h", "ratio", "q"))
        if any(float(r["asymmetry"]) > steady for r in pair):
            why = f"the runs up and down differ by more than {steady:g} of the change, so the forward is not smooth there"
            continue
        if abs(rs[0] - rs[1]) > steady:
            why = f"the ratio moves by more than {steady:g} between sizes"
            continue
        if all(r - q >= 1.0 - bar and r + q <= 1.0 + bar for r, q in zip(rs, qs)):
            return {"verdict": AGREES, "rows": rows, "judged_sizes": hs,
                    "agreement": {"h_largest": hs[0], "h_smallest": hs[1], "sizes": 2, "ratio_min": min(rs),
                                  "ratio_max": max(rs), "worst": max(abs(r - 1.0) for r in rs), "bar": bar},
                    "reason": f"{what}, readings {said}: inside {bar:g} at two sizes"}
        limit = rs[1] + (rs[1] - rs[0]) / (hs[0] / hs[1] - 1.0)
        if (all(r + q < 1.0 - bar for r, q in zip(rs, qs)) and limit < 1.0 - bar) or (
                all(r - q > 1.0 + bar for r, q in zip(rs, qs)) and limit > 1.0 + bar):
            return {"verdict": FAIL, "rows": rows, "judged_sizes": hs, "ratio_at_zero_step": limit,
                    "reason": (f"{what}, readings {said}: steady, outside {bar:g} at two sizes and "
                               f"still outside it ({limit:.4f}) at a step of nothing: the gradient is off")}
        why = f"the readings neither stay inside {bar:g} nor stay outside it"
    stops = ", ".join(f"{float(r['h']):g}" for r in rows if r.get("stopped"))
    if stops:
        why += f"; the forward with its switches held stopped at h={stops}"
    return {"verdict": NOT_JUDGEABLE, "rows": rows, "judged_sizes": [float(r["h"]) for r in seen],
            "reason": f"{what}, readings {said or 'none'}: {why}"}


def reach(rows: list[dict], *, size: float = 1.0, where: dict | None = None) -> dict:
    """How far does it hold? The share of the gradient's prediction the forward gives a change of ``size`` K (along the
    gradient's own temperature pattern, ``size`` at its peak), from the ``rows`` that read it.

    ``places_edits`` is true with the share inside :data:`REACH_RANGE` for the change up and for the change down (the reading's
    asymmetry is half their difference): the edit then goes where the gradient points, and its own rerun is the answer. ``where`` (optional, gfs_v17_bends): the few columns that carry most
    of the miss and the share without them. An edit is then placed with those columns left out, so that share decides."""
    seen = [r for r in rows if r.get("ratio") is not None and math.isfinite(float(r["ratio"]))]
    at = next((r for r in seen if math.isclose(float(r["h"]), size, rel_tol=1e-6)), None)
    low, high = REACH_RANGE
    doc = {"size_K": float(size), "range": [low, high], "share": None, "places_edits": False,
           "rows": [{k: r.get(k) for k in ("h", "ratio", "asymmetry")} for r in seen]}
    if at is None:
        return {**doc, "words": f"how the forward answers a {size:g} K change could not be read, so it places no edit"}
    share = float(at["ratio"])
    where = where or {}
    rest = where.get("share_without") if where.get("columns") else None
    judged = share if rest is None else float(rest)
    uneven = abs(float((at.get("asymmetry") if rest is None else where.get("asymmetry_without")) or 0.0))
    doc["share"], doc["places_edits"] = share, bool(low <= judged - uneven and judged + uneven <= high)
    said = (f"a {size:g} K edit gets under 1 % of what this predicts" if 0.0 < share < 0.01 else
            f"a {size:g} K edit gets about {100.0 * share:.0f} % of what this predicts" if share > 0.0 else
            f"a {size:g} K edit moves the measure the other way from what this predicts ({share:.2f} of it)")
    if where:
        doc["where"] = where
        if where.get("columns"):
            said += (f"; the physics of the first step bends, mostly in {len(where['columns']):,} of "
                     f"{where['of_columns']:,} columns")
            if rest is not None:
                said += (f", and with those left out it gets about {100.0 * judged:.0f} %" if judged > 0.0 else
                         ", and with those left out it still moves the other way")
    if not doc["places_edits"]:
        said += ("; the change up and the change down differ, and one of them is" if low <= judged <= high else ";")
        said += f" outside {low:g} to {high:g}, so it places no edit"
    return {**doc, "words": said}


def holds(far: dict | None) -> bool:
    """Whether the forward follows the temperature gradient at the size of an edit: every size :func:`reach` was read at (1 K
    and a third of it), up and down, inside :data:`REACH_RANGE`."""
    low, high = REACH_RANGE
    rows = [r for r in (far or {}).get("rows") or [] if float(r["h"]) >= EDIT_SIZES_FROM]
    return bool((far or {}).get("share") is not None and len(rows) > 1 and all(
        low <= float(r["ratio"]) - abs(float(r.get("asymmetry") or 0.0))
        and float(r["ratio"]) + abs(float(r.get("asymmetry") or 0.0)) <= high for r in rows))


def places_edits(check: dict | None) -> tuple[bool, str]:
    """Whether the gradient of a receipt's ``check`` may place an edit, and why not. One whose derivative is wrong may not.
    Any other may where its reach is inside the range, as the edit's own rerun is the answer; with no reach read, only one
    whose derivative was found right."""
    check = check or {}
    verdict, far = check.get("verdict"), check.get("reach")
    if verdict == FAIL:
        return False, f"the gradient failed its own check against the model{': ' + check['line'] if check.get('line') else ''}"
    if far is not None:
        return bool(far.get("places_edits")), ("" if far.get("places_edits") else
                                               far.get("words") or "the gradient does not hold at the size of an edit")
    if is_offered(verdict):
        return True, ""
    return False, (f"the gradient's own check read {verdict}, and how far it holds at the size of an edit was not read"
                   if verdict else "the gradient has no check")


_VALID_VERDICTS = frozenset((PASS, AGREES, RIGHT, HOLDS, FAIL, NOT_JUDGEABLE))


def sensitivity_fields_overall(checks: dict, *, required=None, proof: bool = False,
                               lead: str | None = None) -> tuple[str, list[str], list[str]]:
    """Aggregate over ALL required exported sensitivity fields in strict precedence order:
    FAIL > HOLDS > NOT JUDGEABLE > RIGHT > AGREES TO FIRST ORDER > PASS.

    Validates the requested field set (missing entries count as NOT JUDGEABLE) and strict verdict vocabulary
    (unknown/empty verdicts count as NOT JUDGEABLE). Under ``proof=True``, only ``PASS`` fields are offered
    (so ``AGREES`` fields are withheld and exit eligibility is not met). Returns ``(verdict, offered, withheld)``.

    ``lead``: the field the command is asked for (the temperature's, whose map it draws). Where its own check offers it, a
    field that could not be judged withholds itself alone and the verdict is that of the fields offered; where it does not,
    the verdict is NOT JUDGEABLE whatever the others read. A field found wrong refuses them all: one reverse run gives every
    field. THE BREAKAGE THIS PREVENTS (120 km, 2 steps, 20 Dec 2026): the temperature gradient agreed with the model to 1 %
    and its map was saved as NOT-JUDGEABLE, because of the vapour, density and momentum nobody had asked for.
    """
    expected = list(required) if required is not None else list(checks)
    if not expected:
        return NOT_JUDGEABLE, [], []
    accept = (PASS,) if proof else OFFERED
    verdicts: list[str] = []
    offered: list[str] = []
    withheld: list[str] = []
    for f in expected:
        doc = checks.get(f)
        v = doc.get("verdict") if isinstance(doc, dict) else None
        if v not in _VALID_VERDICTS:
            v = NOT_JUDGEABLE
        verdicts.append(v)
        if v in accept:
            offered.append(f)
        else:
            withheld.append(f)
    if FAIL in verdicts:
        return FAIL, offered, withheld
    if lead is not None and not proof:
        if lead not in offered:
            return NOT_JUDGEABLE, offered, withheld
        verdicts = [v for v in verdicts if v != NOT_JUDGEABLE]
    if HOLDS in verdicts and not proof:
        return HOLDS, offered, withheld             # the temperature gradient's; a field that could not be judged is withheld
    if NOT_JUDGEABLE in verdicts or (proof and any(v != PASS for v in verdicts)):
        return NOT_JUDGEABLE, offered, withheld
    for word in (HOLDS, RIGHT, AGREES):
        if word in verdicts:
            return word, offered, withheld
    return PASS, offered, withheld


def combine_branch_records(records: list[dict], *, require_common_set: bool = True) -> tuple[str | None, int, int, list[int]]:
    """Take the true UNION of set-aside cells across multiple branch_record dicts.

    Returns ``(verdict_or_None, total_columns, union_changed_count, sorted_union_cells)`` where verdict is
    NOT_JUDGEABLE if the union exceeds MAX_SET_ASIDE_FRACTION (or totals disagree, or ``require_common_set`` is
    True and the records excluded different sets of columns without being re-checked on the common smooth set),
    None if no cells changed, otherwise AGREES ON N OF M COLUMNS; K COLUMNS CHANGE BRANCH."""
    valid = [br for br in records if isinstance(br, dict) and "total_columns" in br]
    if not valid:
        return None, 0, 0, []
    totals = {int(br["total_columns"]) for br in valid}
    if len(totals) != 1:
        return NOT_JUDGEABLE, 0, 0, []
    m_tot = next(iter(totals))
    union_cells = sorted({int(c) for br in valid for c in br.get("set_aside_cells", [])})
    k_tot = len(union_cells)
    if k_tot == 0:
        return None, m_tot, 0, []
    if m_tot > 0 and (k_tot / m_tot) > MAX_SET_ASIDE_FRACTION:
        return NOT_JUDGEABLE, m_tot, k_tot, union_cells
    if require_common_set:
        distinct = {frozenset(int(c) for c in br.get("set_aside_cells", [])) for br in valid}
        if len(distinct) > 1:
            return NOT_JUDGEABLE, m_tot, k_tot, union_cells
    return agrees_on_smooth(m_tot - k_tot, m_tot, k_tot), m_tot, k_tot, union_cells


def overall(parts: dict, *, branch_records: list[dict] | None = None) -> str:
    """One verdict from the parts' verdicts: FAIL if any part fails, else NOT JUDGEABLE if any part cannot be
    judged, else smooth-columns agreement (taking the true UNION of excluded cells when ``branch_records`` is
    provided, so disjoint excluded sets never undercount or bypass the 5% cap), else AGREES TO FIRST ORDER if any
    part agrees only to first order, else PASS."""
    vals = list(parts.values())
    seen = set(vals)
    if FAIL in seen:
        return FAIL
    if NOT_JUDGEABLE in seen:
        return NOT_JUDGEABLE
    smooth_vs = [v for v in vals if isinstance(v, str) and v.startswith(AGREES_SMOOTH_PREFIX)]
    if smooth_vs:
        if branch_records:
            comb_v, _, _, _ = combine_branch_records(branch_records)
            if comb_v is not None:
                return comb_v
        if len(smooth_vs) == 1:
            return smooth_vs[0]
        # Multiple smooth verdicts without branch_records cannot prove their common smooth set is <= 5%
        if len(set(smooth_vs)) > 1 or branch_records is None:
            return NOT_JUDGEABLE
        return smooth_vs[0]
    if STABILISED_AGREES in seen:
        return STABILISED_AGREES
    for word in (HOLDS, RIGHT, AGREES):
        if word in seen:
            return word
    return PASS


def stabilised_band(exact: float, stabilised: float, bar: float) -> dict | None:
    """The band the stabilised gradient's Taylor ratio is judged in: what the stabilisation changes is the derivative
    alone (the forward it is checked against is the same model, so the forward's centred difference over the
    stabilised slope reads ``exact / stabilised`` to first order, not 1), so the band is that factor within the
    door's bar: ``factor * (1 - bar)`` to ``factor * (1 + bar)``.  ``exact`` is the slope <seed, M d> of the exact
    tangent of the same window along the same direction, ``stabilised`` the stabilised one; None when either is zero
    or not finite, or their signs differ (no band: the check cannot be judged).

    THE BREAKAGE THIS PREVENTS: under the stabilisation adjoint-test read a steady 0.954 to 0.968 at all 9 sizes (240
    km, 1 step) and printed FAIL, exit 3, for a gradient that is what the stabilisation makes it: the exact tangent's
    slope there is 0.9638 of the stabilised one.  A fixed band would pass one window and fail the next (2 steps with
    the lagged rate scaled to 0.25 read 0.993 to 0.997)."""
    try:
        e, s, b = float(exact), float(stabilised), float(bar)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(e) and math.isfinite(s)) or e == 0.0 or s == 0.0 or (e > 0.0) != (s > 0.0):
        return None
    c = e / s
    return {"exact_slope": e, "stabilised_slope": s, "factor": c, "low": c * (1.0 - b), "high": c * (1.0 + b),
            "bar": b}


def stabilised_verdict(doc: dict, band: dict | None) -> dict:
    """The Taylor part of adjoint-test under the stabilisation.  ``doc`` is the ladder judged against the exact slope
    (:func:`centred_ladder` with ``derivative`` the band's ``exact_slope`` and the realised derivatives scaled by its
    factor), which is the stabilised ratio judged against the band: each row's stabilised ratio is its ratio times
    the factor.  A PASS or a first-order agreement there is STABILISED AGREES (offered, exit 0, never PASS: the
    gradient is not the forward's derivative); a FAIL or NOT JUDGEABLE stays one (the door's line names the policy)."""
    out = dict(doc)
    if band is None:
        out.update({"verdict": NOT_JUDGEABLE, "stabilised": None,
                    "reason": "the exact tangent's slope along the direction could not be read "
                              "against the stabilised one (zero, not finite or of the other sign), so the band the "
                              "stabilised gradient is judged in is not known"})
        return out
    c = band["factor"]
    rows = []
    for row in doc.get("rows", []):
        r = dict(row)
        ratio = r.get("ratio")
        if ratio is not None and math.isfinite(float(ratio)):
            r["stabilised_ratio"] = float(ratio) * c
        r["stabilised_predicted"] = r["h"] * band["stabilised_slope"]
        rows.append(r)
    out["rows"] = rows
    out["stabilised"] = dict(band)
    head = (f"the stabilised gradient's slope along the direction is {band['stabilised_slope']:.6e} and the exact "
            f"tangent's {band['exact_slope']:.6e}, a factor {c:.6f}, so the forward's centred difference over the "
            f"stabilised slope is judged in the band {band['low']:.6f} to {band['high']:.6f} (the factor within "
            f"{band['bar']:g})")
    verdict = doc.get("verdict")
    if verdict in (PASS, AGREES):
        a = doc.get("agreement") or {}
        if a:
            inside = [x["stabilised_ratio"] for x in rows
                      if "stabilised_ratio" in x and a["h_smallest"] <= x["h"] <= a["h_largest"]]
            said = (f": {a['sizes']} consecutive sizes inside it (h {a['h_largest']:g} to {a['h_smallest']:g}), "
                    f"stabilised ratio {min(inside):.6f} to {max(inside):.6f}")
            if a.get("outside"):
                o = a["outside"]
                said += (f"; outside it at {o['sizes']} other size{'s' if o['sizes'] != 1 else ''} above the noise "
                         f"floor (h {o['h_largest']:g} to {o['h_smallest']:g}: {o['ratio_min'] * c:.6f} to "
                         f"{o['ratio_max'] * c:.6f})")
        else:
            said = f": {doc.get('reason', '')}"
        out.update({"verdict": STABILISED_AGREES, "reason": head + said, "judged_against_exact": doc.get("reason")})
        return out
    out["reason"] = f"{head}: not inside it: {doc.get('reason', '')} (ratios there over the exact tangent's slope)"
    return out


def line(door: str, verdict: str, parts: list[str]) -> str:
    if isinstance(verdict, str) and verdict.startswith(AGREES_SMOOTH_PREFIX):
        tail = ("; offered on the smooth columns only (set-aside branch-changing columns are listed and NOT judged; "
                "--proof offers a result only on PASS)")
    else:
        tail = {NOT_JUDGEABLE: "; not offered: the result is not a checked derivative",
                AGREES: "; offered with this stated agreement, not as a second-order proof (--proof offers a result "
                        "only on PASS)",
                STABILISED_AGREES: "; offered as the derivative of the held and damped model with this stated band, "
                                   "not as the forward's derivative"}.get(verdict, "")
    return f"woof hex {door}: gfs_v17 check {verdict}: " + "; ".join(parts) + tail


def select_branch_set_aside(diffs_by_size: list[tuple[float, dict]], region_cells, *,
                            max_fraction: float = MAX_SET_ASIDE_FRACTION,
                            min_sizes: int = 2, min_decades: float = 0.0) -> tuple[int, dict]:
    """Union forward branch diffs across ALL ladder sizes without discarding any size.

    Never drops leading sizes to get under ``max_fraction``; every size of the ladder is aligned 1:1 against the
    same fixed smooth column set."""
    from . import gfs_v17_branches as BR
    return 0, BR.merge_diffs(diffs_by_size, region_cells)


def _gap_analysis(full_rows: list[dict], smooth_rows: list[dict], deriv_full: float, deriv_smooth: float,
                  floor_smooth: float) -> list[dict]:
    """Decompose the full-mesh centred gap into the smooth-columns residual and the set-aside columns' share.

    Uses per-size realized central slopes when present (``central_derivative``), otherwise nominal slopes.
    Every non-finite input marks ``finite=False`` and ``within_noise_floor=False`` and serializes as None."""
    out = []
    if smooth_rows and len(full_rows) != len(smooth_rows):
        raise ValueError(f"full_rows ({len(full_rows)}) and smooth_rows ({len(smooth_rows)}) must align 1:1")
    for idx, rf in enumerate(full_rows):
        h = float(rf["h"])
        rs = smooth_rows[idx] if smooth_rows else None
        if rs is not None and not math.isclose(h, float(rs["h"]), rel_tol=1e-12, abs_tol=0.0):
            raise ValueError(f"size mismatch at index {idx}: full h={h} vs smooth h={rs['h']}")
        cen_f = float(rf.get("centred", float("nan")))
        dp_f = float(rf.get("dJ_plus", 0.0))
        dm_f = float(rf.get("dJ_minus", 0.0))
        d_full_h = float(rf.get("central_derivative", deriv_full))
        full_finite = all(math.isfinite(x) for x in (h, cen_f, dp_f, dm_f, d_full_h))
        full_gap = (cen_f - d_full_h) if full_finite else float("nan")
        full_finite = bool(full_finite and math.isfinite(full_gap))
        if rs is None:
            out.append({
                "h": h,
                "finite": False,
                "full_gap": _finite_or_none(full_gap),
                "set_aside_gap": _finite_or_none(full_gap),
                "smooth_gap": None,
                "set_aside_gap_share": 1.0 if full_finite and abs(full_gap) > 1.0e-300 else None,
                "unexplained_J": None,
                "noise_floor_smooth": _finite_or_none(floor_smooth),
                "unexplained_over_floor": None,
                "within_noise_floor": False,
                "realised_slope": "central_derivative" in rf,
            })
            continue
        cen_s = float(rs.get("centred", float("nan")))
        dp_s = float(rs.get("dJ_plus", 0.0))
        dm_s = float(rs.get("dJ_minus", 0.0))
        d_smooth_h = float(rs.get("central_derivative", deriv_smooth))
        smooth_finite = all(math.isfinite(x) for x in (cen_s, dp_s, dm_s, d_smooth_h))
        both_finite = bool(full_finite and smooth_finite and math.isfinite(float(floor_smooth)))
        if both_finite:
            smooth_gap = cen_s - d_smooth_h
            set_aside_gap = full_gap - smooth_gap
            unexp_j = abs(h * smooth_gap)
            if not all(math.isfinite(x) for x in (full_gap, smooth_gap, set_aside_gap, unexp_j)):
                both_finite = False
                full_gap = smooth_gap = set_aside_gap = share = unexp_j = uof = None
                within = False
            else:
                share = (set_aside_gap / full_gap) if abs(full_gap) > 1.0e-300 else None
                if share is not None and not math.isfinite(share):
                    both_finite = False
                    share = None
                    within = False
                    uof = None
                else:
                    fl = float(floor_smooth)
                    within = bool(unexp_j <= fl) if fl > 0.0 else bool(unexp_j == 0.0)
                    uof = (unexp_j / fl) if fl > 0.0 else (0.0 if unexp_j == 0.0 else None)
                    if uof is not None and not math.isfinite(uof):
                        both_finite = False
                        uof = None
                        within = False
        else:
            smooth_gap = set_aside_gap = share = unexp_j = uof = None
            within = False
        out.append({
            "h": h,
            "finite": both_finite,
            "full_gap": _finite_or_none(full_gap),
            "set_aside_gap": _finite_or_none(set_aside_gap),
            "smooth_gap": _finite_or_none(smooth_gap),
            "set_aside_gap_share": _finite_or_none(share),
            "unexplained_J": _finite_or_none(unexp_j),
            "noise_floor_smooth": _finite_or_none(floor_smooth),
            "unexplained_over_floor": _finite_or_none(uof),
            "within_noise_floor": within,
            "realised_slope": ("central_derivative" in rf) or ("central_derivative" in rs),
        })
    return out


def _clean_by_scheme(by_scheme: dict) -> dict:
    """Strip internal helper keys (by_step_cells) from by_scheme before serializing to receipt.json."""
    out = {}
    for scheme, sinfo in by_scheme.items():
        switches = {}
        for sw, winfo in sinfo.get("by_switch", {}).items():
            switches[sw] = {
                "count": int(winfo["count"]),
                "cells": list(winfo["cells"]),
                "by_step": dict(winfo.get("by_step", {})),
            }
        out[scheme] = {"count": int(sinfo["count"]), "cells": list(sinfo["cells"]), "by_switch": switches}
    return out


def _gap_is_explained(smooth_doc: dict, gap_rows: list[dict], floor_smooth: float) -> bool:
    """True ONLY when every judged full-mesh and smooth row is finite AND the unexplained smooth residual
    ``|h * (full_gap - set_aside_gap)|`` is strictly within ``floor_smooth`` (no 2x or relative-bar allowance)
    across the judged smooth sizes."""
    sv = smooth_doc["verdict"]
    if sv not in OFFERED or not gap_rows:
        return False
    if not all(r.get("finite", False) for r in gap_rows):
        return False
    if sv == PASS:
        # G.taylor_test stops its second-order window above the noise floor; verify that the smooth residual
        # genuinely settles inside the noise floor at/below the bottom of the window (at least 2 sizes on any
        # multi-size ladder, plus the smallest size itself, never allowing a single size to qualify).
        min_req = 1 if len(gap_rows) == 1 else 2
        ordered = sorted(gap_rows, key=lambda r: -float(r["h"]))
        if not ordered[-1]["within_noise_floor"]:
            return False
        win = smooth_doc.get("window")
        if win:
            h_lo = float(win[1])
            at_or_below = [r for r in ordered if float(r["h"]) <= h_lo * (1.0 + 1e-9)]
            return sum(1 for r in at_or_below if r["within_noise_floor"]) >= min_req
        return sum(1 for r in ordered if r["within_noise_floor"]) >= min_req
    # AGREES TO FIRST ORDER: EVERY size in the agreed range (at least 2 sizes) must lie strictly <= floor_smooth
    ag = smooth_doc.get("agreement") or {}
    h_hi, h_lo = ag.get("h_largest"), ag.get("h_smallest")
    if h_hi is not None and h_lo is not None:
        in_range = [r for r in gap_rows if float(h_lo) * (1.0 - 1e-9) <= r["h"] <= float(h_hi) * (1.0 + 1e-9)]
    else:
        in_range = list(gap_rows)
    min_req = 1 if len(gap_rows) == 1 else 2
    return len(in_range) >= min_req and all(r["within_noise_floor"] for r in in_range)


def _empty_smooth_doc(m: int) -> dict:
    return {
        "verdict": NOT_JUDGEABLE,
        "reason": f"all {m} columns changed branch in the forward (0 smooth columns remain)",
        "rows": [],
    }


def _zero_signal_smooth_doc(rows: list[dict], n: int, m: int) -> dict:
    clean_rows = [{**r, "ratio": None} for r in rows]
    return {
        "verdict": NOT_JUDGEABLE,
        "reason": (f"smooth columns ({n} of {m}) carry zero predicted derivative and zero measured change "
                   "(no smooth signal to judge)"),
        "rows": clean_rows,
    }


def _is_zero_smooth_signal(smooth_rows: list[dict], deriv_smooth: float, floor_smooth: float) -> bool:
    if not (math.isfinite(float(deriv_smooth)) and abs(float(deriv_smooth)) == 0.0):
        return False
    if not smooth_rows:
        return False
    fl = float(floor_smooth) if math.isfinite(float(floor_smooth)) and float(floor_smooth) > 0.0 else 0.0
    for r in smooth_rows:
        h = float(r.get("h", float("nan")))
        dp = float(r.get("dJ_plus", float("nan")))
        dm = float(r.get("dJ_minus", float("nan")))
        if not (math.isfinite(h) and math.isfinite(dp) and math.isfinite(dm)):
            return False
        if abs(dp) > fl or abs(dm) > fl:
            return False
        # Never override a genuine FAIL when a realized step carries a nonzero slope OR when ANY (+h, -h, or
        # centred) residual exceeds floor_smooth (e.g. +0.9*fl measured vs -0.9*fl predicted = 1.8*fl)!
        cen_j = 0.5 * (dp - dm)
        if abs(cen_j - h * float(deriv_smooth)) > fl:
            return False
        dc_val = None
        dp_val = None
        if "central_derivative" in r and r["central_derivative"] is not None:
            dc_val = float(r["central_derivative"])
            if (not math.isfinite(dc_val) or abs(h * dc_val) > fl
                    or abs(cen_j - h * dc_val) > fl
                    or abs(dp - h * dc_val) > fl
                    or abs(dm + h * dc_val) > fl):
                return False
        if "derivative_along_step" in r and r["derivative_along_step"] is not None:
            dp_val = float(r["derivative_along_step"])
            if (not math.isfinite(dp_val) or abs(h * dp_val) > fl
                    or abs(dp - h * dp_val) > fl
                    or abs(dm + h * dp_val) > fl):
                return False
        if dp_val is not None and dc_val is not None:
            # Exact negative-step realized prediction: rp = h*dp_val, rp - rm = 2*h*dc_val => rm = h*(dp_val - 2*dc_val)
            rm_pred = h * (dp_val - 2.0 * dc_val)
            if not math.isfinite(rm_pred) or abs(rm_pred) > fl or abs(dm - rm_pred) > fl:
                return False
    return True


def branch_judged_ladder(full_ladder: dict, smooth_ladder: dict, branch_summary: dict, *,
                         measure_weight_share: float, deriv_full: float, deriv_smooth: float,
                         floor_smooth: float, bar: float, proof: bool = False,
                         measure_value_share: float | None = None,
                         measure_value_set_aside: float | None = None) -> dict:
    """Combine a full-mesh ladder and a forward-branch-record smooth-columns ladder under the four strict rules:
      1. Set-aside columns come ONLY from +h vs -h forward branch records (never gradient mismatch).
      2. Full-mesh and smooth-columns ladders, per-scheme/switch counts, cell indices, measure weight/value/deriv
         shares, and 1:1 per-size gap shares are all kept in the returned dict and strict JSON receipt.
      3. Ordering (non-bypassable):
         - --proof: unchanged full-mesh --proof verdict (never widened);
         - K == 0: full-mesh verdict (no column changed branch);
         - N == 0 (100% switched, e.g. TKE floor): NOT JUDGEABLE (exit 4; checked before smooth FAIL so 0/0 never
           produces NaN or FAIL);
         - smooth FAIL: FAIL (exit 3; checked BEFORE full-mesh agreement AND before the 5% cap so cancellation in
           the full mean can NEVER hide a smooth-column error);
         - K / M > 5%: NOT JUDGEABLE (exit 4; checked BEFORE full-mesh agreement so cancellation never bypasses 5%);
         - finite full & smooth + smooth PASS/AGREES + strict noise-floor gap_explained:
           AGREES ON N OF M COLUMNS; K COLUMNS CHANGE BRANCH (exit 0, offered as smooth-only; never unqualified
           agreement when K > 0);
         - otherwise: NOT JUDGEABLE (exit 4).
      4. Set-aside columns are explicitly recorded as NOT JUDGED (never as agreeing)."""
    full_rows = list(full_ladder.get("rows", []))
    m = int(branch_summary["total_columns"])
    k = int(branch_summary["changed_count"])
    n = int(branch_summary["smooth_count"])
    frac = float(branch_summary["changed_fraction"])
    if n == 0:
        smooth_ladder = _empty_smooth_doc(m)
    elif _is_zero_smooth_signal(list(smooth_ladder.get("rows", [])), deriv_smooth, floor_smooth):
        smooth_ladder = _zero_signal_smooth_doc(list(smooth_ladder.get("rows", [])), n, m)
    smooth_rows = list(smooth_ladder.get("rows", []))
    gap_rows = _gap_analysis(full_rows, smooth_rows, deriv_full, deriv_smooth, floor_smooth)
    all_finite = bool(gap_rows) and all(r["finite"] for r in gap_rows)
    df_ok = math.isfinite(float(deriv_full)) and abs(float(deriv_full)) > 1.0e-300
    ds_ok = math.isfinite(float(deriv_smooth))
    deriv_set_aside = (float(deriv_full) - float(deriv_smooth)) if (math.isfinite(float(deriv_full)) and ds_ok) else None
    deriv_share_abs = (abs(deriv_set_aside) / abs(float(deriv_full))) if (df_ok and deriv_set_aside is not None and math.isfinite(deriv_set_aside)) else None
    deriv_share_signed = (deriv_set_aside / float(deriv_full)) if (df_ok and deriv_set_aside is not None and math.isfinite(deriv_set_aside)) else None
    full_v = full_ladder["verdict"]
    smooth_v = smooth_ladder["verdict"]
    explained = _gap_is_explained(smooth_ladder, gap_rows, floor_smooth)

    if proof:
        verdict = full_v
        reason = full_ladder["reason"]
    elif k == 0:
        verdict = full_v
        reason = full_ladder["reason"]
    elif n == 0:
        verdict = NOT_JUDGEABLE
        reason = (f"{k} of {m} columns (100.00%) changed branch in the forward (0 smooth columns remain; "
                  f"> {100.0 * MAX_SET_ASIDE_FRACTION:g}% limit); not judgeable at this window")
    elif smooth_v == FAIL:
        verdict = FAIL
        reason = f"smooth columns ({n} of {m}) FAILED: {smooth_ladder['reason']}"
    elif frac > MAX_SET_ASIDE_FRACTION:
        verdict = NOT_JUDGEABLE
        reason = (f"{k} of {m} columns ({100.0 * frac:.2f}%) changed branch in the forward "
                  f"(> {100.0 * MAX_SET_ASIDE_FRACTION:g}% limit); not judgeable at this window")
    elif not all_finite:
        verdict = NOT_JUDGEABLE
        reason = "a full-mesh or smooth-columns difference is not finite, so the full-mesh gap cannot be verified"
    elif smooth_v in OFFERED and explained:
        verdict = agrees_on_smooth(n, m, k)
        reason = (f"smooth columns ({n} of {m}) {smooth_v} ({smooth_ladder['reason']}); "
                  f"{k} of {m} columns ({100.0 * frac:.2f}%) changed branch in the forward and carry the full-mesh gap "
                  "(listed; not judged there)")
    elif smooth_v in OFFERED and not explained:
        verdict = NOT_JUDGEABLE
        reason = (f"smooth columns ({n} of {m}) read {smooth_v}, but the unexplained gap outside the {k} "
                  "branch-changing columns exceeds the smooth noise floor")
    else:
        verdict = NOT_JUDGEABLE
        reason = f"smooth columns ({n} of {m}) {smooth_v}: {smooth_ladder['reason']}"

    branch_doc = sanitize_json({
        "source": "forward branch records only (+h vs -h; never gradient mismatch)",
        "total_columns": m,
        "smooth_columns": n,
        "set_aside_count": k,
        "set_aside_fraction": frac,
        "max_set_aside_fraction": MAX_SET_ASIDE_FRACTION,
        "set_aside_cells": list(branch_summary["changed_cells"]),
        "set_aside_not_judged": True,
        "smooth_only": bool(isinstance(verdict, str) and verdict.startswith(AGREES_SMOOTH_PREFIX)),
        "not_judged_note": (f"{k} columns changed branch in the forward and are NOT judged by this check"
                            if k else "no column changed branch in the forward"),
        "measure_weight_share": _finite_or_none(measure_weight_share),
        "measure_value_set_aside": _finite_or_none(measure_value_set_aside),
        "measure_value_share": _finite_or_none(measure_value_share),
        "measure_derivative_share": _finite_or_none(deriv_share_abs),
        "measure_derivative_share_signed": _finite_or_none(deriv_share_signed),
        "deriv_full": _finite_or_none(deriv_full),
        "deriv_smooth": _finite_or_none(deriv_smooth),
        "deriv_set_aside": _finite_or_none(deriv_set_aside),
        "gap_explained": bool(explained),
        "by_scheme": _clean_by_scheme(branch_summary["by_scheme"]),
        "by_size": list(branch_summary.get("by_size", [])),
        "gap_by_size": gap_rows,
    })
    out = sanitize_json(dict(full_ladder))
    out.update({
        "verdict": verdict,
        "reason": reason,
        "full_mesh": sanitize_json(full_ladder),
        "smooth_columns": sanitize_json(smooth_ladder),
        "branch_record": branch_doc,
    })
    return out


def branch_judged_multiplier(full_rows: list[dict], smooth_rows: list[dict], branch_summary: dict, *,
                             measure_weight_share: float, deriv_full: float, deriv_smooth: float,
                             floor_smooth: float, bar: float, proof: bool = False,
                             measure_value_share: float | None = None,
                             measure_value_set_aside: float | None = None, floor_full: float = 0.0) -> dict:
    """Apply the same forward-branch-record judging rules to one param-grad tendency multiplier checked alone.
    ``floor_full`` is the noise floor of the whole measure, ``floor_smooth`` that of its smooth columns."""
    full_doc = multiplier_verdict(full_rows, bar, proof=proof, floor=floor_full)
    m = int(branch_summary["total_columns"])
    n = int(branch_summary["smooth_count"])
    if n == 0 or not smooth_rows:
        smooth_doc = _empty_smooth_doc(m)
    elif _is_zero_smooth_signal(smooth_rows, deriv_smooth, floor_smooth):
        smooth_doc = _zero_signal_smooth_doc(smooth_rows, n, m)
    else:
        smooth_doc = multiplier_verdict(smooth_rows, bar, proof=proof, floor=floor_smooth)
    return branch_judged_ladder(
        full_doc, smooth_doc, branch_summary,
        measure_weight_share=measure_weight_share, deriv_full=deriv_full, deriv_smooth=deriv_smooth,
        floor_smooth=floor_smooth, bar=bar, proof=proof,
        measure_value_share=measure_value_share, measure_value_set_aside=measure_value_set_aside,
    )


def print_rows(door: str, ladder: dict, unit: str = "") -> None:
    if "smooth_columns" in ladder and "branch_record" in ladder:
        print_side_by_side(door, ladder, unit=unit)
        return
    band = ladder.get("stabilised")
    for row in ladder.get("rows", []):
        order = row.get("order")
        rat = row.get("stabilised_ratio", row.get("ratio")) if band else row.get("ratio")
        rat_s = f"{rat:.6f}" if rat is not None and math.isfinite(float(rat)) else "none"
        pred = row["stabilised_predicted"] if band else row["predicted"]
        print(f"woof hex {door}: check h={row['h']:g}{unit}: dJ(+h)={row['dJ_plus']:.6e} dJ(-h)={row['dJ_minus']:.6e} "
              f"centred={row['centred']:.6e} predicted/h={pred / row['h']:.6e} "
              f"ratio={rat_s}" + (f" (band {band['low']:.6f} to {band['high']:.6f})" if band else "")
              + (f" order={order:.2f}" if order is not None else ""),
              flush=True)


def print_side_by_side(door: str, doc: dict, unit: str = "", label: str = "") -> None:
    """Print full-mesh and smooth-columns ladders side by side with per-scheme/switch set-aside counts and shares."""
    br = doc["branch_record"]
    full_rows = doc.get("full_mesh", doc).get("rows", [])
    sm_rows = doc["smooth_columns"].get("rows", [])
    gap_by_size = {float(g["h"]): g for g in br.get("gap_by_size", [])}
    size_counts = {float(s["h"]): int(s["changed_count"]) for s in br.get("by_size", [])}
    tag = f" {label}" if label else ""
    m, n, k = br["total_columns"], br["smooth_columns"], br["set_aside_count"]
    def _fmt_pct(val, *, signed: bool = False) -> str:
        if val is None:
            return "n/a"
        fv = float(val)
        pct_v = 100.0 * fv
        if not math.isfinite(pct_v):
            return "n/a"
        return f"{pct_v:+.1f}%" if signed else f"{pct_v:.2f}%"

    print(f"woof hex {door}: check{tag} full-mesh vs smooth-columns ({n}/{m} smooth; {k} changed branch = "
          f"{_fmt_pct(br.get('set_aside_fraction'))}):", flush=True)
    for idx, rf in enumerate(full_rows):
        h = float(rf["h"])
        rs = sm_rows[idx] if idx < len(sm_rows) else None
        fr = rf.get("ratio")
        fr_s = f"{fr:.6f}" if fr is not None and math.isfinite(float(fr)) else "none"
        fo = rf.get("order")
        fo_s = f"{fo:.2f}" if fo is not None and math.isfinite(float(fo)) else "--"
        if rs is not None:
            sr = rs.get("ratio")
            sr_s = f"{sr:.6f}" if sr is not None and math.isfinite(float(sr)) else "none"
            so = rs.get("order")
            so_s = f"{so:.2f}" if so is not None and math.isfinite(float(so)) else "--"
        else:
            sr_s, so_s = "none", "--"
        g = gap_by_size.get(h, {})
        gsh_s = _fmt_pct(g.get("set_aside_gap_share"), signed=True)
        uof = g.get("unexplained_over_floor")
        uof_s = f"{float(uof):.2f}x" if (uof is not None and math.isfinite(float(uof))) else "n/a"
        ks = size_counts.get(h, k)
        print(f"woof hex {door}:   h={h:g}{unit}: full ratio={fr_s} (ord={fo_s}) | "
              f"smooth ratio={sr_s} (ord={so_s}) | "
              f"K_sw={ks} gap_share={gsh_s} unexp/floor={uof_s}", flush=True)
    print(f"woof hex {door}:   set-aside columns{tag}: {k}/{m} ({_fmt_pct(br.get('set_aside_fraction'))}, limit 5.0%), "
          f"measure weight share={_fmt_pct(br.get('measure_weight_share'))}, "
          f"measure J share={_fmt_pct(br.get('measure_value_share'))}, "
          f"deriv share={_fmt_pct(br.get('measure_derivative_share'))} (NOT JUDGED there)", flush=True)
    for scheme, sinfo in br.get("by_scheme", {}).items():
        sw_txt = ", ".join(f"{sw}={wi['count']}" for sw, wi in sinfo.get("by_switch", {}).items())
        print(f"woof hex {door}:     scheme {scheme}: {sinfo['count']} cols ({sw_txt})", flush=True)
    if br.get("set_aside_cells"):
        cells = br["set_aside_cells"]
        shown = cells[:32]
        more = f" ... (+{len(cells) - 32} more in receipt.json)" if len(cells) > 32 else ""
        print(f"woof hex {door}:     set-aside mesh cells (not judged): {shown}{more}", flush=True)
