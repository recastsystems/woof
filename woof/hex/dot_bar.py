"""The window check's verdict: one definition, used by every door that judges the whole-state dot.

The window check compares two dot products of the same float32 window, <y, M x> (tangent) and <M^T y, x>
(adjoint). The ordinary verdict uses the following relative scale:

    one rounding  rho = 2^-23 (float32 epsilon) x max(|<y, M x>|, |<M^T y, x>|)
    reading       r   = (<M^T y, x> - <y, M x>) / rho          (signed)

Both sums are binary64 in the runner (each float32 word is widened before its product; window.rs win_dot2_f32), so
the float32 rounding is in the words, not in the sums. For this definition |r| is exactly rel / 2^-23, where rel is
the runner's rel_aligned of the self form (|a - b| / max(|a|, |b|)).

The bar (the table's ``thresholds.self_dot_bar``, setting ``roundings``, the default):
  (a) every direction within ``each_within_roundings`` (4) roundings, about 4.8e-07 relative;
  (b) over at least ``drift.min_directions`` (8) directions, no one-signed drift: the mean reading lies within
      ``drift.standard_errors`` (2) standard errors of zero.
The setting ``strict`` keeps the earlier bar, 1e-07 relative (0.84 of one rounding), for anyone who wants it.

THE BREAKAGE THIS PREVENTS: a bar below one rounding measured luck, not the derivative. The released, unchanged
build scored on the model's fields reads 0.3 to 0.6 roundings rms, passes 12 of 12 directions at 12 km, yet missed
one 3 km direction in five at 1.18 roundings (1.406e-07), and the README command passed on one install (8.575e-08)
and failed on another (2.046e-07, 1.72 roundings). A real wrong term still fails: the cumulus port's window reads
128 to 705 roundings (fails a), the 30-step 12 km window reads seven of eight directions positive (fails b).
The gradient test against the real model is a separate check with its own 1 per cent bar; nothing here changes it.

A long binary32 window can accumulate error in both sweeps. The dot scale counts neither the depth of the
arithmetic nor cancellation in a particular pair. The optional redraw check measures scatter at fixed sizes
of each direction. A forward-consistent field can dominate a combined dot: field-isolated reverse checks are
required alongside the pooled measurements.
"""
from __future__ import annotations

import math
import os

#: float32 epsilon. The reporting scale is twice the round-to-nearest unit roundoff.
EPS32 = 2.0 ** -23
#: the environment word that names the bar for the window runner (the door sets it on every window it starts)
RUNNER_ENV = "AD_DOT_BAR"
#: the environment word a user may set instead of --dot-bar
USER_ENV = "WOOF_HEX_DOT_BAR"
SETTINGS = ("roundings", "strict")


def roundings(y_mx: float | None, x_mty: float | None) -> float | None:
    """The signed reading in float32 roundings of the dot; None when either side is missing or not finite."""
    if y_mx is None or x_mty is None:
        return None
    a, b = float(y_mx), float(x_mty)
    if not (math.isfinite(a) and math.isfinite(b)):
        return None
    if a == b:
        return 0.0
    size = max(abs(a), abs(b))
    return (b - a) / (EPS32 * size)


def roundings_of_rel(rel: float | None) -> float | None:
    """|r| from a relative reading alone (rel_aligned): the same number without its sign."""
    if rel is None or not math.isfinite(float(rel)):
        return None
    return abs(float(rel)) / EPS32


def bar_of(table: dict, setting: str | None = None) -> dict:
    """The bar in force: the table's self_dot_bar block with the setting chosen (--dot-bar, else WOOF_HEX_DOT_BAR,
    else the table's default), and its relative size ``rel`` (what one direction's rel_aligned may reach)."""
    spec = table["thresholds"]["self_dot_bar"]
    chosen = setting or os.environ.get(USER_ENV) or spec["default"]
    if chosen not in SETTINGS:
        raise ValueError(f"the whole-state dot's bar {chosen!r} is not one of {', '.join(SETTINGS)}")
    if chosen == "strict":
        rel = float(spec["strict"]["relative"])
        return {"setting": "strict", "rel": rel, "each_within_roundings": rel / EPS32, "drift": None,
                "words": f"strict: the two sides agree within {rel:.0e} relative ({rel / EPS32:.2f} of one "
                         "single-precision rounding of the dot), on every direction"}
    k = float(spec["each_within_roundings"])
    drift = dict(spec["drift"])
    return {"setting": "roundings", "rel": k * EPS32, "each_within_roundings": k, "drift": drift,
            "words": bar_sentence(k, drift)}


def bar_sentence(k: float, drift: dict | None) -> str:
    """The bar in one plain sentence (printed by every door beside the reading)."""
    s = (f"the two sides of the dot must agree within {k:g} single-precision roundings of the dot "
         f"(one rounding is 2^-23 of its size, so {k:g} is {k * EPS32:.2e} relative), because the model and its "
         "derivative run in single precision")
    if drift:
        s += (f"; over {drift['min_directions']} or more directions the mean reading must also lie within "
              f"{drift['standard_errors']:g} standard errors of zero (no one-signed drift)")
    return s


def runner_env(bar: dict) -> dict:
    """The words the window runner reads for its own valid_derivative (the same bar, so both say the same)."""
    if bar["setting"] == "strict":
        return {RUNNER_ENV: f"relative:{bar['rel']!r}"}
    return {RUNNER_ENV: f"roundings:{bar['each_within_roundings']:g}"}


def judge_one(y_mx: float | None, x_mty: float | None, bar: dict, rel_aligned: float | None = None) -> dict:
    """One direction: part (a) only. Without both sides, the runner's rel_aligned gives the same size unsigned."""
    r = roundings(y_mx, x_mty)
    if r is None and rel_aligned is not None:
        r = roundings_of_rel(rel_aligned)
    rel = None if r is None else abs(r) * EPS32
    ok = r is not None and abs(r) <= bar["each_within_roundings"] * (1.0 + 1e-12)
    return {"roundings": r, "rel": rel, "pass": ok}


def judge_many(readings: list[float | None], bar: dict) -> dict:
    """Several directions: (a) each within the bar; (b) with at least drift.min_directions readings, the mean within
    drift.standard_errors standard errors of zero. With fewer readings (b) is not judged and says so."""
    k = bar["each_within_roundings"]
    rs = [None if r is None else float(r) for r in readings]
    each = [r is not None and abs(r) <= k * (1.0 + 1e-12) for r in rs]
    part_a = bool(rs) and all(each)
    good = [r for r in rs if r is not None]
    n = len(good)
    mean = sum(good) / n if n else None
    sd = math.sqrt(sum((r - mean) ** 2 for r in good) / (n - 1)) if n >= 2 else None
    se = sd / math.sqrt(n) if sd is not None else None
    drift = bar.get("drift")
    if drift is None:
        part_b, why_b = None, "the strict setting judges each direction only"
    elif n < int(drift["min_directions"]):
        part_b, why_b = None, (f"not judged: {n} directions read, the drift test needs "
                               f"{drift['min_directions']}")
    else:
        lim = float(drift["standard_errors"]) * (se or 0.0)
        part_b = abs(mean) <= lim if se else mean == 0.0
        why_b = (f"mean {mean:+.2f} roundings, standard error {se:.2f}: "
                 + ("within" if part_b else "NOT within") + f" {drift['standard_errors']:g} standard errors of zero")
    ok = part_a and part_b is not False and n == len(rs)
    return {"readings": rs, "each_pass": each, "within_each": part_a, "n": n, "mean": mean, "sd": sd, "se": se,
            "positive": sum(1 for r in good if r > 0), "no_drift": part_b, "no_drift_why": why_b, "pass": ok}


#: --dot-redraw: the second reading of every direction is taken with the direction resized by this factor. 3 is not a
#: power of two, so binary32 operations can round differently; a linear operator's transpose miss, a fraction of
#: the dot, is the same at every size.
REDRAW_FACTOR = 3.0
#: the kept-value test's level: the directions' readings may spread more than rounding alone spreads them only with a
#: probability under 1 in 100 when the transpose is exact.
REDRAW_F_LEVEL = 0.01


def _betacf(a: float, b: float, x: float) -> float:
    """The continued fraction of the regularized incomplete beta function (modified Lentz)."""
    tiny, qab, qap, qam = 1e-300, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """The regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def f_upper_tail(f: float, d1: int, d2: int) -> float:
    """P(F > f) for Fisher's F with (d1, d2) degrees of freedom."""
    if f <= 0.0:
        return 1.0
    return 1.0 - _betai(d1 / 2.0, d2 / 2.0, d1 * f / (d1 * f + d2))


def judge_redraw(first: list[float | None], second: list[float | None], bar: dict,
                 third: list[float | None] | None = None) -> dict:
    """Balanced repeated readings of each direction. Estimate within-direction variance with
    n*(m-1) degrees of freedom for n directions and m sizes. Drift of the grand mean and
    excess variance between directions are tested separately. The F reference assumes
    independent, normal errors of comparable variance. This checks consistency only.
    """
    k = float(bar["each_within_roundings"])
    drift = bar.get("drift") or {}
    need = int(drift.get("min_directions") or 8)
    samples = [first, second] if third is None else [first, second, third]
    base = {"first": first, "second": second, "third": third, "factor": REDRAW_FACTOR, "n": len(first)}
    why = None
    if bar.get("setting") != "roundings":
        why = "strict judges every reading on the fixed bar"
    elif any(len(sample) != len(first) or any(r is None or not math.isfinite(r) for r in sample)
             for sample in samples):
        why = "a direction or finite reading is missing at one or more sizes"
    elif len(first) < need:
        why = f"the redraw verdict needs {need} directions at every size"
    if why:
        return {**base, "judged": False, "pass": False, "why": why}
    rows = [resize_estimate(rs, bar) for rs in zip(*samples)]
    n, m = len(rows), len(samples)
    means = [r["mean"] for r in rows]
    within = math.fsum(r["sigma"] ** 2 for r in rows) / n
    sigma = math.sqrt(within)
    each_lim = k * max(1.0, sigma / math.sqrt(m))
    # one direction's own spread is judged only from three sizes on: two sizes cannot place it (a 30-step direction
    # read -23.34 and -18.14 at two sizes and +6.80 at the third), and with two the pooled spread is the unit, as the
    # gfs_v17 window's two-size reading of its random pairs uses it
    each = [abs(r["mean"]) <= each_lim * (1.0 + 1e-12) and (m < 3 or r["consistent"]) for r in rows]
    grand = math.fsum(means) / n
    se = max(1.0, sigma) / math.sqrt(m * n)
    drift_lim = float(drift["standard_errors"]) * se
    no_drift = abs(grand) <= drift_lim
    var_means = math.fsum((v - grand) ** 2 for v in means) / (n - 1)
    df = [n - 1, n * (m - 1)]
    # the kept-value unit is never below one rounding of the dot, as the direction and drift limits are: an exact
    # transpose read in binary64 (readings of 1e-9 roundings, nearly equal at every size) otherwise read F = 11.27,
    # P = 0.001, a kept value a thousand million times below what the check resolves
    f = m * var_means / max(within, 1.0)
    p = f_upper_tail(f, *df) if math.isfinite(f) else 0.0
    no_kept = p >= REDRAW_F_LEVEL
    return {**base, "judged": True, "means": means, "per_direction": rows, "sigma": sigma,
            "each_limit": each_lim, "each_pass": each, "within_each": all(each),
            "mean": grand, "se": se, "drift_limit": drift_lim, "no_drift": no_drift,
            "f": f if math.isfinite(f) else None, "f_df": df, "f_p": p, "no_kept_value": no_kept,
            "pass": all(each) and no_drift and no_kept,
            "words": (f"{m} sizes per direction, measured spread {sigma:.2f} roundings "
                      f"({df[1]} degrees of freedom), direction mean limit {each_lim:.2f}, "
                      f"grand mean {grand:+.2f} (limit {drift_lim:.2f}), F = {f:.2f} on {df}, P = {p:.3f}")}


def resize_estimate(readings, bar: dict) -> dict:
    """Observed scatter for one seed. A scale-invariant error cancels from this estimate.
    Also check that the observed range reaches the original bar, so a large spread on
    one side cannot by itself explain a miss. Neither criterion is a transpose proof.
    """
    from statistics import mean, stdev

    readings = list(readings)
    if len(readings) < 2 or any(r is None or not math.isfinite(r) for r in readings):
        return {"readings": readings, "consistent": False, "why": "need finite dots at two or more sizes"}
    center = mean(readings)
    sigma = stdev(readings)
    se = sigma / math.sqrt(len(readings))
    k = bar["each_within_roundings"]
    reaches_bar = min(readings) <= k and max(readings) >= -k
    return {"readings": readings, "mean": center, "sigma": sigma, "se": se,
            "reaches_bar": reaches_bar, "consistent": reaches_bar and abs(center) <= k * max(1.0, se)}
