# SPDX-License-Identifier: Apache-2.0
"""The word-by-word gate of a gfs_v17 twin: the engine's G3 (woof.ad.gates.taylor_test) applied to every output word
of every input direction, with the switches the forward sits on counted from the forward and the tangent around the
point, never from the tangent's disagreement with the finite difference.

WHY.  The slot gate's aggregate (check.slot_gates: one ratio <FD, TL> / <TL, TL> per input-output pair at one size for
all columns, every point where FD and TL differ dropped as "on a switch") cannot judge a land model whose columns sit
on switches at every size (canopy water, snow and precipitation exactly at zero, phase change at 273.15 K, iteration
exits): it either reads a near-switch column's finite difference as the tangent's error, or drops a column where the
tangent IS wrong as a "switch point".  This gate judges each word on its own and drops nothing: every word is in one
of the classes below, and the verdict fails on any word in a FAIL class.

PER WORD (y0 = y(x); y(x +- h v) at gates.DEFAULT_SIZES, 15 sizes over 7 decades; the tangent T at x and at x +- 1e-9 v):
  taylor / first-order   gates.taylor_test on the word passes (remainder of the + side falls at slope >= 1.8 over
                         two decades above the noise floor, or the central difference agrees at >= 3 sizes over a
                         decade, within the shared 2 % band, as the regional adjoint's G3 is judged in binary64);
                         the gate also counts how many first-order words agree to 1e-6 (binary64's band: 1e-6, or
                         four times the difference's own rounding where that is larger)
  held-side              a switch AT x (a kink): the test passes on one side alone (the other side's remainder falls
                         at slope 1); the held branch's derivative is that side's, as the generator's rule holds it
  held-flat-side         T is exactly 0 and the forward is exactly flat on one side at the three smallest sizes
                         (a limiter at its bound: canopy water, snow or rain at exactly zero)
  switch-at-point        the test passes with the tangent at x + 1e-9 v or x - 1e-9 v: the branch AT x differs from
                         both sides (an equality test, e.g. snow water /= 0 at exactly zero)
  near-switch            the test passes on the sizes 1e-4 .. 1e-8 alone, or the tangent agrees (first-order band)
                         with a steady window of the resolved sizes (>= 3 sizes over a decade, the difference
                         varying < 2 %; a central window only where the forward is smooth through the point): a
                         switch further out, crossed by the larger sizes
  switch                 the forward moves the word by at least 1e4 times its noise floor at some size <= 1e-1,
                         and no window of those sizes is steady: a switch inside every resolving size (counted)
  curvature              (counted) a failing word whose central difference, at the three smallest sizes that move it by
                         four rounding units, comes within 2 % of the tangent (and ends within 5 %) after being more
                         than five times further one decade above: a curvature nearer than binary64 resolves (rain of
                         1e-14 mm/s on a wet canopy); neither confirmed nor refuted
  path                   a word failing all of the above whose tangent, evaluated at x +- s v (s from 1e-15 to 1e-1,
                         twelve a decade) and integrated from x, gives the forward's resolved change over a ladder
                         size within 0.1 %, and whose tangent at the nearest point equals the tangent at x within
                         1e-6: the tangent is the forward's derivative along the whole path, continued to the point
                         (a curvature nearer than binary64 resolves by differences: convective rain on a column with
                         a trace of explicit rain, where the area fraction (c + l) / (10 c + l) turns at c ~ l / 10)
  switch (also)          a failing word on a kink or a singular point AT x (the tangent at x + 1e-9 v and at
                         x - 1e-9 v differ) where one side's tangent, integrated along its path, gives that side's
                         change within 0.5 % (the path crosses the canopy's own switches): the tangent away from the
                         point is the forward's; at the point no difference can
                         judge it (counted, never passed)
  rounding               (also: a nonzero T moving the word by under 4 rounding units at the three smallest sizes,
                         where the forward is exactly flat on a side) or no size <= 1e-1 moves the word (by the tangent or by the forward) by 1e4 times its noise
                         floor (8 eps max |y|): too small to judge (counted)
  FAIL                   a steady resolved window of the central difference that the tangent does not match, the
                         difference keeping that value at every smaller size where the forward still moves: the
                         forward is smooth there, down to the point, and contradicts the tangent; unless, at sizes 10^-8.5 .. 1e-11, two
                         consecutive sizes whose rounding is under 1 % show the central and both one-sided
                         differences within 2 % of the tangent (a curvature or switch nearer than the ladder reaches:
                         counted as near-switch)
A field with levels (soil, snow) is moved one level at a time, so a column on switches in two levels is judged on
each alone.
"""
from __future__ import annotations

import math

import numpy as np

from woof.ad import gates as GA

SIZES = tuple(GA.DEFAULT_SIZES)
SUB = 6                      # the near-switch ladder: SIZES[6:] = 1e-4 .. 1e-8 (9 sizes, 4 decades)
SIDE_STEP = 1e-9
RESOLVE = 1e4                # a word is judged when some size <= 1e-1 moves it by RESOLVE x its noise floor
TINY = tuple(10.0 ** (-k / 2.0) for k in range(17, 23))   # 10^-8.5 .. 1e-11: a failing word's last look
PATH = tuple(10.0 ** (-k / 12.0) for k in range(12, 12 * 15 + 1))   # 1e-1 .. 1e-15, twelve a decade
PATH_TOL = 1e-3
SWITCH_PATH_TOL = 5e-3     # for counting a singular point as a switch (never a pass): the path crosses switches


def path_check(y0, yH, H, tl_path, t, side, continuity=True, tol=PATH_TOL):
    """The tangent integrated along the path from x to x + H v (side +1) or x - H v (side -1) against the forward's
    change over it.  tl_path (n, P): the tangent at x + side * PATH[k] v (PATH descending); t (n,) at x.  True where
    (a) the integral (trapezoid in log s on PATH, from 0 with the tangent at x) matches yH - y0 within PATH_TOL,
    and (b) the tangent at the smallest PATH point equals the tangent at x within 1e-6 (it is that branch's
    derivative, continued to the point).  The forward's change must be resolved: at least 1e4 rounding units."""
    s = np.asarray(PATH, np.float64)[::-1]                              # ascending
    vals = tl_path[:, ::-1]
    keep = s <= H * (1 + 1e-12)
    sk, vk = s[keep], vals[:, keep]
    # trapezoid in log s on s * tangent (the tangent varies over decades, not over equal steps), plus the stretch
    # from x to the smallest point at the tangent at x
    g = vk * sk[None, :]
    integral = (t * sk[0] + np.sum(0.5 * (g[:, 1:] + g[:, :-1]) * np.diff(np.log(sk))[None, :], 1)) * side
    dy = yH - y0
    eps = np.finfo(np.float64).eps
    resolved = np.abs(dy) >= 1e4 * 8 * eps * np.maximum(np.abs(y0), np.abs(yH))
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = np.abs(integral - dy) <= tol * np.abs(dy)
        cont = np.abs(vals[:, 0] - t) <= 1e-6 * np.abs(t) + 1e-300
    return resolved & ok & (cont if continuity else True)


def curvature(y0, jp, jm, t, sizes):
    """Counted, never passed: at the three smallest sizes that move the word by at least four of its rounding units
    the central difference comes within 2 % of the tangent (ending within 5 %) after being more than five times
    further one decade above.  y0 (n,), jp / jm (n, S) at ``sizes`` (descending), t (n,)."""
    H = np.asarray(sizes, np.float64)
    n, S = jp.shape
    rows = np.arange(n)
    cen = (jp - jm) / (2 * H[None, :])
    moves = np.abs(cen) * H[None, :] >= 4.0 * 8.0 * np.finfo(np.float64).eps * np.abs(y0)[:, None]
    last = np.where(moves.any(1), S - 1 - np.argmax(moves[:, ::-1], 1), -1)
    k = np.clip(last, 4, S - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.abs(np.stack([cen[rows, k - 2], cen[rows, k - 1], cen[rows, k]], 1) - t[:, None]) / np.abs(t)[:, None]
        e_above = np.abs(cen[rows, k - 4] - t) / np.abs(t)
    mv3 = moves[rows, k - 2] & moves[rows, k - 1] & moves[rows, k]
    emin = np.min(e, 1)
    return ((last >= 4) & mv3 & (t != 0) & np.all(np.isfinite(e), 1) & (emin <= 0.02) & (e[:, 2] <= 0.05) &
            (e_above > 5.0 * emin))


def tiny_verdict(y0, jp, jm, t, sizes=TINY):
    """For words the ladder failed: the tangent against the forward at the smallest sizes, where a strong curvature
    or a switch near the point no longer reaches.  y0 (n,), jp / jm (n, S) at ``sizes`` (descending), t (n,).
    Passes (True) where at two consecutive sizes whose rounding is under 1 % of the tangent's change the central
    and both one-sided differences agree with the tangent within 2 % plus four times that rounding; for a zero
    tangent, where the forward is exactly unchanged on both sides at two consecutive sizes."""
    H = np.asarray(sizes, np.float64)
    eps = np.finfo(np.float64).eps
    mag = np.maximum(np.abs(y0)[:, None], np.maximum(np.abs(jp), np.abs(jm)))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 8 * eps * mag / (H[None, :] * np.abs(t)[:, None])
        tol = 0.02 + 4 * r
        cen = (jp - jm) / (2 * H[None, :]); dp = (jp - y0[:, None]) / H[None, :]; dm = (y0[:, None] - jm) / H[None, :]
        good = (r <= 0.01) & (np.abs(cen / t[:, None] - 1) <= tol) & (np.abs(dp / t[:, None] - 1) <= tol) &             (np.abs(dm / t[:, None] - 1) <= tol)
    good &= (t != 0)[:, None]
    flat = (t == 0)[:, None] & (jp == y0[:, None]) & (jm == y0[:, None])
    ok = good | flat
    return np.any(ok[:, :-1] & ok[:, 1:], 1)
PASS = ("taylor", "first-order", "held-side", "held-flat-side", "switch-at-point", "near-switch", "path")
COUNTED = ("switch", "curvature", "rounding")
FAIL = ("fail",)
CLASSES = PASS + COUNTED + FAIL


def _runs(mask, H):
    """(start, end) of the longest run of consecutive True slope entries, by decades spanned; (-1, -1) if none."""
    n, S = mask.shape
    best_s = np.full(n, -1); best_e = np.full(n, -1); best_span = np.full(n, -1.0)
    cur = np.full(n, -1)
    lg = np.log10(H)
    for i in range(S):
        g = mask[:, i]
        cur = np.where(g & (cur < 0), i, np.where(g, cur, -1))
        span = np.where(cur >= 0, np.abs(lg[np.maximum(cur, 0)] - lg[i + 1]), -1.0)
        better = (cur >= 0) & (span > best_span)
        best_s = np.where(better, cur, best_s); best_e = np.where(better, i + 1, best_e)
        best_span = np.where(better, span, best_span)
    return best_s, best_e, best_span


def taylor_outcomes(j0, jp, jm, d, floor, sizes=SIZES, binary64=False):
    """woof.ad.gates.taylor_test's outcome for each row (word): j0 (n,), jp / jm (n, S) at ``sizes``, d (n,) the
    derivative, floor (n,).  Same rule, vectorised; returns an array of outcome strings.  With ``binary64`` the
    first-order band is binary64's (1e-6, or four times the central difference's own rounding where larger) in place
    of the shared 2 %, which is a binary32 kernel's: stricter, never looser."""
    H = np.asarray(sizes, dtype=np.float64)
    n, S = jp.shape
    out = np.full(n, "fail", dtype=object)
    finite = np.all(np.isfinite(jp), 1) & np.all(np.isfinite(jm), 1) & np.isfinite(j0) & np.isfinite(d)
    zero = finite & (d == 0)
    todo = finite & ~zero
    rem = np.abs(jp - j0[:, None] - H[None, :] * d[:, None])
    cen = (jp - jm) / (2 * H[None, :])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = cen / d[:, None]
        r0, r1 = rem[:, :-1], rem[:, 1:]
        ok = (r0 > floor[:, None]) & (r1 > floor[:, None]) & (r0 > 0) & (r1 > 0)
        slope = np.where(ok, np.log(np.where(ok, r0, 1.0) / np.where(ok, r1, 1.0)) /
                         np.log(H[:-1] / H[1:])[None, :], np.nan)
    _, _, tspan = _runs(np.nan_to_num(slope, nan=-1.0) >= GA.TAYLOR_SLOPE, H)
    tay = todo & (tspan >= GA.TAYLOR_DECADES - 1e-9)
    out[tay] = "taylor"
    rest = todo & ~tay
    absc = np.abs(cen)

    def steady(i0, i1):
        v = absc[:, i0:i1 + 1]
        mn, mx = v.min(1), v.max(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (mn > 0) & (mx / np.where(mn > 0, mn, 1.0) - 1.0 < GA.FIRST_ORDER_STEADY)

    lo, hi = GA.WRONG_SLOPE_BAND
    ws, we, wspan = _runs((np.nan_to_num(slope, nan=-1.0) >= lo) & (np.nan_to_num(slope, nan=9.0) <= hi), H)
    wrong = np.zeros(n, bool)
    cand = rest & (wspan >= GA.TAYLOR_DECADES - 1e-9)
    for k in np.nonzero(cand)[0]:
        v = absc[k, ws[k]:we[k] + 1]
        wrong[k] = v.min() > 0 and v.max() / v.min() - 1.0 < GA.FIRST_ORDER_STEADY
    out[rest & wrong] = "fail-steady"     # gates: "the derivative is wrong by a steady fraction"
    rest &= ~wrong
    dec = lambda a, b: abs(math.log10(a) - math.log10(b))
    if binary64:
        with np.errstate(divide="ignore", invalid="ignore"):
            band = np.maximum(1e-6, 4.0 * floor[:, None] / (absc * H[None, :]))
    else:
        band = np.full((n, S), GA.FIRST_ORDER_BAND)
    fo = np.zeros(n, bool)
    for i0 in range(S):
        for i1 in range(i0 + GA.FIRST_ORDER_MIN_SIZES - 1, S):
            if dec(sizes[i0], sizes[i1]) < GA.FIRST_ORDER_DECADES - 1e-9:
                continue
            rr = ratio[:, i0:i1 + 1]
            fo |= np.all(np.isfinite(rr) & (np.abs(rr - 1.0) <= band[:, i0:i1 + 1]), 1) & steady(i0, i1)
    out[rest & fo] = "first-order"
    rest &= ~fo
    rough = np.ones(n, bool)
    for i0 in range(S):
        for i1 in range(i0 + GA.FIRST_ORDER_MIN_SIZES - 1, S):
            if dec(sizes[i0], sizes[i1]) < GA.FIRST_ORDER_DECADES - 1e-9:
                continue
            v = absc[:, i0:i1 + 1]
            mn, mx = v.min(1), v.max(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                rough &= ~((mn > 0) & (mx / np.where(mn > 0, mn, 1.0) - 1.0 <= GA.NOT_SMOOTH_VARIATION))
            break
    out[rest & rough] = "not-judgeable"
    return out


def _passes(o):
    return np.isin(o.astype(str), ["taylor", "first-order"])


def classify_words(y0, jp, jm, t, t_plus, t_minus, sizes=SIZES, scale=0.0):
    """The class (CLASSES) of every word.  y0 (n,), jp / jm (n, S) the forward at x +- h v, t the tangent at x, t_plus /
    t_minus the tangent at x +- SIDE_STEP v."""
    y0 = np.asarray(y0, np.float64); t = np.asarray(t, np.float64)
    H = np.asarray(sizes, np.float64)
    # the noise floor of a word: eight rounding units of its value, and never under 1e-3 of its field's typical size
    # (a word exactly 0, e.g. precipitation heat with no rain, still carries the rounding of the field it belongs to)
    fl = 8.0 * np.finfo(np.float64).eps * np.maximum(np.abs(y0), 1e-3 * float(scale))
    out = taylor_outcomes(y0, jp, jm, t, fl, sizes).astype(object)
    raw = out.copy()
    out[_passes(raw)] = raw[_passes(raw)]
    todo = ~_passes(raw)

    def side(rows, d, plus):
        # one side alone: mirror it, so the central difference is that side's one-sided difference
        js = jp[rows] if plus else jm[rows]
        dd = d if plus else -d
        return _passes(taylor_outcomes(y0[rows], js, 2 * y0[rows, None] - js, dd, fl[rows], sizes))

    # gates.taylor_test reads the + side's remainder: a word that passes there but not on the - side sits on a kink
    # at the point, and the tangent holds the + side: counted as held-side, not as a plain pass
    ok = np.nonzero(~todo)[0]
    if ok.size:
        minus = side(ok, t[ok], False)
        out[ok[~minus]] = "held-side"
    idx = np.nonzero(todo)[0]
    if idx.size:
        hs = side(idx, t[idx], True) | side(idx, t[idx], False)
        out[idx[hs]] = "held-side"
        idx = idx[~hs]
    if idx.size:
        # the tangent is 0, or its change at the three smallest sizes is under the word's rounding (4 units), and the
        # forward is exactly flat there on one side
        small = np.all(np.abs(t[idx])[:, None] * H[None, -3:] <= 0.5 * fl[idx][:, None], 1)
        flat_side = np.all(jp[idx][:, -3:] == y0[idx, None], 1) | np.all(jm[idx][:, -3:] == y0[idx, None], 1)
        flat = (t[idx] == 0) & flat_side
        out[idx[flat]] = "held-flat-side"
        # a nonzero tangent too small to move the word at the smallest sizes, where the forward is flat on a side:
        # rounding-limited near the point (counted as rounding, never passed)
        under = ~flat & small & flat_side
        out[idx[under]] = "rounding"
        idx = idx[~flat & ~under]
    if idx.size:
        tp, tm = np.asarray(t_plus, np.float64)[idx], np.asarray(t_minus, np.float64)[idx]
        sp = side(idx, tp, True) | side(idx, tm, False) | _passes(taylor_outcomes(y0[idx], jp[idx], jm[idx], tp, fl[idx], sizes)) \
            | _passes(taylor_outcomes(y0[idx], jp[idx], jm[idx], tm, fl[idx], sizes))
        out[idx[sp]] = "switch-at-point"
        idx = idx[~sp]
    if idx.size:
        sub = tuple(sizes[SUB:])
        jps, jms = jp[idx][:, SUB:], jm[idx][:, SUB:]
        ns = _passes(taylor_outcomes(y0[idx], jps, jms, t[idx], fl[idx], sub))
        for plus in (True, False):
            js = jps if plus else jms
            ns |= _passes(taylor_outcomes(y0[idx], js, 2 * y0[idx, None] - js, t[idx] if plus else -t[idx], fl[idx], sub))
        out[idx[ns]] = "near-switch"
        idx = idx[~ns]
    if idx.size:
        # what is left: judge each word at the sizes NEAREST the point that rounding still resolves (its change, by
        # the forward on that side or by the tangent, is at least RESOLVE x its noise floor): the window of the three
        # smallest resolved sizes (one decade) of
        #   the central difference, where the forward is smooth THROUGH the point (the one-sided differences agree),
        #   the + side's one-sided difference, and the - side's.
        # A window that is STEADY (varies < 2 %: gates' first-order window) and agrees with the tangent (at x, or at
        # x +- 1e-9 v) within the first-order band is a pass: the switch that spoils the full ladder lies further out.
        # FAIL: the steady nearest central window (smooth through the point) contradicts the tangent; or the steady
        # nearest window on EACH side, and the tangent matches neither (a kink whose held branch is neither side); or
        # gates' steady wrong fraction on a word smooth through the point.  Otherwise the forward is not steady at the
        # nearest resolved sizes (a switch or a strong curvature inside them): switch, counted; nothing resolved:
        # rounding, counted.
        yy = y0[idx]
        flr = np.maximum(fl[idx], 8.0 * np.finfo(np.float64).eps * np.maximum(np.abs(jp[idx]).max(1), np.abs(jm[idx]).max(1)))
        cen = (jp[idx] - jm[idx]) / (2 * H[None, :])
        dpl = (jp[idx] - yy[:, None]) / H[None, :]
        dmi = (yy[:, None] - jm[idx]) / H[None, :]
        tt = t[idx]
        tp, tm = np.asarray(t_plus, np.float64)[idx], np.asarray(t_minus, np.float64)[idx]
        top = H[None, :] <= 1e-1 + 1e-15
        n, S = cen.shape
        rows = np.arange(n)

        def res_of(ser):
            return (np.maximum(np.abs(ser), np.abs(tt)[:, None]) * H[None, :] >= RESOLVE * flr[:, None]) & top

        def nearest(ser, rsv):
            """(steady, the window's values, has a window): the three smallest consecutive resolved sizes."""
            last = np.where(rsv.any(1), S - 1 - np.argmax(rsv[:, ::-1], 1), -1)
            has = last >= 2
            j = np.clip(last, 2, S - 1)
            win = np.stack([ser[rows, j - 2], ser[rows, j - 1], ser[rows, j]], 1)
            allres = rsv[rows, j - 2] & rsv[rows, j - 1] & rsv[rows, j]
            v = np.abs(win)
            mn, mx = v.min(1), v.max(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                st = has & allres & (((mn > 0) & (mx / np.where(mn > 0, mn, 1.0) - 1.0 < GA.FIRST_ORDER_STEADY)) |
                                     (mx == 0))          # exactly flat: a steady zero
            return st, win, j

        def matches(win, refs, j):
            hw = np.stack([H[j - 2], H[j - 1], H[j]], 1)
            ok = np.zeros(n, bool)
            for d in refs:
                with np.errstate(divide="ignore", invalid="ignore"):
                    rr = win / d[:, None]
                ok |= np.all(np.isfinite(rr) & (np.abs(rr - 1.0) <= GA.FIRST_ORDER_BAND), 1)
                # an exactly flat window matches a tangent whose change there is under the word's rounding
                ok |= np.all(win == 0, 1) & np.all(np.abs(d)[:, None] * hw <= 0.5 * flr[:, None], 1)
            return ok

        rc, rp, rm = res_of(cen), res_of(dpl), res_of(dmi)
        st_c, w_c, jc = nearest(cen, rc)
        with np.errstate(divide="ignore", invalid="ignore"):
            thr = np.maximum(1e-6 * np.abs(cen), 4.0 * flr[:, None] / H[None, :])
        through = np.abs(dpl - dmi) <= thr
        st_c &= through[rows, jc - 2] & through[rows, jc - 1] & through[rows, jc]
        st_p, w_p, jp_ = nearest(dpl, rp)
        st_m, w_m, jm_ = nearest(dmi, rm)
        ok_c, ok_p, ok_m = matches(w_c, (tt, tp, tm), jc), matches(w_p, (tt, tp), jp_), matches(w_m, (tt, tm), jm_)

        def holds_below(ser, j):
            """The window speaks for the point only if the difference keeps its value (within 10 %, rounding
            allowing) at every smaller size where the forward still moves the word by 8 rounding units: a
            curvature or switch between the window and the point makes the window say nothing about the point."""
            moving = np.abs(ser) * H[None, :] >= 8.0 * flr[:, None]
            ref = ser[rows, j]
            below = np.arange(S)[None, :] > j[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                dev = np.abs(ser - ref[:, None]) / np.abs(ref)[:, None]
            return ~np.any(below & moving & ~(dev <= 0.1), 1)

        hc, hp, hm = holds_below(cen, jc), holds_below(dpl, jp_), holds_below(dmi, jm_)
        steady_wrong = (raw[idx].astype(str) == "fail-steady") & st_c & hc
        fail = (st_c & ~ok_c & hc) | (st_p & ~ok_p & hp & st_m & ~ok_m & hm) | steady_wrong
        passed = ((st_c & ok_c) | (st_p & ok_p) | (st_m & ok_m)) & ~fail
        out[idx[passed]] = "near-switch"
        anyres = np.any(rc | rp | rm, 1)
        curv = curvature(yy, jp[idx], jm[idx], tt, sizes)
        out[idx[~passed & fail & curv]] = "curvature"
        out[idx[~passed & fail & ~curv]] = "fail"
        out[idx[~passed & ~fail & anyres]] = "switch"
        out[idx[~passed & ~fail & ~anyres]] = "rounding"
    return out


def word_gates(run, twin, pre, snap, inputs, outputs, shapes, rng, *, classes=None, deep_copy, get, direction,
               ncol: int) -> dict:
    """Run the word gate of ``twin`` on the trajectory ``pre`` (a forward pool) with ``run`` (the bound forward)."""
    import cupy as cp
    from .pool import DerivPool

    base = run(deep_copy(pre))
    y0 = {o: cp.asnumpy(get(base, o).astype(cp.float64)).ravel() for o in outputs}
    tot = {k: 0 for k in CLASSES}
    details = []            # the first failing word of each failing pair, every size, both sides
    fo64 = [0, 0]           # first-order words that agree to binary64's band (1e-6) / only to the shared 2 %
    pairs, fails, by_col = [], [], {k: set() for k in ("switch", "held-side", "held-flat-side", "switch-at-point",
                                                       "near-switch")}
    for name in inputs:
        x = get(pre, name)
        full = rng.standard_normal(x.shape) * direction(x)
        # a field with levels is moved one level at a time: a word whose column sits on switches in two levels
        # has a held derivative that is no one-sided derivative of a direction moving both
        levels = [None] if (x.ndim < 2 or x.shape[0] == 1) else list(range(x.shape[0]))
        for lev in levels:
            if lev is None:
                v = full
            else:
                v = full * 0.0
                v[lev] = full[lev]
            label = name if lev is None else f"{name}[{lev}]"
            tiny = None
            path = None
            tls = {}
            for key, sv in (("t", None), ("p", SIDE_STEP), ("m", -SIDE_STEP)):
                f = snap
                if sv is not None:
                    f = deep_copy(snap)
                    get(f, name)[...] += sv * v
                dd = DerivPool(shapes)
                dd(name)[...] = v
                twin.tl(f, dd)
                tls[key] = {o: cp.asnumpy(dd(o).astype(cp.float64)).ravel() for o in outputs}
            P, M = [], []
            for h in SIZES:
                xp, xm = deep_copy(pre), deep_copy(pre)
                get(xp, name)[...] += h * v
                get(xm, name)[...] -= h * v
                run(xp)
                run(xm)
                P.append({o: cp.asnumpy(get(xp, o).astype(cp.float64)).ravel() for o in outputs})
                M.append({o: cp.asnumpy(get(xm, o).astype(cp.float64)).ravel() for o in outputs})
            for o in outputs:
                t = tls["t"][o]
                jp = np.stack([P[i][o] for i in range(len(SIZES))], 1)
                jm = np.stack([M[i][o] for i in range(len(SIZES))], 1)
                live = (t != 0) | np.any(jp != y0[o][:, None], 1) | np.any(jm != y0[o][:, None], 1)
                idx = np.nonzero(live)[0]
                if not idx.size:
                    continue
                nz = y0[o][y0[o] != 0]
                scale = float(np.sqrt(np.mean(nz * nz))) if nz.size else 0.0
                cl = classify_words(y0[o][idx], jp[idx], jm[idx], t[idx], tls["p"][o][idx], tls["m"][o][idx],
                                    scale=scale).astype(object)
                bad = np.nonzero(cl == "fail")[0]
                if bad.size:
                    if tiny is None:
                        tiny = ([], [])
                        for h in TINY:
                            xp, xm = deep_copy(pre), deep_copy(pre)
                            get(xp, name)[...] += h * v
                            get(xm, name)[...] -= h * v
                            run(xp)
                            run(xm)
                            tiny[0].append({q: cp.asnumpy(get(xp, q).astype(cp.float64)).ravel() for q in outputs})
                            tiny[1].append({q: cp.asnumpy(get(xm, q).astype(cp.float64)).ravel() for q in outputs})
                    w = idx[bad]
                    tp_ = np.stack([tiny[0][i][o][w] for i in range(len(TINY))], 1)
                    tm_ = np.stack([tiny[1][i][o][w] for i in range(len(TINY))], 1)
                    rescued = tiny_verdict(y0[o][w], tp_, tm_, t[w])
                    cl[bad[rescued]] = "near-switch"
                    left = ~rescued
                    if left.any():
                        both = curvature(y0[o][w][left], np.concatenate([jp[w][left], tp_[left]], 1),
                                         np.concatenate([jm[w][left], tm_[left]], 1), t[w][left], SIZES + TINY)
                        cl[bad[left][both]] = "curvature"
                        left[np.nonzero(left)[0][both]] = False
                    if left.any():
                        # the tangent along the path: integrated, it must give the forward's change; continued to
                        # the point, it must be the tangent at x
                        if path is None:
                            path = {}
                            for sg in (1.0, -1.0):
                                vals = []
                                for sv in PATH:
                                    f = deep_copy(snap)
                                    get(f, name)[...] += sg * sv * v
                                    dd = DerivPool(shapes)
                                    dd(name)[...] = v
                                    twin.tl(f, dd)
                                    vals.append({q: cp.asnumpy(dd(q).astype(cp.float64)).ravel() for q in outputs})
                                path[sg] = vals
                        wl = w[left]
                        good = np.zeros(wl.size, bool)
                        for sg, js in ((1.0, jp), (-1.0, jm)):
                            tlp = np.stack([path[sg][k][o][wl] for k in range(len(PATH))], 1)
                            for i, Hs in enumerate(SIZES):
                                good |= path_check(y0[o][wl], js[wl, i], Hs, tlp, t[wl], sg)
                        idl = np.nonzero(left)[0]
                        cl[bad[idl[good]]] = "path"
                        # a kink AT x (the tangent at x + 1e-9 v and at x - 1e-9 v differ): the tangent at x is one
                        # side's branch; if the other side's tangent is confirmed along its path while the held
                        # side's change is too small to resolve, the word sits on a switch: counted, not passed
                        rest = ~good
                        if rest.any():
                            wr = wl[rest]
                            tpl, tmi = tls["p"][o][wr], tls["m"][o][wr]
                            kink = np.abs(tpl - tmi) > 1e-6 * np.maximum(np.abs(tpl), np.abs(tmi))
                            other = np.zeros(wr.size, bool)
                            for sg, js in ((1.0, jp), (-1.0, jm)):
                                tlp = np.stack([path[sg][k][o][wr] for k in range(len(PATH))], 1)
                                # the side's own tangent along its path, from its nearest point (a singular point,
                                # e.g. a power of rain at exactly zero, has no limit to continue to)
                                for i, Hs in enumerate(SIZES):
                                    other |= path_check(y0[o][wr], js[wr, i], Hs, tlp, tlp[:, -1], sg, continuity=False,
                                                        tol=SWITCH_PATH_TOL)
                            cl[bad[idl[np.nonzero(rest)[0][kink & other]]]] = "switch"
                fo = np.nonzero(cl == "first-order")[0]
                if fo.size:
                    w = idx[fo]
                    s64 = _passes(taylor_outcomes(y0[o][w], jp[w], jm[w], t[w],
                                                  8.0 * np.finfo(np.float64).eps * np.abs(y0[o][w]), binary64=True))
                    fo64[0] += int(s64.sum())
                    fo64[1] += int((~s64).sum())
                u, n = np.unique(cl, return_counts=True)
                row = {"input": label, "output": o, **{k: int(c) for k, c in zip(u.tolist(), n.tolist())}}
                pairs.append(row)
                for k, c in zip(u.tolist(), n.tolist()):
                    tot[k] += int(c)
                for k in by_col:
                    by_col[k].update((idx[cl == k] % ncol).tolist())
                bad = np.nonzero(cl == "fail")[0]
                if bad.size:
                    w = idx[bad[0]]
                    details.append({"input": label, "output": o, "word": int(w), "column": int(w % ncol),
                                    "y0": float(y0[o][w]), "tangent": float(t[w]),
                                    "tangent_plus": float(tls["p"][o][w]), "tangent_minus": float(tls["m"][o][w]),
                                    "sizes": list(SIZES), "plus": jp[w].tolist(), "minus": jm[w].tolist()})
                    fails.append(f"{label} -> {o}: {bad.size} words fail G3 (first: column {int(w % ncol)}, tangent "
                                 f"{float(t[w]):.6g}, central differences "
                                 f"{[float('%.6g' % ((jp[w, i] - jm[w, i]) / (2 * SIZES[i]))) for i in range(0, len(SIZES), 3)]})")
    out = {"word_gate": {"sizes": list(SIZES), "classes": tot, "first_order_to_1e-6": fo64[0],
                         "first_order_to_2pct_only": fo64[1], "pairs": pairs, "fail_detail": details,
                         "columns": {k: len(v) for k, v in by_col.items()}},
           "word_gate_failures": fails}
    if classes is not None:
        cl = np.asarray(classes)
        out["word_gate"]["columns_by_class"] = {
            k: {str(a): int(b) for a, b in zip(*np.unique(cl[sorted(v)], return_counts=True))} if v else {}
            for k, v in by_col.items()}
    return out
