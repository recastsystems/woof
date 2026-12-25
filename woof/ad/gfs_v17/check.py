# SPDX-License-Identifier: Apache-2.0
"""Gates of the gfs_v17 twins on real columns, binary64.

(a) tangent-linear against centred finite differences of the REAL bound forward slot, one direction per input, every
output read: ratio <FD, TL> / <TL, TL>, at a ladder of sizes; columns where the two differ beyond rounding are the
columns on a switch (the linearisation holds the trajectory's branch) and are counted, by column class, and the ratio
is also given without them.  (b) the dot test <TL v, w> against <v, AD w> over the whole derivative pool.
"""
from __future__ import annotations

import time

import numpy as np

from woof.core import gfs_v17_bind as B

from .pool import DerivPool, HostDraws, dot, pool_shapes, record_slot

EPS = np.finfo(np.float64).eps


def _dot_forms(apply_tl, apply_ad, v0: DerivPool, w0: DerivPool) -> dict:
    """The dot test in two forms. Random weights: <TL v, w> against <v, AD w>, with the relative difference and the
    same difference over the sum of the absolute terms (cancellation, not error, inflates the first: the adjoint
    guide's five-tests page). Sum of squares (w = TL v over the whole pool): <TL v, TL v> against <v, AD TL v>, whose
    left side has no cancellation.  BOTH are judged against 1e-12: ``rel`` (the squares pair) and ``rel_pair`` (the
    independent pair over the larger of its two sums of |terms|, sum |(TL v)_i w_i| and sum |v_j (AD w)_j|).

    THE BREAKAGE THE SECOND PAIR PREVENTS: the squares pair reads <v, AD M v> - <Mv, Mv> = <v, E M v> for an adjoint
    AD = M* + E, which is zero for EVERY v whenever E M is skew (an identity tangent with an adjoint off by any skew
    matrix reads 0 there).  The independent pair reads <v, E w> for an independent w, which no nonzero E keeps at
    zero; its normalisation by the summed |terms| of both sides keeps a pair with cancellation from reading its
    rounding as a fault (the rounding of each side is bounded by its own sum of |terms|)."""
    import cupy as cp
    tv = apply_tl(v0.copy())
    aw = apply_ad(w0.copy())
    bad = {k: int(cp.sum(~cp.isfinite(x))) for k, x in list(tv.items()) + [("ad:" + k, x) for k, x in aw.items()]
           if not bool(cp.all(cp.isfinite(x)))}
    lhs, rhs = dot(tv, w0), dot(v0, aw)
    absum = sum(float(cp.sum(cp.abs(tv[k] * w0[k]))) for k in set(tv) & set(w0))
    absum_ad = sum(float(cp.sum(cp.abs(v0[k] * aw[k]))) for k in set(v0) & set(aw))
    out = {"lhs": lhs, "rhs": rhs, "rel_random": abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300),
           "rel_random_of_abs_terms": abs(lhs - rhs) / max(absum, 1e-300),
           "rel_pair": abs(lhs - rhs) / max(absum, absum_ad, 1e-300)}
    ww = tv.copy()
    atv = apply_ad(ww)
    l2, r2 = dot(tv, tv), dot(v0, atv)
    out.update({"sumsq_lhs": l2, "sumsq_rhs": r2, "rel": abs(l2 - r2) / max(abs(l2), abs(r2), 1e-300)})
    if bad:
        out["nonfinite_words"] = bad
    return out


def deep_copy(pool: dict) -> dict:
    import cupy as cp
    return {k: (v.copy() if isinstance(v, cp.ndarray) else v) for k, v in pool.items()}


_SENTINEL_ABS = 1.0e20


def _scale(x):
    """The size of a direction in ``x``: its root-mean-square over valid (non-sentinel, |x| < 1e20) words, per
    tracer (first axis) for a tracer array, whose species differ by many orders of magnitude (mixing ratios against
    number concentrations); 1 where it is zero or all-sentinel."""
    import cupy as cp
    x = cp.asarray(x, dtype=cp.float64)
    valid = cp.isfinite(x) & (cp.abs(x) < _SENTINEL_ABS)
    xv = cp.where(valid, x, 0.0)
    if x.ndim == 3:
        cnt = cp.maximum(cp.sum(valid, axis=(1, 2)), 1)
        r = cp.sqrt(cp.sum(xv * xv, axis=(1, 2)) / cnt)
        r = cp.where((r > 0) & cp.isfinite(r), r, 1.0)
        return r[:, None, None]
    cnt = int(cp.sum(valid))
    r = float(cp.sqrt(cp.sum(xv * xv) / max(cnt, 1)))
    return r if r > 0 and np.isfinite(r) else 1.0


def _dir(x):
    """The size of a direction at each word of ``x``: |x| plus 1e-3 of its scale on valid words, 0 on GFS HUGE
    sentinel words (|x| >= 1e20) so uninitialized inactive-surface filler values never inject 1e35 into live columns."""
    import cupy as cp
    x = cp.asarray(x, dtype=cp.float64)
    valid = cp.isfinite(x) & (cp.abs(x) < _SENTINEL_ABS)
    return cp.where(valid, cp.abs(x) + 1e-3 * _scale(x), 0.0)


def _cols(a):
    """(lev..., col) -> (n, col): every array of the pool has the column last."""
    return a.reshape(-1, a.shape[-1]) if a.ndim > 1 else a.reshape(1, -1)


def _live(*ys):
    """Words that are finite and no GFS HUGE filler (|y| < 1e20) in every one of ``ys``.  A filler word of an OUTPUT
    (a surface field over a surface type the column does not have) never moves and carries no rounding: counted in
    the magnitude that sizes the difference's rounding, one 1e36 word made every pair of that output unresolved."""
    import cupy as cp
    ok = None
    for y in ys:
        m = cp.isfinite(y) & (cp.abs(y) < _SENTINEL_ABS)
        ok = m if ok is None else ok & m
    return ok


#: Words (or neighbouring levels) closer than this share of the field's scale are tied at every probe size.
_NEAR_TIE = 1e-10


def _ties(x):
    """Columns where the perturbed input sits on a point no difference along one direction can judge: a word exactly
    0 or exactly 1 (a field on its bound: no snow, a sea-ice fraction at full cover, a roughness on its clamp) or two
    neighbouring levels exactly equal (a limiter's 0/0, a tie of a max).  There the branch at the point can be an
    isolated one (full ice cover takes the ice values alone; any other fraction blends them with the water's), so
    the forward can be linear along the direction through the point while the held branch has another slope.  Read
    from the input alone.

    A word closer to zero, or two neighbouring levels closer to each other, than the smallest probe moves them
    (_NEAR_TIE of the field's scale: the direction is |x| + 1e-3 of the scale and the smallest size 1e-7) are tied
    at every size: the probe then sets the sign of the word or of the level difference by itself, and a limiter that
    reads their ratio (a TVD flux limiter behind |difference| > 1e-22) answers with a response that is linear along
    the direction and not linear in it.  The held tangent is the branch at the point; no difference can judge it."""
    import cupy as cp
    xf = cp.asarray(x, dtype=cp.float64)
    near = _NEAR_TIE * _scale(xf)
    live = cp.isfinite(xf) & (cp.abs(xf) < _SENTINEL_ABS)
    z = cp.any(_cols(((cp.abs(xf) <= near) & live) | (xf == 1)), axis=0)
    # neighbours along every axis but the column's: the levels are the first axis of a (level, column) field and of
    # a (level, tracer, column) array, the second of a (tracer, level, column) one
    for ax in range(xf.ndim - 1):
        if xf.shape[ax] > 1:
            up, lo = cp.arange(1, xf.shape[ax]), cp.arange(xf.shape[ax] - 1)
            lv = cp.take(live, up, axis=ax) & cp.take(live, lo, axis=ax)
            nr = near
            if hasattr(near, "shape") and getattr(near, "ndim", 0) == xf.ndim and near.shape[ax] > 1:
                nr = cp.maximum(cp.take(near, up, axis=ax), cp.take(near, lo, axis=ax))    # a scale per tracer
            z = z | cp.any(_cols((cp.abs(cp.diff(xf, axis=ax)) <= nr) & lv), axis=0)
    return z


#: A wrong word fails its pair when the tangent is off by more than the house first-order band there
#: (woof.ad.gates.FIRST_ORDER_BAND) and the wrong words carry at least WRONG_WORD_SHARE of the pair's amplitude (the
#: larger of the tangent's and the difference's norm), or when the wrong words together move the pair's ratio by
#: more than the bar.  Below that share the words cannot move anything at the 1e-6 bar (a tangent of 1e-17 beside a
#: heating rate the forward keeps in fewer bits): counted and listed, not failed.
WRONG_WORD_BAND = 0.02
WRONG_WORD_SHARE = 1e-6


def _wrong_words(t, fd, tol, fd2, tol2, smooth, sides=None):
    """Words where the tangent is WRONG, not on a switch: the centred difference and the tangent differ beyond the
    bar and the difference's rounding at two consecutive sizes (``fd``, ``fd2`` at h and h / 10 with their
    allowances), the forward is smooth across both sizes (``smooth``: its second difference scales as h^2, read from
    the forward alone, never from the tangent) and the difference has CONVERGED: its two values agree with each
    other within a quarter of their gap to the tangent.  Truncation falls a hundredfold a decade and a forward with
    structure inside the step keeps moving, so neither converges away from a right tangent; a wrong tangent leaves
    the same gap at both sizes.  The caller clears a word again when other sizes that resolve the gap agree with the
    tangent: one smaller size (a forward with structure inside the two larger steps that is odd about the point,
    which the second difference cannot see), or two consecutive larger sizes (a forward part of whose response is
    lost to its own rounding at the small sizes, so they read another slope; one larger size alone can meet a wrong
    tangent by truncation).  Such a word is never a switch point: dropping it from the ratio, as every differing
    point was, hid a tangent that is wrong on part of the columns."""
    import cupy as cp
    e1, e2 = cp.abs(fd - t), cp.abs(fd2 - t)
    w = (e1 > tol) & (e2 > tol2) & smooth & (cp.abs(fd - fd2) <= 0.25 * e2)
    if sides is not None:
        # the forward has a derivative there: its forward and backward slopes agree with each other within half
        # their gap to the tangent, at both sizes.  At a kink the tangent is one side's slope and the two sides are
        # twice that gap apart; ``smooth`` alone misses a kink whose one-sided part is under the forward's measured
        # rounding (a cloud that appears on one side of a floor value, in a heating rate a million times larger)
        dp, dm, h, dp2, dm2, h2 = sides
        w = w & (cp.abs(dp - dm) <= 0.5 * h * e1) & (cp.abs(dp2 - dm2) <= 0.5 * h2 * e2)
    return w



#: The sizes of the higher-precision centred differences a twin's ``forward_difference_hp`` is asked for.
HP_SIZES = (1e-6, 1e-8)


def resolved_in_higher_precision(t, wrong, fd_coarse, fd_fine, bar: float = 1e-6):
    """Among the words flagged ``wrong`` (_wrong_words: the binary64 centred difference is smooth, converged and
    differs from the tangent), those where the forward's OWN SOURCE evaluated in higher precision has the tangent's
    derivative: its centred difference at the smaller size (``fd_fine``) equals the tangent within ``bar`` of the
    larger, and its two sizes agree with each other within the same band (it is converged there too).

    WHY.  A forward that forms a tendency as (new state - old state) / dt keeps ulp(state) / dt of every such word,
    whatever the word's own size, and may add a smooth term on top (the non-orographic drag's dissipation heating).
    A probe that moves the new state by under one such step then reads the smooth term alone, steady at every size:
    no difference of the binary64 forward can tell a right tangent from a wrong one at that word, and the step
    detector in slot_gates sees a step only where a word is still at one size.  The same source in binary128 has a
    step 2^60 times smaller and resolves the word.  THE BREAKAGE THIS PREVENTS: the drag failing the door on real
    columns at words where its tangent is the forward's derivative to 1e-7 or better.  What it does not excuse: a
    word is cleared only by agreement, at the bar, with an independent evaluation of the forward; a tangent missing
    a term disagrees with it and stays wrong, and a twin with no such evaluation, or one that cannot be built on
    the machine, clears nothing."""
    xp = _xp(t)
    right = xp.abs(fd_fine - t) <= bar * xp.maximum(xp.abs(fd_fine), xp.abs(t))
    converged = xp.abs(fd_coarse - fd_fine) <= bar * xp.maximum(xp.abs(fd_coarse), xp.abs(fd_fine))
    return wrong & right & converged


def pair_in_higher_precision(t, fd_coarse, fd_fine, forward, backward, bar: float = 1e-6):
    """A whole pair against the forward's OWN SOURCE evaluated in higher precision, word by word
    (woof.ad.gfs_v17.hp_judge.judge_pair): the centred differences at the judge's two sizes (1e-8 and 1e-10) and the
    two one-sided slopes at the smaller.  Returns (the judge's counts with ``pass``, the columns that hold a counted word).

    WHY.  Two pairs of a slot can be beyond a binary64 difference although the tangent is right.  (a) An output
    that is a 270 K word answering by parts in 1e12 at a state that sits exactly on a bound (the ice-layer
    temperature along a snow depth of exactly zero): the kink shows as a second difference of the size of the
    word's rounding, so the switch rules can neither explain the word nor judge the tangent, and the pair is
    "below FD rounding and not pointwise within it".  (b) An output whose only resolved size still carries the
    centred difference's own truncation above the bar (a wind after convection: u + dt du beside a 30 m/s word),
    so a right tangent reads 1.4e-6.  In higher precision a difference has no rounding to speak of: every word
    agrees with the tangent, or the two sizes disagree (a switch inside the step, counted), or the two one-sided
    slopes differ and the tangent is one of them (a held side at the state, counted), or it is neither (a corner),
    or the forward is smooth and the tangent is not its derivative (wrong).  NO corner is excused here, on a tie
    or off it: at a kink with two clean slopes the branch the state is on has one of them, and a tangent 1.5 times
    the held side's on columns of exactly zero snow must fail (it passed while a tie excused it).
    THE BREAKAGE THIS PREVENTS: the door failing such a pair on real columns.  What it does not excuse: the pair
    passes only when its wrong words and corners stay under the gate's own band, share and ratio bar
    (WRONG_WORD_BAND, WRONG_WORD_SHARE, the bar); a tangent missing a term or off by a factor fails here as it
    does in binary64 where binary64 can see it, and a twin with no such evaluation (or none of the one-sided
    slopes), or one that cannot be built on the machine, changes nothing."""
    from .hp_judge import judge_pair
    host = lambda a: a.get() if hasattr(a, "get") else np.asarray(a)      # noqa: E731
    return judge_pair(host(t), host(fd_fine), host(fd_coarse), host(forward), host(backward), None, bar=bar,
                      columns=True)


def judged_moving_words(counts: dict) -> int:
    """Of the words of a pair that move (the tangent or the higher-precision difference is not zero), how many the
    higher-precision judgement PLACED against the tangent: all but the words on a switch inside the step and the
    words counted on a zero or a tie, where no difference at these sizes is the slope of the state's branch.

    WHY.  hp_judge.judge_pair passes a pair that has no wrong word and no corner; a pair in which every moving word
    reads as a switch has neither, whatever its tangent is.  THE BREAKAGE THIS PREVENTS: such a pair leaving the
    "below FD rounding" list with a tangent of zero, or twice the right one, and not one word compared.  A pair
    with no judged word stays where the binary64 rules left it."""
    return int(counts.get("words_moving", 0)) - int(counts.get("switch_inside_the_larger_step", 0)) \
        - int(counts.get("corner_on_a_zero_or_tie", 0)) - int(counts.get("smooth_along_the_direction_on_a_tie", 0))


def every_pair_in_higher_precision(t, fd_coarse, fd_fine, sides, tie_columns, floor: float, bar: float = 1e-6):
    """One pair of a twin that offers the forward's OWN SOURCE in higher precision, judged word by word whether or
    not the binary64 differences passed it (hp_judge.judge_pair with the output's rounding floor and the input's
    columns on a zero or a tie; the one-sided slopes ``sides`` are asked for only when a word differs: ``sides`` is
    a callable returning (forward, backward), or None where the twin has none).  Returns the judge's counts, or None
    where a word differs and the twin gives no one-sided slopes (then nothing is judged and nothing is failed).

    WHY.  The binary64 rules set aside, as switch columns, columns in which the tangent and the differences
    disagree, and call a size resolved when the noise of what is left is small.  On a pair whose differences are
    noise- or truncation-limited that choice depends on the tangent being judged: with the SAMF tangent of the wind
    along the temperature made 3 parts in 1e6 too large on real columns, five more columns were set aside, the size
    1e-4 read as resolved at 2.7e-07 and the pair PASSED, while the right tangent of the same pair was unresolved
    and was sent to the higher precision, which reads it right to 1.3e-13.  The higher precision was never asked
    about the wrong one, because binary64 had said pass.  THE BREAKAGE THIS PREVENTS: a tangent wrong by a few parts
    in 1e6 passing the door on such a pair.  Tightening only: a pair can fail here and can never pass here; the
    bar, the band and the share are the gate's own (hp_judge), and a twin with no such evaluation is judged exactly
    as before."""
    from .hp_judge import judge_pair
    host = lambda a: a.get() if hasattr(a, "get") else np.asarray(a)      # noqa: E731
    tl = host(t)
    j = judge_pair(tl, host(fd_fine), host(fd_coarse), floor=floor, bar=bar)
    if j["differs"]:
        got = sides() if sides is not None else None
        if got is None:
            return None
        j = judge_pair(tl, host(fd_fine), host(fd_coarse), host(got[0]), host(got[1]),
                       None if tie_columns is None else host(tie_columns), floor=floor, bar=bar)
    return j


def _measured_rounding(sizes, per_size):
    """The forward's own rounding, per word, MEASURED over the three smallest sizes (the tangent is never read, so a
    wrong tangent cannot raise it), as two numbers:

    * ``central``: the largest departure of y(x + h v) - y(x - h v) from 2 h D, D the median of the three centred
      differences.  It is the allowance of the centred difference (with 64 eps |y|): where the forward cancels (a
      bulk Richardson number of 1e-5 from potential temperatures of 300 K carries ~1e5 ulps of its own value) its
      rounding is many times eps |y|, and 64 eps |y| alone calls rounding a switch.  A jump at x of under 2^20 eps |y|
      reads as rounding here.
    * ``one_sided``: on each side the differences y(x +- h v) - y(x) are fitted by a + b h (a jump at x is the
      intercept a, a kink or a smooth slope is b) and what the fit leaves is rounding.  It is the rounding the
      switch test (_explained) allows, so a jump at x does not hide its own switch.

    Both are capped at 2^20 eps |y| a word: a larger departure is never called rounding."""
    import cupy as cp
    if len(sizes) < 3:
        return 0.0, 0.0
    hs = sizes[-3:]
    ymax = None
    for h in hs:
        ymax = per_size[h][4] if ymax is None else cp.maximum(ymax, per_size[h][4])
    cap = 2.0 ** 20 * EPS * ymax
    ref = cp.median(cp.stack([per_size[h][0] for h in hs]), axis=0)
    cen = None
    for h in hs:
        r = cp.abs(2 * h * per_size[h][0] - 2 * h * ref)
        cen = r if cen is None else cp.maximum(cen, r)
    hbar = sum(hs) / 3.0
    shh = sum((h - hbar) ** 2 for h in hs)
    one = None
    for j in (2, 3):
        ds = [per_size[h][j] for h in hs]
        dbar = (ds[0] + ds[1] + ds[2]) / 3.0
        b = sum((h - hbar) * (d - dbar) for h, d in zip(hs, ds)) / shh
        for h, d in zip(hs, ds):
            r = cp.abs(d - dbar - b * (h - hbar))
            one = r if one is None else cp.maximum(one, r)
    cen = cp.minimum(cp.where(cp.isfinite(cen), cen, 0.0), cap)
    one = cp.minimum(cp.where(cp.isfinite(one), one, 0.0), cap)
    return cen, one


def _on_switch(h, dp, dm, h2, dp2, dm2, rd):
    """Where the forward is not smooth at x along the direction: the second difference dp - dm (one-sided differences
    y(x + h v) - y(x) and y(x) - y(x - h v)) does not scale as h^2 from ``h`` to ``h2`` (a kink makes it scale as h, a
    jump keeps it).  It sums four differences, two with weight 1 and two with weight q = (h2/h)^2, so rounding ``rd`` a
    difference moves it by at most (2 + 2 q) rd; a switch is a second difference beyond twice that."""
    import cupy as cp
    q = (h2 / h) ** 2
    return cp.abs((dp2 - dm2) - q * (dp - dm)) > 4 * rd


def _explained(t, h, dp, dm, h2, dp2, dm2, h3, nxt, rd, at_zero=None):
    """Points where TL and FD differ that sit on a switch of the forward, as a boolean array.

    ``dp``/``dm`` are the one-sided differences y(x + h v) - y(x) and y(x) - y(x - h v) at size ``h`` (``dp2``,
    ``dm2`` at the next smaller size ``h2``; ``nxt`` the stored differences at the size after, or None), ``rd`` the
    rounding of one such difference a word (8 eps |y|, or the forward's measured rounding where larger: a kink of a
    few parts in 1e3 of a 270 K temperature's slope shows only some tens of ulps in the second difference).  A point is on a switch when its second difference dp - dm does not
    scale as h^2 from h to h2, as it does where the forward is smooth: a kink makes it scale as h, a jump keeps it.
    It is EXPLAINED when, besides, the tangent equals the slope of one side, s = (d(h) - d(h2)) / (h - h2) (a jump
    on that side drops out), within 1e-6, that slope's rounding and its own change to the next size: the
    derivative of the branch on that side, which is the held branch the generator's rule takes.  A tangent missing
    a term matches neither side where the forward is smooth, and at a switch only by being one branch's derivative.

    ``at_zero`` (per column) marks columns where the perturbed input is exactly 0.  There the forward may JUMP on one
    side (a threshold at zero: sea-ice snow, a warm layer's heat content), so the branch the forward and the tangent
    take at x is the isolated value 0 that no finite difference sees; such a point is on a switch and explained
    when one side shows the jump (its intercept, d(h2) - h2 s, beyond rounding).  No finite difference can check a
    tangent at such a point; it is counted as a switch point, never as agreement."""
    import cupy as cp
    on_switch = _on_switch(h, dp, dm, h2, dp2, dm2, rd)
    sp = (dp - dp2) / (h - h2)
    sm = (dm - dm2) / (h - h2)
    rs = 4 * rd / (h - h2)
    match = cp.zeros(t.shape, dtype=bool)
    for s, d2, j in ((sp, dp2, 2), (sm, dm2, 3)):
        conv = 0.0
        if nxt is not None:
            s2 = (d2 - nxt[j]) / (h2 - h3)
            # the slope's own change to the next size bounds its O(h) truncation; never more than 1e-2 of it
            conv = cp.minimum(cp.abs(s - s2) + 4 * rd / (h2 - h3), 1e-2 * cp.maximum(cp.abs(s), cp.abs(t)))
        match |= cp.abs(t - s) <= 1e-6 * cp.maximum(cp.abs(s), cp.abs(t)) + rs + conv
    if at_zero is None:
        return on_switch & match
    jump = (cp.abs(dp2 - h2 * sp) > 4 * rd) | (cp.abs(dm2 - h2 * sm) > 4 * rd)
    return on_switch & (match | (at_zero & jump))


def _xp(a):
    """The array module of ``a`` (NumPy for host arrays, so the held-pair rule is testable without a card)."""
    if isinstance(a, np.ndarray):
        return np
    import cupy
    return cupy


def _departs(h, dp, dm, h2, dp2, dm2, rd):
    """Words the forward itself shows on a switch between the sizes ``h`` and ``h2``: the second difference departs
    from its h^2 scaling beyond its rounding (_on_switch) AND by more than a tenth of itself.  A kink's second
    difference scales as h and a jump's not at all, so either departs by nine tenths; a smooth forward departs by its
    own h^4 term, a hundredth of it or less, which _on_switch alone calls a switch wherever the rounding is small."""
    xp = _xp(dp)
    q = (h2 / h) ** 2
    d2, d1 = xp.abs(dp2 - dm2), q * xp.abs(dp - dm)
    dep = xp.abs((dp2 - dm2) - q * (dp - dm))
    return (dep > 4 * rd) & (dep > 0.1 * xp.maximum(d1, d2))


def _own_rounding(sizes, per_size):
    """The rounding of a forward that cancels inside, a word, read from the second difference at the three smallest sizes.

    y = (Y + f) - Y rounds like Y, many times eps |y|, so its second difference departs from h^2 by the same amount at
    every small size.  A kink's departure falls with the size instead: at the smallest pair of sizes it is a tenth of the
    pair above, or less.  The rounding taken here is the departure of the upper pair, but no more than three times that of
    the smallest pair, so a kink is given at most a third of what it shows one size up and every pair above still sees it.

    THE BREAKAGE THIS PREVENTS: with 8 eps |y| alone (contradiction) every word of such an output was called a switch and
    left out, nothing was read over all words, and a tangent 1e-5 too large passed for 11 of 12 directions."""
    if len(sizes) < 3:
        return 0.0
    xp = _xp(per_size[sizes[-1]][2])
    dep = []
    for h, h2 in ((sizes[-3], sizes[-2]), (sizes[-2], sizes[-1])):
        dp, dm, dp2, dm2 = per_size[h][2], per_size[h][3], per_size[h2][2], per_size[h2][3]
        dep.append(xp.abs((dp2 - dm2) - (h2 / h) ** 2 * (dp - dm)))
    return xp.minimum(dep[0], 3.0 * dep[1])


def contradiction(t, sizes, per_size, rnd, out_cols=None, quantum=None, bar: float = 1e-6):
    """Whether the forward's differences, read over words chosen WITHOUT the tangent, say that the tangent is off by
    more than ``bar`` of the pair's ratio <difference, TL> / <TL, TL>.  Returns None, or the finding.

    ``per_size[h]`` is slot_gates' record of the size (centred difference, |y|, the two one-sided differences, |y|
    with the state's, live words), ``rnd`` the forward's measured rounding of a centred difference, ``out_cols`` the columns on a
    zero or a tie of the input, ``quantum`` the forward's own step a word (0 where it shows none).  The words left
    out are those columns, filler words, words that move in steps, and words the forward shows on a switch at any size
    (_departs).  Every other word is kept at every size, whether or not it agrees with the tangent.

    A finding is an estimate (a centred difference, or the Richardson value of two sizes) that is resolved, stands
    off 1 by more than the bar, and is CONFIRMED by the Richardson value at the next smaller size: the same gap within
    a quarter, its rounding under half of it.  Truncation falls a hundredfold a decade, a Richardson value's ten
    thousandfold, and a switch crossed inside the step comes and goes with the size, so neither confirms itself.  The
    centred difference may not confirm: its truncation at one size can equal a Richardson value's at the size above
    (sin(45 x): -3.4e-6 at 1e-4 and at 1e-3).  A kink too weak beside the forward's curvature
    for _departs stays among the kept words and moves every size alike; what such kinks can carry is bounded from
    the same second differences (``hidden`` below) and both gaps must exceed the bar by more than that.  As for a wrong
    word (_wrong_words) the finding is dropped when a still smaller size that resolves the gap, or two consecutive
    larger ones, agree with the tangent.

    WHY.  At each size slot_gates drops the words that differ from the tangent and keeps the best size.  Among 256
    words of 2e10 + exp(10 x) with a tangent 1e-5 too large, the size 1e-3 has words whose truncation cancels the
    error and words whose rounding covers it; with the rest set aside, unexplained, it read 0.99999944 and the pair
    PASSED, for one random direction and not for another, although the Richardson value of 1e-2 and 1e-3 read
    0.99998999 and the size 1e-4 read 0.9999903 over all words.  With a tangent 1e-4 too large so many words are set
    aside that for some directions no size is resolved on the rest, and the pair passed as "within rounding" at the
    smallest sizes.  THE BREAKAGE THIS PREVENTS: both passes, for any direction."""
    if float(_xp(t).sum(t * t)) <= 0.0 or len(sizes) < 3:
        return None
    # with 8 eps |y| as a word's rounding, and with the word's own (_own_rounding): the finding that shows more of the error
    found = [_contradiction(t, sizes, per_size, rnd, out_cols, quantum, bar, own)
             for own in (0.0, _own_rounding(sizes, per_size))]
    return max(filter(None, found), key=lambda f: f["dev"], default=None)


def _contradiction(t, sizes, per_size, rnd, out_cols, quantum, bar: float, own):
    """:func:`contradiction` over the words that a rounding of ``own`` a word, at least 8 eps |y|, leaves off a switch."""
    xp = _xp(t)
    tt = float(xp.sum(t * t))
    keep = xp.ones(t.shape, dtype=bool)
    if out_cols is not None:
        keep = keep & ~out_cols
    if quantum is not None:
        keep = keep & (quantum == 0)
    for h in sizes:
        keep = keep & per_size[h][5]
    left = []                                       # by size: the second difference's departure from h^2 beyond rounding
    for h, h2 in zip(sizes, sizes[1:]):
        _, _, dp, dm, y3 = per_size[h][:5]
        _, _, dp2, dm2, y32 = per_size[h2][:5]
        # binary64's own rounding, not the forward's measured one: a kink nearer than the smallest sizes leaves the
        # straight-line fit that measures it (_measured_rounding), so it would count itself as rounding and stay unseen
        rd = 8 * EPS * xp.maximum(y3, y32) + 1e-300
        keep = keep & ~_departs(h, dp, dm, h2, dp2, dm2, xp.maximum(rd, own))
        dep = xp.abs((dp2 - dm2) - (h2 / h) ** 2 * (dp - dm))
        left.append(xp.where(dep > 4 * rd, dep, 0.0))
    tk = xp.where(keep, t, 0.0)
    norm = tt ** 0.5
    central = []                                    # (gap of the ratio, its rounding bound), by size
    for h in sizes:
        fd, ymag = per_size[h][:2]
        gap = float(xp.sum(xp.where(keep, fd - t, 0.0) * tk)) / tt
        ys = xp.where(tk != 0, xp.maximum(EPS * ymag, 0.5 * rnd), 0.0)
        central.append((gap, float(xp.sum(ys * ys)) ** 0.5 / h / norm))
    found = [[(g, e, "central")] for g, e in central]
    for k in range(1, len(sizes)):
        q2 = (sizes[k - 1] / sizes[k]) ** 2
        (gq, eq), (g, e) = central[k - 1], central[k]
        found[k].append(((q2 * g - gq) / (q2 - 1.0), (q2 * e + eq) / (q2 - 1.0), "richardson"))

    # the share of the ratio the kept words' own switches can carry at size k.  A kink or a jump inside h but outside
    # h2 = h / q leaves h^2 scaling by 1 / q^2 of its second difference and moves the centred difference by that second
    # difference over 2 h, so by (q / 2) departure / h2.  One inside h2 too departs by nine tenths of itself, except in a
    # narrow band of distances near h2 where the two sizes happen to scale as h^2: the next pair of sizes sees that one,
    # so the bounds of both sizes are taken together
    def hidden(k):
        if k >= len(left):
            return 0.0
        q = sizes[k] / sizes[k + 1]
        return float(xp.sum(xp.abs(tk) * left[k])) * 0.5 * q / sizes[k + 1] / tt

    def agrees(j, gap):
        return abs(central[j][0]) <= 0.5 * abs(gap) and central[j][1] <= 0.25 * abs(gap)

    best = None
    for k in range(len(sizes) - 1):
        for gap, err, kind in found[k]:
            if not (np.isfinite(gap) and abs(gap) > bar and err < 1e-6):
                continue
            g2, e2, _ = found[k + 1][1]
            confirmed = (abs(g2 - gap) <= 0.25 * abs(gap) and e2 <= 0.5 * abs(gap)
                         and min(abs(gap), abs(g2)) - hidden(k) - hidden(k + 1) > bar)
            if not confirmed or any(agrees(j, gap) for j in range(k + 2, len(sizes))) \
                    or any(agrees(j, gap) and agrees(j + 1, gap) for j in range(k - 1)):
                continue
            if best is None or err < best["noise_over_tl"]:
                best = {"h": sizes[k], "dev": abs(gap), "ratio": 1.0 + gap, "estimate": kind, "noise_over_tl": err,
                        "confirmed_at": sizes[k + 1], "confirmed_ratio": 1.0 + g2, "words_kept": int(xp.sum(keep & (t != 0))),
                        "words_left_out": int(xp.sum(~keep & (t != 0)))}
    return best


def _integral(a) -> bool:
    """Every word of ``a`` is a whole number (a level index carried in a real array)."""
    xp = _xp(a)
    if a.dtype.kind in "iub":
        return True
    return bool(xp.all(xp.isfinite(a) & (a == xp.rint(a))))


def _held_pair(row: dict, held_input: bool, discrete_output: bool, sizes, fds: dict, o: str):
    """Judge a pair whose tangent is exactly zero on the twin's declared held list (woof.ad.gates G3: a zero
    derivative passes only on a declared held direction), against the finite differences of the real forward.

    The tangent is zero, so every word where the centred difference is not exactly zero is a column on a switch;
    those columns are counted (never dropped silently) and off them the difference must be exactly zero.  What makes
    the zero right is checked from the forward itself:
      held input       the input reaches the outputs only through discrete decisions, so the forward moves only in
                       columns whose decision flips inside the step: their count must not grow as the step shrinks
                       and must fall to zero (or by ten times) over the ladder.  A real dependence the tangent misses
                       moves the same columns at every size and fails.
      discrete output  every value of the output in every perturbed run is a whole number, so its derivative is zero
                       wherever it exists; the columns whose value flips are the columns on the switch.
    Returns (None, ()) when the forward never moves (the ordinary both-zero rows judge it), else (pass, columns)."""
    hs = [h for h in sizes if h in fds]
    by, cols = [], set()
    for h in hs:
        ent = fds[h][o]
        fd, integral = ent[0], ent[-1]
        xp = _xp(fd)
        moved = xp.any(_cols(fd != 0.0), axis=0)
        n = int(xp.sum(moved))
        if n:
            cols.update(int(i) for i in xp.nonzero(moved)[0].tolist())
        ent = {"h": h, "switch_columns": n}
        if integral is not None:
            ent["integral"] = bool(integral)
        by.append(ent)
    if not cols:
        return None, ()
    counts = [e["switch_columns"] for e in by]
    why = ""
    ok = False
    if discrete_output:
        ok = all(e.get("integral", False) for e in by)
        why = ("every perturbed value is a whole number; the columns whose value flips are on the switch" if ok
               else "a perturbed value is not a whole number: the output is not discrete")
    if not ok and held_input:
        shrinks = all(a >= b for a, b in zip(counts, counts[1:])) and (counts[-1] == 0 or counts[0] >= 10 * counts[-1])
        ok = shrinks
        why = (f"the forward moves only in columns whose decision flips inside the step ({counts} columns from the "
               f"largest step to the smallest)" if ok else
               f"the forward moves in {counts} columns from the largest step to the smallest: not a switch that the "
               f"step crosses, a dependence the zero tangent misses")
    row["held"] = {"kind": "discrete output" if discrete_output else "held input", "by_size": by,
                   "columns_on_switch_any_size": len(cols), "pass": bool(ok), "why": why}
    return bool(ok), cols


#: A pair is SWITCH-ONLY when its finite difference is exactly zero at this many of the smallest sizes (three decades
#: on the default ladder) below the last size where it moved.
SWITCH_ONLY_ZERO_SIZES = 3


def switch_only(by_size, tl_sq: float) -> bool:
    """A pair whose tangent is identically zero and whose forward moves only across a switch.

    ``by_size`` is a pair's row entries in decreasing size order (``both_zero`` where the tangent and the finite
    difference are both exactly zero).  The forward is smooth in this input with zero derivative, on every column,
    when its outputs are BIT-FOR-BIT unchanged at the smallest sizes: a derivative the tangent misses would move the
    finite difference at every size.  The response at the larger sizes is then a jump (a threshold inside +-h v, an
    integer level, a boolean), which the twin holds along the trajectory, and its columns are switch columns.
    The breakage the rule prevents: a pair such as rain -> the non-stationary drag (rain is zero in every column of the
    pool and crosses the 1e-5 m source threshold only at the largest size) failing the verdict as a missing tangent,
    while a pair with a missing smooth derivative still fails, since its finite difference is nonzero at the small sizes.
    """
    if tl_sq != 0.0:
        return False
    moved = [i for i, e in enumerate(by_size) if not e.get("both_zero")]
    if not moved or not any(by_size[i].get("switch_points", 0) > 0 for i in moved):
        return False
    below = by_size[moved[-1] + 1:]
    return len(below) >= SWITCH_ONLY_ZERO_SIZES and all(e.get("both_zero") for e in below)


def one_sided_pointwise(t, fd, fp, fm, ymag, h, smaller=None, corner_ok=None):
    """A rounding-limited pair at one size, word by word: the tangent must equal the centred difference, or else
    the forward or the backward one (array module of the inputs: NumPy or CuPy).

    A word where the tangent equals only a one-sided difference sits on a switch AT the trajectory: the forward's
    branch changes on one side of x and the twin, which differentiates the branch the trajectory took, equals the
    difference on the side that keeps it.  ``smaller`` = (fp, fm, ymag, h) at the next smaller size: a word where the
    gap between the forward and backward differences does not shrink with the size (a smooth function's shrinks
    linearly) has no derivative at the trajectory: a corner both sides leave, or a one-sided derivative that grows
    without bound as the size shrinks (a velocity scale that goes as the square root of a trigger at zero).  So has a
    word whose centred difference (``smaller``'s fifth item) at least doubles from this size to the smaller one,
    where a derivative would hold it fixed: a response that grows without bound on both sides alike, or a jump within
    the smaller step.  No tangent can be compared with either there; they are counted with the switch words.
    THE BREAKAGE THIS PREVENTS: SA-TKE-EDMF on a pool with no radiative heating (swh = hlw = 0, so radmin = 0 and every
    column sits exactly on the stratocumulus trigger radmin >= 0) failed as "below FD rounding and not pointwise"
    although its zero tangent is the derivative of the branch taken at every word where one exists.  A tangent that
    misses a smooth dependence still fails: there the two one-sided differences agree with the centred one, and with
    each other ever more closely as the size shrinks, and differ from the tangent.  ``corner_ok`` (by column, last
    axis) says where a corner may be excused at all: the slot gates give the columns whose perturbed input sits on an
    exact zero or a level tie, the only points where the branch at x can be an isolated one that both sides leave.
    Elsewhere a zero tangent at a kink or beside a jump is the derivative of neither side: a missing term, which
    passed once every corner was excused.  Returns (every word agrees or is on a switch at the trajectory, words on
    the switch, their columns)."""
    xp = np if isinstance(t, np.ndarray) else __import__("cupy")
    rnd = 64 * EPS * ymag / h + 1e-300
    ok_c = xp.abs(fd - t) <= 1e-6 * xp.maximum(xp.abs(fd), xp.abs(t)) + rnd
    ok_p = xp.abs(fp - t) <= 1e-6 * xp.maximum(xp.abs(fp), xp.abs(t)) + rnd
    ok_m = xp.abs(fm - t) <= 1e-6 * xp.maximum(xp.abs(fm), xp.abs(t)) + rnd
    corner = xp.zeros(t.shape, dtype=bool)
    if smaller is not None:
        fp2, fm2, ymag2, h2 = smaller[:4]
        rnd2 = 64 * EPS * ymag2 / h2 + 1e-300
        gap, gap2 = xp.abs(fp - fm), xp.abs(fp2 - fm2)
        corner = ((gap > 1e-6 * xp.maximum(xp.abs(fp), xp.abs(fm)) + 2 * rnd)
                  & (gap2 > 1e-6 * xp.maximum(xp.abs(fp2), xp.abs(fm2)) + 2 * rnd2)
                  & (gap2 >= 0.5 * gap))
        if len(smaller) > 4:
            fd2 = smaller[4]
            corner |= (xp.abs(fd) > rnd) & (xp.abs(fd2) > rnd2) & (xp.abs(fd2) >= 2.0 * xp.abs(fd))
    if corner_ok is not None:
        corner = corner & corner_ok
    every = bool(xp.all(ok_c | ok_p | ok_m | corner))
    on_switch = _cols(~ok_c & (ok_p | ok_m | corner))
    return every, int(xp.sum(on_switch)), xp.any(on_switch, axis=0)


def slot_gates(binding, twin, pre: dict, ctx, *, sizes=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7), seed=0, classes=None,
               iteration=0) -> dict:
    import cupy as cp
    from woof.core.gfs_state import GfsState

    def run(pool):
        ctx.iteration = iteration
        binding(GfsState(fields=pool), ctx)
        cp.cuda.Device().synchronize()
        return pool

    post = deep_copy(pre)
    ctx.iteration = iteration
    snap = record_slot(binding, twin, GfsState(fields=post), ctx)
    cp.cuda.Device().synchronize()
    shapes = pool_shapes(pre)
    lay = pool_shapes(post)
    own = shapes.pop("__own__") | lay.pop("__own__")
    shapes.update(lay)
    shapes["__own__"] = own
    inputs = [n for n in twin.inputs_for(snap) if B.get(pre, n) is not None]
    outputs = [n for n in twin.outputs_for(snap) if B.get(post, n) is not None]
    rng = HostDraws(cp, seed)
    res = {"slot": twin.slot, "inputs": inputs, "outputs": outputs, "switches_held": twin.switches,
           "columns": int(B.get(pre, "physics_timestep_initial_air_temperature").shape[-1]), "pairs": []}

    # (a) TL against centred finite differences, one input at a time.  A twin that declares ``word_gate`` is judged
    # word by word instead (woof.ad.gfs_v17.word_gate: G3 on every output word, switches counted from the forward)
    word = bool(getattr(twin, "word_gate", False))
    worst = 0.0
    switch_cols = set()
    held_in = set(getattr(twin, "held_inputs", ()) or ())
    disc_out = set(getattr(twin, "discrete_outputs", ()) or ())
    held_cols = set()
    hp = getattr(twin, "forward_difference_hp", None)   # the forward's source in higher precision, if the twin has it
    hp_fd = {}

    def higher_precision(name_, v_):
        if name_ not in hp_fd:
            try:
                hp_fd[name_] = hp(snap, name_, v_, HP_SIZES)
            except Exception as e:      # not buildable here: nothing is cleared, and the receipt says why
                hp_fd[name_] = None
                res.setdefault("higher_precision_unavailable", []).append(f"{name_}: {type(e).__name__}: {e}"[:300])
        return hp_fd[name_]

    hp_pr = {}

    def higher_precision_pair(name_, v_, o_, t_):
        """(the pair's higher-precision judgement, its counted columns), or None where the twin cannot give it.
        The differences are taken at the judge's own sizes (hp_judge.JUDGE_SIZES, finer than HP_SIZES: at 1e-6 a
        curved forward still carries truncation over the bar) with the one-sided slopes at the smaller."""
        from .hp_judge import JUDGE_SIZES
        if name_ not in hp_pr:
            try:
                cen = hp(snap, name_, v_, JUDGE_SIZES)
                hp_pr[name_] = (cen[JUDGE_SIZES[0]], cen[JUDGE_SIZES[1]],
                                hp(snap, name_, v_, (JUDGE_SIZES[1],), side=1)[JUDGE_SIZES[1]],
                                hp(snap, name_, v_, (JUDGE_SIZES[1],), side=-1)[JUDGE_SIZES[1]])
            except Exception as e:      # no such evaluation from this twin: nothing is judged, and the receipt says why
                hp_pr[name_] = None
                res.setdefault("higher_precision_unavailable", []).append(
                    f"{name_} (pair, with one-sided slopes): {type(e).__name__}: {e}"[:300])
        got_ = hp_pr[name_]
        if got_ is None or any(o_ not in g_ for g_ in got_):
            return None
        return pair_in_higher_precision(t_, got_[0][o_], got_[1][o_], got_[2][o_], got_[3][o_])

    # A twin with the higher-precision forward is asked about EVERY pair (every_pair_in_higher_precision).  The
    # tangent's own binary64 rounding is allowed for by output: hp_judge.TANGENT_ROUNDING_ULPS ulps of the largest
    # tangent word the output has along ANY input (a derivative that cancels to nothing leaves a residue of the terms
    # that cancel, as large as the output's real dependences), so every input's tangent is formed once first, along
    # the directions the loop below draws (the same generator and seed).
    hp_floor = None
    hp_all = {}
    if hp is not None and not word:
        from . import hp_judge as _judge
        rng0 = HostDraws(cp, seed)
        largest = dict.fromkeys(outputs, 0.0)
        for name0 in inputs:
            x0 = B.get(pre, name0)
            d0 = DerivPool(shapes)
            d0(name0)[...] = rng0.standard_normal(x0.shape) * _dir(x0)
            twin.tl(snap, d0)
            for o0 in outputs:
                a0 = d0(o0)
                if a0.size:
                    largest[o0] = max(largest[o0], float(cp.max(cp.abs(a0))))
        hp_floor = {o0: _judge.TANGENT_ROUNDING_ULPS * _judge.EPS * largest[o0] for o0 in outputs}

    def higher_precision_every_pair(name_, v_, o_, t_, tie_):
        """The pair's judgement by every_pair_in_higher_precision, or None where the twin cannot give it (the
        receipt names why, once an input)."""
        from .hp_judge import JUDGE_SIZES
        if name_ not in hp_all:
            try:
                hp_all[name_] = {"centred": hp(snap, name_, v_, JUDGE_SIZES), "sides": None}
            except Exception as e:
                hp_all[name_] = None
                res.setdefault("higher_precision_unavailable", []).append(
                    f"{name_} (every pair): {type(e).__name__}: {e}"[:300])
        got_ = hp_all[name_]
        if got_ is None or any(o_ not in got_["centred"][h_] for h_ in JUDGE_SIZES):
            return None

        def sides_():
            if got_["sides"] is None:
                try:
                    got_["sides"] = (hp(snap, name_, v_, (JUDGE_SIZES[1],), side=1)[JUDGE_SIZES[1]],
                                     hp(snap, name_, v_, (JUDGE_SIZES[1],), side=-1)[JUDGE_SIZES[1]])
                except Exception as e:     # no one-sided slopes from this twin: a differing word is not judged
                    got_["sides"] = False
                    res.setdefault("higher_precision_unavailable", []).append(
                        f"{name_} (every pair, one-sided slopes): {type(e).__name__}: {e}"[:300])
            if not got_["sides"] or any(o_ not in g_ for g_ in got_["sides"]):
                return None
            return got_["sides"][0][o_], got_["sides"][1][o_]

        return every_pair_in_higher_precision(t_, got_["centred"][JUDGE_SIZES[0]][o_],
                                              got_["centred"][JUDGE_SIZES[1]][o_], sides_, tie_, hp_floor[o_])

    for name in (() if word else inputs):
        x = B.get(pre, name)
        v = rng.standard_normal(x.shape) * _dir(x)
        d = DerivPool(shapes)
        d(name)[...] = v
        twin.tl(snap, d)
        tls = {o: d(o).copy() for o in outputs}
        fds = {}
        sides = {}
        for h in sizes:
            xp, xm = deep_copy(pre), deep_copy(pre)
            B.get(xp, name)[...] += h * v
            B.get(xm, name)[...] -= h * v
            try:
                run(xp)
                run(xm)
            except Exception as e:    # a size too large for the forward (it refuses the perturbed state): skip it
                res.setdefault("sizes_the_forward_refused", []).append(f"{name} h={h}: {type(e).__name__}: {e}"[:300])
                continue
            fds[h] = {}
            for o in outputs:
                yp = B.get(xp, o).astype(cp.float64)
                ym = B.get(xm, o).astype(cp.float64)
                y0 = B.get(post, o).astype(cp.float64)
                # the centred difference, its magnitude for the rounding allowance, and the two one-sided
                # differences y(x + h v) - y(x), y(x) - y(x - h v) (not divided by h) with the three values' magnitude
                live = _live(yp, ym, y0)
                fds[h][o] = ((yp - ym) / (2 * h), cp.where(live, cp.maximum(cp.abs(yp), cp.abs(ym)), 0.0), yp - y0,
                             y0 - ym,
                             cp.where(live, cp.maximum(cp.maximum(cp.abs(yp), cp.abs(ym)), cp.abs(y0)), 0.0),
                             # the words that are no filler in any of the three runs
                             live,
                             # last: whether every perturbed value of a declared discrete output is whole
                             (_integral(B.get(xp, o)) and _integral(B.get(xm, o))) if o in disc_out else None)
            # one-sided differences, for a rounding-limited pair judged word by word (one_sided_pointwise)
            sides[h] = {o: ((B.get(xp, o).astype(cp.float64) - B.get(post, o).astype(cp.float64)) / h,
                            (B.get(post, o).astype(cp.float64) - B.get(xm, o).astype(cp.float64)) / h)
                        for o in outputs if not bool(cp.any(tls[o]))}
        for o in outputs:
            t = tls[o]
            tt = float(cp.sum(t * t))
            row = {"input": name, "output": o, "tl_norm": tt ** 0.5, "by_size": []}
            best = None
            badc_at = {}
            if tt == 0.0 and (name in held_in or o in disc_out):
                ok, cols = _held_pair(row, name in held_in, o in disc_out, sizes, fds, o)
                if ok is not None:
                    if ok:
                        held_cols.update(cols)
                    else:
                        res.setdefault("held_pairs_failing", []).append(f"{name} -> {o}: {row['held']['why']}")
                    res["pairs"].append(row)
                    continue
            done = [h for h in sizes if h in fds]
            rnd, rnd1 = _measured_rounding(done, {h: fds[h][o] for h in done})
            at_zero = cp.any(_cols(x == 0), axis=0)
            tie = _ties(x)
            wrong = None                                 # words where the tangent is wrong (see _wrong_words)
            wgap = None                                  # there: converged difference minus tangent, smallest size
            flags = []                                   # (index of the smaller size, flagged words, their gap)
            # the output's own quantum, read from the forward: a word whose perturbed difference y(x + h v) -
            # y(x - h v) is exactly zero at one size and not at another moves in steps (a tendency formed as the
            # difference of two temperatures keeps eps * 250 K / dt, a million times its own size, whatever
            # 64 eps |y| says); its smallest nonzero difference is at least one step.  A gap between the centred
            # difference and the tangent under one step of that difference is no judgement
            quantum = None
            still = None
            for h_ in done:
                dy_ = cp.abs(2 * h_ * fds[h_][o][0])
                z_ = dy_ == 0
                still = z_ if still is None else still | z_
                dy_ = cp.where(z_, cp.inf, dy_)
                quantum = dy_ if quantum is None else cp.minimum(quantum, dy_)
            if quantum is None:
                quantum = cp.zeros(t.shape)
            else:
                stepped = still & cp.isfinite(quantum)
                # a word that never moved at any size has no step of its own to show: it takes the smallest step
                # seen on the output (the field's quantum where the field is formed alike everywhere)
                field_q = float(cp.min(cp.where(stepped, quantum, cp.inf))) if bool(cp.any(stepped)) else 0.0
                quantum = cp.where(stepped, quantum, cp.where(still, field_q, 0.0))
            filler = 0                                   # filler output words that carry a tangent
            prev = None                                  # (h, fd, noise, badp, ymag) of the next larger size
            prev_expl = None                             # that size's explained switch points
            clean = False                                # a reading inside the bar with no unexplained word set aside
            explained = {}                               # size -> switch columns, where every differing point is explained
            for k, h in enumerate(done):
                fd, ymag, dp, dm, ymag3, live, _ = fds[h][o]
                ff = float(cp.sum(fd * fd))
                filler = max(filler, int(cp.sum(~live & (t != 0))))
                if tt == 0.0 and ff == 0.0:
                    # TL and FD both exactly zero: exact agreement at this size
                    row["by_size"].append({"h": h, "both_zero": True})
                    prev = None
                    continue
                # binary64 rounding of the FD itself: about eps |y| / h a word.  A size is RESOLVED when the
                # tangent's norm is at least 1e6 times that, so rounding moves the ratio by under 1e-6.
                noise = float(cp.sqrt(cp.sum(ymag * ymag))) * EPS / h
                resolved = tt > 0 and tt ** 0.5 > 1e6 * noise
                ratio = float(cp.sum(fd * t)) / tt if tt > 0 else float("inf")
                # points on a switch: FD and TL differ beyond 1e-6 of their size plus the FD's own rounding, which is
                # 64 eps |y| / h a word, or the forward's MEASURED rounding where it is larger (see _measured_rounding)
                tol = 1e-6 * cp.maximum(cp.abs(fd), cp.abs(t)) + cp.maximum(64 * EPS * ymag, 2 * rnd) / h + 1e-300
                badp = _cols(cp.abs(fd - t) > tol)
                badc = cp.any(badp, axis=0)
                badc_at[h] = badc
                nb = int(cp.sum(badc))
                npts = int(cp.sum(badp))
                if k + 1 < len(done):
                    h2 = done[k + 1]
                    fd2, ymag2, dp2, dm2, ymag32, live2, _ = fds[h2][o]
                    h3 = done[k + 2] if k + 2 < len(done) else None
                    nxt = fds[h3][o] if h3 is not None else None
                    rd_k = cp.maximum(cp.maximum(8 * EPS * cp.maximum(ymag3, ymag32), rnd1), 1e-300)
                    expl = _cols(_explained(t, h, dp, dm, h2, dp2, dm2, h3, nxt, rd_k, at_zero=at_zero))
                    unexpl = badp & ~expl
                    # the tangent wrong on a smooth forward: never a switch point (columns on a zero or a tie of the
                    # perturbed input are left to the switch rules above and counted, res["columns_on_a_zero_or_tie"])
                    tol2 = (1e-6 * cp.maximum(cp.abs(fd2), cp.abs(t)) + cp.maximum(64 * EPS * ymag2, 2 * rnd) / h2
                            + 1e-300)
                    wr = _cols(_wrong_words(t, fd, tol, fd2, tol2, ~_on_switch(h, dp, dm, h2, dp2, dm2, rd_k),
                                            sides=(dp, dm, h, dp2, dm2, h2))
                               & live & live2 & (cp.abs(fd - t) * h > quantum)
                               & (cp.abs(fd2 - t) * h2 > quantum)) & ~tie[None, :]
                    if bool(cp.any(wr)):
                        flags.append((k + 1, wr, cp.where(wr, _cols(fd2 - t), 0.0)))
                else:
                    expl = None
                    unexpl = badp
                nun = int(cp.sum(unexpl))
                if npts and not nun:
                    explained[h] = badc
                examples = []
                if nun:
                    # up to three points that differ and are not explained, for the receipt
                    rr, cc = (a.get() for a in cp.nonzero(unexpl))
                    for r_, c_ in list(zip(rr.tolist(), cc.tolist()))[:3]:
                        g = lambda a: float(_cols(a)[r_, c_])
                        examples.append({"col": int(c_), "row": int(r_), "tl": g(t), "fd": g(fd),
                                         "fd_plus": g(dp) / h, "fd_minus": g(dm) / h})
                if npts:
                    good = ~badp
                    tg = _cols(t) * good
                    fg = _cols(fd) * good
                    tgg = float(cp.sum(tg * tg))
                    r_off = float(cp.sum(fg * tg)) / tgg if tgg > 0 else None
                else:
                    tgg = tt
                    r_off = ratio
                # the rounding the off-switch ratio can carry: <err, t> over the words it reads (Cauchy-Schwarz), so the
                # magnitude is taken where the tangent it is judged with is not zero, a word's rounding being eps |y|
                # or the forward's measured rounding where that is larger; resolved as above against 1e6
                ys = _cols(cp.maximum(EPS * ymag, 0.5 * rnd)) * (_cols(t) * ~badp != 0)
                noise_off = float(cp.sqrt(cp.sum(ys * ys))) / h
                resolved_off = tgg > 0 and tgg ** 0.5 > 1e6 * noise_off
                ent = {"h": h, "ratio": ratio, "ratio_off_switch": r_off, "switch_columns": nb,
                       "switch_points": npts, "switch_points_unexplained": nun, "resolved": bool(resolved),
                       "noise_over_tl": noise / max(tt ** 0.5, 1e-300), "resolved_off_switch": bool(resolved_off),
                       "noise_over_tl_off_switch": noise_off / max(tgg ** 0.5, 1e-300)}
                if examples:
                    ent["unexplained_examples"] = examples
                if resolved_off and r_off is not None:
                    dev = abs(r_off - 1.0)
                    clean = clean or (nun == 0 and dev <= 1e-6)
                    if best is None or dev < best[0]:
                        best = (dev, h, badc, "central", nun)
                # Richardson extrapolation of this size and the next larger one, (q^2 FD(h) - FD(qh)) / (q^2 - 1):
                # it removes the centred difference's h^2 truncation term, which at a resolved size can by itself
                # exceed the 1e-6 bar for a correct tangent of small sensitivity.  Its rounding is bounded the same
                # way, (q^2 noise(h) + noise(qh)) / (q^2 - 1) over the words it reads, and it is judged by the same
                # resolution and bar.
                if prev is not None and tt > 0:
                    hq, fdq, noiseq, badq, ymagq = prev
                    q2 = (hq / h) ** 2
                    fr = (q2 * fd - fdq) / (q2 - 1.0)
                    tol_r = (1e-6 * cp.maximum(cp.abs(fr), cp.abs(t))
                             + (q2 * cp.maximum(64 * EPS * ymag, 2 * rnd) / h
                                + cp.maximum(64 * EPS * ymagq, 2 * rnd) / hq) / (q2 - 1.0) + 1e-300)
                    # its own switch points: where the extrapolated difference and the tangent differ (a switch
                    # crossed at either size, or the larger size's truncation not removed); counted, as above
                    badr = _cols(cp.abs(fr - t) > tol_r)
                    goodr = ~badr
                    tg = _cols(t) * goodr
                    tgg = float(cp.sum(tg * tg))
                    rr = float(cp.sum(_cols(fr) * goodr * tg)) / tgg if tgg > 0 else None
                    sup = tg != 0
                    ys = _cols(cp.maximum(EPS * ymag, 0.5 * rnd)) * sup
                    yq = _cols(cp.maximum(EPS * ymagq, 0.5 * rnd)) * sup
                    noise_r = (q2 * float(cp.sqrt(cp.sum(ys * ys))) / h
                               + float(cp.sqrt(cp.sum(yq * yq))) / hq) / (q2 - 1.0)
                    res_r = tgg > 0 and tgg ** 0.5 > 1e6 * noise_r
                    nur = int(cp.sum(badr if prev_expl is None else badr & ~prev_expl))
                    ent["richardson"] = {"with_h": hq, "ratio_off_switch": rr, "resolved": bool(res_r),
                                         "switch_points": int(cp.sum(badr)), "switch_points_unexplained": nur,
                                         "noise_over_tl": noise_r / max(tgg ** 0.5, 1e-300)}
                    if res_r and rr is not None:
                        dev = abs(rr - 1.0)
                        clean = clean or (nur == 0 and dev <= 1e-6)
                        if best is None or dev < best[0]:
                            best = (dev, h, cp.any(badr, axis=0), "richardson", nur)
                prev = (h, fd, noise, badp, ymag)
                prev_expl = expl
                row["by_size"].append(ent)
            if filler:
                row["tangent_on_filler_words"] = filler
                res["tangent_on_filler_words"] = res.get("tangent_on_filler_words", 0) + filler
            for k2, wr, gap in flags:
                # a size that resolves the gap (its rounding under a quarter of it) and agrees with the tangent
                # (within half of it) clears the word: one smaller size, or two consecutive larger ones (_wrong_words)
                def _agrees(hj):
                    fdj, ymagj = fds[hj][o][0], fds[hj][o][1]
                    rj = _cols(cp.maximum(64 * EPS * ymagj, 2 * rnd) / hj)
                    return (cp.abs(_cols(fdj - t)) <= 0.5 * cp.abs(gap)) & (rj <= 0.25 * cp.abs(gap))
                for hj in done[k2 + 1:]:
                    wr = wr & ~_agrees(hj)
                larger = done[:max(k2 - 1, 0)]
                for ha, hb in zip(larger, larger[1:]):
                    wr = wr & ~(_agrees(ha) & _agrees(hb))
                if bool(cp.any(wr)):
                    wrong = wr if wrong is None else wrong | wr
                    wgap = cp.where(wr, gap, 0.0 if wgap is None else wgap)
            if hp is not None and wrong is not None and bool(cp.any(wrong)):
                # the flagged words against the forward's own source in higher precision (resolved_in_higher_precision)
                fdh = higher_precision(name, v)
                if fdh is not None and o in fdh[HP_SIZES[0]] and o in fdh[HP_SIZES[1]]:
                    fa = _cols(cp.asarray(fdh[HP_SIZES[0]][o], dtype=cp.float64).reshape(t.shape))
                    fb = _cols(cp.asarray(fdh[HP_SIZES[1]][o], dtype=cp.float64).reshape(t.shape))
                    tc_ = _cols(t)
                    cleared = resolved_in_higher_precision(tc_, wrong, fa, fb)
                    ncl = int(cp.sum(cleared))
                    if ncl:
                        rel_ = cp.where(cleared, cp.abs(fb - tc_) / cp.maximum(cp.maximum(cp.abs(fb), cp.abs(tc_)),
                                                                             1e-300), 0.0)
                        row["resolved_in_higher_precision"] = {
                            "words": ncl, "columns": int(cp.sum(cp.any(cleared, axis=0))),
                            "of_flagged_words": int(cp.sum(wrong)), "worst_relative_gap": float(cp.max(rel_)),
                            "sizes": list(HP_SIZES)}
                        res.setdefault("pairs_with_words_resolved_in_higher_precision", []).append(
                            f"{name} -> {o}: {ncl} of {int(cp.sum(wrong))} flagged words have the tangent's "
                            f"derivative in the forward's source evaluated in higher precision (worst "
                            f"{float(cp.max(rel_)):.2e} of the word); the binary64 forward keeps a step of the "
                            f"state there")
                        wrong = wrong & ~cleared
                        wgap = cp.where(cleared, 0.0, wgap)
            if wrong is not None and bool(cp.any(wrong)):
                nw, ncw = int(cp.sum(wrong)), int(cp.sum(cp.any(wrong, axis=0)))
                tc = _cols(t)
                # how far off each wrong word is (relative to the larger of the tangent and the difference), and how
                # far the wrong words together move the pair's ratio <FD, TL> / <TL, TL>: the door's own bar, with
                # the words kept in instead of dropped
                relgap = cp.where(wrong, cp.abs(wgap) / cp.maximum(cp.maximum(cp.abs(tc), cp.abs(tc + wgap)), 1e-300),
                                  0.0)
                worst_rel = float(cp.max(relgap))
                shift = abs(float(cp.sum(wgap * tc))) / tt if tt > 0 else None
                fdw = cp.where(wrong, tc + wgap, 0.0)                 # the converged difference on the wrong words
                amp = max(tt, float(cp.sum((tc + cp.where(wrong, wgap, 0.0)) ** 2)))
                share = (max(float(cp.sum(cp.where(wrong, tc * tc, 0.0))), float(cp.sum(fdw * fdw))) / amp) ** 0.5                     if amp > 0 else 1.0
                fails = (worst_rel > WRONG_WORD_BAND and share >= WRONG_WORD_SHARE) or (shift is not None
                                                                                       and shift > 1e-6)
                order = cp.asnumpy(cp.argsort(-relgap.ravel())[:3])
                ex = []
                for i_ in order.tolist():
                    r_, c_ = divmod(int(i_), tc.shape[1])
                    if not bool(wrong[r_, c_]):
                        continue
                    ex.append({"col": int(c_), "row": int(r_), "tl": float(tc[r_, c_]),
                               "relative_gap": float(relgap[r_, c_]),
                               "fd_by_size": {str(h_): float(_cols(fds[h_][o][0])[r_, c_]) for h_ in done}})
                row["wrong_words"] = {"words": nw, "columns": ncw, "worst_relative_gap": worst_rel,
                                      "ratio_shift": shift, "amplitude_share": share, "fails": bool(fails),
                                      "examples": ex}
                line = (f"{name} -> {o}: the tangent differs from a smooth forward at {nw} words in {ncw} columns, "
                        f"by up to {worst_rel:.2e} of the word"
                        + (f", moving the pair's ratio by {shift:.2e}" if shift is not None else "")
                        + f", {share:.1e} of the pair's amplitude"
                        + f" (column {ex[0]['col']}, word {ex[0]['row']}: tangent {ex[0]['tl']:.6e}, centred "
                        f"differences {', '.join('%.6e' % v_ for v_ in ex[0]['fd_by_size'].values())})")
                # a pair fails on them; below both bars the words are counted and listed, never dropped unseen
                res.setdefault("pairs_with_wrong_words" if fails else "pairs_with_counted_wrong_words", []).append(line)
            con = None
            if (best is None or best[4]) and not clean:
                # no reading is resolved, or the best one holds only with unexplained words set aside, and none holds
                # without: neither may overrule a converged value over words chosen from the forward alone
                con = contradiction(t, done, {h_: fds[h_][o] for h_ in done}, rnd, out_cols=tie, quantum=quantum)
            if con is not None and (best is None or con["dev"] > best[0]):
                was = ("no size was resolved on the words left" if best is None else
                       f"h {best[1]:g} read {best[0]:.2e} only with {best[4]} unexplained words set aside")
                res.setdefault("pairs_contradicted_over_all_words", []).append(
                    f"{name} -> {o}: {con['estimate']} at h {con['h']:g} reads the ratio {con['ratio']:.8f} over "
                    f"{con['words_kept']} words, h {con['confirmed_at']:g} confirms {con['confirmed_ratio']:.8f}; {was}")
                con["overrules"] = was
                best = (con["dev"], con["h"], None if best is None else best[2], con["estimate"], 0)
            else:
                con = None
            if best is not None:
                row["best"] = con or {"h": best[1], "dev": best[0], "estimate": best[3]}
                if best[0] > 1e-6 and hp is not None:
                    # over the bar on binary64 differences: the same pair in higher precision, where the centred
                    # difference carries neither rounding nor, at these sizes, truncation (pair_in_higher_precision)
                    got = higher_precision_pair(name, v, o, t)
                    if got is not None and got[0]["pass"] and "ratio_over_smooth_words" in got[0]:
                        dev_hp = abs(got[0]["ratio_over_smooth_words"] - 1.0)
                        if dev_hp < best[0]:
                            row["best"] = {"h": 1e-10, "dev": dev_hp, "estimate": "higher precision",
                                           "binary64": {"h": best[1], "dev": best[0], "estimate": best[3]}}
                            row["judged_in_higher_precision"] = got[0]
                            res.setdefault("pairs_judged_in_higher_precision", []).append(
                                f"{name} -> {o}: binary64 read {best[0]:.2e} at h {best[1]:g}; in higher "
                                f"precision {dev_hp:.2e} over the smooth words ({got[0]['agree']} of "
                                f"{got[0]['words']} words agree, {got[0]['switch_inside_the_larger_step']} on a "
                                f"switch inside the step)")
                            best = (dev_hp, 1e-10, cp.asarray(got[1]), "higher precision", 0)
                worst = max(worst, best[0])
                if best[2] is not None and bool(cp.any(best[2])):
                    switch_cols.update(cp.asnumpy(cp.nonzero(best[2])[0]).tolist())
            elif switch_only(row["by_size"], tt):
                # the forward moves only across a switch: counted as switch columns, never as a tangent
                row["switch_only"] = True
                res.setdefault("switch_only_pairs", []).append(f"{name} -> {o}")
                for e in row["by_size"]:
                    if not e.get("both_zero") and e["h"] in badc_at and bool(cp.any(badc_at[e["h"]])):
                        switch_cols.update(cp.asnumpy(cp.nonzero(badc_at[e["h"]])[0]).tolist())
            elif any(not e.get("both_zero") for e in row["by_size"]):
                # never resolved off the switch points: the tangent is below binary64 FD's rounding at every size,
                # or every point that moves sits on a switch.  Judged pointwise: at some size TL and FD are both
                # exactly zero, or every point where they differ is explained as a switch (counted above).
                row["rounding_limited"] = True
                row["pointwise_within_rounding"] = any(
                    e.get("both_zero") or e.get("switch_points_unexplained", e.get("switch_points", 0)) == 0
                    for e in row["by_size"])
                if not row["pointwise_within_rounding"] and o in next(iter(sides.values()), {}):
                    # the tangent is exactly zero: at a size where every word equals the centred or a one-sided
                    # difference, the words that equal only one side are on a switch at the trajectory, counted
                    for e in row["by_size"]:
                        if e.get("both_zero") or o not in sides.get(e["h"], {}):
                            continue
                        fd, ymag = fds[e["h"]][o][:2]
                        fp, fm = sides[e["h"]][o]
                        below = [h2 for h2 in sizes if h2 < e["h"] and o in sides.get(h2, {})]
                        smaller = ((*sides[below[0]][o], fds[below[0]][o][1], below[0], fds[below[0]][o][0])
                                   if below else None)
                        every, npts, cols = one_sided_pointwise(t, fd, fp, fm, ymag, e["h"], smaller,
                                                                corner_ok=tie)
                        if every:
                            row["pointwise_within_rounding"] = True
                            row["one_sided"] = {"h": e["h"], "switch_points_at_trajectory": npts,
                                                "switch_columns_at_trajectory": int(cp.sum(cols))}
                            res.setdefault("one_sided_pairs", []).append(f"{name} -> {o}")
                            switch_cols.update(cp.asnumpy(cp.nonzero(cols)[0]).tolist())
                            break
                judged = False
                if not row["pointwise_within_rounding"] and hp is not None:
                    # the same pair in higher precision, every word placed (pair_in_higher_precision)
                    got = higher_precision_pair(name, v, o, t)
                    if got is not None and got[0]["pass"] and judged_moving_words(got[0]) > 0:
                        judged = True
                        row["judged_in_higher_precision"] = got[0]
                        res.setdefault("pairs_judged_in_higher_precision", []).append(
                            f"{name} -> {o}: below binary64 rounding; in higher precision {got[0]['agree']} of "
                            f"{got[0]['words']} words agree, {got[0]['switch_inside_the_larger_step']} on a switch "
                            f"inside the step, {got[0]['held_side_at_the_state']} on a held side, "
                            f"{got[0]['wrong']} wrong and {got[0]['corner_off_a_tie']} at a corner, under the "
                            f"band and share")
                        switch_cols.update(np.nonzero(got[1])[0].tolist())
                if judged:
                    pass
                elif not row["pointwise_within_rounding"]:
                    res.setdefault("unresolved_pairs_off_pointwise", []).append(f"{name} -> {o}")
                elif explained and not any(e.get("both_zero") or e.get("switch_points", 0) == 0
                                           for e in row["by_size"]):
                    # passed only through explained switch points: those columns are counted as switch columns
                    hb = min(explained, key=lambda k: int(cp.sum(explained[k])))
                    row["switch_columns_explained"] = {"h": hb, "columns": int(cp.sum(explained[hb]))}
                    switch_cols.update(cp.asnumpy(cp.nonzero(explained[hb])[0]).tolist())
            if hp_floor is not None and "judged_in_higher_precision" not in row \
                    and f"{name} -> {o}" not in res.get("unresolved_pairs_off_pointwise", ()):
                # whatever the binary64 differences said of the pair, the forward's own source in higher precision
                # is asked too (every_pair_in_higher_precision): it can fail the pair, never pass it
                got = higher_precision_every_pair(name, v, o, t, tie)
                if got is not None:
                    row["every_word_in_higher_precision"] = {k_: got[k_] for k_ in got if k_ != "examples"}
                    res["pairs_asked_in_higher_precision"] = res.get("pairs_asked_in_higher_precision", 0) + 1
                    if not got["pass"]:
                        b64 = f"read {row['best']['dev']:.2e}" if row.get("best") else "did not fail it"
                        line = (f"{name} -> {o}: the tangent differs from the forward's own source evaluated in "
                                f"higher precision at {got['wrong']} words where the forward is smooth and "
                                f"{got['corner_off_a_tie']} at a corner off a tie, by up to "
                                f"{got['worst_relative_gap']:.2e} of the word, {got['share_of_the_pair']:.1e} of "
                                f"the pair's amplitude (the binary64 differences alone {b64})")
                        res.setdefault("pairs_failing_in_higher_precision", []).append(line)
                        res.setdefault("pairs_with_wrong_words", []).append(line)
            res["pairs"].append(row)
        nt = int(cp.sum(_ties(x)))
        if nt:
            res.setdefault("columns_on_a_zero_or_tie", {})[name] = nt
    res["tl_vs_fd_worst_dev"] = worst
    res["rounding_limited_pairs"] = sum(1 for r in res["pairs"] if r.get("rounding_limited"))
    res["switch_only_pair_count"] = sum(1 for r in res["pairs"] if r.get("switch_only"))
    res["switch_columns"] = len(switch_cols)
    if classes is not None and switch_cols:
        cl = np.asarray(classes)
        idx = np.array(sorted(switch_cols))
        res["switch_columns_by_class"] = {str(k): int(n) for k, n in zip(*np.unique(cl[idx], return_counts=True))}
    if held_in or disc_out:
        res["held_inputs"] = sorted(held_in)
        res["discrete_outputs"] = sorted(disc_out)
        res["held_pairs"] = sum(1 for r in res["pairs"] if "held" in r)
        # columns where a held input or a discrete output crossed a switch at any size of the ladder: counted
        res["held_switch_columns"] = len(held_cols)
        if classes is not None and held_cols:
            cl = np.asarray(classes)
            idx = np.array(sorted(held_cols))
            res["held_switch_columns_by_class"] = {str(k): int(n)
                                                   for k, n in zip(*np.unique(cl[idx], return_counts=True))}
    if word:
        from .word_gate import word_gates
        res.update(word_gates(run, twin, pre, snap, inputs, outputs, shapes, rng, classes=classes,
                              deep_copy=deep_copy, get=B.get, direction=_dir, ncol=res["columns"]))

    # (b) dot test over the whole derivative pool
    if inputs and outputs:
        v = DerivPool(shapes)
        for name in inputs:
            x = B.get(pre, name)
            v(name)[...] = rng.standard_normal(x.shape) * _dir(x)
        v0 = v.copy()
        w = DerivPool(shapes)
        for o in outputs:
            w(o)[...] = rng.standard_normal(w(o).shape)
        w0 = w.copy()
        t0 = time.perf_counter()
        twin.tl(snap, v)
        cp.cuda.Device().synchronize()
        t_tl = time.perf_counter() - t0
        t0 = time.perf_counter()
        twin.ad(snap, w)
        cp.cuda.Device().synchronize()
        t_ad = time.perf_counter() - t0
        res["dot"] = _dot_forms(lambda x: (twin.tl(snap, x), x)[1], lambda x: (twin.ad(snap, x), x)[1], v0, w0)
        fresh = deep_copy(pre)
        cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        run(fresh)
        t_fw = time.perf_counter() - t0
        res["cost"] = {"forward_s": t_fw, "tl_s": t_tl, "ad_s": t_ad,
                       "trajectory_bytes": int(sum(a.nbytes for a in snap.values() if hasattr(a, "nbytes")))}
    else:
        res["dot"] = {"note": "no active input or output: the slot's outputs depend only on fixed fields"}
    return res


_MONOTONIC_COORD_FIELDS = frozenset({
    "air_pressure", "air_pressure_at_interface", "surface_air_pressure",
    "geopotential", "geopotential_at_interface",
})


def step_gates(step, pre: dict, ctx, *, inputs, sizes=(1e-4, 1e-5, 1e-6, 1e-7), seed=0) -> dict:
    """The whole (or sub-chain) step's gates: one random direction over ``inputs`` (scaled per field), the real
    forward run through ``step.record`` at x +- h v, TL against FD per output field, and the dot test over the whole
    derivative pool.  ``step`` is a :class:`woof.ad.gfs_v17.step.GfsV17StepTwin`."""
    import cupy as cp
    from woof.core.gfs_state import GfsState

    def fwd(pool):
        step.record(GfsState(fields=pool), ctx)
        cp.cuda.Device().synchronize()
        return pool

    t0 = time.perf_counter()
    base = fwd(deep_copy(pre))
    t_fw = time.perf_counter() - t0
    records = step.records
    shapes = dict(step.shapes)
    inputs = [n for n in inputs if B.get(pre, n) is not None]
    outs = []
    for slot, it, snap in records:
        tw = step.twins[slot]
        if tw is not None:
            outs += [o for o in tw.outputs_for(snap) if B.get(base, o) is not None]
    outputs = list(dict.fromkeys(outs))
    rng = HostDraws(cp, seed)
    v = DerivPool(shapes)
    for n in inputs:
        x = B.get(pre, n)
        xf = cp.asarray(x, dtype=cp.float64)
        valid = cp.isfinite(xf) & (cp.abs(xf) < _SENTINEL_ABS) & (xf != 0.0)
        # Keep perturbed forward states inside physical domains: never push exact-zero non-negative
        # fields (snow, sea ice, condensates, inactive-tile roughness/ustar) negative, never cross
        # [0, 1] fraction boundaries, and keep monotonic vertical coordinates ordered.
        if "area_type" in n or n.startswith("flag_") or n.endswith("_mask"):
            v(n)[...] = 0.0
            continue
        mag = cp.where(valid, cp.abs(xf), 0.0)
        if "fraction" in n or "albedo" in n or "emissivity" in n or "cosine_of_" in n:
            margin = cp.minimum(cp.maximum(xf, 0.0), cp.maximum(1.0 - xf, 0.0))
            mag = cp.where(valid & (xf > 0.0) & (xf < 1.0), cp.minimum(mag, 0.5 * margin), 0.0)
        fac = 1.0e-2 if n in _MONOTONIC_COORD_FIELDS else 0.1
        draw = cp.clip(rng.standard_normal(x.shape), -2.5, 2.5)
        v(n)[...] = draw * mag * fac
    v0 = v.copy()
    t0 = time.perf_counter()
    step.tl(v)
    cp.cuda.Device().synchronize()
    t_tl = time.perf_counter() - t0
    res = {"slots": [s for s, _ in step.schedule], "inputs": inputs, "outputs": outputs, "fields": []}
    # the dot test on the base trajectory, before any perturbed forward runs
    w = DerivPool(shapes)
    for o in outputs:
        w(o)[...] = rng.standard_normal(w(o).shape)
    w0 = w.copy()
    t0 = time.perf_counter()
    step.ad(w)
    cp.cuda.Device().synchronize()
    t_ad = time.perf_counter() - t0
    res["dot"] = _dot_forms(step.tl, step.ad, v0, w0)
    base_out = {o: B.get(base, o).copy() for o in outputs}
    fds = {}
    for h in sizes:
        xp, xm = deep_copy(pre), deep_copy(pre)
        for base, dv in v0.items():
            xp[base][...] += h * dv
            xm[base][...] -= h * dv
        fwd(xp)
        fwd(xm)
        fds[h] = {o: ((B.get(xp, o) - B.get(xm, o)) / (2 * h),
                      cp.where(_live(B.get(xp, o), B.get(xm, o)),
                               cp.maximum(cp.abs(B.get(xp, o)), cp.abs(B.get(xm, o))), 0.0))
                  for o in outputs}
    again = fwd(deep_copy(pre))                               # replay of the base forward: must equal it bitwise
    res["replay_differs"] = [o for o in outputs if not bool(cp.array_equal(B.get(again, o), base_out[o], equal_nan=True))]
    worst = 0.0
    for o in outputs:
        t = v(o)
        tt = float(cp.sum(t * t))
        row = {"output": o, "tl_norm": tt ** 0.5, "by_size": []}
        best = None
        for h in sizes:
            fd, ymag = fds[h][o]
            noise = float(cp.sqrt(cp.sum(ymag * ymag))) * EPS / h
            if tt == 0.0:
                row["by_size"].append({"h": h, "tl_zero": True, "fd_norm": float(cp.sqrt(cp.sum(fd * fd)))})
                continue
            ratio = float(cp.sum(fd * t)) / tt
            tol = 1e-6 * cp.maximum(cp.abs(fd), cp.abs(t)) + 64 * EPS * ymag / h + 1e-300
            badp = _cols(cp.abs(fd - t) > tol)
            good = ~badp
            tg, fg = _cols(t) * good, _cols(fd) * good
            tgg = float(cp.sum(tg * tg))
            r_off = float(cp.sum(fg * tg)) / tgg if tgg > 0 else None
            resolved = tt ** 0.5 > 1e6 * noise
            row["by_size"].append({"h": h, "ratio": ratio, "ratio_off_switch": r_off, "resolved": bool(resolved),
                                   "switch_columns": int(cp.sum(cp.any(badp, axis=0)))})
            if resolved and r_off is not None and (best is None or abs(r_off - 1) < best[0]):
                best = (abs(r_off - 1), h, int(cp.sum(cp.any(badp, axis=0))))
        if best is not None:
            row["best"] = {"dev": best[0], "h": best[1], "switch_columns": best[2]}
            worst = max(worst, best[0])
        if best is None:
            # no size judged this field: named, so "worst" is never read as covering it
            moved = [e["h"] for e in row["by_size"] if e.get("fd_norm", 0.0) > 0.0]
            key = "fields_with_no_tangent_where_the_forward_moves" if (tt == 0.0 and moved) else (
                "fields_not_resolved" if tt > 0.0 else None)
            if key:
                res.setdefault(key, []).append(o)
        res["fields"].append(row)
    res["tl_vs_fd_worst_dev"] = worst
    res["cost"] = {"forward_record_s": t_fw, "tl_s": t_tl, "ad_s": t_ad,
                   "trajectory_bytes": int(sum(a.nbytes for _, _, snap in records if snap
                                               for a in snap.values() if hasattr(a, "nbytes")))}
    return res
