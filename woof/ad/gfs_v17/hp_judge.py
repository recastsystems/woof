# SPDX-License-Identifier: Apache-2.0
"""Judge a tangent, word by word, against differences of the forward's own source evaluated in higher precision.

The differences come from a probe (woof.ad.gfs_v17.host_build): centred at two sizes, and one-sided (forward and
backward, second order) at the smaller size.  In binary128 a difference carries no rounding worth the name, so what
is left to tell apart is the forward's own shape at the state:

  agree       the centred difference at the smaller size equals the tangent (within ``bar`` of the larger of the
              two, plus the tangent's own binary64 rounding floor).
  wrong       the tangent differs, the two centred sizes agree with each other (the difference is resolved: it
              carries no truncation at the bar) and the forward and backward slopes agree with each other: the
              forward has ONE slope at the state and the tangent is not it.
  on a tie    as wrong, in a column where the perturbed input sits on a zero or a level tie.  A limiter that
              reads the ratio of two level differences which are both zero at the state answers a perturbation
              with a response that is odd and linear ALONG the direction and not linear IN it: the two slopes
              agree and no difference along one direction can judge the held branch.  Counted, as the slot gate
              counts them; a direction that leaves the tied words alone (``live_words``) judges the same pair
              with no such excuse.
  held side   the tangent differs, the two slopes differ (a kink at the state, or a switch inside the smaller
              step) and the tangent equals one of them: the derivative of the branch the state is on (a clamp the
              state sits on, a snow depth of exactly zero).  Counted.
  corner      the two slopes differ, the tangent is neither, and the two centred sizes agree with each other: a
              clean kink AT the state (its centred difference is the mean of the two slopes at every size) and a
              tangent that is no side of it.  Counted where the input sits on a zero or a tie (``tie_columns``);
              elsewhere it counts against the pair like a wrong word.
  switch      the tangent differs and is no side's slope, and the two centred sizes disagree: a switch or a
              branch point of the forward inside the larger step (a velocity that goes as the square root of a
              trigger a part in 1e7 away curves the forward at any size above that).  No difference at these
              sizes is the slope of the state's branch; counted, never passed as agreement.

THE SIZES MATTER.  A centred difference at 1e-6 still carries truncation of parts in 1e6 where the forward is curved
(convection along the temperature), so with the sizes 1e-6 and 1e-8 most such words read as a switch and a tangent
two parts in 1e6 too large passed on real columns; with JUDGE_SIZES, 1e-8 and 1e-10, the same words are resolved
and that tangent fails.  Binary128 has the digits for it: a difference at 1e-10 of a response of parts in 1e12
still holds twelve of them.

A pair FAILS on its wrong words and its corners off a tie by the slot gate's own rule (woof.ad.gfs_v17.check): one
of them is off by more than WRONG_WORD_BAND while together they carry WRONG_WORD_SHARE of the pair's amplitude, or
together they move the pair's ratio past the bar.  Below both they are counted and listed, never dropped: the
tangent is itself a binary64 computation, and where it forms (d new - d old) / dt it keeps ulp(d old) / dt of a
word, which binary128 shows as parts in 1e3 of words twelve decades under their pair.

THE BREAKAGE THIS PREVENTS: a finite difference of the binary64 forward calling a right tangent wrong (or a wrong one
right) at words whose response the forward keeps in fewer bits than the difference needs.  A tangent that misses a
term is "wrong" at every smooth word it misses, however small the word.
"""
from __future__ import annotations

import numpy as np

EPS = float(np.finfo(np.float64).eps)
#: The two sizes of the centred differences a pair is judged with (the one-sided slopes are taken at the smaller).
JUDGE_SIZES = (1e-8, 1e-10)
#: The slot gate's fail rule for wrong words (woof.ad.gfs_v17.check.WRONG_WORD_BAND / WRONG_WORD_SHARE).
WRONG_WORD_BAND = 0.02
WRONG_WORD_SHARE = 1e-6
#: A gap under this many ulps of the pair's largest tangent word is the tangent's own binary64 rounding.
TANGENT_ROUNDING_ULPS = 16.0


def tangent_floor(tangent) -> float:
    t = np.asarray(tangent, dtype=np.float64)
    return TANGENT_ROUNDING_ULPS * EPS * (float(np.max(np.abs(t))) if t.size else 0.0)


def _near(a, b, bar, floor):
    return np.abs(a - b) <= bar * np.maximum(np.abs(a), np.abs(b)) + floor


def judge_pair(tangent, fine, coarse, forward=None, backward=None, tie_columns=None, *, bar: float = 1e-6,
               floor=None, columns: bool = False):
    """The classes above for one input/output pair.  ``fine`` / ``coarse``: the centred differences at the smaller
    and the larger size; ``forward`` / ``backward``: the one-sided slopes at the smaller size (None: a differing
    word is wrong where the centred sizes agree and a switch where they do not); ``tie_columns``: per column (the
    last axis), where the perturbed input sits on a zero or a tie.  Returns the counts, ``pass`` (the rule above),
    the pair's ratio over the words the forward has one slope at, and up to three examples of the wrong words and
    corners off a tie; with ``columns`` also, per column, where a word is counted and not judged (a switch, a held
    side, a corner or a response on a tie)."""
    t = np.asarray(tangent, dtype=np.float64)
    b = np.asarray(fine, dtype=np.float64).reshape(t.shape)
    a = np.asarray(coarse, dtype=np.float64).reshape(t.shape)
    fl = tangent_floor(t) if floor is None else float(floor)
    agree = _near(b, t, bar, fl)
    conv = _near(a, b, bar, fl)
    differs = ~agree
    tie = np.zeros(t.shape, dtype=bool)
    if tie_columns is not None:
        tie = np.broadcast_to(np.asarray(tie_columns, dtype=bool), t.shape)
    if forward is not None and backward is not None:
        fp = np.asarray(forward, dtype=np.float64).reshape(t.shape)
        fm = np.asarray(backward, dtype=np.float64).reshape(t.shape)
        one_slope = _near(fp, fm, bar, fl)
        side = _near(fp, t, bar, fl) | _near(fm, t, bar, fl)
        smooth = differs & conv & one_slope
        held = differs & ~one_slope & side
        corner = differs & conv & ~one_slope & ~side
    else:
        # no one-sided slopes: the centred sizes alone (a caller that finds a differing word asks for the slopes)
        smooth = differs & conv
        held = np.zeros(t.shape, dtype=bool)
        corner = np.zeros(t.shape, dtype=bool)
    switch = differs & ~smooth & ~held & ~corner
    on_tie = smooth & tie
    wrong = smooth & ~tie
    corner_off = corner & ~tie
    cand = wrong | corner_off
    big = np.maximum(np.abs(b), np.abs(t))
    tt = float(np.sum(t * t))
    out = {"words": int(t.size), "words_moving": int(np.sum(big > 0)), "agree": int(np.sum(agree)),
           "switch_inside_the_larger_step": int(np.sum(switch)), "held_side_at_the_state": int(np.sum(held)),
           "corner_on_a_zero_or_tie": int(np.sum(corner & tie)), "smooth_along_the_direction_on_a_tie":
           int(np.sum(on_tie)), "corner_off_a_tie": int(np.sum(corner_off)), "wrong": int(np.sum(wrong)),
           "differs": int(np.sum(differs)), "pass": True}
    if tt > 0:
        out["ratio"] = float(np.sum(b * t)) / tt
        smooth = agree | wrong
        ts = float(np.sum(np.where(smooth, t * t, 0.0)))
        if ts > 0:
            out["ratio_over_smooth_words"] = float(np.sum(np.where(smooth, b * t, 0.0))) / ts
    if np.any(cand):
        rel = np.where(cand, np.abs(b - t) / np.maximum(big, 1e-300), 0.0)
        worst = float(np.max(rel))
        amp = max(tt, float(np.sum(np.where(cand, b, t) ** 2)))
        share = (max(float(np.sum(np.where(cand, t * t, 0.0))), float(np.sum(np.where(cand, b * b, 0.0)))) / amp) ** 0.5             if amp > 0 else 1.0
        shift = abs(float(np.sum(np.where(cand, (b - t) * t, 0.0)))) / tt if tt > 0 else None
        fails = (worst > WRONG_WORD_BAND and share >= WRONG_WORD_SHARE) or (shift is not None and shift > bar)
        out.update({"worst_relative_gap": worst, "share_of_the_pair": share, "ratio_shift": shift,
                    "pass": not fails})
        flat = np.argsort(-rel.ravel())[:3]
        out["examples"] = [{"index": [int(i) for i in np.unravel_index(int(j), t.shape)],
                            "tangent": float(t.ravel()[j]), "difference": float(b.ravel()[j]),
                            "difference_coarser": float(a.ravel()[j])} for j in flat.tolist() if cand.ravel()[j]]
    if columns:
        counted = switch | held | corner | on_tie
        return out, np.any(counted.reshape(-1, t.shape[-1]) if t.ndim > 1 else counted.reshape(1, -1), axis=0)
    return out


#: Words closer to zero, or to a neighbouring level, than this share of the field's scale are tied (the slot
#: gate's _NEAR_TIE).
NEAR_TIE = 1e-10


def live_words(x, scale) -> np.ndarray:
    """The words of an input a direction may move without touching a zero or a level tie: not within NEAR_TIE of
    the field's ``scale`` of zero, not exactly 1 (a fraction on its bound), and not that close to either neighbour
    along any axis but the last (the column's).  ``scale``: a number, or an array that broadcasts against ``x`` (a
    scale per tracer).  The complement, column by column, is what the slot gate calls a column on a zero or a tie."""
    x = np.asarray(x, dtype=np.float64)
    near = NEAR_TIE * np.asarray(scale, dtype=np.float64)
    ok = np.isfinite(x) & (np.abs(x) < 1.0e20) & (np.abs(x) > near) & (x != 1)
    for ax in range(x.ndim - 1):
        if x.shape[ax] > 1:
            close = np.abs(np.diff(x, axis=ax)) <= (near if np.ndim(near) == 0 or near.shape[ax] == 1 else
                                                    np.maximum(np.take(near, np.arange(1, x.shape[ax]), axis=ax),
                                                               np.take(near, np.arange(x.shape[ax] - 1), axis=ax)))
            pad = [(0, 0)] * x.ndim
            pad[ax] = (1, 0)
            up = np.pad(close, pad)                 # word k is close to word k - 1
            pad[ax] = (0, 1)
            dn = np.pad(close, pad)                 # word k is close to word k + 1
            ok &= ~up & ~dn
    return ok
