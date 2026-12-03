# SPDX-License-Identifier: Apache-2.0
"""Tangent against centred finite differences on a ladder of sizes, column by column (the house T2/T5 reading).

For one input direction: F(h) = (f(x + h dx) - f(x - h dx)) / 2h at every size of LADDER.  For each output and
column, the pair of neighbouring sizes whose finite differences agree best gives the column's finite difference
(the linear range: above it truncation, below it rounding) and its self-consistency.  A column whose finite
difference cannot be made self-consistent to SELF_TOL at any pair is "on a switch" for this input and output (a branch of
the trajectory flips inside +-h at every size where rounding is small: not judgeable, adjoint guide
five-tests.md), and so is a column whose one-sided differences disagree by an amount that does not shrink with
the size (a kink sitting on the trajectory, e.g. max(0, x) at x = 0); both are counted and reported, never
folded into the ratio.  On the other columns the tangent is
compared with that finite difference: ratio <F, T> / <T, T> per output, and the worst column's relative error.
"""
from __future__ import annotations

import numpy as np

LADDER = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-6, 1e-7)
#: a column's tangent change at the largest size below this share of the output's own magnitude there cannot be
#: resolved by a binary64 finite difference of the forward: such columns are counted as "unresolved", not judged
RESOLVE = 1e-12
SELF_TOL = 1e-6
SCALE_FLOOR = 1e-6


def compare(fwd, x, name, dx, tan, outputs, ncol, ladder=LADDER, y0=None):
    """``fwd(dict) -> {output: array (..., ncol)}``; ``tan`` the tangent outputs for direction ``dx`` of input ``name``."""
    import cupy as cp
    if y0 is None:
        y0 = fwd(x)
    F, A = [], []
    for h in ladder:
        xp = dict(x); xm = dict(x)
        xp[name] = x[name] + h * dx
        xm[name] = x[name] - h * dx
        fp, fm = fwd(xp), fwd(xm)
        F.append({o: ((fp[o] - fm[o]) / (2 * h)).reshape(-1, ncol) for o in outputs})
        # one-sided asymmetry: O(h) on a smooth branch, constant at a kink sitting on the trajectory
        A.append({o: ((fp[o] - y0[o]) - (y0[o] - fm[o])).reshape(-1, ncol) / h for o in outputs})
    switch = cp.zeros(ncol, dtype=bool)
    unresolved = {}
    best = {}
    for o in outputs:
        T = tan[o].reshape(-1, ncol)
        g = max(float(cp.max(cp.abs(T))), max(float(cp.max(cp.abs(f[o]))) for f in F), 1e-300)
        sc = cp.maximum(cp.max(cp.abs(T), axis=0), SCALE_FLOOR * g)
        d = cp.stack([cp.max(cp.abs(F[i][o] - F[i + 1][o]), axis=0) / sc for i in range(len(ladder) - 1)])
        i_best = cp.argmin(d, axis=0)
        selfc = cp.min(d, axis=0)
        stackF = cp.stack([0.5 * (F[i][o] + F[i + 1][o]) for i in range(len(ladder) - 1)])      # (pairs, lev, col)
        Fb = cp.take_along_axis(stackF, i_best[None, None, :].repeat(stackF.shape[1], axis=1), axis=0)[0]
        ymag = cp.max(cp.abs(y0[o].reshape(-1, ncol)), axis=0)
        unres = cp.max(cp.abs(T), axis=0) * ladder[0] * float(cp.max(cp.abs(dx))) < RESOLVE * ymag
        unresolved[o] = unres
        asym = cp.stack([cp.max(cp.abs(a[o]), axis=0) / sc for a in A])                       # (sizes, col)
        a_hi = cp.take_along_axis(asym, i_best[None, :], axis=0)[0]
        a_lo = cp.take_along_axis(asym, (i_best + 1)[None, :], axis=0)[0]
        kink = (a_hi > 1e-4) & (a_lo > 0.5 * a_hi)
        sw_o = ((selfc > SELF_TOL) | kink) & ~unres
        switch |= sw_o
        best[o] = (Fb, T, sc, i_best, sw_o)
    per = {}
    worst = 0.0
    for o in outputs:
        Fb, T, sc, i_best, sw_o = best[o]
        ko = ~sw_o & ~unresolved[o]
        Tk, Fk = T[:, ko], Fb[:, ko]
        tt, ff = float(cp.sum(Tk * Tk)), float(cp.sum(Fk * Fk))
        if (tt == 0.0 and ff == 0.0) or int(ko.sum()) == 0:
            per[str(o)] = {"ratio": None, "note": "no dependence the forward resolves in binary64",
                           "unresolved_columns": int(unresolved[o].sum()), "switch_columns": int(sw_o.sum())}
            continue
        r = float(cp.sum(Fk * Tk)) / tt if tt > 0 else float("inf")
        colerr = cp.max(cp.abs(Fk - Tk), axis=0) / sc[ko]
        sizes = cp.asnumpy(i_best[ko])
        per[str(o)] = {"ratio": r, "columns_judged": int(ko.sum()), "switch_columns": int(sw_o.sum()),
                       "unresolved_columns": int(unresolved[o].sum()),
                       "worst_column_rel_error": float(cp.max(colerr)) if colerr.size else 0.0,
                       "p99_column_rel_error": float(cp.percentile(colerr, 99)) if colerr.size else 0.0,
                       "linear_range_sizes_used": {f"{ladder[i]:.0e}/{ladder[i + 1]:.0e}": int((sizes == i).sum())
                                                   for i in range(len(ladder) - 1) if (sizes == i).any()}}
        worst = max(worst, abs(r - 1.0))
    return per, cp.asnumpy(switch), worst
