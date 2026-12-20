# SPDX-License-Identifier: Apache-2.0
"""Where a right gfs_v17 gradient stops holding at the size of an edit: the columns of the first step's physics.

GFS v17's physics works column by column, and a few columns can answer a 1 K change by much less than in proportion.
On a 120 km window (19 Dec 2026) the forward gave 0.90 of the gradient's prediction, and 25 of 40,962 columns of the
first step carried 95 % of what was missing there.

The share of one column is read from the tendencies the first step's physics hands the dynamics, weighted by their own
adjoint (kept from the reverse sweep): what a 1 K change gives them, in binary32, less what a 1e-5 K change gives them in
binary64, where the physics is linear.  Four runs of one step.  A window's later steps are not looked at.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, Mapping

import numpy as np

#: the columns named are the fewest that carry this much of the first step's miss
CARRY = 0.9
#: and are named only when they are at most this share of the mesh; a miss spread wider is no few columns' doing
FEW = 0.005
#: the change (K at the pattern's peak) at which the physics is taken to be linear: alone in quadruple precision the worst columns
#: of that window met their derivative below 0.1 to 0.00001 K
LINEAR_K = 1.0e-5


def _host(v: Any) -> np.ndarray:
    return np.asarray(v.get() if hasattr(v, "get") else v, np.float64).copy()


@contextmanager
def first_tendency_adjoint(run):
    """Keeps, through one reverse sweep of ``run``'s window, the adjoint of the tendencies the first step's physics hands
    the dynamics: {name: (levels, columns)} on the host, empty when the run has no window."""
    op = getattr(getattr(run, "window", None), "physics_op", None)
    kept: dict[str, np.ndarray] = {}
    if op is None:
        yield kept
        return
    real = op.ad_step

    def ad_step(k, atend, *a, **kw):
        if int(k) == 0:
            kept.update({n: _host(v) for n, v in atend.items()})
        return real(k, atend, *a, **kw)
    op.ad_step = ad_step
    try:
        yield kept
    finally:
        del op.ad_step


def first_tendencies(run, d: Mapping[str, Any], h: float) -> dict[str, np.ndarray]:
    """The tendencies the first step's physics hands the dynamics from x0 + h d, in the run's comparison precision."""
    op, got = run.window.physics_op, {}
    real = op.forward_step

    def forward_step(k, *a, **kw):
        out = real(k, *a, **kw)
        if int(k) == 0:
            got.update({n: _host(v) for n, v in out.items()})
        return out
    x = dict(run.window.x0)
    x.update(run.start_of(d, h))
    op.forward_step = forward_step
    try:
        (run.f64_shadow() if run.check_precision == "f64" else run.window).forward_from(x, 1)
    finally:
        del op.forward_step
    return got


def column_miss(atend: Mapping[str, np.ndarray], large: Mapping[str, np.ndarray], small: Mapping[str, np.ndarray]) -> np.ndarray:
    """Each column's share of the miss, in the units of the gradient's prediction: the adjoint times (the response to the
    large change less the response to the small one)."""
    total = None
    for name, a in atend.items():
        if name not in large or name not in small:
            continue
        t = np.asarray(a) * (np.asarray(large[name]) - np.asarray(small[name]))
        t = t.reshape(-1, t.shape[-1]).sum(axis=0)
        total = t if total is None else total + t
    return np.zeros(0) if total is None else total


def few_columns(miss: np.ndarray) -> np.ndarray:
    """The fewest columns that carry CARRY of the whole miss, largest first; none when they are more than FEW of the mesh."""
    whole = float(np.sum(miss))
    if miss.size == 0 or not math.isfinite(whole) or whole == 0.0:
        return np.zeros(0, int)
    order = np.argsort(-np.sign(whole) * miss)
    n = int(np.searchsorted(np.cumsum(np.sign(whole) * miss[order]), CARRY * abs(whole))) + 1
    return order[:n] if n <= max(1, int(FEW * miss.size)) else np.zeros(0, int)


def where_it_bends(run, way: Mapping[str, Any], atend: Mapping[str, np.ndarray], in_binary64, *, size: float = 1.0) -> dict:
    """Which columns of the first step carry the miss at ``size`` K along ``way`` ({"d", "slope"}): their number and
    indices, their part of the miss and the first step's, both as a share of the prediction."""
    def response(h):
        up, down = (first_tendencies(run, way["d"], s * h) for s in (1.0, -1.0))
        return {n: (up[n] - down[n]) / (2.0 * h) for n in up}
    large = response(size)
    with in_binary64(run):
        small = response(LINEAR_K)
    miss = column_miss(atend, large, small) / float(way["slope"])
    few = few_columns(miss)
    return {"first_step_miss": float(miss.sum()) if miss.size else None, "of_columns": int(miss.size),
            "columns": [int(c) for c in few], "their_miss": float(miss[few].sum()) if few.size else None}


def without_columns(d: Mapping[str, Any], columns) -> dict[str, np.ndarray]:
    """The direction ``d`` with its temperature left alone in ``columns``."""
    out = {k: np.array(v, np.float64) for k, v in d.items()}
    out["rho_theta"][..., np.asarray(columns, int)] = 0.0
    return out
