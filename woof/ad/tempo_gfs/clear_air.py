# SPDX-License-Identifier: Apache-2.0
"""The derivative of a TEMPO call to a condensate that is absent, or there as a trace, taken at a small stated amount.

THE BREAKAGE THIS PREVENTS: TEMPO sets a mixing ratio at or below 1e-12 kg/kg to zero before it does anything, so its own
derivative at zero cloud, rain, ice, snow or graupel is zero, and a gradient could never ask for cloud where the forecast has
none.  0.3 g/kg of cloud water put into 2,005 clear cells evaporates and cools them by 0.73 K in one 100 s call; the
derivative said 0.  The tangent and the adjoint lost it alike, so no transpose test showed it.

An absent amount can only rise, so the derivative that answers for it is the one from above.  It is read at a small stated
amount (:func:`amounts`: 1e-6 kg/kg of cloud water, 1e-5 of ice, 3e-5 of rain, snow and graupel), and not at the first
amount above 1e-12, where the slope is that of a trace and holds for changes of a trace only.

Cloud water and rain are read in one sweep, and ice, snow and graupel in another.  Read in one sweep with 1e-6 kg/kg of all
five in place, rain below 0 C froze onto the ice, snow and graupel that are not there, so the derivative said a warming by
the heat of freezing where the forecast evaporates the rain and cools; above 0 C it read the slope of a trace.  Real columns of
a 3 km storm with their condensate taken out, at six temperatures and moistures, lowest 20 levels, one 20 s call; change of
the temperature of the cells, K for each g/kg added (0.03 and 0.3 g/kg put in):

===========  ============  =================  ==================  ====
condensate   cells, C      forecast           one sweep at 1e-6   now
===========  ============  =================  ==================  ====
rain         -20 to -10    -0.051, -0.051     +0.306              -0.051
rain         -5 to 0       -0.077, -0.076     +0.328              -0.077
rain         3 to 7        -0.122, -0.121     -0.043              -0.122
rain         above 17      -0.261, -0.260     -0.300              -0.261
snow         -5 to 0       -0.096, -0.066     -0.145              -0.079
snow         3 to 7        -0.176, -0.114     -0.231              -0.131
graupel      -5 to 0       -0.020, -0.012     -0.034              -0.015
graupel      3 to 7        -0.036, -0.021     -0.257              -0.027
ice          -10 to -5     -2.80, -1.88       -2.82               -2.82
cloud water  7 to 17       -2.30, -2.16       -2.31               -2.31
===========  ============  =================  ==================  ====

A cell that holds a trace, less than 1e-6 kg/kg, is read at those amounts too.  Its own slope is that of a trace: what a trace
of rain evaporates goes with a small power of it, so the slope to it grows without bound as it goes to nothing.  In the storm's
own columns, cells with rain of 1e-12 to 1e-6 kg/kg: the forecast warms by 0.021 to 0.027 K for each g/kg of rain added; read
with all five at 1e-6 the derivative said -0.026, now +0.014.  The number of drops or crystals in the cell is left as it is.
What stays: rain put into cells of a storm that hold none but have much snow beside it (above 0.1 g/kg, just below 0 C) can
turn that snow to graupel at once, a jump no derivative sees; over all such cells of the storm the forecast warmed by 0.047 K
for each g/kg and the derivative says a cooling of 0.025.

Rain put into clear air colder than about -20 C is not answered for.  The forecast freezes it there by a table (tpg_qrfz,
tpi_qrfz) that is read by the number of a bin, and a bin's number has no slope, so the derivative holds the evaporation and not
the heat of freezing.  Built columns, clear cells, one 20 s call, K for each g/kg (0.03 g/kg put in): -37 to -35 C forecast +0.300,
derivative -0.050; -30 to -25 C +0.214 and -0.082; -25 to -20 C -0.019 and -0.104; -20 to -15 C -0.130 and -0.131, and
the two agree in every warmer band.  It was so before these sweeps as well (-0.046, -0.078, -0.103).

These are two more sweeps of the same twin on the same columns with those amounts in the cells that hold less, read for those
inputs alone.  Every other column of the derivative stays the one at the forecast's own state, the tangent and the adjoint
read the same sweeps and so stay each other's transpose, and the forward is not touched.
"""
from __future__ import annotations

import math

#: the mixing ratios of condensate, and the amount (kg/kg) at or below which TEMPO sets one to zero (its R1)
CONDENSATE = ("qc", "qr", "qi", "qs", "qg")
TRACE_AMOUNT = 1.0e-12
#: a cell that holds less than this (kg/kg) of a condensate is read at its amount: a thousandth of a gram in a kilogram
CLEAR_AIR_AMOUNT = 1.0e-6
#: the amount each condensate is read at, over CLEAR_AIR_AMOUNT
TIMES = {"qc": 1.0, "qr": 30.0, "qi": 10.0, "qs": 30.0, "qg": 30.0}
#: the condensates put in and read together, a sweep each: rain beside no ice, snow or graupel that is not there
SWEEPS = (("qc", "qr"), ("qi", "qs", "qg"))


def checked_amount(amount) -> float:
    """``amount`` as a float: 0 (the twin's own zero at zero) or an amount TEMPO keeps."""
    value = float(amount)
    if not math.isfinite(value) or value < 0.0 or 0.0 < value <= TRACE_AMOUNT:
        raise ValueError(f"clear_air_amount must be 0 (the twin's own zero) or above {TRACE_AMOUNT:g} kg/kg, "
                         f"not {amount!r}")
    return value


def amounts(amount: float) -> dict:
    """The amount (kg/kg) each condensate is read at, for ``amount`` of cloud water."""
    return {k: TIMES[k] * amount for k in CONDENSATE}


def derivative(xp, sweep, f: dict, x: dict, adjoint: bool, amount: float) -> dict:
    """``sweep(f, x, adjoint)`` (one TEMPO call's tangent, or its adjoint, at the packed fields ``f``) with the
    derivative to each condensate taken at its amount (:func:`amounts`) in the cells that hold less than ``amount``, a sweep
    for each group of :data:`SWEEPS`.  ``amount`` 0 is ``sweep`` alone."""
    if amount <= 0.0:
        return sweep(f, x, adjoint)
    at = {k: f[k].dtype.type(q) for k, q in amounts(amount).items()}
    small = {k: f[k] < f[k].dtype.type(amount) for k in CONDENSATE}

    def some(group):
        return {**f, **{k: xp.where(small[k], at[k], f[k]) for k in group}}
    if adjoint:
        out = dict(sweep(f, x, True))
        for group in SWEEPS:
            above = sweep(some(group), x, True)
            out.update({k: xp.where(small[k], above[k], out[k]) for k in group})
        return out
    zero = xp.zeros_like(x["t"])
    added = {k: xp.where(small[k], x[k], zero) for k in CONDENSATE}
    out = sweep(f, {**x, **{k: xp.where(small[k], zero, x[k]) for k in CONDENSATE}}, False)
    for group in SWEEPS:
        if any(bool((added[k] != 0).any()) for k in group):
            above = sweep(some(group), {**{k: zero for k in x if k != "sfc"}, **{k: added[k] for k in group}}, False)
            out = {k: ({s: v[s] + above[k][s] for s in v} if k == "sfc" else v + above[k]) for k, v in out.items()}
    return out
