"""The Simplified Arakawa-Schubert schemes keep the water and the heat of their column (findings SA1 and WB4).

KIAPS SAS (``cu_physics = 14``), GFS 2015 (94), old GFS (95), YSU's New SAS (96) and NCEP's shallow convection
(``shcu_physics = 4``) are one family: a plume climbs, rains, and gives air to its surroundings on the way.

WHAT THEIR OWN EQUATIONS LEFT OUT (SA1).  In layer k, with mass flux eta, mixing e in and d out over dz, a plume's water is

    (1 + d/2) q'(k) = (1 - d/2) q(k-1) + e (qo(k) + qo(k-1))/2,        rain and detrained condensate then leave: q'(k) -> q(k)

so the air it gave up in layer k held (q'(k) + q(k-1))/2.  The schemes hand the environment (q(k) + q(k-1))/2, the plume
*after* the condensate has gone: half of every layer's condensate, times the air detrained there, is lost.  The deep
schemes' downdraft has the same step, its evaporated rain p(k) = etad(k) (q'(k) - qs(k)) against an environment that
receives (qs(k) + qs(k-1))/2; it works p(k) out with the mass flux of the layer above, and it starts at its top with the
environment's own air and hands back saturated air.  On 27,308 real columns of a 120 km globe the columns lost 6 % (New
SAS), 4 to 5 % (GFS 2015) and 10 % (NCEP shallow) more water than they rained.  NOAA's later GFS code writes the
updraft's and the downdraft's water before the condensate leaves (module_cu_scalesas.F, ``qrcko`` and ``qcdo``).  The old
GFS scheme (95) detrains nothing below its top and closes.

The ice a cloud's top leaves in the air came without its heat of fusion in all five: the microphysics takes that heat out
of the air when the ice melts.  The layer that gets the ice is warmed by it.  Where the microphysics carries no ice the
condensate stays liquid instead of being dropped.

WHOSE LAYERS (WB4).  Every scheme here weighs a layer as ``p dz/(R T)``: the dry-air density at the full pressure, 0.6 of
the layer's vapour above the moist air's mass.  What it takes from that mass has to reach the model's: heat and wind on
the moist air, water on the dry air (:func:`to_model_layers`).  GFS 2015 and old GFS work on specific humidity and return
the change of ``q/(1-q)``, the others work on the mixing ratio itself.

The closed statements stand in the kernels under a bit of an integer they already take, so there is one compiled text.
"""
from __future__ import annotations

import numpy as np

#: The bit of ``ncloud`` (sas.cu, nsas.cu, shcu_nscv.cu), ``shalconv`` (gfs_sas.cu) or ``flags`` (cu_osas.cu) that turns
#: the closed statements on, and the bit that keeps detrained condensate liquid.
CLOSED = 16
CLOSED_NO_ICE = 32

#: cu_physics -> the gas constant its layer mass is formed with.
LAYER_GAS_CONSTANT = {14: 287.0, 94: 287.05, 95: 287.05, 96: 287.0}
#: The schemes that work on specific humidity and hand back the change of q/(1-q).
SPECIFIC_HUMIDITY_SCHEMES = (94, 95)


def condensate_classes(ncloud: int, closed: bool, has_ice: bool) -> int:
    """The scheme's condensate classes with the closed budget's bit; cloud water alone where the state has no ice."""
    if not closed:
        return int(ncloud)
    return (int(ncloud) if has_ice else min(int(ncloud), 1)) | CLOSED


def option_word(word: int, closed: bool, has_ice: bool) -> int:
    """An option word of a kernel that always splits its condensate, with the closed budget's bits."""
    if not closed:
        return int(word)
    return int(word) | CLOSED | (0 if has_ice else CLOSED_NO_ICE)


def to_model_layers(atmosphere, *, gas_constant, rtheta, rqv, rqc, rqi, ru, rv, change_of_ratio_over=None):
    """A scheme's rates, per unit of its own layer mass, as rates of the model's variables.

    ``change_of_ratio_over`` is the seconds the scheme formed its change over where its vapour is the change of q/(1-q):
    a specific humidity change dq there is R/((1+r)(1+r+R)) for a ratio change R, and dq (1+r) is the model's.
    """
    one = np.float32(1.0)
    own = atmosphere["pressure"] / (np.float32(gas_constant) * atmosphere["temperature"] * atmosphere["rho"])
    frame = atmosphere["qv"] + one
    water = own * frame
    if change_of_ratio_over is None:
        rqv = rqv * water
    else:
        rqv = rqv * own / (frame + rqv * np.float32(change_of_ratio_over))
    scaled = lambda rate, factor: None if rate is None else rate * factor
    return (rtheta * own, rqv, scaled(rqc, water), scaled(rqi, water), scaled(ru, own), scaled(rv, own))
