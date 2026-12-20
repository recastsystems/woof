"""Radar reflectivity of wet ice for P3 (``p3_wet_ice_refl = 1``).

Experimental, opt-in, off by default, and output only: the forecast's mass,
number, temperature and wind are the same byte for byte.  P3's reflectivity
takes all ice as dry.  With this switch a smooth operator diagnoses, from the
heat a particle of P3's own mean size gains or loses at its surface, how much
liquid it holds while it melts or grows wet, and raises the ice part of
REFL_10CM for it: up to 6.5 dB, the gain of the same mass as a water drop
(kernels/p3_wet_ice.cu gives the equations and the papers).  Where the ice is
dry the values are P3's own.

It changes REFL_10CM and the fields made from it (composite and 1 km
reflectivity, REFD_MAX).  The stand-alone function
woof.core.p3_device.reflectivity keeps P3's dry form.

Refused by name: any microphysics but P3, the two-category forms
(``mp_physics`` 52: their reflectivity is written as one sum, and a liquid
fraction belongs to one category), and the CPU reference backend.
"""
from __future__ import annotations

import numpy as np

_BLOCK = 256
LABEL = ("experimental: REFL_10CM counts the liquid on melting and wet-growing "
         "ice; the forecast state is unchanged")


def validate(cfg) -> None:
    """Refuse a configuration whose reflectivity this operator cannot read."""
    from woof.config import p3_variant
    from woof.config import ConfigurationRefused
    from woof.explain import warn

    value = cfg.p3_wet_ice_refl
    if type(value) is not int or value not in (0, 1):
        raise ConfigurationRefused(
            f"p3_wet_ice_refl={value!r} must be 0 (off) or 1 (on)")
    if not value:
        return
    variant = p3_variant(cfg.mp_physics)
    if variant is None:
        raise ConfigurationRefused(
            "p3_wet_ice_refl=1 requires mp_physics=50 or mp_physics=51 or "
            "mp_physics=53 (P3): it reads P3's ice size, density and fall "
            "speed, which "
            f"mp_physics={cfg.mp_physics} does not carry")
    if variant.n_cat != 1:
        raise ConfigurationRefused(
            f"p3_wet_ice_refl=1 with mp_physics={cfg.mp_physics}: the "
            "two-category reflectivity is one sum over both categories, and the "
            "liquid each holds cannot be applied to its own part; use 50, 51 or 53")
    if cfg.p3_backend == "reference":
        raise ConfigurationRefused(
            "p3_wet_ice_refl=1 runs on the card; p3_backend='reference' keeps "
            "P3's fields on the host")
    warn("p3_wet_ice_refl=1: " + LABEL, once=True)


def wet_ice_reflectivity(*, theta, p, qv, qc, qr, nr, qi, di, rhoi, vi, zdry,
                         zwet, fw) -> None:
    """Fill ``zwet`` (dBZ) and ``fw`` (liquid fraction) from P3's fields."""
    from woof.core.kernels import get_kernel

    n = int(zdry.size)
    get_kernel("p3_wet_ice", "p3_wet_ice_reflectivity")(
        ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,),
        (theta, p, qv, qc, qr, nr, qi, di, rhoi, vi, zdry, zwet, fw, np.int32(n)))


def after_p3(state, theta, diag):
    """The reflectivity P3's adapter hands to the output, wet ice counted."""
    shape = diag["zdbz"].shape
    zwet = state.scratch(shape, "p3_zwet")
    fw = state.scratch(shape, "p3_fw")
    wet_ice_reflectivity(
        theta=theta, p=state.p, qv=state.qv, qc=state.qc, qr=state.qr, nr=state.nr,
        qi=state.qi, di=diag["di"], rhoi=diag["rhopo"], vi=diag["vmi"],
        zdry=diag["zdbz"], zwet=zwet, fw=fw)
    diag["zdbz"][...] = zwet
    return diag["zdbz"]
