"""Which form of a WRF-Chem process a launch takes: WRF's own, or the one with its fault repaired.

Strict numerics and a run with the regional adjoint attached keep WRF's words,
the first by its promise and the second because the derivative kernels were
taken from them.  Every other run takes the repaired form.
"""
from __future__ import annotations


def wrf_form() -> bool:
    """Whether this launch keeps WRF-Chem's own form."""
    from woof.core import regional_speed

    return regional_speed.strict_requested() or regional_speed._adjoint_attached()


def chem_kernel(name: str, func: str, repaired: str):
    """``func`` of ``kernels/<name>.cu``, compiled with ``repaired`` defined unless WRF's form holds."""
    from woof.core.kernels import get_kernel, get_kernel_int_defines

    if wrf_form():
        return get_kernel(name, func)
    return get_kernel_int_defines(name, func, ((repaired, 1),))
