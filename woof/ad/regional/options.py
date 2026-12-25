# SPDX-License-Identifier: Apache-2.0
"""Optional changes to the regional adjoint's derivative (experimental; ``Adjoint`` takes none unless asked).

With the defaults (``Regularisation()``) the adjoint is the exact derivative
of the engine's step as docs/adjoint.md describes it, and nothing here
changes a number.  Each option below changes the derivative the adjoint
computes, never the forward: the engine's own kernels run the forecast that
is recorded, byte for byte as with nothing attached, whatever is set here.

``diff6_limiter_width`` (float, default 0.0, off)
    The monotonic 6th-order filter (``diff_6th_opt=2``) drops a face's flux
    when it would run up the local gradient.  The exact derivative keeps that
    drop pattern as it is at the base state (weight 0 for a dropped face).
    With a width w > 0 a dropped face is given the derivative weight
    exp((df*g)/(g*g*w)) instead (df the flux, g the gradient across the face),
    which is 1 at the switch and tends to 0 far up the gradient; as w grows the
    derivative tends to that of the unlimited filter.  The tangent-linear and
    the adjoint use the same weights, so they stay each other's transpose (the
    per-kernel dot test checks it).  It is then the derivative of a smoothed
    filter, not of the engine's.
``cloud_fraction`` ("live" default, or "held")
    "held" is an approximation: the sensitivity of radiation to cloud fraction
    is omitted.  The radiation's cloud fraction (``rrtmgp.cal_cldfra1``) gets no
    derivative, and the in-cloud water paths are differentiated with cloud
    fraction fixed at the forecast's.  "live" (the default) differentiates both.
``trace_ice`` (kg/kg, float, default 0.0, off; ``woof sensitivity`` takes 1e-6 with Thompson)
    Thompson gives ice that arrives without a number 5-micron crystals: 1.8e14
    crystals a kilogram, up to 999e3 a cubic metre.  Where a cell holds a trace
    of ice the exact derivative to it is therefore that of its number, and a
    window that crosses many such cells multiplies it: 1e-9 kg/kg of ice moves
    the tendencies in proportion, 1e-6 kg/kg moves them 10 to 50 times less
    than that.  With an amount Q > 0 the derivative of the frozen process
    network (``thompson_frozen_vapor_cloud_network``) to cloud ice is taken,
    where the cell holds less than Q, at Q instead of at the trace.  Every
    other input keeps the derivative at the forecast's own state, the
    tangent-linear and the adjoint read the same two points, so they stay each
    other's transpose, and cells with Q or more are untouched.  It is then the
    derivative of the response to a change of about Q, not of the engine's
    step.  Regularised derivatives of condensation and ice processes of this
    kind are standard in variational assimilation (Mahfouf 1999; Janiskova et
    al. 1999; Laroche et al. 2002; Fillion and Mahfouf 2003).

Python::

    from woof.ad.regional import Adjoint, Regularisation
    adj = Adjoint(state, cfg, regularisation=Regularisation(diff6_limiter_width=2.0))

Command line: ``--diff6-limiter-width W``, ``--cloud-fraction held`` and ``--trace-ice Q`` on
``woof adjoint-test CASE`` and ``woof sensitivity CASE``.
"""
from __future__ import annotations

import contextlib
import dataclasses
import math

__all__ = ["Regularisation", "CLOUD_FRACTION_MODES", "TRACE_ICE", "current", "sensitivity_default", "use"]

CLOUD_FRACTION_MODES = ("live", "held")
#: the amount of cloud ice (kg/kg) ``woof sensitivity`` takes Thompson's derivative to a trace of ice at
TRACE_ICE = 1e-6


@dataclasses.dataclass(frozen=True)
class Regularisation:
    """Derivative-only options of the regional adjoint; the defaults are the exact derivative."""

    diff6_limiter_width: float = 0.0
    cloud_fraction: str = "live"
    trace_ice: float = 0.0

    def __post_init__(self):
        w = float(self.diff6_limiter_width)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"diff6_limiter_width must be a finite number >= 0 (0 is off), not {w!r}")
        object.__setattr__(self, "diff6_limiter_width", w)
        if self.cloud_fraction not in CLOUD_FRACTION_MODES:
            raise ValueError(f"cloud_fraction must be one of {CLOUD_FRACTION_MODES}, not {self.cloud_fraction!r}")
        q = float(self.trace_ice)
        if not math.isfinite(q) or q < 0.0:
            raise ValueError(f"trace_ice must be a finite amount in kg/kg >= 0 (0 is off), not {q!r}")
        object.__setattr__(self, "trace_ice", q)

    @property
    def active(self) -> bool:
        """True when any option changes the derivative from the exact one."""
        return self.diff6_limiter_width > 0.0 or self.cloud_fraction != "live" or self.trace_ice > 0.0

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def sensitivity_default(regularisation, cfg) -> Regularisation:
    """What ``woof sensitivity`` runs when ``--trace-ice`` is not given: ``TRACE_ICE`` with Thompson (``mp_physics = 8``).

    THE BREAKAGE THIS PREVENTS: over 75 steps of a real 3 km storm domain the exact derivative said the wind would rise
    by 4.4 where the forecast's fell by 7.7, and over 150 steps it said 6.1e10 for a change of 408, both through traces
    of ice.  ``Adjoint`` itself and ``woof adjoint-test`` keep the exact derivative.
    """
    regularisation = regularisation or Regularisation()
    if int(getattr(cfg, "mp_physics", 0) or 0) != 8:
        return regularisation
    return dataclasses.replace(regularisation, trace_ice=TRACE_ICE)


_DEFAULT = Regularisation()
_CURRENT = [_DEFAULT]


def current() -> Regularisation:
    """The options the handlers read while a window is recorded or reversed."""
    return _CURRENT[0]


@contextlib.contextmanager
def use(reg: Regularisation | None):
    """Put ``reg`` (None: the defaults) in force for the body; the previous options come back after."""
    prev = _CURRENT[0]
    _CURRENT[0] = reg if reg is not None else _DEFAULT
    try:
        yield _CURRENT[0]
    finally:
        _CURRENT[0] = prev
