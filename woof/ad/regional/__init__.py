# SPDX-License-Identifier: Apache-2.0
"""Tangent-linear and adjoint of the WOOF-ArWen regional engine, for one physics suite.

Supported suite (anything else is refused, naming the option): Thompson
microphysics, YSU boundary layer, revised MM5 surface layer, Noah land
surface, RTE+RRTMGP radiation, no cumulus, 2-D Smagorinsky diffusion
(``km_opt=4``), the monotonic 6th-order filter (``diff_6th_opt=2``) or none,
specified lateral boundaries, no sea ice.  Also, experimental: the 100 m large-eddy
configuration (``km_opt=2`` or ``3``, Kessler or Thompson, periodic; ``woof.ad.regional.les``),
with opt-in approximate stabilisers on ``Adjoint(...)`` (all off by default).

Doors:
  ``woof adjoint-test CASE --steps 1,6``      the gates on a built-in case
  ``woof sensitivity CASE --steps N --measure FIELD[:box]``  a gradient field
  ``--wrfinput DIR [--spinup S]`` on either command: a real domain from a
  WRF-style real-data start folder (experimental, opt-in)
  ``woof.ad.regional.adjoint_test(...)``, ``sensitivity(...)``, ``Adjoint``

Experimental derivative-only options, every one off by default
(``Regularisation``, options.py): ``diff6_limiter_width`` smooths the 6th-order
filter's limiter in the derivative; ``cloud_fraction="held"`` omits the
sensitivity of radiation to cloud fraction (an approximation); ``trace_ice``
takes Thompson's derivative to a trace of cloud ice at a stated amount, for
windows of more than about 75 moist steps.  None of them
changes the forecast that is recorded.

Nothing here is imported by a forecast.  Documentation: docs/adjoint.md.
"""
from __future__ import annotations

from importlib import import_module

__all__ = ["attach", "detach", "attached", "Adjoint", "build_case", "CASES", "PROGNOSTIC",
           "get_field", "set_field", "RefusedOption", "RefusedKernel", "adjoint_test", "sensitivity",
           "SUITE", "Regularisation"]

_LAZY = {
    "attach": "woof.ad.regional.session", "detach": "woof.ad.regional.session",
    "attached": "woof.ad.regional.session", "Adjoint": "woof.ad.regional.session",
    "PROGNOSTIC": "woof.ad.regional.session", "get_field": "woof.ad.regional.session",
    "set_field": "woof.ad.regional.session",
    "build_case": "woof.ad.regional.cases", "CASES": "woof.ad.regional.cases",
    "RefusedOption": "woof.ad.regional.suite", "SUITE": "woof.ad.regional.suite",
    "RefusedKernel": "woof.ad.regional.recorder",
    "Regularisation": "woof.ad.regional.options",
    "adjoint_test": "woof.ad.regional.gates", "sensitivity": "woof.ad.regional.door",
}


def __getattr__(name):
    if name in _LAZY:
        return getattr(import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'woof.ad.regional' has no attribute {name!r}")
