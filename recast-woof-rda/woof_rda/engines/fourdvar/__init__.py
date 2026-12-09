"""The 4dvar engine: 4D-Var through the compiled adjoint of the MPAS-A dynamical core and a TEMPO microphysics
twin, with simplified linearised boundary-layer, land and radiation stand-ins (one 96 GB card)."""
from __future__ import annotations

__all__ = ["obs_norm", "lbfgs_solver", "runner"]
