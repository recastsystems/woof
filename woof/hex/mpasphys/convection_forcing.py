# SPDX-License-Identifier: Apache-2.0
"""CF1: every cumulus scheme that reads what the winds bring to the column is given it.

After each step the dynamics leaves two rates for the next convection call: rqvdynten, the vapour the winds brought to a
layer, and rthdynten, the temperature change they made.  rqvdynten is allocated for every scheme that reads it (Registry.xml:
packages cu_grell_freitas_in, cu_grell_freitas_li_in, cu_ntiedtke_in, the last one set for the older Tiedtke too), and
rthdynten is left by the dynamics as the rate of theta_m = theta (1 + rv/rd qv).  MPAS-A v8.4.2 (mpas_atm_time_integration.F:
2770-2796) and NOAA's RRFS fork (:2786-2815) fill the first and turn the second into a rate of theta for cu_grell_freitas and
cu_ntiedtke only.  Two more schemes read them:

* cu_tiedtke (module_cu_tiedtke.F, called with qvften = rqvdynten): it compares the vapour supplied to the column,
  sum M dq from the winds and the boundary layer, with 1.1 times the evaporation at the ground; deep convection needs more.
  The boundary layer moves about what the ground gives off, so with rqvdynten = 0 the test is hardly ever met and the
  scheme runs shallow or mid-level convection where the air rises and rains;
* cu_grell_freitas_li (module_cu_gfl_mpas.F90:304-305): the forced profile t + (rthften + ...) dt, q + (rqvften + ...) dt
  that its closure compares with the present one has no vapour from the winds, and a warming that counts the vapour change
  as warmth (rv/rd theta dqv/dt: 0.5 K/h for 1 g/kg/h).

THE BREAKAGE THIS PREVENTS: deep convection that never starts with the older Tiedtke, and Grell-Freitas-Li closing on a
forcing the winds did not make.  Correct mode forms both rates for these two schemes exactly as the dynamics forms them for
the other two (the same kernel, the same place in the step, the same quiet boundary zone, LB1).  Exact mode keeps the
reference's zero and its unconverted rate."""
from __future__ import annotations

from typing import Any

FINDING = "CF1"
#: The schemes the reference's dynamics forms the rates for, and those that read them and are left out.
FORCED_BY_REFERENCE = ("cu_grell_freitas", "cu_ntiedtke")
LEFT_OUT = ("cu_tiedtke", "cu_grell_freitas_li")


def resolved_forcing(config: Any) -> bool:
    """Whether this run's convection scheme is handed the winds' vapour and temperature rates."""
    scheme = config.selectors["convection"]
    return scheme in FORCED_BY_REFERENCE or (
        scheme in LEFT_OUT and FINDING in tuple(getattr(config, "corrections", ()) or ()))


def handoff_scheme(config: Any) -> str:
    """The scheme name the post-transport kernel is launched with: a left-out scheme takes New Tiedtke's branch."""
    scheme = config.selectors["convection"]
    return FORCED_BY_REFERENCE[1] if scheme in LEFT_OUT and resolved_forcing(config) else scheme
