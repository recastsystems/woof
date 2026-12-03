"""GFS v17's physics order on the column route (RunConfig ``physics_order = "gfs_v17"``).

The engine's phase-one driver (:meth:`woof.core.physics.PhysicsDriver.compute`) runs WRF's
process-split order: radiation, surface, boundary layer and drag, deep and shallow convection all
read the state of the start of the step, and their rates are summed.  GFS v17 does not.  Its
physics group (ufsatm 88bf5f91 ``ccpp/suites/suite_FV3_GFS_v17_p8_ugwpv1_tempo.xml``) applies
tendencies with the defaults of ``GFS_typedefs.F90`` lines 3577-3587, which the v17 namelist does
not change:

==================  ==========  =============================================================
part                tend_opt    meaning (``GFS_PBL_generic_post.F90`` 364-410,
                                ``GFS_GWD_generic_post.F90`` 48-92)
==================  ==========  =============================================================
radiation scaler    2           dcyc2t3's heating is added to the running sum
surface             2           added to the running sum
boundary layer      2           added to the running sum
drag (GWD)          3           added, and the whole sum applied to the state: gt0 += dtp*sum
photochemistry      1           applied at once
deep convection     1           applied at once
shallow convection  1           applied at once
microphysics        1           applied at once
==================  ==========  =============================================================

So radiation, the surface layer and land, the boundary layer and the drag all see the step-start
state; deep convection sees that state advanced by their summed tendency over the step; shallow
convection sees it advanced again by deep convection's.  This module builds those two advanced
column states from the rates the driver already holds.  The tendency handed to the dycore is
unchanged in form: the sum of every scheme's rate, which is (state_out - state_in) / dt of the
whole group, as MPAS-A's ``phys_get_tend`` hands physics tendencies to the dynamics.  Microphysics
stays after the dycore (phase two), where MPAS-in-UFS places its microphysics group
(``mpas/atmos_model.F90`` 330-430).

Pressure, exner, density and layer depths stay those of the step start: GFS keeps ``prsl``,
``prslk`` and ``del`` fixed through the physics group.  Temperature is rebuilt from the advanced
potential temperature with the step-start exner, which is ``gt0 + dtp*dtdt`` in GFS's terms.

Written from the public CCPP interstitials named above (Apache-2.0); no code copied.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    import cupy as cp

#: Every order the driver knows.  "wrf" is the default and the engine's order since its start.
#: RunConfig validation reads this on CPU-only paths (``woof domain`` on a box without CuPy, the
#: preflight's CPU accounting), so importing this module must not import CuPy: the kernels below are
#: built on first use (THE BREAKAGE THAT PREVENTS: every RunConfig check, whatever the order, asked
#: for CuPy and a CPU-only ``woof domain`` stopped with "this command needs cupy").
ORDERS = ("wrf", "gfs_v17", "gfs_v17_group")

#: The atmosphere keys a time-split update rewrites, with the rate keys that feed each one.
_PBL_RATE_KEYS = {"theta": "dtheta", "qv": "dqv", "qc": "dqc", "qi": "dqi", "u": "du", "v": "dv"}


@functools.cache
def _kernels():
    """The three element-wise kernels, built once on first use (same sources and names as before)."""
    import cupy as cp
    advance = cp.ElementwiseKernel(
        "T x, T r, float32 dt", "T y", "y = x + (T)dt * r", "gfs_order_advance")
    advance2 = cp.ElementwiseKernel(
        "T x, T r1, T r2, float32 dt", "T y", "y = x + (T)dt * (r1 + r2)", "gfs_order_advance2")
    temperature = cp.ElementwiseKernel(
        "T theta, T exner", "T t", "t = theta * exner", "gfs_order_temperature")
    return advance, advance2, temperature


def is_gfs(cfg) -> bool:
    return getattr(cfg, "physics_order", "wrf") == "gfs_v17"


def _advanced(atmosphere: Mapping[str, cp.ndarray], dt: float,
              rates: Mapping[str, tuple]) -> dict[str, cp.ndarray]:
    """A new atmosphere mapping: each key in ``rates`` advanced by dt times its summed rates."""
    import numpy as np
    _advance_kernel, _advance2_kernel, _temperature_kernel = _kernels()
    out = dict(atmosphere)
    for key, sources in rates.items():
        sources = tuple(r for r in sources if r is not None)
        if not sources or key not in atmosphere:
            continue
        base = atmosphere[key]
        if len(sources) == 1:
            out[key] = _advance_kernel(base, sources[0].reshape(base.shape), np.float32(dt))
        elif len(sources) == 2:
            out[key] = _advance2_kernel(base, sources[0].reshape(base.shape),
                                        sources[1].reshape(base.shape), np.float32(dt))
        else:
            total = sources[0].reshape(base.shape).copy()
            for extra in sources[1:]:
                total += extra.reshape(base.shape)
            out[key] = _advance_kernel(base, total, np.float32(dt))
    if "theta" in rates and "exner" in atmosphere and out["theta"] is not atmosphere["theta"]:
        out["temperature"] = _temperature_kernel(out["theta"], atmosphere["exner"])
    return out


def after_pbl_and_drag(atmosphere: Mapping[str, cp.ndarray], dt: float, *,
                       pbl_rates: Mapping[str, cp.ndarray] | None,
                       radiation_theta: cp.ndarray | None) -> dict[str, cp.ndarray]:
    """The state deep convection reads: the step start plus dt x (radiation + PBL + drag).

    ``pbl_rates`` is the PBL slot's raw A-grid rate set with the drag already added to ``du``
    and ``dv`` (the slot adds it before coupling), or None when no PBL ran this step.
    ``radiation_theta`` is the held radiative potential-temperature rate (K s-1).
    """
    pbl = pbl_rates or {}
    rates = {key: (pbl.get(name),) for key, name in _PBL_RATE_KEYS.items()}
    rates["theta"] = (pbl.get("dtheta"), radiation_theta)
    return _advanced(atmosphere, dt, rates)


def after_deep(atmosphere: Mapping[str, cp.ndarray], dt: float, *,
               cu_rates: Mapping[str, cp.ndarray] | None,
               momentum: tuple | None = None) -> dict[str, cp.ndarray]:
    """The state shallow convection reads: deep convection's input plus dt x its rates."""
    cu = cu_rates or {}
    du, dv = momentum if momentum is not None else (None, None)
    rates = {"theta": (cu.get("rthcuten"),), "qv": (cu.get("rqvcuten"),),
             "qc": (cu.get("rqccuten"),), "qi": (cu.get("rqicuten"),),
             "u": (du,), "v": (dv,)}
    return _advanced(atmosphere, dt, rates)
