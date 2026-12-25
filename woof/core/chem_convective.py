"""Convective transport of the species: WRF-Chem's grelldrvct.

``chem/module_ctrans_grell.F`` runs beside any cumulus scheme.  It reads the
scheme's convective rain, averaged as ``dyn_em/module_convtrans_prep.F`` does
(the step's own rate through the first ``convtrans_avglen_m`` minutes, the
last completed window's mean after that), rebuilds the cloud that rains it
and carries every transported species up its updraft, down its downdraft and
down with the subsidence around it.  ``chem_conv_tr`` (WRF's default 1) is
the switch; ``conv_tr_wetscav`` (WRF's default 1) takes the dissolved part
out with the rain.  :func:`woof.chem_table.load` adds the process to a run
with a cumulus scheme on, so no species row names it and a run without a
cumulus scheme carries nothing of it.

What rains out is the row's ``wetdep_ls_alpha``, the fraction WRF writes in
both of its wet-removal routines (:data:`HENRY` for a gas it partitions by
Henry's law).  WRF leaves this routine out with Grell-Freitas (``cu_physics =
3``), whose own code moves its tracers, and with KF-CuP; here those schemes'
rain drives the same transport as every other's.  The shallow arm, which
needs a scheme that hands over its shallow cloud, is not carried.
"""
from __future__ import annotations

import numpy as np

from woof.core.chem_context import ChemAllocation

KEY = "convection.grell"
LEDGER = "scavenged"
REQUIRES = ("t_phy", "p_phy", "qv", "u_phy", "v_phy", "z_at_w")
KERNEL_MODULES = ("chem_convective",)
ALLOCATES = (
    ChemAllocation("convective_rain_start", "2d"),
    ChemAllocation("convective_rain_previous", "2d"),
    ChemAllocation("convective_rain_rate", "2d"),
    ChemAllocation("convective_rain_seconds", "2d"),
    # The columns' per-level work, written before it is read in every launch.
    ChemAllocation("convective_work", "3d", restart="rebuild"),
)

#: Volumes of per-level work a column takes (``NWORK`` in the kernel).
WORK_VOLUMES = 17

#: Henry's law constant at 298 K (M atm-1) and its temperature slope (K) of
#: the gases ``cup_up_tracer`` partitions (module_ctrans_grell.F:1935-1977)
#: that a species row can name.  A gas it does not name is not dissolved.
HENRY = {"so2": (1.2, 3100.0), "hno3": (2.6e6, 8700.0), "h2o2": (8.33e4, 7379.0),
         "nh3": (74.0, 3400.0)}


def rows(table):
    return table.rows_for(KEY)


def init(ctx):
    """The driver allocates and restores the rain window; nothing to build."""


def window(seconds: float, dt: float, length: float) -> tuple[bool, bool]:
    """``(first, close)`` for the step from ``seconds`` to ``seconds + dt``.

    WRF's adaptive-step rule (module_convtrans_prep.F:58-62) with its hundredth
    of a second of slack; at a fixed step it is the step count's own answer.
    """
    end = seconds + dt + 0.01
    return end - 0.02 <= length, end >= (int((seconds + 0.005) / length) + 1) * length


def scavenged(active, on: bool):
    """The dissolved fraction and the Henry's law pair of each row."""
    fraction = [float(row.wetdep_ls_alpha) if on else 0.0 for row in active]
    henry = [HENRY.get(row.name, (0.0, 0.0)) if on else (0.0, 0.0) for row in active]
    return (np.asarray(fraction, dtype=np.float32),
            np.asarray(henry, dtype=np.float32).reshape(-1))


def transport(fields, *, rate, t, qv, p, u, v, surface_z, work, dt, fraction, henry) -> None:
    """Carry ``fields`` (each (nz, ny, nx) float32) through one step's clouds, in place."""
    import cupy as cp
    from woof.core import constants as c
    from woof.core.kernels import get_kernel

    nz, ny, nx = t.shape
    nc = ny * nx
    if nz < 6:
        raise ValueError("convective transport needs at least 6 levels between cloud base and top")
    ncol = work.size // (WORK_VOLUMES * nz)
    if ncol < 1:
        work = cp.empty((WORK_VOLUMES * nz * nc,), dtype=cp.float32)
        ncol = nc
    pointers = cp.asarray([f.data.ptr for f in fields], dtype=cp.uint64)
    fraction, henry = cp.asarray(fraction), cp.asarray(henry)
    kernel = get_kernel("chem_convective", "chem_convective")
    for first in range(0, nc, ncol):
        kernel(((ncol + 127) // 128,), (128,),
               (pointers, fraction, henry, rate, t, qv, p, u, v, surface_z, work,
                np.float32(dt), np.float32(c.XLV), np.float32(c.RV), np.float32(c.CP),
                np.float32(c.G), np.int32(nz), np.int32(nc), np.int32(len(fields)),
                np.int32(first), np.int32(ncol)))


def step(ctx, dt, ktau):
    if dt <= 0:
        raise ValueError("convective transport needs a positive dt: the rain rate divides by it")
    active = [row for row in rows(ctx.table) if row.transported]
    rain = getattr(getattr(ctx.state, "physics", None), "rainc", None)
    if not active or rain is None:
        return
    from woof.core.kernels import get_kernel

    first, close = window(ctx.clock.curr_secs, float(dt),
                          60.0 * float(getattr(ctx.cfg, "convtrans_avglen_m", 30.0)))
    rate = ctx.diag["convective_rain_rate"]
    get_kernel("chem_convective", "chem_convective_rain")(
        ((rain.size + 127) // 128,), (128,),
        (rain, ctx.diag["convective_rain_start"], ctx.diag["convective_rain_previous"], rate,
         ctx.diag["convective_rain_seconds"], np.float32(dt), np.int32(int(ktau) <= 1),
         np.int32(first), np.int32(close), np.int32(rain.size)))
    fraction, henry = scavenged(active, int(getattr(ctx.cfg, "conv_tr_wetscav", 1)) == 1)
    transport([ctx.field(row) for row in active], rate=rate, t=ctx.met("t_phy"),
              qv=ctx.met("qv"), p=ctx.met("p_phy"), u=ctx.met("u_phy"), v=ctx.met("v_phy"),
              surface_z=ctx.met("z_at_w")[0], work=ctx.diag["convective_work"], dt=dt,
              fraction=fraction, henry=henry)
