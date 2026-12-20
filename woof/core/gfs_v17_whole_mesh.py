"""Whole-mesh columns for a gfs_v17 forecast split over ranks.

Two pieces of the gfs_v17 host's set-up reduce over every column of the mesh: the drag's vertical coordinate
(:func:`drag_sigma`, ``GfsV17Host.phase_one`` at kdt 1: from a registered static coordinate's or the whole mesh's
interface pressure, else from the static interface heights; never from the step's own pressures) and the
GFS resolution row of the GSL drag (the mean cell area, ``GfsV17Bindings._drag_from_pool``). On one card the host's
columns are the mesh's columns. A rank's host holds only its own columns, so each rank formed its own coordinate
and its own row, and a multi-rank forecast was not the one-card forecast. THE BREAKAGE THIS PREVENTS: on two ranks
the coordinate differed in 55 of its 56 values (by up to 9.1e-4) between the ranks, and the drag's NGW tables with
it; the boundary record then stopped the run ("non-entity constants differ bytewise between ranks").

The rank driver (hex) registers the whole mesh's values, in one-card column order, before the first step; the host
then forms the coordinate from them with the one-card expression, so every rank holds the one card's words. A run
that registers nothing (one card) takes the host's own columns, as before. ``register_start_file`` (a new forecast)
clears the registration.

A host that holds fewer columns than the mesh is a rank's. With nothing registered it is refused by name here: its
own columns would give the rank's own coordinate and resolution row again. THE BREAKAGE THIS PREVENTS: the
resolution row is in no state a boundary record compares, so a rank driver that registers nothing (or a
registration cleared before the first step) would run every rank on its own row without a word; on a variable mesh
the ranks' mean cell areas differ widely.
"""

from __future__ import annotations

import numpy as np

__all__ = ["register", "clear", "interface_pressure", "cell_area", "drag_sigma"]

_WHOLE = {"interface_pressure": None, "cell_area": None}


def register(*, interface_pressure=None, cell_area=None) -> None:
    """Whole-mesh values in one-card column order: the first step's interface pressure (levels + 1, cells) and the
    cell areas (m2, cells). A value not given is left as registered."""
    if interface_pressure is not None:
        p = np.asarray(interface_pressure)
        if p.ndim != 2:
            raise ValueError(f"whole-mesh interface pressure must be (levels + 1, cells), got {p.shape}")
        _WHOLE["interface_pressure"] = p
    if cell_area is not None:
        _WHOLE["cell_area"] = np.asarray(cell_area, dtype=np.float64).reshape(-1)


def clear() -> None:
    _WHOLE["interface_pressure"] = None
    _WHOLE["cell_area"] = None


def interface_pressure(own, *, nmesh):
    """The interface pressure the host's kdt-1 coordinate is formed from: the registered whole mesh's (as ``own``'s
    array type and dtype) or ``own``, the host's own columns, when nothing is registered."""
    whole = _WHOLE["interface_pressure"]
    if whole is None:
        _refuse_a_rank(int(own.shape[1]), nmesh, "interface pressure (the drag's vertical coordinate)")
        return own
    if whole.shape != (int(own.shape[0]), int(nmesh)):
        raise ValueError(f"whole-mesh interface pressure {whole.shape} does not match the host's "
                         f"({int(own.shape[0])}, {int(nmesh)} mesh cells)")
    xp = type(own).__module__.split(".")[0]
    if xp == "cupy":
        import cupy as cp
        return cp.ascontiguousarray(cp.asarray(whole, dtype=own.dtype))
    return np.ascontiguousarray(whole, dtype=own.dtype)


#: The scale height the drag inverts its coordinate with (gfs_v17_bind ``_drag_from_pool``: ``zu = -7000 ln(pmb /
#: pref)``), so a coordinate ``exp(-z / 7000)`` hands the drag the heights ``z`` themselves.
DRAG_SCALE_HEIGHT_M = 7000.0


def drag_sigma(own_pressure, own_z_interface, *, nmesh):
    """The drag's vertical coordinate ``b`` (levels + 1) that the host's kdt-1 set-up writes into
    ``sigma_pressure_hybrid_coordinate_b_coefficient`` (``a`` is 0); the drag reads ``zu = -7000 ln(b)``.

    With an interface pressure registered (a static coordinate, as woof hex registers the nominal zeta levels,
    or a rank driver's whole mesh): ``b = mean over columns / mean surface``, the expression the host always used.
    With nothing registered: from the host's own interface heights, which are static on MPAS's height coordinate:
    ``b = exp(-zbar / 7000)``, where ``zbar`` is the mean height above the surface, so the drag's ``zu`` is
    ``zbar``.

    THE BREAKAGE THIS PREVENTS: the host formed ``b`` from the first step's interface pressures averaged over
    every column of the mesh. A change in one column of the start (an edited start, a finite-difference check's
    perturbation) then moved the NGW tables of every column of the globe at once. GFS's own ak/bk are constants
    of its vertical grid, and depend on no state. A host of fewer columns than the mesh (a rank) with nothing
    registered is refused by name, as before."""
    whole = _WHOLE["interface_pressure"]
    if isinstance(whole, np.ndarray) and whole.ndim == 2 and whole.strides[1] == 0:
        # one column broadcast over the mesh (woof hex registers its static coordinate so): the column itself.
        # interface_pressure would make it a contiguous (levels + 1, mesh) device array, one interface field (about
        # 1.2 GB in binary64 on a 15 km global mesh), to take a mean of identical columns.
        if whole.shape != (int(own_pressure.shape[0]), int(nmesh)):
            raise ValueError(f"whole-mesh interface pressure {whole.shape} does not match the host's "
                             f"({int(own_pressure.shape[0])}, {int(nmesh)} mesh cells)")
        column = np.asarray(whole[:, 0], dtype=np.float64)
        b = column / column[0]
        if type(own_pressure).__module__.split(".")[0] == "cupy":
            import cupy as cp
            return cp.asarray(b)
        return b
    if whole is not None:
        pi = interface_pressure(own_pressure, nmesh=nmesh)
        return pi.mean(axis=1) / pi[0].mean()
    _refuse_a_rank(int(own_z_interface.shape[1]), nmesh, "interface heights (the drag's vertical coordinate)")
    z = own_z_interface
    zbar = (z - z[0]).mean(axis=1)
    if type(z).__module__.split(".")[0] == "cupy":
        import cupy as xp
    else:
        xp = np
    return xp.exp(-zbar / DRAG_SCALE_HEIGHT_M)


def cell_area(own, *, nmesh=None):
    """The cell areas (numpy, m2) the drag's resolution row is chosen from: the whole mesh's when registered, else
    ``own``, the host's own columns. ``nmesh`` is the mesh's cell count; not given, it is the one the forecast
    registered with its start file (``gfs_v17_host.register_start_file``; none: the host holds the whole mesh)."""
    whole = _WHOLE["cell_area"]
    if whole is None:
        own = np.asarray(own)
        if nmesh is None:
            from woof.core import gfs_v17_host
            nmesh = gfs_v17_host.registered_start_nmesh()
        _refuse_a_rank(int(own.size), nmesh, "cell areas (the drag's resolution row)")
        return own
    return whole


def _refuse_a_rank(columns, nmesh, what) -> None:
    """A host of fewer columns than the mesh (a rank) never reduces over its own columns."""
    if nmesh is not None and int(columns) < int(nmesh):
        raise RuntimeError(
            f"gfs_v17 on ranks: this host holds {int(columns):,} of the mesh's {int(nmesh):,} columns and no "
            f"whole-mesh {what} is registered (woof.core.gfs_v17_whole_mesh.register); formed from a rank's own "
            "columns it differs from rank to rank and from the one-card forecast. The rank driver registers the "
            "whole mesh's values before the first step")
