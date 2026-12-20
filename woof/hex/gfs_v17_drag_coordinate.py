"""The gfs_v17 drag's vertical coordinate, from the vertical grid alone (on by default).

GFS v17 sets up UGWP v1 (``cires_ugwpv1_init`` through ``ugwpv1_gsldrag``) from FV3's ak/bk, which are constants
of its vertical grid: the NGW background dissipation is laid out on ``zkm = -7 ln((ak + pref bk) / pref)``. MPAS
is height based, so woof's gfs_v17 host forms a pure sigma at its first step (``GfsV17Host.phase_one`` and
``GfsV17HostF32.phase_one`` at kdt 1): ``b = mean(p_interface) / mean(p_surface)``. The pressures are the ones
registered with ``woof.core.gfs_v17_whole_mesh``, or the host's own columns when nothing is registered. The drag
then reads ``zu = -7000 ln(b)`` (``GfsV17Bindings._drag_from_pool``).

THE BREAKAGE THIS PREVENTS: the mean was taken over the forecast's state at its first step, over every column of
the globe. A change in one column (an edited start, a finite-difference check's perturbation) moved ``b``, and
with it the NGW tables of every column, so the forecast changed everywhere at once by a route no physical signal
takes. The derivative windows hold the coordinate as a constant, so a finite-difference check around a start
also carried a term the gradient does not. GFS's own coordinate depends on no state.

Here the coordinate is the vertical grid's own. ``zeta`` is the nominal interface heights: the flat-terrain
heights whose spacings are ``1 / rdzw`` (MPAS's ``zw``). This is the adaptation the drag module documents for
MPAS (woof ``ugwpv1_gsldrag``: "the nominal level pressure is pref*exp(-zu/7000) and zkm = zu/1000 from the
nominal zeta levels"). The coordinate is registered as an interface pressure that is the same in every column,
``P_k = PREF exp(-zeta_k / 7000)``. The host's own expression then gives ``b_k = exp(-zeta_k / 7000)``, and the
drag's ``zu`` is ``zeta``, on every woof that has the whole-mesh module. Registration happens at the first step
of every forecast (``PersistentTwoPhaseCudaPhysicsBackendV841.begin_step``: one card, same-host ranks, local time-step classes). The
gfs_v17 derivative door also registers it before its window's first step, so the forecast and the window share
one coordinate. A resumed run keeps the coordinate its checkpoint carries.

Measured on the 120 km x1.40962 L55 globe from GFS 2026-12-16T12 (dt 720 s, one RTX 4090): the registered
coordinate moves the 6 h control by a theta rms of 0.083 K, the size of a one-ulp start difference (0.070 K); a
1 K edit in one cell and a one-ulp edit then leave the same far field (median 0.015 K beyond 10,000 km); and 6 h of
integration took a median 12.8 s against 13.2 s without it (five runs each).

What the card is asked for it (:func:`step_one_copy_bytes`). On gpuwm 3.0.14 to 3.0.17 the host's kdt-1 phase one
reads the registration through ``gfs_v17_whole_mesh.interface_pressure``, which turns the broadcast view into a
contiguous device array of one interface field, ``(levels + 1, nmesh)`` in the host's own state width (binary32 in
``GfsV17HostF32``, the gfs_v17 default; binary64 in ``GfsV17Host``, strict numerics or the default held off). The
array is held through that step's physics and radiation and then returns to CuPy's pool. On same-host ranks
``nmesh`` is the whole mesh, so each rank process takes a whole-mesh copy. gpuwm 3.0.18 reads the broadcast column
without the copy. The measured runs the gfs_v17 price rests on were made with nothing registered on one card, and no
gfs_v17 run of several rank processes is a row, so none of them holds this array: the price adds it.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import numpy as np

#: The scale height of the drag's own inversion (woof ``GfsV17Bindings._drag_from_pool``: ``zu = -7000 ln(pmb /
#: pref)``), so the drag's ``zu`` comes back as the nominal heights.
SCALE_HEIGHT_M = 7000.0
#: The reference pressure of the registered column (any value gives the same ``b``; GFS's ``pref``).
PREF_PA = 1.0e5


def nominal_interfaces(rdzw: Any) -> np.ndarray:
    """The nominal (flat-terrain) interface heights, m above the ground: ``(levels + 1,)`` binary64, 0 first."""
    if not isinstance(rdzw, np.ndarray) and hasattr(rdzw, "get"):
        rdzw = rdzw.get()                     # a device array
    r = np.asarray(rdzw, dtype=np.float64).reshape(-1)
    if r.size < 1 or not np.all(np.isfinite(r)) or not np.all(r > 0.0):
        raise ValueError(f"gfs_v17 drag coordinate: rdzw must be finite and positive ({r.size} values)")
    return np.concatenate(([0.0], np.cumsum(1.0 / r)))


def sigma(rdzw: Any) -> np.ndarray:
    """The drag coordinate ``b`` at the interfaces, ``exp(-zeta / 7000)``: 1 at the ground."""
    return np.exp(-nominal_interfaces(rdzw) / SCALE_HEIGHT_M)


def reference_interface_pressure(rdzw: Any, nmesh: int) -> np.ndarray:
    """``(levels + 1, nmesh)``, every column ``PREF * sigma``: a read-only broadcast view, no per-column copies."""
    column = PREF_PA * sigma(rdzw)
    return np.broadcast_to(column[:, None], (column.size, int(nmesh)))


def register(rdzw: Any, n_columns: int) -> bool:
    """Register the static coordinate for the gfs_v17 host about to take its first step. ``n_columns`` is the
    host's own column count. The mesh's count comes from the start-file registration (same-host ranks, local
    time-step classes), or is ``n_columns`` when none was made. False on an engine without the whole-mesh module."""
    try:
        from woof.core import gfs_v17_host, gfs_v17_whole_mesh
    except ImportError:
        return False
    nmesh = gfs_v17_host.registered_start_nmesh()
    nmesh = int(n_columns) if nmesh is None else int(nmesh)
    gfs_v17_whole_mesh.register(interface_pressure=reference_interface_pressure(rdzw, nmesh))
    return True


#: The first woof whose gfs_v17 hosts read a coordinate registered as one broadcast column as that column, with no
#: mesh-sized copy (woof ``gfs_v17_whole_mesh.drag_sigma``, branch ``fix/3018-drag-coordinate`` 81ede8e4cb).
GPUWM_READS_THE_COLUMN = (3, 0, 18)

#: The copy's element width (bytes) under each key the gfs_v17 price is read from
#: (``device_admission.admission_suite``).
#: ``interface_pressure`` casts to the host's own ``air_pressure_at_interface``, ``(levels + 1, columns)``: binary32 in
#: ``GfsV17HostF32`` (``gfs_v17_pool_f32``: every column array of the pool), binary64 in ``GfsV17Host`` (its template's
#: float64). Read in gpuwm 3.0.14, 3.0.16 and 3.0.17, whose ``gfs_v17_whole_mesh.py`` is byte-identical.
STEP_ONE_COPY_WIDTH = {"gfs_v17": 8, "gfs_v17:binary32": 4}

_MIB = 1024 ** 2
_INSTALLED = object()


@lru_cache(maxsize=1)
def _installed_gpuwm() -> str | None:
    from .engine_pin import CARRIED_GPUWM

    return CARRIED_GPUWM   # (WOOF) this package carries the engine; its own number is not a gpuwm version


def installed_gpuwm() -> str | None:
    """The gpuwm version of the engine this WOOF carries."""
    return _installed_gpuwm()


def _release(version: Any) -> tuple[int, ...] | None:
    match = re.match(r"\s*v?(\d+)(?:\.(\d+))?(?:\.(\d+))?", str(version))
    return None if match is None else tuple(int(part or 0) for part in match.groups())


def copies_at_step_one(gpuwm_version: Any = _INSTALLED) -> bool:
    """Whether that woof's gfs_v17 host copies the registered coordinate into a mesh-sized array at step 1: every
    woof before 3.0.18. Not given: the installed woof. None or unreadable (no woof here, as for a plan made before
    the install): it copies, as every woof this release ran on does."""
    version = installed_gpuwm() if gpuwm_version is _INSTALLED else gpuwm_version
    release = None if version is None else _release(version)
    return release is None or release < GPUWM_READS_THE_COLUMN


def step_one_copy_bytes(mesh_cells: int, levels: int, suite: str | None, *, gpuwm_version: Any = _INSTALLED) -> int:
    """Bytes ONE gfs_v17 host process allocates at step 1 for the registered coordinate: one interface field,
    ``(levels + 1) x mesh_cells`` at the width of the state the price key ``suite`` names
    (:data:`STEP_ONE_COPY_WIDTH`). ``mesh_cells`` is the whole mesh's column count (every rank process copies the
    whole mesh). 0 for another suite and for a woof that reads the column (:func:`copies_at_step_one`)."""
    width = STEP_ONE_COPY_WIDTH.get(str(suite)) if suite is not None else None
    if width is None or not copies_at_step_one(gpuwm_version):
        return 0
    return (int(levels) + 1) * int(mesh_cells) * int(width)


def step_one_copy_words(mesh_cells: int, levels: int, suite: str | None, *, processes: int = 1,
                        gpuwm_version: Any = _INSTALLED) -> str:
    """What a price says of the copy (:func:`step_one_copy_bytes`), or empty where it adds nothing."""
    size = step_one_copy_bytes(mesh_cells, levels, suite, gpuwm_version=gpuwm_version)
    if not size:
        return ""
    version = installed_gpuwm() if gpuwm_version is _INSTALLED else gpuwm_version
    engine = f"woof {version}" if version else "woof (none installed here; every woof before 3.0.18 does)"
    state = "binary32" if STEP_ONE_COPY_WIDTH[str(suite)] == 4 else "binary64"
    each = f"{int(processes)} rank processes x " if int(processes) > 1 else ""
    return (f"{each}{size / _MIB:,.1f} MiB for the gfs_v17 drag coordinate's step-1 copy: {engine} copies it "
            f"into one interface field ({int(levels) + 1} x {int(mesh_cells):,} columns in {state}) held through the "
            "first step's physics; woof 3.0.18 reads it without the copy")
