"""gfs_v17 under local time stepping (``--fullstep-local-timestep``; EXPERIMENTAL, opt-in, off by default).

Each local-time-step class (and each block of a multi-card plan) has its own physics backend over its own columns, as
each same-host rank has. The gfs_v17 host is built from the start door's companion file (``<init>.gfs_v17.nc``) and
two of its set-up values reduce over every column of the mesh (``woof.core.gfs_v17_whole_mesh``). Two things are
done here, as the same-host rank driver does them (``samehost_rank_group_v841`` and ``samehost_forecast_v841``):

1. before a class's backend is built, the start file is registered with that class's columns (in the start file's
   own cell order) and the mesh's cell count, so the host reads its own columns of the start;
2. before the first step, every class's owned columns of the step-1 interface pressure are gathered into the whole
   mesh and registered with the mesh's cell areas, so every class forms the one-card drag coordinate and the one-card
   resolution decision.

THE BREAKAGE THIS PREVENTS: without (1) every class host read the start file's first columns (the wrong cells) or
stopped on "cells length != ncol"; without (2) each class host stopped by name in gfs_v17_whole_mesh ("this host
holds N of the mesh's M columns and no whole-mesh ... is registered"), or formed its own coordinate.

The GFS-format history stream (``woof.hex.gfs_history``) is not written under local time stepping; the run's first
lines say so. The MPAS history, products and maps are written as for any other suite.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

#: Opt-in switches for the two gfs_v17 paths that have no passing forecast on a card yet (EXPERIMENTAL).
ACTIVE_LTS_SWITCH = "GPUWM_HEX_GFS_V17_ACTIVE_LTS"
MOVING_SWITCH = "WOOF_HEX_GFS_V17_MOVING"
SUITE = "gfs_v17"


def _switched_on(environ: Mapping[str, str], name: str) -> bool:
    return str(environ.get(name, "")).strip().lower() in ("1", "true", "yes", "on")


def names_gfs_v17(physics_args: Sequence[str]) -> bool:
    """True when physics arguments select the gfs_v17 suite (``--physics-suite=gfs_v17`` or the two-word form)."""
    args = [str(arg) for arg in physics_args or ()]
    for index, arg in enumerate(args):
        if arg.replace("_", "-").startswith("--physics-suite="):
            if arg.split("=", 1)[1] == SUITE:
                return True
        elif arg.replace("_", "-") == "--physics-suite" and index + 1 < len(args) and args[index + 1] == SUITE:
            return True
    return False


def moving_refusal(physics_args: Sequence[str] = (), environ: Mapping[str, str] | None = None, *,
                   suite: str | None = None) -> str | None:
    """The refusal of gfs_v17 in a moving region, or None (another suite, or the experimental switch is on).

    THE BREAKAGE THIS PREVENTS: the first real gfs_v17 moving run (60 km with a 15 km region, GFS 3 Dec 2026 00Z,
    4 Dec) moved once and then gave NaN in 13 columns of its middle class eight steps later: the move averaged
    fields that hold fill values where their surface type is absent. The fix (woof.hex.moving_gfs_v17: such fields
    and surface-type fields take the coherent surface donor, which must hold the new cell's GFS surface type) has
    CPU tests and no passing forecast on a card yet, so a plain moving run with gfs_v17 is refused, not run."""
    environ = os.environ if environ is None else environ
    if suite != SUITE and not names_gfs_v17(physics_args):
        return None
    if _switched_on(environ, MOVING_SWITCH):
        return None
    return ("gfs_v17 in a moving region is refused in this release: its first real run (60 km with a 15 km region, "
            "GFS 3 Dec 2026 00Z) gave NaN in 13 columns after the first move, and the fix to the move's carry of the "
            "GFS state has no passing forecast on a card yet. What runs: gfs_v17 on a fixed variable-resolution or "
            "zoom globe whose fine region covers the path, or this moving region with its default physics (leave "
            f"out --physics-suite=gfs_v17). {MOVING_SWITCH}=1 runs it anyway (experimental).")


def active_lts_refusal(suite: str | None, arguments: Any, environ: Mapping[str, str] | None = None) -> str | None:
    """The refusal of gfs_v17 under ACTIVE local time stepping, or None.

    The shadow observer (``--fullstep-local-timestep`` without ``--fullstep-lts-mode active``) runs the fixed step
    and is not refused: on the 60-15 km globe (GFS 3 Dec 2026 00Z, 3 h) it wrote the fixed-step run's history byte
    for byte. A moving segment (the moving controller's launch switches set) meets :func:`moving_refusal`.

    THE BREAKAGE THIS PREVENTS: each class's own GFS host (its own start columns, the drag's whole-mesh setup
    gathered from every class) has CPU tests and one 30-minute segment on a card, inside the moving run above, and
    no whole forecast that was looked at; a plain run asking for it is refused rather than run unproven."""
    environ = os.environ if environ is None else environ
    if suite != SUITE or not getattr(arguments, "fullstep_local_timestep", False):
        return None
    from .fullstep_lts_admission import moving_launch_switches

    if moving_launch_switches(environ):
        return moving_refusal(environ=environ, suite=suite)
    if getattr(arguments, "fullstep_lts_mode", None) != "active" or _switched_on(environ, ACTIVE_LTS_SWITCH):
        return None
    return ("gfs_v17 under active local time stepping (--fullstep-lts-mode active) is refused in this release: "
            "each class's GFS host has CPU tests and no whole forecast on a card yet. What runs: the same mesh at "
            "the fixed step (leave out --fullstep-local-timestep), or the shadow observer (--fullstep-local-timestep "
            "alone), which writes the fixed step's history byte for byte. "
            f"{ACTIVE_LTS_SWITCH}=1 runs it anyway (experimental).")


HISTORY_NOTE = ("gfs_v17 with local time stepping: the GFS-format history stream (gfs-sfcf/atmf files) is not "
                "written; the MPAS history and products are")


def start_file(host: Mapping[str, Any]) -> Path | None:
    """The gfs_v17 start beside the forecast's physics init, or None (another suite: nothing here applies)."""
    init = host.get("surface_init_path")
    if init is None:
        return None
    path = Path(str(init) + ".gfs_v17.nc")
    return path if path.exists() else None


def class_cells(host: Mapping[str, Any], layout: Any, n_columns: int) -> tuple[np.ndarray, int]:
    """The start file's cell of each of a class's ``n_columns`` columns, and the mesh's cell count. A limited-area
    class carries native's garbage column last: it reads the start of the cell it copies (the garbage donor)."""
    mesh = host["prepared"].mesh
    total = int(mesh.dimensions["nCells"])
    ids = np.asarray(layout.cell_l2g, dtype=np.int64)
    original = mesh.arrays.get("cell_order_original")
    order = ids if original is None else np.asarray(original, dtype=np.int64)[ids]
    if int(n_columns) == order.size + 1:
        donor = int(mesh.attrs.get("regional_garbage_donor_cell", total - 1))
        where = np.flatnonzero(ids == donor)
        if where.size != 1:
            raise ValueError("gfs_v17 with local time stepping: a limited-area class holds no single copy of the "
                             "garbage donor cell, so its garbage column has no start column")
        order = np.append(order, order[where[0]])
    if order.size != int(n_columns):
        raise ValueError(f"gfs_v17 with local time stepping: the class holds {int(n_columns)} columns and "
                         f"{order.size} start cells")
    return order, total


def register_class(host: Mapping[str, Any], local_host: Mapping[str, Any], layout: Any) -> bool:
    """Register the start file for one class's backend (call just before it is built); False for another suite."""
    path = start_file(host)
    if path is None:
        return False
    from woof.core import gfs_v17_host
    from woof.hex import turbo_controls

    turbo_controls.lift_engine_fwd_speed_shape_list()
    cells, total = class_cells(host, layout, int(local_host["constructor_values"]["n_columns"]))
    gfs_v17_host.register_start_file(path, cells=cells, nmesh=total)
    return True


def register_whole_mesh(stacks: Sequence[Mapping[str, Any]], layouts: Sequence[Any], cell_area: np.ndarray, *,
                        scalar_names: Sequence[str], first_step: bool,
                        devices: Sequence[int] | None = None) -> dict | None:
    """Gather every class's step-1 interface pressure (owned columns, first step only) and register it with the
    mesh's cell areas (one-card order) for every class host. None when no class runs the gfs_v17 group."""
    import cupy as cp

    readers = []
    for stack in stacks:
        backend = stack["backend"]
        reader = getattr(backend, "gfs_v17_interface_pressure", None)
        group = bool(getattr(getattr(backend, "_seam", None), "_gfs_group", False))
        readers.append(reader if (reader is not None and group) else None)
    if all(reader is None for reader in readers):
        return None
    if any(reader is None for reader in readers):
        raise RuntimeError("gfs_v17 with local time stepping: some classes run gfs_v17 and some do not; every class "
                           "runs one suite")
    whole = None
    if first_step:
        parts = []
        for index, (stack, layout, reader) in enumerate(zip(stacks, layouts, readers)):
            device = cp.cuda.Device(devices[index]) if devices is not None else cp.cuda.Device()
            with device:
                value = reader(stack["driver"].atmosphere, scalar_names)
                parts.append(np.ascontiguousarray(cp.asnumpy(value[:, : int(layout.n_owned_cells)])))
        from woof.hex.drivers.samehost_identity_v841 import _assemble_blocks

        whole = _assemble_blocks(layouts, parts, "cell", 1, owned_only=True)
    from woof.core import gfs_v17_whole_mesh

    area = np.asarray(cell_area, dtype=np.float64).reshape(-1)
    gfs_v17_whole_mesh.register(interface_pressure=whole, cell_area=area)
    receipt = {"classes": len(stacks), "interface_pressure": None if whole is None else list(whole.shape),
               "cell_area": int(area.size), "gfs_history_files": HISTORY_NOTE}
    print(json.dumps({"gfs_v17_local_time_stepping": receipt}), flush=True)
    return receipt
