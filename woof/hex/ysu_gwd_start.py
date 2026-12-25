"""The YSU drag's ten orographic statistics for a start that holds none (hrrrv5 and the other RRFS-MPAS starts).

NOAA's init for RRFS-MPAS writes no YSU drag statistics: its static leaves the GWD stage off, because RRFS runs GSL's
drag from ``ugwp_oro_data.nc``. hex's starts of those suites are made the same way (data/profiles/init-producers.v1.json,
static ``"gwd": false``). A run that names ``config_gwdo_scheme=bl_ysu_gwdo`` on such a start drags on var2d = con =
oa = ol = 0, that is not at all, and MPAS stops there (mpas_atmphys_control.F physics_compatibility_check, the same
in MPAS-Model v8.4.2 and the fork): "The YSU GWDO scheme requires valid var2d, con, oa{1,2,3,4}, and ol{1,2,3,4}
fields, but these fields appear to be zero everywhere in the model input."

MPAS's remedy is the GWDO static fields of init_atmosphere. The run's own ``--static`` is that static: a hex mesh
static carries the ten, as every MPAS-A start of the same mesh does (the convection_permitting start of the 3 km Iowa
region holds var2d up to 39.2, its static the same, the hrrrv5 start 0). So the pools read a copy of the start whose
ten fields are the static's, made by ``rw_mpas_static gwd-replace`` (Rust) in the run's scratch. A start that carries
them, a warm start and a run on any other drag are unchanged. With no static that carries them, over land, the run
stops with MPAS's words before any card is used; over water alone MPAS runs, and so does hex.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

import numpy as np

FIELDS = ("var2d", "con", "oa1", "oa2", "oa3", "oa4", "ol1", "ol2", "ol3", "ol4")
FILE_NAME = "start-ysu-drag-statistics.nc"


def _read(path: Path, name: str) -> np.ndarray | None:
    from netCDF4 import Dataset
    from .netcdf_lock import NETCDF
    with NETCDF, Dataset(str(path)) as data:
        return np.asarray(data[name][:]) if name in data.variables else None


def carries(path: str | Path) -> bool:
    """MPAS's test of the statistics: ``maxval(var2d) > 0`` (control.F physics_compatibility_check)."""
    var2d = _read(Path(path), "var2d")
    return var2d is not None and var2d.size > 0 and float(np.max(var2d)) > 0.0


def _readable_carries(path: Path) -> bool:
    try:
        return carries(path)
    except OSError:
        return False


def over_land(path: str | Path) -> bool:
    """Whether any cell is land: MPAS's all-water exception tests ``ivgtyp == iswater``; landmask is set from it."""
    landmask = _read(Path(path), "landmask")
    return landmask is None or bool(np.any(landmask > 0))


def refusal(init: Path, static: Path | None) -> str:
    where = ("no --static names the mesh's static" if static is None
             else f"the static {static} holds none either")
    return ("The YSU GWDO scheme requires valid var2d, con, oa{1,2,3,4}, and ol{1,2,3,4} fields, but these fields "
            f"appear to be zero everywhere in the model input (MPAS's words): the start {init} holds none, and {where}."
            " Name the mesh's static with --static, or run with config_gwdo_scheme=off")


def needs_statistics(init: str | Path, static: str | Path | None) -> bool:
    """Whether a YSU drag run on ``init`` reads the static's statistics; raises ValueError where MPAS stops."""
    init = Path(init).resolve()
    try:
        if carries(init):
            return False
    except OSError:
        return False  # not a start this can read: the pool reader says what is wrong with it
    static = None if static is None else Path(static).resolve()
    if static is None or not _readable_carries(static):
        if not over_land(init):
            return False
        raise ValueError(refusal(init, static))
    return True


def statistics_start(init: str | Path, static: str | Path | None, scratch: str | Path, *,
                     run: Callable[..., Any] = subprocess.run, builder: str | Path | None = None) -> Path | None:
    """The start the pools read for a YSU drag run: None when ``init`` serves as it is, else a copy carrying the
    static's ten statistics. Raises ValueError where MPAS stops."""
    if not needs_statistics(init, static):
        return None
    init, static = Path(init).resolve(), Path(static).resolve()
    if builder is None:
        from . import engines
        builder = engines.resolve(engines.STATIC)
    out = Path(scratch).resolve() / FILE_NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(f".{out.name}.{os.getpid()}.partial")
    receipt = out.with_name(out.name + ".gwd-replace.json")
    result = run([str(builder), "gwd-replace", str(init), str(static), str(partial), str(receipt)],
                 capture_output=True, text=True)
    if result.returncode != 0:
        partial.unlink(missing_ok=True)
        raise ValueError(f"rw_mpas_static gwd-replace could not give the start {init} the YSU drag statistics of "
                         f"{static} (exit {result.returncode}): {(result.stderr or result.stdout or '').strip()[-600:]}")
    os.replace(partial, out)
    print(f"YSU-DRAG the start holds no orographic statistics; the run reads {out}: the start with the ten of {static}",
          file=sys.stderr, flush=True)
    return out
