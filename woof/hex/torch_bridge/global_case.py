# SPDX-License-Identifier: Apache-2.0
"""Prepare a coupled GFS derivative window before importing a tensor library."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import math
import os
from pathlib import Path


@contextmanager
def global_case(*, mesh, grid, init, work_dir, steps, dt_seconds=None, gfs_start=None):
    """Build a native GFS v17 window and yield the admitted run (experimental).

    Pass the run directory of a GFS v17 global forecast, or its init.nc.
    Use this context inside an existing device allocation. The engine needs
    strict numerics from process startup. There is no restart of Python here.
    Finish all tensor evaluations and backward passes inside the context.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if dt_seconds is not None and (not math.isfinite(dt_seconds) or dt_seconds <= 0):
        raise ValueError("dt_seconds must be positive and finite")
    if any(os.environ.get(k) != "strict" for k in ("GPUWM_NUMERICS", "WOOF_HEX_NUMERICS")):
        raise ValueError("start Python with GPUWM_NUMERICS=strict and WOOF_HEX_NUMERICS=strict")
    from ..ad import gfs_v17_door as door

    mode = "param-grad"
    door.refuse_missing_samf_nvcc(mode)
    door.refuse_fast_reverse(mode)
    door.refuse_uncovered(mode)
    args = argparse.Namespace(suite="gfs_v17", mesh=str(mesh), grid=str(grid), init=str(init),
                              out=str(Path(work_dir)), steps=steps, dt=dt_seconds, card=None,
                              gfs_start=str(gfs_start) if gfs_start is not None else None)
    run = door.Run(args, mode)
    try:
        run.build()
        run.window._torch_step_limit = steps
        yield run
    finally:
        run._watching = False
        if getattr(run, "window", None) is not None:
            run.window._torch_step_limit = 0
