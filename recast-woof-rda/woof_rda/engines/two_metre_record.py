"""The 2 m temperature of an analysis file, kept beside it for the first map of a forecast started from it.

THE BREAKAGE THIS PREVENTS: the first map of a forecast shows the ground scheme's very first value unless the start has a
record of its own 2 m temperature (gpuwm-hex 0.7.15 and later, ``start_two_metre``). An analysis had none, so its first map
stood 0.65 to 0.85 C under the analysis over land on four Florida days, and one map later the difference was gone.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

SUFFIX = ".two-metre.npz"


def beside(analysis: Path | str) -> Path:
    path = Path(analysis)
    return path.with_name(path.name + SUFFIX)


def write_two_metre_record(analysis: Path | str) -> bool:
    """Write the record of a finished analysis file; False when the file has no 2 m temperature to keep.

    ``t2``: the file's 2 m temperature. ``moved``: 0, it already belongs to the model's own ground. ``theta``: the lowest
    level's potential temperature, by which the forecast knows that the file was not changed afterwards.
    """
    import netCDF4 as nc

    target = beside(analysis)
    target.unlink(missing_ok=True)
    with nc.Dataset(str(analysis), "r") as ds:
        ds.set_auto_maskandscale(False)
        if "t2m" not in ds.variables or "theta" not in ds.variables:
            return False
        t2 = np.asarray(ds["t2m"][...]).reshape(-1)
        theta = ds["theta"]
        lowest = np.asarray(theta[0, :, 0] if theta.ndim == 3 else theta[:, 0])
    if t2.size != lowest.size or not (np.isfinite(t2) & (t2 > 100.0) & (t2 < 400.0)).all():
        return False
    part = target.with_name(f"{target.name}.{os.getpid()}.part.npz")
    try:
        np.savez(part, t2=t2, moved=np.zeros(t2.size, np.float32), theta=lowest)
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
    return True
