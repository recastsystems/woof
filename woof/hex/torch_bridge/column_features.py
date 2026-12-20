# SPDX-License-Identifier: Apache-2.0
"""Initial column features and checkpoint conventions, independent of PyTorch."""
from __future__ import annotations

from pathlib import Path

import numpy as np

LEVELS = 10
INPUTS = 31
THETA_CAP = 3.0e-3
QV_CAP = 2.0e-6
SCHEMA = "gpuwm.column-tendency/v1"


def column_features(init: Path, grid: Path) -> tuple[np.ndarray, int]:
    from netCDF4 import Dataset

    with Dataset(init) as ds, Dataset(grid) as gd:
        for nc in (ds, gd):
            nc.set_auto_mask(False)
        n, nz = len(ds.dimensions["nCells"]), len(ds.dimensions["nVertLevels"])
        if nz < LEVELS or len(gd.dimensions["nCells"]) != n:
            raise ValueError("theta/qv correction requires ten levels and matching grid and initial cells")
        def profile(name, levels):
            return np.asarray(ds[name][0, :, :levels], np.float32)
        lat = np.asarray(gd["latCell"][:], np.float32).reshape(n)
        lon = np.asarray(gd["lonCell"][:], np.float32).reshape(n)
        theta, qv = profile("theta", LEVELS), profile("qv", LEVELS)
        if "pressure" in ds.variables:
            pressure = profile("pressure", 5)
        elif "pressure_base" in ds.variables and "pressure_p" in ds.variables:
            pressure = profile("pressure_base", 5) + profile("pressure_p", 5)
        else:
            # GFS cold starts carry dry density and potential temperature.
            from ..init_balance import cold_pressure
            pressure = cold_pressure(profile("rho", 5), theta[:, :5], qv[:, :5]).astype(np.float32)
        terrain = np.asarray(ds["ter"][:], np.float32).reshape(n) if "ter" in ds.variables else np.zeros(n, np.float32)
        skin = np.asarray(ds["skintemp"][0, :], np.float32).reshape(n) if "skintemp" in ds.variables else theta[:, 0]
    static = np.stack((np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon), terrain, skin), axis=1)
    words = np.concatenate((static, theta, qv, pressure), axis=1)
    normalized = (words - words.mean(axis=0, keepdims=True)) / np.maximum(words.std(axis=0, keepdims=True), np.float32(1e-6))
    if normalized.shape != (n, INPUTS) or not np.isfinite(normalized).all():
        raise ValueError("nonfinite or incomplete initial column features")
    return np.ascontiguousarray(normalized), nz
