"""The surface pressure of an analysis file, from the state in that file."""
from __future__ import annotations

from typing import Any

import numpy as np

P0, RD, RV, CP, G = 1.0e5, 287.0, 461.6, 1004.5, 9.80616


def write_surface_pressure(ds: Any) -> None:
    """Set ``surface_pressure`` of an open analysis file from its lowest two levels, as the forecast engine diagnoses it.

    THE BREAKAGE THIS PREVENTS: up to 1.2.11 every analysis kept the surface pressure of the forecast it corrects while
    its density, temperature and vapour changed: 60 Pa rms, 268 Pa at most (15 June and 10 August 2025). A forecast that
    starts from the file makes its own; a map, a score or a next window that reads the file got the old one.
    """
    if any(v not in ds.variables for v in ("surface_pressure", "zgrid", "rho", "theta", "qv")):
        return
    read = lambda v, *at: np.ma.filled(ds[v][at], np.nan).astype(np.float64)
    z = read("zgrid", 0, slice(None), slice(3)) if ds["zgrid"].ndim == 3 else read("zgrid", slice(None), slice(3))
    d0, d1 = np.diff(z, axis=1).T
    qv = read("qv", 0, slice(None), slice(2))
    rho = read("rho", 0, slice(None), slice(2))
    theta_m = read("theta", 0, slice(None), 0) * (1.0 + RV / RD * qv[:, 0])
    p = P0 * (RD * rho[:, 0] * theta_m / P0) ** (CP / (CP - RD))
    moist = rho * (1.0 + qv)
    ps = p + 0.5 * G * d0 * (moist[:, 0] - 0.5 * (moist[:, 1] - moist[:, 0]) * d0 / (d0 + d1))
    ds["surface_pressure"][0] = ps.astype(np.float32)
