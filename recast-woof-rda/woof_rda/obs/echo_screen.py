# Copyright 2026 WOOF-RDA Contributors
# Licensed under the Apache License, Version 2.0
"""Weak shallow radar return (insects, sea-breeze fine lines, residual clutter) is not rain.

THE BREAKAGE THIS PREVENTS: `build-obs` marked every gate of 5 dBZ or more as echo. On a summer afternoon more than half
of those gates were boundary-layer return of 5 to 15 dBZ, so the 4D-Var was told to build rain there, and the no-echo
reports were pushed out of the same places.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.spatial import cKDTree

EARTH_KM = 6371.229


def _chord_xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    return EARTH_KM * np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def screen_weak_echo(
    lat: np.ndarray,
    lon: np.ndarray,
    height_m: np.ndarray,
    dbz: np.ndarray,
    is_clear_air: np.ndarray,
    *,
    rain_dbz: float = 25.0,
    deep_dbz: float = 10.0,
    deep_height_m: float = 4000.0,
    radius_km: float = 8.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Turn echo gates with no precipitation near them into no-echo reports. Uses the radar volume alone.

    An echo gate stays as it is when, within ``radius_km`` (horizontal) in the same window, some gate has ``rain_dbz``
    or more at any height, or ``deep_dbz`` or more above ``deep_height_m``. Every other echo gate becomes 0 dBZ with the
    clear-air flag set. Gates already flagged as clear air are not touched. Returns new arrays and a receipt.
    """
    dbz = np.array(dbz, copy=True)
    clear = np.asarray(is_clear_air).astype(bool).copy()
    lat, lon, height_m = (np.asarray(a, dtype=np.float64) for a in (lat, lon, height_m))
    if not (lat.shape == lon.shape == height_m.shape == dbz.shape == clear.shape) or lat.ndim != 1:
        raise ValueError("lat, lon, height_m, dbz and is_clear_air must be 1-D arrays of one length")
    echo = np.flatnonzero(~clear)
    rain = ~clear & ((dbz >= rain_dbz) | ((height_m > deep_height_m) & (dbz >= deep_dbz)))
    if echo.size == 0:
        weak = echo
    elif not rain.any():
        weak = echo
    else:
        xyz = _chord_xyz(lat, lon)
        dist, _ = cKDTree(xyz[rain]).query(xyz[echo], distance_upper_bound=radius_km, workers=-1)
        weak = echo[~np.isfinite(dist)]
    dbz[weak] = 0.0
    clear[weak] = True
    return dbz, clear, {
        "echo_gates": int(echo.size), "turned_to_no_echo": int(weak.size), "rain_dbz": rain_dbz, "deep_dbz": deep_dbz,
        "deep_height_m": deep_height_m, "radius_km": radius_km,
    }
