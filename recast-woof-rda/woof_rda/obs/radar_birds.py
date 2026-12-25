"""Layers of the air in which a radar follows birds, not the wind.

Birds fly on their own, 4 to 11 m/s through the air, north in spring and south in autumn. On eight nights of May, September and
October over Oklahoma City and Fort Worth 24 to 53 % of the radial winds under 2.5 km were more than 6 m/s off HRRR (July: 2 to
4 %); beside balloons such layers missed by 5.3 m/s where HRRR missed by 2.5. The test needs a wind that does not come from the
radar, HRRR's; without it nothing is taken out.
"""
from __future__ import annotations

import math
import time
from typing import Callable, List, Tuple

import numpy as np

BIRD_RANGE_M = 40_000.0           # the wind of a layer is fitted to the gates this near the radar (along the ground)
LAYER_M = 500.0

# Looked for in the months of migration from sunset until the sun stands 20 degrees high, and at no other hour: over Florida at
# 17:15 UTC on 20 August 2026, among storms, the same test took 3,492 of 64,590 winds, and nothing there says they were birds.
# A layer is theirs when the winds scatter about one wind, a fifth of its gates have a correlation under 0.95 (rain has more), the
# echo is weak, and the wind fitted to it is 3 m/s or more off HRRR's.
BIRD_SCATTER_MS = 3.0
BIRD_OFF_MS = 3.0
BIRD_LOW_RHO = 0.95
BIRD_LOW_RHO_SHARE = 0.2
BIRD_MAX_DBZ = 20.0
# On a night of heavy migration the lowest kilometre flies in good order: gates scatter by 2.1 to 2.9 m/s while the fitted wind
# is 6 to 10 m/s off (five volumes in May and October). A layer 4 m/s off with half its gates of low correlation is theirs
# whatever its scatter, and their echo reaches 30 dBZ.
BIRD_MONTHS = (3, 4, 5, 6, 8, 9, 10, 11)
BIRD_ORDER_OFF_MS = 4.0
BIRD_ORDER_LOW_RHO_SHARE = 0.5
BIRD_ORDER_MAX_DBZ = 30.0


def sun_elevation_deg(lat_deg: float, lon_deg: float, t_utc: float) -> Tuple[float, bool]:
    """Height of the sun over the horizon (good to 0.3 degree) and whether it is before local noon."""
    d = t_utc / 86400.0 - 10957.5                                    # days from 2000-01-01 12 UTC
    g = math.radians((357.529 + 0.98560028 * d) % 360.0)
    q = (280.459 + 0.98564736 * d) % 360.0
    lam = math.radians(q + 1.915 * math.sin(g) + 0.020 * math.sin(2.0 * g))
    eps = math.radians(23.439)
    dec = math.asin(math.sin(eps) * math.sin(lam))
    ra = math.degrees(math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam)))
    hour = (280.46062 + 360.98564737 * d + lon_deg - ra + 180.0) % 360.0 - 180.0
    la = math.radians(lat_deg)
    up = math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(math.radians(hour))
    return math.degrees(math.asin(up)), hour < 0.0


def flying(lat_deg: float, lon_deg: float, t_utc: float) -> bool:
    """A night or early morning in the months of migration."""
    if time.gmtime(t_utc).tm_mon not in BIRD_MONTHS:
        return False
    up, morning = sun_elevation_deg(lat_deg, lon_deg, t_utc)
    return up < (20.0 if morning else 0.0)


def layer_of(height_m, site_m: float):
    """Number of the 500 m layer above the antenna."""
    return np.floor((np.asarray(height_m, dtype=np.float64) - site_m) / LAYER_M).astype(np.int64)


def layer_wind(x: np.ndarray, vr: np.ndarray, group: np.ndarray):
    """One wind through the gates of a layer, whichever tilt they came from: (u, v), the scatter about it and the gates used; None
    where they do not lie round enough of the circle. ``x`` holds each gate's direction (east, north, up).

    Gates of one 10 degree sector of one tilt (``group``) count as one, because neighbours share their error; the vertical speed
    is a third unknown held near zero, which low tilts cannot tell. A gate three times the scatter off is left out once."""
    use = np.arange(vr.size)
    fit = None
    for _ in range(2):
        if use.size < 25:
            return None
        ids, back, n = np.unique(group[use], return_inverse=True, return_counts=True)
        full = n >= 3
        if np.unique(ids[full] % 36).size < 12:                      # a third of the circle
            return None
        mean = lambda a: (np.bincount(back, weights=a) / n)[full]
        a = np.stack([mean(x[use, c]) for c in range(3)], axis=1)
        normal = a.T @ a + np.diag([0.0, 0.0, 0.16])
        if np.linalg.cond(normal[:2, :2]) > 50.0:
            return None
        wind = np.linalg.solve(normal, a.T @ mean(vr[use]))
        miss = vr[use] - x[use] @ wind
        scatter = float(np.sqrt(np.mean(miss * miss)))
        fit = (float(wind[0]), float(wind[1]), scatter, use)
        keep = np.abs(miss) <= 3.0 * max(scatter, 1.0)
        if keep.all():
            break
        use = use[keep]
    return fit


def bird_layers(
    az_rad: np.ndarray, el_rad: np.ndarray, height_m: np.ndarray, vr: np.ndarray, sweep: np.ndarray, low_rho: np.ndarray,
    dbz: np.ndarray, site_m: float, wind_at: Callable[[float], Tuple[float, float]],
) -> List[int]:
    """The 500 m layers above the antenna in which the radar follows birds. ``wind_at`` gives HRRR's wind over the radar."""
    layer = layer_of(height_m, site_m)
    group = sweep.astype(np.int64) * 36 + np.floor(np.degrees(az_rad) % 360.0 / 10.0).astype(np.int64) % 36
    x = np.stack([np.sin(az_rad) * np.cos(el_rad), np.cos(az_rad) * np.cos(el_rad), np.sin(el_rad)], axis=1).astype(np.float64)
    out: List[int] = []
    for k in np.unique(layer[layer >= 0]):
        at = np.flatnonzero(layer == k)
        fit = layer_wind(x[at], vr[at].astype(np.float64), group[at])
        if fit is None:
            continue
        u, v, scatter, used = fit
        bu, bv = wind_at(float(height_m[at[used]].mean()))
        off, share, echo = math.hypot(u - bu, v - bv), float(low_rho[at].mean()), float(np.median(dbz[at]))
        loose = scatter >= BIRD_SCATTER_MS and share >= BIRD_LOW_RHO_SHARE and echo < BIRD_MAX_DBZ and off >= BIRD_OFF_MS
        if loose or (share >= BIRD_ORDER_LOW_RHO_SHARE and echo < BIRD_ORDER_MAX_DBZ and off >= BIRD_ORDER_OFF_MS):
            out.append(int(k))
    return out
