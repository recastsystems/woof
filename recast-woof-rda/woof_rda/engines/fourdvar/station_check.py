"""Leaves out station reports that no weather explains, before the network correction and before the cost (proposed; unit 06).

A report's departure is report less the forecast's own 2 m or 10 m value at its cell and time.  It is left out when it lies beyond
the limit both from the forecast and from the middle departure of the five nearest other stations (within ``REACH_KM``, three at
least; with fewer the forecast alone decides, at 1.5 times the limit).  The limits are wide on purpose: a thunderstorm's cold air
is 6 to 13 K colder than what is around it and air behind a dry line 10 to 25 K drier, and both are what the analysis is for.
THE BREAKAGE THIS PREVENTS: an airport with a broken sensor (Scottsboro, Alabama, -15.5 C among 18 to 20 C, 17 May 2024 06Z; Kennett,
Missouri, dew point -38 C among 18 to 19 C) entered with full weight; the limit at 3 errors caps its pull, it does not end it.
"""
from __future__ import annotations
from typing import Any, Dict, Sequence
import numpy as np

T_K, DRY_K, MOIST_K, WIND_MS, REACH_KM = 15.0, 25.0, 10.0, 20.0, 150.0


def _dew(q: np.ndarray) -> np.ndarray:                 # dew point (K) of a mixing ratio at 1000 hPa; only differences are used
    x = np.log(np.maximum(q, 1e-6) * 1.0e5 / (0.622 + q) / 611.2)
    return 243.5 * x / (17.67 - x) + 273.15


def _beyond(x: np.ndarray, low: float, high: float) -> np.ndarray:
    return (np.abs(x) > high) if np.iscomplexobj(x) else (x < -low) | (x > high)


def wrong_reports(station: np.ndarray, xyz_km: np.ndarray, dep: np.ndarray, low: float, high: float) -> np.ndarray:
    """True for every report to leave out; ``dep`` is NaN where the report is not used anyway (wind as a complex number)."""
    ok = np.isfinite(dep)
    out = np.zeros(len(dep), dtype=bool)
    if not ok.any():
        return out
    _, first, back = np.unique(station[ok], return_index=True, return_inverse=True)
    n = np.bincount(back)
    mean = np.bincount(back, dep[ok].real) / n + (1j * np.bincount(back, dep[ok].imag) / n if np.iscomplexobj(dep) else 0.0)
    pos = xyz_km[ok][first]
    middle = np.full(len(n), np.nan, dtype=mean.dtype)
    for i in range(len(n)):
        d = np.linalg.norm(pos - pos[i], axis=1)
        d[i] = np.inf
        near = np.argsort(d, kind="stable")[:5]
        near = near[d[near] <= REACH_KM]
        if len(near) >= 3:
            middle[i] = np.median(mean[near].real) + (1j * np.median(mean[near].imag) if np.iscomplexobj(mean) else 0.0)
    d, m = dep[ok], middle[back]
    alone = np.isnan(m)
    out[ok] = np.where(alone, _beyond(d, 1.5 * low, 1.5 * high), _beyond(d, low, high) & _beyond(d - np.where(alone, 0, m), low, high))
    return out


def check_station_reports(slots: Sequence[Any], geom: Any) -> Dict[str, Any]:
    """Puts the weight of wrong reports to 0 in the window's station slots; returns their names and counts for the receipt."""
    import cupy as cp
    live = [s for s in slots if s is not None and s.n_obs > 0]
    if not live or any(getattr(s, "bg_t_outer", None) is None for s in live):
        return {"checked": False}
    host = lambda a: np.asarray(a.get() if hasattr(a, "get") else a)
    cat = lambda k: np.concatenate([host(getattr(s, k)) for s in live])
    station = np.concatenate([np.asarray(s.station, dtype=str) for s in live])
    cell = cat("cell_idx").astype(np.int64)
    la, lo = (np.radians(np.asarray(x, dtype=np.float64)[cell]) for x in (geom.lat_deg, geom.lon_deg))
    xyz = 6371.0 * np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    f = lambda k: cat(k).astype(np.float64)
    use = {k: cat(k) > 0 for k in ("valid_t", "valid_qv", "valid_uv")}
    dep = {"valid_t": f("t_obs") - f("bg_t_outer"), "valid_qv": _dew(f("qv_obs")) - _dew(f("bg_qv_outer")),
           "valid_uv": (f("u_obs") - f("bg_u_outer")) + 1j * (f("v_obs") - f("bg_v_outer"))}
    limits = {"valid_t": (T_K, T_K), "valid_qv": (DRY_K, MOIST_K), "valid_uv": (WIND_MS, WIND_MS)}
    bad = {k: wrong_reports(station, xyz, np.where(use[k], dep[k], np.nan), *limits[k]) for k in dep}
    bad["valid_qv"] |= bad["valid_t"] & use["valid_qv"]                      # one instrument gives both
    info: Dict[str, Any] = {"checked": True, "limits": {"temperature_k": T_K, "dew_point_drier_k": DRY_K, "dew_point_moister_k": MOIST_K, "wind_m_s": WIND_MS}}
    names, back = np.unique(station, return_inverse=True)
    cuts = np.cumsum([int(s.n_obs) for s in live])[:-1]
    for k, label in (("valid_t", "temperature"), ("valid_qv", "dew_point"), ("valid_uv", "wind")):
        info[label] = {"reports_left_out": int(bad[k].sum()), "stations": sorted(set(station[bad[k]].tolist()))[:20]}
        if bad[k].any():
            w = f(k)
            before, w = np.bincount(back, w), np.where(bad[k], 0.0, w)
            after = np.bincount(back, w, minlength=len(names))
            w *= (before / np.where(after > 0, after, 1.0))[back]           # what is left of a station still counts as one station
            for s, v in zip(live, np.split(w, cuts)):
                setattr(s, k, cp.asarray(v.astype(np.float32)))
    return info
