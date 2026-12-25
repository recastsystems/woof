# SPDX-License-Identifier: Apache-2.0
"""What an investigation reads from a run: a low's centre and depth, a box's mean surface pressure, a box's rain and
where it fell, its 2 m temperature and 10 m wind.  From history frames, or from an init (an analysis used as truth).

Reading only: nothing here changes a forecast.  Fields come through woof's NetCDF bridge; the reductions are numpy
over one frame's cells (tens of milliseconds at 60 km).  Mean sea-level pressure is woof.hex.storm_tracker's
hypsometric reduction (6.5 K/km mean layer, equal to the surface pressure over the sea), applied the same way to a
forecast frame and to an analysis init, so a forecast and its truth are diagnosed alike.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

EARTH_RADIUS_KM = 6371.229
RD, CP, CV, RV, P0 = 287.0, 1004.5, 717.5, 461.6, 1.0e5

HISTORY_RE = re.compile(r"(?:^|-)history\.(\d{4}-\d{2}-\d{2})_(\d{2})\.(\d{2})\.(\d{2})\.nc$")
STATE_RE = re.compile(r"^mpasout\.(\d{4}-\d{2}-\d{2})_(\d{2})\.(\d{2})\.(\d{2})\.nc$")

#: Measure kinds, the words a reader sees, their units, and which way is "deeper / more".
MEASURES: dict[str, dict[str, str]] = {
    "low_depth": {"words": "central mean sea-level pressure of the low", "units": "hPa"},
    "high_strength": {"words": "central mean sea-level pressure of the high", "units": "hPa"},
    "ps_box": {"words": "mean surface pressure over the box", "units": "hPa"},
    "rain_box": {"words": "mean rain over the box", "units": "mm"},
    "rain_centroid_lon": {"words": "longitude of the rain's centre of mass in the box", "units": "deg"},
    "rain_centroid_lat": {"words": "latitude of the rain's centre of mass in the box", "units": "deg"},
    "t2m_box": {"words": "mean 2 m temperature over the box", "units": "K"},
    "wind10_max": {"words": "strongest 10 m wind in the box", "units": "m/s"},
    "wind10_mean": {"words": "mean 10 m wind speed over the box", "units": "m/s"},
}

#: The measures, by their short names, whose question's gradient is of another quantity than it asks about (the playbook's adjoint_metric).
#: For the others, a low's or a high's depth, an edit's effect on the mean surface pressure answers the question.
SHORT = {"rain_box": "rain", "rain_centroid_lon": "place of the rain", "rain_centroid_lat": "place of the rain",
         "t2m_box": "2 m temperature", "wind10_max": "strongest 10 m wind", "wind10_mean": "10 m wind"}
#: The smallest change of a measure that counts as one, in its own units.
SMALLEST = {"rain_box": 0.005, "rain_centroid_lon": 0.005, "rain_centroid_lat": 0.005, "t2m_box": 0.005, "wind10_max": 0.02,
            "wind10_mean": 0.005}


def measure_words(numbers: Mapping[str, Any]) -> str:
    """A question's measure in words, rain with the hours it is counted over.  THE BREAKAGE THIS PREVENTS (20 Dec 2026): 24 hours of rain were
    reported as the rain "in the window", which in the same report is the gradient's 3 hours."""
    kind = (numbers.get("measure") or {}).get("kind")
    words = MEASURES.get(kind, {}).get("words", kind or "measure")
    hours = numbers.get("rain_hours")
    return words + (f" in the {hours:g} hours to the hour asked about" if hours else "")


class MeasureError(RuntimeError):
    """A measure that cannot be read from the files given, with the reason named."""


def unit_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    a, b = np.radians(np.asarray(lat_deg, float)), np.radians(np.asarray(lon_deg, float))
    return np.stack((np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)), axis=-1)


def distance_km(lat_deg, lon_deg, lat0: float, lon0: float) -> np.ndarray:
    p = unit_xyz(lat_deg, lon_deg)
    q = unit_xyz(np.array([lat0]), np.array([lon0]))[0]
    return EARTH_RADIUS_KM * np.arccos(np.clip(p @ q, -1.0, 1.0))


def wrap180(lon):
    return (np.asarray(lon, float) + 180.0) % 360.0 - 180.0


def in_region(lat: np.ndarray, lon: np.ndarray, region: Mapping[str, Any]) -> np.ndarray:
    """Cells inside a region: {"circle": {lat, lon, radius_km}} or {"box": {south, north, west, east}}."""
    if "circle" in region:
        c = region["circle"]
        return distance_km(lat, lon, float(c["lat"]), float(c["lon"])) <= float(c["radius_km"])
    if "box" in region:
        b = region["box"]
        west, east = float(b["west"]), float(b["east"])
        rel = wrap180(lon - west)
        span = (east - west) % 360.0 or 360.0
        return (lat >= float(b["south"])) & (lat <= float(b["north"])) & (rel >= 0.0) & (rel <= span)
    raise MeasureError(f"a region is a circle or a box, not {sorted(region)}")


def box_around(lat: float, lon: float, half_lat: float = 5.0, half_lon_km: float | None = None) -> dict:
    """A lat-lon box about a point: half_lat degrees north and south, the same distance east and west."""
    half_lon = half_lat / max(math.cos(math.radians(lat)), 0.2) if half_lon_km is None else \
        half_lon_km / (111.2 * max(math.cos(math.radians(lat)), 0.2))
    return {"box": {"south": round(lat - half_lat, 3), "north": round(lat + half_lat, 3),
                    "west": round(float(wrap180(lon - half_lon)), 3), "east": round(float(wrap180(lon + half_lon)), 3)}}


@dataclass
class Frame:
    """One frame's surface view of a run (or of an analysis init)."""
    path: Path
    valid: datetime | None
    lat: np.ndarray
    lon: np.ndarray
    area: np.ndarray
    neighbours: np.ndarray | None
    psfc_hpa: np.ndarray
    mslp_hpa: np.ndarray
    t2m_k: np.ndarray | None = None
    rain_mm: np.ndarray | None = None
    wind10: np.ndarray | None = None
    kind: str = "history"
    terrain_m: np.ndarray | None = None
    extra: dict = field(default_factory=dict)


def _xtime(raw) -> datetime | None:
    raw = np.asarray(raw).reshape(-1)
    text = b"".join(raw.astype("S1")) if raw.dtype.kind in "SU" and raw.dtype.itemsize == 1 else raw[0]
    text = text.decode() if isinstance(text, bytes) else str(text)
    try:
        return datetime.strptime(text.strip("\0 ")[:19], "%Y-%m-%d_%H:%M:%S")
    except ValueError:
        return None


def _open(path: Path):
    from woof.netcdf_bridge import open_dataset
    return open_dataset(Path(path))


_GEOMETRY: dict[str, dict] = {}


def run_grid(path: Path) -> Path | None:
    """The mesh grid of the run a frame belongs to (RUN/global-plan.json paths.grid), for frames that carry no
    geometry (the forecast's cuda-history frames carry latitude and longitude only)."""
    for folder in (path.parent, path.parent.parent, path.parent.parent.parent):
        plan = folder / "global-plan.json"
        if plan.is_file():
            import json
            grid = (json.loads(plan.read_text(encoding="utf-8")).get("paths") or {}).get("grid")
            if grid and Path(grid).is_file():
                return Path(grid)
    return None


def geometry(grid: Path) -> dict:
    key = str(Path(grid).resolve())
    if key not in _GEOMETRY:
        with _open(Path(grid)) as ds:
            v = ds.variables
            _GEOMETRY[key] = {"areaCell": np.asarray(v["areaCell"][:], float).reshape(-1),
                              "cellsOnCell": np.asarray(v["cellsOnCell"][:]),
                              "nEdgesOnCell": np.asarray(v["nEdgesOnCell"][:]).reshape(-1)}
    return _GEOMETRY[key]


def read_frame(path: Path | str, grid: Path | str | None = None) -> Frame:
    """A history frame (cuda-history or history), a state file (mpasout) or an init as a Frame; MSLP diagnosed the
    same way for all of them."""
    from ..storm_tracker import sea_level_pressure
    path = Path(path)
    with _open(path) as ds:
        v = ds.variables

        def get(*names):
            for name in names:
                if name in v:
                    return np.asarray(v[name][:])
            return None

        def lowest(name):
            """The lowest model level of a (Time,) cells x levels field, read alone where the reader slices (a frame's
            3-D fields are 36 MB each at 60 km; a track reads 25 frames)."""
            var = v[name]
            try:
                a = np.asarray(var[..., 0])
            except (TypeError, IndexError, ValueError, NotImplementedError):
                a = np.asarray(var[:])
                return a.reshape(-1, a.shape[-1])[:, 0]
            return a.reshape(-1)

        lat = np.degrees(get("latCell").astype(float)).reshape(-1)
        lon = wrap180(np.degrees(get("lonCell").astype(float))).reshape(-1)
        n = lat.size
        area, nbr, n_on = get("areaCell"), get("cellsOnCell"), get("nEdgesOnCell")
        psfc = get("surface_pressure", "psfc").reshape(-1).astype(float)
        terrain = lowest("zgrid").astype(float) if "zgrid" in v else get("ter").reshape(-1).astype(float)
        theta1 = lowest("theta").astype(float)
        if "pressure" in v:
            p1 = lowest("pressure").astype(float)
            kind = "history"
        elif "pressure_p" in v and "pressure_base" in v:
            p1 = (lowest("pressure_p") + lowest("pressure_base")).astype(float)
            kind = "state"
        else:   # an init: the equation of state on the lowest layer (rho is dry density, theta_m = theta (1 + Rv/Rd qv))
            rho1 = lowest("rho").astype(float)
            qv1 = lowest("qv").astype(float) if "qv" in v else 0.0
            p1 = P0 * (RD * rho1 * theta1 * (1.0 + RV / RD * qv1) / P0) ** (CP / CV)
            kind = "init"
        t1 = theta1 * (p1 / P0) ** (RD / CP)
        mslp = sea_level_pressure(psfc, terrain, t1) / 100.0
        t2m = get("t2m", "t2")
        rain = None
        if "rainnc" in v:
            rain = get("rainnc").reshape(-1).astype(float) + (get("rainc").reshape(-1).astype(float)
                                                              if "rainc" in v else 0.0)
        u10, v10 = get("u10"), get("v10")
        wind = np.hypot(u10.reshape(-1), v10.reshape(-1)).astype(float) if u10 is not None and v10 is not None else None
        valid = _xtime(get("xtime")) if "xtime" in v else None
    if area is None or nbr is None:
        grid = Path(grid) if grid is not None else run_grid(path)
        if grid is None:
            raise MeasureError(f"{path} carries no mesh geometry and no run plan names its grid")
        g = geometry(grid)
        if g["areaCell"].size != n:
            raise MeasureError(f"{path}: {n} cells, its run's grid {grid} has {g['areaCell'].size}")
        area, nbr, n_on = g["areaCell"], g["cellsOnCell"], g["nEdgesOnCell"]
    neighbours = nbr.astype(np.int64) - 1
    if n_on is not None:   # padding past each cell's own edge count is not a neighbour
        pad = np.arange(neighbours.shape[1])[None, :] >= np.asarray(n_on).reshape(-1, 1)
        neighbours = np.where(pad, -1, neighbours)
    return Frame(path=path, valid=valid, lat=lat, lon=lon, area=np.asarray(area, float).reshape(-1),
                 neighbours=neighbours, psfc_hpa=psfc / 100.0, mslp_hpa=mslp,
                 t2m_k=None if t2m is None else t2m.reshape(-1).astype(float), rain_mm=rain, wind10=wind, kind=kind,
                 terrain_m=terrain)


def history_frames(run_dir: Path | str, pattern=None) -> dict[datetime, Path]:
    """Every history frame of a global-door run folder (RUN/forecast/cuda-history.*.nc or history.*.nc; with
    ``pattern`` STATE_RE, the state files mpasout.*.nc), by valid time."""
    run_dir = Path(run_dir)
    roots = [run_dir / "forecast", run_dir]
    out: dict[datetime, Path] = {}
    rx = pattern or HISTORY_RE
    for root in roots:
        if not root.is_dir():
            continue
        for p in root.glob("*.nc"):
            m = rx.search(p.name)
            if m:
                out[datetime.strptime(f"{m.group(1)} {m.group(2)}:{m.group(3)}:{m.group(4)}",
                                      "%Y-%m-%d %H:%M:%S")] = p
        if out:
            break
    if not out:   # a door that nests its forecast deeper (mesh-plan --run, hillclimb edit's members)
        for p in sorted(run_dir.glob("*/*.nc")) + sorted(run_dir.glob("*/*/*.nc")):
            m = rx.search(p.name)
            if m:
                out.setdefault(datetime.strptime(f"{m.group(1)} {m.group(2)}:{m.group(3)}:{m.group(4)}",
                                                 "%Y-%m-%d %H:%M:%S"), p)
    return dict(sorted(out.items()))


def frame_at(run_dir: Path | str, valid: datetime) -> Path:
    frames = history_frames(run_dir)
    if valid not in frames:
        have = ", ".join(t.strftime("%m-%d %HZ") for t in list(frames)[-6:]) or "none"
        raise MeasureError(f"{run_dir}: no history frame valid at {valid:%Y-%m-%d %HZ} (last frames: {have})")
    return frames[valid]


def local_minima(frame: Frame, values: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Cells lower than every neighbour (and inside ``mask``)."""
    if frame.neighbours is None:
        raise MeasureError(f"{frame.path}: no cellsOnCell, so no local minimum can be found")
    nb = frame.neighbours
    vals = np.where(nb >= 0, values[np.clip(nb, 0, None)], np.inf)
    low = values < vals.min(axis=1)
    return np.nonzero(low & (mask if mask is not None else True))[0]


def lows(frame: Frame, region: Mapping[str, Any] | None = None, *, max_hpa: float = 1012.0,
         min_sep_km: float = 800.0, n: int = 12) -> list[dict]:
    """The deepest closed lows (local MSLP minima) in a region, at least min_sep_km apart, deepest first."""
    mask = in_region(frame.lat, frame.lon, region) if region else None
    cells = local_minima(frame, frame.mslp_hpa, mask)
    cells = cells[frame.mslp_hpa[cells] <= max_hpa]
    return _apart(frame, cells[np.argsort(frame.mslp_hpa[cells])], min_sep_km, n)


def _apart(frame: Frame, cells: np.ndarray, min_sep_km: float, n: int) -> list[dict]:
    """The first ``n`` of these cells, in their order, that lie at least min_sep_km from every one taken before."""
    out: list[dict] = []
    for c in cells:
        if all(distance_km(np.array([frame.lat[c]]), np.array([frame.lon[c]]), o["lat"], o["lon"])[0] >= min_sep_km
               for o in out):
            out.append({"lat": round(float(frame.lat[c]), 2), "lon": round(float(frame.lon[c]), 2),
                        "mslp_hpa": round(float(frame.mslp_hpa[c]), 2), "cell": int(c)})
        if len(out) >= n:
            break
    return out


def highs(frame: Frame, region: Mapping[str, Any] | None = None, *, min_hpa: float = 1016.0,
          min_sep_km: float = 800.0, n: int = 12) -> list[dict]:
    """The strongest closed highs (local MSLP maxima) in a region, at least min_sep_km apart, strongest first."""
    mask = in_region(frame.lat, frame.lon, region) if region else None
    cells = local_minima(frame, -frame.mslp_hpa, mask)
    cells = cells[frame.mslp_hpa[cells] >= min_hpa]
    return _apart(frame, cells[np.argsort(-frame.mslp_hpa[cells])], min_sep_km, n)


def centre_near(frame: Frame, lat: float, lon: float, search_km: float, *, high: bool = False) -> dict:
    """The lowest (or highest) MSLP cell within search_km of a point: the feature's centre in this frame."""
    d = distance_km(frame.lat, frame.lon, lat, lon)
    near = np.nonzero(d <= search_km)[0]
    if near.size == 0:
        raise MeasureError(f"no cell within {search_km:g} km of {lat:.2f},{lon:.2f}")
    vals = frame.mslp_hpa[near]
    c = int(near[np.argmax(vals) if high else np.argmin(vals)])
    return {"lat": round(float(frame.lat[c]), 2), "lon": round(float(frame.lon[c]), 2),
            "mslp_hpa": round(float(frame.mslp_hpa[c]), 2), "cell": c,
            "moved_km": round(float(d[c]), 1)}


def area_mean(values: np.ndarray, area: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        raise MeasureError("the region holds no cell")
    return float((values[mask] * area[mask]).sum() / area[mask].sum())


def track_back(run_dir: Path | str, end_valid: datetime, lat: float, lon: float, *, start: datetime | None = None,
               search_km: float = 650.0) -> list[dict]:
    """The low's centre at every frame from end_valid back to the start: each frame's minimum within search_km of
    the next frame's centre."""
    frames = history_frames(run_dir)
    times = [t for t in frames if t <= end_valid and (start is None or t >= start)]
    out: list[dict] = []
    at_lat, at_lon = lat, lon
    for t in reversed(times):
        f = read_frame(frames[t])
        c = centre_near(f, at_lat, at_lon, search_km if out else 400.0)
        c["valid"] = t.strftime("%Y-%m-%dT%H")
        out.append(c)
        at_lat, at_lon = c["lat"], c["lon"]
    return list(reversed(out))


def measure(frame: Frame, spec: Mapping[str, Any], *, earlier: Frame | None = None) -> dict:
    """One measure on one frame.  ``spec``: {"kind", and for a centre "lat", "lon", "search_km"; for a box
    "region"}.  ``earlier``: the frame at the window's start, for rain over a window."""
    kind = spec["kind"]
    if kind in ("low_depth", "high_strength"):
        c = centre_near(frame, float(spec["lat"]), float(spec["lon"]), float(spec.get("search_km", 600.0)),
                        high=kind == "high_strength")
        return {"value": c["mslp_hpa"], "units": "hPa", "centre": c}
    region = spec.get("region")
    if region is None:
        raise MeasureError(f"measure {kind} needs a region")
    mask = in_region(frame.lat, frame.lon, region)
    if kind == "ps_box":
        return {"value": round(area_mean(frame.psfc_hpa, frame.area, mask), 3), "units": "hPa",
                "cells": int(mask.sum())}
    if kind == "t2m_box":
        if frame.t2m_k is None:
            raise MeasureError(f"{frame.path}: no t2m")
        return {"value": round(area_mean(frame.t2m_k, frame.area, mask), 3), "units": "K", "cells": int(mask.sum())}
    if kind in ("wind10_max", "wind10_mean"):
        if frame.wind10 is None:
            raise MeasureError(f"{frame.path}: no u10/v10")
        if kind == "wind10_mean":
            return {"value": round(area_mean(frame.wind10, frame.area, mask), 3), "units": "m/s", "cells": int(mask.sum())}
        c = int(np.nonzero(mask)[0][np.argmax(frame.wind10[mask])])
        return {"value": round(float(frame.wind10[c]), 2), "units": "m/s",
                "at": {"lat": round(float(frame.lat[c]), 2), "lon": round(float(frame.lon[c]), 2)}}
    if kind in ("rain_box", "rain_centroid_lon", "rain_centroid_lat"):
        if frame.rain_mm is None:
            raise MeasureError(f"{frame.path}: no accumulated rain (an analysis carries none)")
        rain = frame.rain_mm - (earlier.rain_mm if earlier is not None and earlier.rain_mm is not None else 0.0)
        known = mask & np.isfinite(rain)              # the rain that fell is blank in a cell the radars do not cover
        if mask.any() and not known.any():
            raise MeasureError(f"{frame.path}: no rain is known in the region")
        mean = area_mean(rain, frame.area, known)
        if kind == "rain_box":
            return {"value": round(mean, 3), "units": "mm", "cells": int(known.sum())}
        wet = mask & (rain >= float(spec.get("wet_mm", 1.0)))
        if not wet.any():
            raise MeasureError("no cell in the box had rain above the wet threshold")
        w = rain[wet] * frame.area[wet]
        xyz = (unit_xyz(frame.lat[wet], frame.lon[wet]) * w[:, None]).sum(axis=0)
        clat = math.degrees(math.atan2(xyz[2], math.hypot(xyz[0], xyz[1])))
        clon = math.degrees(math.atan2(xyz[1], xyz[0]))
        value = clon if kind == "rain_centroid_lon" else clat
        return {"value": round(value, 3), "units": "deg", "centroid": {"lat": round(clat, 3), "lon": round(clon, 3)},
                "box_mean_mm": round(mean, 3)}
    raise MeasureError(f"unknown measure kind {kind!r} (one of {', '.join(MEASURES)})")


def lead_valid(cycle: str, lead_h: float) -> datetime:
    return datetime.strptime(cycle, "%Y-%m-%dT%H") + timedelta(hours=float(lead_h))


def worst_low_errors(forecast: Frame, truth: Frame, region: Mapping[str, Any] | None = None, *,
                     match_km: float = 800.0, n: int = 8, high: bool = False) -> list[dict]:
    """The forecast's lows (or, with ``high``, its highs) matched to the truth's nearest one (within match_km), ordered by
    |depth error|.  Used to pick "this low" when a question does not place it.  THE BREAKAGE ``high`` PREVENTS (by reading, 20 Dec
    2026): a question about a high that named no place was planned on the low with the largest error."""
    out = []
    truth_lows = highs(truth, region, min_hpa=1008.0, n=40) if high else lows(truth, region, max_hpa=1020.0, n=40)
    for low in (highs(forecast, region, n=24) if high else lows(forecast, region, max_hpa=1012.0, n=24)):
        best = None
        for t in truth_lows:
            d = float(distance_km(np.array([low["lat"]]), np.array([low["lon"]]), t["lat"], t["lon"])[0])
            if d <= match_km and (best is None or d < best[0]):
                best = (d, t)
        if best is None:
            continue
        out.append({"forecast": low, "truth": best[1], "position_error_km": round(best[0], 1),
                    "depth_error_hpa": round(low["mslp_hpa"] - best[1]["mslp_hpa"], 2)})
    out.sort(key=lambda r: -abs(r["depth_error_hpa"]))
    return out[:n]


def compare_values(forecast: float, truths: Sequence[tuple[str, float]]) -> list[dict]:
    return [{"truth": name, "truth_value": round(t, 3), "error": round(forecast - t, 3)} for name, t in truths]
