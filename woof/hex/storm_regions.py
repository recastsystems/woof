"""Storm-shaped fine regions on one global mesh, placed from guidance fields and sized to a cell budget.

``woof hex zoom --storms --cycle YYYY-MM-DDTHH --work-dir DIR`` (or ``woof hex mesh-plan --storms ...``) reads the
guidance from the GFS run of that cycle itself and builds and runs the globe; ``python -m woof.hex.storm_regions
--guidance FIELDS.npz --budget-cells N --background-km KM --out SPEC.json`` writes the spec from an archive.

Given guidance fields on a regular latitude/longitude grid (a global forecast's precipitation, 10 m wind and gust
maxima, minimum sea-level pressure, 850 hPa absolute vorticity and CAPE over a window, and a land mask), this
module

1. scores each grid point's severity (:func:`severity`) and finds the active storms: smoothed severity maxima,
   weighted toward land and coasts within 150 km of land, at least ``min_separation_km`` apart
   (:func:`find_storms`);
2. fits each storm an oriented ellipse around its active points (:func:`fit_ellipse`), so an elongated front or
   band costs the cells of its own shape, not of the circle around it;
3. ranks storms by integrated severity times their land/coast share, and adds them one at a time, each at the
   finest spacing it may take, while the generator's own count of the whole mesh stays inside the budget
   (:func:`allocate`);
4. writes the chosen regions as one resolution spec: for each storm the halving ladder around its ellipse
   (:func:`woof.hex.mesh_shape.shape_ladder_spec`), all ladders merged coarsest first (:func:`region_spec`), the
   spec ``woof hex mesh-plan --spec SPEC --global-mesh`` builds;
5. follows each storm into a later window's guidance (:func:`follow`), for the next mesh of a cycle.

The cell count is the generator's (``rw_mpas_mesh --geometry 2 --dry-run`` through
:func:`woof.hex.swath.sizing.dry_run`, the count the global mesh door builds), not an area estimate: a budget held
to an estimate overran it by the ladders' overlap.  Any other counter may be passed (``count=``).

Where it came from: the live global storm-following cycle of 22 Nov 2026 (three box sizes, 4 to 11 storms at 3 km
and 1.5 km on 377,000 to 961,000 cells), whose targeter this is, with its paths, labels and box sizes taken out.
Nothing here reads model state at run time; following a storm inside a running forecast is
:mod:`woof.hex.storm_tracker`.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

EARTH_RADIUS_KM = 6371.0088
OMEGA = 7.292115e-5

#: The guidance fields, by the key a guidance archive (``.npz``) stores them under for a 24 h window.
GUIDANCE_KEYS = dict(precip_mm="precip_24h_mm", wind10_ms="wind10_24h_max_ms", gust_ms="gust_24h_max_ms",
                     mslp_hpa="mslp_24h_min_hpa", absv850="absv850_24h_max", cape="cape_24h_max")
#: The same fields for each short window of a cycle (leading axis: window), as :func:`follow` reads them.
WINDOW_KEYS = dict(precip_mm="precip_3h_mm", wind10_ms="wind10_3h_ms", gust_ms="gust_3h_ms",
                   mslp_hpa="mslp_3h_hpa", absv850="absv850_3h", cape="cape_3h")


@dataclass(frozen=True)
class Guidance:
    """Window extremes on a regular grid: ``lats`` and ``lons`` (degrees, 1-D), every field (lat, lon)."""

    lats: np.ndarray
    lons: np.ndarray
    land: np.ndarray
    precip_mm: np.ndarray
    wind10_ms: np.ndarray
    gust_ms: np.ndarray
    mslp_hpa: np.ndarray
    absv850: np.ndarray
    cape: np.ndarray
    hours: float = 24.0

    def __post_init__(self):
        shape = (len(self.lats), len(self.lons))
        for name in ("land", "precip_mm", "wind10_ms", "gust_ms", "mslp_hpa", "absv850", "cape"):
            value = np.asarray(getattr(self, name))
            if value.shape != shape:
                raise ValueError(f"guidance field {name} is {value.shape}, the grid is {shape}")
            if not np.isfinite(value).all():
                raise ValueError(f"guidance field {name} is not finite")

    @classmethod
    def from_mapping(cls, fields: Mapping[str, Any], *, window: int | None = None) -> "Guidance":
        """From an archive's keys: the 24 h extremes (``window=None``) or short window ``window``."""
        keys = GUIDANCE_KEYS if window is None else WINDOW_KEYS
        values = {name: np.asarray(fields[key]) if window is None else np.asarray(fields[key])[window]
                  for name, key in keys.items()}
        return cls(lats=np.asarray(fields["lats"], dtype=np.float64), lons=np.asarray(fields["lons"], dtype=np.float64),
                   land=np.asarray(fields["land_mask"]), hours=24.0 if window is None else 3.0, **values)


@dataclass(frozen=True)
class Storm:
    """One storm's ellipse (centre, semi-axes, major-axis azimuth clockwise from north) and its ranking."""

    lat: float
    lon: float
    semi_major_km: float
    semi_minor_km: float
    azimuth_deg: float
    priority: float = 0.0
    severity_integral: float = 0.0
    land_fraction: float = 0.0
    coast_fraction: float = 0.0
    max_precip_mm: float = 0.0
    max_wind10_ms: float = 0.0
    min_mslp_hpa: float = 0.0
    spacing_km: float | None = None

    @property
    def area_km2(self) -> float:
        return math.pi * self.semi_major_km * self.semi_minor_km


#: The GFS 0.5 degree records the guidance is read from: (.idx name, .idx level) -> the field each feeds.
GFS_RECORDS = {("UGRD", "10 m above ground"): "u10", ("VGRD", "10 m above ground"): "v10",
               ("GUST", "surface"): "gust", ("PRMSL", "mean sea level"): "mslp", ("ABSV", "850 mb"): "absv850",
               ("CAPE", "surface"): "cape", ("LAND", "surface"): "land"}


def gfs_guidance(cycle: str, work: Path, *, hours: int = 24, every: int = 3,
                 log: Callable[[str], None] = print) -> Guidance:
    """The ``hours`` window's guidance from the GFS 0.5 degree run ``cycle`` (``YYYY-MM-DDTHH``).

    Every ``every`` hours to ``hours`` the records of :data:`GFS_RECORDS` are cut from the public bucket by the file's
    ``.idx`` byte ranges and decoded by the engine's Rust GRIB bridges; the window's extremes are kept (wind speed,
    gust, CAPE and the size of the 850 hPa absolute vorticity at their highest, sea-level pressure at its lowest) and
    the rain is the run's own accumulation from its start to ``hours``."""
    import datetime as _dt
    from .hillclimb import bench_fields, bench_truth
    from .hillclimb.bench_common import http_get, http_text

    start = _dt.datetime.strptime(str(cycle)[:13], "%Y-%m-%dT%H")
    exes = bench_truth.bridges()
    work.mkdir(parents=True, exist_ok=True)
    window: dict[str, np.ndarray] = {}
    for lead in range(every, int(hours) + 1, every):
        url = bench_truth.gfs_url(start, lead)
        rows = bench_truth._idx_rows(http_text(url + ".idx"))
        picked: list[tuple[str, tuple[int, int]]] = []
        for i, (offset, name, level, when) in enumerate(rows):
            field = GFS_RECORDS.get((name, level))
            if (name, level) == ("APCP", "surface") and lead == int(hours) and when.startswith("0-"):
                field = "precip"
            if field is None or any(field == seen for seen, _ in picked) or i + 1 == len(rows):
                continue
            picked.append((field, (offset, rows[i + 1][0] - 1)))
        missing = {*GFS_RECORDS.values(), *(["precip"] if lead == int(hours) else [])} - {f for f, _ in picked}
        if missing:
            raise ValueError(f"{url}.idx lists no {sorted(missing)} (the storm guidance reads "
                             f"{sorted(GFS_RECORDS)} and the run's rain from its start)")
        grib = work / f"gfs.f{lead:03d}.grb2"
        with open(grib, "wb") as out:
            for k, (_, byte_range) in enumerate(picked):
                part = http_get(url, work / f"gfs.f{lead:03d}.{k:02d}", byte_range=byte_range)
                out.write(part.read_bytes())
                part.unlink()
        decoded = bench_fields.grib_decode(exes["dump"], exes["inventory"], grib, work / f"dump.f{lead:03d}")
        grib.unlink()
        if len(decoded) != len(picked):
            raise ValueError(f"{url}: {len(picked)} records were cut and {len(decoded)} decoded")
        values = {field: array for (field, _), (_, array) in zip(picked, decoded)}
        for field, value, keep in (("wind10_ms", np.hypot(values["u10"], values["v10"]), np.fmax),
                                   ("gust_ms", values["gust"], np.fmax), ("cape", values["cape"], np.fmax),
                                   ("mslp_hpa", values["mslp"] / 100.0, np.fmin),
                                   ("absv850", np.abs(values["absv850"]), np.fmax)):
            window[field] = value if field not in window else keep(window[field], value)
        window.setdefault("land", values["land"])
        if "precip" in values:
            window["precip_mm"] = values["precip"]
        log(f"storm guidance: GFS {cycle} +{lead} h read")
    ny, nx = window["land"].shape
    return Guidance(lats=np.linspace(-90.0, 90.0, ny), lons=np.arange(nx) * (360.0 / nx), hours=float(hours),
                    **window)


def guidance_archive(guidance: Guidance) -> dict[str, np.ndarray]:
    """``guidance`` under the keys an archive stores (:meth:`Guidance.from_mapping` reads it back)."""
    return dict(lats=guidance.lats, lons=guidance.lons, land_mask=guidance.land,
                **{key: getattr(guidance, name) for name, key in GUIDANCE_KEYS.items()})


def wrap_lon(lon):
    return (np.asarray(lon, dtype=np.float64) + 180.0) % 360.0 - 180.0


def distance_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(wrap_lon(lon2 - lon1)) / 2) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def _plane_km(lat0, lon0, lats, lons):
    """A local equirectangular plane about (lat0, lon0), km; adequate inside one storm's 420 km."""
    x = np.radians(wrap_lon(lons - lon0)) * EARTH_RADIUS_KM * np.cos(np.radians(0.5 * (lats + lat0)))
    return x, np.radians(lats - lat0) * EARTH_RADIUS_KM


def cell_areas_km2(lats, lons):
    dlat, dlon = abs(float(lats[1] - lats[0])), abs(float(lons[1] - lons[0]))
    top, bottom = np.clip(lats + dlat / 2, -90, 90), np.clip(lats - dlat / 2, -90, 90)
    band = EARTH_RADIUS_KM ** 2 * np.radians(dlon) * np.abs(np.sin(np.radians(top)) - np.sin(np.radians(bottom)))
    return np.repeat(band[:, None], len(lons), axis=1)


def land_and_coast(guidance: Guidance, *, coast_km=150.0, lat_range=(-60.0, 65.0)) -> np.ndarray:
    """Land (fraction >= 0.15) and sea within ``coast_km`` of it, between the latitudes people live."""
    from scipy.spatial import cKDTree
    lat, lon = np.meshgrid(guidance.lats, guidance.lons, indexing="ij")
    inside = (lat >= lat_range[0]) & (lat <= lat_range[1])
    land = (np.asarray(guidance.land) >= 0.15) & inside
    out = land.copy()
    if not land.any():
        return out

    def xyz(a, b):
        a, b = np.radians(a), np.radians(b)
        return np.column_stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)])
    sea = ~land & inside
    chord, _ = cKDTree(xyz(lat[land], lon[land])).query(xyz(lat[sea], lon[sea]), k=1)
    out[sea] = chord <= 2.0 * math.sin(0.5 * coast_km / EARTH_RADIUS_KM)
    return out


def severity(guidance: Guidance) -> tuple[np.ndarray, np.ndarray]:
    """``(severity, relative vorticity in 1e-4/s)``: rain over 10 mm/24 h (2 mm/3 h), wind over 14 m/s and gusts over
    20 m/s, pressure under 1000 hPa, 850 hPa relative vorticity over 1.5e-4/s, and CAPE where it rains; poleward of
    72 degrees nothing scores."""
    long_window = guidance.hours >= 12.0
    coriolis = np.abs(2.0 * OMEGA * np.sin(np.radians(guidance.lats)))[:, None]
    vorticity = np.maximum(0.0, np.abs(guidance.absv850) - coriolis) * 1e4
    rain = np.maximum(0.0, (guidance.precip_mm - (10.0 if long_window else 2.0)) / (25.0 if long_window else 5.0))
    wind = np.maximum(0.0, (guidance.wind10_ms - 14.0) / 6.0) + 0.5 * np.maximum(0.0, (guidance.gust_ms - 20.0) / 8.0)
    low = np.maximum(0.0, (1000.0 - guidance.mslp_hpa) / 15.0)
    spin = np.maximum(0.0, (vorticity - 1.5) / 1.5)
    unstable = np.where(guidance.precip_mm >= (8.0 if long_window else 1.5),
                        np.maximum(0.0, (guidance.cape - 800.0) / 1200.0), 0.0)
    score = 1.35 * rain + 1.10 * wind + 0.85 * low + 0.70 * spin + 0.45 * unstable
    score[np.abs(guidance.lats) > 72.0, :] = 0.0
    return score.astype(np.float32), vorticity.astype(np.float32)


def fit_ellipse(lats, lons, weights, *, min_major_km=135.0, max_major_km=285.0, min_minor_km=80.0,
                max_minor_km=150.0, max_aspect=3.2) -> tuple[float, float, float, float, float]:
    """``(lat, lon, semi_major_km, semi_minor_km, azimuth_deg)`` of the weighted points: the weighted centroid on the
    sphere, the principal axes of the weighted covariance, each semi-axis the larger of 1.75 standard deviations and
    the 86th percentile of the points' distance along it, clipped to the limits and to ``max_aspect``."""
    lats, lons = np.asarray(lats, dtype=np.float64), np.asarray(lons, dtype=np.float64)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-6)
    total = w.sum()
    a, b = np.radians(lats), np.radians(lons)
    mx, my, mz = (np.sum(w * c) / total for c in (np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)))
    lat0 = math.degrees(math.atan2(mz, math.hypot(mx, my)))
    lon0 = float(wrap_lon(math.degrees(math.atan2(my, mx))))
    x, y = _plane_km(lat0, lon0, lats, lons)
    x, y = x - np.sum(w * x) / total, y - np.sum(w * y) / total
    cov = np.array([[np.sum(w * x * x), np.sum(w * x * y)], [np.sum(w * x * y), np.sum(w * y * y)]]) / total
    values, vectors = np.linalg.eigh(cov)
    major, minor = vectors[:, 1], vectors[:, 0]
    azimuth = (math.degrees(math.atan2(major[0], major[1])) + 360.0) % 180.0
    along = np.abs(x * major[0] + y * major[1])
    across = np.abs(x * minor[0] + y * minor[1])
    semi_major = max(1.75 * math.sqrt(max(values[1], 1.0)), float(np.percentile(along, 86)))
    semi_minor = max(1.75 * math.sqrt(max(values[0], 1.0)), float(np.percentile(across, 86)))
    semi_major = float(np.clip(semi_major, min_major_km, max_major_km))
    semi_minor = float(np.clip(semi_minor, min_minor_km, min(max_minor_km, semi_major)))
    if semi_major / semi_minor > max_aspect:
        semi_minor = max(min_minor_km, semi_major / max_aspect)
    return lat0, lon0, semi_major, semi_minor, azimuth


def find_storms(guidance: Guidance, *, max_storms=24, min_separation_km=900.0, max_major_km=285.0,
                max_minor_km=150.0, search_km=420.0) -> list[Storm]:
    """The active storms, highest priority first (see the module docstring)."""
    from scipy import ndimage
    lat, lon = np.meshgrid(guidance.lats, guidance.lons, indexing="ij")
    area = cell_areas_km2(guidance.lats, guidance.lons)
    coast = land_and_coast(guidance)
    score, _ = severity(guidance)
    deep = (~coast) & ((guidance.mslp_hpa <= 972.0) | (guidance.wind10_ms >= 25.0)) & (lat > -48.0)
    impact = np.where(coast, 4.2, np.where(deep, 1.8, 0.45)).astype(np.float32)
    impact = np.where(lat < -48.0, 0.15, impact)
    pad = 24
    wrap = lambda f: np.concatenate([f[:, -pad:], f, f[:, :pad]], axis=1)
    smooth = ndimage.gaussian_filter(wrap(score) * wrap(impact), sigma=5.0)[:, pad:-pad]
    peaks = np.argwhere((smooth == ndimage.maximum_filter(smooth, size=(21, 21))) & (smooth >= 0.45))
    peaks = peaks[np.argsort(-smooth[peaks[:, 0], peaks[:, 1]])]
    active = score >= 0.35
    taken: list[tuple[float, float]] = []
    storms: list[Storm] = []
    for i, j in peaks:
        plat, plon = float(guidance.lats[i]), float(wrap_lon(guidance.lons[j]))
        if abs(plat) > 66.0 or any(distance_km(plat, plon, a, b) < min_separation_km for a, b in taken):
            continue
        box = ((np.abs(lat - plat) <= 5.0) &
               (np.abs(wrap_lon(lon - plon)) <= min(180.0, 5.0 / max(0.25, math.cos(math.radians(plat))))) & active)
        bi, bj = np.where(box)
        if bi.size < 20:
            continue
        x, y = _plane_km(plat, plon, lat[bi, bj], lon[bi, bj])
        near = np.hypot(x, y) <= search_km
        bi, bj = bi[near], bj[near]
        if bi.size < 16:
            continue
        clat, clon, a, b, az = fit_ellipse(lat[bi, bj], lon[bi, bj], score[bi, bj] * area[bi, bj],
                                           max_major_km=max_major_km, max_minor_km=max_minor_km)
        if any(distance_km(clat, clon, s.lat, s.lon) < 0.85 * min_separation_km for s in storms):
            continue
        taken.append((plat, plon))
        x, y = _plane_km(clat, clon, lat[bi, bj], lon[bi, bj])
        t = math.radians(az)
        u, v = x * math.sin(t) + y * math.cos(t), x * math.cos(t) - y * math.sin(t)
        inside = (u / a) ** 2 + (v / b) ** 2 <= 1.05
        if inside.sum() < 10:
            inside = np.ones(bi.size, dtype=bool)
        ii, jj = bi[inside], bj[inside]
        cells = area[ii, jj]
        total = max(float(cells.sum()), 1.0)
        land_share = float(cells[np.asarray(guidance.land)[ii, jj] >= 0.15].sum() / total)
        coast_share = float(cells[coast[ii, jj]].sum() / total)
        integral = float(np.sum(score[ii, jj] * cells) / 1e5)
        intense = float(guidance.mslp_hpa[ii, jj].min()) <= 972.0 or float(guidance.wind10_ms[ii, jj].max()) >= 25.0
        weight = 0.35 + 3.8 * coast_share
        if intense:
            weight = max(1.4, weight)
        if clat < -48.0:
            weight *= 0.20
        storms.append(Storm(lat=round(clat, 3), lon=round(clon, 3), semi_major_km=round(a, 1),
                            semi_minor_km=round(b, 1), azimuth_deg=round(az, 1), priority=round(integral * weight, 3),
                            severity_integral=round(integral, 3), land_fraction=round(land_share, 3),
                            coast_fraction=round(coast_share, 3),
                            max_precip_mm=round(float(guidance.precip_mm[ii, jj].max()), 1),
                            max_wind10_ms=round(float(guidance.wind10_ms[ii, jj].max()), 1),
                            min_mslp_hpa=round(float(guidance.mslp_hpa[ii, jj].min()), 1)))
        if len(storms) >= max_storms:
            break
    return sorted(storms, key=lambda s: -s.priority)


def ladder_km(fine_km: float, background_km: float) -> list[float]:
    """The halving rungs from ``fine_km`` up to the last below 0.65 of the background, coarsest first."""
    rungs, spacing = [], float(fine_km)
    while spacing < 0.65 * background_km:
        rungs.append(spacing)
        spacing *= 2.0
    if not rungs:
        raise ValueError(f"a {fine_km} km region is not finer than 0.65 of the {background_km} km background")
    return rungs[::-1]


def region_spec(name: str, storms: Sequence[Storm], *, background_km: float, transition_factor: float = 15.0,
                ring_factor: float = 2.2) -> dict[str, Any]:
    """One resolution spec: each storm's ellipse ladder at its own ``spacing_km``, all rows coarsest first."""
    from . import mesh_shape
    if not storms:
        raise ValueError("a storm-region spec needs at least one storm")
    regions: list[dict[str, Any]] = []
    for storm in storms:
        if storm.spacing_km is None:
            raise ValueError("every storm needs its spacing_km (allocate gives it)")
        drawn = mesh_shape.ellipse_row(storm.lat, storm.lon, storm.semi_major_km, storm.semi_minor_km,
                                       storm.azimuth_deg)
        regions.extend(mesh_shape.shape_ladder_spec(
            drawn, rungs_km=ladder_km(storm.spacing_km, background_km), background_km=background_km,
            transition_factor=transition_factor, ring_factor=ring_factor, name=name)["regions"])
    regions.sort(key=lambda row: -row["spacing_km"])
    return {"name": name, "background_km": float(background_km), "regions": regions}


def generator_cells(spec: Mapping[str, Any]) -> int:
    """The global mesh generator's own count for ``spec`` (geometry 2, as the global mesh door builds)."""
    from .swath.sizing import dry_run
    receipt = dry_run(spec, generator_words=("--geometry", "2"))
    return int(receipt.get("predicted_cells", receipt.get("target_cells")))


def census_cells(spec: Mapping[str, Any]) -> int:
    """The planner's count for ``spec``: the area integral of geometry 2's field (:func:`woof.hex.mesh_ask.census`).

    About a second whatever the spec, where the generator's dry run grows with every region (measured on a 30 km
    globe: one storm 1.8 s, six 57 s), and 1 to 3 per cent above the generator's count on those specs, so a trial
    it fits the generator fits too.  THE BREAKAGE THIS PREVENTS: ``zoom --storms`` and ``mesh-plan --storms``
    priced every storm they tried with the generator, one core each, and one count took over 20 minutes at a
    million cells."""
    from . import mesh_ask
    return int(mesh_ask.census({"spec": dict(spec), "generator": {"geometry": 2}, "zones": []})["columns"])


@dataclass
class Allocation:
    storms: list[Storm]
    spec: dict[str, Any] | None
    cells: int | None
    trials: list[dict[str, Any]]


def allocate(storms: Sequence[Storm], *, budget_cells: int, background_km: float, spacings_km=(3.0,),
             finest_count: int = 0, max_regions: int = 8, finest_axes_km=(220.0, 125.0),
             transition_factor: float = 15.0, ring_factor: float = 2.2, name: str = "storm_regions",
             count: Callable[[Mapping[str, Any]], int] = census_cells,
             confirm: Callable[[Mapping[str, Any]], int] | None = None) -> Allocation:
    """Add storms in priority order while the whole mesh stays within ``budget_cells``.

    ``spacings_km`` are the fine spacings a storm may take, finest first; the finest is given to at most
    ``finest_count`` storms (its ellipse capped at ``finest_axes_km``), the others take the next.  A storm that does
    not fit at any spacing is skipped and the next one is tried.  ``trials`` records every count asked.

    Every trial is priced with ``count`` (the planner's count by default).  ``confirm`` (the generator's count, from
    the doors) is asked once, for the spec chosen: ``cells`` is its count, and should it pass the budget the last
    storm added comes out and the rest is confirmed again.
    """
    spacings = sorted(float(s) for s in spacings_km)
    chosen: list[Storm] = []
    trials: list[dict[str, Any]] = []
    spec, cells, finest_used = None, None, 0
    for storm in storms:
        if len(chosen) >= max_regions:
            break
        allowed = spacings if (len(spacings) > 1 and finest_used < finest_count) else spacings[-1:]
        for spacing in allowed:
            candidate = replace(storm, spacing_km=spacing)
            if len(spacings) > 1 and spacing == spacings[0]:
                candidate = replace(candidate, semi_major_km=min(candidate.semi_major_km, finest_axes_km[0]),
                                    semi_minor_km=min(candidate.semi_minor_km, finest_axes_km[1]))
            trial = region_spec(name, chosen + [candidate], background_km=background_km,
                                transition_factor=transition_factor, ring_factor=ring_factor)
            n = int(count(trial))
            trials.append(dict(lat=candidate.lat, lon=candidate.lon, spacing_km=spacing, cells=n, fits=n <= budget_cells))
            if n <= budget_cells:
                chosen.append(candidate)
                spec, cells = trial, n
                finest_used += int(len(spacings) > 1 and spacing == spacings[0])
                break
    while spec is not None and confirm is not None:
        n = int(confirm(spec))
        trials.append(dict(confirmed_regions=len(chosen), cells=n, fits=n <= budget_cells))
        if n <= budget_cells:
            cells = n
            break
        chosen = chosen[:-1]
        spec = region_spec(name, chosen, background_km=background_km, transition_factor=transition_factor,
                           ring_factor=ring_factor) if chosen else None
        cells = None
    return Allocation(chosen, spec, cells, trials)


def follow(storms: Sequence[Storm], window: Guidance, *, first: bool = False, max_shift_km: float = 240.0) -> list[Storm]:
    """Each storm moved to its severity core in a later window: the centroid of severity^1.5 above the window's 75th
    percentile within ``max_shift_km`` (380 km for the ``first`` window), Gaussian-weighted by distance (240 km).  A
    storm with no score of 0.2 near it stays where it was.  Shape and spacing are kept."""
    lat, lon = np.meshgrid(window.lats, window.lons, indexing="ij")
    area = cell_areas_km2(window.lats, window.lons)
    score, _ = severity(window)
    radius = 380.0 if first else float(max_shift_km)
    out = []
    for storm in storms:
        reach = radius / 111.0 + 1.0
        box = ((np.abs(lat - storm.lat) <= reach) &
               (np.abs(wrap_lon(lon - storm.lon)) <= min(180.0, reach / max(0.25, math.cos(math.radians(storm.lat))))))
        bi, bj = np.where(box)
        x, y = _plane_km(storm.lat, storm.lon, lat[bi, bj], lon[bi, bj])
        r = np.hypot(x, y)
        near = r <= radius
        bi, bj, r = bi[near], bj[near], r[near]
        s = score[bi, bj]
        if s.size == 0 or s.max() < 0.20:
            out.append(storm)
            continue
        core = s >= max(0.15, float(np.percentile(s, 75)))
        w = s[core] ** 1.5 * area[bi[core], bj[core]] * np.exp(-0.5 * (r[core] / 240.0) ** 2)
        a, b = np.radians(lat[bi[core], bj[core]]), np.radians(lon[bi[core], bj[core]])
        mx, my, mz = (float(np.sum(w * c) / w.sum()) for c in (np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)))
        out.append(replace(storm, lat=round(math.degrees(math.atan2(mz, math.hypot(mx, my))), 3),
                           lon=round(float(wrap_lon(math.degrees(math.atan2(my, mx)))), 3)))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m woof.hex.storm_regions", description=__doc__.split("\n\n")[0])
    p.add_argument("--guidance", type=Path, required=True, help="archive (.npz) of the guidance fields "
                   "(lats, lons, land_mask and the 24 h keys of woof.hex.storm_regions.GUIDANCE_KEYS)")
    p.add_argument("--budget-cells", type=int, required=True, help="the whole mesh's cell budget")
    p.add_argument("--background-km", type=float, required=True)
    p.add_argument("--spacing-km", type=float, action="append", default=None,
                   help="a fine spacing a storm may take (repeat; default 3)")
    p.add_argument("--finest-count", type=int, default=0, help="storms that may take the finest spacing")
    p.add_argument("--max-regions", type=int, default=8)
    p.add_argument("--max-major-km", type=float, default=285.0)
    p.add_argument("--max-minor-km", type=float, default=150.0)
    p.add_argument("--transition-factor", type=float, default=15.0)
    p.add_argument("--ring-factor", type=float, default=2.2)
    p.add_argument("--name", default="storm_regions")
    p.add_argument("--out", type=Path, required=True, help="the resolution spec (woof hex mesh-plan --spec)")
    p.add_argument("--receipt", type=Path, default=None)
    a = p.parse_args(argv)
    with np.load(a.guidance, allow_pickle=False) as archive:
        guidance = Guidance.from_mapping({k: archive[k] for k in archive.files})
    storms = find_storms(guidance, max_major_km=a.max_major_km, max_minor_km=a.max_minor_km)
    result = allocate(storms, budget_cells=a.budget_cells, background_km=a.background_km,
                      spacings_km=tuple(a.spacing_km or (3.0,)), finest_count=a.finest_count,
                      max_regions=a.max_regions, transition_factor=a.transition_factor,
                      ring_factor=a.ring_factor, name=a.name, confirm=generator_cells)
    if result.spec is None:
        raise SystemExit(f"no storm fits {a.budget_cells:,} cells at {a.background_km} km background")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result.spec, indent=1) + "\n", encoding="utf-8")
    receipt = dict(schema="hexcore.storm-regions/v1", budget_cells=a.budget_cells, cells=result.cells,
                   storms=[asdict(s) for s in result.storms], candidates=len(storms), trials=result.trials,
                   spec=str(a.out))
    if a.receipt is not None:
        a.receipt.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("cells", "budget_cells", "candidates")} |
                     {"regions": [(s.lat, s.lon, s.spacing_km) for s in result.storms]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
