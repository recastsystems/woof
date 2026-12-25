"""Observed snow at the start: an analysis replaces the forcing's snowpack.

Why this module exists
----------------------
Spring snow started far too light from every forcing.  Measured on the raw
source grids against SNOTEL (2023-04-27 12Z; ERA5 2023-04-12 12Z):

* GFS 0.25 deg: 4.0 mm SWE at 32 Sierra sites (observed 1242 mm) and 7.9 mm
  at 51 San Juan sites (observed 530 mm);
* HRRR f00: 531 mm in the Sierra (43 %) at a raw density of 294 kg/m3
  (observed 507), and 20 mm in the San Juans (4 %);
* ERA5: 271 mm at 43 Sierra sites (observed 1188 mm).

Our ingest carries each source faithfully (initial SNOW over raw source SWE
is 1.00 on the ERA5 route; the HRRR and GFS starts match their raw grids
within interpolation), and the source orography sits within 50-300 m of the
sites, so neither units, field choice nor elevation explain it: the forcings
themselves hold that little snow.  A Noah-MP forecast started on them melts
a veneer instead of the April pack.

What it does
------------
Rows of ``woof/data/snow/snow-analysis.v1.json`` (SNODAS over CONUS today)
name an observed daily snow analysis, where to fetch it and how to read it.
For the newest analysis at or before the start (within the row's
``max_age_hours``), every target land cell the analysis covers takes the
analysis's grid-cell mean snow water (kg m-2) and snow depth (m), averaged
over the analysis pixels inside the cell's footprint.  Cells it does not
cover keep the forcing's snow unchanged, with the forcing's own depth rule,
save near the analysis's edge (:func:`_ease_edge`).  The analysis is a daily one:
:func:`carry_to_start` melts it and adds the snow that fell since, up to the
hour of the start.

ERA5's thin snow on high ground is kept only as far as the daily IMS snow map
(the one the lakes' ice is read from) sees it (:func:`keep_seen_snow_on_high_ground`).
Snow a coarse source spreads onto a warm coastal cell that map sees as open
water goes (:func:`clear_snow_the_map_sees_as_sea`).

``WOOF_SNOW_ANALYSIS=off`` (or ``source``) is the opt-out: the forcing's
snow, byte-identical to before this module existed.  An analysis that
cannot be fetched or read falls back to the forcing's snow for that run and
says so on stderr; it never stops a preparation.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time
from typing import Mapping

import numpy as np

_TABLE = Path(__file__).resolve().parent.parent / "data" / "snow" / "snow-analysis.v1.json"
_SCHEMA = "gpuwm-snow-analysis-v1"
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
#: real.exe's depth rule for snow water with no depth (module_initialize_real.F
#: 517-543): 5:1 liquid-to-snow, a 200 kg m-3 initial density.  Written as
#: ``snow / 1000.0 * 5.0`` exactly as woof.ingest.soil applies it.
_DEPTH_RULE_DIVISOR = 1000.0
_DEPTH_RULE_FACTOR = 5.0
#: Air above this (K) melts snow.
_MELTING_POINT_K = 273.15

_RULES: dict | None = None


def load_rules(path: Path | None = None) -> dict:
    global _RULES
    if path is None and _RULES is not None:
        return _RULES
    rules = json.loads(Path(path or _TABLE).read_text(encoding="utf-8"))
    if rules.get("schema") != _SCHEMA:
        raise ValueError(f"{path or _TABLE}: schema is not {_SCHEMA}")
    for row in rules["analyses"]:
        if row.get("format") != "nohrsc-raster-v1":
            raise ValueError(f"snow analysis {row.get('id')}: format "
                             f"{row.get('format')!r} has no reader")
        if set(row["members"]) != {"snow_water", "snow_depth"}:
            raise ValueError(f"snow analysis {row['id']}: members must be "
                             "snow_water and snow_depth")
    if path is None:
        _RULES = rules
    return rules


def _note(message: str, *, warning: bool = False) -> None:
    print(("warning: " if warning else "note: ") + message, file=sys.stderr, flush=True)


def _disabled(rules) -> bool:
    return os.environ.get(rules["opt_out_env"], "").strip().lower() in set(
        rules.get("opt_out_values", ("off",)))


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _fill(template: str, date: datetime) -> str:
    # %b is locale dependent; the archive's folder names are English.
    return template.replace("{date:%b}", _MONTHS[date.month - 1]).format(date=date)


def analysis_times(row, start: datetime) -> list[datetime]:
    """Every analysis at or before ``start`` within the row's max age, newest first.

    The newest one may not be published yet: NSIDC posts the 06Z SNODAS
    analysis at about 14:00Z (measured 2026-11-07 and 11-08, Last-Modified
    14:00:24Z), so a 12Z start asks for an analysis that is not on the
    archive.  The caller falls back to the previous one instead of dropping
    to the forcing's snow (defect: every real-time 06Z-13Z start lost the
    analysis to a 404).
    """

    start = _utc(start)
    candidate = start.replace(hour=int(row["analysis_hour_utc"]), minute=0,
                              second=0, microsecond=0)
    if candidate > start:
        candidate -= timedelta(days=1)
    first = datetime.fromisoformat(row["valid_from"].replace("Z", "+00:00"))
    out = []
    while (start - candidate <= timedelta(hours=float(row["max_age_hours"]))
           and candidate >= first):
        out.append(candidate)
        candidate -= timedelta(days=1)
    return out


def analysis_time(row, start: datetime) -> datetime | None:
    """The newest analysis at or before ``start``, or None past max age."""

    times = analysis_times(row, start)
    return times[0] if times else None


def _cache_root() -> Path:
    explicit = os.environ.get("WOOF_SNOW_ANALYSIS_CACHE")
    if explicit:
        return Path(explicit)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "woof" / "snow-analysis"


def _fetch(row, date: datetime, root: Path) -> Path:
    folder = root / row["id"]
    destination = folder / _fill(row["transport"]["file"], date)
    if destination.is_file() and tarfile.is_tarfile(destination):
        return destination
    folder.mkdir(parents=True, exist_ok=True)
    from urllib.request import Request, urlopen

    url = _fill(row["transport"]["url"], date)
    part = destination.with_name(destination.name + f".part{os.getpid()}")
    request = Request(url, headers={"User-Agent": "gpuwm-snow-analysis"})
    with urlopen(request, timeout=120) as response, part.open("wb") as out:
        while True:
            block = response.read(1 << 22)
            if not block:
                break
            out.write(block)
    if not tarfile.is_tarfile(part):
        part.unlink()
        raise ValueError(f"{url} is not a tar archive")
    os.replace(part, destination)
    return destination


def _header(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            out[key.strip()] = value.strip()
    return out


def read_nohrsc_member(archive: tarfile.TarFile, stem: str):
    """``(values in metres (ny, nx) float64, NaN for no data; header dict)``."""

    names = archive.getnames()

    def member(suffix):
        hits = [n for n in names if Path(n).name.startswith(stem) and n.endswith(suffix)]
        if not hits:
            raise KeyError(f"{stem}{suffix} is not in the archive")
        return gzip.decompress(archive.extractfile(hits[0]).read())

    head = _header(member(".txt.gz").decode("latin-1"))
    ny, nx = int(head["Number of rows"]), int(head["Number of columns"])
    if int(head["Data bytes per pixel"]) != 2:
        raise ValueError(f"{stem}: only 2-byte rasters are read")
    raw = np.frombuffer(member(".dat.gz"), ">i2")
    if raw.size != ny * nx:
        raise ValueError(f"{stem}: {raw.size} pixels, header says {ny} x {nx}")
    raw = raw.reshape(ny, nx)
    units = head["Data units"].lower()
    if not units.startswith("meters"):
        raise ValueError(f"{stem}: units {head['Data units']!r} are not metres")
    divisor = float(units.split("/", 1)[1]) if "/" in units else 1.0
    slope = float(head.get("Data slope", 1.0))
    intercept = float(head.get("Data intercept", 0.0))
    nodata = float(head["No data value"])
    values = (raw.astype(np.float64) * slope + intercept) / divisor
    values[(raw == nodata) | (raw < 0)] = np.nan
    return values, head


def _cell_spacing_m(lat: np.ndarray, lon: np.ndarray) -> float:
    """The target grid spacing, from its own mass points (median neighbour)."""

    if lat.ndim != 2 or min(lat.shape) < 2:
        return 0.0
    p1, p2 = np.radians(lat[:, :-1]), np.radians(lat[:, 1:])
    dl = np.radians(lon[:, 1:] - lon[:, :-1])
    cosine = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl)
    return float(np.median(6371000.0 * np.arccos(np.clip(cosine, -1.0, 1.0))))


def sample_footprint(values: np.ndarray, head: Mapping, lat, lon, spacing_m: float):
    """Mean of the valid analysis pixels inside each target cell's footprint.

    The footprint is ``floor(spacing / (2 * pixel))`` pixels each side of the
    nearest pixel along each axis, pixel widths in metres at the cell's
    latitude.  Returns ``(mean (lat's shape), found mask)``.
    """

    lat = np.asarray(lat, dtype=np.float64)
    lon = ((np.asarray(lon, dtype=np.float64) + 180.0) % 360.0) - 180.0
    x0 = float(head["Benchmark x-axis coordinate"])
    y0 = float(head["Benchmark y-axis coordinate"])
    rx = float(head["X-axis resolution"])
    ry = float(head["Y-axis resolution"])
    ny, nx = values.shape
    col = np.rint((lon - x0) / rx).astype(np.int64)
    row = np.rint((y0 - lat) / ry).astype(np.int64)
    inside = (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
    py = math.radians(ry) * 6371000.0
    px = math.radians(rx) * 6371000.0 * np.maximum(np.cos(np.radians(lat)), 0.05)
    hy = int(spacing_m // (2.0 * py))
    hx_cell = np.floor(spacing_m / (2.0 * px)).astype(np.int64)
    hx = int(hx_cell.max()) if hx_cell.size else 0
    total = np.zeros(lat.shape)
    count = np.zeros(lat.shape)
    for dj in range(-hy, hy + 1):
        jj = np.clip(row + dj, 0, ny - 1)
        for di in range(-hx, hx + 1):
            ii = np.clip(col + di, 0, nx - 1)
            v = values[jj, ii]
            ok = inside & (abs(di) <= hx_cell) & np.isfinite(v)
            total += np.where(ok, v, 0.0)
            count += ok
    found = count > 0
    return np.where(found, total / np.where(found, count, 1.0), np.nan), found


def _sample(values, head, lat, lon, spacing_m):
    """:func:`sample_footprint` for one spacing, or for one per cell: cells of like spacing (within 10 %) go together."""

    if np.ndim(spacing_m) == 0:
        return sample_footprint(values, head, lat, lon, spacing_m)
    mean, found = np.full(lat.shape, np.nan), np.zeros(lat.shape, bool)
    size = np.rint(np.log(np.maximum(spacing_m, 1.0)) / math.log(1.1)).astype(np.int64)
    for one in np.unique(size):
        like = size == one
        mean[like], found[like] = sample_footprint(values, head, lat[like], lon[like], float(np.median(spacing_m[like])))
    return mean, found


#: The records the carry reads from an hourly analysis: index words, GRIB2 discipline, category, parameter, level type.
_CARRY_RECORDS = {
    "air": ("TMP:2 m above ground:anl:", 0, 0, 0, 103),
    "dew": ("DPT:2 m above ground:anl:", 0, 0, 6, 103),
    "water": ("WEASD:surface:anl:", 0, 1, 13, 1),
    "depth": ("SNOD:surface:anl:", 0, 1, 11, 1),
    "land": ("LAND:surface:anl:", 2, 0, 0, 1),
}


def _carry_read(url: str, byte_range: str | None = None) -> bytes:
    from urllib.request import Request, urlopen

    headers = {"User-Agent": "gpuwm-snow-analysis", **({"Range": f"bytes={byte_range}"} if byte_range else {})}
    for attempt in (1, 2, 3):
        try:
            with urlopen(Request(url, headers=headers), timeout=30) as response:
                if byte_range and response.status != 206:
                    raise ValueError(f"{url}: a byte range was answered with HTTP {response.status}")
                return response.read()
        except Exception as error:
            if attempt == 3 or getattr(error, "code", None) in (403, 404):
                raise
            time.sleep(float(attempt))
    raise AssertionError("unreachable")


def _carry_file(carry, hour: datetime, names, root: Path) -> Path:
    """The named records of one hourly analysis as one GRIB2 file, from the first host that has them."""

    destination = root / carry["id"] / f"{hour:%Y%m%d%H}-{'-'.join(names)}.grib2"
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    told = []
    for host in carry["hosts"]:
        url = f"{host}/{carry['path'].format(time=hour)}"
        try:
            lines = _carry_read(url + ".idx").decode("ascii").splitlines()
            starts = [int(line.split(":", 2)[1]) for line in lines]
            payload = b""
            for name in names:
                at = [k for k, line in enumerate(lines) if line.split(":", 3)[3].startswith(_CARRY_RECORDS[name][0])]
                if len(at) != 1:
                    raise ValueError(f"{url}: {len(at)} records of {_CARRY_RECORDS[name][0]}")
                end = str(starts[at[0] + 1] - 1) if at[0] + 1 < len(starts) else ""
                record = _carry_read(url, f"{starts[at[0]]}-{end}")
                if record[:4] != b"GRIB" or record[-4:] != b"7777":
                    raise ValueError(f"{url}: {name} is not one whole GRIB2 record")
                payload += record
        except Exception as error:
            told.append(f"{type(error).__name__}: {error}")
            continue
        part = destination.with_name(f"{destination.name}.{os.getpid()}-{time.time_ns()}.part")
        part.write_bytes(payload)
        os.replace(part, destination)
        return destination
    raise OSError("; ".join(told))


def _carry_decode(path: Path, names):
    """``({name: (ny, nx) float64}, projection)`` of a file :func:`_carry_file` wrote."""

    from woof.grib2_stack import stack_grib2

    select = [dict(key=name, discipline=d, category=c, parameter=p, constituent_type=None, aerosol_type=None,
                   level_type=level, levels=None) for name in names for _, d, c, p, level in (_CARRY_RECORDS[name],)]
    scratch = Path(tempfile.mkdtemp(prefix=".snow-carry-", dir=path.parent))
    try:
        stacked = stack_grib2(path, select, scratch / "decoded")
        projection = stacked[0].projection
        if projection is None:
            raise ValueError(f"{path.name}: expected a Lambert grid")
        return {field.key: np.array(field.array[0], dtype=np.float64) for field in stacked}, dict(projection)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def carry_to_start(row, analysed: datetime, start: datetime, lat, lon, water, depth):
    """The analysis's snow (``water`` kg m-2, ``depth`` m) as it lies at the hour of the start.

    THE BREAKAGE THIS PREVENTS (22 December 2026 21Z, 3 km over the Great Lakes): the 06Z analysis, laid down unchanged
    15 hours later in a thaw, put 2 to 4 inches of snow over lower Michigan where it had gone, and six stations there ran
    13.8 F too cold after two hours.  The other way round, snow that fell after 06Z was missing.

    The row's ``carry`` names an hourly analysis (HRRR).  Between the two hours the snow loses ``melt_mm_per_degree_day``
    for its 2 m temperature above freezing and again for its dew point above freezing (moist air and rain give a melting
    pack their heat), at the pack's own density; and it gains the snow that the hourly analysis itself gained.  The hourly
    analysis's own snow is not taken: it is far too light in the mountains (325 mm where 940 mm is seen) and worse than
    this analysis in a steady cover.  Scores: the row's ``evidence``.

    Returns ``(water, depth, receipt)``; an hour that cannot be read is stepped over, and with none the snow stays as the
    analysis has it, with a warning.
    """

    carry = row.get("carry")
    analysed, start = _utc(analysed), _utc(start)
    hours = (start - analysed).total_seconds() / 3600.0
    if not carry or hours <= 0.0:
        return water, depth, {"hours": 0.0}
    from concurrent.futures import ThreadPoolExecutor

    from woof.ingest.land_state import _donor_grid, _sample_land

    receipt = {"by": carry["id"], "hours": round(hours, 2)}
    try:
        if analysed < datetime.fromisoformat(carry["valid_from"].replace("Z", "+00:00")):
            raise ValueError(f"its archive begins {carry['valid_from']}")
        last = start.replace(minute=0, second=0, microsecond=0)
        whole, warmth = ("air", "dew", "water", "depth", "land"), ("air", "dew")
        step, between = timedelta(hours=int(carry["step_hours"])), []
        while analysed + step * (len(between) + 1) < last:
            between.append(analysed + step * (len(between) + 1))
        unread = {}

        def read(hour, names):
            try:
                path = _carry_file(carry, hour, names, _cache_root())
                try:
                    return _carry_decode(path, names)
                except Exception:
                    path.unlink(missing_ok=True)
                    raise
            except Exception as error:
                unread[f"{hour:%Y-%m-%dT%H}Z"] = f"{type(error).__name__}: {error}"
                return None

        with ThreadPoolExecutor(max_workers=8) as pool:
            first = pool.submit(read, analysed, whole)
            middle = [pool.submit(read, hour, warmth) for hour in between]
            end, end_hour = read(last, whole), last
            while end is None and end_hour - timedelta(hours=1) > analysed:
                end_hour -= timedelta(hours=1)      # the start's own hour is not posted yet
                end = read(end_hour, whole)
            first, middle = first.result(), [item.result() for item in middle]
        if first is None or end is None:
            raise OSError("; ".join(f"{hour} {why}" for hour, why in sorted(unread.items())))
        projection, land = first[1], first[0]["land"] > 0.5
        series = [(analysed, first[0])] + [(hour, item[0]) for hour, item in zip(between, middle)
                                           if item is not None and hour < end_hour] + [(end_hour, end[0])]
        melted = np.zeros(land.shape)
        for name, rate in carry["melt_mm_per_degree_day"].items():
            warm = [(hour, np.maximum(fields[name] - _MELTING_POINT_K, 0.0)) for hour, fields in series]
            for (h0, w0), (h1, w1) in zip(warm, warm[1:]):
                melted += float(rate) * (h1 - h0).total_seconds() / 86400.0 * 0.5 * (w0 + w1)
            # After the last hour there is: its warmth for the first three hours, then the mean one of the way so far.
            rest = (start - end_hour).total_seconds() / 86400.0
            melted += float(rate) * min(rest, 0.125) * warm[-1][1]
            if rest > 0.125:
                way = sum((h1 - h0).total_seconds() * 0.5 * (w0 + w1) for (h0, w0), (h1, w1) in zip(warm, warm[1:]))
                melted += float(rate) * (rest - 0.125) * way / (end_hour - analysed).total_seconds()
        gained = np.maximum(end[0]["water"] - first[0]["water"], 0.0)
        deeper = np.where(gained > 0.0, np.maximum(end[0]["depth"] - first[0]["depth"], 0.0), 0.0)
        x, y = _donor_grid(projection, carry["earth_radius_m"]).latlon_to_ij(lat, lon)
        (melt, fresh, fresh_depth), found = _sample_land(
            np.stack([melted, gained, deeper]), land, np.asarray(x) - 1.0, np.asarray(y) - 1.0,
            int(carry["search_radius_cells"]))
    except Exception as error:  # a per-run fallback, loudly
        _note(f"snow: the analysis of {analysed:%Y-%m-%d %H}Z could not be carried to the start "
              f"({type(error).__name__}: {error}); it is laid down as it was {hours:.0f} h before", warning=True)
        return water, depth, {**receipt, "not_carried": f"{type(error).__name__}: {error}"}
    old_water = np.maximum(np.nan_to_num(np.asarray(water, dtype=np.float64)), 0.0)
    old_depth = np.maximum(np.nan_to_num(np.asarray(depth, dtype=np.float64)), 0.0)
    melt, fresh, fresh_depth = (np.where(found, field, 0.0).astype(np.float64) for field in (melt, fresh, fresh_depth))
    left = np.maximum(old_water - melt, 0.0)
    new_water = left + fresh
    new_depth = old_depth * left / np.where(old_water > 0.0, old_water, 1.0) + fresh_depth
    changed = np.isfinite(water) & (new_water != old_water)
    light, heavy = (float(value) for value in carry["density_kg_m3"])
    new_depth = np.where(new_depth > 0.0, np.clip(new_depth, new_water / heavy, new_water / light),
                         new_water / _DEPTH_RULE_DIVISOR * _DEPTH_RULE_FACTOR)
    cells = max(int(np.count_nonzero(np.isfinite(water))), 1)
    receipt.update(
        last_hour=f"{end_hour:%Y-%m-%dT%H}Z", hours_not_read=dict(sorted(unread.items())),
        cells_melting=int(np.count_nonzero(changed & (left < old_water))),
        cells_melted_bare=int(np.count_nonzero(changed & (old_water > 0.0) & (new_water <= 0.0))),
        cells_with_new_snow=int(np.count_nonzero(changed & (fresh > 0.0))),
        mean_melted_kg_m2=round(float((old_water - left).sum()) / cells, 2),
        mean_new_kg_m2=round(float(np.where(np.isfinite(water), fresh, 0.0).sum()) / cells, 2))
    _note(f"snow: the analysis of {analysed:%Y-%m-%d %H}Z carried {hours:.0f} h to the start by {carry['id']}: "
          f"{receipt['mean_melted_kg_m2']} kg/m2 melted ({receipt['cells_melted_bare']} cell(s) now bare), "
          f"{receipt['mean_new_kg_m2']} kg/m2 of new snow on {receipt['cells_with_new_snow']} cell(s)")
    return (np.where(changed, new_water, water), np.where(changed, new_depth, depth), receipt)


def _ease_edge(row, lat, lon, covered, open_land, old, new, rim=None):
    """The analysis's correction, faded out over the source's snow beyond the analysis's edge.

    THE BREAKAGE THIS PREVENTS: a step in the snow along the Canadian border, the analysis on one side and the source on
    the other.  A cell the analysis does not reach, where the source has snow, takes the mean correction of the 16 nearest
    cells at the edge, whole beside it and none ``edge_km`` away, up to ``edge_most`` times the source's snow (a dusting
    beside a deep pack stays thin); ground the source has bare stays bare.  ``old`` and ``new`` are (water, depth);
    ``rim`` names the cells at the edge, found on the grid when it is None.  Returns ``(water, depth, cells changed)``.
    """

    reach = float((row.get("carry") or {}).get("edge_km", 0.0)) * 1000.0
    asked = open_land & (old[0] > 0.0)
    if reach <= 0.0 or not asked.any() or not covered.any():
        return new[0], new[1], 0
    from scipy.spatial import cKDTree

    def points(where):
        p, q = np.radians(lat[where]), np.radians(lon[where])
        return 6371000.0 * np.stack([np.cos(p) * np.cos(q), np.cos(p) * np.sin(q), np.sin(p)], axis=-1)

    if rim is None:
        from scipy.ndimage import binary_dilation

        rim = covered & binary_dilation(~covered, iterations=4)
    count = min(16, int(np.count_nonzero(rim)))
    if count == 0:
        return new[0], new[1], 0
    away, which = cKDTree(points(rim)).query(points(asked), k=count, distance_upper_bound=reach)
    away, which = away.reshape(-1, count), which.reshape(-1, count)
    near = np.isfinite(away)
    share = np.clip(1.0 - away[:, 0] / reach, 0.0, 1.0)
    out = []
    for before, after in zip(old, new):
        correction = np.append((after - before)[rim], 0.0)[np.where(near, which, int(np.count_nonzero(rim)))]
        mean = correction.sum(axis=1) / np.maximum(near.sum(axis=1), 1)
        eased = np.array(after, dtype=np.float64, copy=True)
        eased[asked] = np.clip(before[asked] + np.where(near[:, 0], share, 0.0) * mean,
                               0.0, float(row["carry"]["edge_most"]) * before[asked])
        out.append(eased)
    light, heavy = (float(value) for value in row["carry"]["density_kg_m3"])
    depth = out[1]
    moved = asked & (out[0] != old[0])
    depth[moved] = np.clip(depth[moved], out[0][moved] / heavy, out[0][moved] / light)
    return out[0], depth, int(np.count_nonzero(moved))


def snow_on_a_mesh(lat, lon, valid_time: datetime, *, spacing_m, land, neighbours, water, depth):
    """A start's snow on any mesh: the newest analysis carried to ``valid_time`` where it covers land, eased beyond its edge.

    One value per cell: ``lat``, ``lon`` (degrees), ``spacing_m``, ``land`` (bool), ``water`` (kg m-2) and ``depth`` (m) of the
    source; ``neighbours`` is (cells, n) cell numbers, negative where there is none.  Returns ``(water, depth, receipt)``, or
    ``(None, None, receipt)`` with the reason in ``receipt["analysis"]`` when nothing is replaced.
    """

    rules = load_rules()
    if _disabled(rules):
        return None, None, {"analysis": f"off ({rules['opt_out_env']})"}
    lat, land = np.asarray(lat, dtype=np.float64), np.asarray(land, bool)
    lon = ((np.asarray(lon, dtype=np.float64) + 180.0) % 360.0) - 180.0
    old = tuple(np.asarray(value, dtype=np.float64) for value in (water, depth))
    start, reasons = _utc(valid_time), []
    for row in rules["analyses"]:
        dates = analysis_times(row, start)
        if not dates:
            reasons.append(f"{row['id']}: no analysis within {row['max_age_hours']} h before {start:%Y-%m-%d %H}Z "
                           f"(archive from {row['valid_from']})")
            continue
        box = row["coverage_box"]
        cells = np.flatnonzero(land & (lat >= box["lat"][0]) & (lat <= box["lat"][1])
                               & (lon >= box["lon"][0]) & (lon <= box["lon"][1]))
        if not cells.size:
            reasons.append(f"{row['id']}: the mesh lies outside its coverage")
            continue
        read, tried = _read_newest(row, dates, lat[cells], lon[cells], np.asarray(spacing_m, dtype=np.float64)[cells])
        if read is None:
            reasons.append(f"{row['id']}: " + "; ".join(tried))
            _note(f"snow: analysis {row['id']} unavailable for this start ({'; '.join(tried)}); the source's snow stays",
                  warning=True)
            continue
        date, path, swe, deep, found = read
        if not found.any():
            reasons.append(f"{row['id']}: covers none of this mesh's land")
            continue
        at = cells[found]
        swe, deep, carried = carry_to_start(row, date, start, lat[at], lon[at], 1000.0 * swe[found], deep[found])
        swe = np.maximum(np.nan_to_num(swe), 0.0)
        deep = np.where(swe > 0.0, np.maximum(np.nan_to_num(deep), 0.0), 0.0)
        thin = (swe > 0.0) & (deep * 1000.0 < swe)
        deep = np.where(thin, swe / _DEPTH_RULE_DIVISOR * _DEPTH_RULE_FACTOR, deep)
        covered = np.zeros(lat.shape, bool)
        covered[at] = True
        new = tuple(value.copy() for value in old)
        new[0][at], new[1][at] = swe, deep
        # The covered cells within four rings of one that is not, as on a grid.
        neighbours = np.asarray(neighbours, dtype=np.int64)
        outside = ~covered
        for _ in range(4):
            outside = outside | (outside[np.maximum(neighbours, 0)] & (neighbours >= 0)).any(axis=1)
        out_water, out_depth, eased = _ease_edge(row, lat, lon, covered, land & ~covered, old, new, rim=covered & outside)
        return out_water, out_depth, {
            "analysis": row["id"], "analysis_time": f"{date:%Y-%m-%dT%H}Z", "newer_analyses_unreadable": tried,
            "file": str(path), "land_cells_covered": int(at.size),
            "water_mean_before_kg_m2": round(float(old[0][at].mean()), 2),
            "water_mean_after_kg_m2": round(float(swe.mean()), 2),
            "depth_rule_cells": int(np.count_nonzero(thin)), "carried_to_start": carried,
            "cells_eased_beyond_the_edge": eased}
    return None, None, {"analysis": "none: " + "; ".join(reasons)}


def _read_newest(row, dates, lat, lon, spacing_m):
    """``((date, path, water m, depth m, found), tried)`` of the first of ``dates`` that can be read, or ``(None, tried)``."""

    tried = []
    for date in dates:
        try:
            path = _fetch(row, date.replace(tzinfo=None), _cache_root())
            with tarfile.open(path) as archive:
                swe_m, head = read_nohrsc_member(archive, _fill(row["members"]["snow_water"], date))
                depth_m, head_d = read_nohrsc_member(archive, _fill(row["members"]["snow_depth"], date))
            if swe_m.shape != depth_m.shape or any(
                    head[k] != head_d[k] for k in ("Benchmark x-axis coordinate", "Benchmark y-axis coordinate",
                                                   "X-axis resolution", "Y-axis resolution")):
                raise ValueError("snow water and snow depth rasters are on different grids")
            swe, found = _sample(swe_m, head, lat, lon, spacing_m)
            depth, _ = _sample(depth_m, head, lat, lon, spacing_m)
        except Exception as error:  # try the previous analysis, then the forcing, loudly
            tried.append(f"{date:%Y-%m-%d %H}Z {type(error).__name__}: {error}")
            continue
        return (date, path, swe, depth, found), tried
    return None, tried


def _land(fields, landmask, lake_mask, shape):
    from woof.ingest.soil import _host

    source = landmask if landmask is not None else fields.get("LANDMASK", fields.get("LANDSEA"))
    land = np.ones(shape, bool) if source is None else _host(source) >= 0.5
    return land if lake_mask is None else land & ~_host(lake_mask).astype(bool)


#: ECMWF's snow analysis takes the satellite snow map below this height only (m).  Thinner snow than this is less than a
#: whole cover for the land schemes (kg m-2).  The map's share of snow is taken over this width (m), from ERA5's own spacing.
_HIGH_GROUND_M, _THIN_SNOW_MM, _SHARE_WIDTH_M = 1500.0, 50.0, 28000.0
#: The share of seen snow from which a cell keeps all of its own.
_WHOLE_FROM = 0.5


def keep_seen_snow_on_high_ground(fields, *, context, landmask=None, lake_mask=None, observed=None):
    """ERA5's thin snow on high ground, kept as far as the day's IMS map sees snow there.

    ERA5's snow above 1,500 m is its model's own: a few millimetres over most of Tibet, where the map has bare ground.
    A land scheme takes 5 mm for a cover of a half, and the 2 m air starts that much colder.  THE BREAKAGE THIS PREVENTS (27 November 2026
    00Z): snow on 89 % of the land above 3,000 m in Tibet where GFS has 33 %, and 2 m air up to 12 C colder than from GFS
    after six hours of a 120 km globe.

    A land cell above ``_HIGH_GROUND_M`` with less than ``_THIN_SNOW_MM`` of snow water, where the map sees snow on less
    than half of the 28 km round it, has its water and depth multiplied by twice that share.  On ERA5's own grid the error
    in the snow cover that Noah makes of the water, Tibet above 3,000 m against the map, falls from 0.21, 0.24 and 0.26 to
    0.09, 0.15 and 0.13 (10 February, 5 May and 27 November 2026), and between 1,500 and 3,000 m in the rest of the
    hemisphere from 0.14, 0.09 and 0.15 to 0.11, 0.07 and 0.11.  ECMWF's open data needs none of this.

    The same rule in woof hex, 24 h at 120 km from 27 November and 10 February 2026 00Z, against 2 m temperature every three
    hours at the stations above 2,000 m in and round Tibet (374 and 260 reports): the mean error goes from -1.27 to -0.76 C
    and from -1.02 to -0.52 C, the mean absolute error from 3.74 to 3.81 C and from 3.97 to 3.90 C.

    Asked of ERA5 only: ``fields`` holds the source's height, and the caller says that its snow is ERA5's.  Returns
    ``(fields, receipt)``; a map that cannot be read keeps the snow, and says so.
    """

    from woof.ingest.lake_ice import acquire_observed_lake_ice, sample_ims_codes, window_radius
    from woof.ingest.soil import _host

    names = [name for name in ("SNOW", "SNOW_EC", "SNOWH") if name in fields]
    height = fields.get("SOURCE_OROGRAPHY")
    if height is None or not {"SNOW", "SNOW_EC"} & set(names):
        return fields, {"map": "not asked: no snow water or no source height in the fields"}
    lat = np.asarray(context.latitude, dtype=np.float64)
    lon = ((np.asarray(context.longitude, dtype=np.float64) + 180.0) % 360.0) - 180.0
    water = _host(fields["SNOW"]) if "SNOW" in fields else 1000.0 * _host(fields["SNOW_EC"])
    asked = ((water > 0.0) & (water < _THIN_SNOW_MM) & (_host(height) >= _HIGH_GROUND_M) & (lat > 0.0)
             & _land(fields, landmask, lake_mask, lat.shape))
    if observed is not None:
        asked &= ~observed
    if not asked.any():
        return fields, {"map": f"not asked: no thin snow on land above {_HIGH_GROUND_M:.0f} m"}
    try:
        seen, tried = acquire_observed_lake_ice(_utc(context.valid_time).replace(tzinfo=None))
        if seen is None:
            raise OSError("; ".join(tried) or "no map for these days")
        counts, _centre, _read = sample_ims_codes(
            seen.path, lat[asked], lon[asked],
            radius=window_radius(max(_cell_spacing_m(lat, lon), _SHARE_WIDTH_M), seen.source.pixel_m))
    except Exception as error:
        _note("snow: the daily snow map could not be read "
              f"({type(error).__name__}: {error}); ERA5's thin snow stays on high ground it may show bare", warning=True)
        return fields, {"map": f"unreadable: {type(error).__name__}: {error}"}
    bare, snow = counts[:, 2].astype(np.float64), counts[:, 4].astype(np.float64)
    share = np.where(bare + snow > 0, snow / np.maximum(bare + snow, 1.0), 1.0)
    factor = np.ones(lat.shape)
    factor[asked] = np.minimum(share / _WHOLE_FROM, 1.0)
    lower = factor < 1.0
    receipt = {**seen.identity(), "cells_asked": int(asked.sum()), "cells_lowered": int(lower.sum()),
               "cells_cleared": int((factor == 0.0).sum())}
    if not lower.any():
        return fields, receipt
    out = dict(fields)
    for name in names:
        out[name] = np.where(lower, factor * _host(fields[name]), _host(fields[name]))
    _note(f"snow: ERA5's thin snow above {_HIGH_GROUND_M:,.0f} m kept as far as {receipt['provider']} "
          f"{seen.valid_time:%Y-%m-%d} sees it: {receipt['cells_lowered']} of {receipt['cells_asked']} land cell(s) "
          f"lowered, {receipt['cells_cleared']} to none")
    return out, receipt


#: Snow lies on ground whose skin is at or below this (K).
_MELTING_K = 273.15


def clear_snow_the_map_sees_as_sea(fields, *, context, landmask=None, lake_mask=None, observed=None):
    """Take a coarse source's snow off a warm coastal land cell the daily IMS map sees as open sea.

    THE BREAKAGE THIS PREVENTS (ECMWF open data, 19 December 2026 12Z, 3 km over southern Norway): the 0.25 degree snow
    water of the mountains lay on the coast, 19.5 mm at Floro and 6.5 mm at Trondheim, where the air was 47 F, and those
    stations ran 8.0 and 7.7 F too cold.  The 1 km map has open sea at every pixel of such a cell, so it has nothing to
    say of snow there: the snow comes from the source's grid alone.  A land cell whose skin starts above freezing and
    whose pixels are all open sea loses its snow.  Land the map does see keeps the source's snow: taking it off land the
    map showed bare made the 2 m temperature worse on a March day (2.21 to 3.02 F at the seven stations it touched).

    ``observed`` marks cells a snow-water analysis already set.  Returns ``(fields, receipt)``; a map that cannot be
    read keeps the snow, and says so.
    """

    from woof.ingest.lake_ice import acquire_observed_lake_ice, sample_ims_codes, window_radius
    from woof.ingest.soil import _host

    names = [name for name in ("SNOW", "SNOW_EC", "SNOWH") if name in fields]
    skin = next((fields[name] for name in ("SKINTEMP", "TSK") if name in fields), None)
    if not names or skin is None:
        return fields, {"map": "not asked: no snow or no skin temperature in the fields"}
    lat = np.asarray(context.latitude, dtype=np.float64)
    lon = ((np.asarray(context.longitude, dtype=np.float64) + 180.0) % 360.0) - 180.0
    snowy = np.zeros(lat.shape, bool)
    for name in names:
        snowy |= _host(fields[name]) > 0.0
    asked = snowy & (_host(skin) > _MELTING_K) & (lat > 0.0) & _land(fields, landmask, lake_mask, lat.shape)
    if observed is not None:
        asked &= ~observed
    if not asked.any():
        return fields, {"map": "not asked: no snow on land above freezing"}
    try:
        seen, tried = acquire_observed_lake_ice(_utc(context.valid_time).replace(tzinfo=None))
        if seen is None:
            raise OSError("; ".join(tried) or "no map for these days")
        counts, _centre, _read = sample_ims_codes(
            seen.path, lat[asked], lon[asked],
            radius=window_radius(_cell_spacing_m(lat, lon), seen.source.pixel_m))
    except Exception as error:
        _note("snow: the daily snow map could not be read "
              f"({type(error).__name__}: {error}); the source's snow stays on coast the map may see as sea", warning=True)
        return fields, {"map": f"unreadable: {type(error).__name__}: {error}"}
    # Codes: 1 open sea, 2 bare land, 3 sea ice, 4 snow on land; 0 off the map.
    sea = np.zeros(lat.shape, bool)
    sea[asked] = (counts[:, 1] > 0) & (counts[:, 2] == 0) & (counts[:, 3] == 0) & (counts[:, 4] == 0)
    receipt = {**seen.identity(), "cells_asked": int(asked.sum()), "cells_cleared": int(sea.sum())}
    if not sea.any():
        return fields, receipt
    out = dict(fields)
    for name in names:
        out[name] = np.where(sea, 0.0, _host(fields[name]))
    _note(f"snow: {receipt['provider']} {seen.valid_time:%Y-%m-%d} sees open sea only on {receipt['cells_cleared']} of "
          f"{receipt['cells_asked']} land cell(s) with snow and a skin above freezing; the source's snow there is gone")
    return out, receipt


def apply_snow_analysis(fields, *, context, landmask=None, lake_mask=None):
    """The start's snow against what was observed: :func:`_replace_with_analysis`, then snow on coast the map sees as
    sea, then ERA5's thin snow on high ground.

    Returns ``(fields, receipt)``; ``fields`` is the input mapping itself whenever nothing changes.
    """

    # SNOW_EC is ERA5's name for its snow water, and no other source's.
    era5 = "SNOW_EC" in fields
    fields, receipt, observed = _replace_with_analysis(
        fields, context=context, landmask=landmask, lake_mask=lake_mask)
    if context is None or _disabled(load_rules()):
        return fields, receipt
    fields, coast = clear_snow_the_map_sees_as_sea(
        fields, context=context, landmask=landmask, lake_mask=lake_mask, observed=observed)
    receipt = {**receipt, "coast": coast}
    if not era5:
        return fields, receipt
    fields, high = keep_seen_snow_on_high_ground(
        fields, context=context, landmask=landmask, lake_mask=lake_mask, observed=observed)
    return fields, {**receipt, "high_ground": high}


def _replace_with_analysis(fields, *, context, landmask=None, lake_mask=None):
    """Replace the forcing's SNOW/SNOWH with an observed analysis where it covers.

    ``context`` is :class:`woof.ingest.land_state.LandStateContext` (where
    and when).  Returns ``(fields, receipt, cells set or None)``; ``fields``
    is the input mapping itself whenever nothing is replaced.
    """

    rules = load_rules()
    if _disabled(rules):
        return fields, {"analysis": f"off ({rules['opt_out_env']})"}, None
    if context is None:
        return fields, {"analysis": "none: this route passed no domain context"}, None
    from woof.ingest.soil import _host

    start = _utc(context.valid_time)
    reasons = []
    for row in rules["analyses"]:
        dates = analysis_times(row, start)
        if not dates:
            reasons.append(f"{row['id']}: no analysis within {row['max_age_hours']} h "
                           f"before {start:%Y-%m-%d %H}Z (archive from {row['valid_from']})")
            continue
        box = row["coverage_box"]
        lat = np.asarray(context.latitude, dtype=np.float64)
        lon = ((np.asarray(context.longitude, dtype=np.float64) + 180.0) % 360.0) - 180.0
        if not ((lat >= box["lat"][0]) & (lat <= box["lat"][1])
                & (lon >= box["lon"][0]) & (lon <= box["lon"][1])).any():
            reasons.append(f"{row['id']}: the domain lies outside its coverage")
            continue
        spacing = _cell_spacing_m(lat, lon)
        read, tried = _read_newest(row, dates, lat, lon, spacing)
        if read is None:
            reasons.append(f"{row['id']}: " + "; ".join(tried))
            _note(f"snow: analysis {row['id']} unavailable for this run "
                  f"({'; '.join(tried)}); the forcing's snow stays", warning=True)
            continue
        date, path, swe, depth, found = read
        if tried:
            _note(f"snow: {row['id']} newest analysis not readable ({'; '.join(tried)}); "
                  f"using {date:%Y-%m-%d %H}Z", warning=True)
        if "SNOW" in fields:
            snow = _host(fields["SNOW"])
            source_field = "SNOW"
        elif "SNOW_EC" in fields:
            snow = 1000.0 * _host(fields["SNOW_EC"])
            source_field = "SNOW_EC"
        else:
            snow = np.zeros(lat.shape)
            source_field = None
        if snow.shape != lat.shape:
            reasons.append(f"{row['id']}: snow field shape {snow.shape} is not the grid {lat.shape}")
            continue
        if "SNOWH" in fields:
            snowh = _host(fields["SNOWH"])
        else:
            # The forcing's own depth rule, applied now, so a cell the
            # analysis does not cover keeps exactly the depth it had.
            snowh = snow / _DEPTH_RULE_DIVISOR * _DEPTH_RULE_FACTOR
        land = _land(fields, landmask, lake_mask, lat.shape)
        covered = land & found
        if not covered.any():
            reasons.append(f"{row['id']}: covers none of this domain's land")
            continue
        swe, depth, carried = carry_to_start(row, date, start, lat, lon, 1000.0 * swe, depth)
        new_swe = np.maximum(np.nan_to_num(swe), 0.0)
        new_depth = np.where(new_swe > 0.0, np.maximum(np.nan_to_num(depth), 0.0), 0.0)
        # A footprint mean can pair snow water with too little depth (a
        # density above water); real.exe's 200 kg m-3 rule stands in there.
        thin = (new_swe > 0.0) & (new_depth * 1000.0 < new_swe)
        new_depth = np.where(thin, new_swe / _DEPTH_RULE_DIVISOR * _DEPTH_RULE_FACTOR,
                             new_depth)
        before = float(snow[covered].mean())
        out = dict(fields)
        out["SNOW"], out["SNOWH"], eased = _ease_edge(
            row, lat, lon, covered, land & ~found, (snow, snowh),
            (np.where(covered, new_swe, snow), np.where(covered, new_depth, snowh)))
        dense = covered & (new_depth > 0.05)
        receipt = {
            "analysis": row["id"],
            "analysis_time": f"{date:%Y-%m-%dT%H}Z",
            "newer_analyses_unreadable": tried,
            "file": str(path),
            "replaced": source_field,
            "footprint_spacing_m": round(spacing, 1),
            "land_cells_covered": int(np.count_nonzero(covered)),
            "land_cells_not_covered": int(np.count_nonzero(land & ~found)),
            "swe_mean_before_kg_m2": round(before, 2),
            "swe_mean_after_kg_m2": round(float(new_swe[covered].mean()), 2),
            "density_median_kg_m3": (round(float(np.median(new_swe[dense] / new_depth[dense])), 1)
                                     if dense.any() else None),
            "depth_rule_cells": int(np.count_nonzero(thin & covered)),
            "carried_to_start": carried,
            "cells_eased_beyond_the_edge": eased,
        }
        _note(f"snow: {row['id']} {date:%Y-%m-%d %H}Z on {receipt['land_cells_covered']} of "
              f"{int(np.count_nonzero(land))} land cell(s); mean SWE {before:.1f} -> "
              f"{receipt['swe_mean_after_kg_m2']:.1f} kg/m2 (woof/data/snow/snow-analysis.v1.json)")
        return out, receipt, covered
    return fields, {"analysis": "none: " + "; ".join(reasons)}, None


__all__ = ["analysis_time", "analysis_times", "apply_snow_analysis", "carry_to_start", "clear_snow_the_map_sees_as_sea", "keep_seen_snow_on_high_ground", "load_rules",
           "read_nohrsc_member", "sample_footprint", "snow_on_a_mesh"]
