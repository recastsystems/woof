"""Observations: ASOS (IEM), soundings (IEM RAOB), buoys (NDBC), MRMS (AWS) and GOES GLM flashes (AWS).

Point observations come out as {var: [(valid, station_id, value)]} with a station table; gridded ones (MRMS, GLM)
come out on the verification lattice through the Rust regridder and flash binner.
"""
from __future__ import annotations

import csv
import gzip
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import grib, native
from .ndbc_anemometers import HEIGHTS_M

KT = 0.514444
# Observation error standard deviations (added to spread in quadrature and to members for the rank histogram).
# The station values sit under the total error of an HRRR analysis at the same stations, which bounds them.
# Representativeness is inside these numbers. OBS.json's obsError overrides any of them.
OBS_ERROR = {"t2": 0.8, "td2": 0.8, "ws10": 1.0, "gust": 2.0, "ws10_buoy": 1.0, "pres_buoy": 100.0,
             "t": 0.8, "u": 2.0, "v": 2.0, "ws": 2.0}
UPPER_HPA = (850, 500, 250, 200)
# IEM's table of sounding sites (every site its RAOB archive serves): where a sounding is, by its id.
RAOB_NETWORK = "RAOB"


def f2k(x):
    return (x - 32.0) * 5.0 / 9.0 + 273.15


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return np.nan
    return x


# ------------------------------------------------------------------------------------------------ ASOS
def iem_stations(networks):
    rows = []
    for net in networks:
        doc = json.loads(grib.get(f"https://mesonet.agron.iastate.edu/geojson/network/{net}.geojson"))
        for ft in doc["features"]:
            lon, lat = ft["geometry"]["coordinates"][:2]
            rows.append({"id": ft.get("id") or ft["properties"].get("sid"), "lat": lat, "lon": lon,
                         "elev": ft["properties"].get("elevation"), "network": net})
    return rows


#: The IEM columns the surface scorers read (2 m temperature and dew point, wind, gust, pressure).
ASOS_SURFACE_DATA = ("tmpf", "dwpf", "sknt", "gust", "mslp")


def fetch_asos(networks, lattice, start, end, cache: Path, data=ASOS_SURFACE_DATA):
    """IEM ASOS reports (routine and specials) for stations inside the lattice box; written to cache as CSV.

    ``data`` names the IEM columns; the ice scorer asks for the weather codes, the METAR and the hourly ice."""
    stations = [s for s in iem_stations(networks) if lattice.in_box(s["lat"], s["lon"])]
    ids = sorted({s["id"] for s in stations})
    out = cache / f"asos-{start:%Y%m%d%H}-{end:%Y%m%d%H}.csv"
    text = []
    columns = "".join(f"&data={name}" for name in data)
    for k in range(0, len(ids), 80):
        q = "&".join(f"station={s}" for s in ids[k:k + 80])
        url = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?" + q + columns +
               "&tz=Etc/UTC&format=onlycomma&latlon=yes&elev=yes"
               "&missing=M&trace=T&direct=no&report_type=3&report_type=4"
               f"&year1={start:%Y}&month1={start.month}&day1={start.day}&hour1={start.hour}&minute1={start.minute}"
               f"&year2={end:%Y}&month2={end.month}&day2={end.day}&hour2={end.hour}&minute2={end.minute}")
        body = grib.get(url, timeout=300).decode()
        lines = body.splitlines()
        text += lines if not text else lines[1:]
    out.write_text("\n".join(text) + "\n")
    return [out]


def read_asos(files, valids, match_minutes):
    """Closest report to each valid hour within match_minutes; t2, td2 (K), ws10 (m/s), gust (gust when reported,
    else the wind speed: a report with no gust group had no gust above the wind)."""
    best = {}
    stations = {}
    for f in files:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    t = datetime.strptime(r["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
                except (KeyError, ValueError):
                    continue
                sid = r["station"]
                if sid not in stations and r.get("lat") not in (None, "", "M"):
                    stations[sid] = {"id": sid, "lat": float(r["lat"]), "lon": float(r["lon"]),
                                     "elev": _num(r.get("elevation")), "kind": "land", "network": "ASOS"}
                for v in valids:
                    dt = abs((t - v).total_seconds())
                    if dt <= match_minutes * 60:
                        key = (sid, v)
                        if key not in best or dt < best[key][0]:
                            best[key] = (dt, r)
    out = {"t2": [], "td2": [], "ws10": [], "gust": []}
    for (sid, v), (_, r) in best.items():
        t, d, s, g = (_num(r.get(k)) for k in ("tmpf", "dwpf", "sknt", "gust"))
        out["t2"].append((v, sid, f2k(t)))
        out["td2"].append((v, sid, f2k(d)))
        out["ws10"].append((v, sid, s * KT))
        out["gust"].append((v, sid, (g if np.isfinite(g) else s) * KT))
    return out, list(stations.values())


# ------------------------------------------------------------------------------------------------ soundings
def raob_sites(given, cache: Path) -> dict:
    """{site id: (lat, lon)}: OBS.json's ``raob.sites`` when given, else IEM's RAOB network table, read once per run.

    THE BREAKAGE THIS PREVENTS: a fixed table of a few sites dropped, with nothing said, every sounding from a site it
    did not list, so most of the country's soundings could not be scored.
    """
    if given:
        return {str(k).upper(): (float(v[0]), float(v[1])) for k, v in given.items()}
    path = cache / "raob-sites.json"
    if not path.exists():
        path.write_text(json.dumps({s["id"]: [s["lat"], s["lon"]] for s in iem_stations([RAOB_NETWORK]) if s["id"]}))
    return {k: (float(v[0]), float(v[1])) for k, v in json.loads(path.read_text()).items()}


def fetch_raob(sites, start, end, cache: Path):
    files = []
    for s in sites:
        url = ("https://mesonet.agron.iastate.edu/cgi-bin/request/raob.py?station=" + s +
               f"&sts={start:%Y-%m-%dT%H:%MZ}&ets={end:%Y-%m-%dT%H:%MZ}")
        body = grib.get(url, timeout=300)
        if body:
            p = cache / f"raob-{s}.csv"
            p.write_bytes(body)
            files.append(p)
    return files


def read_raob(files, valids, sites):
    out = {}
    stations = {}
    unknown = set()
    vset = set(valids)
    for f in files:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                sid = r.get("station", "")
                try:
                    t = datetime.strptime(r["validUTC"][:16], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
                except (KeyError, ValueError):
                    continue
                if t not in vset:
                    continue
                p = _num(r.get("pressure_mb"))
                if not np.isfinite(p) or int(round(p)) not in UPPER_HPA or abs(p - round(p)) > 0.01:
                    continue
                hpa = int(round(p))
                key = sid if sid in sites else ("K" + sid if "K" + sid in sites else None)
                if key is None:
                    unknown.add(sid)
                    continue
                stations[key] = {"id": key, "lat": sites[key][0], "lon": sites[key][1], "kind": "any",
                                 "network": "RAOB"}
                tc, dd, sp = _num(r.get("tmpc")), _num(r.get("drct")), _num(r.get("speed_kts"))
                if np.isfinite(tc):
                    out.setdefault(f"t{hpa}", []).append((t, key, tc + 273.15))
                if np.isfinite(dd) and np.isfinite(sp):
                    s = sp * KT
                    out.setdefault(f"u{hpa}", []).append((t, key, -s * np.sin(np.radians(dd))))
                    out.setdefault(f"v{hpa}", []).append((t, key, -s * np.cos(np.radians(dd))))
                    out.setdefault(f"ws{hpa}", []).append((t, key, s))
    if unknown:
        raise ValueError(f"soundings from {', '.join(sorted(unknown))}: no such site in the sounding table; "
                         "name them in OBS.json raob.sites as {\"ID\": [lat, lon]}")
    return out, list(stations.values())


# ------------------------------------------------------------------------------------------------ buoys
def ndbc_locations(table: Path):
    loc = {}
    for line in table.read_text(errors="replace").splitlines():
        parts = line.split("|")
        if len(parts) < 7 or line.startswith("#"):
            continue
        m = re.match(r"\s*([\d.]+)\s*([NS])\s+([\d.]+)\s*([EW])", parts[6])
        if m:
            lat = float(m.group(1)) * (1 if m.group(2) == "N" else -1)
            lon = float(m.group(3)) * (1 if m.group(4) == "E" else -1)
            loc[parts[0].strip().upper()] = (lat, lon)
    return loc


def ndbc_heights(given=None) -> dict:
    """{station id: height in m}: OBS.json's ``ndbc.heights`` (a table or the path of one) over the table shipped here."""
    if isinstance(given, (str, Path)):
        given = json.loads(Path(given).read_text())
    return {**HEIGHTS_M, **{str(k).upper(): float(v) for k, v in (given or {}).items()}}


def sea_wind_at_10m(speed, height_m):
    """Wind speed (m/s) at 10 m from the speed at ``height_m`` over the sea: the neutral wind law, the water's roughness
    from the wind itself (Charnock 0.011, and the smooth-water part)."""
    if not speed > 0.0:
        return speed
    ustar = 0.035 * speed
    for _ in range(30):
        rough = 0.011 * ustar ** 2 / 9.80665 + 0.11 * 1.5e-5 / ustar
        ustar = 0.4 * speed / np.log(height_m / rough)
    return speed + ustar / 0.4 * np.log(10.0 / height_m)


def read_ndbc(files, table, valids, match_minutes=30, heights=None):
    """Buoy wind at 10 m and pressure nearest each valid hour, the stations, and the sites whose wind is left out
    because the height of their anemometer is not known.

    THE BREAKAGE THIS PREVENTS: a buoy measures its wind at 3 to 5 m, where it is 0.8 to 1.7 m/s weaker than at 10 m in a
    wind of 11 m/s; scored as it was, every model looked that much too windy at sea.
    """
    height = ndbc_heights(heights)
    unknown = set()
    loc = ndbc_locations(Path(table))
    best = {}
    stations = {}
    for f in files:
        sid = Path(f).name.split("-")[0].split(".")[0].upper()
        if sid not in loc:
            continue
        raw = Path(f).read_bytes()
        text = gzip.decompress(raw).decode() if str(f).endswith(".gz") else raw.decode()
        head = None
        for line in text.splitlines():
            if line.startswith("#"):
                if head is None:
                    head = line.lstrip("#").split()
                continue
            v = line.split()
            if head is None or len(v) < len(head):
                continue
            r = dict(zip(head, v))
            try:
                t = datetime(int(r["YY"]), int(r["MM"]), int(r["DD"]), int(r["hh"]), int(r.get("mm", 0)), tzinfo=timezone.utc)
            except (KeyError, ValueError):
                continue
            for vt in valids:
                dt = abs((t - vt).total_seconds())
                if dt <= match_minutes * 60 and ((sid, vt) not in best or dt < best[(sid, vt)][0]):
                    best[(sid, vt)] = (dt, r)
        stations[sid] = {"id": sid, "lat": loc[sid][0], "lon": loc[sid][1], "kind": "water", "network": "NDBC"}
    out = {"ws10_buoy": [], "pres_buoy": []}
    for (sid, vt), (_, r) in best.items():
        w, p = _num(r.get("WSPD")), _num(r.get("PRES"))
        if np.isfinite(w) and w < 90:
            if sid in height:
                out["ws10_buoy"].append((vt, sid, sea_wind_at_10m(w, height[sid])))
            else:
                unknown.add(sid)
        if np.isfinite(p) and p < 9000:
            out["pres_buoy"].append((vt, sid, p * 100.0))
    return out, list(stations.values()), sorted(unknown)


# ------------------------------------------------------------------------------------------------ MRMS
MRMS_GRID = "regular:7000:3500:54.995:-129.995:-0.01:0.01"


def _s3_keys(bucket, prefix):
    keys, token = [], None
    import urllib.parse
    while True:
        url = f"https://{bucket}.s3.amazonaws.com/?list-type=2&prefix={prefix}" + (
            f"&continuation-token={urllib.parse.quote(token)}" if token else "")
        x = grib.get(url).decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", x)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            return keys
        token = m.group(1)


def _mrms_key(product, when, tolerance_s):
    best = None
    for hour in (when, when - timedelta(hours=1)):
        for k in _s3_keys("noaa-mrms-pds", f"CONUS/{product}/{hour:%Y%m%d}/MRMS_{product}_{hour:%Y%m%d}-{hour:%H}"):
            m = re.search(r"_(\d{8}-\d{6})\.grib2\.gz$", k)
            if not m:
                continue
            t = datetime.strptime(m.group(1), "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)
            dt = abs((t - when).total_seconds())
            if dt <= tolerance_s and (best is None or dt < best[0]):
                best = (dt, k)
    return best[1] if best else None


def mrms(lattice, valids, product, tolerance_s, work: Path):
    """[nlead, ny, nx] on the lattice: the MRMS product nearest each valid time (NaN where MRMS has no coverage)."""
    idx = lattice.index_map("mrms", MRMS_GRID)
    out = np.full((len(valids), lattice.ny, lattice.nx), np.nan, np.float32)
    keys = []

    def one(item):
        n, v = item
        k = _mrms_key(product, v, tolerance_s)
        if k is None:
            return n, None, None
        vals, meta = grib.decode(gzip.decompress(grib.get(f"https://noaa-mrms-pds.s3.amazonaws.com/{k}")))
        if (int(meta["nx"]), int(meta["ny"])) != (7000, 3500):
            raise RuntimeError(f"MRMS grid {meta['nx']}x{meta['ny']} is not the CONUS 7000x3500 grid")
        return n, k, vals

    with ThreadPoolExecutor(6) as pool:
        for n, k, vals in pool.map(one, list(enumerate(valids))):
            keys.append(k)
            if vals is None:
                continue
            plane = np.where(idx >= 0, vals[np.clip(idx, 0, None)], np.nan).astype(np.float32)
            if product.startswith("MergedReflectivity"):
                # -999: no radar coverage (left out); -99: covered, no echo (a real "no event", kept as -30 dBZ).
                plane[plane <= -998] = np.nan
                plane[plane <= -50] = -30.0
            else:
                plane[plane < 0] = np.nan   # QPE: -3 is no coverage

            out[n] = plane.reshape(lattice.ny, lattice.nx)
    return out, keys


# ------------------------------------------------------------------------------------------------ GLM
#: A full hour of GLM is 180 files of 20 seconds.
GLM_HOUR_FILES = 170
#: GOES-19 took over from GOES-16 as the eastern satellite on 7 April 2025; its files before then have gaps of days.
GOES19_FROM = datetime(2025, 4, 7, tzinfo=timezone.utc)


def glm_satellite(valid):
    """The eastern satellite of the hour ending at ``valid``."""
    return "goes16" if valid - timedelta(hours=1) < GOES19_FROM else "goes19"


def glm(lattice, valids, satellite, work: Path):
    """Flash counts per lattice cell in the hour ending at each valid time (GOES GLM L2 LCFA flash centroids).

    ``satellite`` None takes the eastern one of each hour. An hour with fewer than GLM_HOUR_FILES files is missing (NaN).
    THE BREAKAGE THIS PREVENTS: an hour without files was an hour without lightning, so every forecast of lightning in it
    was scored as a false alarm. GOES-19 has one file in the 47 hours from 15 July 2026 20Z, and none before 15 January 2025.
    """
    import netCDF4
    from woof.io.netcdf_serialization import netcdf4_session
    lat0, lat1, lon0, lon1 = lattice.box(0.2)
    rows = []
    files_seen = 0
    sats = [satellite or glm_satellite(v) for v in valids]
    hours = [{"files": 0, "flashes_in_box": 0, "satellite": s} for s in sats]   # per valid hour, for the per-hour cache

    def hour_keys(item):
        v, sat = item
        start = v - timedelta(hours=1)
        keys = []
        for h in (start, v):
            for k in _s3_keys(f"noaa-{sat}", f"GLM-L2-LCFA/{h:%Y}/{h.timetuple().tm_yday:03d}/{h:%H}/"):
                m = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", k)
                if not m:
                    continue
                t = datetime(int(m.group(1)), 1, 1, tzinfo=timezone.utc) + timedelta(
                    days=int(m.group(2)) - 1, hours=int(m.group(3)), minutes=int(m.group(4)), seconds=int(m.group(5)))
                if start <= t < v:
                    keys.append(k)
        return sorted(set(keys))

    def download(item):
        n, key = item
        return n, grib.get(f"https://noaa-{sats[n]}.s3.amazonaws.com/{key}")

    jobs = []
    with ThreadPoolExecutor(8) as pool:
        for n, keys in enumerate(pool.map(hour_keys, zip(valids, sats))):
            jobs += [(n, k) for k in keys]
    # Downloads in threads; the NetCDF reads in this thread only: the HDF5 library is not thread-safe (reading
    # inside the pool crashed the process with signal 11).
    with ThreadPoolExecutor(16) as pool:
        for n, data in pool.map(download, jobs):
            files_seen += 1
            hours[n]["files"] += 1
            if not data:
                continue
            with netcdf4_session(), netCDF4.Dataset("glm", memory=data) as d:
                la = np.asarray(d.variables["flash_lat"][:], np.float64)
                lo = np.asarray(d.variables["flash_lon"][:], np.float64)
            keep = (la >= lat0) & (la <= lat1) & (lo >= lon0) & (lo <= lon1)
            rows += [f"{n}\t{a:.5f}\t{b:.5f}" for a, b in zip(la[keep], lo[keep])]
            hours[n]["flashes_in_box"] += int(keep.sum())
    pts = work / "glm-flashes.tsv"
    pts.write_text("\n".join(rows) + ("\n" if rows else ""))
    grid = work / "glm-counts.f32"
    info = json.loads(native.run("bin", lattice.lat_path, lattice.lon_path, lattice.ny, lattice.nx, len(valids), pts,
                                 grid, lattice.dx_km))
    counts = np.fromfile(grid, "<f4").reshape(len(valids), lattice.ny, lattice.nx)
    for n, hour in enumerate(hours):
        if hour["files"] < GLM_HOUR_FILES:
            counts[n] = np.nan
    return counts, {"files": files_seen, "flashes_in_box": len(rows), **info, "hours": hours}
