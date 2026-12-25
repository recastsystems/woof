#!/usr/bin/env python3
"""General CONUS Cycle Observation Builder & Real-Time NEXRAD Chunk Ingestor.

Zero hardcoded dates, zero hardcoded domains, zero MRMS.
Builds pure Level-II WSR-88D 3D radar superobs (Z + clear-air + dealiased Vr)
and lower-48 IEM ASOS/METAR surface observations (20% station-ID-disjoint holdout)
for any CONUS box and any UTC analysis time T0.

Surface files are named by cycle hour:
    <out_dir>/surface_obs_YYYYMMDD_HHZ.nc4
    <out_dir>/surface_obs_YYYYMMDD_HHZ_holdout.nc4

Radar windows are written under:
    <out_dir>/w<cadence>_<HHMM>_<HHMM>Z/{radar_z.nc4, radar_vr.nc4, radar_clear_air_3d.nc4}
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import re
import sys
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


from ..ranks import end_with_parent
from .level2_decoder import DecodedRadarData, decode_nexrad_bytes, decode_nexrad_file
from .nexrad_sites import NEXRAD_SITES, find_covering_radars_for_box
from .radar_3d_obs_builder import (
    LOWEST_TILT_DEG,
    GridSpec3D,
    WindBackground3D,
    build_multi_radar_3d_obs,
    ground_boxes,
    seen_levels,
    write_obs_group_nc4,
    write_radar_obs_bundle,
)
from .stream_nexrad_chunks import (
    BUCKET as CHUNKS_BUCKET,
    S3_BASE as CHUNKS_S3_BASE,
    discover_active_volume,
    list_volume,
    poll_site_volume,
)

S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
_ECCODES_LOCK = threading.Lock()

# Approximate bounding boxes (south, north, west, east) for all 48 lower-48 CONUS states + DC
CONUS_STATE_BOUNDS: Dict[str, Tuple[float, float, float, float]] = {
    "AL": (30.1, 35.1, -88.5, -84.8), "AZ": (31.3, 37.1, -114.9, -109.0),
    "AR": (33.0, 36.6, -94.7, -89.6), "CA": (32.5, 42.1, -124.5, -114.1),
    "CO": (36.9, 41.1, -109.1, -102.0), "CT": (40.9, 42.1, -73.8, -71.7),
    "DE": (38.4, 39.9, -75.8, -75.0), "FL": (24.4, 31.1, -87.7, -79.9),
    "GA": (30.3, 35.1, -85.7, -80.7), "ID": (41.9, 49.1, -117.3, -111.0),
    "IL": (36.9, 42.6, -91.6, -87.4), "IN": (37.7, 41.8, -88.2, -84.7),
    "IA": (40.3, 43.6, -96.7, -90.1), "KS": (36.9, 40.1, -102.1, -94.5),
    "KY": (36.4, 39.2, -89.6, -81.9), "LA": (26.0, 33.1, -94.1, -88.2),
    "ME": (43.0, 47.5, -71.1, -66.9), "MD": (37.9, 39.8, -79.5, -75.0),
    "MA": (41.2, 42.9, -73.6, -69.9), "MI": (41.6, 48.3, -90.5, -82.3),
    "MN": (43.4, 49.4, -97.3, -89.4), "MS": (30.1, 35.1, -91.7, -88.0),
    "MO": (35.9, 40.7, -95.8, -89.0), "MT": (44.3, 49.1, -116.1, -104.0),
    "NE": (39.9, 43.1, -104.1, -95.3), "NV": (35.0, 42.1, -120.1, -114.0),
    "NH": (42.6, 45.4, -72.6, -70.6), "NJ": (38.9, 41.4, -75.6, -73.8),
    "NM": (31.3, 37.1, -109.1, -103.0), "NY": (40.4, 45.1, -79.8, -71.8),
    "NC": (33.8, 36.6, -84.4, -75.4), "ND": (45.9, 49.1, -104.1, -96.5),
    "OH": (38.4, 42.0, -84.9, -80.5), "OK": (33.6, 37.1, -103.1, -94.4),
    "OR": (41.9, 46.3, -124.7, -116.4), "PA": (39.7, 42.3, -80.6, -74.6),
    "RI": (41.1, 42.1, -71.9, -71.1), "SC": (32.0, 35.3, -83.4, -78.5),
    "SD": (42.4, 46.0, -104.1, -96.4), "TN": (34.9, 36.7, -90.4, -81.6),
    "TX": (25.8, 36.6, -106.7, -93.5), "UT": (36.9, 42.1, -114.1, -109.0),
    "VT": (42.7, 45.1, -73.5, -71.4), "VA": (36.5, 39.5, -83.7, -75.2),
    "WA": (45.5, 49.1, -124.9, -116.9), "WV": (37.2, 40.7, -82.7, -77.7),
    "WI": (42.4, 47.1, -92.9, -86.2), "WY": (40.9, 45.1, -111.1, -104.0),
}

HRRR_WIND_LEVELS_MB = [1000, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450, 400, 350, 300, 250, 200, 150]
STD_HGT_M = {
    1000: 111, 950: 540, 925: 762, 900: 988, 850: 1457, 800: 1949, 750: 2466,
    700: 3012, 650: 3591, 600: 4206, 550: 4865, 500: 5574, 450: 6344, 400: 7185,
    350: 8117, 300: 9164, 250: 10363, 200: 11784, 150: 13608,
}

_WORKER_WIND_BG: Optional[WindBackground3D] = None
_WORKER_WINDS: Dict[str, Any] = {}                     # radar_winds of build_multi_radar_3d_obs, where it is not the default


# Salt of the station holdout hash. It changed in 1.2.3, so the held-out stations differ from earlier
# unreleased runs; it stays fixed from here, so the
# 20% of stations held out for verification stay the same set; changing it would change which
# stations the analysis may use.
HOLDOUT_SALT = "woof-rda-holdout:"


VOLUME_WIND_GIB = 2.5    # main memory of one process that unfolds a scan with its own wind; 1.9 to 2.3 GiB measured on live scans


def workers_that_fit(wanted: int, radar_winds: str) -> int:
    """THE BREAKAGE THIS PREVENTS: 29 radars of the Southeast took 59 GB with one process each, more than most machines have."""
    if radar_winds != "volume":
        return wanted
    try:
        rows = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        free_gib = int(rows["MemAvailable"].split()[0]) / 2**20
    except (OSError, KeyError, ValueError):
        return min(wanted, 4)          # no such page on Windows and Mac
    return max(1, min(wanted, int(free_gib * 0.8 / VOLUME_WIND_GIB)))


def _init_worker(wind_bg_npz: str, radar_winds: str = "model") -> None:
    global _WORKER_WIND_BG
    end_with_parent()
    _WORKER_WINDS.clear()
    if radar_winds != "model":
        _WORKER_WINDS["radar_winds"] = radar_winds
    _WORKER_WIND_BG = WindBackground3D.from_npz(Path(wind_bg_npz)) if wind_bg_npz else None


def surface_obs_filename(t0_dt: dt.datetime, holdout: bool = False, minute_stamped: bool = False) -> str:
    """Surface obs filename: cycle-hour surface_obs_YYYYMMDD_HHZ or minute-stamped surface_obs_YYYYMMDD_HHMMZ."""
    tag = t0_dt.strftime("%Y%m%d_%H%MZ") if minute_stamped else t0_dt.strftime("%Y%m%d_%HZ")
    return f"surface_obs_{tag}_holdout.nc4" if holdout else f"surface_obs_{tag}.nc4"


def select_states_for_bounds(west: float, east: float, south: float, north: float, pad_deg: float = 0.5) -> List[str]:
    """Return all lower-48 US states whose bounding box overlaps [west,east]x[south,north]."""
    out: List[str] = []
    for st, (s, n, w, e) in CONUS_STATE_BOUNDS.items():
        if not (e < west - pad_deg or w > east + pad_deg or n < south - pad_deg or s > north + pad_deg):
            out.append(st)
    return sorted(out)


STATION_ARCHIVE = "https://mesonet.agron.iastate.edu/"
STATION_SECOND = "https://aviationweather.gov/api/data/metar"
STATION_CONNECT_S = 5.0
STATION_TRIES = 3          # each group of states, with a growing wait between its tries
STATION_ARCHIVE_STATES = 10  # the most the archive takes in one request; it answers 422 to more (seen 22 Dec 2026)
STATION_TOTAL_S = 60.0     # the whole station step, every source and state together
STATION_ARCHIVE_S = 32.0   # the archive's share of it, so the second source always has time left
STATION_SECOND_DAYS = 14   # it keeps about the last 15 days: for an older time its empty answer says nothing
STATION_SECOND_MAX_ROWS = 400  # the service cuts an answer here without saying so


def make_session(pool_size: int = 32) -> requests.Session:
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=0.3, status_forcelist=(429, 500, 502, 503, 504))
    ad = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=retry)
    s.mount("https://", ad)
    s.mount("http://", ad)
    # A station archive that does not answer is left for the second source at once, not after four connection timeouts.
    s.mount(STATION_ARCHIVE, HTTPAdapter(max_retries=Retry(total=3, connect=0, backoff_factor=0.3,
                                                           status_forcelist=(429, 500, 502, 503, 504))))
    s.mount(STATION_SECOND, HTTPAdapter(max_retries=Retry(total=2, connect=0, read=0, backoff_factor=0.5,
                                                          status_forcelist=(429, 500, 502, 503, 504))))
    s.headers.update({"User-Agent": "woof-rda-obs-builder/1.0"})
    return s


def s3_list_all(sess: requests.Session, bucket: str, prefix: str, timeout: float = 15.0) -> List[str]:
    keys: List[str] = []
    token: Optional[str] = None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        url = f"https://{bucket}.s3.amazonaws.com/?{urllib.parse.urlencode(params)}"
        r = sess.get(url, timeout=timeout)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for el in root.findall(".//s3:Contents/s3:Key", S3_NS):
            if el.text:
                keys.append(el.text)
        tr = root.find(".//s3:IsTruncated", S3_NS)
        if tr is not None and tr.text == "true":
            token = root.find(".//s3:NextContinuationToken", S3_NS).text
        else:
            break
    return keys


def download_url(sess: requests.Session, url: str, dest: Path, timeout: float = 45.0) -> Optional[Path]:
    if dest.exists() and dest.stat().st_size > 128:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(3):
        try:
            with sess.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=131072):
                        if chunk:
                            f.write(chunk)
            os.replace(tmp, dest)
            return dest
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            time.sleep(0.4 * (attempt + 1))
    return None


def _no_hrrr_wind(why: str) -> None:
    print(f"HRRR wind background not used for radial velocity ({why}); each radar is unfolded against the wind "
          "profile fitted to its own volume.", file=sys.stderr, flush=True)


def _lambert_wind_turn(lon_deg: np.ndarray, lov_deg: float, latin1_deg: float, latin2_deg: float) -> np.ndarray:
    """Angle in radians by which a Lambert grid's own north lies east of true north, at each longitude."""
    a, b = math.radians(latin1_deg), math.radians(latin2_deg)
    if abs(latin1_deg - latin2_deg) < 1e-6:
        cone = math.sin(a)
    else:
        cone = math.log(math.cos(a) / math.cos(b)) / math.log(
            math.tan(math.pi / 4 + b / 2) / math.tan(math.pi / 4 + a / 2)
        )
    return np.radians((np.asarray(lon_deg, dtype=np.float64) - lov_deg + 180.0) % 360.0 - 180.0) * cone


def try_build_hrrr_wind_bg(
    sess: requests.Session,
    raw_dir: Path,
    ref_dt: dt.datetime,
    south: float,
    north: float,
    west: float,
    east: float,
) -> Optional[Path]:
    """Fetch 3D HRRR wind background via byte-range .idx pull for dealiasing.

    Returns None when there is none, and says why in one line: each radar is then unfolded against the wind
    profile fitted to its own volume.

    HRRR's files hold the wind along the grid's own axes (uvRelativeToGrid 1), which lie up to 15 degrees off true
    north at the coasts; the radar azimuths are from true north, so the wind is turned to true north here."""
    ref_hr = ref_dt.replace(minute=0, second=0, microsecond=0)
    npz_cache = raw_dir / f"hrrr_{ref_hr:%Y%m%d_%HZ}_wind_bg_3d_true_north.npz"
    if npz_cache.is_file():
        try:
            WindBackground3D.from_npz(npz_cache)
            return npz_cache
        except Exception as exc:                 # cut short by a run that was stopped: it ended every later run in this folder
            print(f"woof rda build-obs: {npz_cache} cannot be read ({type(exc).__name__}: {exc}); it is made again", file=sys.stderr, flush=True)
            npz_cache.unlink()
    try:
        import eccodes
        from scipy.spatial import cKDTree
    except Exception as exc:
        _no_hrrr_wind(f"{type(exc).__name__}: {exc}")
        return None

    why: List[str] = []
    # Try ref_hr then ref_hr - 1h (for real-time cycles before current hour HRRR lands)
    for dt_try in (ref_hr, ref_hr - dt.timedelta(hours=1)):
        base = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{dt_try:%Y%m%d}/conus/hrrr.t{dt_try:%H}z.wrfprsf00.grib2"
        try:
            r_idx = sess.get(base + ".idx", timeout=15.0)
            if r_idx.status_code != 200:
                why.append(f"{dt_try:%Y-%m-%d %HZ}: HTTP {r_idx.status_code}")
                continue
            parsed = []
            for line in r_idx.text.splitlines():
                parts = line.split(":")
                if len(parts) >= 5:
                    parsed.append((int(parts[1]), parts[3], parts[4]))
            want_levels = {f"{p} mb" for p in HRRR_WIND_LEVELS_MB}
            recs = []
            for i, (sb, var, lev) in enumerate(parsed):
                eb = parsed[i + 1][0] - 1 if i + 1 < len(parsed) else -1
                if var in ("UGRD", "VGRD") and lev in want_levels:
                    recs.append((sb, eb, var, lev))
            if not recs:
                continue

            def fetch_msg(item: Tuple[int, int, str, str]):
                sb, eb, var, lev = item
                mb = int(lev.split()[0])
                hdr = {"Range": f"bytes={sb}-{eb}" if eb >= 0 else f"bytes={sb}-"}
                data = sess.get(base, headers=hdr, timeout=25.0).content
                with _ECCODES_LOCK:
                    mid = eccodes.codes_new_from_message(data)
                    ni = eccodes.codes_get(mid, "Ni")
                    nj = eccodes.codes_get(mid, "Nj")
                    vals = eccodes.codes_get_values(mid).reshape(nj, ni).astype(np.float32)
                    lats = lons = turn = None
                    if var == "UGRD" and mb == 850:
                        lats = eccodes.codes_get_array(mid, "latitudes").reshape(nj, ni).astype(np.float32)
                        lons = eccodes.codes_get_array(mid, "longitudes").reshape(nj, ni).astype(np.float32)
                        lons = np.where(lons > 180.0, lons - 360.0, lons)
                        if eccodes.codes_get(mid, "uvRelativeToGrid"):
                            if eccodes.codes_get(mid, "gridType") != "lambert":
                                raise ValueError("winds along a grid that is not Lambert conformal")
                            turn = _lambert_wind_turn(
                                lons, *(eccodes.codes_get(mid, k) for k in ("LoVInDegrees", "Latin1InDegrees", "Latin2InDegrees"))
                            ).astype(np.float32)
                    eccodes.codes_release(mid)
                return var, mb, vals, lats, lons, turn

            u_raw: Dict[int, np.ndarray] = {}
            v_raw: Dict[int, np.ndarray] = {}
            hlat = hlon = hturn = None
            with cf.ThreadPoolExecutor(max_workers=12) as ex:
                for var, mb, vals, la, lo, turn in ex.map(fetch_msg, recs):
                    if var == "UGRD":
                        u_raw[mb] = vals
                    else:
                        v_raw[mb] = vals
                    if la is not None:
                        hlat, hlon, hturn = la, lo, turn
            if hlat is None or hlon is None:
                continue

            reg_lats = np.arange(south - 1.5, north + 1.51, 0.10, dtype=np.float32)
            reg_lons = np.arange(west - 1.5, east + 1.51, 0.10, dtype=np.float32)
            mask = (hlat >= south - 2.0) & (hlat <= north + 2.0) & (hlon >= west - 2.0) & (hlon <= east + 2.0)
            ys, xs = np.nonzero(mask)
            if ys.size == 0:
                continue
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            sub_la, sub_lo = hlat[y0:y1, x0:x1], hlon[y0:y1, x0:x1]
            tree = cKDTree(np.column_stack([sub_la.ravel(), sub_lo.ravel()]))
            gla, glo = np.meshgrid(reg_lats, reg_lons, indexing="ij")
            _, nn = tree.query(np.column_stack([gla.ravel(), glo.ravel()]))
            nny, nnx = nn // sub_la.shape[1], nn % sub_la.shape[1]

            mbs = sorted([mb for mb in HRRR_WIND_LEVELS_MB if mb in u_raw and mb in v_raw], reverse=True)
            z_m = np.array([STD_HGT_M[mb] for mb in mbs], dtype=np.float32)
            u3 = np.zeros((len(mbs), len(reg_lats), len(reg_lons)), dtype=np.float32)
            v3 = np.zeros((len(mbs), len(reg_lats), len(reg_lons)), dtype=np.float32)
            for kz, mb in enumerate(mbs):
                u3[kz] = u_raw[mb][y0:y1, x0:x1][nny, nnx].reshape(len(reg_lats), len(reg_lons))
                v3[kz] = v_raw[mb][y0:y1, x0:x1][nny, nnx].reshape(len(reg_lats), len(reg_lons))
            if hturn is not None:
                a3 = hturn[y0:y1, x0:x1][nny, nnx].reshape(len(reg_lats), len(reg_lons))
                u3, v3 = u3 * np.cos(a3) + v3 * np.sin(a3), v3 * np.cos(a3) - u3 * np.sin(a3)
            bg = WindBackground3D(z_levels_m=z_m, lats=reg_lats, lons=reg_lons, u_grid=u3, v_grid=v3, source=f"HRRR_{dt_try:%Y%m%d_%HZ}_F000_3D")
            raw_dir.mkdir(parents=True, exist_ok=True)
            part = npz_cache.with_suffix(".part.npz")
            bg.save_npz(part)
            os.replace(part, npz_cache)
            return npz_cache
        except Exception as exc:
            why.append(f"{dt_try:%Y-%m-%d %HZ}: {type(exc).__name__}: {exc}")
            continue
    _no_hrrr_wind("; ".join(why) or "its file holds no wind over the domain")
    return None


DENSE_NO_ECHO_KM = 3.0


def wind_for_dealiasing(
    sess: requests.Session,
    raw_dir: Path,
    t_beg_dt: dt.datetime,
    t0_dt: dt.datetime,
    bounds_wesn: Tuple[float, float, float, float],
    use_hrrr_bg: bool,
    wind_files: Sequence[Path] = (),
) -> Optional[Path]:
    """The wind the radial velocities are unfolded against: the named files, else HRRR; None leaves each radar to the profile
    fitted to its own volume."""
    west, east, south, north = bounds_wesn
    if not wind_files:
        return try_build_hrrr_wind_bg(sess, raw_dir, t_beg_dt, south, north, west, east) if use_hrrr_bg else None
    from .start_wind import wind_from_files

    path = raw_dir / "own_wind_bg_3d.npz"
    wind_from_files(wind_files, t_beg_dt + (t0_dt - t_beg_dt) / 2, south, north, west, east).save_npz(path)
    return path


def _process_one_volume_worker(
    args: Tuple[str, str, float, float, float, float, float, float, float, float]
) -> Dict[str, Any]:
    """The volume's reports, or ``not_read`` with the reason when the file is damaged."""
    site, path_str, south, north, west, east, dx_km, dz_m, t_start_utc, t_end_utc, *box = args     # box: km, of the no-echo reports
    try:
        dec = decode_nexrad_file(path_str, moments=("REF", "VEL", "SW", "RHO"), fallback_icao=site, decompress_workers=1)
        if dec.n_radials_total == 0 or not dec.sweeps:
            return {"not_read": "it holds no radar beams" if os.path.getsize(path_str) else "it is empty"}
        return _decoded_to_vol_result(dec, south, north, west, east, dx_km, dz_m, t_start_utc, t_end_utc, _WORKER_WIND_BG, *box, **_WORKER_WINDS)
    except Exception as exc:
        return {"not_read": f"{type(exc).__name__}: {exc}"}


def _decoded_to_vol_result(
    dec: DecodedRadarData,
    south: float,
    north: float,
    west: float,
    east: float,
    dx_km: float,
    dz_m: float,
    t_start_utc: float,
    t_end_utc: float,
    wind_bg: Optional[WindBackground3D],
    clear_air_dx_km: float = 6.0,
    **winds: Any,                      # radar_winds of build_multi_radar_3d_obs
) -> Dict[str, Any]:
    grid = GridSpec3D(
        south=south, north=north, west=west, east=east,
        dx_km=dx_km, dz_m=dz_m, z_min_m=500.0, z_max_m=15000.0, dt_sec=120,
    )
    res = build_multi_radar_3d_obs(
        [dec], grid=grid, t_start_utc=t_start_utc, t_end_utc=t_end_utc,
        wind_bg=wind_bg, sigma_z_dbz=12.0, min_gates_z=2, min_gates_vr=2,
        build_clear_air=False, clear_air_dx_km=clear_air_dx_km, **winds,
    )
    els = [sw.elev_deg_mean for sw in dec.sweeps if LOWEST_TILT_DEG <= sw.elev_deg_mean <= 20.0]
    return {
        "icao": dec.icao,
        "lat": dec.site_lat,
        "lon": dec.site_lon,
        "alt_m": dec.site_alt_m,
        "min_el": min(els) if els else 0.5,
        "max_el": max(els) if els else 19.5,
        "n_radials": dec.n_radials_total,
        "z": res["z"],
        "vr": res["vr"],
        "ground": res["ground"],
        "seen": res["seen"],
        "seen_dx_km": clear_air_dx_km,
        "dealiasing": res["dealiasing"],
        "per_radar": res["multi_doppler"]["per_radar"].get(dec.icao, {}),
        "found_wind": res["found_winds"].get(dec.icao),
        "t_first": dec.min_timestamp_utc,
    }


def _winds_found(radar_winds: str, vol_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """For the receipt: how the winds were unfolded, and what was found in each scan; nothing where the default is used."""
    if radar_winds == "model":
        return {}
    at = lambda r: f"{r['icao']} {dt.datetime.fromtimestamp(r['t_first'], dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ}"
    return {"radar_winds": radar_winds, "volume_winds": {at(r): r["found_wind"]["facts"] for r in vol_results if r.get("found_wind")}}



def assemble_window_from_volume_results(
    vol_results: Sequence[Dict[str, Any]],
    grid: GridSpec3D,
    t_s: float,
    t_e: float,
    clear_air_dx_km: float = 6.0,
    clear_air_levels_m: Sequence[float] = (1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0, 7000.0, 8000.0, 9000.0, 10000.0),
    sigma_z_dbz: float = 12.0,
    dense_no_echo: bool = False,
) -> Dict[str, Any]:
    """Fuse multi-radar Z superobs, keep per-radar Vr superobs, and build 3D clear-air (Z=0 dBZ).

    ``dense_no_echo`` (``--dense-no-echo``) writes a no-echo report every ``DENSE_NO_ECHO_KM`` for each of the times 0, 5, 10 ...
    minutes into the window, taken away only by echo of 5 dBZ or more next to it in that time's own five minutes. Its volumes
    must have been read with that box size."""
    if dense_no_echo:
        clear_air_dx_km = DENSE_NO_ECHO_KM
    if any(q.get("seen_dx_km", clear_air_dx_km) != clear_air_dx_km for q in vol_results):
        raise ValueError(f"the scans were read for no-echo boxes of another size than {clear_air_dx_km:g} km")
    z_parts = {k: [] for k in ("latitude", "longitude", "height", "dateTime", "reflectivity")}
    vr_parts = {k: [] for k in (
        "latitude", "longitude", "height", "stationElevation", "beamAzimuthAngle",
        "beamTiltAngle", "sinTilt", "cosAzimuthCosTilt", "sinAzimuthCosTilt",
        "dateTime", "stationIdentification", "radialVelocity", "error", "reflectivity", "nyquistVelocity",
    )}
    radar_meta: Dict[str, Dict[str, Any]] = {}
    per_radar: Dict[str, Dict[str, int]] = {}
    da_agg: Dict[str, Any] = {
        "wind_bg_source": "none",           # no volume in this window; else every background its volumes used
        "n_sweeps_z": 0, "n_sweeps_vr": 0, "n_gates_z_raw": 0, "n_gates_z_qc_pass": 0,
        "n_gates_vr_raw": 0, "n_gates_vr_qc_pass": 0,
        "n_gates_vr_unfolded_bg": 0, "n_gates_vr_unfolded_spatial": 0, "n_boxes_vr_left_out_birds": 0,
    }

    gnd_parts: List[Dict[str, np.ndarray]] = []
    seen: List[Tuple[float, float, np.ndarray]] = []
    scanned: Dict[str, float] = {}              # height of every radar that looked, echo or none
    for vr_item in vol_results:
        ic = vr_item["icao"]
        here = [q for q in vr_item.get("seen", ()) if q[1] >= t_s and q[0] <= t_e]
        if here:
            seen += here
            scanned[ic] = float(vr_item["alt_m"])
        gnd = vr_item.get("ground")
        if gnd is not None:
            use = (gnd["dateTime"] >= t_s) & (gnd["dateTime"] <= t_e)
            gnd_parts.append({k: a[use] for k, a in gnd.items()})
        z_d, v_d = vr_item["z"], vr_item["vr"]
        zm = (z_d["dateTime"] >= t_s) & (z_d["dateTime"] <= t_e) if len(z_d["dateTime"]) else np.zeros(0, dtype=bool)
        vm = (v_d["dateTime"] >= t_s) & (v_d["dateTime"] <= t_e) if len(v_d["dateTime"]) else np.zeros(0, dtype=bool)
        if not np.any(zm) and not np.any(vm):
            continue
        rm = radar_meta.setdefault(ic, {
            "lat": vr_item["lat"], "lon": vr_item["lon"], "alt_m": vr_item["alt_m"],
            "min_el": vr_item["min_el"], "max_el": vr_item["max_el"],
        })
        rm["min_el"] = min(rm["min_el"], vr_item["min_el"])
        rm["max_el"] = max(rm["max_el"], vr_item["max_el"])
        pr = per_radar.setdefault(ic, {"volumes": 0, "z_superobs_raw": 0, "vr_superobs": 0})
        pr["volumes"] += 1
        if np.any(zm):
            for k in z_parts:
                z_parts[k].append(z_d[k][zm])
            pr["z_superobs_raw"] += int(np.sum(zm))
        if np.any(vm):
            for k in vr_parts:
                vr_parts[k].append(v_d[k][vm])
            pr["vr_superobs"] += int(np.sum(vm))
        da = vr_item.get("dealiasing", {})
        if da.get("wind_bg_source"):
            used = set(filter(lambda k: k != "none", da_agg["wind_bg_source"].split("+"))) | {str(da["wind_bg_source"])}
            da_agg["wind_bg_source"] = "+".join(sorted(used))
        for k in (
            "n_sweeps_z", "n_sweeps_vr", "n_gates_z_raw", "n_gates_z_qc_pass",
            "n_gates_vr_raw", "n_gates_vr_qc_pass",
            "n_gates_vr_unfolded_bg", "n_gates_vr_unfolded_spatial", "n_boxes_vr_left_out_birds",
        ):
            da_agg[k] += int(da.get(k, 0))

    ny, nx, nz = grid.ny, grid.nx, grid.nz
    stride_y, stride_z, stride_t = nx, nx * ny, nx * ny * nz

    if z_parts["latitude"]:
        zla = np.concatenate(z_parts["latitude"])
        zlo = np.concatenate(z_parts["longitude"])
        zh = np.concatenate(z_parts["height"])
        zt = np.concatenate(z_parts["dateTime"])
        zz = np.concatenate(z_parts["reflectivity"])
        ix = np.clip(((zlo - grid.west) / grid.dlon).astype(np.int64), 0, nx - 1)
        iy = np.clip(((zla - grid.south) / grid.dlat).astype(np.int64), 0, ny - 1)
        iz = np.clip(((zh - grid.z_min_m) / grid.dz_m).astype(np.int64), 0, nz - 1)
        it = np.maximum(0, ((zt - t_s) // grid.dt_sec).astype(np.int64))
        keys = it * stride_t + iz * stride_z + iy * stride_y + ix
        order = np.argsort(keys)
        uniq, fidx, cnts = np.unique(keys[order], return_index=True, return_counts=True)
        cntf = cnts.astype(np.float64)
        zlin = np.power(10.0, zz[order].astype(np.float64) * 0.1)
        z_dbz = (10.0 * np.log10(np.maximum(1e-3, np.add.reduceat(zlin, fidx) / cntf))).astype(np.float32)
        z_lat = (np.add.reduceat(zla[order].astype(np.float64), fidx) / cntf).astype(np.float32)
        z_lon = (np.add.reduceat(zlo[order].astype(np.float64), fidx) / cntf).astype(np.float32)
        z_h = (np.add.reduceat(zh[order].astype(np.float64), fidx) / cntf).astype(np.float32)
        z_t = np.rint(np.add.reduceat(zt[order].astype(np.float64), fidx) / cntf).astype(np.int64)
        z_err = np.full(len(uniq), sigma_z_dbz, dtype=np.float32)
        z_sid = np.array(["MULTI3D"] * len(uniq), dtype=object)
        z_isca = np.zeros(len(uniq), dtype=np.int32)
    else:
        z_lat = z_lon = z_h = z_dbz = z_err = np.zeros(0, dtype=np.float32)
        z_t = np.zeros(0, dtype=np.int64)
        z_sid = np.zeros(0, dtype=object)
        z_isca = np.zeros(0, dtype=np.int32)

    if vr_parts["latitude"]:
        vr_out = {k: np.concatenate(vr_parts[k]) for k in vr_parts}
    else:
        vr_out = {
            k: (np.zeros(0, dtype=np.int64) if k == "dateTime" else (np.zeros(0, dtype=object) if k == "stationIdentification" else np.zeros(0, dtype=np.float32)))
            for k in vr_parts
        }

    # 3D Clear-Air (Z = 0 dBZ) in boxes a gate of some radar looked at, with 1-cell echo halo guard
    ca_dlat = clear_air_dx_km / 111.195
    ca_dlon = clear_air_dx_km / (111.195 * max(0.2, math.cos(math.radians(grid.center_lat))))
    ca_ny = max(1, int(math.ceil((grid.north - grid.south) / ca_dlat)))
    ca_nx = max(1, int(math.ceil((grid.east - grid.west) / ca_dlon)))
    ca_z_arr = np.asarray(clear_air_levels_m, dtype=np.float32)
    ca_nz = len(ca_z_arr)
    base_elev = float(np.median(list(scanned.values()))) if scanned else 200.0
    lats_1d = grid.south + (np.arange(ca_ny, dtype=np.float64) + 0.5) * ca_dlat
    lons_1d = grid.west + (np.arange(ca_nx, dtype=np.float64) + 0.5) * ca_dlon
    ground_at = {k: np.concatenate([g[k] for g in gnd_parts]) for k in ("latitude", "longitude", "height", "dateTime")} if gnd_parts else None
    not_ground = True if ground_at is None else ~ground_boxes(ground_at, grid, ca_dlat, ca_dlon, ca_z_arr, base_elev)

    def no_echo(t0: float, t1: float, blocks: np.ndarray) -> np.ndarray:
        """Boxes (level, y, x) a beam passed between t0 and t1 with no echo report of ``blocks`` in them or in a box beside them."""
        ca_echo = np.zeros((ca_nz, ca_ny, ca_nx), dtype=bool)
        if np.any(blocks):
            cy = np.clip(((z_lat[blocks] - grid.south) / ca_dlat).astype(np.int32), 0, ca_ny - 1)
            cx = np.clip(((z_lon[blocks] - grid.west) / ca_dlon).astype(np.int32), 0, ca_nx - 1)
            cz = np.clip(np.rint((z_h[blocks] - base_elev - ca_z_arr[0]) / 1000.0).astype(np.int32), 0, ca_nz - 1)
            ca_echo[cz, cy, cx] = True
        pad = np.pad(ca_echo, ((1, 1), (1, 1), (1, 1)), mode="constant", constant_values=False)
        echo_halo = np.zeros_like(ca_echo)
        for dz_s in range(3):
            for dy_s in range(3):
                for dx_s in range(3):
                    echo_halo |= pad[dz_s : dz_s + ca_nz, dy_s : dy_s + ca_ny, dx_s : dx_s + ca_nx]
        return seen_levels(seen, t0, t1, ca_ny, ca_nx, base_elev + ca_z_arr.astype(np.float64)) & ~echo_halo & not_ground

    if dense_no_echo:
        lists = []
        for at in np.linspace(t_s, t_e, max(2, int(round((t_e - t_s) / 300.0)) + 1)):
            t0 = min(max(at - 150.0, t_s), t_e - 300.0)               # the first and the last list: the first and the last five minutes
            blocks = (z_t >= t0) & (z_t <= t0 + 300.0) & (z_dbz >= 5.0)
            lists.append((min(max(at, t_s + 60.0), t_e - 60.0), no_echo(t0, t0 + 300.0, blocks)))
    else:
        lists = [(t_e - 60.0, no_echo(t_s, t_e, np.ones(len(z_lat), dtype=bool)))]
    found = [np.nonzero(m) for _at, m in lists]
    kz_i, ky_i, kx_i = (np.concatenate(c) for c in zip(*found))
    n_ca = int(kz_i.size)
    ca_out = {
        "latitude": lats_1d[ky_i].astype(np.float32),
        "longitude": lons_1d[kx_i].astype(np.float32),
        "height": (ca_z_arr[kz_i] + base_elev).astype(np.float32),
        "dateTime": np.concatenate([np.full(f[0].size, int(round(at)), dtype=np.int64) for (at, _m), f in zip(lists, found)]),
        "stationIdentification": np.array(["CLEAR3D"] * n_ca, dtype=object),
        "isClearAir": np.ones(n_ca, dtype=np.int32),
        "reflectivity": np.zeros(n_ca, dtype=np.float32),
        "error": np.full(n_ca, sigma_z_dbz, dtype=np.float32),
    }
    return {
        "z": {
            "latitude": z_lat, "longitude": z_lon, "height": z_h,
            "dateTime": z_t, "stationIdentification": z_sid,
            "isClearAir": z_isca, "reflectivity": z_dbz, "error": z_err,
        },
        "clear_air": ca_out,
        "vr": vr_out,
        "dealiasing": da_agg,
        "multi_doppler": {"n_radars_active": len(radar_meta), "radars": sorted(radar_meta.keys()), "per_radar": per_radar},
        "clear_air_stats": {"enabled": True, "n_obs": n_ca},
    }


def within(seconds: float, fn, *args):
    """``fn(*args)`` given up after ``seconds`` whatever it is waiting for (a request's own timeouts bound each wait, not
    the sum of its retries); the abandoned call is a daemon thread, so it does not hold the program at its end."""
    box: Dict[str, Any] = {}

    def run() -> None:
        try:
            box["value"] = fn(*args)
        except BaseException as exc:
            box["error"] = exc

    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(max(0.0, seconds))
    if th.is_alive():
        raise TimeoutError(f"no answer within {seconds:.0f} s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def station_row(sid: str, lat: float, lon: float, elev: float, ts: float, tk: float, tdk: float, drct: float,
                sknt: float, alti: float) -> Optional[dict]:
    """One station report in the units the observation file holds (temperatures K, wind from ``drct`` degrees at ``sknt``
    knots, altimeter setting in inches of mercury), or None when it holds nothing usable."""
    if drct == 0.0 and sknt > 0.0:          # north is 360 and 0 is calm: with a speed the direction was not measured
        drct = float("nan")
    if math.isfinite(drct) and math.isfinite(sknt):
        wspd = sknt * 0.514444
        rad = math.radians(drct)
        u, v = -wspd * math.sin(rad), -wspd * math.cos(rad)
    else:
        u = v = float("nan")
    ps_pa = (alti * 3386.389) * ((1.0 - 2.25577e-5 * elev) ** 5.25588) if (math.isfinite(alti) and 27.0 < alti < 32.0) else float("nan")
    q = float("nan")
    if math.isfinite(tdk) and 200.0 < tdk < 320.0:
        tc = tdk - 273.15
        es = 611.2 * math.exp(17.67 * tc / (tc + 243.5))
        # with no altimeter setting, the standard atmosphere's pressure at the station's height
        pp = ps_pa if math.isfinite(ps_pa) and ps_pa > 50000.0 else 101325.0 * (1.0 - 2.25577e-5 * elev) ** 5.25588
        q = max(1e-5, min(0.035, 0.622 * es / max(1000.0, pp - 0.378 * es)))
    if not any(math.isfinite(x) for x in (tk, q, u, v, ps_pa)):
        return None
    return {"sid": sid, "lat": lat, "lon": lon, "elev": elev, "t": ts, "tk": tk, "q": q, "u": u, "v": v, "ps": ps_pa}


def second_source_stations(sess: requests.Session, states: Sequence[str], t_q1: dt.datetime, t_q2: dt.datetime,
                           rows: Dict[Tuple[str, int], dict], answered: set) -> None:
    """The same METAR reports from the US aviation weather service, which keeps about the last 15 days, put in ``rows``
    as each state's answer comes, and the state in ``answered`` once its answers are complete, reports or none. Asked by
    state: over a wide box the service leaves stations out (94 of 278 over Georgia and Florida). An answer holds the newest reports up to the service's limit; the older ones are asked for after it."""
    t_beg = t_q1.timestamp()
    num = lambda x: float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else float("nan")

    def ask(st: str) -> None:
        until = t_q2
        for _ in range(12):
            hours = max(1, math.ceil((until.timestamp() - t_beg) / 3600.0))
            r = sess.get(f"{STATION_SECOND}?ids=@{st}&date={until:%Y%m%d_%H%M}&hours={hours}&format=json",
                         timeout=(STATION_CONNECT_S, 30.0))
            r.raise_for_status()
            got = r.json() if r.status_code != 204 and r.text.strip() else []
            oldest = until.timestamp()
            for x in got:
                try:
                    ts = float(x["obsTime"])
                    oldest = min(oldest, ts)
                    one = station_row(str(x["icaoId"]), float(x["lat"]), float(x["lon"]),
                                      num(x["elev"]) if math.isfinite(num(x.get("elev"))) else 100.0, ts,
                                      num(x.get("temp")) + 273.15, num(x.get("dewp")) + 273.15, num(x.get("wdir")),
                                      num(x.get("wspd")), num(x.get("altim")) / 33.86389)
                except (KeyError, TypeError, ValueError):
                    continue
                if one is not None:
                    rows[one["sid"], int(ts)] = {**one, "state": st}
            if len(got) < STATION_SECOND_MAX_ROWS or oldest <= t_beg or oldest >= until.timestamp():
                break
            until = dt.datetime.fromtimestamp(oldest, dt.timezone.utc)
        answered.add(st)

    errors = []
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        for f in [ex.submit(ask, st) for st in states]:
            try:
                f.result()
            except Exception as exc:
                errors.append(exc)
    if errors and not rows:
        raise errors[0]


def fetch_and_build_surface_obs(
    sess: requests.Session,
    out_dir: Path,
    t0_dt: dt.datetime,
    window_min: int,
    south: float,
    north: float,
    west: float,
    east: float,
) -> Dict[str, Any]:
    """Fetch lower-48 IEM ASOS/METAR observations strictly for [T0-window-30m, T0] (no future obs after T0).
    Asks one request after the other, ten states in each (the most the archive takes; many at once are turned away and
    once cost 85% of the stations), and state by state where such a request fails; writes both minute-stamped
    (surface_obs_YYYYMMDD_HHMMZ.nc4) and cycle-hour (surface_obs_YYYYMMDD_HHZ.nc4) files.
    What that archive does not answer comes from the US aviation weather service: single states, or all of them."""
    t0_wall = time.time()
    states = select_states_for_bounds(west, east, south, north)
    t_q1 = t0_dt - dt.timedelta(minutes=window_min + 30)
    t_q2 = t0_dt  # Strictly <= T0: no observation after the analysis time
    t_end_epoch = t0_dt.timestamp()

    def _parse_csv(csv_text: str) -> List[dict]:
        rows = []
        for row in csv.DictReader(io.StringIO(csv_text)):
            try:
                lat, lon = float(row["lat"]), float(row["lon"])
                if not (south <= lat <= north and west <= lon <= east):
                    continue
                ts = dt.datetime.strptime(row["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc).timestamp()
                if ts > t_end_epoch:
                    continue  # Strictly enforce <= T0.
                elev = float(row["elevation"]) if row["elevation"] not in ("M", "") else 100.0
                tmpf = float(row["tmpf"]) if row["tmpf"] not in ("M", "") else float("nan")
                dwpf = float(row["dwpf"]) if row["dwpf"] not in ("M", "") else float("nan")
                drct = float(row["drct"]) if row["drct"] not in ("M", "") else float("nan")
                sknt = float(row["sknt"]) if row["sknt"] not in ("M", "") else float("nan")
                alti = float(row["alti"]) if row["alti"] not in ("M", "") else float("nan")
                tk = (tmpf - 32.0) * 5.0 / 9.0 + 273.15 if math.isfinite(tmpf) else float("nan")
                tdk = (dwpf - 32.0) * 5.0 / 9.0 + 273.15 if math.isfinite(dwpf) else float("nan")
                in_text = re.search(r" RMK.*\bT([01])(\d{3})(?:([01])(\d{3}))?\b", row.get("metar") or "")
                if in_text and not math.isfinite(tk) and not math.isfinite(tdk):
                    deg = [None if v is None else (-0.1 if s == "1" else 0.1) * int(v) + 273.15 for s, v in (in_text.group(1, 2), in_text.group(3, 4))]
                    tk, tdk = deg[0], float("nan") if deg[1] is None else deg[1]
                one = station_row(f"K{row['station']}" if len(row["station"]) == 3 else row["station"],
                                  lat, lon, elev, ts, tk, tdk, drct, sknt, alti)
                if one is not None:
                    rows.append(one)
            except Exception:
                continue
        return rows

    t_ask = t_q2 + dt.timedelta(minutes=1)
    query = (f"&data=tmpf&data=dwpf&data=drct&data=sknt&data=alti&data=mslp&data=metar"
             f"&year1={t_q1.year}&month1={t_q1.month}&day1={t_q1.day}&hour1={t_q1.hour}&minute1={t_q1.minute}"
             f"&year2={t_ask.year}&month2={t_ask.month}&day2={t_ask.day}&hour2={t_ask.hour}&minute2={t_ask.minute}"
             f"&tz=Etc%2FUTC&format=onlycomma&latlon=yes&elev=yes&missing=M")
    got: Dict[str, Any] = {"rows": [], "mode": "single_multi_network" if len(states) <= STATION_ARCHIVE_STATES else "groups_of_networks",
                           "open": list(states)}

    def ask_archive(until: float) -> None:
        """Ten states in a request, one request at a time; one by one only where the archive replied but refused the ten."""
        def ask(names: List[str], read: float) -> None:
            rows = _parse_csv(_ok(sess.get(
                f"{STATION_ARCHIVE}cgi-bin/request/asos.py?{'&'.join(f'network={st}_ASOS' for st in names)}{query}",
                timeout=(STATION_CONNECT_S, read))).text)
            got["rows"] = got["rows"] + rows
            got["open"] = [st for st in got["open"] if st not in names]

        def pause(exc: Exception, attempt: int, short: float) -> None:
            # a session that repeats a 429 by itself ends in a RetryError, which has the number in its text only
            busy = getattr(getattr(exc, "response", None), "status_code", None) == 429 or "429" in str(exc)
            time.sleep((2.0 if busy else short) * (attempt + 1))

        def ask_to_the_end() -> None:
            """For a day the second source no longer keeps, this archive is the only one: what it drops or puts off ("too many
            requests") is asked again as long as there is time, and ten states it cannot answer together one by one. Three tries
            once ended the step after 45 of its 60 seconds with ten of sixteen states missing (21 May 2024)."""
            queue = [(got["open"][i:i + STATION_ARCHIVE_STATES], 0) for i in range(0, len(got["open"]), STATION_ARCHIVE_STATES)]
            while queue and time.time() < until:
                names, attempt = queue.pop(0)
                try:
                    ask(names, 25.0 if len(names) > 1 else 15.0)
                except Exception as exc:
                    code = getattr(getattr(exc, "response", None), "status_code", None)
                    busy = code == 429 or "429" in str(exc)
                    replied = not busy and not isinstance(exc, (requests.exceptions.ConnectionError, requests.exceptions.Timeout))
                    if replied and len(names) > 1 and attempt + 1 >= STATION_TRIES:
                        got["mode"] = "polite_sequential_fallback"
                        queue += [([st], 0) for st in names]
                    elif not (replied and len(names) == 1 and code is not None and 400 <= code < 500):      # one state refused stays refused
                        queue.append((names, attempt + 1))
                    time.sleep(max(0.0, min((2.0 if busy else 0.5) * (attempt + 1), 8.0, until - time.time())))

        if too_old:
            return ask_to_the_end()

        # A group that fails is asked again after the others, its failures counted for itself alone.
        still = got["open"]
        groups = [still[i:i + STATION_ARCHIVE_STATES] for i in range(0, len(still), STATION_ARCHIVE_STATES)]
        queue, answers = [(g, 0) for g in groups], []      # answers: groups the archive replied to, if only to refuse
        while queue and time.time() < until:
            group, attempt = queue.pop(0)
            try:
                ask(group, 25.0)
            except Exception as exc:
                if not isinstance(exc, (requests.exceptions.ConnectionError, requests.exceptions.Timeout)):
                    answers.append(group)
                if attempt + 1 < STATION_TRIES:
                    pause(exc, attempt, 0.5)
                    queue.append((group, attempt + 1))
        single = [st for g in groups if g in answers for st in g if st in got["open"]]
        if single:
            got["mode"] = "polite_sequential_fallback"
        for st in single:
            for attempt in range(STATION_TRIES):
                if time.time() >= until:
                    return
                try:
                    ask([st], 15.0)
                    break
                except Exception as exc:
                    pause(exc, attempt, 0.3)

    def _ok(r):
        r.raise_for_status()
        return r

    second: Dict[Tuple[str, int], dict] = {}
    replied: set = set()                 # states the second source answered for, with reports or none
    tried: List[str] = []
    deadline = t0_wall + STATION_TOTAL_S
    too_old = time.time() - t_q1.timestamp() > STATION_SECOND_DAYS * 86400.0
    turn = 0
    while states:
        left = deadline - time.time()
        share = left if too_old else min(STATION_ARCHIVE_S, max(1.0, left - 5.0))
        tried = []
        try:
            within(share, ask_archive, time.time() + share)
        except TimeoutError as exc:
            tried.append(f"{STATION_ARCHIVE}: {exc}")
        names = [st for st in (got["open"] or ([] if got["rows"] else states)) if st not in replied]
        if names and not too_old:
            try:
                within(max(1.0, deadline - time.time()), second_source_stations, sess, names, t_q1, t_q2, second, replied)
            except Exception as exc:
                tried.append(f"{STATION_SECOND}: {type(exc).__name__}")
        # with nothing at all from either, both are asked again after a pause for as long as the step may take
        turn += 1
        if got["rows"] or second or not set(got["open"]) - replied or deadline - time.time() < 2.0 * turn + 3.0:
            break
        time.sleep(2.0 * turn)

    still = list(got["open"])           # read before the rows: an answer that comes now is counted once more, never lost
    all_rows, fetch_mode, source, note = list(got["rows"]), got["mode"], "IEM_ASOS_METAR_PUBLIC", None
    filled = [r for r in list(second.values())
              if south <= r["lat"] <= north and west <= r["lon"] <= east and t_q1.timestamp() <= r["t"] <= t_end_epoch]
    by_source = {STATION_ARCHIVE: len(all_rows), STATION_SECOND: len(filled)}
    from_second = [st for st in states if st in {r["state"] for r in filled}]
    without = [st for st in still if st not in replied]
    empty = [st for st in states if st in replied and st not in from_second] if all_rows or filled or without else list(states)
    if filled:
        fetch_mode, source = ((f"{fetch_mode}+aviationweather_metar", "IEM_ASOS_METAR_PUBLIC+AVIATIONWEATHER_GOV_METAR") if all_rows
                              else ("aviationweather_metar", "AVIATIONWEATHER_GOV_METAR"))
    all_rows = all_rows + filled
    lacks = ((f"; no answer for {', '.join(without)}" if without else "") + (f"; no report in {', '.join(empty)}" if empty else ""))
    if all_rows:
        outcome = "reports"
        line = f"{len(all_rows)} station reports: {by_source[STATION_ARCHIVE]} from {STATION_ARCHIVE.split('/')[2]}" + (
            f", {len(filled)} from {STATION_SECOND.split('/')[2]}" if filled or still else "") + lacks
        if without:
            note = f"No answer for the stations of {', '.join(without)}, from {STATION_ARCHIVE} or from {STATION_SECOND}: their reports are missing."
    else:
        fetch_mode, source = "none", "none"
        if not without:
            outcome, line = "no_reports_in_the_area", "surface reports: none, " + (
                f"{STATION_ARCHIVE.split('/')[2]} did not answer and {STATION_SECOND.split('/')[2]} has no reports in this area" if still
                else "no reports in this area")
        else:
            outcome = "no_answer"
            line = ("surface reports: none, the archive did not answer and the second source keeps only the last 15 days" if too_old
                    else "surface reports: none, both sources did not answer" if len(without) == len(states)
                    else "surface reports: none" + lacks)
        note = f"No station reports were available: {line}" + (f" ({'; '.join(tried)})" if tried else "") + ". This set has radar only."
    if states:
        print(f"woof rda: {line}", file=sys.stderr, flush=True)

    def is_holdout(sid: str) -> bool:
        h = hashlib.sha256(f"{HOLDOUT_SALT}{sid}".encode("utf-8")).hexdigest()
        return (int(h[:8], 16) % 10000) < 2000

    train_sids = {r["sid"] for r in all_rows if not is_holdout(r["sid"])}
    hold_sids = {r["sid"] for r in all_rows if is_holdout(r["sid"])}
    assert train_sids.isdisjoint(hold_sids)

    def write_subset(sub: List[dict], t_s: float, t_e: float, dest: Path) -> int:
        by_key: Dict[Tuple[str, int], List[dict]] = {}
        for r in sub:
            if t_s - 1800 <= r["t"] <= t_e:  # Strictly <= t_e (no future obs after T0)
                by_key.setdefault((r["sid"], int((r["t"] - t_s) // 900)), []).append(r)
        # Of a station's reports in one quarter hour each quantity comes once, from the newest report that has it: the
        # five-minute reports have no temperature in the archive's table, and as the newest they took the full hourly
        # report's place (116 of 437 airports lost temperature and dew point, seven storm days).
        rows = []
        for reports in by_key.values():
            open_ = [("tk",), ("q",), ("u", "v"), ("ps",)]
            for r in sorted(reports, key=lambda r: -r["t"]):
                has = [g for g in open_ if all(math.isfinite(r[x]) for x in g)]
                if has:
                    rows.append({**r, **{x: float("nan") for g in ((("tk",), ("q",), ("u", "v"), ("ps",))) if g not in has for x in g}})
                    open_ = [g for g in open_ if g not in has]
        la = np.array([r["lat"] for r in rows], dtype=np.float32) if rows else np.zeros(0, dtype=np.float32)
        lo = np.array([r["lon"] for r in rows], dtype=np.float32) if rows else np.zeros(0, dtype=np.float32)
        el = np.array([r["elev"] for r in rows], dtype=np.float32) if rows else np.zeros(0, dtype=np.float32)
        hh = (el + 2.0).astype(np.float32)
        tt = np.array([int(round(r["t"])) for r in rows], dtype=np.int64) if rows else np.zeros(0, dtype=np.int64)
        st = np.array([r["sid"] for r in rows], dtype=object) if rows else np.zeros(0, dtype=object)
        ps = np.array([r["ps"] for r in rows], dtype=np.float32) if rows else np.zeros(0, dtype=np.float32)
        tk = np.array([r["tk"] for r in rows], dtype=np.float32) if rows else np.zeros(0, dtype=np.float32)
        q = np.array([r["q"] for r in rows], dtype=np.float32) if rows else np.zeros(0, dtype=np.float32)
        u = np.array([r["u"] for r in rows], dtype=np.float32) if rows else np.zeros(0, dtype=np.float32)
        v = np.array([r["v"] for r in rows], dtype=np.float32) if rows else np.zeros(0, dtype=np.float32)
        return write_obs_group_nc4(
            dest,
            {
                "latitude": (la, "degrees_north"),
                "longitude": (lo, "degrees_east"),
                "height": (hh, "m"),
                "stationElevation": (el, "m"),
                "pressure": (np.where(np.isfinite(ps), ps, 100000.0).astype(np.float32), "Pa"),
                "dateTime": (tt, "seconds since 1970-01-01T00:00:00Z"),
                "stationIdentification": (st, ""),
            },
            {
                "airTemperature": (tk, np.full(len(rows), 1.5, dtype=np.float32), "K"),
                "specificHumidity": (q, np.full(len(rows), 0.0015, dtype=np.float32), "kg kg-1"),
                "windEastward": (u, np.full(len(rows), 2.0, dtype=np.float32), "m s-1"),
                "windNorthward": (v, np.full(len(rows), 2.0, dtype=np.float32), "m s-1"),
                "stationPressure": (ps, np.full(len(rows), 120.0, dtype=np.float32), "Pa"),
            },
            {"source": source, "cycle_t0_utc": t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ"), "fetch_mode": fetch_mode},
        )

    t_s = (t0_dt - dt.timedelta(minutes=window_min)).timestamp()
    t_e = t0_dt.timestamp()
    p_train_min = out_dir / surface_obs_filename(t0_dt, holdout=False, minute_stamped=True)
    p_hold_min = out_dir / surface_obs_filename(t0_dt, holdout=True, minute_stamped=True)
    p_train_hr = out_dir / surface_obs_filename(t0_dt, holdout=False, minute_stamped=False)
    p_hold_hr = out_dir / surface_obs_filename(t0_dt, holdout=True, minute_stamped=False)
    tr_sub = [r for r in all_rows if r["sid"] in train_sids]
    ho_sub = [r for r in all_rows if r["sid"] in hold_sids]
    n_tr = write_subset(tr_sub, t_s, t_e, p_train_min)
    n_ho = write_subset(ho_sub, t_s, t_e, p_hold_min)
    if not n_tr and not note:
        note = (f"No station reports were available for the analysis: "
                + ("the few in this area are held back for checking" if n_ho else "none lies in the window")
                + ". This set has radar only.")
        print(f"woof rda: {note}", file=sys.stderr, flush=True)
    # Keep hour-named copy for backward compatibility. A set with no reports has no file, and an older one is not left
    # in its place.
    import shutil as _sh
    for n_sub, p_min, p_hr in ((n_tr, p_train_min, p_train_hr), (n_ho, p_hold_min, p_hold_hr)):
        if n_sub:
            _sh.copy2(p_min, p_hr)
        else:
            p_min.unlink(missing_ok=True)
            p_hr.unlink(missing_ok=True)
    return {
        "states_queried": states,
        "fetch_mode": fetch_mode,
        "outcome": outcome,
        "reports_by_source": by_source,
        "states": {"asked": list(states), "no_answer": without, "no_report": empty, "from_second_source": from_second},
        "source": source,
        "note": note,
        "train_path": str(p_train_min) if n_tr else None,
        "train_hour_compat_path": str(p_train_hr) if n_tr else None,
        "holdout_path": str(p_hold_min) if n_ho else None,
        "n_train_obs": n_tr,
        "n_holdout_obs": n_ho,
        "n_unique_train_stations": len(train_sids),
        "n_unique_holdout_stations": len(hold_sids),
        "n_total_stations_reported": len(train_sids) + len(hold_sids),
        "max_obs_utc_strictly_le_t0": True,
        "station_id_overlap": 0,
        "wall_s": round(time.time() - t0_wall, 2),
    }

def screened_window(res: Dict[str, Any], on: bool) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """``res`` with its weak echo far from precipitation turned into no-echo reports (``--echo-screen``), and the screen's
    receipt; unchanged and None when ``on`` is False."""
    if not on:
        return res, None
    from .echo_screen import screen_weak_echo
    z = res["z"]
    dbz, clear, receipt = screen_weak_echo(z["latitude"], z["longitude"], z["height"], z["reflectivity"], z["isClearAir"])
    out = dict(res)
    out["z"] = dict(z, reflectivity=dbz.astype(np.asarray(z["reflectivity"]).dtype),
                    isClearAir=clear.astype(np.asarray(z["isClearAir"]).dtype))
    return out, receipt


def scan_start(key: str) -> float:
    """When the scan of a live part began: <site>/<volume>/YYYYMMDD-HHMMSS-NNN-T."""
    return dt.datetime.strptime(key.rsplit("/", 1)[-1][:15], "%Y%m%d-%H%M%S").replace(tzinfo=dt.timezone.utc).timestamp()


def collect_live_cycle_obs(
    t0_dt: dt.datetime,
    bounds_wesn: Tuple[float, float, float, float],
    out_dir: Path,
    window_min: int = 15,
    cadence_min: int = 15,
    chunk_duration_sec: float = 20.0,
    max_radars: int = 0,
    dx_km: float = 3.0,
    dz_m: float = 500.0,
    workers_http: int = 24,
    echo_screen: bool = False,
    dense_no_echo: bool = False,
    use_hrrr_bg: bool = True,
    wind_files: Sequence[Path] = (),
    radar_winds: str = "volume",
) -> Dict[str, Any]:
    """Every radar's scans, from the one running when the first window began to the one still running, are put together from their
    parts and read as whole volumes: no echo above the highest report is only true once a whole scan has passed. The newest
    16 parts are 19 to 30 % of one. The windows are those asked for, as for a past time: a gather that starts minutes after
    ``t0_dt`` brings no report of those minutes, and no "saw nothing" stamped with them, which no analysis would read.

    Stream real-time WSR-88D Level-II chunks from s3://unidata-nexrad-level2-chunks/ + live surface obs,
    and build a ready-to-assimilate cycle obs directory with exact latency receipts."""
    t_wall0 = time.time()
    west, east, south, north = bounds_wesn
    covering = find_covering_radars_for_box(west, east, south, north, max_range_km=230.0)
    if not covering:
        raise FileNotFoundError(f"NO COVERING WSR-88D RADARS for bounds {bounds_wesn}")
    sites = [c[0] for c in (covering[:max_radars] if max_radars > 0 else covering)]
    out_dir.mkdir(parents=True, exist_ok=True)
    sess = make_session(pool_size=max(32, workers_http + 8))

    # 1. Discover active live volumes across all covering sites
    t_disc0 = time.time()
    active_vols: Dict[str, int] = {}
    seen_keys: Dict[str, set] = {}
    initial_chunks: List[Tuple[str, str, str, int]] = []
    not_listed: List[Dict[str, str]] = []

    t_end = t0_dt.timestamp()
    t_beg = t_end - 60.0 * window_min
    last_start = t_end + 180.0           # the builder reads no beam later than this

    def scans_since(site: str) -> Tuple[str, int, List[Tuple[str, str, int]], List[Tuple[str, str, int]]]:
        _, vol, chunks = discover_active_volume(sess, site)
        before: List[Tuple[str, str, int]] = []
        v, first = vol, chunks
        for _ in range(min(60, 4 + math.ceil((time.time() - t_beg) / 180.0))):   # a scan takes four minutes or more
            if not first or scan_start(first[0][1]) <= t_beg:
                break
            v = (v - 2) % 999 + 1
            first = list_volume(sess, site, v)
            before += [c for c in first if scan_start(c[1]) > t_beg - 900.0]     # the numbers come round again after days
        return site, vol, chunks, before

    with cf.ThreadPoolExecutor(max_workers=min(workers_http, len(sites))) as ex:
        futs = {ex.submit(scans_since, s): s for s in sites}
        for fut in cf.as_completed(futs):
            s = futs[fut]
            try:
                site, vol, chunks, before = fut.result()
                active_vols[site] = vol
                seen_keys[site] = {k for _, k, _ in chunks}
                in_time = [(site, lm, k, sz) for lm, k, sz in before + chunks if scan_start(k) <= last_start]
                initial_chunks += in_time
                if not in_time:
                    not_listed.append({"file": f"all live scans of {s}", "reason": "the live store holds none begun before the analysis time"})
            except Exception as exc:
                not_listed.append({"file": f"all live scans of {s}", "reason": f"the live store did not list them ({type(exc).__name__})"})
    disc_s = round(time.time() - t_disc0, 3)
    if not active_vols:
        raise FileNotFoundError(
            f"LIVE UPSTREAM UNREACHABLE: could not discover active volumes in s3://{CHUNKS_BUCKET}/ for {sites}"
        )

    w15_b = t0_dt - dt.timedelta(minutes=15)

    def nothing_inside(what: str) -> FileNotFoundError:
        return FileNotFoundError(f"no radar report lies between {w15_b:%Y-%m-%d %H:%M} and {t0_dt:%H:%M} UTC: {what}. The live store "
                                 f"holds the latest scans only; for an earlier time leave out --live-chunks")

    if not initial_chunks:
        raise nothing_inside(f"every scan of {', '.join(sorted(active_vols))} in the live store began later")

    # 2. Fetch & decode active volume chunks + live arriving chunks over chunk_duration_sec
    scans: Dict[Tuple[str, float], Dict[int, bytes]] = {}                      # (radar, start of the scan) -> part number -> bytes

    def fetch_part(item: Tuple[str, str, str, int]) -> int:
        site, _lm, key, _sz = item
        r = sess.get(f"{CHUNKS_S3_BASE}/{key}", timeout=15.0)
        r.raise_for_status()
        scans.setdefault((site, scan_start(key)), {})[int(key.rsplit("/", 1)[-1].split("-")[2])] = r.content
        return len(r.content)

    def fetch_decode_chunk(item: Tuple[str, str, str, int], arrival_mode: str) -> Optional[Dict[str, Any]]:
        site, lm, key, sz = item
        t_fs = time.time()
        r = sess.get(f"{CHUNKS_S3_BASE}/{key}", timeout=15.0)
        r.raise_for_status()
        raw = r.content
        scans.setdefault((site, scan_start(key)), {})[int(key.rsplit("/", 1)[-1].split("-")[2])] = raw
        t_fd = time.time()
        dec = decode_nexrad_bytes(raw, moments=("REF", "VEL", "SW", "RHO"), fallback_icao=site, decompress_workers=1)
        t_dd = time.time()
        if dec.n_radials_total == 0 or dec.max_timestamp_utc <= 0:
            return None
        lm_ts = dt.datetime.fromisoformat(lm.replace("Z", "+00:00")).timestamp()
        return {
            "site": site,
            "key": key,
            "size_bytes": len(raw),
            "arrival_mode": arrival_mode,
            "dec": dec,
            "s3_publish_lag_s": round(lm_ts - dec.max_timestamp_utc, 3),
            "fetch_s": round(t_fd - t_fs, 4),
            "decode_s": round(t_dd - t_fd, 4),
            "total_sweep_to_ready_s": round(t_dd - dec.max_timestamp_utc, 3),
        }

    snapshot_bytes = 0
    with cf.ThreadPoolExecutor(max_workers=workers_http) as ex:
        futs = {ex.submit(fetch_part, it): it for it in initial_chunks}
        for fut in cf.as_completed(futs):
            try:
                snapshot_bytes += fut.result()
            except Exception as exc:
                not_listed.append({"file": futs[fut][2], "reason": f"this part of a live scan could not be downloaded ({type(exc).__name__})"})

    t_live_start = time.time()
    t_live_end = t_live_start + max(0.0, chunk_duration_sec)
    live_recs: List[Dict[str, Any]] = []
    while time.time() < t_live_end:
        t_p0 = time.time()
        new_items: List[Tuple[str, str, str, int]] = []
        with cf.ThreadPoolExecutor(max_workers=min(workers_http, len(active_vols))) as ex:
            futs = {ex.submit(poll_site_volume, sess, s, v): s for s, v in active_vols.items()}
            for fut in cf.as_completed(futs):
                try:
                    site, nvol, chunks = fut.result()
                    active_vols[site] = nvol
                    sk = seen_keys[site]
                    for lm, k, sz in chunks:
                        if k not in sk:
                            sk.add(k)
                            if not k.endswith("-S"):
                                lm_ts = dt.datetime.fromisoformat(lm.replace("Z", "+00:00")).timestamp()
                                if lm_ts >= t_live_start - 5.0:
                                    new_items.append((site, lm, k, sz))
                except Exception:
                    pass
        if new_items:
            with cf.ThreadPoolExecutor(max_workers=min(workers_http, len(new_items))) as ex:
                for fut in cf.as_completed([ex.submit(fetch_decode_chunk, it, "live_arriving_chunk") for it in new_items]):
                    try:
                        rec = fut.result()
                        if rec is not None:
                            live_recs.append(rec)
                    except Exception:
                        pass
        rem = 2.0 - (time.time() - t_p0)
        if rem > 0.1 and time.time() + rem < t_live_end:
            time.sleep(rem)

    # 3. Put the scans together, superob them and cut the requested cycle window(s)
    jobs = []
    for (site, start), parts in sorted((k, v) for k, v in scans.items() if k[1] <= last_start):
        path = out_dir / "raw" / "live" / f"{site}{dt.datetime.fromtimestamp(start, dt.timezone.utc):%Y%m%d_%H%M%S}_live{len(parts):03d}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"".join(parts[n] for n in sorted(parts)))
        jobs.append((site, str(path), south, north, west, east, dx_km, dz_m, t_beg, t_end) + ((DENSE_NO_ECHO_KM,) if dense_no_echo else ()))
    if not jobs:
        raise FileNotFoundError(f"LIVE INGEST RETURNED ZERO VALID RADAR CHUNKS from s3://{CHUNKS_BUCKET}/")
    wind_bg_npz = wind_for_dealiasing(sess, out_dir / "raw", t0_dt - dt.timedelta(minutes=window_min), t0_dt, bounds_wesn, use_hrrr_bg, wind_files)
    with cf.ProcessPoolExecutor(max_workers=workers_that_fit(min(len(jobs), max(1, (os.cpu_count() or 2) - 1)), radar_winds), initializer=_init_worker,
                                initargs=(str(wind_bg_npz) if wind_bg_npz else "", radar_winds)) as ex:
        results = list(ex.map(_process_one_volume_worker, jobs))
    vol_results = [r for r in results if "not_read" not in r]
    not_read = [{"file": Path(j[1]).name, "reason": r["not_read"]} for j, r in zip(jobs, results) if "not_read" in r]
    not_read += sorted(not_listed, key=lambda r: r["file"])
    for row in not_read:
        print(f"woof rda build-obs: radar file {row['file']} left out: {row['reason']}", file=sys.stderr, flush=True)
    if not vol_results:
        raise FileNotFoundError(f"none of the {len(jobs)} live radar scans could be read"
                                + (f"; the first: {not_read[0]['file']}, {not_read[0]['reason']}" if not_read else ""))
    grid = GridSpec3D(south=south, north=north, west=west, east=east, dx_km=dx_km, dz_m=dz_m, z_min_m=500.0, z_max_m=15000.0, dt_sec=120)
    win_summaries: Dict[str, Any] = {}
    n_wins = max(1, window_min // cadence_min)
    win_defs: List[Tuple[str, float, float]] = []
    for wi in range(n_wins):
        wb = t0_dt - dt.timedelta(minutes=window_min) + dt.timedelta(minutes=wi * cadence_min)
        we = wb + dt.timedelta(minutes=cadence_min)
        win_defs.append((f"w{cadence_min}_{wb:%H%M}_{we:%H%M}Z", wb.timestamp(), we.timestamp()))
    w15_name = f"w15_{w15_b:%H%M}_{t0_dt:%H%M}Z"
    if not any(w[0] == w15_name for w in win_defs):
        win_defs.append((w15_name, w15_b.timestamp(), t0_dt.timestamp()))

    for wname, ws, we in win_defs:
        res = assemble_window_from_volume_results(vol_results, grid=grid, t_s=ws, t_e=we, **({"dense_no_echo": True} if dense_no_echo else {}))
        res, screen = screened_window(res, echo_screen)
        obs_info = write_radar_obs_bundle(res, out_dir / wname)
        win_summaries[wname] = {"counts": obs_info["counts"], "n_radars_active": res["multi_doppler"]["n_radars_active"]}
        if screen is not None:
            win_summaries[wname]["echo_screen"] = screen
    if not any(win_summaries[w15_name]["counts"].get(k) for k in ("radar_z", "radar_vr")):
        raise nothing_inside(f"the {len(vol_results)} live scans read hold none")
    for wname, info in win_summaries.items():
        if not any(info["counts"].get(k) for k in ("radar_z", "radar_vr")):
            print(f"woof rda build-obs: no radar report in the window {wname}", file=sys.stderr, flush=True)

    # 4. Live surface ASOS observations
    sfc_info = fetch_and_build_surface_obs(sess, out_dir, t0_dt, window_min, south, north, west, east)

    tot_bytes = snapshot_bytes + sum(r["size_bytes"] for r in live_recs)
    live_lat = [r["total_sweep_to_ready_s"] for r in live_recs]
    pub_lat = [r["s3_publish_lag_s"] for r in live_recs]
    receipt = {
        "schema": "woof-rda-live-ingest/1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bucket": CHUNKS_BUCKET,
        "t0_utc": t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bounds_wesn": list(bounds_wesn),
        "sites_requested": sites,
        "sites_discovered": sorted(active_vols.keys()),
        "discovery_wall_s": disc_s,
        "chunk_poll_duration_s": chunk_duration_sec,
        "total_chunks_decoded": sum(len(parts) for parts in scans.values()),
        "scans": len(vol_results),
        "left_out": not_read,
        "wind_bg_npz": str(wind_bg_npz) if wind_bg_npz else None,
        "live_arriving_chunks": len(live_recs),
        "bandwidth_mb": round(tot_bytes / 1e6, 3),
        "live_arriving_latency_s": {
            "count": len(live_lat),
            "min": round(float(np.min(live_lat)), 3) if live_lat else None,
            "median": round(float(np.median(live_lat)), 3) if live_lat else None,
            "p95": round(float(np.percentile(live_lat, 95)), 3) if live_lat else None,
            "max": round(float(np.max(live_lat)), 3) if live_lat else None,
            "s3_publish_lag_median_s": round(float(np.median(pub_lat)), 3) if pub_lat else None,
        },
        "radar_windows": win_summaries,
        **_winds_found(radar_winds, vol_results),
        "surface_obs": sfc_info,
        "total_wall_s": round(time.time() - t_wall0, 2),
    }
    (out_dir / "live_ingest_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def build_archive_cycle_obs(
    t0_dt: dt.datetime,
    bounds_wesn: Tuple[float, float, float, float],
    out_dir: Path,
    window_min: int = 60,
    cadence_min: int = 30,
    max_radars: int = 0,
    dx_km: float = 3.0,
    dz_m: float = 500.0,
    use_hrrr_bg: bool = True,
    workers_http: int = 24,
    workers_cpu: int = 32,
    echo_screen: bool = False,
    dense_no_echo: bool = False,
    wind_files: Sequence[Path] = (),
    radar_winds: str = "model",
) -> Dict[str, Any]:
    """Fetch archived WSR-88D Level-II volumes + IEM surface obs for any CONUS box & UTC time T0."""
    t_wall0 = time.time()
    west, east, south, north = bounds_wesn
    covering = find_covering_radars_for_box(west, east, south, north, max_range_km=230.0)
    if not covering:
        raise FileNotFoundError(f"NO COVERING WSR-88D RADARS for bounds {bounds_wesn}")
    sites = [c[0] for c in (covering[:max_radars] if max_radars > 0 else covering)]

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sess = make_session(pool_size=max(32, workers_http + 8))

    t_beg_dt = t0_dt - dt.timedelta(minutes=window_min)
    t_lo = (t_beg_dt - dt.timedelta(minutes=10)).timestamp()
    t_hi = (t0_dt + dt.timedelta(minutes=5)).timestamp()

    wind_bg_npz = wind_for_dealiasing(sess, raw_dir, t_beg_dt, t0_dt, bounds_wesn, use_hrrr_bg, wind_files)

    # Handle UTC midnight crossings cleanly by listing all dates touched by [t_lo, t_hi]
    dates = sorted({
        dt.datetime.fromtimestamp(t_lo, dt.timezone.utc).date(),
        dt.datetime.fromtimestamp(t_hi, dt.timezone.utc).date(),
    })

    not_listed: List[Dict[str, str]] = []

    def list_site(site: str) -> Tuple[str, List[str]]:
        sel: List[str] = []
        for d in dates:
            ymd_slash = f"{d:%Y/%m/%d}"
            ymd_flat = f"{d:%Y%m%d}"
            try:
                keys = s3_list_all(sess, "unidata-nexrad-level2", f"{ymd_slash}/{site}/")
            except Exception as exc:
                not_listed.append({"file": f"all files of {site} on {d}", "reason": f"the archive did not list them ({type(exc).__name__})"})
                continue
            for k in keys:
                if k.endswith("_MDM"):
                    continue
                m = re.search(rf"{ymd_flat}_(\d{{2}})(\d{{2}})(\d{{2}})_V", k)
                if not m:
                    continue
                vt = dt.datetime(d.year, d.month, d.day, int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=dt.timezone.utc).timestamp()
                if t_lo <= vt <= t_hi:
                    sel.append(k)
        return site, sorted(sel)

    to_dl: List[Tuple[str, str, Path]] = []
    with cf.ThreadPoolExecutor(max_workers=min(workers_http, len(sites))) as ex:
        for site, sel in ex.map(list_site, sites):
            for k in sel:
                dest = raw_dir / "nexrad_l2" / site / Path(k).name
                to_dl.append((site, f"https://unidata-nexrad-level2.s3.amazonaws.com/{k}", dest))

    downloaded: List[Tuple[str, Path]] = []
    with cf.ThreadPoolExecutor(max_workers=workers_http) as ex:
        futs = {ex.submit(download_url, sess, url, dest, 60.0): (site, dest) for site, url, dest in to_dl}
        for fut in cf.as_completed(futs):
            site, dest = futs[fut]
            p = fut.result()
            if p is not None:
                downloaded.append((site, p))
    if not downloaded:
        raise FileNotFoundError(f"NO NEXRAD LEVEL-II VOLUMES FOUND for {sites} in [{t_beg_dt.isoformat()}, {t0_dt.isoformat()}]"
                                + "".join(f"; {r['file']}: {r['reason']}" for r in not_listed[:3]))

    n_cpu = workers_that_fit(min(workers_cpu, os.cpu_count() or 8, max(1, len(downloaded))), radar_winds)
    jobs = [
        (s, str(p), south, north, west, east, dx_km, dz_m, t_beg_dt.timestamp(), t0_dt.timestamp()) + ((DENSE_NO_ECHO_KM,) if dense_no_echo else ())
        for s, p in sorted(downloaded)
    ]
    with cf.ProcessPoolExecutor(max_workers=n_cpu, initializer=_init_worker, initargs=(str(wind_bg_npz) if wind_bg_npz else "", radar_winds)) as ex:
        results = dict(zip(jobs, ex.map(_process_one_volume_worker, jobs)))
        # a damaged file may be left from an earlier run in this folder: fetched once more before it is given up
        urls = {str(dest): url for _site, url, dest in to_dl}
        for job in [j for j in jobs if "not_read" in results[j]]:
            Path(job[1]).unlink(missing_ok=True)
            if download_url(sess, urls[job[1]], Path(job[1]), 60.0) is not None:
                results[job] = ex.submit(_process_one_volume_worker, job).result()
    vol_results = [results[j] for j in jobs if "not_read" not in results[j]]
    not_read = [{"file": Path(j[1]).name, "reason": results[j]["not_read"]} for j in jobs if "not_read" in results[j]]
    not_read += sorted(not_listed, key=lambda r: r["file"])
    not_read += [{"file": dest.name, "reason": "it could not be downloaded"} for _s, _u, dest in to_dl if dest not in {p for _t, p in downloaded}]
    for row in not_read:
        print(f"woof rda build-obs: radar file {row['file']} left out: {row['reason']}", file=sys.stderr, flush=True)
    if not vol_results:
        raise FileNotFoundError(f"none of the {len(to_dl)} radar files could be read; the first: {not_read[0]['file']}, {not_read[0]['reason']}")

    grid = GridSpec3D(south=south, north=north, west=west, east=east, dx_km=dx_km, dz_m=dz_m, z_min_m=500.0, z_max_m=15000.0, dt_sec=120)
    win_defs: List[Tuple[str, float, float]] = []
    n_wins = max(1, window_min // cadence_min)
    for wi in range(n_wins):
        wb = t_beg_dt + dt.timedelta(minutes=wi * cadence_min)
        we = wb + dt.timedelta(minutes=cadence_min)
        win_defs.append((f"w{cadence_min}_{wb:%H%M}_{we:%H%M}Z", wb.timestamp(), we.timestamp()))
    w15_b = t0_dt - dt.timedelta(minutes=15)
    w15_name = f"w15_{w15_b:%H%M}_{t0_dt:%H%M}Z"
    if not any(w[0] == w15_name for w in win_defs):
        win_defs.append((w15_name, w15_b.timestamp(), t0_dt.timestamp()))

    win_summaries: Dict[str, Any] = {}
    for wname, ws, we in win_defs:
        res = assemble_window_from_volume_results(vol_results, grid=grid, t_s=ws, t_e=we, **({"dense_no_echo": True} if dense_no_echo else {}))
        res, screen = screened_window(res, echo_screen)
        obs_info = write_radar_obs_bundle(res, out_dir / wname)
        win_summaries[wname] = {
            "counts": obs_info["counts"],
            "n_radars_active": res["multi_doppler"]["n_radars_active"],
            "radars": res["multi_doppler"]["radars"],
        }
        if screen is not None:
            win_summaries[wname]["echo_screen"] = screen

    sfc_info = fetch_and_build_surface_obs(sess, out_dir, t0_dt, window_min, south, north, west, east)

    receipt = {
        "schema": "woof-rda-obs-build/1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "t0_utc": t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window_min": window_min,
        "cadence_min": cadence_min,
        "bounds_wesn": list(bounds_wesn),
        "sites": sites,
        "n_volumes_downloaded": len(downloaded),
        "n_volumes_processed": len(vol_results),
        "volumes_left_out": not_read,
        "wind_bg_npz": str(wind_bg_npz) if wind_bg_npz else None,
        "radar_windows": win_summaries,
        **_winds_found(radar_winds, vol_results),
        "surface_obs": sfc_info,
        "total_wall_s": round(time.time() - t_wall0, 2),
    }
    (out_dir / "obs_build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    from woof_rda.errors import RefusedInputError

    class _ObsArgParser(argparse.ArgumentParser):
        def error(self, message: str) -> None:
            raise RefusedInputError(f"INVALID ARGUMENT: {message}")

    ap = _ObsArgParser(description="General CONUS Cycle Observation Builder & Live NEXRAD Chunk Ingestor")
    ap.add_argument("--t0", type=str, required=True, help="Analysis valid time, ISO (e.g. 2026-12-06T19:15:00Z; without a zone it is UTC), or 'now'")
    ap.add_argument("--bounds", type=str, required=True, help="Domain bounds W,E,S,N (degrees)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output observation directory")
    ap.add_argument("--window-min", type=int, default=60, help="Total assimilation lookback minutes (e.g. 60 cold, 15 warm)")
    ap.add_argument("--cadence-min", type=int, default=30, help="Radar sub-window cadence minutes (30 or 15)")
    ap.add_argument("--live-chunks", action="store_true", help="Read the scans the radars are still sending (s3://unidata-nexrad-level2-chunks/): whole scans, from the one running when the window begins on. "
                         "The winds are unfolded with the wind found in each scan (--radar-winds volume), HRRR's wind or that of --wind-files being one more guess")
    ap.add_argument("--chunk-duration-sec", type=float, default=20.0, help="Live chunk polling duration seconds")
    ap.add_argument("--max-radars", type=int, default=0, help="Maximum closest covering WSR-88D sites (0 = all covering sites)")
    ap.add_argument("--dx-km", type=float, default=3.0)
    ap.add_argument("--dz-m", type=float, default=500.0)
    ap.add_argument("--no-hrrr-bg", action="store_true", help="Do without HRRR's wind: the radar winds are unfolded with a profile made from the radars themselves, "
                         "and winds of migrating birds stay in, because nothing tells them from the wind")
    ap.add_argument("--wind-files", type=Path, nargs="+", default=[], metavar="FILE",
                    help="Unfold the radial velocities against the wind of these files in place of HRRR's: a hex start, analysis or "
                         "history file of the run, or the WPS file (FILE:YYYY-MM-DD_HH) its start is made from. Two files on either "
                         "side of the window are averaged by time")
    ap.add_argument("--workers-http", type=int, default=24)
    ap.add_argument("--workers-cpu", type=int, default=32)
    ap.add_argument("--echo-screen", action="store_true",
                    help="Experimental, off by default: turn radar echo with no precipitation within 8 km (insects, "
                         "sea-breeze fine lines, residual clutter) into no-echo reports")
    ap.add_argument("--radar-winds", choices=("model", "volume"), default=None,
                    help="How the radar winds are unfolded. 'model': with HRRR's wind or that of --wind-files (the default). 'volume' (experimental; "
                         "the default of --live-chunks): with the wind found in the scan itself, a model wind being one more guess; it keeps weak "
                         "echo by day and the cores of tornadoes and takes birds out by dual polarisation; about 5 s more a scan on one processor")
    ap.add_argument("--dense-no-echo", action="store_true",
                    help="Experimental, off by default: a \"radar saw nothing\" report every 3 km (not 6), for each five minutes of "
                         "the window (not its end only), taken away only by echo of 5 dBZ or more in the next box (not by any "
                         "echo). About 20 times as many of these reports; no forecast has been tested with them yet")
    args = ap.parse_args()

    if args.t0.strip().lower() == "now":
        now_utc = dt.datetime.now(dt.timezone.utc).replace(second=0, microsecond=0)
        t0_dt = now_utc - dt.timedelta(minutes=now_utc.minute % 15)
    else:
        t0_dt = dt.datetime.fromisoformat(args.t0.replace("Z", "+00:00"))
        # A time without a zone is UTC, as `woof rda run` reads it; read by the machine's own clock 17:15 was 00:15 UTC of
        # the next day on a Pacific machine, and the run found no reports.
        t0_dt = t0_dt.replace(tzinfo=dt.timezone.utc) if t0_dt.tzinfo is None else t0_dt.astimezone(dt.timezone.utc)

    w, e, s, n = [float(x) for x in args.bounds.split(",")]
    if args.live_chunks:
        rec = collect_live_cycle_obs(
            t0_dt=t0_dt, bounds_wesn=(w, e, s, n), out_dir=args.out_dir,
            window_min=args.window_min, cadence_min=args.cadence_min,
            chunk_duration_sec=args.chunk_duration_sec, max_radars=args.max_radars,
            dx_km=args.dx_km, dz_m=args.dz_m, workers_http=args.workers_http,
            echo_screen=args.echo_screen, dense_no_echo=args.dense_no_echo, use_hrrr_bg=not args.no_hrrr_bg, wind_files=args.wind_files,
            radar_winds=args.radar_winds or "volume",
        )
    else:
        rec = build_archive_cycle_obs(
            t0_dt=t0_dt, bounds_wesn=(w, e, s, n), out_dir=args.out_dir,
            window_min=args.window_min, cadence_min=args.cadence_min,
            max_radars=args.max_radars, dx_km=args.dx_km, dz_m=args.dz_m,
            use_hrrr_bg=not args.no_hrrr_bg,
            workers_http=args.workers_http, workers_cpu=args.workers_cpu,
            echo_screen=args.echo_screen, dense_no_echo=args.dense_no_echo, wind_files=args.wind_files,
            radar_winds=args.radar_winds or "model",
        )
    print(json.dumps(rec, indent=2), flush=True)
    return 0



def assert_zero_mrms_obs_paths(paths: Sequence[str | Path]) -> List[str]:
    """Strict guard ensuring zero MRMS files were opened or staged during observation build."""
    mrms_hits = [str(p) for p in paths if "mrms" in str(p).lower()]
    if mrms_hits:
        raise ValueError(f"STRICT ZERO-MRMS GUARD VIOLATION in obs builder: {mrms_hits}")
    return []


def discover_aux_obs_bundle(aux_obs_root: Optional[Path]) -> Dict[str, Any]:
    """Discover optional staged GOES ABI, GOES GLM, and radar VAD files without touching MRMS."""
    out: Dict[str, Any] = {
        "mrms_files_opened": [],
        "vad_files": [],
        "goes_abi_files": [],
        "goes_glm_files": [],
        "dense_surface_files": [],
    }
    if aux_obs_root is None or not aux_obs_root.is_dir():
        return out
    all_seen: List[Path] = []
    for key, pat in (
        ("vad_files", "vad_winds*.npz"),
        ("goes_abi_files", "goes*_abi_*.npz"),
        ("goes_glm_files", "goes*_glm_*.npz"),
        ("dense_surface_files", "surface_dense_*.npz"),
    ):
        hits = [p for p in sorted(aux_obs_root.glob(pat)) if "verif" not in p.name.lower()]
        all_seen.extend(hits)
        out[key] = [str(p) for p in hits]
    assert_zero_mrms_obs_paths(all_seen)
    return out


if __name__ == "__main__":
    sys.exit(main())
