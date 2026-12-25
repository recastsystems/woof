"""Aircraft ascent and descent profiles from the University of Oklahoma SHARP archive, opt-in (WOOF-RDA 1.2.8).

``https://sharp.weather.ou.edu/soundings/acars/YYYY/MM/DD/HH/CODE_HHMM.txt`` holds text soundings (pressure, height,
temperature, dew point, wind direction, wind speed in knots) of aircraft climbing out of or descending into some 40
North American airports an hour, since 2019. The site states no terms of use, and the reports are airline data,
which NCEP restricts for 48 hours after observation. So this source is opt-in, for research and verification, and
for cases older than 48 hours only: the fetch refuses when any of the reports it would ask for is newer. Nothing reads it
unless asked.

The profiles are written as the regional 4dvar engine's aircraft file (``acars_sharp_*.npz`` in the aux folder:
lat, lon, pressure_pa, z_m, u, v, T_k, Td_k, epoch, station, in_da_window), each level at its airport and at the
file's one minute (the files carry no position and no time a level). Only levels from the ground to 700 hPa are written:
higher up the aircraft is far from the airport. ``z_m`` is the aircraft's pressure height, not a height above sea level; a
level's place is its ``pressure_pa``. The analysis reads the file whenever it is there (a recipe's ``aircraft_profiles: false`` leaves it out). Airport positions come
from OurAirports (``airports.csv``, Public Domain), kept beside this module.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

BASE_URL = "https://sharp.weather.ou.edu/soundings/acars"
AIRPORTS_FILE = Path(__file__).with_name("na_airports_ourairports.json")
TERMS = ("OU SHARP aircraft soundings (https://sharp.weather.ou.edu/soundings/acars/): no terms stated by the site; "
         "airline data, restricted by NCEP for 48 hours after observation. Research and verification use, cases "
         "older than 48 hours; not for products or public scores until the source states terms.")
MIN_AGE_HOURS = 48.0
#: The highest level written (hPa). 105 climbs and descents of 20 Aug, against the true places of the same flights: the
#: aircraft is 6 km from the airport at 1100-850 hPa, 17 km at 850-700, 43 km at 700-500, 116 km at 500-300 and 239 km at
#: 300-150, where its wind differs by 0.4, 0.7, 1.0, 2.7 and 6.5 m/s a component from the airport's. The analysis trusts
#: these winds to 2.0 m/s.
TOP_HPA = 700.0
KNOT = 0.514444
MISSING = -9998.0
_HEADER = re.compile(r"^\s*([A-Z0-9]{3,4})\s+(\d{6})/(\d{4})\s*$")
_NAME = re.compile(r'href="([A-Z0-9]{3,4})_(\d{4})\.txt"')


def parse_sharp(text: str) -> Dict[str, Any]:
    """One SHARP text sounding: its airport code, time, and levels (missing values as NaN)."""
    lines = text.splitlines()
    code = when = None
    rows: List[List[float]] = []
    in_raw = False
    for ln in lines:
        s = ln.strip()
        if code is None:
            m = _HEADER.match(ln)
            if m:
                code = m.group(1)
                when = datetime.strptime(m.group(2) + m.group(3), "%y%m%d%H%M").replace(tzinfo=timezone.utc)
                continue
        if s.startswith("%RAW%"):
            in_raw = True
            continue
        if s.startswith("%END%"):
            break
        if in_raw and s:
            vals = [float(x) for x in s.split(",")]
            if len(vals) >= 6:
                rows.append([math.nan if v <= MISSING else v for v in vals[:6]])
    if code is None or when is None:
        raise ValueError("not a SHARP sounding: no 'CODE YYMMDD/HHMM' title line")
    a = np.array(rows, dtype=np.float64).reshape(-1, 6)
    return {"code": code, "time": when, "p_hpa": a[:, 0], "z_m": a[:, 1], "t_c": a[:, 2], "td_c": a[:, 3],
            "wdir": a[:, 4], "wspd_kt": a[:, 5]}


def load_airports(path: Path = AIRPORTS_FILE) -> Dict[str, List[float]]:
    return json.loads(Path(path).read_text())["airports"]


def build_airport_table(airports_csv: Path, out: Path = AIRPORTS_FILE) -> int:
    """The airport table from OurAirports' airports.csv (Public Domain): North American large and medium airports
    (by IATA, ICAO, GPS and local code) and small airports with an IATA code; [lat, lon, elevation m]."""
    table: Dict[str, List[float]] = {}
    with open(airports_csv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["continent"] != "NA" or r["type"] not in ("large_airport", "medium_airport", "small_airport"):
                continue
            if r["type"] == "small_airport" and not r["iata_code"]:
                continue
            try:
                row = [round(float(r["latitude_deg"]), 5), round(float(r["longitude_deg"]), 5),
                       round(float(r["elevation_ft"] or "nan") * 0.3048, 1)]
            except ValueError:
                continue
            keys = (r["iata_code"], r["icao_code"]) + ((r["gps_code"], r["ident"]) if r["type"] != "small_airport" else ())
            for key in keys:
                key = (key or "").strip().upper()
                if key and (key not in table or r["type"] == "large_airport"):
                    table[key] = row
    out.write_text(json.dumps({
        "source": "OurAirports airports.csv (https://ourairports.com/data/), released to the Public Domain",
        "airports": dict(sorted(table.items())),
    }, separators=(",", ":")) + "\n")
    return len(table)


def _get(url: str, timeout: float = 30.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "woof-rda-sharp/1"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", "replace")
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2.0 * (attempt + 1))
    return ""


def profiles_to_arrays(profiles: Iterable[Dict[str, Any]], airports: Dict[str, List[float]], da_start: datetime,
                       da_end: datetime) -> tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """The regional engine's aircraft arrays from parsed soundings, up to TOP_HPA; unknown airports are skipped and
    counted."""
    cols: Dict[str, List[Any]] = {k: [] for k in ("lat", "lon", "pressure_pa", "z_m", "u", "v", "T_k", "Td_k", "epoch",
                                                  "station", "in_da_window")}
    stats: Dict[str, Any] = {"profiles": 0, "levels": 0, "levels_above_700_hpa_left_out": 0, "unknown_airports": {}}
    for pr in profiles:
        pos = airports.get(pr["code"]) or airports.get("K" + pr["code"])
        if pos is None:
            stats["unknown_airports"][pr["code"]] = stats["unknown_airports"].get(pr["code"], 0) + 1
            continue
        ok = np.isfinite(pr["p_hpa"]) & (pr["p_hpa"] >= TOP_HPA)
        stats["levels_above_700_hpa_left_out"] += int(((pr["p_hpa"] > 0.0) & (pr["p_hpa"] < TOP_HPA)).sum())
        n = int(ok.sum())
        if n == 0:
            continue
        stats["profiles"] += 1
        stats["levels"] += n
        wd, ws = pr["wdir"][ok], pr["wspd_kt"][ok] * KNOT
        good_w = np.isfinite(wd) & np.isfinite(ws) & ~((wd == 0.0) & (ws > 0.0))   # WMO 0 11 001: 0 is calm
        rad = np.radians(wd)
        ep = pr["time"].timestamp()
        cols["lat"].append(np.full(n, pos[0])); cols["lon"].append(np.full(n, pos[1]))
        cols["pressure_pa"].append(pr["p_hpa"][ok] * 100.0); cols["z_m"].append(pr["z_m"][ok])
        cols["u"].append(np.where(good_w, -ws * np.sin(rad), np.nan))
        cols["v"].append(np.where(good_w, -ws * np.cos(rad), np.nan))
        cols["T_k"].append(pr["t_c"][ok] + 273.15); cols["Td_k"].append(pr["td_c"][ok] + 273.15)
        cols["epoch"].append(np.full(n, ep))
        cols["station"].append(np.full(n, f"{pr['code']}_{pr['time']:%H%M}"))
        cols["in_da_window"].append(np.full(n, 1 if da_start <= pr["time"] <= da_end else 0))
    dtypes = {"station": "<U16", "in_da_window": np.int8, "epoch": np.float64}
    out = {k: (np.concatenate(v) if v else np.zeros(0)).astype(dtypes.get(k, np.float32)) for k, v in cols.items()}
    return out, stats


def fetch_window(t0: datetime, window_min: float, out_dir: Path, *, pad_min: float = 60.0, base_url: str = BASE_URL,
                 now: Optional[datetime] = None) -> Path:
    """Fetch the soundings within pad_min of the analysis window [t0 - window_min, t0] and write the aircraft file.
    Refuses when the newest report it would ask for is less than 48 hours old (the airlines' restriction)."""
    from woof_rda.errors import RefusedInputError

    now = now or datetime.now(timezone.utc)
    newest = t0 + timedelta(minutes=pad_min)
    if (now - newest).total_seconds() < MIN_AGE_HOURS * 3600.0:
        raise RefusedInputError(f"SHARP aircraft soundings are for cases older than {MIN_AGE_HOURS:.0f} hours (airline "
                                f"data, restricted for 48 hours after observation): the newest report asked for, "
                                f"{pad_min:.0f} minutes after {t0:%Y-%m-%dT%H:%MZ}, is "
                                f"{(now - newest).total_seconds() / 3600.0:.1f} hours old")
    da_start = t0 - timedelta(minutes=window_min)
    lo, hi = da_start - timedelta(minutes=pad_min), newest
    profiles, files = [], []
    hour = lo.replace(minute=0, second=0, microsecond=0)
    while hour <= hi:
        d_url = f"{base_url}/{hour:%Y/%m/%d/%H}/"
        try:
            listing = _get(d_url)
        except Exception:
            listing = ""
        for code, hhmm in _NAME.findall(listing):
            stamp = hour.replace(hour=int(hhmm[:2]), minute=int(hhmm[2:]))
            if lo - timedelta(minutes=10) <= stamp <= hi + timedelta(minutes=10):
                url = f"{d_url}{code}_{hhmm}.txt"
                try:
                    pr = parse_sharp(_get(url))
                except Exception:
                    continue
                if lo <= pr["time"] <= hi:
                    profiles.append(pr)
                    files.append(url)
        hour += timedelta(hours=1)
    arrays, stats = profiles_to_arrays(profiles, load_airports(), da_start, t0)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"acars_sharp_{da_start:%Y%m%d%H%M}_{t0:%H%M}Z.npz"
    np.savez_compressed(path, **arrays)
    (out_dir / f"{path.stem}.json").write_text(json.dumps({
        "source": base_url, "terms": TERMS, "files": files, "analysis_window": [da_start.isoformat(), t0.isoformat()],
        "fetched_window": [lo.isoformat(), hi.isoformat()], **stats,
        "levels_in_analysis_window": int(arrays["in_da_window"].sum()) if arrays["in_da_window"].size else 0,
    }, indent=2) + "\n")
    return path


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Aircraft ascent/descent soundings from the OU SHARP archive (opt-in; "
                                             "research and verification, cases older than 48 hours)")
    ap.add_argument("--t0", default=None, help="analysis time, e.g. 2026-12-10T04:30:00Z")
    ap.add_argument("--window-min", type=float, default=15.0, help="analysis window before t0 (minutes)")
    ap.add_argument("--pad-min", type=float, default=60.0, help="also fetch this many minutes either side")
    ap.add_argument("--out-dir", type=Path, default=None, help="the aux folder the 4dvar engine reads")
    ap.add_argument("--build-airports", type=Path, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.build_airports is not None:
        print(f"{build_airport_table(args.build_airports)} airport codes -> {AIRPORTS_FILE}")
        return 0
    if args.t0 is None or args.out_dir is None:
        ap.error("--t0 and --out-dir are required")
    t0 = datetime.fromisoformat(args.t0.replace("Z", "+00:00"))
    path = fetch_window(t0, args.window_min, args.out_dir, pad_min=args.pad_min)
    meta = json.loads(path.with_suffix(".json").read_text())
    print(f"{path}: {meta['profiles']} profiles, {meta['levels']} levels up to {TOP_HPA:.0f} hPa, "
          f"{meta['levels_in_analysis_window']} in the analysis window; unknown airports {meta['unknown_airports'] or 'none'}")
    print(TERMS, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
