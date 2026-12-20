# SPDX-License-Identifier: Apache-2.0
"""What the hillclimb scorer compares against, built once per case from open data, every input hashed.

Per case, one truth pack (``ROOT/truth/<case>/truth.npz``) holds, on the scorer's grids:

* ``anl_<lead>_<var>``: the GFS analysis at each valid time (NOAA's GFS 0.5 degree files on AWS, the messages read
  through the ``.idx`` byte ranges and decoded by the Rust GRIB bridges);
* ``era5_<lead>_<var>``: ERA5 (Google's keyless ARCO copy, hourly 0.25 degree day files), z500, t850 and mslp;
* ``clim_<lead>_<var>``: the WeatherBench 2 ERA5 1990-2019 climatology at the valid hour and day of year (for ACC);
* ``obs_<lead>_<family>_<field>``: the withheld 25 % of GDAS prepBUFR stations (NCAR GDEX ds337.0) within an hour of
  the valid time, decoded by WOOF-RDA's global ingest;
* ``gpcp_<day>``: GPCP 1DD v1.3 daily rain for each whole UTC day of the forecast (NOAA CDR on AWS);
* ``mask_t850``, ``mask_mslp``: the scorer's fixed masks from the case's own start analysis.

NOAA's own GFS forecasts of each case (the reference row) are reduced the same way into
``ROOT/refs/gfs/<case>/reduced.npz``. Every fetched input is a row of the input ledger (URL, byte ranges, bytes,
sha256); a frozen manifest pins them and a changed source is refused by name.
"""

from __future__ import annotations

import concurrent.futures as _cf
import datetime as _dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from typing import Any

import numpy as np

from . import bench_fields as bf
from .bench_common import (BenchError, Ledger, dir_lock, http_get, http_text, load_scorer, sha256_file,
                           valid_time, write_json, cycle_datetime)
from ..netcdf_lock import NETCDF

GFS_BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
ERA5_BASE = "https://storage.googleapis.com/gcp-public-data-arco-era5/raw"
WB2_CLIM = ("https://storage.googleapis.com/weatherbench2/datasets/era5-hourly-climatology/"
            "1990-2019_6h_240x121_equiangular_with_poles_conservative.zarr")
GDEX_PREPBUFR = "https://data.gdex.ucar.edu/d337000/tarfiles/{yyyy}/prepbufr.{yyyymmdd}.nr.tar.gz"
GPCP_BUCKET = "https://noaa-cdr-precip-gpcp-daily-pds.s3.amazonaws.com"
GDEX_UPAOBS = "https://data.gdex.ucar.edu/d351000/tarfiles/{yyyy}/gdasupaobs.{yyyymmdd}.tar.gz"
#: The truth pack format: 2 adds the aircraft dumps of NCAR ds351.0 (ACARS, AMDAR, AIREP; CC BY 4.0,
#: doi:10.5065/39C5-Z211) beside the non-restricted prepBUFR, which carries AIRCFT only, and the gross-check marks.
TRUTH_VERSION = 2

ANL_MESSAGES = (("HGT", "500 mb"), ("TMP", "850 mb"), ("TMP", "500 mb"), ("UGRD", "850 mb"), ("VGRD", "850 mb"),
                ("UGRD", "250 mb"), ("VGRD", "250 mb"), ("PRMSL", "mean sea level"), ("PRES", "surface"),
                ("HGT", "surface"), ("TMP", "2 m above ground"), ("UGRD", "10 m above ground"),
                ("VGRD", "10 m above ground"))
ERA5_VARS = {"z500": ("date-variable-pressure_level", "geopotential", "500.nc", "z"),
             "t850": ("date-variable-pressure_level", "temperature", "850.nc", "t"),
             "mslp": ("date-variable-single_level", "mean_sea_level_pressure", "surface.nc", "msl")}
CLIM_VARS = {"z500": ("geopotential", 500), "t850": ("temperature", 850), "mslp": ("mean_sea_level_pressure", None)}


def bridges() -> dict[str, Path]:
    """The Rust GRIB bridges of the installed woof engine."""

    import woof  # the engine is a dependency of woof hex

    base = Path(woof.__file__).resolve().parent / "libexec" / "bridges"
    exes = {"inventory": base / "grib2_inventory", "dump": base / "grib2_dump"}
    for name, exe in exes.items():
        if not exe.exists():
            raise BenchError(f"the woof engine has no {exe.name} bridge at {exe}; the scorer decodes GRIB with it")
    return exes


# ------------------------------------------------------------------------------------------------------- GFS (GRIB)

def _idx_rows(text: str) -> list[tuple[int, str, str, str]]:
    rows = []
    for ln in text.splitlines():
        parts = ln.split(":")
        if len(parts) >= 6:
            rows.append((int(parts[1]), parts[3], parts[4], parts[5]))
    return rows


def gfs_url(cycle: _dt.datetime, lead: int) -> str:
    return (f"{GFS_BASE}/gfs.{cycle:%Y%m%d}/{cycle:%H}/atmos/gfs.t{cycle:%H}z.pgrb2.0p50.f{lead:03d}")


def fetch_gfs_subset(cycle: _dt.datetime, lead: int, want, out: Path, ledger: Ledger, key: str,
                     apcp_from_zero: bool = False) -> Path:
    """The wanted messages of one GFS 0.5 degree file, cut by its .idx byte ranges, concatenated in file order."""

    url = gfs_url(cycle, lead)
    rows = _idx_rows(http_text(url + ".idx"))
    ranges = []
    for i, (off, var, lev, fc) in enumerate(rows):
        hit = (var, lev) in want["pairs"] or (var in want["level_vars"] and lev in want["level_names"])
        if apcp_from_zero and var == "APCP" and lev == "surface" and fc.startswith("0-") and lead > 0:
            hit = True
        if hit:
            end = rows[i + 1][0] - 1 if i + 1 < len(rows) else None
            ranges.append((off, end))
    if not ranges:
        raise BenchError(f"{url}: none of the wanted messages are in its index")
    if any(e is None for _, e in ranges):
        raise BenchError(f"{url}: a wanted message is the file's last; not handled")
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = []

    def get(i_r):
        i, (a, b) = i_r
        p = out.with_name(f"{out.name}.{i:04d}")
        http_get(url, p, byte_range=(a, b))
        return p

    with _cf.ThreadPoolExecutor(max_workers=12) as ex:
        parts = list(ex.map(get, enumerate(ranges)))
    with open(out, "wb") as f:
        for p in parts:
            f.write(p.read_bytes())
            p.unlink()
    ledger.record(key, url, out, byte_range=[x for r in ranges for x in r])
    return out


def _want(scorer: dict, full_levels: bool) -> dict:
    pairs = set(ANL_MESSAGES)
    names = {f"{p:g} mb" for p in scorer["pressure_levels_hpa"]} if full_levels else set()
    return {"pairs": pairs, "level_vars": {"TMP", "UGRD", "VGRD", "HGT"}, "level_names": names}


def gfs_stack(cycle: _dt.datetime, lead: int, scorer: dict, work: Path, ledger: Ledger, key: str,
              full_levels: bool, apcp: bool = False) -> dict:
    ex = bridges()
    sub = fetch_gfs_subset(cycle, lead, _want(scorer, full_levels), work / f"{key.replace('/', '_')}.grb2",
                           ledger, key, apcp_from_zero=apcp)
    fields = bf.grib_decode(ex["dump"], ex["inventory"], sub, work / f"dump-{os.getpid()}-{lead}")
    sub.unlink()
    return bf.stack_from_grib_fields(fields, scorer)


# ------------------------------------------------------------------------------------------------------------ ERA5

def era5_fields(valid: _dt.datetime, work: Path, ledger: Ledger, cache: dict) -> dict[str, np.ndarray]:
    import netCDF4

    out = {}
    for var, (tree, name, leaf, short) in ERA5_VARS.items():
        url = f"{ERA5_BASE}/{tree}/{valid:%Y/%m/%d}/{name}/{leaf}"
        if url not in cache:
            p = work / f"era5-{valid:%Y%m%d}-{name}-{leaf}"
            http_get(url, p)
            ledger.record(f"era5/{valid:%Y%m%d}/{name}/{leaf}", url, p)
            hours = {}
            with NETCDF, netCDF4.Dataset(p) as d:
                d.set_auto_mask(False)
                vname = short if short in d.variables else [v for v in d.variables if d[v].ndim == 3][0]
                lat = np.asarray(d["latitude"][:], np.float64)
                lon = np.mod(np.asarray(d["longitude"][:], np.float64), 360.0)
                times = netCDF4.num2date(d["time"][:], d["time"].units, only_use_cftime_datetimes=False)
                jo = np.argsort(lat)
                # 0.25 degree to the 1.5 degree points: every sixth point (both grids start at -90 and 0)
                j = jo[np.searchsorted(lat[jo], bf.LAT15)]
                io = np.argsort(lon)
                ii = io[np.searchsorted(lon[io], bf.LON15)]
                for i, t in enumerate(times):
                    if t.hour in (0, 12) and t.minute == 0:
                        f = np.asarray(d[vname][i], np.float64)
                        hours[t.hour] = f[j][:, ii] / (bf.G if var == "z500" else 1.0)
            p.unlink()
            cache[url] = hours
        out[var] = cache[url][valid.hour]
    return out


# ------------------------------------------------------------------------------------------------ WB2 climatology

class Climatology:
    """WeatherBench 2's ERA5 1990-2019 6-hourly climatology at 1.5 degrees, read chunk by chunk."""

    def __init__(self, work: Path, ledger: Ledger):
        self.work = work
        self.ledger = ledger
        self.meta = json.loads(http_text(WB2_CLIM + "/.zmetadata"))["metadata"]
        self.chunks: dict[str, np.ndarray] = {}
        self.levels = self._small("level")
        self.lat = self._small("latitude")
        self.hours = self._small("hour")

    def _decode(self, key: str, raw: bytes, var: str) -> np.ndarray:
        import numcodecs

        a = self.meta[f"{var}/.zarray"]
        codec = numcodecs.get_codec(a["compressor"])
        buf = codec.decode(raw)
        return np.frombuffer(buf, dtype=np.dtype(a["dtype"])).reshape(a["chunks"])

    def _fetch(self, var: str, key: str) -> np.ndarray:
        ck = f"{var}/{key}"
        if ck not in self.chunks:
            url = f"{WB2_CLIM}/{var}/{key}"
            p = self.work / var / key          # a persistent cache: chunks are shared by every case
            if not p.exists():
                http_get(url, p)
            self.ledger.record(f"wb2/{var}/{key}", url, p)
            self.chunks[ck] = self._decode(key, p.read_bytes(), var)
        return self.chunks[ck]

    def _small(self, var: str) -> np.ndarray:
        return self._fetch(var, "0").copy()

    def at(self, name: str, valid: _dt.datetime) -> np.ndarray:
        var, level = CLIM_VARS[name]
        a = self.meta[f"{var}/.zarray"]
        doy = valid.timetuple().tm_yday            # 1..366; WB2 indexes day of year from 1
        h = int(np.where(self.hours == valid.hour)[0][0])
        di = doy - 1
        dc = a["chunks"][1]
        if level is None:
            chunk = self._fetch(var, f"0.{di // dc}.0.0")
            f = chunk[h, di % dc]
        else:
            li = int(np.where(self.levels == level)[0][0])
            lc = a["chunks"][2]
            chunk = self._fetch(var, f"0.{di // dc}.{li // lc}.0.0")
            f = chunk[h, di % dc, li % lc]
        f = np.asarray(f, np.float64).T            # stored [longitude, latitude] -> [latitude, longitude]
        jo = np.argsort(self.lat)
        f = f[jo]
        if name == "z500":
            f = f / bf.G
        return f


# ------------------------------------------------------------------------------------------------ observations

def rda_ingest_command() -> list[str]:
    """How WOOF-RDA's global ingest is run: WOOF_HEX_HILLCLIMB_RDA_PYTHON (a Python with recast-woof-rda or the
    script, numpy and eccodes) and WOOF_HEX_HILLCLIMB_RDA_INGEST (the obs_ingest.py path) when the package is not
    importable there."""

    py = os.environ.get("WOOF_HEX_HILLCLIMB_RDA_PYTHON")
    script = os.environ.get("WOOF_HEX_HILLCLIMB_RDA_INGEST")
    isolate = [] if os.environ.get("WOOF_HEX_HILLCLIMB_RDA_PYTHONPATH") else ["-I"]
    if py and script:
        return [py, *isolate, script]
    if py:
        return [py, *isolate, "-m", "woof_rda.engines.global_4dvar.obs_ingest"]
    raise BenchError("the observation truth is decoded by WOOF-RDA's global ingest: set WOOF_HEX_HILLCLIMB_RDA_PYTHON "
                     "to a Python with recast-woof-rda and eccodes installed (pip install recast-woof-rda eccodes), "
                     "or with WOOF_HEX_HILLCLIMB_RDA_INGEST naming its obs_ingest.py")


def prepbufr_cycle_file(valid: _dt.datetime, raw: Path, ledger: Ledger) -> Path:
    """The GDAS prepBUFR of the valid time's cycle, from the day's NCAR GDEX archive (only the 00 and 12 UTC
    members are kept; the archive is removed once recorded). One fetch per day at a time."""

    name = f"prepbufr.gdas.{valid:%Y%m%d}.t{valid:%H}z.nr"
    target = raw / name
    with dir_lock(raw / "locks" / f"prepbufr-{valid:%Y%m%d}"):
        if target.exists():
            return target
        url = GDEX_PREPBUFR.format(yyyy=f"{valid:%Y}", yyyymmdd=f"{valid:%Y%m%d}")
        tgz = raw / f"prepbufr.{valid:%Y%m%d}.nr.tar.gz"
        http_get(url, tgz, timeout=600.0)
        ledger.record(f"prepbufr/{valid:%Y%m%d}", url, tgz)
        with tarfile.open(tgz) as t:
            for m in t.getmembers():
                base = os.path.basename(m.name)
                if base.startswith("prepbufr.gdas.") and base.endswith(".nr") and (".t00z." in base or
                                                                                  ".t12z." in base):
                    m.name = base
                    t.extract(m, raw, filter="data")
        tgz.unlink()
    if not target.exists():
        raise BenchError(f"{url} has no {name}")
    return target


def aircraft_dump_files(valid: _dt.datetime, raw: Path, ledger: Ledger) -> list[Path]:
    """The cycle's aircraft dumps (gdas.aircar / gdas.aircft) from NCAR ds351.0's daily upper-air archive."""

    day = raw / "ds351" / f"{valid:%Y%m%d}"
    with dir_lock(raw / "locks" / f"ds351-{valid:%Y%m%d}"):
        if (day / "DONE").exists():
            return sorted(day.glob(f"gdas.airc*.t{valid:%H}z.*"))
        url = GDEX_UPAOBS.format(yyyy=f"{valid:%Y}", yyyymmdd=f"{valid:%Y%m%d}")
        tgz = raw / f"gdasupaobs.{valid:%Y%m%d}.tar.gz"
        http_get(url, tgz, timeout=900.0)
        ledger.record(f"ds351/{valid:%Y%m%d}", url, tgz)
        day.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tgz) as t:
            for m in t.getmembers():
                base = os.path.basename(m.name)
                if base.startswith("gdas.airc") and (".t00z." in base or ".t12z." in base):
                    m.name = base
                    t.extract(m, day, filter="data")
        tgz.unlink()
        (day / "DONE").write_text(url + "\n")
    return sorted(day.glob(f"gdas.airc*.t{valid:%H}z.*"))


def rda_ingest_identity() -> dict:
    """Which WOOF-RDA ingest decoded the observations (version, or the tree laid over it), for the sources record."""

    py = os.environ.get("WOOF_HEX_HILLCLIMB_RDA_PYTHON", "")
    tree = os.environ.get("WOOF_HEX_HILLCLIMB_RDA_PYTHONPATH")
    env = dict(os.environ, PYTHONPATH=tree) if tree else dict(os.environ)
    try:
        r = subprocess.run([py, "-c", "import importlib.metadata as m, woof_rda.engines.global_4dvar.obs_ingest as o, "
                                      "hashlib; print(m.version('recast-woof-rda')); "
                                      "print(hashlib.sha256(open(o.__file__,'rb').read()).hexdigest())"],
                           capture_output=True, text=True, env=env, timeout=60)
        ver, digest = r.stdout.split()[:2]
    except (OSError, ValueError, subprocess.SubprocessError):
        ver, digest = None, None
    return {"recast_woof_rda": ver, "obs_ingest_sha256": digest, "tree_over_install": tree}


def withheld_obs(valid: _dt.datetime, raw: Path, work: Path, ledger: Ledger, scorer: dict) -> dict:
    src = prepbufr_cycle_file(valid, raw, ledger)
    lo, hi = scorer["obs"]["window_minutes"]
    d_in = work / f"rda-in-{valid:%Y%m%d%H}"
    d_out = work / f"rda-out-{valid:%Y%m%d%H}"
    for d in (d_in, d_out):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    os.link(src, d_in / src.name)
    dumps = []
    if os.environ.get("WOOF_HEX_HILLCLIMB_ACARS", "1") != "0":
        dumps = aircraft_dump_files(valid, raw, ledger)
        for f in dumps:
            os.link(f, d_in / f.name)
    t0 = (valid + _dt.timedelta(minutes=lo)).strftime("%Y-%m-%dT%H:%M:%SZ")
    t1 = (valid + _dt.timedelta(minutes=hi)).strftime("%Y-%m-%dT%H:%M:%SZ")
    cmd = rda_ingest_command() + ["--raw-dir", str(d_in), "--out-dir", str(d_out), "--start-utc", t0,
                                  "--end-utc", t1]
    tree = os.environ.get("WOOF_HEX_HILLCLIMB_RDA_PYTHONPATH")
    r = subprocess.run(cmd, capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=tree) if tree else None)
    if r.returncode != 0:
        raise BenchError(f"WOOF-RDA ingest failed for {valid:%Y-%m-%dT%H}: {r.stderr[-800:]}")
    out = {}
    fam_files = {"raob": "global_raob.npz", "aircraft": "global_aircraft.npz", "surface": "global_sfc.npz"}
    for fam, fn in fam_files.items():
        z = np.load(d_out / fn)
        w = np.asarray(z["split_withheld"], bool)
        if fam == "surface":
            rec = {"lat": z["lat"], "lon": z["lon"], "elev_m": z["elev_m"], "t": z["T2m_k"], "u": z["u10"],
                   "v": z["v10"], "p_pa": z["psfc_pa"]}
        else:
            rec = {"lat": z["lat"], "lon": z["lon"], "p_pa": z["p_pa"], "t": z["T_k"], "u": z["u"], "v": z["v"]}
        rec = {k: np.asarray(v, np.float64)[w] for k, v in rec.items()}
        for k in ("t", "u", "v", "p_pa", "elev_m"):
            if k in rec:
                rec[k] = np.where(np.abs(rec[k]) > 1e20, np.nan, rec[k])
        out[fam] = rec
    shutil.rmtree(d_in, ignore_errors=True)
    shutil.rmtree(d_out, ignore_errors=True)
    # some days of ds351.0 carry no aircraft dumps (2025-07-16 holds adpupa and satwnd only): that valid time's
    # aircraft are the prepBUFR's AIRCFT alone, and the sources record says so
    out["_aircraft_dumps"] = [f.name for f in dumps]
    return out


# ------------------------------------------------------------------------------------------------------------ GPCP

def gpcp_day(day: _dt.date, work: Path, ledger: Ledger) -> np.ndarray:
    import netCDF4
    import re

    listing = http_text(f"{GPCP_BUCKET}/?list-type=2&prefix=data/{day:%Y}/gpcp_v01r03_daily_d{day:%Y%m%d}")
    keys = re.findall(r"<Key>([^<]+)</Key>", listing)
    if not keys:
        raise BenchError(f"GPCP has no daily file for {day:%Y-%m-%d} yet")
    key = sorted(keys)[-1]
    url = f"{GPCP_BUCKET}/{key}"
    p = work / os.path.basename(key)
    http_get(url, p)
    ledger.record(f"gpcp/{day:%Y%m%d}", url, p)
    with NETCDF, netCDF4.Dataset(p) as d:
        d.set_auto_mask(False)
        lat = np.asarray(d["latitude"][:] if "latitude" in d.variables else d["lat"][:], np.float64)
        lon = np.asarray(d["longitude"][:] if "longitude" in d.variables else d["lon"][:], np.float64)
        pr = np.asarray(d["precip"][0], np.float64)
        fill = getattr(d["precip"], "_FillValue", None)
    p.unlink()
    if fill is not None:
        pr = np.where(pr == fill, np.nan, pr)
    pr = np.where(pr < 0, np.nan, pr)
    jo, io = np.argsort(lat), np.argsort(np.mod(lon, 360.0))
    pr = pr[jo][:, io]
    if pr.shape != (180, 360):
        raise BenchError(f"GPCP {day}: grid {pr.shape}, the scorer expects 180 x 360")
    return pr


# -------------------------------------------------------------------------------------------------------- rain days

def rain_days(case: dict, hours: int) -> list[tuple[int, int]]:
    """(start lead, end lead) of every whole UTC day inside the forecast."""

    h0 = cycle_datetime(case).hour
    first = (24 - h0) % 24
    return [(s, s + 24) for s in range(first, hours - 23, 24)]


# ---------------------------------------------------------------------------------------------------------- packs

def build_truth(case: dict, root: Path, table: dict, *, ledger: Ledger, log=print) -> Path:
    """Build ROOT/truth/<case>/truth.npz (and sources.json) for one case; one builder at a time per case."""

    out_dir = root / "truth" / case["id"]
    with dir_lock(out_dir):
        return _build_truth_locked(case, root, table, out_dir, ledger, log)


def obs_gross_check(obs: dict, anl_stack: dict, scorer: dict) -> dict[str, dict[str, np.ndarray]]:
    """Per observation, whether it passes the scorer's gross check against the GFS analysis at its valid time:
    {family: {"qct": bool[n], "qcw": bool[n]}}. An observation the analysis has no value for fails it."""

    lim = scorer["obs"]["gross_check"]
    eq = bf.obs_equivalents(anl_stack, obs, scorer)
    out = {}
    for fam, rec in obs.items():
        e = eq.get(fam)
        if e is None:
            out[fam] = {"qct": np.zeros(len(rec["lat"]), bool), "qcw": np.zeros(len(rec["lat"]), bool)}
            continue
        tl, wl = (lim["surface_t_k"], lim["surface_wind_m_s"]) if fam == "surface" else (lim["t_k"], lim["wind_m_s"])
        dt = np.abs(e["t"] - rec["t"])
        dw = np.hypot(e["u"] - rec["u"], e["v"] - rec["v"])
        with np.errstate(invalid="ignore"):
            out[fam] = {"qct": np.isfinite(dt) & (dt <= tl), "qcw": np.isfinite(dw) & (dw <= wl)}
    return out


def _build_truth_locked(case: dict, root: Path, table: dict, out_dir: Path, ledger: Ledger, log) -> Path:
    scorer = load_scorer()
    pack = out_dir / "truth.npz"
    if pack.exists() and (out_dir / "sources.json").exists():
        version = json.loads((out_dir / "sources.json").read_text()).get("truth_version", 1)
        if version >= TRUTH_VERSION:
            return pack
        log(f"truth {case['id']}: pack version {version} rebuilt as {TRUTH_VERSION}")
    work = root / "work" / f"truth-{case['id']}"
    work.mkdir(parents=True, exist_ok=True)
    raw = root / "raw" / "prepbufr"
    raw.mkdir(parents=True, exist_ok=True)
    leads = [0] + list(table["leads_h"])
    data: dict[str, np.ndarray] = {}
    case_ledger = Ledger(ledger.pinned)
    era5_cache: dict = {}
    no_dumps: list[str] = []
    clim = Climatology(root / "raw" / "wb2", case_ledger)
    for lead in leads:
        v = valid_time(case, lead)
        st = gfs_stack(v, 0, scorer, work, case_ledger, f"gfs-anl-full/{v:%Y%m%d%H}", full_levels=lead > 0)
        for name, f in bf.fields15(st, scorer).items():
            data[f"anl_{lead}_{name}"] = f
        if lead == 0:
            data["mask_t850"] = bf.to15(st["psfc"]) >= 85000.0
            data["mask_mslp"] = bf.to15(st["zsfc"]) <= 1000.0
            continue
        for name, f in era5_fields(v, work, case_ledger, era5_cache).items():
            data[f"era5_{lead}_{name}"] = f
        for name in CLIM_VARS:
            data[f"clim_{lead}_{name}"] = clim.at(name, v)
        obs = withheld_obs(v, raw, work, case_ledger, scorer)
        dumps = obs.pop("_aircraft_dumps", [])
        if not dumps:
            no_dumps.append(f"{v:%Y-%m-%dT%H}")
        for fam, qc in obs_gross_check(obs, st, scorer).items():
            obs[fam].update(qc)
        for fam, rec in obs.items():
            for k, arr in rec.items():
                data[f"obs_{lead}_{fam}_{k}"] = arr
        log(f"truth {case['id']} +{lead} h: " + ", ".join(f"{f} {len(r['lat'])}" for f, r in obs.items()))
    for s, e in rain_days(case, int(table["hours"])):
        day = (cycle_datetime(case) + _dt.timedelta(hours=s)).date()
        data[f"gpcp_{s}_{e}"] = gpcp_day(day, work, case_ledger)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "truth.tmp.npz"
    np.savez_compressed(tmp, **data)
    os.replace(tmp, pack)
    write_json(out_dir / "sources.json", {"case": case["id"], "truth_version": TRUTH_VERSION,
                                          "rda_ingest": rda_ingest_identity(),
                                          "aircraft_dumps_absent_at": no_dumps, "inputs": case_ledger.rows,
                                          "truth_npz_content_sha256": content_digest(data)})
    ledger.rows.update(case_ledger.rows)
    shutil.rmtree(work, ignore_errors=True)
    return pack


def build_gfs_reference(case: dict, root: Path, table: dict, *, ledger: Ledger, log=print) -> Path:
    """NOAA's own GFS forecast of the case, reduced like a hex run: ROOT/refs/gfs/<case>/reduced.npz."""

    out_dir = root / "refs" / "gfs" / case["id"]
    with dir_lock(out_dir):
        return _build_gfs_reference_locked(case, root, table, out_dir, ledger, log)


def _build_gfs_reference_locked(case: dict, root: Path, table: dict, out_dir: Path, ledger: Ledger, log) -> Path:
    scorer = load_scorer()
    pack = out_dir / "reduced.npz"
    truth_digest = json.loads((root / "truth" / case["id"] / "sources.json").read_text())["truth_npz_content_sha256"]
    if pack.exists() and (out_dir / "sources.json").exists():
        if json.loads((out_dir / "sources.json").read_text()).get("truth_content_sha256") == truth_digest:
            return pack
        log(f"gfs reference {case['id']}: truth pack changed, reduced again")
    truth = load_pack(root / "truth" / case["id"] / "truth.npz")
    work = root / "work" / f"gfsref-{case['id']}"
    work.mkdir(parents=True, exist_ok=True)
    cyc = cycle_datetime(case)
    case_ledger = Ledger(ledger.pinned)
    data: dict[str, np.ndarray] = {}
    acc: dict[int, np.ndarray] = {0: np.zeros((361, 720))}
    for lead in table["leads_h"]:
        st = gfs_stack(cyc, int(lead), scorer, work, case_ledger, f"gfs-fc/{cyc:%Y%m%d%H}/f{int(lead):03d}",
                       full_levels=True, apcp=True)
        for name, f in bf.fields15(st, scorer).items():
            data[f"fc_{lead}_{name}"] = f
        ap = st.get("apcp") or {}
        if ap:
            acc[int(lead)] = list(ap.values())[0]
        obs = obs_from_pack(truth, lead)
        for fam, eq in bf.obs_equivalents(st, obs, scorer).items():
            for k, arr in eq.items():
                data[f"eq_{lead}_{fam}_{k}"] = arr
        log(f"gfs reference {case['id']} +{lead} h")
    for s, e in rain_days(case, int(table["hours"])):
        if s in acc and e in acc:
            data[f"rain_{s}_{e}"] = bf.daily_rain_from_05(acc[s], acc[e])
    save_pack(pack, data)
    write_json(out_dir / "sources.json", {"case": case["id"], "inputs": case_ledger.rows,
                                          "truth_content_sha256": truth_digest,
                                          "reduced_content_sha256": content_digest(data)})
    ledger.rows.update(case_ledger.rows)
    shutil.rmtree(work, ignore_errors=True)
    return pack


# ------------------------------------------------------------------------------------------------------- pack I/O

def content_digest(data: dict[str, np.ndarray]) -> str:
    """sha256 over the sorted (name, dtype, shape, bytes) of a pack: the npz container's own bytes carry zip times."""

    import hashlib

    h = hashlib.sha256()
    for k in sorted(data):
        a = np.ascontiguousarray(data[k])
        h.update(f"{k}|{a.dtype.str}|{a.shape}\n".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save_pack(path: Path, data: dict[str, np.ndarray]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **data)
    os.replace(tmp, path)
    return content_digest(data)


def mean_packs(paths: list[Path]) -> dict[str, np.ndarray]:
    """The member mean of reduced packs (a mixed-start mean): every key the members share, averaged; rain too."""

    packs = [load_pack(p) for p in paths]
    keys = sorted(set.intersection(*(set(p) for p in packs)))
    return {k: np.mean([p[k] for p in packs], axis=0) for k in keys}


def load_pack(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def obs_from_pack(truth: dict[str, np.ndarray], lead: int) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    pre = f"obs_{lead}_"
    for k, a in truth.items():
        if k.startswith(pre):
            fam, field = k[len(pre):].split("_", 1)
            out.setdefault(fam, {})[field] = a
    return out
