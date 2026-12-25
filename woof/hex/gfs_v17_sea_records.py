"""The forecast's dated sea temperature and sea ice on the gfs_v17 route: which records a global run reads, and how a
record changes the GFS surface fields.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.0 to 0.7.14): a gfs_v17 run kept the start's sea temperature and sea ice to
its last hour and said nothing about it. A dated surface series beside the run was read, and its receipt said the
surface updates were on, but the records went into the WRF-named fields, which the GFS physics group never reads.

What a record does here:

* Sea temperature. A GFS record's surface temperature over water is the skin, daytime warm layer included, and NSST
  makes that layer itself on top of the foundation temperature. So the change over 24 hours is what moves the
  foundation temperature, and only at the record nearest 06 local solar time, when there is no warm layer: every cell
  once a day. Nothing moves in the first 24 hours, and a start from another centre keeps its own analysis. A coast cell
  whose records swing through the day as only land does (they are interpolated from land and sea points) stays put.
* Sea ice. A fraction follows the records' change. Ice the records form starts thin at its freezing point; ice they
  remove leaves water at that point.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np

FREEZING_K = 271.2          # the suite's own floor for water under ice (sfc_nst, composites)
NEW_ICE_M = 0.2             # thickness of ice a record forms
ICE_FREE = 0.01             # a record fraction under this is open water
WARM_LAYER_K = 5.0         # a daily swing over this is land's in the interpolated record: a warm layer is smaller
DAY = timedelta(hours=24)
SERIES_NAME = "surface_series.nc"
#: Rows of data/init-sources.v1.json asked for forecast records, in this order, after the run's own source.
FALLBACK_SOURCES = ("gfs", "cfs")


# ---------------------------------------------------------------------------
# one record on the GFS surface fields (numpy or cupy)
# ---------------------------------------------------------------------------
def dawn_cells(longitude_rad, utc_hour: float, interval_hours: float, xp=np):
    """Cells whose local solar time is within half a record interval of 06: each cell once a day."""
    if interval_hours >= 24.0:
        return xp.ones(longitude_rad.shape, dtype=bool)
    local = (utc_hour + longitude_rad * (12.0 / math.pi)) % 24.0
    first = 6.0 - 0.5 * interval_hours
    return (local >= first) & (local < first + interval_hours)


def apply_record(f: Mapping[str, Any], *, sst_change, sst_open, ice_now, ice_before, dawn, xp=np) -> dict[str, Any]:
    """One record's change on the GFS surface fields ``f`` (CCPP standard names), in place; what it did, in counts."""
    sea = f["land_area_fraction"] < np.float32(1.0)
    moved = xp.zeros(sea.shape, dtype=bool)
    if sst_change is not None:
        moved = sea & dawn & sst_open & (f["sea_ice_area_fraction_of_sea_area_fraction"] <= 0)
        step = xp.where(moved, sst_change, np.float32(0.0)).astype(np.float32)
        for name in ("reference_sea_surface_temperature", "sea_surface_temperature",
                     "surface_skin_temperature_over_water",
                     "surface_skin_temperature_after_iteration_over_water"):
            if name in f:
                f[name][...] = xp.where(moved, xp.maximum(f[name] + step, np.float32(FREEZING_K)), f[name])
    least = np.float32(f.get("min_sea_ice_area_fraction", 0.15))
    ice = f["sea_ice_area_fraction_of_sea_area_fraction"]
    has, now, before = ice > 0, ice_now >= least, ice_before >= least
    form, melt, keep = sea & ~has & now & ~before, sea & has & ~now & before, sea & has & now & before
    ice[...] = xp.where(form, ice_now, xp.where(melt, np.float32(0.0), xp.where(
        keep, xp.clip(ice + (ice_now - ice_before), least, np.float32(1.0)), ice)))

    def put(name, value, where):
        if name in f:
            f[name][...] = xp.where(where, np.float32(value), f[name])

    put("sea_ice_thickness", NEW_ICE_M, form)
    put("sea_ice_thickness", 0.0, melt)
    for name in ("surface_skin_temperature_over_ice", "surface_skin_temperature_after_iteration_over_ice",
                 "temperature_in_ice_layer"):
        put(name, FREEZING_K, form)
    for name in ("water_equivalent_accumulated_snow_depth_over_ice",
                 "surface_snow_thickness_water_equivalent_over_ice"):
        put(name, 0.0, form | melt)
    for name in ("reference_sea_surface_temperature", "sea_surface_temperature",
                 "surface_skin_temperature_over_water", "surface_skin_temperature_after_iteration_over_water"):
        put(name, FREEZING_K, form | melt)
    all_sea = f["land_area_fraction"] < np.float32(0.5)
    put("area_type", 2.0, form & all_sea)
    put("area_type", 0.0, melt & all_sea)
    counts = xp.stack([moved.sum(), form.sum(), melt.sum(), (keep & (ice_now != ice_before)).sum()])
    change = xp.where(moved, sst_change, np.float32(0.0)).sum() if sst_change is not None else np.float32(0.0)
    moved_n, formed, melted, changed = (int(v) for v in np.asarray(counts.get() if hasattr(counts, "get") else counts))
    return {"sea_cells_moved": moved_n, "sea_change_mean_k": round(float(change) / moved_n, 4) if moved_n else 0.0,
            "ice_formed_cells": formed, "ice_melted_cells": melted, "ice_changed_cells": changed}


def is_water(day_of_records):
    """Cells whose surface temperature through one day of records swings no more than a warm layer can."""
    low = high = None
    for value in day_of_records:
        low, high = (value, value) if low is None else (np.minimum(low, value), np.maximum(high, value))
    return (high - low) <= np.float32(WARM_LAYER_K)


def _read(service, record: int, name: str):
    """One record's field on the device, in this pack's column order."""
    import cupy as cp
    reader = service.reader
    host = np.empty(reader.n_cells, dtype=np.float32)
    status = reader.read_field(reader.path, name.encode("ascii"), 5, None, 1, 0, reader.n_cells, record,
                               host.ctypes.data, host.size)
    if status:
        raise ValueError(f"Rust surface {name} decoder failed at record {record}: {status}")
    device = cp.asarray(host)
    return device if service.order is None else device[service.order]


def advance(service, now: datetime) -> dict[str, Any] | None:
    """Put the record at or before ``now`` into the GFS fields; None for the first record, which is the start."""
    import cupy as cp
    from bisect import bisect_right
    reader = service.reader
    record = bisect_right(reader.times, now) - 1
    if record < 1:
        return None         # also at the attach of a new run, before the first physics call binds the fields
    host = getattr(service.backend._seam, "_gfs_host", None)
    if host is None:
        raise ValueError("the gfs_v17 surface group has no bound fields to give the sea records to")
    at, interval = reader.times[record], reader.record_interval
    hours = interval.total_seconds() / 3600.0
    ice_now, ice_before = _read(service, record, "xice"), _read(service, record - 1, "xice")
    change = open_water = None
    back = DAY / interval if interval <= DAY else 1.0
    if back == int(back) and record >= int(back):
        earlier = record - int(back)
        day = [_read(service, one, "sst") for one in range(earlier, record + 1)]
        change = day[-1] - day[0]
        open_water = (ice_now < ICE_FREE) & (_read(service, earlier, "xice") < ICE_FREE) & is_water(day)
    f = host.f
    dawn = dawn_cells(f["longitude"], at.hour + at.minute / 60.0, hours, cp)
    done = apply_record(f, sst_change=change, sst_open=open_water, ice_now=ice_now, ice_before=ice_before,
                        dawn=dawn, xp=cp)
    if hasattr(host, "invalidate_masks") and (done["ice_formed_cells"] or done["ice_melted_cells"]):
        host.invalidate_masks("sea_ice_record")
    return {"record": at.isoformat(), **done}


# ---------------------------------------------------------------------------
# which records a global run reads
# ---------------------------------------------------------------------------
def _word(argv, flag: str) -> str | None:
    out = None
    for i, item in enumerate(argv):
        if item == flag and i + 1 < len(argv):
            out = argv[i + 1]
        elif item.startswith(flag + "="):
            out = item.split("=", 1)[1]
    return out


def plan_sea(*, choice: str | None, source: str, suite: str | None, cycle: datetime, lead_hours: int, hours: float,
             forecast_argv, work: Path, environ: Mapping[str, str], sources=None) -> dict[str, Any]:
    """The sea a global run gets: ``mode`` forecast (dated records), supplied, ocean or start, and the words said."""
    argv = [str(item) for item in forecast_argv]
    held = "sea temperature and sea ice stay as they are at the start for the whole run"
    ocean = _word(argv, "--ocean-mode") or environ.get("WOOF_HEX_OCEAN_MODE")
    if ocean and ocean not in ("off", "none", "prescribed"):
        return {"mode": "ocean", "words": f"sea temperature and sea ice come from the {ocean} ocean"}
    if environ.get("WOOF_HEX_SURFACE_SERIES"):
        path = environ["WOOF_HEX_SURFACE_SERIES"]
        return {"mode": "supplied", "path": path, "words": f"sea temperature and sea ice follow {path}"}
    if choice == "start":
        return {"mode": "start", "words": f"{held} (--sea start)"}
    if suite != "gfs_v17":
        return {"mode": "start", "words": f"{held} (only the gfs_v17 suite takes the forecast's records here)"}
    if choice is None and (_word(argv, "--numerics") == "strict" or environ.get("WOOF_HEX_GFS_V17_FAST_DEFAULT") == "0"):
        return {"mode": "start", "words": f"{held} (strict numerics; --sea forecast reads the records)"}
    if choice is None and hours <= 24:
        return {"mode": "start", "words": f"{held} (24 hours or less; --sea forecast reads the records)"}
    from .init_sources import load_table
    rows = {row["id"]: row for row in (load_table()["sources"] if sources is None else sources)}
    asked = []
    for name in dict.fromkeys((source, *FALLBACK_SOURCES)):
        block = ((rows.get(name) or {}).get("surface_series") or {}).get("forecast")
        if not block:
            continue
        step = int(block["interval_hours"])
        through = math.ceil((lead_hours + hours) / step) * step
        if through > int(block["max_hours"]):
            asked.append(f"{name} ends at hour {block['max_hours']}")
            continue
        start = cycle + timedelta(hours=lead_hours)
        return {"mode": "forecast", "source": name, "cycle": cycle.strftime("%Y-%m-%dT%H"),
                "start": start.strftime("%Y-%m-%dT%H"), "hours": through - lead_hours, "interval_hours": step,
                "path": str(work / SERIES_NAME),
                "words": f"sea temperature and sea ice follow the {name} forecast of {cycle:%Y-%m-%d %H}Z, "
                         f"every {step} hours"}
    return {"mode": "start", "words": f"{held} (no forecast records reach hour {lead_hours + hours:g}: "
                                      + ("; ".join(asked) or "no source has them") + ")"}


def stage_sea(value: dict, choice: str | None, env: Mapping[str, str], *, run=None) -> dict[str, Any]:
    """Build the run's series, or reuse the one it already has. A run that did not ask for it by name goes on with
    the start's sea when the records cannot be had, and its words and receipt say so."""
    sea = value["sea"]
    if sea["mode"] != "forecast":
        return dict(sea)
    target = Path(sea["path"])
    receipt = target.with_suffix(".receipt.json")
    key = {name: sea[name] for name in ("source", "cycle", "start", "hours", "interval_hours")}
    if target.is_file() and receipt.is_file():
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        if saved.get("global_sea") == key:
            return {**sea, "reused": True}
        target.unlink()
        receipt.unlink()
    from .s2s_door import cores
    if run is None:
        from .global_ensemble import _cli as run
    build = target.with_name(f"{target.stem}.build-{time.time_ns()}{target.suffix}")
    built = build.with_suffix(".receipt.json")
    log = target.with_suffix(".log")
    argv = ["surface-series", "--source", sea["source"], "--cycle", sea["start"], "--hours", str(sea["hours"]),
            "--static", value["paths"]["static"], "--out", str(build), "--receipt", str(built),
            "--threads", str(cores()), "--jobs", str(min(cores(), 16)),
            "--interval-hours", str(sea["interval_hours"]), "--forecast-cycle", sea["cycle"]]
    started = time.monotonic()
    code = run(argv, log, dict(env))
    seconds = round(time.monotonic() - started, 1)
    if code or not build.is_file():
        lines = [line for line in (log.read_text(encoding="utf-8", errors="replace").splitlines()
                                   if log.is_file() else []) if line.strip()]
        why = f"the {sea['source']} records could not be had: {lines[-1][:300] if lines else f'exit {code}'}; log {log}"
        for left in (build, built):
            left.unlink(missing_ok=True)
        if choice == "forecast":
            raise ValueError(f"--sea forecast: {why}")
        return {"mode": "start", "seconds": seconds, "words":
                f"sea temperature and sea ice stay as they are at the start for the whole run ({why})"}
    saved = json.loads(built.read_text(encoding="utf-8")) if built.is_file() else {}
    receipt.write_text(json.dumps({**saved, "global_sea": key}, indent=2) + "\n", encoding="utf-8")
    built.unlink(missing_ok=True)
    build.replace(target)
    return {**sea, "seconds": seconds}
