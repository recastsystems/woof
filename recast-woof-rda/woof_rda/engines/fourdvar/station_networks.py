"""Airport and other station networks in one analysis window (4dvar engine; experimental, off unless the recipe asks).

A dense surface file mixes airports with volunteers' weather stations, farm, road, fire and water-board networks. In ten
August days of 2026 over Florida and Georgia the volunteers' vapour (APRS / CWOP) stood 0.6 to 0.9 g/kg above that of the
airports within 40 km by day and 0.6 below it at night, after each report's own background was taken off, so the place
and the weather drop out. That is the instruments and their sites. They are also many: of the 730 stations used on 20 Aug 2026 17:15Z, 88 were airports.

Recipe keys, all under ``observations.station_networks``; an absent block leaves every report as it was:
  correct        "window": take each network's mean difference from the airports nearby off its reports, measured in the
                 window itself; "table": take each station's own offset off, read from ``station_offsets_*.csv`` in the
                 aux folder, and its network's window offset where the table has no row; "none" (default)
  radius_km      airports this near count as nearby (60)
  never_correct  names of networks to leave as they are, added to the buoys and coastal gauges at the water: a table does
                 not correct them either, they are not counted among the small networks, and they keep the recipe's error
  min_stations   a network with fewer stations near airports is treated with the other small ones, and left as it is when
                 those together are fewer (10)
  min_airports   a network with fewer airports near its stations is left as it is: the mean of a few airports carries their
                 own errors onto the whole network (10).  A table's own rows do not need them
  error_factor   the error of reports that are not from airports, as a multiple of the recipe's (1.0)
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

AIRPORT = "airport"
_AIRPORT_NETS = ("METAR", "HFMETAR", "ASOS", "AWOS", "SAO", "AIRPORT")
_AT_SEA = ("MARITIME", "NOS-NWLON", "NOS-PORTS", "NDBC", "CMAN")     # sea air: airports on land say nothing about them
# privately run airport stations (NonFedAWOS) stay a network of their own: 25 of them stood 0.2 to 0.7 K above the
# airports' METARs from 07 to 19 UTC in the same ten days
_KEYS = {"correct", "radius_km", "min_stations", "min_airports", "error_factor", "never_correct"}
_LIMIT = {"t": 6.0, "qv": 0.006}          # a single station's mean difference counts no more than this
_EARTH_KM = 6371.0


def network_name(source: Any) -> str:
    """The network of one row's ``source_net``; a file without that column holds airports (METAR)."""
    s = str(source).strip().upper()
    s = s[6:] if s.startswith("MADIS_") else s
    return AIRPORT if s in ("", *_AIRPORT_NETS) else s


def station_network_settings(o_cfg: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The block's values, or None when the recipe has none."""
    block = o_cfg.get("station_networks")
    if not block:
        return None
    if not isinstance(block, Mapping):
        raise ValueError(f"observations.station_networks is {block!r}; it is a block with keys of {sorted(_KEYS)}")
    unknown = sorted(set(block) - _KEYS)
    if unknown:
        raise ValueError(f"observations.station_networks has unknown keys {unknown}; it knows {sorted(_KEYS)}")
    keep = block.get("never_correct") or []
    if isinstance(keep, str) or not all(isinstance(x, str) and x.strip() for x in keep):
        raise ValueError("observations.station_networks.never_correct is a list of network names")
    out = {"correct": str(block.get("correct", "none")).lower(), "radius_km": float(block.get("radius_km", 60.0)),
           "min_stations": int(block.get("min_stations", 10)), "min_airports": int(block.get("min_airports", 10)),
           "error_factor": float(block.get("error_factor", 1.0)), "never_correct": sorted({network_name(x) for x in keep} - {AIRPORT})}
    if out["correct"] not in ("none", "window", "table"):
        raise ValueError(f"observations.station_networks.correct is {out['correct']!r}; it is 'window', 'table' or 'none'")
    if not (out["radius_km"] > 0.0 and out["error_factor"] >= 1.0 and out["min_stations"] >= 1 and out["min_airports"] >= 1):
        raise ValueError("observations.station_networks needs radius_km > 0, error_factor >= 1, min_stations >= 1 and min_airports >= 1")
    return out


def network_offsets(station: np.ndarray, network: np.ndarray, xyz_km: np.ndarray, departure: np.ndarray, *,
                    radius_km: float, min_stations: int, limit: float, min_airports: int = 10,
                    never: Sequence[str] = _AT_SEA) -> Dict[str, Dict[str, Any]]:
    """Mean (report - background) of each network's stations minus that of the airports within ``radius_km``.

    One value per station first (its mean over the window), so a station that reports often counts once; then per station
    the difference from the mean of its airports; then the mean over the network's stations.  ``offset`` is None where
    fewer than ``min_airports`` airports stand near those stations; ``airports`` is their number.
    """
    ok = np.isfinite(departure)
    ids, first, back = np.unique(station[ok], return_index=True, return_inverse=True)
    if ids.size == 0:
        return {}
    dep = np.bincount(back, weights=departure[ok]) / np.bincount(back)
    net, pos = network[ok][first], xyz_km[ok][first]
    air = net == AIRPORT
    if not air.any():
        return {}
    near = ((pos[:, None, :] - pos[air][None, :, :]) ** 2).sum(-1) <= radius_km**2
    n = near.sum(1)
    diff = np.where(n > 0, dep - (near @ dep[air]) / np.maximum(1, n), np.nan)
    diff = np.clip(diff, -limit, limit)
    use = np.isfinite(diff) & ~air & ~np.isin(net, list(never))
    names, counts = np.unique(net[use], return_counts=True)
    big = set(names[counts >= min_stations].tolist())
    out: Dict[str, Dict[str, Any]] = {}
    small = use & ~np.isin(net, list(big))
    for name in sorted(set(net[~air].tolist()) - set(never)):
        m = use & (net == name) if name in big else small
        if int(m.sum()) >= min_stations:
            airports = int(near[m].any(0).sum())
            out[name] = {"offset": float(diff[m].mean()) if airports >= min_airports else None, "stations": int(m.sum()),
                         "airports": airports, "own": bool(name in big)}
    return out


def read_station_offsets(paths: Sequence[Path]) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """station -> (hours UTC, temperature offsets K, mixing ratio offsets kg/kg), hours rising.

    Columns ``station, hour_utc, dt_k, dqv_kgkg``: what to take off that station's reports at that hour of the day.
    """
    rows: Dict[str, Dict[float, Tuple[float, float]]] = {}
    for p in paths:
        with open(p, newline="") as f:
            r = csv.DictReader(line for line in f if not line.startswith("#"))
            missing = [c for c in ("station", "hour_utc", "dt_k", "dqv_kgkg") if c not in (r.fieldnames or [])]
            if missing:
                raise ValueError(f"station offsets {p} lack the columns {missing}")
            for x in r:
                rows.setdefault(x["station"].strip(), {})[float(x["hour_utc"]) % 24.0] = (float(x["dt_k"]), float(x["dqv_kgkg"]))
    out = {}
    for name, by in rows.items():
        h = np.array(sorted(by))
        out[name] = (h, np.array([by[k][0] for k in h]), np.array([by[k][1] for k in h]))
    return out


def _table_offsets(station: np.ndarray, table: Mapping[str, Any], hour: float, which: int) -> np.ndarray:
    """The table's value at ``hour`` for every report, between the hours it has, around midnight too; NaN without a row."""
    names, back = np.unique(station, return_inverse=True)
    val = np.full(len(names), np.nan)
    for i, name in enumerate(names):
        row = table.get(str(name))
        if row is not None:
            h, v = row[0], row[which]
            val[i] = np.interp(hour, np.r_[h[-1] - 24.0, h, h[0] + 24.0], np.r_[v[-1], v, v[0]])
    return val[back]


def treat_station_networks(slots: Sequence[Any], geom: Any, settings: Optional[Mapping[str, Any]], *,
                           t0_epoch: Optional[float] = None, table_files: Sequence[Path] = ()) -> Dict[str, Any]:
    """Apply the recipe's treatment to the window's station slots, in place; returns what was done for the receipt.

    Needs the forecast's own 2 m values at the stations (runner.attach_forecast_station_values) for the correction: a
    window started from an init file has none, and then only the weights are changed and the receipt says so.
    """
    if settings is None:
        return {"asked": False}
    import cupy as cp

    info: Dict[str, Any] = {"asked": True, **settings}
    live = [s for s in slots if s is not None and s.n_obs > 0]
    if not live:
        return info
    host = lambda a: np.asarray(a.get() if hasattr(a, "get") else a)
    station = np.concatenate([np.asarray(s.station, dtype=str) for s in live])
    network = np.concatenate([np.asarray(s.network, dtype=str) for s in live])
    cell = np.concatenate([host(s.cell_idx).astype(np.int64) for s in live])
    cut = np.cumsum([0] + [int(s.n_obs) for s in live])
    split = lambda a: [a[i:j] for i, j in zip(cut[:-1], cut[1:])]
    air = network == AIRPORT
    never = (*_AT_SEA, *settings.get("never_correct", ()))
    kept = air | np.isin(network, list(never))              # these reports stay as they are, value and error
    info["stations"] = {str(k): int(len(np.unique(station[network == k]))) for k in np.unique(network)}

    table: Mapping[str, Any] = {}
    if settings["correct"] == "table":
        table = read_station_offsets(table_files)
        if not table or t0_epoch is None:
            raise ValueError("observations.station_networks.correct is 'table', and the aux folder has no station_offsets_*.csv")
        info["table"] = {"files": [str(p) for p in table_files], "stations_in_table": len(table),
                         "stations_found": int(sum(1 for x in np.unique(station[~kept]) if str(x) in table))}
    if settings["correct"] != "none":
        if any(getattr(s, "bg_t_outer", None) is None or getattr(s, "bg_qv_outer", None) is None for s in live):
            info["not_corrected"] = "the forecast's own 2 m values at the stations are missing"
        else:
            la, lo = np.radians(np.asarray(geom.lat_deg, dtype=np.float64)[cell]), np.radians(np.asarray(geom.lon_deg, dtype=np.float64)[cell])
            xyz = _EARTH_KM * np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
            info["offsets"] = {}
            for key, obs, valid, bg in (("t", "t_obs", "valid_t", "bg_t_outer"), ("qv", "qv_obs", "valid_qv", "bg_qv_outer")):
                y = np.concatenate([host(getattr(s, obs)).astype(np.float64) for s in live])
                dep = np.where(np.concatenate([host(getattr(s, valid)) for s in live]) > 0,
                               y - np.concatenate([host(getattr(s, bg)).astype(np.float64) for s in live]), np.nan)
                off = network_offsets(station, network, xyz, dep, radius_km=settings["radius_km"],
                                      min_stations=settings["min_stations"], limit=_LIMIT[key],
                                      min_airports=settings.get("min_airports", 10), never=never)
                shift = np.zeros(len(y))
                for name, o in off.items():
                    if o["offset"] is not None:
                        shift[network == name] = o["offset"]
                if table:
                    own = _table_offsets(station, table, float(t0_epoch) / 3600.0 % 24.0, 1 if key == "t" else 2)
                    shift = np.where(np.isfinite(own) & ~kept, np.clip(own, -_LIMIT[key], _LIMIT[key]), shift)
                for s, v in zip(live, split(y - shift)):
                    setattr(s, obs, cp.asarray(v.astype(np.float32)))
                info["offsets"][key] = off

    factor = np.where(kept, 1.0, 1.0 / settings["error_factor"] ** 2)
    for name in ("valid_t", "valid_qv", "valid_uv"):
        w = np.concatenate([host(getattr(s, name)).astype(np.float64) for s in live])
        for s, v in zip(live, split(w * factor)):
            setattr(s, name, cp.asarray(v.astype(np.float32)))
        info.setdefault("weight", {})[name] = {"airports": float((w * factor)[air].sum()), "others": float((w * factor)[~air].sum())}
    return info
