"""The low-level water vapour of a start, from HRRR's analysis where HRRR covers the domain.

THE DEFECT (item 33 of the 20 Dec 2026 list; the RUC-EVAPORATION-2026-12-20 result).  A GFS or ECMWF
start carried its own model's water vapour near the ground.  At the 13 Pensacola stations on 19 Dec 2026 the
driving models' own 2 m dew point stood 1.7 F (GFS) and 2.0 F (ECMWF) above the observations and HRRR's 0.2 F below,
and a run from the GFS start, with HRRR's soil and HRRR's land settings, still had its afternoon dew point 4.7 F too
high; the same run from HRRR's own start was 0.1 F off.  The soil came from HRRR already
(:mod:`woof.ingest.land_state`); the air above it did not.

THE RULE, read from ``woof/data/start-air.v1.json`` (a donor is a table row, never a code path).  Where a donor's
analysis covers the domain at the start hour, the start's water vapour in the lowest part of each column becomes the
donor's own:

1. The donor's specific humidity at 2 m (at its surface pressure) and on its pressure levels above its own ground
   (levels at or below its surface are its extrapolation and are not read) is mapped bilinearly to each column and
   interpolated in log pressure to the start's own pressures; a start level below the donor's ground takes the
   donor's 2 m value.  Specific humidity becomes a mixing ratio, ``r = q / (1 - q)``.
2. The weight is the product of three factors: ``smoothstep((d - margin_km) / taper_km)`` with ``d`` the distance in
   from the donor grid's edge; 0 in the domain's ``spec_bdy_width`` relaxation rows, rising as a smoothstep over the
   next ``edge_rows`` rows (the start meets its boundary source where the boundaries act, as in
   :mod:`woof.initial_blend`); and 1 up to ``depth_hpa[0]`` above the start's surface, falling as a smoothstep to 0
   at ``depth_hpa[1]``.
3. ``qv = qv + w (r_donor - qv)``, held at or below saturation at the start's own temperature and pressure (or at
   the start's own value where that was higher).  The start's 2 m mixing ratio takes the donor's 2 m value with the
   same horizontal weight.
4. Pressure and dry column mass stay; each layer whose vapour changed is thickened by the ratio of its new to old
   ``1 + (Rv/Rd) qv`` (theta held), accumulated up the column into the geopotential -- the rebalance
   :meth:`woof.ingest.init_perturbation.InitialStatePerturbation.apply_to_state` makes at held pressure.

Experimental and off by default in 3.0.20: only ``WOOF_START_AIR=on`` turns it on (the evidence is two starts, one
of them worse after its first hours).  A start whose source is the donor's own model (HRRR, RRFS, RAP) is left as it
is, and so is every start under strict numerics (``GPUWM_WRF_EXACT=1``, the byte-for-byte reference).  A donor that cannot
be fetched or decoded leaves the source's own vapour for that run and says so on stderr; it never stops a
preparation, as the soil donor does not.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Mapping

import numpy as np

_TABLE = Path(__file__).resolve().parent.parent / "data" / "start-air.v1.json"
_SCHEMA = "gpuwm-start-air-v1"
#: Rv / Rd as WRF holds it (woof.core.constants.RVOVRD).
_EPS = 0.622


def load_rows(path: Path | None = None) -> dict:
    doc = json.loads((path or _TABLE).read_text(encoding="utf-8"))
    if doc.get("schema") != _SCHEMA or not isinstance(doc.get("donors"), list):
        raise ValueError(f"{(path or _TABLE).name}: schema must be {_SCHEMA} with a donors list")
    for row in doc["donors"]:
        depth = row.get("depth_hpa")
        if (not isinstance(depth, list) or len(depth) != 2 or not 0 < depth[0] < depth[1]
                or not row.get("taper_km", 0) > 0 or row.get("margin_km", -1) < 0
                or type(row.get("edge_rows")) is not int or row["edge_rows"] < 0
                or not row.get("own_sources") or not row.get("records")):
            raise ValueError(f"{_TABLE.name}: donor {row.get('id')!r} needs depth_hpa [full, zero], taper_km > 0, "
                             "margin_km >= 0, edge_rows >= 0, own_sources and records")
    return doc


def _note(message: str, *, warning: bool = False) -> None:
    print(("warning: " if warning else "note: ") + "start air: " + message, file=sys.stderr, flush=True)


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _host(value) -> np.ndarray:
    get = getattr(value, "get", None)
    if callable(get) and type(value).__module__.startswith("cupy"):
        value = get()
    return np.asarray(value)


def _write(target, values: np.ndarray, cells: np.ndarray) -> None:
    """``target[cells] = values[cells]`` on a host or device array, in the target's dtype."""
    if not cells.any():
        return
    if type(target).__module__.startswith("cupy"):
        import cupy as cp
        target[cp.asarray(cells)] = cp.asarray(values[cells].astype(target.dtype))
    else:
        target[cells] = values[cells].astype(target.dtype)


def _source_key(source) -> str:
    return str(source or "").strip().lower()


def _strict() -> bool:
    """Strict numerics (the proof mode, GPUWM_WRF_EXACT included), read without fixing the process's mode."""
    from woof import numerics
    return numerics.peek() == "strict" or os.environ.get("GPUWM_WRF_EXACT", "0") == "1"


def _asked() -> bool:
    """Whether the run asked for the experimental correction (``WOOF_START_AIR=on``)."""
    return os.environ.get("WOOF_START_AIR", "").strip().lower() in ("on", "1", "true", "yes")


def _disabled_reason(row, source) -> str | None:
    if not _asked():
        return "off: experimental, WOOF_START_AIR=on takes HRRR's low-level vapour"
    if _strict():
        return "strict numerics: the start is the source's own, byte for byte"
    key = _source_key(source)
    if any(key == own or key.startswith(own + "-") or key.startswith(own + "_") for own in row["own_sources"]):
        return f"the start is {source}'s, the donor's own model"
    return None


def _cache_root(cache_dir=None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    explicit = os.environ.get("WOOF_LAND_STATE_CACHE")
    if explicit:
        return Path(explicit)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "woof" / "land-state"


def _complete_grib(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 8:
        return False
    with path.open("rb") as stream:
        head = stream.read(4)
        stream.seek(-4, os.SEEK_END)
        return head == b"GRIB" and stream.read(4) == b"7777"


def _fetch(row, cycle: datetime, root: Path) -> Path:
    """The donor's records at ``cycle``."""
    return fetch_records(row, cycle, root, [(record["variable"], record["level"]) for record in row["records"]],
                         "air.grib2")


def fetch_records(row, cycle: datetime, root: Path, wanted, name: str) -> Path:
    """The ``(variable, level)`` records ``wanted`` of a table row's file at ``cycle``, by byte ranges through its NOAA
    index, kept as ``name`` in the cache."""
    from tools import download_hrrr_native_subset as transport

    url = row["transport"]["url"].format(cycle=cycle)
    folder = root / row["id"] / f"{cycle:%Y%m%d%H}"
    destination = folder / name
    if _complete_grib(destination):
        return destination
    folder.mkdir(parents=True, exist_ok=True)
    headers = transport._head(url)
    size = int(headers["content-length"])
    payload, _ = transport._request_bytes(url + row["transport"]["index_suffix"])
    rows = transport._parse_index(payload, size)
    found = {key: [] for key in wanted}
    for index, entry in enumerate(rows):
        key = (entry.variable, entry.level)
        if key in found:
            found[key].append(index)
    bad = {f"{v}:{lev}": len(hits) for (v, lev), hits in found.items() if len(hits) != 1}
    if bad:
        raise ValueError(f"{row['id']}: the analysis index does not hold each record once: {bad}")
    selected = tuple(sorted(hits[0] for hits in found.values()))
    ranges = transport._coalesce(rows, selected, size)
    staging = Path(tempfile.mkdtemp(prefix=".start-air-", dir=folder))
    try:
        parts = []
        for number, byte_range in enumerate(ranges):
            part = staging / f"{number:04d}.part"
            transport._download_range(url, byte_range, part, 5)
            parts.append(part)
        assembled = staging / name
        with assembled.open("xb") as output:
            for part in parts:
                with part.open("rb") as stream:
                    shutil.copyfileobj(stream, output, 8 * 1024 * 1024)
        if not _complete_grib(assembled):
            raise ValueError(f"{row['id']}: the assembled records are not a complete GRIB2 stream")
        os.replace(assembled, destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return destination


def _decode(row, path: Path):
    """``(specific humidity on pressure levels (L, ny, nx), their pressures Pa (L,), 2 m specific humidity, surface
    pressure Pa, Lambert projection)``."""
    from woof.grib2_stack import stack_grib2

    spec = row["grib2"]
    selectors = []
    for key in ("isobaric_humidity", "humidity_2m", "surface_pressure"):
        item = spec[key]
        selectors.append(dict(key=key, discipline=item["discipline"], category=item["category"],
                              parameter=item["parameter"], constituent_type=None, aerosol_type=None,
                              level_type=item["level_type"], levels=None))
    scratch = Path(tempfile.mkdtemp(prefix=".start-air-", dir=path.parent))
    try:
        fields = {field.key: field for field in stack_grib2(path, selectors, scratch / "decoded")}
        iso = fields["isobaric_humidity"]
        if iso.projection is None:
            raise ValueError(f"donor {row['id']}: expected a Lambert grid")
        levels = np.asarray(iso.levels, dtype=np.float64)
        if levels.max() < 2000.0:      # hPa, not Pa
            levels = levels * 100.0
        order = np.argsort(-levels)    # surface first
        humidity = np.array(iso.array, dtype=np.float64)[order]
        q2 = np.array(fields["humidity_2m"].array, dtype=np.float64).reshape(humidity.shape[1:])
        psfc = np.array(fields["surface_pressure"].array, dtype=np.float64).reshape(humidity.shape[1:])
        projection = dict(iso.projection)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return humidity, levels[order], q2, psfc, projection


def _bilinear(values: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``values`` (..., ny, nx) at zero-based fractional indices; NaN outside the grid."""
    ny, nx = values.shape[-2:]
    inside = (x >= 0.0) & (x <= nx - 1) & (y >= 0.0) & (y <= ny - 1)
    xs = np.clip(np.where(inside, x, 0.0), 0.0, nx - 1.000001)
    ys = np.clip(np.where(inside, y, 0.0), 0.0, ny - 1.000001)
    i0 = np.floor(xs).astype(np.int64)
    j0 = np.floor(ys).astype(np.int64)
    fx = xs - i0
    fy = ys - j0
    out = (values[..., j0, i0] * (1 - fx) * (1 - fy) + values[..., j0, i0 + 1] * fx * (1 - fy)
           + values[..., j0 + 1, i0] * (1 - fx) * fy + values[..., j0 + 1, i0 + 1] * fx * fy)
    return np.where(inside, out, np.nan)


def _smoothstep(t):
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def horizontal_weight(row, x, y, donor_shape, donor_dx_m, map_factor, *, ny: int, nx: int,
                      spec_bdy_width: int) -> np.ndarray:
    """The donor's horizontal weight on the start's mass points (float64, ``(ny, nx)``)."""
    from woof.initial_blend import edge_factor

    dny, dnx = donor_shape
    cells = np.minimum(np.minimum(x, dnx - 1 - x), np.minimum(y, dny - 1 - y))
    distance = cells * (float(donor_dx_m) / 1000.0) / np.asarray(map_factor, dtype=np.float64)
    distance = np.where(np.isfinite(distance), distance, -np.inf)
    inside = _smoothstep((distance - float(row["margin_km"])) / float(row["taper_km"]))
    return inside * edge_factor(ny, nx, int(spec_bdy_width), int(row["edge_rows"]))


def donor_mixing_ratio(target_pressure, humidity, levels_pa, q2, psfc) -> np.ndarray:
    """The donor's vapour mixing ratio at each target pressure (``(nk, ny, nx)``, NaN above its top level).

    The donor column is its 2 m value at its surface pressure, then each pressure level above its ground (a level
    within 5 hPa of the surface or below it is its own extrapolation and is skipped), in log pressure; a target
    pressure at or below the donor's ground takes the 2 m value."""
    pt = np.asarray(target_pressure, dtype=np.float64)
    out = np.full(pt.shape, np.nan)
    below = pt >= psfc[None]
    out = np.where(below, q2[None], out)
    lower_p = np.broadcast_to(psfc, pt.shape[1:]).astype(np.float64).copy()
    lower_q = np.broadcast_to(q2, pt.shape[1:]).astype(np.float64).copy()
    for level, p_level in enumerate(levels_pa):
        valid = p_level < psfc - 500.0                      # (ny, nx): this level is above the donor's ground
        q_level = humidity[level]
        between = (~np.isfinite(out)) & valid[None] & (pt <= lower_p[None]) & (pt > p_level)
        if between.any():
            span = np.log(lower_p) - np.log(p_level)
            frac = (np.log(lower_p)[None] - np.log(pt)) / np.where(span > 0, span, 1.0)[None]
            value = lower_q[None] + frac * (q_level[None] - lower_q[None])
            out = np.where(between, value, out)
        exact = (~np.isfinite(out)) & valid[None] & (pt == p_level)
        out = np.where(exact, q_level[None], out)
        lower_p = np.where(valid, p_level, lower_p)
        lower_q = np.where(valid, q_level, lower_q)
    q = np.clip(out, 0.0, 0.2)
    return np.where(np.isfinite(out), q / (1.0 - q), np.nan)


def saturation_mixing_ratio(temperature_k, pressure_pa) -> np.ndarray:
    """Over liquid water (Bolton 1980, the form WRF's real.exe uses for RH)."""
    t = np.asarray(temperature_k, dtype=np.float64)
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    es = np.minimum(es, 0.5 * np.asarray(pressure_pa, dtype=np.float64))
    return _EPS * es / (pressure_pa - es)


def blend_column_vapour(state, *, total_pressure, surface_pressure, donor_r, weight_h, depth_hpa):
    """Write the blended vapour into ``state`` (qv, thp under theta_m, php rebalanced at held pressure).

    Returns ``(new qv (host float64), changed mask)``."""
    from woof.core import constants as c

    def profile(value):
        value = _host(value).astype(np.float64)
        return value[:, None, None] if value.ndim == 1 else value

    qv_old = _host(state.qv).astype(np.float64)
    nk = donor_r.shape[0]
    p = np.asarray(total_pressure, dtype=np.float64)
    depth = (np.asarray(surface_pressure, dtype=np.float64)[None] - p[:nk]) / 100.0
    full, zero = float(depth_hpa[0]), float(depth_hpa[1])
    weight_v = 1.0 - _smoothstep((depth - full) / (zero - full))
    weight = weight_h[None] * weight_v
    weight = np.where(np.isfinite(donor_r), weight, 0.0)
    thb = profile(state.thb)
    thp = _host(state.thp).astype(np.float64)
    use_theta_m = int(getattr(state, "use_theta_m", 0))
    theta_store = thb + thp
    theta = theta_store / (1.0 + c.RVOVRD * qv_old) if use_theta_m else theta_store
    temperature = theta[:nk] * (p[:nk] / 1.0e5) ** (c.RD / c.CP)
    qsat = saturation_mixing_ratio(temperature, p[:nk])
    low = qv_old[:nk]
    target = np.where(np.isfinite(donor_r), donor_r, low)
    blended = low + weight * (target - low)
    blended = np.minimum(blended, np.maximum(qsat, low))
    blended = np.maximum(blended, 0.0)
    qv_new = qv_old.copy()
    qv_new[:nk] = np.where(weight > 0.0, blended, low)
    # Stored as float32: only cells whose float32 value moves count as changed.
    changed = qv_new.astype(np.float32) != qv_old.astype(np.float32)
    if not changed.any():
        return qv_new, changed
    qv_new = np.where(changed, qv_new.astype(np.float32).astype(np.float64), qv_old)
    ratio = (1.0 + c.RVOVRD * qv_new) / (1.0 + c.RVOVRD * qv_old)
    php = _host(state.php).astype(np.float64)
    full_phi = profile(state.phb) + php
    thickness = full_phi[1:] - full_phi[:-1]
    resid = getattr(state, "dphb_resid", None)
    if resid is not None:
        thickness = thickness + profile(resid)
    rise = np.zeros_like(php)
    np.cumsum(thickness * (ratio - 1.0), axis=0, out=rise[1:])
    _write(state.php, php + rise, rise != 0.0)
    if use_theta_m:
        _write(state.thp, theta * (1.0 + c.RVOVRD * qv_new) - thb, changed)
        if getattr(state, "thp0", None) is not None:
            state.thp0[...] = state.thp
    _write(state.qv, qv_new, changed)
    return qv_new, changed


def correct_start_air(result, *, grid, valid_time: datetime, source, spec_bdy_width: int, cache_dir=None,
                      rows: Mapping | None = None, fetch=None, decode=None):
    """The start ``result`` (a :class:`woof.ingest.real.RealInitResult`) with its low-level vapour from a covering
    donor's analysis, and the receipt.  The state's arrays are written in place; the result is a copy with its 2 m
    mixing ratio replaced.  ``fetch``/``decode`` are for tests."""
    import dataclasses

    from woof.ingest.land_state import _donor_grid

    doc = rows if rows is not None else load_rows()
    start = _utc(valid_time)
    reasons = []
    for row in doc["donors"]:
        reason = _disabled_reason(row, source)
        if reason is None and start < datetime.fromisoformat(row["valid_from"].replace("Z", "+00:00")):
            reason = f"start {start:%Y-%m-%d %H}Z is before the donor archive ({row['valid_from']})"
        if reason is None and (start.minute or start.second or start.microsecond):
            reason = f"start {start:%H:%M:%S}Z is not on an analysis hour"
        latitude = longitude = None
        if reason is None:
            try:
                latitude, longitude = (np.asarray(a, dtype=np.float64) for a in grid.latlon_mass())
            except Exception as error:  # a grid with no geography: said, and the source's vapour kept
                reasons.append(f"{row['id']}: the domain's latitudes cannot be read ({type(error).__name__}: {error})")
                _note(f"donor {row['id']} not applied: the domain's latitudes cannot be read "
                      f"({type(error).__name__}: {error}); the start keeps its source's own low-level water vapour",
                      warning=True)
                continue
            box = row["coverage_box"]
            lon = ((longitude + 180.0) % 360.0) - 180.0
            if not ((latitude >= box["lat"][0]) & (latitude <= box["lat"][1])
                    & (lon >= box["lon"][0]) & (lon <= box["lon"][1])).any():
                reason = "the domain lies outside the donor's coverage"
        if reason is not None:
            reasons.append(f"{row['id']}: {reason}")
            continue
        try:
            path = (fetch or _fetch)(row, start.replace(tzinfo=None), _cache_root(cache_dir))
            humidity, levels, q2, psfc, projection = (decode or _decode)(row, path)
            donor = _donor_grid(projection, row["grib2"]["earth_radius_m"])
            x, y = donor.latlon_to_ij(latitude, longitude)
            x = np.asarray(x, dtype=np.float64) - 1.0
            y = np.asarray(y, dtype=np.float64) - 1.0
            ny, nx = latitude.shape
            weight_h = horizontal_weight(row, x, y, psfc.shape, float(donor.dx), donor.map_factor(latitude),
                                         ny=ny, nx=nx, spec_bdy_width=spec_bdy_width)
            if not (weight_h > 0.0).any():
                reasons.append(f"{row['id']}: its grid reaches no cell of this domain past the relaxation rows")
                continue
            total_pressure = np.asarray(_host(result.total_pressure), dtype=np.float64)
            surface_pressure = np.asarray(_host(result.surface_pressure), dtype=np.float64)
            # Levels within reach of the depth anywhere in the domain.
            reach = (surface_pressure[None] - total_pressure) / 100.0 < float(row["depth_hpa"][1])
            nk = int(np.max(np.nonzero(reach.any(axis=(1, 2)))[0])) + 1 if reach.any() else 0
            if nk == 0:
                reasons.append(f"{row['id']}: no level of this domain lies within {row['depth_hpa'][1]} hPa "
                               "of the ground")
                continue
            d_humidity = _bilinear(humidity, x, y)
            d_q2 = _bilinear(q2, x, y)
            d_psfc = _bilinear(psfc, x, y)
            d_q2 = np.where(np.isfinite(d_q2), d_q2, 0.0)
            d_psfc = np.where(np.isfinite(d_psfc), d_psfc, 1.0e5)
            d_humidity = np.where(np.isfinite(d_humidity), d_humidity, 0.0)
            donor_r = donor_mixing_ratio(total_pressure[:nk], d_humidity, levels, d_q2, d_psfc)
            donor_r = np.where(weight_h[None] > 0.0, donor_r, np.nan)
            qv_before = _host(result.state.qv)[:nk].astype(np.float64)
            qv_new, changed = blend_column_vapour(
                result.state, total_pressure=total_pressure, surface_pressure=surface_pressure,
                donor_r=donor_r, weight_h=weight_h, depth_hpa=row["depth_hpa"])
        except Exception as error:  # a per-run fallback, loudly
            reasons.append(f"{row['id']}: {type(error).__name__}: {error}")
            _note(f"donor {row['id']} unavailable for this run ({type(error).__name__}: {error}); the start keeps "
                  "its source's own low-level water vapour", warning=True)
            continue
        q2_old = np.asarray(_host(result.surface_qv), dtype=np.float64)
        r2 = np.clip(d_q2, 0.0, 0.2) / (1.0 - np.clip(d_q2, 0.0, 0.2))
        q2_new = q2_old + weight_h * (r2 - q2_old)
        surface_qv = result.surface_qv
        if type(surface_qv).__module__.startswith("cupy"):
            import cupy as cp
            surface_qv = cp.asarray(q2_new.astype(np.float32)).astype(surface_qv.dtype)
        else:
            surface_qv = q2_new.astype(np.asarray(surface_qv).dtype)
        full = weight_h >= 1.0 - 1e-12
        lowest = changed[0]
        receipt = {
            "donor": row["id"], "cycle": f"{start:%Y-%m-%dT%H}Z", "grib": str(path),
            "depth_hpa": [float(v) for v in row["depth_hpa"]],
            "cells": int(weight_h.size), "cells_full_weight": int(np.count_nonzero(full)),
            "cells_with_weight": int(np.count_nonzero(weight_h > 0.0)),
            "levels_reached": nk, "vapour_cells_changed": int(np.count_nonzero(changed)),
            "lowest_level_mean_g_per_kg_before": round(float(qv_before[0][lowest].mean() * 1e3), 4)
            if lowest.any() else None,
            "lowest_level_mean_g_per_kg_after": round(float(qv_new[0][lowest].mean() * 1e3), 4)
            if lowest.any() else None,
            "q2_mean_g_per_kg_before": round(float(q2_old[full].mean() * 1e3), 4) if full.any() else None,
            "q2_mean_g_per_kg_after": round(float(q2_new[full].mean() * 1e3), 4) if full.any() else None,
        }
        _note(f"{row['id']} {start:%Y-%m-%d %H}Z (HRRR's analysis) on {receipt['cells_with_weight']} of "
              f"{receipt['cells']} column(s), the lowest {row['depth_hpa'][0]:g} hPa in full; 2 m mixing ratio "
              f"mean {receipt['q2_mean_g_per_kg_before']} -> {receipt['q2_mean_g_per_kg_after']} g/kg where it "
              "weighs fully (woof/data/start-air.v1.json)")
        return dataclasses.replace(result, surface_qv=surface_qv), receipt
    receipt = {"donor": "none: " + "; ".join(reasons)}
    if reasons and not any("strict numerics" in r or "WOOF_START_AIR" in r or "own model" in r
                           or "outside the donor" in r for r in reasons):
        _note(receipt["donor"])
    return result, receipt


def correct_route_start(result, *, grid, cfg, valid_time: datetime, source):
    """:func:`correct_start_air` with the domain's relaxation width from its configuration: ``(result, receipt)``."""
    return correct_start_air(result, grid=grid, valid_time=valid_time, source=source,
                             spec_bdy_width=int(getattr(cfg, "spec_bdy_width", 5)))


__all__ = ["blend_column_vapour", "correct_route_start", "correct_start_air", "donor_mixing_ratio", "horizontal_weight", "load_rows",
           "saturation_mixing_ratio"]
