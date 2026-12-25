# SPDX-License-Identifier: Apache-2.0
"""The rain that fell, as the judge of a question about rain: NOAA's MRMS radar and gauge rain (hourly, 0.01 degree).

An analysis carries no rain, so a question whose test is an error in the rain is judged by this.  Two parts:

* ``main``, a processor step run before any forecast: the hours through woof's own observation door, checked over the asked
  place and summed on the source's own pixels (``rain.npz``, and ``rain.json`` naming every file read with its sha256);
* :func:`frame`: those pixels averaged over each cell of the mesh the forecasts ran on, so a forecast's rain and the rain that
  fell are means over the same cells.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from . import investigate_measure as M

SOURCE = "mrms"
WORDS = "MRMS radar and gauge rain"
#: the area read: the MRMS mosaic of the contiguous United States, as the run scorer crops it
BOX = {"south": 22.0, "north": 50.0, "west": -125.0, "east": -66.0}
WHERE = "the contiguous United States (22N to 50N, 125W to 66W)"
#: the second pass holds more gauges and is out about two hours after its hour, the first after one
PRODUCTS = {"MultiSensor_QPE_01H_Pass2_00.00": "pass 2", "MultiSensor_QPE_01H_Pass1_00.00": "pass 1"}
#: the mosaic's own index of how well its radars see a pixel, 0 to 1, read at the end of every hour; 0 or none: no radar sees it.
#: THE BREAKAGE THIS PREVENTS: where radars see poorly NOAA fills the rain from gauges and from a short HRRR and RAP forecast.  The
#: product reads "known" 550 km out over the Atlantic, where it is a model's rain, and a forecast would be judged by another forecast.
SEEN = "RadarQualityIndex_00.00"
#: hours behind the clock at which an hour's rain is taken to be out
POSTED_H = 3.0
#: the share of the asked place's pixels that must hold every hour.  THE BREAKAGE THIS PREVENTS: an hour the mosaic lacks over half
#: the place would be counted there as no rain, and every forecast would look too wet.
PLACE_HELD = 0.95
#: the share of a cell's own area its pixels must cover for the cell to have a value (cells over the edge of the mosaic)
CELL_HELD = 0.5


class NoRain(RuntimeError):
    """The rain that fell cannot be read for this place or hour."""


def outside(region: Mapping[str, Any]) -> str:
    """Why this place cannot be judged by the radar's rain ("" when it can): no place named, or not wholly inside the mosaic."""
    if "circle" in region:
        c = region["circle"]
        half_lat = float(c["radius_km"]) / 111.2
        top = min(89.0, abs(float(c["lat"])) + half_lat)
        half_lon = half_lat / max(math.cos(math.radians(top)), 0.02)
        south, north = float(c["lat"]) - half_lat, float(c["lat"]) + half_lat
        west, east = float(M.wrap180(float(c["lon"]))) - half_lon, float(M.wrap180(float(c["lon"]))) + half_lon
        said = f"the circle of {float(c['radius_km']):g} km about {float(c['lat']):g}, {float(c['lon']):g}"
    elif "box" in region:
        b = region["box"]
        south, north, west = float(b["south"]), float(b["north"]), float(M.wrap180(float(b["west"])))
        east = west + ((float(b["east"]) - float(b["west"])) % 360.0 or 360.0)
        said = f"the box {south:g} to {north:g} north, {west:g} to {east:g} east"
    else:
        return f"it names no place, and the rain that fell is read over a named place in {WHERE}"
    if south >= BOX["south"] and north <= BOX["north"] and west >= BOX["west"] and east <= BOX["east"]:
        return ""
    return f"{said} is not wholly inside {WHERE}, where the rain that fell is read from radar and gauges"


def argv(step: Mapping[str, Any], work: Path | str, python: str | None = None) -> list[str]:
    """The command of this step (a receipt, and what ``step_truth`` runs)."""
    return [python or sys.executable, "-m", "woof.hex.hillclimb.investigate_rain", "--valid", step["cycle"], "--hours", f"{step['hours']:g}",
            "--place", json.dumps(step["region"], sort_keys=True), "--out", str(work)]


def fetch_hour(when: datetime, folder: Path, *, timeout: float = 300.0) -> dict:
    """One hour's rain ending at ``when`` on the mosaic's pixels: {"lat", "lon" (one line each), "rain", "held", "row"}."""
    from woof.obs.obspack import read_pack
    from woof.verification_visuals import fetch_radar
    asked, box = {"valid_time": f"{when:%Y-%m-%dT%H}:00:00Z"}, (BOX["west"], BOX["south"], BOX["east"], BOX["north"])
    target = folder / f"{when:%Y%m%dT%H}-seen"
    try:
        pack = read_pack(fetch_radar(asked, {"product": SEEN, "key": "radar_quality_index"}, box, target, timeout=timeout)["path"])
        seen = pack.array("valid").astype(bool) & (pack.array("values") > 0.0)
        saw = pack.meta.get("provenance") or {}
    except (RuntimeError, OSError, ValueError, KeyError) as e:
        raise NoRain(f"what the radars saw at {when:%Y-%m-%d %HZ} cannot be read ({str(e)[-200:]})") from None
    finally:
        shutil.rmtree(target, ignore_errors=True)
    failed = []
    for product, name in PRODUCTS.items():
        target = folder / f"{when:%Y%m%dT%H}-{name.replace(' ', '')}"
        try:
            got = fetch_radar(asked, {"product": product, "key": "precipitation_1h"}, box, target, timeout=timeout)
            pack, grid = read_pack(got["path"]), read_pack(got["grid_path"])
            if pack.meta.get("accumulation_seconds") != 3600 or pack.meta.get("units") != "mm" or \
                    not str(pack.meta.get("valid_time", "")).startswith(f"{when:%Y-%m-%dT%H}:00"):
                raise NoRain(f"the file read holds {pack.meta.get('accumulation_seconds')} s of rain in {pack.meta.get('units')} "
                             f"to {pack.meta.get('valid_time')}")
            lat, lon = grid.array("latitude"), grid.array("longitude")
            if not (np.allclose(lat, lat[:, :1], atol=1e-6) and np.allclose(lon, lon[:1], atol=1e-6)):
                raise NoRain("its grid is not a regular one")
            held = pack.array("valid").astype(bool) & seen
            came = pack.meta.get("provenance") or {}
            return {"lat": lat[:, 0].copy(), "lon": lon[0].copy(), "rain": np.where(held, pack.array("values"), 0.0).astype(np.float32), "held": held,
                    "row": {"hour": f"{when:%Y-%m-%dT%H}", "product": product, "pass": name, "sha256": came.get("sha256"), "file": Path(str(came.get("uri", ""))).name,
                            "seen": {"product": SEEN, "sha256": saw.get("sha256"), "file": Path(str(saw.get("uri", ""))).name}}}
        except (RuntimeError, OSError, ValueError, KeyError) as e:
            failed.append(f"{name}: {str(e)[-200:]}")
        finally:
            shutil.rmtree(target, ignore_errors=True)
    raise NoRain(f"no MRMS rain for the hour to {when:%Y-%m-%d %HZ} ({'; '.join(failed)})")


def held_over(path: Path, region: Mapping[str, Any]) -> float:
    """The share of the place's pixels that hold every hour of the sum."""
    with np.load(path) as z:
        lat, lon, held = z["lat"], z["lon"], z["held"]
    yy, xx = np.meshgrid(lat, lon, indexing="ij")
    inside = M.in_region(yy, xx, region)
    return float(held[inside].mean()) if inside.any() else 0.0


def holds(path: Path, region: Mapping[str, Any]) -> bool:
    return path.is_file() and not outside(region) and held_over(path, region) >= PLACE_HELD


def collect(valid: datetime, hours: int, out: Path, *, fetch=fetch_hour, workers: int = 4) -> Path:
    """``hours`` hours of rain to ``valid``, summed on the pixels that hold every one of them."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "rain.npz"
    if path.is_file():
        return path
    whens = [valid - timedelta(hours=h) for h in range(hours - 1, -1, -1)]
    total, held, axes, rows = None, None, None, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for got in pool.map(lambda when: fetch(when, out / "hours"), whens):
            if total is None:
                total, held, axes = got["rain"].astype(np.float64), got["held"].copy(), (got["lat"], got["lon"])
            elif not (np.array_equal(axes[0], got["lat"]) and np.array_equal(axes[1], got["lon"])):
                raise NoRain(f"the hour to {got['row']['hour']}Z is on another grid than the hours before it")
            else:
                total += got["rain"]
                held &= got["held"]
            rows.append(got["row"])
    shutil.rmtree(out / "hours", ignore_errors=True)
    part = out / f"rain.{os.getpid()}.part.npz"
    np.savez_compressed(part, lat=axes[0], lon=axes[1], rain=total.astype(np.float32), held=held, hours=np.int64(hours))
    (out / "rain.json").write_text(json.dumps({"schema": "gpuwm-hex.investigate.rain.v1", "source": WORDS, "valid": f"{valid:%Y-%m-%dT%H}",
                                               "hours": hours, "box": BOX, "units": "mm", "files": rows}, indent=1) + "\n", encoding="utf-8")
    os.replace(part, path)
    return path


def on_cells(path: Path, lat, lon, area) -> np.ndarray:
    """The pixels' mean over each cell (mm), nearest cell by nearest cell; not-a-number where they cover less than half of it."""
    from scipy.spatial import cKDTree
    with np.load(path) as z:
        plat, plon, rain, held = z["lat"], z["lon"], z["rain"], z["held"]
    lat, lon, area = np.asarray(lat, float), M.wrap180(np.asarray(lon, float)), np.asarray(area, float)
    near = np.nonzero((lat > plat.min() - 6.0) & (lat < plat.max() + 6.0) & (lon > plon.min() - 9.0) & (lon < plon.max() + 9.0))[0]
    out = np.full(lat.size, np.nan)
    if near.size == 0:
        return out
    tree = cKDTree(M.unit_xyz(lat[near], lon[near]))
    weight, wet = np.zeros(near.size), np.zeros(near.size)
    dy, dx = math.radians(abs(float(plat[1] - plat[0]))), math.radians(abs(float(plon[1] - plon[0])))
    for rows in np.array_split(np.arange(plat.size), max(1, plat.size // 350)):
        yy, xx = np.meshgrid(plat[rows], plon, indexing="ij")
        _, cell = tree.query(M.unit_xyz(yy.ravel(), xx.ravel()), workers=-1)
        size = np.where(held[rows].ravel(), np.cos(np.radians(yy.ravel())) * dy * dx, 0.0)      # steradians
        weight += np.bincount(cell, size, near.size)
        wet += np.bincount(cell, size * rain[rows].ravel(), near.size)
    enough = weight >= CELL_HELD * area[near] / area.sum() * 4.0 * math.pi
    out[near[enough]] = wet[enough] / weight[enough]
    return out


def frame(path: Path | str, like: M.Frame) -> M.Frame:
    """The rain that fell as a frame on ``like``'s mesh (a global one); it holds rain and nothing else."""
    none = np.full(like.lat.size, np.nan)
    return M.Frame(path=Path(path), valid=like.valid, lat=like.lat, lon=like.lon, area=like.area, neighbours=like.neighbours,
                   psfc_hpa=none, mslp_hpa=none, rain_mm=on_cells(Path(path), like.lat, like.lon, like.area), kind="rain", terrain_m=like.terrain_m)


def main(args: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m woof.hex.hillclimb.investigate_rain",
                                 description="The rain that fell over a place, from NOAA's MRMS radar and gauge files, summed over the hours to a time.")
    ap.add_argument("--valid", required=True, help="the hour the sum ends at, YYYY-MM-DDTHH (UTC)")
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--place", required=True, help='{"circle": {"lat", "lon", "radius_km"}} or {"box": {"south", "north", "west", "east"}}')
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(args)
    region = json.loads(a.place)
    try:
        why = outside(region)
        if why:
            raise NoRain(why)
        if a.hours < 1 or a.hours != int(a.hours):
            raise NoRain(f"rain is read in whole hours, not {a.hours:g}")
        path = collect(datetime.strptime(a.valid, "%Y-%m-%dT%H"), int(a.hours), a.out)
        share = held_over(path, region)
        if share < PLACE_HELD:
            raise NoRain(f"radars saw only {100 * share:.0f} % of the place in every hour ({100 * PLACE_HELD:.0f} % is needed); elsewhere the "
                         "mosaic's rain comes from gauges alone or from a model's forecast")
    except NoRain as e:
        print(f"the rain that fell cannot be read: {e}. Error: no forecast was run for this question.", flush=True)
        return 3
    print(f"{a.hours:g} h of {WORDS} to {a.valid}Z; radars saw {100 * share:.1f} % of the place in every hour: {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
