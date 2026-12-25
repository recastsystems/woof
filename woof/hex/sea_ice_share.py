# SPDX-License-Identifier: Apache-2.0
"""The open water between the floes, in a start whose source gives sea ice as yes or no.

HRRR runs with a share of ice in every cell and publishes a 0 or a 1. THE BREAKAGE THIS PREVENTS (HRRR Alaska, 20 Dec 2026
12Z): every one of 171,803 points of ice began as one closed sheet, where GFS's analysis of the same hour has 96 % on
average, under 90 % on a tenth of them and 50 to 80 % on a twentieth, along the edge of the pack. In deep cold a tenth of open
water gives the air more heat than the ice round it.

Each cell of whole ice takes GFS's share (ICEC of the newest cycle at or before the start, 0.25 degree, from NCEP's daily
ice analysis) from the points of sea round it. Where GFS has under 15 % or no sea the source's ice stays whole: the source
says where the ice is, and GFS how close it lies. The skin temperature of a cell is the mean of its ice and its water, so the
water's part goes in with it. The Great Lakes come after, from NOAA's lake analysis (``lake_analysis``).

Strict numerics and ``WOOF_HEX_SEA_ICE_SHARE=off`` leave it out. Without a line to NOAA the start says so and goes on.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

from .netcdf_lock import NETCDF

ENV = "WOOF_HEX_SEA_ICE_SHARE"
#: GFS's own least share of ice, and the freezing point of the sea (K) that the surface schemes take for the water of an ice cell.
LEAST, SEA_K = 0.15, 271.4
ADDRESS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{when:%Y%m%d}/{when:%H}/atmos/gfs.t{when:%H}z.pgrb2.0p25.f000"
RECORDS = (("LAND", "surface"), ("ICEC", "surface"))
CYCLES_BACK = 5


def yes_or_no(met) -> bool:
    """Whether the first guess has sea ice and every value of it is 0 or 1."""
    from .wps_intermediate import WpsIntermediateReader
    with WpsIntermediateReader(met) as reader:
        for field in reader.iter_fields(include={"SEAICE"}):
            share = np.asarray(field.values, dtype=np.float64)
            share = share[(share >= 0) & (share <= 1)]
            return bool((share == 1).any() and ((share == 0) | (share == 1)).all())
    return False


def fetch_share(start: datetime) -> tuple[Path, str]:
    """(GFS's ICEC and LAND as a first-guess file, the address) of the newest cycle at or before ``start``, kept in the cache."""
    import urllib.error
    from .assets import user_cache_home
    from .gfs_v17_rows.gefs import _get, select_ranges
    from .gfs_v17_start import engine_met_intermediate
    from importlib import resources
    folder, last = user_cache_home() / "sea-ice-share", None
    newest = start.replace(hour=start.hour // 6 * 6, minute=0, second=0, microsecond=0)
    for back in range(CYCLES_BACK):
        when = newest - timedelta(hours=6 * back)
        url, kept = ADDRESS.format(when=when), folder / f"gfs.{when:%Y%m%d%H}.met"
        if kept.is_file():
            return kept, url
        if os.environ.get("WOOF_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on"):
            last = OSError("WOOF_OFFLINE=1 forbids reading GFS's sea ice")
            continue
        try:
            spans = select_ranges(_get(url + ".idx").decode(), RECORDS)
        except urllib.error.HTTPError as error:
            if error.code not in (403, 404):  # not posted yet, or the archive's answer for a file it does not have
                raise
            last = error
            continue
        if len(spans) != len(RECORDS):
            raise ValueError(f"{url} lists {len(spans)} of the records {', '.join(name for name, _ in RECORDS)}")
        folder.mkdir(parents=True, exist_ok=True)
        grib, part = (folder / f".{when:%Y%m%d%H}.{os.getpid()}.{end}" for end in ("grib2", "met"))
        try:
            grib.write_bytes(b"".join(_get(url, span) for span in spans))
            with resources.as_file(resources.files("woof.hex") / "data" / "vtables" / "Vtable.NCEP-surface") as table:
                done = subprocess.run([str(engine_met_intermediate()), "--vtable", str(table), "--date", f"{when:%Y-%m-%d_%H}",
                                       "--map-source", "ncep-gfs", "--out", str(part), str(grib)], capture_output=True, text=True)
            if done.returncode:
                raise ValueError(f"the engine's GRIB decoder refused {url}: {done.stderr.strip()[-300:]}")
            os.replace(part, kept)
        finally:
            for file in (grib, part):
                file.unlink(missing_ok=True)
        return kept, url
    raise last


def share_at(met, latitude, longitude):
    """The share of ice at each place from the sea points round it, 0 where there are none."""
    from .snow_depth import at_cells
    from .wps_intermediate import WpsIntermediateReader
    with WpsIntermediateReader(met) as reader:
        found = {field.field: field for field in reader.iter_fields(include={"SEAICE", "LANDSEA"})}
    if set(found) != {"SEAICE", "LANDSEA"}:
        raise ValueError("GFS's file lacks the ice or the land")
    ice, land = found["SEAICE"], found["LANDSEA"]
    share = np.asarray(ice.values, dtype=np.float64)
    sea = (np.asarray(land.values) < 0.5) & (share >= 0) & (share <= 1)
    weight, total = at_cells((ice.projection, (ice.nx, ice.ny)), latitude, longitude, sea.astype(np.float64), np.where(sea, share, 0.0))
    return np.divide(total, weight, out=np.zeros_like(total), where=weight > 1e-6)


def place_share(out, met, start_time: str, *, fetch=fetch_share) -> dict[str, Any]:
    """Give the whole ice of the start ``out``, made from the first guess ``met``, GFS's share; the receipt."""
    from netCDF4 import Dataset
    from . import numerics
    record: dict[str, Any] = {"schema": "hex.sea-ice-share/v1", "applied": False}
    if numerics.is_strict():
        return {**record, "reason": "strict numerics: the source's own ice"}
    if os.environ.get(ENV, "").strip().lower() in ("off", "0", "no"):
        return {**record, "reason": f"{ENV} is off: the source's own ice"}
    names = ("landmask", "latCell", "lonCell", "xice", "skintemp")
    with NETCDF, Dataset(out) as data:
        data.set_auto_maskandscale(False)
        if missing := [name for name in names if name not in data.variables]:
            return {**record, "reason": f"the start has no {', '.join(missing)}"}
        land, lat, lon, ice, skin = (np.asarray(data[name][...]).reshape(-1) for name in names)
    whole = np.flatnonzero((land == 0) & (ice >= 0.995))
    if not whole.size:
        return {**record, "reason": "the start has no whole sea ice"}
    if not yes_or_no(met):
        return {**record, "reason": "the source gives a share of sea ice, or none"}
    start = datetime.strptime(start_time[:19].replace("T", "_"), "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc)
    try:
        file, url = fetch(start)
        share = share_at(file, np.degrees(lat[whole].astype(np.float64)), np.degrees(lon[whole].astype(np.float64)))
    except (OSError, ValueError) as error:
        why = f"GFS's share of sea ice could not be read: {error}"
        print(f"woof hex init: the sea ice stays one closed sheet, as its source gives it ({why})", file=sys.stderr)
        return {**record, "reason": why}
    parted = (share >= LEAST) & (share < 0.995)
    cells, share = whole[parted], share[parted]
    record.update(applied=True, address=url, cells_of_whole_ice=int(whole.size), cells_parted=int(cells.size),
                  mean_share=round(float((share.sum() + whole.size - cells.size) / whole.size), 4))
    if cells.size:
        mean = share * skin[cells] + (1.0 - share) * np.maximum(skin[cells], SEA_K)
        with NETCDF, Dataset(out, "r+") as data:
            data.set_auto_maskandscale(False)
            for name, value in (("xice", share), ("skintemp", mean), ("sst", np.full(share.shape, SEA_K))):
                if name in data.variables:
                    values = np.asarray(data[name][...])
                    values.reshape(-1)[cells] = value.astype(values.dtype)
                    data[name][...] = values
        print(f"woof hex init: open water between the sea ice from GFS: {cells.size:,} of {whole.size:,} cells of ice, "
              f"{100 * (1 - record['mean_share']):.1f} % of the ice's area", file=sys.stderr)
    return record
