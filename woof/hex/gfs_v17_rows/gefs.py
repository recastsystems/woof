"""GEFS members: the gfs_v17 start from one GEFS member's own files (contract GFS-V17-EVERY-SOURCE v1.1).

Each member (gec00, gep01 ... gep30) starts gfs_v17 from its own pgrb2a/pgrb2b pair.  The pair carries no surface
analysis file (no sfcanl), but at step 0 it does hold the member's own surface state on the 0.5 degree grid: skin
temperature, land and ice masks, ice concentration and thickness, snow water and depth, canopy water, roughness,
2 m temperature and humidity, and the four Noah soil layers (temperature, total and liquid moisture) on GFS's own
depths.  The init door decodes only part of that (the records its Vtable reads), so this row reads the rest raw from
the same two files by byte range and decodes it with the engine's own GRIB decoder.

The rule for what a member does not carry:

* GFS's fixed land fields, the NSST profile and the surface diagnostics come from the GFS surface analysis of the
  start time (the builder's GFS surface donor, as for every source);
* the sea-surface (NSST foundation) temperature is the member's skin over open water, the ice-surface temperature is
  the member's skin over ice (GEFS posts no separate SST or ice-surface temperature);
* the member's skin over open water is held at or above the freezing point of sea water (271.2 K, GFS's tgice): on the
  0.5 degree grid the skin of water points next to ice or cold land mixes in their temperature, which liquid sea water
  cannot have (3 Dec 2026 00Z, member 0: 936 of its own water points, which became 13,584 open-water points of
  the GFS-grid donor below 271.2 K, down to 253.4 K; the GFS analysis has none, its coldest sea point is 271.3 K);
* roughness comes from the GFS surface analysis of the same hour: the member's posted SFCR has a median of 0.0 m over
  the sea (its GRIB packing drops values near 1e-4 m) and land values on 62,443 coastal water points (above 0.005 m;
  the GFS analysis has none), and the engine's open-water roughness under ice and at sea is read from it;
* ozone: the member's own O3MR where GEFS posts it (1 to 400 hPa, 18 levels, which hold most of the column), and
  the GFS analysis O3MR of the same valid time at the GFS levels above 1 hPa and below 400 hPa.  Without those the
  engine would hold the 400 hPa value constant down to the ground (its vertical step clamps at the last level).

Soil moisture keeps its place between the wilting point, field capacity and saturation of its soil type: GEFS runs
Noah on GFS's STATSGO soil classes, so a member point's knots are the engine table's STATSGO knots of the soil type
at the nearest GFS land point; the builder moves them to the type of each GFS point they land on.
"""
from __future__ import annotations

from ..met_names import met_name
import os
import re
import subprocess
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import numpy as np

from woof.hex.gfs_v17_builder import (Ozone, Row, SourceFields, _soil_pairs, gfs_surface_donor, met_fields, met_grid,
                                     met_records, read_met_slab, write_met)

#: The member records this row reads raw (not through the init's decode): (.idx name, .idx level, WPS name, GRIB2
#: discipline, category, parameter, level type, Vtable level1, level2, units).  The WPS names are this row's own, so
#: no decode rule of the ncep family touches them (the ncep-gfs rule doubles SNOW; WEASD read here is the analysis
#: snow water itself).
RAW_RECORDS = (
    ("WEASD", "surface", "GVWEASD", 0, 1, 13, 1, "0", "", "kg m-2"),
    ("SNOD", "surface", "GVSNOD", 0, 1, 11, 1, "0", "", "m"),
    ("ICETK", "surface", "GVICETK", 10, 2, 1, 1, "0", "", "m"),
    ("CNWAT", "surface", "GVCNWAT", 2, 0, 196, 1, "0", "", "kg m-2"),
    ("SPFH", "2 m above ground", "GVQ2", 0, 1, 0, 103, "2", "", "kg kg-1"),
    ("TMP", "2 m above ground", "GVT2", 0, 0, 0, 103, "2", "", "K"),
    ("SOILL", "0-0.1 m below ground", "SL000010", 2, 3, 192, 106, "0", "10", "m3 m-3"),
    ("SOILL", "0.1-0.4 m below ground", "SL010040", 2, 3, 192, 106, "10", "40", "m3 m-3"),
    ("SOILL", "0.4-1 m below ground", "SL040100", 2, 3, 192, 106, "40", "100", "m3 m-3"),
    ("SOILL", "1-2 m below ground", "SL100200", 2, 3, 192, 106, "100", "200", "m3 m-3"),
    ("O3MR", r"[0-9.]+ mb", "O3MR", 0, 14, 192, 100, "*", "", "kg kg-1"),
)
#: contract field <- this row's raw WPS name
RAW_FIELDS = {"weasd": "GVWEASD", "snod": "GVSNOD", "icetk": "GVICETK", "cnwat": "GVCNWAT",
              "spfh2m": "GVQ2", "tmp2m": "GVT2"}
#: The freezing point of sea water GFS uses (tgice, K).  No open-water point of a GFS surface analysis is colder.
T_FREEZE_SEA = 271.2
_GRIB1 = {"WEASD": 65, "SNOD": 66, "ICETK": 92, "CNWAT": 223, "SPFH": 51, "TMP": 11, "SOILL": 160,
          "O3MR": 154}
_GRIB1_LEVEL = {1: 1, 103: 105, 106: 112, 100: 100}


def raw_vtable() -> str:
    """The Vtable of RAW_RECORDS in the engine decoder's format (the layout of the init door's own Vtables)."""
    rule = "-----+------+------+------+----------+---------+-----------------------------------------+-----------------------+\n"
    head = ("GRIB1| Level| From |  To  | metgrid  | metgrid | metgrid                                 |GRIB2|GRIB2|GRIB2|GRIB2|\n"
            "Param| Type |Level1|Level2| Name     | Units   | Description                             |Discp|Catgy|Param|Level|\n")
    lines = []
    for idx_name, idx_level, wps, disc, cat, par, ltype, l1, l2, units in RAW_RECORDS:
        lines.append(f" {_GRIB1[idx_name]:3d} | {_GRIB1_LEVEL[ltype]:3d}  | {l1:>4} | {l2:>4} | {wps:<8} | "
                     f"{units:<7} | {('GEFS member ' + idx_name + ' ' + idx_level)[:39]:<39} | {disc:3d} | {cat:3d} | "
                     f"{par:3d} | {ltype:3d} |\n")
    return head + rule + "".join(lines) + rule


def select_ranges(idx_text: str, wanted=RAW_RECORDS) -> list[tuple[int, int | str]]:
    """Byte ranges (first, last or '') of the .idx lines whose name and level match a wanted record."""
    lines = [line for line in idx_text.splitlines() if line.strip()]
    pats = [(name, re.compile(f"^(?:{level})$")) for name, level, *_ in wanted]
    out = []
    for i, line in enumerate(lines):
        parts = line.split(":")
        if len(parts) < 5:
            continue
        if any(parts[3] == name and pat.match(parts[4]) for name, pat in pats):
            end = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else ""
            out.append((int(parts[1]), end))
    return out


def _offline() -> bool:
    return os.environ.get("WOOF_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")


def _get(url: str, span=None) -> bytes:
    headers = {"Range": f"bytes={span[0]}-{span[1]}"} if span else {}
    from ..net_retry import check_length, retrying

    def attempt():
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as resp:
            body = resp.read()
            check_length(resp, len(body))
            return body, getattr(resp, "status", None)

    # A reset, a timeout, a body cut short or a 408/429/5xx is fetched again (woof.hex.net_retry); any other answer
    # (a 404, a server that ignores the range) stops at once, as before.
    data, status = retrying(attempt)
    if span is not None:
        if status is not None and int(status) != 206:
            raise ValueError(f"{url} bytes={span[0]}-{span[1]} returned HTTP {status}, expected 206")
        if isinstance(span[1], int) and len(data) != span[1] - span[0] + 1:
            raise ValueError(f"{url} bytes={span[0]}-{span[1]} returned {len(data)} B")
    if not data:
        raise ValueError(f"{url} returned 0 B")
    return data


def member_pair(receipt: dict) -> list[dict]:
    """The member's pgrb2a and pgrb2b products from the init receipt (url, index_url)."""
    pair = []
    for product in receipt.get("products") or []:
        name = Path(product.get("file") or product.get("url") or "").name
        if ".pgrb2a." in name or ".pgrb2b." in name:
            pair.append(product)
    halves = {".pgrb2a." in Path(p.get("file") or p.get("url") or "").name for p in pair}
    if halves != {True, False}:
        raise ValueError("the gfs_v17 start from gefs needs the member's pgrb2a and pgrb2b; the init receipt names "
                         f"{[Path(p.get('file') or '').name for p in pair] or 'neither'}")
    return pair


def fetch_raw(receipt: dict, out: Path, get=_get) -> Path:
    """RAW_RECORDS of the member's own pgrb2a and pgrb2b, by byte range, into one GRIB2 file."""
    if out.is_file() and out.stat().st_size > 0:
        return out
    pair = member_pair(receipt)
    if _offline():
        raise FileNotFoundError(f"gfs_v17 start from gefs: the member's surface, soil-liquid and ozone records are not "
                                f"at {out} and WOOF_OFFLINE=1 forbids reading them from "
                                f"{', '.join(str(p.get('url')) for p in pair)}")
    jobs = []
    for product in pair:
        url = product.get("url")
        if not url:
            raise ValueError(f"the init receipt names no URL for {product.get('file')}")
        index_url = product.get("index_url") or url + ".idx"
        jobs.extend((url, span) for span in select_ranges(get(index_url).decode()))
    if not jobs:
        raise ValueError("the member's .idx files list none of the records the gfs_v17 start reads")
    with ThreadPoolExecutor(max_workers=min(16, len(jobs)), thread_name_prefix="gefs-gv17") as pool:
        chunks = list(pool.map(lambda job: get(job[0], job[1]), jobs))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    try:
        tmp.write_bytes(b"".join(chunks))
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def decode_raw(grib: Path, out: Path, date: str, decoder: Path | None = None) -> Path:
    """RAW_RECORDS of ``grib`` to a WPS intermediate through the engine's own GRIB decoder."""
    if decoder is None:
        from woof.hex.gfs_v17_start import engine_met_intermediate
        decoder = engine_met_intermediate()
    vt = out.with_name(f"Vtable.gefs-gfs_v17.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    tmp = out.with_name(f".{out.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    try:
        vt.write_text(raw_vtable())
        done = subprocess.run([str(decoder), "--vtable", str(vt), "--date", date, "--map-source", "ncep-gefs",
                               "--out", str(tmp), str(grib)], capture_output=True, text=True)
        if done.returncode:
            raise ValueError(f"the engine's GRIB decoder refused {grib}: {done.stderr.strip()[-400:]}")
        tmp.replace(out)
    finally:
        vt.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)
    return out


def _read_surface(path: Path) -> dict:
    """{WPS name: (record, data)} of the surface records (level 200100) of a WPS intermediate; |x| > 1e19 -> NaN."""
    out = {}
    for rec in met_records(path):
        if abs(rec.level - 200100.0) < 1e-3:
            data = read_met_slab(path, rec)
            data[np.abs(data) > 1e19] = np.nan
            out[rec.field] = (rec, data)
    return out


def on_grid(rec, data, lat, lon):
    """``data`` of a lat-lon record on the grid (lat, lon) of the member's init: the same grid as it is, or the same
    grid with latitude reversed; anything else stops (both come from the same 0.5 degree files)."""
    rlat, rlon = met_grid(rec)
    if rlat.size == lat.size and rlon.size == lon.size and np.allclose(rlon, lon, atol=1e-4):
        if np.allclose(rlat, lat, atol=1e-4):
            return data
        if np.allclose(rlat[::-1], lat, atol=1e-4):
            return data[::-1]
    raise ValueError(f"{rec.field}: the member's raw records are on another grid than its init's decode")


def bilinear_latlon(slab, lat, lon, to_lat, to_lon):
    """A regular lat-lon slab (ny, nx; lon periodic and global) at the points of another regular lat-lon grid."""
    lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
    if lat[0] > lat[-1]:
        lat, slab = lat[::-1], slab[::-1]
    nx = lon.size
    dlon = 360.0 / nx
    x = ((np.asarray(to_lon, np.float64) - lon[0]) / dlon) % nx
    i0 = np.floor(x).astype(int) % nx
    fx = x - np.floor(x)
    i1 = (i0 + 1) % nx
    y = np.interp(np.asarray(to_lat, np.float64), lat, np.arange(lat.size, dtype=np.float64))
    j0 = np.minimum(np.floor(y).astype(int), lat.size - 2)
    fy = y - j0
    j1 = j0 + 1
    s = np.asarray(slab, np.float64)
    J0, J1, FY = j0[:, None], j1[:, None], fy[:, None]
    return ((1 - fx) * (1 - FY) * s[J0, i0] + fx * (1 - FY) * s[J0, i1]
            + (1 - fx) * FY * s[J1, i0] + fx * FY * s[J1, i1])


def merge_ozone(member_met: Path, gfs_met: Path, out: Path, hdate: str) -> tuple[Path, dict]:
    """One O3MR file on the member's grid: every member level, plus the GFS levels above the member's top level and
    below its bottom level (bilinear from the GFS grid)."""
    mem = [(r, read_met_slab(member_met, r)) for r in met_records(member_met) if r.field == "O3MR" and r.level < 2e5]
    gfs = [(r, read_met_slab(gfs_met, r)) for r in met_records(gfs_met) if r.field == "O3MR" and r.level < 2e5]
    if not mem:
        raise ValueError(f"{member_met}: the member's file holds no O3MR")
    if not gfs:
        raise ValueError(f"{gfs_met}: the GFS analysis holds no O3MR")
    ref = mem[0][0]
    lat, lon = met_grid(ref)
    p_mem = sorted(r.level for r, _ in mem)
    top, bottom = p_mem[0], p_mem[-1]
    levels, slabs = [], []
    for r, d in mem:
        levels.append(r.level)
        slabs.append(on_grid(r, d, lat, lon))
    added = []
    for r, d in gfs:
        if r.level < top - 1e-3 or r.level > bottom + 1e-3:
            glat, glon = met_grid(r)
            levels.append(r.level)
            slabs.append(bilinear_latlon(d, glat, glon, lat, lon))
            added.append(r.level)
    order = np.argsort(levels)
    stack = np.stack([slabs[i] for i in order])
    if not np.all(np.isfinite(stack)) or np.any(np.abs(stack) > 1e19):
        raise ValueError("the merged ozone has missing values")
    lat0, lon0, dlat, dlon = ref.geo
    write_met(out, "O3MR", "kg kg-1", "GEFS member O3MR with GFS analysis O3MR outside its levels", hdate,
              np.asarray(levels)[order], lat0, dlat, lon0, dlon, stack)
    return out, {"member_levels_hpa": [p / 100 for p in p_mem],
                 "gfs_levels_hpa": sorted(p / 100 for p in added)}


def gfs_o3mr_met(valid, workdir: Path, date: str) -> tuple[Path, str]:
    """The GFS analysis O3MR at ``valid`` (the cycle at or before it, its forecast step to ``valid``), decoded."""
    from woof.gfs_v17_start import decode_ozone
    from woof.hex.gfs_v17_start import engine_met_intermediate, fetch_o3mr
    from woof.hex.init_sources import load_table
    gfs = next(r for r in load_table()["sources"] if r["id"] == "gfs")
    primary = next(p for p in gfs["products"] if p["role"] == "primary")
    cycle = valid.replace(minute=0, second=0, microsecond=0)
    cycle -= timedelta(hours=cycle.hour % 6)
    lead = int(round((valid - cycle).total_seconds() / 3600.0))
    keys = dict(yyyymmdd=cycle.strftime("%Y%m%d"), hh=cycle.strftime("%H"), lead=lead)
    url = primary["url"][0].format(**keys)
    index_url = primary["index"]["url"][0].format(**keys)
    grib = fetch_o3mr({"pgrb_url": url, "pgrb_index_url": index_url},
                      workdir / f"gfs.{cycle:%Y%m%d%H}.f{lead:03d}.o3mr.grib2")
    return decode_ozone(grib, workdir / "gfs-o3", engine_met_intermediate(), date), url


def statsgo_knots(lat, lon, donor: Path, table: dict) -> np.ndarray:
    """(ny, nx, 4) knots [0, wilting, reference, saturation] at the member's points: the engine table's STATSGO knots
    of the soil type at the nearest GFS donor point (NaN where that point has no soil type: water)."""
    from netCDF4 import Dataset
    with Dataset(donor) as d:
        d.set_auto_mask(False)
        glat = np.asarray(d["grid_yt"][:], np.float64)
        glon = np.asarray(d["grid_xt"][:], np.float64)
        if np.ndim(d["lat"]) == 2 and abs(glat[0]) < 2 and glat.size > 1 and np.all(np.diff(glat) == 1):
            glat = np.asarray(d["lat"][:, 0], np.float64)
            glon = np.asarray(d["lon"][0, :], np.float64)
        sotyp = np.asarray(d["sotyp"][0] if d["sotyp"].ndim == 3 else d["sotyp"][:], np.float64)
    order = np.argsort(glat)
    sl = glat[order]
    pos = np.clip(np.searchsorted(sl, lat), 1, sl.size - 1)
    near = np.where(np.abs(sl[pos - 1] - lat) <= np.abs(sl[pos] - lat), pos - 1, pos)
    jj = order[near]
    dl = 360.0 / glon.size
    ii = np.rint(((np.asarray(lon, np.float64) - glon[0]) / dl)).astype(int) % glon.size
    kind = np.rint(np.nan_to_num(sotyp[np.ix_(jj, ii)], nan=0.0)).astype(int)
    n = table["knots"].shape[0]
    ok = (kind >= 1) & (kind <= n)
    knots = np.full(kind.shape + (4,), np.nan)
    knots[ok] = table["knots"][kind[ok] - 1]
    return knots


def hold_open_water_skin(sf: SourceFields) -> int:
    """The skin at the source's open-water points (the builder's own source types) held at or above T_FREEZE_SEA;
    returns how many points were raised.

    THE BREAKAGE THIS PREVENTS (60 km, 3 Dec 2026 00Z, member 0): water points of the 0.5 degree grid next
    to ice or cold land carried skins down to 253.4 K; the engine reads its open-water temperature (tsfco) under the
    ice from the nearest such points, which made it 267.8 K north of 75 N (GFS's own: 272.4 K)."""
    from woof.hex.gfs_v17_builder import SEA, _source_types
    sea = _source_types(sf) == SEA
    skin = sf.fields["tmpsfc"]
    cold = sea & (skin < T_FREEZE_SEA)
    sf.fields["tmpsfc"] = np.where(cold, T_FREEZE_SEA, skin)
    return int(cold.sum())


def provide(ctx) -> SourceFields:
    member = ctx.receipt.get("member")
    sf = met_fields(ctx, {"weasd": None, "snod": None})
    date = ctx.valid.strftime("%Y-%m-%d_%H:%M:%S")
    grib = fetch_raw(ctx.receipt, ctx.workdir / "member-raw.grib2")
    raw_met = decode_raw(grib, ctx.workdir / met_name("GEFSRAW", f"{ctx.valid:%Y-%m-%d_%H}"), date)
    surface = _read_surface(raw_met)
    for contract, wps in RAW_FIELDS.items():
        if wps not in surface:
            raise ValueError(f"gfs_v17 start from gefs: the member's files hold no {wps} ({contract})")
        rec, data = surface[wps]
        sf.fields[contract] = on_grid(rec, data, sf.lat, sf.lon)
    # soil liquid: the member's own SOILL on the same four layers as its TSOIL/SOILW
    pairs = _soil_pairs(met_records(raw_met), "SL")
    if tuple((a, b) for a, b, _ in pairs) != tuple(sf.soil_bounds_m):
        raise ValueError(f"gfs_v17 start from gefs: soil liquid layers {[(a, b) for a, b, _ in pairs]} differ from "
                         f"the moisture layers {list(sf.soil_bounds_m)}")
    liq = []
    for _, _, rec in pairs:
        data = read_met_slab(raw_met, rec)
        data[np.abs(data) > 1e19] = np.nan
        liq.append(on_grid(rec, data, sf.lat, sf.lon))
    sf.soil_liquid = np.stack(liq)
    raised = hold_open_water_skin(sf)
    # soil knots: STATSGO, the soil type at the nearest GFS land point
    import woof
    from woof.hex.gfs_v17_builder import noahmp_soil_table
    donor, _, _ = gfs_surface_donor(ctx.valid, ctx.receipt)
    table = noahmp_soil_table(Path(woof.__file__).resolve().parent / "data" / "gfs_v17" / "noahmptable.tbl")
    sf.soil_knots = statsgo_knots(sf.lat, sf.lon, Path(donor), table)
    # ozone: the member's own levels, GFS's analysis outside them
    gfs_met, gfs_url = gfs_o3mr_met(ctx.valid, ctx.workdir, date)
    ozone_path, info = merge_ozone(raw_met, gfs_met, ctx.workdir / met_name("O3MR-GEFS", f"{ctx.valid:%Y-%m-%d_%H}"), date)
    sf.ozone = Ozone("met", ozone_path)
    tag = f"member {member}" if member is not None else "the member"
    sf.notes.append(f"{tag}'s own snow water and depth, ice thickness, canopy water, 2 m temperature and "
                    "humidity and soil liquid read raw from its pgrb2a/pgrb2b (not through the init's decode)")
    sf.notes.append(f"ozone: {tag}'s own O3MR at {len(info['member_levels_hpa'])} levels "
                    f"({info['member_levels_hpa'][0]:g} to {info['member_levels_hpa'][-1]:g} hPa) and the GFS "
                    f"analysis O3MR at {len(info['gfs_levels_hpa'])} levels outside them ({Path(gfs_url).name})")
    sf.notes.append(f"open-water skin held at {T_FREEZE_SEA:g} K (the freezing point of sea water) at {raised} member "
                    "water points whose 0.5 degree skin mixed in ice or cold land")
    sf.notes.append("soil moisture knots: STATSGO (GEFS runs Noah on GFS's STATSGO classes), the soil type at the "
                    "nearest GFS land point")
    return sf


ROWS = {
    "gefs": Row(provide=provide,
                substitutes={"tref": "skin-over-water", "tisfc": "skin-over-ice", "sfcr": "gfs-donor"},
                soil_below="refuse",
                moisture_scaling="knots",
                about="one GEFS member's own surface, soil and ozone from its pgrb2a/pgrb2b at the start; GFS's fixed "
                      "fields from the GFS surface analysis; ozone outside the member's levels from the GFS analysis"),
}
