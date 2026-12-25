"""gfs_v17 rows for ``cfs`` (NCEP CFSv2 analysis) and ``gfs-gdex`` (the GFS 0.25 degree archive at NCAR GDEX).

Both are NCEP GRIB2 files.  The init door already decoded the atmosphere, skin temperature, land mask, sea ice, snow,
terrain and the four Noah soil layers into its WPS file (``ctx.met``).  The rest of what the gfs_v17 start reads is in
the same GRIB2 file, so this row decodes it from there with the engine's own decoder (``met_intermediate``) and the
small Vtable below: snow water as published, snow depth, canopy water, sea-ice thickness, ice temperature, 2 m
temperature and humidity, the soil's liquid water, the soil type and the ozone (O3MR on its isobaric levels, decoded
as the engine decodes the GFS analysis ozone).

Rules (one test each in tests/test_gfs_v17_row_cfs_gdex.py):

* snow water is the file's WEASD record as published.  The init's SNOW is not used: the ncep-gfs decode doubles it
  (measured 4 Dec on GDEX GFS 2 Dec 18Z: decoded SNOW / WEASD = 2.000; WEASD / the same cycle's sfcanl weasd = 1.000).
* snow depth is the file's SNOD record where it has one.  CFS publishes SNOD over land only: a GRIB bitmap masks every
  water and sea-ice point (2 Dec 2026 18Z pgrbh00: 171,920 of 259,920 points, and the flux file's SNOD the same),
  while WEASD covers the sea ice.  Snow water with no published depth takes the depth GFS v17 itself gives it: on
  water and sea ice weasd / 330 kg m-3, the snow density of GFS v17's sea ice (``sfc_sice``, ccpp-physics, which sets
  the ice's snow depth from its snow water so every step); on land weasd / 1000 kg m-3, the rule of GFS v17's Noah-MP
  cold start (ccpp-physics GFS_phys_time_vary.fv3.F90: snow water with zero depth gets depth weasd / 1000 m).  Before
  0.7.6 these points reached the builder with no depth and took its 100 kg m-3 fallback (559,823 donor points on the
  2 Dec 2026 18Z start).
* soil moisture keeps its place between wilting point, reference point and saturation of the source's OWN soil
  types (``soil_knots``).  The soil-type system is read from the file: types above 9 are STATSGO (GFS v16 on), else
  Zobler's nine (CFSv2, older GFS).  STATSGO knots are the engine's Noah-MP table, the same table the start's target
  uses, so a GFS value moves only where the 0.25 degree soil type differs from the surface donor's.  Zobler knots
  are Noah's (see ``ZOBLER``).
* land ice is not soil.  A source point whose soil type is land ice, or whose soil moisture is above the largest
  saturation of its soil table (land ice holds 1.0, and the file's interpolation blends it into its neighbours),
  hands over no soil moisture; GFS land points near an ice sheet take the nearest real soil's.  Soil temperature is
  kept there.  (The engine's cold start sets land-ice moisture itself, so GFS's ice points are not affected.)
* ``gfs-gdex`` with the GFS surface analysis of the same cycle (the init's ``cold-soil-donor`` product, start at
  lead 0) hands over that analysis itself on its own grid: the start is the gfs start, from the GDEX copy.  Without
  it (no sfcanl in the init, or a forecast lead) the row reads the 0.25 degree file like ``cfs``.

Substitutes, named in the run's first lines when used: ``tref`` skin-over-water (neither file carries an NSST
foundation temperature), ``tisfc`` skin-over-ice (CFS has no ice temperature), ``sfcr`` from the GFS donor (GFS v17's
roughness belongs to its own vegetation types), and for records an older file lacks: ``cnwat``, ``icetk``, ``tmp2m``,
``spfh2m``, ``snod`` from the GFS donor, soil liquid by koren-ck0, ozone from the suite's climatology.

The Zobler soil parameters are from the NOAA/NCAR CCPP physics ``set_soilveg.f`` (``isot = 0``), Copyright 2017
NOAA, UCAR/NCAR, CU/CIRES, licensed under the Apache License, Version 2.0
(http://www.apache.org/licenses/LICENSE-2.0).  The reference and wilting points are Noah's own formulas (Chen and
Dudhia 2001, Mon. Wea. Rev. 129, 569-585), as that file computes them: reference = R + (MAXSMC - R) / 6 with
R = MAXSMC (5.79e-9 / SATDK) ** (1 / (2 BB + 3)); wilting = 0.5 MAXSMC (200 / SATPSI) ** (-1 / BB).
"""
from __future__ import annotations

from ..met_names import met_name
import os
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from woof.hex.gfs_v17_builder import Ozone, Row, SourceFields, met_fields, met_grid, met_records, read_met_slab

#: The records the gfs_v17 start reads beyond the init's own Vtable, as the engine decoder names them.
EXTRA_VTABLE = (
    "GRIB1| Level| From |  To  | metgrid  | metgrid | metgrid                                 |GRIB2|GRIB2|GRIB2|GRIB2|\n"
    "Param| Type |Level1|Level2| Name     | Units   | Description                             |Discp|Catgy|Param|Level|\n"
    "-----+------+------+------+----------+---------+-----------------------------------------+-----------------------+\n"
    "  65 |   1  |   0  |      | WEASD    | kg m-2  | Snow water equivalent, as published     |  0  |  1  | 13  |   1 |\n"
    "  66 |   1  |   0  |      | SNOD     | m       | Snow depth, as published                |  0  |  1  | 11  |   1 |\n"
    " 223 |   1  |   0  |      | CNWAT    | kg m-2  | Plant canopy surface water              |  2  |  0  | 196 |   1 |\n"
    "  92 |   1  |   0  |      | ICETK    | m       | Sea-ice thickness                       | 10  |  2  |  1  |   1 |\n"
    "     |   1  |   0  |      | ICETMP   | K       | Ice surface temperature                 | 10  |  2  |  8  |   1 |\n"
    " 224 |   1  |   0  |      | SOTYP    | -       | Soil type                               |  2  |  3  |  0  |   1 |\n"
    "  11 | 105  |   2  |      | T2       | K       | Temperature at 2 m                      |  0  |  0  |  0  | 103 |\n"
    "  51 | 105  |   2  |      | Q2       | kg kg-1 | Specific humidity at 2 m                |  0  |  1  |  0  | 103 |\n"
    " 160 | 112  |   0  |  10  | SL000010 | fraction| Liquid soil moisture 0-10 cm            |  2  |  3  | 192 | 106 |\n"
    " 160 | 112  |  10  |  40  | SL010040 | fraction| Liquid soil moisture 10-40 cm           |  2  |  3  | 192 | 106 |\n"
    " 160 | 112  |  40  | 100  | SL040100 | fraction| Liquid soil moisture 40-100 cm          |  2  |  3  | 192 | 106 |\n"
    " 160 | 112  | 100  | 200  | SL100200 | fraction| Liquid soil moisture 100-200 cm         |  2  |  3  | 192 | 106 |\n"
    " 154 | 100  |   *  |      | O3MR     | kg kg-1 | Ozone mixing ratio                      |  0  | 14  | 192 | 100 |\n"
    "-----+------+------+------+----------+---------+-----------------------------------------+-----------------------+\n")
#: contract field <- decoded record of EXTRA_VTABLE
EXTRA_FIELDS = {"weasd": "WEASD", "snod": "SNOD", "cnwat": "CNWAT", "icetk": "ICETK", "tisfc": "ICETMP",
                "tmp2m": "T2", "spfh2m": "Q2"}
SURFACE = 200100.0
#: Snow density (kg m-3) of snow on GFS v17's sea ice: sfc_sice's snow density (ds = 330, dsi = 1 / 0.33 in ccpp-physics
#: 8b1a00854f, ported in the engine's gfs_surface.cu), which sets the ice's snow depth from its snow water every step.
SEA_ICE_SNOW_DENSITY = 330.0
#: GFS v17's Noah-MP cold start (ccpp-physics 8b1a00854f GFS_phys_time_vary.fv3.F90, ported in the engine's
#: gfs_v17_start.cu): snow water with zero depth gets depth weasd / 1000 m, a density of 1000 kg m-3.
LAND_COLD_START_SNOW_DENSITY = 1000.0

#: Zobler's nine soil types in Noah (CCPP physics set_soilveg.f, isot = 0; see the module notes): BB, MAXSMC, SATPSI
#: (m), SATDK (m s-1).  Type 9 is land ice.
ZOBLER = {
    "bb": (4.26, 8.72, 11.55, 4.74, 10.73, 8.17, 6.77, 5.25, 4.26),
    "maxsmc": (0.421, 0.464, 0.468, 0.434, 0.406, 0.465, 0.404, 0.439, 0.421),
    "satpsi": (0.04, 0.62, 0.47, 0.14, 0.10, 0.26, 0.14, 0.36, 0.04),
    "satdk": (1.41e-5, 0.20e-5, 0.10e-5, 0.52e-5, 0.72e-5, 0.25e-5, 0.45e-5, 0.34e-5, 1.41e-5),
}
ZOBLER_LAND_ICE = 9
STATSGO_LAND_ICE = 16
#: GFS before v16 (cycles before 22 Mar 2021 12Z) ran Noah on Zobler's types; its 0.25 degree files of 2015-2018
#: on GDEX carry no soil type.  Zobler's map as GFS used it: NOAA's fix file (1 degree, GRIB1, US government work).
ZOBLER_MAP_URL = "https://noaa-nws-global-pds.s3.amazonaws.com/fix/am/20220805/global_soiltype.1x1.grb"
STATSGO_FIRST = datetime(2021, 3, 22, 12, tzinfo=timezone.utc)


def zobler_knots() -> np.ndarray:
    """(9, 4): [0, wilting, reference, saturation] of Zobler's types by Noah's formulas (module notes)."""
    bb, mx, psi, dk = (np.asarray(ZOBLER[k], np.float64) for k in ("bb", "maxsmc", "satpsi", "satdk"))
    ref1 = mx * (5.79e-9 / dk) ** (1.0 / (2.0 * bb + 3.0))
    ref = ref1 + (mx - ref1) / 6.0
    wilt1 = mx * (200.0 / psi) ** (-1.0 / bb)
    return np.stack([np.zeros_like(mx), wilt1 - 0.5 * wilt1, ref, mx], axis=1)


def statsgo_knots() -> np.ndarray:
    """(19, 4): the STATSGO knots of the engine's own Noah-MP table (the start's target)."""
    import woof
    from woof.hex.gfs_v17_builder import noahmp_soil_table
    return noahmp_soil_table(Path(woof.__file__).resolve().parent / "data" / "gfs_v17" / "noahmptable.tbl")["knots"]


def soil_system(sotyp: np.ndarray, land: np.ndarray) -> str:
    """"statsgo" if the file's land soil types go above Zobler's nine, else "zobler"."""
    types = np.rint(sotyp[land & np.isfinite(sotyp)])
    if types.size == 0:
        raise ValueError("the gfs_v17 row: the file's soil type has no value on land")
    return "statsgo" if types.max() > 9 else "zobler"


def soil_knots_for(sotyp: np.ndarray, land: np.ndarray, system: str, *, statsgo=None) -> tuple[np.ndarray, np.ndarray]:
    """(knots (ny, nx, 4), usable (ny, nx)): each land point's knots by its own (rounded) soil type; NaN and not usable
    where the type is not a soil (water, land ice, missing)."""
    table = zobler_knots() if system == "zobler" else (statsgo_knots() if statsgo is None else np.asarray(statsgo))
    ice = ZOBLER_LAND_ICE if system == "zobler" else STATSGO_LAND_ICE
    t = np.rint(np.nan_to_num(sotyp, nan=0.0)).astype(int)
    usable = land & (t >= 1) & (t <= table.shape[0]) & (t != ice)
    knots = np.full(sotyp.shape + (4,), np.nan)
    knots[usable] = table[t[usable] - 1]
    good = np.all(np.diff(knots, axis=-1) > 0, axis=-1) & (knots[..., 0] == 0)
    usable &= good
    knots[~usable] = np.nan
    return knots, usable


def drop_land_ice(sf: SourceFields, usable: np.ndarray, max_saturation: float) -> int:
    """No soil moisture (total, liquid, knots) where the point is not usable soil or its moisture is above every
    saturation of its table; its soil temperature is kept.  Returns the land points dropped."""
    wet = np.any(np.nan_to_num(sf.soil_moisture, nan=0.0) > max_saturation + 1e-3, axis=0)
    drop = ~usable | wet
    for name in ("soil_moisture", "soil_liquid"):
        data = getattr(sf, name)
        if data is not None:
            data[:, drop] = np.nan
    if sf.soil_knots is not None:
        sf.soil_knots[drop] = np.nan
    return int((drop & (np.asarray(sf.land_fraction) >= 0.5)).sum())


def _contiguous_soil(sf: SourceFields) -> None:
    """Keep the soil layers that stack from the surface down (Vtables also list a 10-200 cm layer some files carry)."""
    keep, bottom = [], 0.0
    for k, (top, bot) in enumerate(sf.soil_bounds_m):
        if abs(top - bottom) < 1e-9:
            keep.append(k)
            bottom = bot
    if len(keep) != len(sf.soil_bounds_m):
        sf.soil_bounds_m = tuple(sf.soil_bounds_m[k] for k in keep)
        sf.soil_temperature = sf.soil_temperature[keep]
        sf.soil_moisture = sf.soil_moisture[keep]


def fill_water(types: np.ndarray, passes: int = 3) -> np.ndarray:
    """Water cells (0) of a soil-type map take a land neighbour's type, a ring at a time (coasts of a coarse map)."""
    t = np.asarray(types).copy()
    for _ in range(passes):
        water = t == 0
        if not water.any():
            break
        best = np.zeros_like(t)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    shifted = np.roll(np.roll(t, dy, 0), dx, 1)
                    best = np.where((best == 0) & (shifted > 0), shifted, best)
        t = np.where(water, best, t)
    return t


def sample_map(map_lat: np.ndarray, map_lon: np.ndarray, types: np.ndarray, lat: np.ndarray,
               lon: np.ndarray) -> np.ndarray:
    """(ny, nx): the map's type at the nearest map point of each (lat, lon) grid point (regular map, any order)."""
    i = np.abs(np.asarray(lat, float)[:, None] - map_lat[None, :]).argmin(axis=1)
    d = (np.asarray(lon, float)[:, None] - map_lon[None, :] + 180.0) % 360.0 - 180.0
    j = np.abs(d).argmin(axis=1)
    return np.asarray(types, float)[np.ix_(i, j)]


def zobler_map(ctx, lat: np.ndarray, lon: np.ndarray, *, fetch=None) -> np.ndarray:
    """Zobler's soil types (ZOBLER_MAP_URL, fetched once into the hex cache, decoded by the engine decoder) on the
    source grid, water filled from land neighbours."""
    from woof.hex.gfs_v17_builder import _download, _offline
    from woof.hex.gfs_v17_start import engine_met_intermediate
    from woof.hex.assets import hex_cache_root
    root = hex_cache_root() / "gfs-fix"
    grib = root / Path(ZOBLER_MAP_URL).name
    if not (grib.is_file() and grib.stat().st_size > 0):
        if _offline():
            raise ValueError(f"the gfs_v17 row for {ctx.source}: the file carries no soil type and WOOF_OFFLINE=1 "
                             f"forbids fetching Zobler's map ({ZOBLER_MAP_URL} into {grib})")
        (fetch or _download)(ZOBLER_MAP_URL, grib)
    out = Path(ctx.workdir) / "ZOBLER"
    vtable = Path(ctx.workdir) / f"Vtable.zobler.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    vtable.write_text(EXTRA_VTABLE.split("\n")[0] + "\n" + EXTRA_VTABLE.split("\n")[1] + "\n"
                      + EXTRA_VTABLE.split("\n")[2] + "\n"
                      + next(line for line in EXTRA_VTABLE.split("\n") if "| SOTYP " in line) + "\n"
                      + EXTRA_VTABLE.split("\n")[2] + "\n")
    try:
        _decode(engine_met_intermediate(), vtable, ctx.valid.strftime("%Y-%m-%d_%H:%M:%S"), "ncep-gfs", out, grib)
    finally:
        vtable.unlink(missing_ok=True)
    rec = next(r for r in met_records(out) if r.field == "SOTYP")
    map_lat, map_lon = met_grid(rec)
    types = np.rint(np.nan_to_num(read_met_slab(out, rec), nan=0.0))
    types[(types < 0) | (types > 9)] = 0
    return sample_map(np.asarray(map_lat, float), np.asarray(map_lon, float), fill_water(types), lat, lon)


# ------------------------------------------------------------------------------------------------ decoding
def product_file(ctx, role: str = "primary") -> Path:
    for product in ctx.receipt.get("products") or []:
        if product.get("role") == role and product.get("file") and Path(product["file"]).is_file():
            return Path(product["file"])
    raise ValueError(f"the gfs_v17 row for {ctx.source}: the init receipt holds no {role} product file")


def map_source_of(ctx) -> str:
    """The decode label the init used (its receipt's decoder command), else the source row's."""
    argv = (ctx.receipt.get("decode") or {}).get("argv") or []
    if "--map-source" in argv:
        return argv[argv.index("--map-source") + 1]
    from woof.hex.gfs_v17_builder import table_rows
    return table_rows()[ctx.source]["decode"]["map_source"]


def _decode(met_intermediate: Path, vtable: Path, date: str, map_source: str, out: Path, grib: Path) -> None:
    subprocess.run([str(met_intermediate), "--vtable", str(vtable), "--date", date, "--map-source", map_source,
                    "--out", str(out), str(grib)], check=True, capture_output=True, text=True)


def decode_extra(ctx, grib: Path) -> Path:
    """The EXTRA_VTABLE records of ``grib`` as a WPS intermediate in the row's work folder (engine decoder)."""
    from woof.hex.gfs_v17_start import engine_met_intermediate
    out = Path(ctx.workdir) / met_name("EXTRA", f"{ctx.valid:%Y-%m-%d_%H}")
    token = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
    vtable = Path(ctx.workdir) / f"Vtable.gfs_v17-extra.{token}"
    tmp = Path(ctx.workdir) / f".EXTRA.{token}.part"
    map_source = map_source_of(ctx)
    vtable.write_text(EXTRA_VTABLE)
    try:
        _decode(engine_met_intermediate(), vtable, ctx.valid.strftime("%Y-%m-%d_%H:%M:%S"), map_source, tmp, grib)
        tmp.replace(out)
    finally:
        vtable.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)
    return out


def has_ozone(path: Path) -> bool:
    """Whether the extras file holds O3MR on isobaric levels."""
    return any(rec.field == "O3MR" and rec.level < 200000.0 for rec in met_records(path))


def _read_extra(path: Path, grid) -> dict:
    """{record name: (ny, nx)} of the surface records of the extras file, on the init's grid (NaN where missing)."""
    out = {}
    for rec in met_records(path):
        if abs(rec.level - SURFACE) > 1e-3:
            continue
        lat, lon = met_grid(rec)
        if lat.size != grid[0].size or lon.size != grid[1].size or not (
                np.allclose(lat, grid[0]) and np.allclose(lon, grid[1])):
            raise ValueError(f"{path}: {rec.field} is on another grid than the init's decoded file")
        data = read_met_slab(path, rec)
        data[np.abs(data) > 1e19] = np.nan
        out[rec.field] = data
    return out


def snow_depth_where_unpublished(weasd: np.ndarray, snod: np.ndarray, land: np.ndarray) -> tuple[np.ndarray, dict]:
    """(snod, counts): the file's snow depth (m), with the points that hold snow water (kg m-2) and no depth (masked or
    not above 0) given GFS v17's own depth: weasd / 330 kg m-3 on water and sea ice, weasd / 1000 kg m-3 on land (the
    module notes).  A masked point with no snow water gets depth 0."""
    weasd = np.asarray(weasd, np.float64)
    snod = np.array(snod, np.float64)
    land = np.asarray(land, bool)
    has_water = np.isfinite(weasd) & (weasd > 0)
    no_depth = has_water & ~(snod > 0)
    on_ice = no_depth & ~land
    on_land = no_depth & land
    snod[on_ice] = weasd[on_ice] / SEA_ICE_SNOW_DENSITY
    snod[on_land] = weasd[on_land] / LAND_COLD_START_SNOW_DENSITY
    snod[np.isfinite(weasd) & ~has_water & ~np.isfinite(snod)] = 0.0
    return snod, {"water_and_ice": int(on_ice.sum()), "land": int(on_land.sum())}


# ------------------------------------------------------------------------------------------------ the 0.25 / 0.5 degree file
def from_grib_file(ctx, extra_file: Path) -> SourceFields:
    """The source's fields from the init's decoded file plus the extra records of its own GRIB2 file."""
    sf = met_fields(ctx, {"weasd": None, "snod": None, "cnwat": None})   # snow and canopy water: the raw records
    _contiguous_soil(sf)
    extra = _read_extra(extra_file, (np.asarray(sf.lat), np.asarray(sf.lon)))
    land = np.nan_to_num(np.asarray(sf.land_fraction, np.float64), nan=0.0) >= 0.5
    for name, record in EXTRA_FIELDS.items():
        if record in extra and np.isfinite(extra[record]).any():
            sf.fields[name] = extra[record]
    snow_note = ""
    if "weasd" in sf.fields and "snod" in sf.fields:
        sf.fields["snod"], made = snow_depth_where_unpublished(sf.fields["weasd"], sf.fields["snod"], land)
        snow_note = (f"; snow depth: the file's SNOD, and where it publishes none for snow water, GFS v17's own: "
                     f"{made['water_and_ice']} water and sea-ice points at {SEA_ICE_SNOW_DENSITY:.0f} kg m-3 "
                     f"(sea ice), {made['land']} land points at {LAND_COLD_START_SNOW_DENSITY:.0f} kg m-3 "
                     "(Noah-MP cold start)")
    liquid = [f"SL{int(round(a * 100)):03d}{int(round(b * 100)):03d}" for a, b in sf.soil_bounds_m]
    if all(name in extra for name in liquid):
        sf.soil_liquid = np.stack([extra[name] for name in liquid])
    map_note = ""
    if "SOTYP" not in extra or not np.isfinite(extra["SOTYP"][land]).any():
        if ctx.valid >= STATSGO_FIRST:
            raise ValueError(f"the gfs_v17 row for {ctx.source}: the file carries no soil type (SOTYP), which it "
                             "needs to scale soil moisture by soil type")
        extra["SOTYP"] = zobler_map(ctx, np.asarray(sf.lat), np.asarray(sf.lon))
        map_note = f" from NOAA's {Path(ZOBLER_MAP_URL).name} (the file carries none; GFS before v16 ran Noah on them)"
    system = soil_system(extra["SOTYP"], land)
    statsgo = statsgo_knots() if system == "statsgo" else None
    sf.soil_knots, usable = soil_knots_for(extra["SOTYP"], land, system, statsgo=statsgo)
    table = zobler_knots() if system == "zobler" else statsgo
    dropped = drop_land_ice(sf, usable, float(np.max([k[3] for k in table if k[3] < 1.0])))
    sf.ozone = Ozone("met", extra_file) if has_ozone(extra_file) else None
    sf.notes.append("surface and soil from the init's own GRIB2 file, soil types "
                    + ("STATSGO (knots: the Noah-MP table)" if system == "statsgo"
                       else "Zobler's nine (knots: Noah's, Chen and Dudhia 2001)") + map_note
                    + f"; {dropped} land points are land ice or blended with it and give no soil moisture" + snow_note)
    return sf


# ------------------------------------------------------------------------------------------------ the GFS surface analysis itself
SFCANL_FIELDS = ("tmpsfc", "icec", "tref", "tisfc", "icetk", "weasd", "snod", "cnwat", "orog", "tmp2m", "spfh2m",
                 "sfcr")


def same_cycle_sfcanl(ctx) -> Path | None:
    """The GFS surface analysis the init fetched for its own cycle, when the start is that cycle (lead 0)."""
    if int(ctx.receipt.get("lead_hours") or 0) != 0:
        return None
    for product in ctx.receipt.get("products") or []:
        path = Path(product.get("file") or "")
        if path.name.endswith("sfcanl.nc") and path.is_file():
            return path
    return None


def from_sfcanl(ctx, sfcanl: Path, extra_file: Path) -> SourceFields:
    """The GFS surface analysis on its own grid: every state field, its soil and its own soil types' knots (the
    target's table, so the moisture keeps its value), with the GDEX file's ozone."""
    from netCDF4 import Dataset
    with Dataset(sfcanl) as d:
        d.set_auto_mask(False)

        def get(name):
            v = d[name]
            return np.asarray(v[0] if v.ndim == 3 else v[:], np.float64)
        lat = np.asarray(d["grid_yt"][:], np.float64)
        lon = np.asarray(d["grid_xt"][:], np.float64)
        if np.ndim(d["lat"]) == 2 and abs(lat[0]) < 2 and lat.size > 1 and np.all(np.diff(lat) == 1):
            lat = np.asarray(d["lat"][:, 0], np.float64)
            lon = np.asarray(d["lon"][0, :], np.float64)
        mask = np.rint(get("land"))
        fields = {name: get(name) for name in SFCANL_FIELDS if name in d.variables}
        sf = SourceFields(lat=lat, lon=lon, land_fraction=(mask == 1).astype(np.float64), fields=fields,
                          soil_bounds_m=((0.0, 0.1), (0.1, 0.4), (0.4, 1.0), (1.0, 2.0)),
                          soil_temperature=np.stack([get(f"soilt{i}") for i in range(1, 5)]),
                          soil_moisture=np.stack([get(f"soilw{i}") for i in range(1, 5)]),
                          soil_liquid=np.stack([get(f"soill{i}") for i in range(1, 5)]))
        sotyp = get("sotyp")
    statsgo = statsgo_knots()
    sf.soil_knots, usable = soil_knots_for(sotyp, mask == 1, "statsgo", statsgo=statsgo)
    drop_land_ice(sf, usable, float(np.max([k[3] for k in statsgo if k[3] < 1.0])))
    sf.ozone = Ozone("met", extra_file) if has_ozone(extra_file) else None
    sf.notes.append(f"the GFS surface analysis of the start ({sfcanl.name}) on its own grid and the GDEX file's "
                    "ozone: the same start as from the gfs source")
    return sf


# ------------------------------------------------------------------------------------------------ rows
def provide_cfs(ctx) -> SourceFields:
    return from_grib_file(ctx, decode_extra(ctx, product_file(ctx)))


def provide_gfs_gdex(ctx) -> SourceFields:
    extra_file = decode_extra(ctx, product_file(ctx))
    sfcanl = same_cycle_sfcanl(ctx)
    if sfcanl is not None:
        return from_sfcanl(ctx, sfcanl, extra_file)
    return from_grib_file(ctx, extra_file)


SUBSTITUTES = {"tref": "skin-over-water", "tisfc": "skin-over-ice", "sfcr": "gfs-donor", "snod": "gfs-donor",
               "cnwat": "gfs-donor", "icetk": "gfs-donor", "tmp2m": "gfs-donor", "spfh2m": "gfs-donor",
               "soil_liquid": "koren-ck0", "ozone": "ozone-climatology"}

ROWS = {
    "cfs": Row(provide=provide_cfs, substitutes=dict(SUBSTITUTES), soil_below="refuse", moisture_scaling="knots",
               about="NCEP CFSv2 analysis (0.5 degree pgrbh00): its own surface, Noah soil (Zobler types) and O3MR"),
    "gfs-gdex": Row(provide=provide_gfs_gdex, substitutes=dict(SUBSTITUTES), soil_below="refuse",
                    moisture_scaling="knots",
                    about="GFS at NCAR GDEX: the GFS surface analysis of the cycle when the init holds it, else the "
                          "0.25 degree file's own surface and soil; O3MR from the GDEX file"),
}
