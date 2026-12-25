"""A start's snow depth from its source, in place of one fixed density.

MPAS's init reads a source's snow water and no depth: it lays every snow at 200 kg/m3. Fresh snow is half as dense, so a
start had about half its source's depth: from HRRR of 10 December 2025 14Z in southern Michigan 5.2 in where HRRR has 9.
This runs on the finished start. Each cell with snow takes the density of the source's own snow at its four points,
weighted by their water, and its depth is its water over that density; no snow, no depth. So depth, density and the cover
that a land model makes from them agree, at the edge of a snow field too. The density is held to the range RUC itself
keeps. Where the source gives water only, the snow lies at 200 kg/m3; where it gives a depth only (GEM RDPS), the decoder
makes the water at 200 kg/m3, and that depth comes back.

The first guess carries the published depth as SNOD, or the published density as SNOW_DEN, beside what the start programs
read. They read neither, so their own arithmetic, and a comparison with MPAS-A or NOAA's fork, is as it was.

GFS's snow water is doubled, as WPS doubles it: over the US on ten winter days of 2024 to 2026 it was 77 % under the
observed snow water of SNODAS as published and 53 % under doubled; the average is nearer doubled on every day and at
every density GFS gives, and the mean absolute error over all points falls from 51.3 to 45.8 mm. A source without snow
takes GFS's as a donor, whose water WPS's rule did not reach; it is doubled here. So is the water that woof's
source-intermediate writes as published (double_exported). ``WOOF_HEX_GFS_SNOW_CONVENTION=raw`` keeps every one of
them as published, as woof's own ``gfs_snow_convention = "raw"`` does; a depth that the file gives is the same either
way.

On sea ice the water stays as published (sea_ice_as_published). GFS's ice model keeps its snow at 330 kg/m3 and the file
gives water and depth in that ratio at 97 to 99 of 100 Arctic points; doubled, that snow weighs 660 kg/m3, which is ice
and air, not snow. The comparison with SNODAS above is one over land.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .netcdf_lock import NETCDF

ENV = "WOOF_HEX_SNOW_DEPTH"
CHOICES = ("source", "mpas")
#: kg/m3: what MPAS's init lays every snow at, and the range RUC keeps (module_sf_ruclsm).
MPAS_DENSITY, DENSITY_RANGE = 200.0, (58.8, 500.0)
#: The words the decode tables give the depth that comes with a donated GFS snow water (Vtable.ECMWF-OD.rw,
#: Vtable.ECMWF-AIFS-ENS.rw). The water itself cannot say so: the decoder writes it under the words of ECMWF's own.
GFS_DONOR = "GFS donor"
#: What a start does with the snow water of NCEP's global model: woof's option of the same name, and its two words.
GFS_ENV, GFS_CONVENTIONS = "WOOF_HEX_GFS_SNOW_CONVENTION", ("wps", "raw")
#: woof's tables, by name, that read that water, for an engine before 3.0.19, which does not name them itself.
GFS_TABLES = frozenset({
    "ncep-gfs-pgrb2-0p25-canonical-pressure",
    "ncep-gdas-pgrb2-0p25-grib2-native",
    "ncep-gefs-atmos-member-pgrb2a-plus-pgrb2b-half-degree",
    "ncep-gefs-v11-one-degree-member-pgrb2a-plus-pgrb2b",
    "ncep-gefs-v11-flat-one-degree-member-pgrb2a-plus-pgrb2b",
    "noaa-gefsv12-retrospective-mixed-grid-member",
    "earth2-gfs-physical-analysis-donor",
    "gdas-pgrb2-0p25-analysis-donor-grib2-native",
})
#: The public stores a source row may name for its snow density (decode.snow_density), when its file has none.
DENSITY_STORES = ("era5-arco",)
#: kg/m2: a cell is flagged as snow covered from here on, as MPAS's init does.
COVERED_MM = 10.0
_WATER, _DEPTHS, _LAND = "SNOW", ("SNOD", "SNOW_DEN", "SNOWH"), "LANDSEA"


def choice() -> tuple[str, str]:
    """(source or mpas, who chose it)."""
    from . import numerics
    named = os.environ.get(ENV, "").strip().lower()
    if named:
        if named not in CHOICES:
            raise ValueError(f"{ENV}={named!r} is not one of {', '.join(CHOICES)}")
        return named, ENV
    return ("mpas", "strict numerics") if numerics.is_strict() else ("source", "default")


def gfs_convention() -> str:
    """wps (the default: the water is doubled) or raw (as published)."""
    named = os.environ.get(GFS_ENV, "").strip().lower() or "wps"
    if named not in GFS_CONVENTIONS:
        raise ValueError(f"{GFS_ENV}={named!r} is not one of {', '.join(GFS_CONVENTIONS)}")
    return named


def scale_snow(met, factor, names=(_WATER,), sea_only=False) -> int:
    """Multiply a first guess's snow in place, missing points apart; how many fields were there. ``sea_only``: at the
    points that the file's own land mask calls sea, where snow lies on ice; no field where it has no mask on that grid."""
    from .soil_handover import _encoded_field
    from .wps_intermediate import WpsIntermediateReader
    wanted = set(names) | ({_LAND} if sea_only else set())
    with WpsIntermediateReader(met) as reader:
        found, endian = [field for field in reader.iter_fields(include=wanted) if field.field in wanted], reader.endian
    fields, land = [field for field in found if field.field in names], [field for field in found if field.field == _LAND]
    if sea_only:
        same = lambda a, b: (a.projection, a.nx, a.ny) == (b.projection, b.nx, b.ny)
        fields = [field for field in fields if land and same(field, land[0])]
    here = land[0].values < 0.5 if sea_only and fields else True
    new = [_encoded_field(Path(met), field, np.where(here & (np.abs(field.values) < 1e20), field.values * np.float32(factor),
                                                     field.values), field.field, endian, field.map_source) for field in fields]
    with Path(met).open("r+b") as out:
        for field, record in zip(fields, new):
            out.seek(field.record_offset)
            out.write(record)
    return len(fields)


def keep_published(met, rules) -> dict | None:
    """Take back the doubling that the decoder reports in ``rules``: all of it under ``raw``, on sea ice under ``wps``.
    None when it did not double, or when nothing is taken back. The decoder's own depth (SNOWH) is the water at 200 kg/m3,
    so it goes back with it."""
    if not doubled_by_the_decoder(rules):
        return None
    if gfs_convention() == "wps":
        ice = sea_ice_as_published(met)
        return None if ice is None else {"convention": "wps", **ice}
    return {"convention": "raw", "chosen_by": GFS_ENV, "fields": scale_snow(met, 0.5, (_WATER, "SNOWH"))}


def sea_ice_as_published(met) -> dict | None:
    """Take the doubling of GFS's snow water back on sea ice; None where the start keeps MPAS's own snow.

    THE BREAKAGE THIS PREVENTS (22 Dec 2026): a plain GFS start had twice GFS's snow water on sea ice, 181 mm for 90.5 in
    the Arctic on 21 May 2024 (120 km globe), at 500 kg/m3, the most this module lets a density be. MPAS's sea-ice scheme
    lays it at 200 with the first snowfall, so an hour into the forecast the ice had 0.82 m of snow where GFS has 0.30.
    Strict numerics and ``WOOF_HEX_SNOW_DEPTH=mpas`` keep the doubling everywhere, as WPS does.
    """
    if gfs_convention() != "wps" or choice()[0] == "mpas":
        return None
    fields = scale_snow(met, 0.5, (_WATER, "SNOWH"), sea_only=True)
    return {"sea_ice": "as published" if fields else "doubled: the first guess has no land mask on the snow's grid"}


def doubled_by_the_decoder(rules) -> bool:
    """Whether the decoder reports that it doubled the snow water."""
    return any(rule["rule"] == "snow_water_equivalent_doubling" and rule["applied"] for rule in rules)


def snow_tables(composed) -> set:
    """The names of the woof tables that the snow water of a composed source comes from: its lenders', else its own."""
    composed = Path(composed)
    evidence = composed / "composition.json"
    records = json.loads(evidence.read_text(encoding="utf-8")).get("contributing_sources", []) if evidence.is_file() else []
    lenders = {str(record["source_id"]) for record in records if "snow_water_equivalent" in (record.get("fields") or ())
               and (record.get("alignment") or {}).get("status") != "UNPUBLISHED"}
    return lenders or {json.loads((composed / "frames.json").read_text(encoding="utf-8"))["frames"][0]["header"]["source_id"]}


def double_exported(met, composed) -> dict | None:
    """Double the snow water of a first guess that woof's source-intermediate wrote, where it is NCEP's global field.

    THE BREAKAGE THIS PREVENTS (20 Dec 2026): that command writes the water as published, so a start from HAFS, from GFS
    with a storm merge or source parameters, or from an AI model on GFS's land had half the snow water of a plain GFS
    start of the same cycle.
    """
    try:
        from woof.ingest.snow_placement import GFS_SNOW_WATER_TABLES as named
    except ImportError:
        named = GFS_TABLES
    found = sorted(snow_tables(composed) & set(named))
    if not found:
        return None
    convention = gfs_convention()
    return {"tables": found, "convention": convention,
            "doubled": bool(scale_snow(met, 2.0)) if convention == "wps" else False, **(sea_ice_as_published(met) or {})}


def add_stored_density(row, met, valid, work, *, fetch=None):
    """The snow density of a source whose file holds its snow water alone, read from that source's public store for the
    same hour and added to the first guess as SNOW_DEN; the receipt, None for a row that names no store.

    THE BREAKAGE THIS PREVENTS (20 Dec 2026): the keyless ERA5 file has no density, so its starts lay ERA5's snow at
    200 kg/m3 while the same reanalysis from the Copernicus store started with its own density.
    """
    if row["decode"].get("snow_density") is None:
        return None
    from .gfs_v17_rows import era5
    record = {"store": row["decode"]["snow_density"], "applied": False}
    if choice()[0] == "mpas":
        return {**record, "reason": "MPAS's snow depth is asked for, which reads no density"}
    if fetch is None and era5._offline():
        return {**record, "reason": "WOOF_OFFLINE=1 forbids reading the store: the snow lies at 200 kg/m3"}
    from netCDF4 import Dataset
    from .soil_handover import _encoded_field
    from .wps_intermediate import WpsIntermediateReader
    path = (fetch or era5.fetch_arco_extras)(valid, ["snow_density"], Path(work) / "snow-density.nc")
    with NETCDF, Dataset(path) as data:
        data.set_auto_mask(False)
        latitude, longitude, density = (np.asarray(data[name][:], np.float64) for name in ("latitude", "longitude", "SNOW_DEN"))
        if "missing__SNOW_DEN" in data.variables:
            density = np.where(np.asarray(data["missing__SNOW_DEN"][:]) != 0, 0.0, density)
    with WpsIntermediateReader(met) as reader:
        snow, endian = next(reader.iter_fields(include={_WATER})), reader.endian
    grid = snow.projection
    here = era5.on_grid(latitude, longitude, density[0], grid.start_latitude + grid.delta_latitude * np.arange(snow.ny),
                        grid.start_longitude + grid.delta_longitude * np.arange(snow.nx))
    here = np.where(np.isfinite(here), here, 0.0)
    with Path(met).open("ab") as out:
        out.write(_encoded_field(Path(met), snow, here.T, "SNOW_DEN", endian, snow.map_source, units="kg m-3",
                                 description="Snow density"))
    return {**record, "applied": True, "field": "SNOW_DEN", "points": int((here > 0).sum())}


def source_snow(met) -> dict:
    """The snow of a first guess: ``grid``, ``water`` (kg/m2) and ``depth`` (m), None where it has none, ``why`` then, and
    whether the water is GFS's, donated. Water and depth are zero at a point that does not have both."""
    from .wps_intermediate import WpsIntermediateReader
    names = (_WATER, *_DEPTHS)
    with WpsIntermediateReader(met) as reader:
        found = [field for field in reader.iter_fields(include=set(names)) if field.field in names]
    fields = {field.field: field for field in found}
    snow, other = fields.get(_WATER), next((fields[name] for name in _DEPTHS if name in fields), None)
    out = {"grid": None, "water": None, "depth": None, "why": None,
           "donor": snow is not None and other is not None and GFS_DONOR in other.description}
    if other is None or snow is None:
        return {**out, "why": "the source gives " + ("no snow water" if snow is None else "snow water and no depth")}
    grid, shape = other.projection, (other.nx, other.ny)
    if len(fields) != len(found) or grid.name != "latlon" or (snow.projection, snow.nx, snow.ny) != (grid, *shape):
        return {**out, "why": "the source's snow water and depth are not one field each on one latitude-longitude grid"}
    water, depth = (np.asarray(field.values, dtype=np.float64) for field in (snow, other))
    if other.field == "SNOW_DEN":
        depth = np.divide(water, depth, out=np.zeros_like(water), where=(depth > 10) & (depth < 1000))
    snowy = (water > 0) & (depth > 0) & (water < 1e5) & (depth < 1e3)
    if not snowy.any():
        return {**out, "why": "the source has no snow point with a depth"}
    ratio = water[snowy] / depth[snowy]
    if ratio.max() - ratio.min() < 1e-4 * ratio.max():
        return {**out, "why": f"the source gives one of water and depth; the decoder made the other at {ratio.mean():.0f} kg/m3"}
    return {**out, "grid": (grid, shape), "water": np.where(snowy, water, 0.0), "depth": np.where(snowy, depth, 0.0)}


def times_on_land(source) -> float:
    """What ``place_depth`` multiplies the snow water of a start's land with: 2 for GFS's as a donor (``source_snow``)."""
    return 2.0 if source["donor"] and gfs_convention() == "wps" and choice()[0] != "mpas" else 1.0


def at_cells(grid, latitude, longitude, *fields):
    """Each field at the cells, from the four points round each, by distance; zero outside a regional source."""
    (grid, (nx, ny)), turn = grid, 360.0 / abs(grid[0].delta_longitude)
    x = ((longitude - grid.start_longitude) / grid.delta_longitude + grid.start_i - 1) % turn
    y = np.clip((latitude - grid.start_latitude) / grid.delta_latitude + grid.start_j - 1, 0.0, ny - 1.0)
    i, j = np.floor(x).astype(np.int64), np.minimum(np.floor(y).astype(np.int64), ny - 2)
    inside = (nx >= turn - 0.5) | (i < nx - 1)
    i, u, v = np.where(inside, i, 0), x - np.floor(x), y - j
    east = (i + 1) % nx
    return [np.where(inside, (1 - v) * ((1 - u) * values[i, j] + u * values[east, j])
                     + v * ((1 - u) * values[i, j + 1] + u * values[east, j + 1]), 0.0) for values in fields]


def mpas_depth(snow):
    """MPAS's own arithmetic (mpas_atmphys_initialize_real), word for word: 5 m of snow for 1 m of water."""
    return np.float32(snow) * np.float32(5.0) / np.float32(1000.0)


def place_depth(init, met, placed=None):
    """Give a start's snow its source's depth; the receipt. ``mpas`` leaves the file as the start program wrote it.

    ``placed``: ``cells`` and their ``kg_m3`` where ``snow_placement`` took a glacier's ice away and with it its density."""
    from netCDF4 import Dataset

    wanted, chosen_by = choice()
    record = {"schema": "hex.snow-depth/v1", "applied": False, "choice": wanted, "chosen_by": chosen_by}
    if wanted == "mpas":
        return {**record, "depth": "as the start program wrote it: the snow water at 200 kg/m3, unless it read a depth itself"}
    with NETCDF, Dataset(init, "r+") as data:
        data.set_auto_maskandscale(False)
        missing = [name for name in ("snow", "snowh", "snowc", "latCell", "lonCell") if name not in data.variables]
        if missing:
            return {**record, "reason": f"the start has no {', '.join(missing)}"}
        flat = lambda name: np.asarray(data[name][...]).reshape(-1)
        old = {name: flat(name) for name in ("snow", "snowh", "snowc")}
        source = source_snow(Path(met))
        if source["why"]:
            record["reason"] = source["why"]
        cells = np.flatnonzero(old["snow"] > 0)
        if not cells.size:
            return {**record, "reason": "the start has no snow"}
        where = (np.degrees(flat(name)[cells].astype(np.float64)) for name in ("latCell", "lonCell"))
        times = times_on_land(source)
        # On sea ice GFS's water is right as published (sea_ice_as_published); a start without a land mask has it doubled.
        times = np.where(flat("landmask")[cells] == 0, 1.0, times) if "landmask" in data.variables else np.full(cells.size, times)
        snow, cover = old["snow"].copy(), old["snowc"].copy()
        density = np.full(cells.size, np.nan)
        if source["water"] is not None:
            water, deep = at_cells(source["grid"], *where, source["water"], source["depth"])
            density = np.divide(times * water, deep, out=density, where=(water > 0) & (deep > 0))
        if placed:
            whole = np.full(old["snow"].size, np.nan)
            whole[placed["cells"]] = placed["kg_m3"]
            density = np.where(np.isfinite(whole[cells]), whole[cells], density)
            record["cells_beside_a_glacier"] = int(np.isfinite(whole[cells]).sum())
        if source["donor"]:
            record["snow_water"] = ("GFS's, doubled as WPS doubles it, on sea ice as published" if (times == 2.0).any()
                                    else "GFS's, as published")
        if (times == 2.0).any():
            snow[cells] *= times.astype(np.float32)
            cover[cells] = snow[cells] >= COVERED_MM
        depth, known, held = np.where(snow > 0, mpas_depth(snow), np.float32(0)), np.isfinite(density), np.clip(density, *DENSITY_RANGE)
        depth[cells[known]] = snow[cells[known]] / held[known]
        for name, values in (("snow", snow), ("snowh", depth), ("snowc", cover)):
            if not np.array_equal(values, old[name]):
                data[name][...] = values.reshape(data[name].shape)
    mean = lambda values: round(100 * float(values[cells].astype(np.float64).mean()), 2)
    total = lambda values: float(values[cells].astype(np.float64).sum())
    record.update(applied=bool(source["donor"] or known.any()), cells_with_snow=int(cells.size),
                  cells_with_the_sources_density=int(known.sum()), cells_at_200_kg_m3=int((~known).sum()),
                  cells_held_to_the_density_range=int((held != density)[known].sum()),
                  mean_depth_cm={"start_program": mean(old["snowh"]), "now": mean(depth)},
                  mean_density_kg_m3=round(total(snow) / total(depth), 1))
    if not known.any():
        record["depth"] = f"the snow water at {MPAS_DENSITY:.0f} kg/m3"
    return record
