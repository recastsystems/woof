"""Where a start's snow comes from, and how a coarse source's snow lands on the model grid.

Four things, each used by every route that needs it:

* :func:`place_snow_by_height` applies the shared rule (:mod:`woof.ingest.snow_by_height`) to a source whose mapping
  asks for it, at the end of the horizontal mapping;
* :func:`snow_depth_from_density` turns a source's snow water and snow density into its snow depth;
* :func:`gfs_snow_factor` doubles the snow water of NCEP's global files, as WPS and the GFS route do;
* :func:`announce_bare_ground` and :func:`announce_borrowed_snow` say it when a start has no snow at all, or has
  another analysis's.

A mapping asks for the rule with its ``snow_depth`` initialization policy, one of :data:`PLACED_BY_HEIGHT_POLICIES`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from woof.ingest.snow_by_height import COVERED_MM, ground_by_height, snow_by_height

#: ``initialization_policies["snow_depth"]`` of a source whose snow is placed by height.  The first is a source that
#: publishes snow water (and perhaps density) but no depth, the second one that publishes the depth as well; its depth
#: is lowered by the same share as its water.
PLACED_BY_HEIGHT_POLICIES = (
    "from_snow_water_placed_by_height",
    "published_depth_placed_by_height",
)


#: The packaged tables, by mapping name, that read the snow water of NCEP's global model, as a source or as the lender
#: of one: GFS, GDAS, GEFS (versions 11 and 12) and its reforecast.  NCEP writes that field at half the water WRF takes,
#: and WPS doubles it in every file it names NCEP GFS or NCEP GEFS (ungrib/src/rrpr.F: generating process 81, 82, 96 and
#: 107).  Doubled, each of them is nearer to SNODAS's observed snow water (docs/public/SOURCES.md).  WPS leaves the
#: reanalyses made with GFS as published, so 20CRv3 is not here.
GFS_SNOW_WATER_TABLES = frozenset({
    "ncep-gfs-pgrb2-0p25-canonical-pressure",
    "ncep-gdas-pgrb2-0p25-grib2-native",
    "ncep-gefs-atmos-member-pgrb2a-plus-pgrb2b-half-degree",
    "ncep-gefs-v11-one-degree-member-pgrb2a-plus-pgrb2b",
    "ncep-gefs-v11-flat-one-degree-member-pgrb2a-plus-pgrb2b",
    "noaa-gefsv12-retrospective-mixed-grid-member",
    "earth2-gfs-physical-analysis-donor",
    "gdas-pgrb2-0p25-analysis-donor-grib2-native",
})


def snow_lenders(contributing) -> tuple[str, ...]:
    """The contributing sources that gave a start its snow water; none where the source's own files have it."""

    return tuple(str(record.get("source_id")) for record in contributing or ()
                 if "snow_water_equivalent" in (record.get("fields") or ())
                 and dict(record.get("alignment") or {}).get("status") != "UNPUBLISHED")


def has_gfs_snow_water(source_id, contributing=()) -> bool:
    """Whether a start's snow water is the field NCEP's global model publishes."""

    return any(name in GFS_SNOW_WATER_TABLES for name in (snow_lenders(contributing) or (source_id,)))


def source_reads_gfs_snow(source) -> bool:
    """Whether a registered source's packaged tables can give its start GFS's snow water, as their own or on loan."""

    import json

    from woof.source_adapters import get_source_adapter
    from woof.source_authorities import packaged_authorities
    try:
        tables = packaged_authorities(get_source_adapter(str(source)).packaged_profile)
        mapping, composition = (json.loads(Path(tables[name]).read_text(encoding="utf-8"))
                                for name in ("mapping", "composition"))
    except (KeyError, OSError, ValueError):
        return False
    return has_gfs_snow_water(mapping["name"], dict(composition.get("field_sources") or {}).values())


def gfs_snow_factor(source_id, contributing=(), *, convention="wps") -> float:
    """What the published snow water is multiplied with: 2 for NCEP's global field, 1 for any other.

    THE BREAKAGE THIS PREVENTS: a start on the AIFS or the GDAS feed began with half the snow water of a GFS start of the
    same cycle, because only the GFS route's own decoder applied WPS's rule.  ``convention`` is the config's
    ``gfs_snow_convention``; "raw" keeps the published water on every route.
    """

    if convention not in ("wps", "raw"):
        raise ValueError("gfs_snow_convention must be 'wps' or 'raw'")
    if convention == "raw" or not has_gfs_snow_water(source_id, contributing):
        return 1.0
    _say(("gfs-water",), "snow: the snow water is NCEP's global field and is doubled, as WPS doubles it ([ingest] "
                         "gfs_snow_convention = \"raw\" keeps it as published)")
    return 2.0


def snow_convention_from_config(path, data) -> str:
    """The config's ``gfs_snow_convention``, for a route that takes every source and names none."""

    from woof.case_data import gfs_preparation_policy_from_config
    return gfs_preparation_policy_from_config(path, data)["gfs_snow_convention"]


def placed_by_height(policies) -> bool:
    """Whether a mapping's initialization policies ask for the rule."""

    return dict(policies or {}).get("snow_depth") in PLACED_BY_HEIGHT_POLICIES


@dataclass(frozen=True)
class SnowStatics:
    """What the rule needs of the model grid: its terrain (m) and the land-use map's ice."""

    height: np.ndarray
    land_ice: np.ndarray

    @classmethod
    def for_route(cls, *, terrain, lu_index, landuse_attrs):
        height = np.asarray(terrain, dtype=np.float64)
        ice = np.asarray(lu_index) == int(landuse_attrs["ISICE"])
        if height.shape != ice.shape:
            raise ValueError("snow placement: terrain and land-use shapes differ")
        return cls(height=height, land_ice=ice)


def four_points(y, x, shape):
    """Flat indices and weights (4, cells) of the source points round fractional row ``y`` and column ``x``."""

    ny, nx = shape
    y, x = np.asarray(y, dtype=np.float64).ravel(), np.asarray(x, dtype=np.float64).ravel()
    row = np.clip(np.floor(y).astype(np.int64), 0, max(ny - 2, 0))
    col = np.clip(np.floor(x).astype(np.int64), 0, max(nx - 2, 0))
    fy, fx = y - row, x - col
    up, right = np.minimum(row + 1, ny - 1), np.minimum(col + 1, nx - 1)
    index = np.stack((row * nx + col, row * nx + right, up * nx + col, up * nx + right))
    weight = np.stack(((1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx))
    return index, weight


def place_snow_by_height(mapped, source, *, y, x, land, statics, soil_name):
    """The mapped ``SNOW``, ``SNOWH``, ``SKINTEMP`` and soil temperature with the rule applied.

    ``mapped`` and ``source`` are host arrays by metgrid name, on the model's mass grid and on the source's own;
    ``y``/``x`` are the mass points in source rows and columns, ``land`` the model's land.  Returns ``(changed fields,
    counts)``, both empty when no cell changes.

    The ground of a cell that loses its snow is taken from the bare points at the height of the source's terrain under
    the cell, not at the model's: the soil router's elevation adjustment moves every column from the one to the other
    afterwards, so it arrives at the model's height with the lapse applied once.
    """

    water = np.asarray(source["SNOW"], dtype=np.float64)
    top_soil = np.asarray(source[soil_name], dtype=np.float64)[0]
    # A land point without a soil temperature (a source cell the producer left masked) says nothing about the ground
    # there, so it takes no part, like sea and lake points.
    source_land = (np.asarray(source["LANDSEA"], dtype=np.float64) > 0.5) & np.isfinite(top_soil) & np.isfinite(water)
    if not (source_land & (water >= COVERED_MM)).any():
        return {}, {}
    land = np.asarray(land, dtype=bool)
    cells = np.flatnonzero(land.ravel())
    index, weight = four_points(np.asarray(y).ravel()[cells], np.asarray(x).ravel()[cells], water.shape)
    point_land, point_snow = source_land.ravel()[index], water.ravel()[index]
    covered = point_land & (point_snow >= COVERED_MM)
    differ = covered.any(axis=0) & (point_land & ~covered).any(axis=0)
    if not differ.any():
        return {}, {}
    cells, index, weight = cells[differ], index[:, differ], weight[:, differ]
    point_land, point_snow = point_land[:, differ], point_snow[:, differ]
    point_height = np.asarray(source["SOURCE_OROGRAPHY"], dtype=np.float64).ravel()[index]
    before = np.asarray(mapped["SNOW"], dtype=np.float64).ravel()[cells]
    after = snow_by_height(
        before, point_snow=point_snow, point_height=point_height, point_soil_c=top_soil.ravel()[index] - 273.15,
        point_land=point_land, height=statics.height.ravel()[cells], land_ice=statics.land_ice.ravel()[cells])
    changed = after < before
    if not changed.any():
        return {}, {}
    cells, index, weight = cells[changed], index[:, changed], weight[:, changed]
    point_land, point_snow, point_height = point_land[:, changed], point_snow[:, changed], point_height[:, changed]
    before, after = before[changed], after[changed]
    kept = after / before
    under = np.asarray(mapped["SOURCE_OROGRAPHY"], dtype=np.float64).ravel()[cells]

    def scattered(name, values, layer=None):
        field = out.get(name)
        if field is None:
            field = out[name] = np.array(mapped[name], dtype=np.float64, copy=True)
        target = field if layer is None else field[layer]
        target.reshape(-1)[cells] = values

    def ground(old, values):
        bare = ground_by_height(point_value=values.ravel()[index], point_snow=point_snow, point_height=point_height,
                                point_land=point_land, weight=weight, height=under)
        return np.where(np.isfinite(bare), kept * old + (1.0 - kept) * bare, old)

    out: dict[str, np.ndarray] = {}
    scattered("SNOW", after)
    if "SNOWH" in mapped:
        scattered("SNOWH", kept * np.asarray(mapped["SNOWH"], dtype=np.float64).ravel()[cells])
    scattered("SKINTEMP", ground(np.asarray(mapped["SKINTEMP"], dtype=np.float64).ravel()[cells],
                                 np.asarray(source["SKINTEMP"], dtype=np.float64)))
    soil, source_soil = np.asarray(mapped[soil_name]), np.asarray(source[soil_name], dtype=np.float64)
    for layer in range(source_soil.shape[0]):
        scattered(soil_name, ground(np.asarray(soil[layer], dtype=np.float64).ravel()[cells], source_soil[layer]),
                  layer)
    total = np.asarray(mapped["SNOW"], dtype=np.float64)[land]
    return out, {
        "placed_by_height": int(cells.size),
        "cleared_by_height": int(np.count_nonzero((before >= COVERED_MM) & (after < COVERED_MM))),
        "land_mean_before_g_m2": int(round(1000.0 * float(total.mean()))),
        "land_mean_after_g_m2": int(round(1000.0 * float((total.sum() - (before - after).sum()) / total.size))),
    }


def snow_depth_from_density(water, density):
    """Snow depth (m) from snow water (kg m-2) and the producer's own snow density (kg m-3); none without snow."""

    water, density = np.asarray(water, dtype=np.float64), np.asarray(density, dtype=np.float64)
    if water.shape != density.shape:
        raise ValueError("snow water and snow density are on different grids")
    snowy = water > 0.0
    if not (np.isfinite(density[snowy]).all() and (density[snowy] >= 10.0).all() and (density[snowy] <= 1000.0).all()):
        raise ValueError("snow density under snow is missing or outside 10..1000 kg m-3")
    depth = np.where(np.isfinite(water), 0.0, np.nan)
    depth[snowy] = water[snowy] / density[snowy]
    return depth


_SAID: set[tuple] = set()


def _say(key, text) -> None:
    if key in _SAID:
        return
    _SAID.add(key)
    print(text, file=sys.stderr, flush=True)


def announce_placement(counts, *, source, shape) -> None:
    """Say once per domain what the rule did."""

    if counts:
        _say(("placed", tuple(shape), source),
             f"snow: {source or 'the source'}'s snow placed by height on the {shape[0]}x{shape[1]} grid: "
             f"{counts['placed_by_height']} land cell(s) between points with and without snow lowered, "
             f"{counts['cleared_by_height']} of them to bare ground; mean snow water over land "
             f"{counts['land_mean_before_g_m2'] / 1000:.2f} to {counts['land_mean_after_g_m2'] / 1000:.2f} mm")


def announce_bare_ground(source=None) -> None:
    """Say that a start has no snow field, so its ground begins without snow.

    Named by whoever knows the source first (the mapped plan review, before anything is decoded); the soil router asks
    again for every route and says it only where nobody has.
    """

    if source is None and any(key[0] == "bare" for key in _SAID):
        return
    _say(("bare", source),
         f"warning: snow: the ground begins bare: {source or 'this source'} gives no snow water and no snow depth, so "
         "every land cell starts without snow, except where an observed snow analysis covers it (SNODAS over the "
         "contiguous US)")


def announce_open_sea(source) -> None:
    """Say that a start has no sea-ice field, so its ice cells begin as open water."""

    _say(("open-sea", source),
         f"warning: sea ice: the sea begins without ice: {source} gives no sea ice, so every water cell starts as open "
         "water at the source's own surface temperature")


def announce_borrowed_snow(records) -> None:
    """Say which analysis a start's snow water comes from when it is not the source's own."""

    for record in records:
        if "snow_water_equivalent" not in (record.get("fields") or ()):
            continue
        if dict(record.get("alignment") or {}).get("status") == "UNPUBLISHED":
            continue
        files = ", ".join(str(row.get("path")).replace("\\", "/").rsplit("/", 1)[-1] for row in record.get("data", ()))
        also = " and sea ice" if "sea_ice_fraction" in record["fields"] else ""
        _say(("borrowed", files),
             f"snow: the source's files carry no snow water; snow water{also} come from {files} "
             f"({record.get('source_id')})" if also else
             f"snow: the source's files carry no snow water; it comes from {files} ({record.get('source_id')})")
