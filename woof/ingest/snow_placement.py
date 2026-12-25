"""Where a start's snow comes from, and how a coarse source's snow lands on the model grid.

Five things, each used by every route that needs it:

* :func:`place_snow_by_height` applies the shared rule (:mod:`woof.ingest.snow_by_height`) to a source whose mapping
  asks for it, at the end of the horizontal mapping, and :func:`place_era5_snow` to ERA5's native files;
* :func:`source_snow_depth` gives a start the snow depth of its source, in agreement with the snow water;
* :func:`snow_depth_from_density` turns a source's snow water and snow density into that depth;
* :func:`gfs_snow_factor` doubles the snow water of NCEP's global files, as WPS and the GFS route do;
* :func:`announce_bare_ground` and :func:`announce_borrowed_snow` say it when a start has no snow at all, or has
  another analysis's.

A mapping asks for the rule with its ``snow_depth`` initialization policy, one of :data:`PLACED_BY_HEIGHT_POLICIES`.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import sys

import numpy as np

from woof.ingest.snow_by_height import (
    COVERED_MM, average_of_points, beside_a_glacier, glacier_marks, ground_by_height, highest_mark, marks_by_height, snow_beside_glaciers,
    snow_by_height, warm_beside_glaciers)

#: ``initialization_policies["snow_depth"]`` of a source whose snow is placed by height.  The first is a source that
#: publishes snow water (and perhaps density) but no depth, the second one that publishes the depth, with the water or
#: alone (20CRv3's member files); its depth is lowered by the same share as its water.  The third is ERA5's model-level route, whose snow water is that of ERA5's
#: own pressure-level analysis.
PLACED_BY_HEIGHT_POLICIES = (
    "from_snow_water_placed_by_height",
    "published_depth_placed_by_height",
    "published_by_companion_pressure_level_source_not_borrowed_here",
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


def _snow_tables(source) -> tuple[str, ...]:
    """The names of the packaged tables that can give a registered source's start its snow, its own and its lenders'."""

    import json

    from woof.source_adapters import get_source_adapter
    from woof.source_authorities import packaged_authorities
    try:
        tables = packaged_authorities(get_source_adapter(str(source)).packaged_profile)
        mapping, composition = (json.loads(Path(tables[name]).read_text(encoding="utf-8"))
                                for name in ("mapping", "composition"))
    except (KeyError, OSError, ValueError):
        return ()
    return (mapping["name"], *snow_lenders(dict(composition.get("field_sources") or {}).values()))


def source_reads_gfs_snow(source) -> bool:
    """Whether a registered source's start can have GFS's snow water, its own or on loan."""

    tables = _snow_tables(source)
    return any(name in GFS_SNOW_WATER_TABLES for name in (tables[1:] or tables))


def unread_snow_depth_note(payload) -> str | None:
    """One WARNING for ``[ingest] snow_depth`` on a source whose start has one depth under either choice."""

    declared, fetch = payload.get("ingest"), payload.get("fetch")
    source = fetch.get("source") if isinstance(fetch, dict) else None
    if not isinstance(declared, dict) or "snow_depth" not in declared or source in (None, "gfs", "era5"):
        return None
    if any(name in GFS_SNOW_WATER_TABLES or name in WRF_LEAVES_OUT for name in _snow_tables(source)):
        return None
    return (f"go: WARNING [ingest] snow_depth = {declared['snow_depth']!r}: source {source!r} has one snow depth, its own, "
            "so the key changes nothing in this run. Remove it from [ingest] to silence this.")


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


#: kg/m3: the density real.exe lays a snow water at that comes without a depth (module_initialize_real.F: 5 m of snow for
#: 1 m of water), and the range RUC holds a snow density to (core/ruc.py).
WRF_SNOW_DENSITY, SNOW_DENSITY_RANGE = 200.0, (58.8, 500.0)
#: ``[ingest] snow_depth``; the first is the default.
SNOW_DEPTH_CHOICES = ("source", "wrf")
#: By the name of the table that gives a start its snow, as a source or as a lender: the record ``snow_depth = "wrf"``
#: leaves out, so that the snow lies at real.exe's 200 kg/m3.  The plain GFS route's decoder and ERA5's own route have
#: the same choice.  A source that is not here gives its start one depth under either choice.
WRF_LEAVES_OUT = {
    "ncep-gfs-pgrb2-0p25-canonical-pressure": "snow_depth",
    "earth2-gfs-physical-analysis-donor": "snow_depth",
    "earth2-ifs-physical-analysis-donor": "snow_density",
    "ecmwf-era5-arco-netcdf-analysis-donor": "snow_density",
    "ecmwf-era5-pressure-level-surface-donor-grib1-native": "snow_density",
    "msc-gdps-global-pressure-grib2-native": "snow_density",
    "msc-rdps-regional-pressure-grib2-native": "snow_density",
}


@dataclass(frozen=True)
class SnowChoices:
    """The config's words on what a start takes of its source: how NCEP's snow water is read, whose depth the snow has,
    and whether the source's cloud and rain are read (``cloud_fields``, woof.ingest.source_cloud)."""

    water: str = "wps"
    depth: str = SNOW_DEPTH_CHOICES[0]
    cloud: str = "source"

    @classmethod
    def from_config(cls, path, data) -> "SnowChoices":
        from woof.case_data import gfs_preparation_policy_from_config
        return cls.from_policy(gfs_preparation_policy_from_config(path, data))

    @classmethod
    def from_policy(cls, policy) -> "SnowChoices":
        return cls(water=policy["gfs_snow_convention"], depth=policy["snow_depth"], cloud=policy["cloud_fields"])

    @property
    def gfs_decoder(self) -> str:
        """What the GFS decoder is asked for (gfs_grib2_bridge.rs, SnowConvention)."""

        return ("wps-source-depth" if (self.water, self.depth) == ("wps", SNOW_DEPTH_CHOICES[0])
                else self.water)


def snow_depth_choice(data, declared=None) -> str:
    """``[ingest] snow_depth`` as declared; without it the source's own depth, and WRF's under ``wrf_compat``.

    ``water_temperature_policy = "wrf_compat"`` asks for the surface real.exe makes of the same files.  ``data`` is the
    case object, which carries the declaration where the caller holds no table.
    """

    declared = declared if declared is not None else getattr(data, "snow_depth", None)
    if declared is not None:
        return declared
    return "wrf" if getattr(data, "water_temperature_policy", None) == "wrf_compat" else SNOW_DEPTH_CHOICES[0]


def sea_ice_as_published(water, land):
    """NCEP's doubled snow water with the published one put back at the sea points, where snow lies on ice.

    THE BREAKAGE THIS PREVENTS (22 Dec 2026): GFS's ice model keeps its snow at 330 kg/m3, and the file gives water and
    depth in that ratio at 97 to 99 of 100 Arctic sea-ice points, so that water is not half of anything. Doubled, it
    weighed 660, was held to 500, and a start had twice GFS's snow water on all sea ice, 181 mm for 90.5 in the Arctic on
    21 May 2024. The comparison with SNODAS that the doubling rests on is one over land. ``snow_depth = "wrf"`` keeps the
    doubling everywhere, as WPS does.
    """

    water, land = np.asarray(water, dtype=np.float64), np.asarray(land, dtype=np.float64)
    if water.shape != land.shape:
        raise ValueError("snow water and the land mask are on different grids")
    return np.where(land < 0.5, 0.5 * water, water)


def source_snow_depth(water, depth):
    """The snow depth (m) that goes with ``water`` (kg m-2) at a source's points, from the depth the source gives.

    THE BREAKAGE THIS PREVENTS: a source's depth and water are two records, each rounded for itself, so a point can have
    water and no depth, or a depth of ice.  The land models divide the one by the other.  Here a point has the density
    of its own two values, held to the range RUC keeps; water without a depth lies at real.exe's 200 kg/m3, and a depth
    without water is none.  Mapped with the same weights, a cell then gets the density of its points by their water.
    """

    water, depth = np.asarray(water, dtype=np.float64), np.asarray(depth, dtype=np.float64)
    if water.shape != depth.shape:
        raise ValueError("snow water and snow depth are on different grids")
    out = np.where(np.isfinite(water), 0.0, np.nan)
    snowy = water > 0.0
    density = np.full(int(snowy.sum()), WRF_SNOW_DENSITY)
    given = depth[snowy] > 0.0
    density[given] = np.clip(water[snowy][given] / depth[snowy][given], *SNOW_DENSITY_RANGE)
    out[snowy] = water[snowy] / density
    return out


@dataclass(frozen=True)
class MappedSnow:
    """What a mapped start makes of its source's snow records.

    ``water_factor`` doubles NCEP's global snow water, on land (sea_ice_as_published); NCEP's depth is a record of its own, and is then made to agree
    with that water.  ``wrf`` is ``snow_depth = "wrf"``: no density is held to a range, and the record ``leaves_out`` is
    not read.  ``stray_depth``: a lender's depth beside the source's own water is another analysis's snow, and is not
    read either (IFS cycles of 20 November 2025 to 11 February 2026 publish water and no density).
    """

    water_factor: float = 1.0
    wrf: bool = False
    leaves_out: str | None = None
    stray_depth: bool = False

    @classmethod
    def of(cls, source_id, contributing, choices) -> "MappedSnow":
        names = snow_lenders(contributing) or (source_id,)
        return cls(water_factor=gfs_snow_factor(source_id, contributing, convention=choices.water),
                   wrf=choices.depth == "wrf",
                   leaves_out=next((WRF_LEAVES_OUT[name] for name in names if name in WRF_LEAVES_OUT), None),
                   stray_depth=any("snow_depth" in fields and "snow_water_equivalent" not in fields
                                   for fields in (record.get("fields") or () for record in contributing or ())))

    def fields(self, canonical) -> dict[str, np.ndarray]:
        """``SNOW`` and ``SNOWH`` from a frame's canonical fields, each only where the source gives it or its makings."""

        def read(name):
            if (name not in canonical or (self.wrf and name == self.leaves_out)
                    or (self.stray_depth and name == "snow_depth")):
                return None
            return np.asarray(canonical[name].values, dtype=np.float64)

        water, depth, density = (read(name) for name in ("snow_water_equivalent", "snow_depth", "snow_density"))
        if density is not None and canonical["snow_density"].units != "kg m-3":
            raise ValueError("snow_density must carry kg m-3")
        if water is not None and self.water_factor != 1.0:
            water = water * self.water_factor
            if self.water_factor == 2.0 and not self.wrf and "land_fraction" in canonical:
                water = sea_ice_as_published(water, canonical["land_fraction"].values)
            if depth is not None and not self.wrf:
                depth = source_snow_depth(water, depth)
        if water is not None and depth is None and density is not None:
            depth = snow_depth_from_density(water, density, held=not self.wrf)
        elif water is None and depth is not None:
            # Without a density either, real.exe's 200 kg/m3 (woof/ingest/soil.py), so that the snow is placed by
            # height like every other source's.
            water = WRF_SNOW_DENSITY * depth if density is None else snow_water_from_density(depth, density)
        return {name: values for name, values in (("SNOW", water), ("SNOWH", depth)) if values is not None}


def placed_by_height(policies) -> bool:
    """Whether a mapping's initialization policies ask for the rule."""

    return dict(policies or {}).get("snow_depth") in PLACED_BY_HEIGHT_POLICIES


#: ERA5's snow density (kg m-3) as the decoders name it: optional, and never mapped itself.
ERA5_SNOW_DENSITY = "SNOW_DEN"
#: ERA5's native fields the rule needs beside the snow water itself (``SNOW_EC``, m).
_ERA5_SOIL = ("ST000007", "ST007028", "ST028100", "ST100289")
_ERA5_NEEDS = ("LANDSEA", "SKINTEMP", *_ERA5_SOIL)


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

    @classmethod
    def for_era5(cls, *, policy, terrain, lu_index, landuse_attrs):
        """As :meth:`for_route` for a route that reads ERA5's native files, or ``None``: the averaged snow stays.

        ``water_temperature_policy = "wrf_compat"`` asks for the surface real.exe makes of the same files, and that has
        the average. So has a start from a prebuilt static cache, which does not say which land-use category is ice.
        """

        if policy == "wrf_compat" or landuse_attrs is None:
            return None
        return cls.for_route(terrain=terrain, lu_index=lu_index, landuse_attrs=landuse_attrs)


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


def _clear_of_glaciers(index, beside, clear, shape, positions):
    """The source points ``index`` with each one ``beside`` a glacier replaced by the nearest ``clear`` land point."""

    from scipy.spatial import cKDTree

    candidates = np.flatnonzero(clear)
    wanted, back = np.unique(index[beside], return_inverse=True)
    nearest = cKDTree(positions(*np.unravel_index(candidates, shape))).query(
        positions(*np.unravel_index(wanted, shape)))[1]
    moved = index.copy()
    moved[beside] = candidates[nearest][back.reshape(-1)]
    return moved


def source_positions(rows, columns, *, projected):
    """``positions(row, column)`` of source points for a nearest-point search: on the unit sphere, or in its plane."""

    rows, columns = np.asarray(rows, dtype=np.float64), np.asarray(columns, dtype=np.float64)

    def positions(row, column):
        if projected:
            return np.stack((rows[row], columns[column]), axis=-1)
        latitude, longitude = np.radians(rows[row]), np.radians(columns[column])
        return np.stack((np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude),
                         np.sin(latitude)), axis=-1)

    return positions


def place_snow_by_height(mapped, source, *, y, x, land, statics, soil_name, positions, around=False):
    """The mapped ``SNOW``, ``SNOWH``, ``SKINTEMP`` and soil temperature with the rule applied.

    ``mapped`` and ``source`` are host arrays by metgrid name, on the model's mass grid and on the source's own;
    ``y``/``x`` are the mass points in source rows and columns, ``land`` the model's land, ``positions`` the source
    points' places (:func:`source_positions`) and ``around`` says that the last source column touches the first.
    Returns ``(changed fields, counts)``, both empty when no cell changes.

    A point that holds a glacier mark or touches one takes no part: the nearest land point clear of the marks stands in
    for it, except in a cell as high as the highest mark among its own points. The depth then comes from the same points
    as the water, not at the density of the ice.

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
    # The shared rule's axes are (longitude, latitude).
    source_height = np.asarray(source["SOURCE_OROGRAPHY"], dtype=np.float64)
    marks = glacier_marks(water.T, source_land.T, source_height.T, around=around)
    marked = beside_a_glacier(marks, source_land.T, around=around).T.ravel()
    by_height = marks_by_height(marks, water.T, source_land.T, source_height.T, around=around).T.ravel()[index].any(axis=0)
    marks, source_height = marks.T.ravel(), source_height.ravel()
    mark_height = highest_mark(marks[index], source_height[index])
    point_beside, clear = marked[index], source_land.ravel() & ~marked
    if point_beside.any() and clear.any():
        index = _clear_of_glaciers(index, point_beside, clear, water.shape, positions)
        beside = point_beside.any(axis=0)
    else:
        beside = np.zeros(cells.size, dtype=bool)
    point_land, point_snow = source_land.ravel()[index], water.ravel()[index]
    covered = point_land & (point_snow >= COVERED_MM)
    part = beside | (covered.any(axis=0) & (point_land & ~covered).any(axis=0))
    if not part.any():
        return {}, {}
    cells, index, weight, beside = cells[part], index[:, part], weight[:, part], beside[part]
    point_land, point_snow = point_land[:, part], point_snow[:, part]
    point_height, height = source_height[index], statics.height.ravel()[cells]
    before = np.asarray(mapped["SNOW"], dtype=np.float64).ravel()[cells]
    points = dict(point_snow=point_snow, point_land=point_land, land_ice=statics.land_ice.ravel()[cells])
    point_soil_c = top_soil.ravel()[index] - 273.15
    warm = warm_beside_glaciers(point_soil_c, point_land)
    clear_of_ice = snow_beside_glaciers(before, beside=beside, mark_height=mark_height[part], by_height=by_height[part],
                                        height=height, weight=weight, warm=warm, **points)
    after = snow_by_height(clear_of_ice, point_height=point_height, point_soil_c=point_soil_c, height=height, **points)
    changed = after < before
    if not changed.any():
        return {}, {}
    if "SNOWH" in mapped:
        depth = np.asarray(mapped["SNOWH"], dtype=np.float64).ravel()[cells]
        iced = clear_of_ice < before
        if iced.any():
            clear_depth, clear_water = (average_of_points(np.asarray(source[name], dtype=np.float64).ravel()[index],
                                                          point_land=point_land, weight=weight)[iced] for name in ("SNOWH", "SNOW"))
            # A cell that is only kept covered has no clear point's snow to take a density from: real.exe's.
            depth[iced] = clear_of_ice[iced] * np.where(
                clear_water > 0.0, clear_depth / np.maximum(clear_water, 1e-12), 1.0 / WRF_SNOW_DENSITY)
        depth = (depth * (after / np.maximum(clear_of_ice, 1e-12)))[changed]
    # On cold ground the glacier's points are as cold as the clear ones, so the ground stays as it was.
    ground_kept = ((1.0 - warm * (1.0 - clear_of_ice / np.maximum(before, 1e-12))) * (
        after / np.maximum(clear_of_ice, 1e-12)))[changed]
    cells, index, weight = cells[changed], index[:, changed], weight[:, changed]
    point_land, point_snow, point_height = point_land[:, changed], point_snow[:, changed], point_height[:, changed]
    before, after = before[changed], after[changed]
    # Beside a glacier a cell can lose ice although all its points have some snow: its ground then comes from them all.
    all_snowy = ~(point_land & (point_snow < COVERED_MM)).any(axis=0)
    point_snow = np.where(all_snowy, 0.0, point_snow)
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
        return np.where(np.isfinite(bare), ground_kept * old + (1.0 - ground_kept) * bare, old)

    out: dict[str, np.ndarray] = {}
    scattered("SNOW", after)
    if "SNOWH" in mapped:
        scattered("SNOWH", depth)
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
        "beside_a_glacier": int(np.count_nonzero(beside[changed])),
        "land_mean_before_g_m2": int(round(1000.0 * float(total.mean()))),
        "land_mean_after_g_m2": int(round(1000.0 * float((total.sum() - (before - after).sum()) / total.size))),
    }


def era5_snow_can_be_placed(fields) -> bool:
    """Whether these are ERA5's native fields with all the rule reads: its snow water and surface geopotential too."""

    return all(name in fields for name in ("SNOW_EC", "SOILGEO", *_ERA5_NEEDS))


def place_era5_snow(mapped, source, *, gravity, **where):
    """:func:`place_snow_by_height` for ERA5's native fields: snow water in metres, one field for each soil layer."""

    def common(fields, height):
        fields = {name: np.asarray(fields[name], dtype=np.float64)
                  for name in ("SNOW_EC", "SNOWH", *_ERA5_NEEDS) if name in fields}
        return {"SNOW": 1000.0 * fields["SNOW_EC"], "SKINTEMP": fields["SKINTEMP"], "LANDSEA": fields["LANDSEA"],
                **({"SNOWH": fields["SNOWH"]} if "SNOWH" in fields else {}),
                "SOURCE_OROGRAPHY": np.asarray(height, dtype=np.float64),
                "soil": np.stack([fields[name] for name in _ERA5_SOIL])}

    placed, counts = place_snow_by_height(
        common(mapped, mapped["SOURCE_OROGRAPHY"]), common(source, np.asarray(source["SOILGEO"]) / gravity),
        soil_name="soil", **where)
    if not placed:
        return {}, {}
    return {"SNOW_EC": placed["SNOW"] / 1000.0, "SKINTEMP": placed["SKINTEMP"],
            **({"SNOWH": placed["SNOWH"]} if "SNOWH" in placed else {}),
            **dict(zip(_ERA5_SOIL, placed["soil"]))}, counts


def snow_depth_from_density(water, density, *, held=True):
    """Snow depth (m) from snow water (kg m-2) and the producer's own snow density (kg m-3); none without snow.

    ``held`` keeps the density to :data:`SNOW_DENSITY_RANGE`.
    """

    water, density = np.asarray(water, dtype=np.float64), np.asarray(density, dtype=np.float64)
    if water.shape != density.shape:
        raise ValueError("snow water and snow density are on different grids")
    snowy = water > 0.0
    _admitted_density(density[snowy])
    depth = np.where(np.isfinite(water), 0.0, np.nan)
    depth[snowy] = water[snowy] / (np.clip(density[snowy], *SNOW_DENSITY_RANGE) if held else density[snowy])
    return depth


def snow_water_from_density(depth, density):
    """Snow water (kg m-2) from a depth (m) and a density (kg m-3), for a producer that publishes no water (MSC)."""

    depth, density = np.asarray(depth, dtype=np.float64), np.asarray(density, dtype=np.float64)
    if depth.shape != density.shape:
        raise ValueError("snow depth and snow density are on different grids")
    snowy = depth > 0.0
    _admitted_density(density[snowy])
    water = np.where(np.isfinite(depth), 0.0, np.nan)
    water[snowy] = depth[snowy] * np.clip(density[snowy], *SNOW_DENSITY_RANGE)
    return water


def _admitted_density(density) -> None:
    if not (np.isfinite(density).all() and (density >= 10.0).all() and (density <= 1000.0).all()):
        raise ValueError("snow density under snow is missing or outside 10..1000 kg m-3")


def era5_snow_depth(snapshot, choice):
    """An ERA5 snapshot whose snow density has become a snow depth (``SNOWH``).

    Under "wrf" the density is dropped, and a file without one has nothing to give: both lie at real.exe's 200 kg/m3.
    """

    if ERA5_SNOW_DENSITY not in snapshot.fields:
        if choice != "wrf" and "SNOW_EC" in snapshot.fields:
            _say(("era5-no-density",), "snow: this ERA5 file has no snow density, so its snow lies at 200 kg/m3; a file "
                                       "fetched again has it (docs/public/SOURCES.md)")
        return snapshot
    fields = dict(snapshot.fields)
    density = fields.pop(ERA5_SNOW_DENSITY)
    if choice != "wrf" and "SNOW_EC" in fields:
        fields["SNOWH"] = snow_depth_from_density(1000.0 * np.asarray(fields["SNOW_EC"], dtype=np.float64), density)
    return replace(snapshot, fields=fields)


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
             f"{counts['land_mean_before_g_m2'] / 1000:.2f} to {counts['land_mean_after_g_m2'] / 1000:.2f} mm"
             + (f"; {counts['beside_a_glacier']} of them lie beside the source's glacier marks"
                if counts["beside_a_glacier"] else ""))


def announce_averaged_era5_snow() -> None:
    """Say that ERA5 files without their surface geopotential keep the averaged snow."""

    _say(("era5-averaged",),
         "snow: ERA5's snow is the plain average of its points: these files carry no surface geopotential to place it by "
         "height with (`woof fetch --source era5` writes one that does)")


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


# --- Names of 3.0.19, kept for programs that import them ---


def snow_convention_from_config(path, data) -> str:
    """The config's ``gfs_snow_convention``, for a route that takes every source and names none."""

    from woof.case_data import gfs_preparation_policy_from_config
    return gfs_preparation_policy_from_config(path, data)["gfs_snow_convention"]
