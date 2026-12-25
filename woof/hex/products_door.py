"""The product door: ``woof hex products``.

One command after a forecast -- and, by default, the last stage of the
forecast door itself -- turns a run's history on ANY mesh (uniform global,
variable-resolution, refined patch) into the standard product set:

* maps through the Rust renderer, every view filed
  ``<out>/<case>/<domain>/<product>/<valid-day>/``:
  the whole sphere at the mesh's own spacing, the mesh's refined core at its
  own spacing (and a context view around it) when the mesh has one, a
  default region when it does not, and any ``--region`` asked for;
* soundings (skew-T log-p) and meteograms at points, filed
  ``<out>/<case>/points/<product>/<day>/``.

Python here is orchestration only (the project's boundary for 2.5.0): every
field the pictures show is read, remapped and drawn by the Rust binaries
``rw_mpas_convert`` (``--remap product``: linear state, area-conservative
precipitation), ``rw_wrfbatch`` and ``rw_hex_points``.  This module chooses
views, names folders and writes one manifest.
"""

from __future__ import annotations

import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor
import datetime as _dt
import html as _html
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

from .errors import MpasPortError
from . import engines
from . import point_products
from . import render_door
from . import step_watch
from .fine_regions import separate_regions, wide_window


class ProductDoorError(MpasPortError):
    """A product-door refusal; the message names the breakage."""


MANIFEST_SCHEMA = "gpuwm-hex.products-manifest/v1"
#: A view the converter refused by name (render_door.ConverterRefusal): it cannot be drawn, and a run whose other
#: views were made ends 0 with it in the manifest's refused_views. THE BREAKAGE THIS PREVENTS (woof hex 0.7.12
#: price-cliff leg B, 18 Dec 2026): one refused refined-core view made the products exit 1 and
#: `mesh-plan --global-mesh --generate --run` return 2 after a finished forecast and 51 drawn global maps.
VIEW_REFUSED_RC = 3
#: A step the host-memory budget did not run (render_door.HostBudgetRefusal): named in the manifest's budget_refused
#: with its measured need, never a failed run. A view's windowed or whole-run part so refused draws nothing and the
#: view stands (the products pass draws the windowed leads no live part made, where the host then holds them); a live
#: draw's other part so refused fails that part, so the products pass draws the frame again.
BUDGET_REFUSED_RC = 4
#: A live step the host budget deferred beside the running forecast (render_door.HostBudgetDeferral, first_look
#: StepDeferred): the live draw's other views stand, the deferral is kept in the run's gate folder (first_look
#: record_deferral), the first look names its frames in live-frames.json's "deferred", and the products pass draws that
#: view's frames after the forecast. THE BREAKAGE THIS PREVENTS (hex zoom 600 km on 62 GB host, 2026-12-18, see
#: first_look.BESIDE_FORECAST_ENV): a live import too big to sit beside the forecast was run anyway and the kernel
#: killed the forecast with it.
BUDGET_DEFERRED_RC = 5

#: The one map of precipitation type (rw_wrfbatch's stored field ``wrf_precip_type_rate``), and the sheet of four yes/no
#: maps a renderer built before it draws in its place.
PRECIPITATION_TYPE_MAP = "var:wrf_precip_type_rate"
PRECIPITATION_TYPE_SHEET = "precipitation_type"
#: Maps another default map shows better: drawn when named (``woof hex render --products``) or listed for a view
#: (WOOF_HEX_VIEW_PRODUCTS).
REPLACED_PRODUCTS = (PRECIPITATION_TYPE_SHEET, "categorical_rain", "categorical_freezing_rain",
                     "categorical_ice_pellets", "categorical_snow", "cloud_cover_levels")

#: The standard map set (``--map-set standard``: what every view drew by default through 0.7.13). The default,
#: ``--map-set full``, adds MORE_PRODUCTS and the longer windows below. The renderer's own slugs: a member a history
#: cannot draw is named in the manifest with the catalog's reason, never
#: dropped silently (``render_door`` standard-set mode).
GLOBAL_PRODUCTS = (
    "2m_temperature_10m_winds",
    "10m_wind_speed_and_direction",
    "mslp_10m_winds",
    "500mb_absolute_vorticity_height_winds",
    "250mb_height_winds",
    "total_qpf",
    "precipitable_water",
    # The model-column vapour transport this door's history feeds.  THE BREAKAGE THIS PREVENTS (rolling 2.9.4
    # run, hex global-60km, 2026-10-21): the renderer's plain "ivt" became the 1000-300 hPa product of the
    # isobaric lanes when the capability landing joined both, and a hex history stores no isobaric IVT
    # ("not stored: ivt_1000_300_entire_atmosphere"), so the default IVT map was never drawn.
    "ivt_column",
    "ivt_vectors",
    "isotherm_height_0c",
    "300mb_height_winds",
    "simulated_ir_satellite",
    "sbcape",
    "composite_reflectivity",
    # Rain, freezing rain, ice pellets and snow in one map, a colour a type, shaded by rate. THE BREAKAGE THIS PREVENTS
    # (120 km globe, Europe view, 16 Dec 2026 13Z): `precipitation_type` is one sheet of four small yes/no maps in one
    # red, so no map showed where rain turned to snow. It and the four categorical maps are drawn when named.
    PRECIPITATION_TYPE_MAP,
)
#: Interval products: each is the difference (or the extreme) of several
#: stored frames, so each needs the frames its window spans.  The value is
#: (the spacing in hours every stored frame inside the window must keep, the
#: run length in hours the window needs): ``qpf_1h`` and the run/daily extremes
#: need every hour stored, ``qpf_6h`` every 6 h, ``qpf_24h`` a day of run.
#: THE BREAKAGE THIS PREVENTS (rolling 2.9.4 run, hex global-60km 24 h,
#: 2026-10-21): the default set asked for hourly windows from the row's
#: 3-hourly history, so every global run reported qpf_1h, 10m_wind_run_max
#: and the 0-24 h temperature extremes unavailable.  The door now requests a
#: window only when the stored frames can close it (windowed_for_history) and
#: names every window it did not request, with the cadence that rules it out,
#: in the manifest; the global rows store hourly where that is cheap.
WINDOWED_REQUIREMENTS = {
    "qpf_1h": (1, 1),
    "qpf_6h": (6, 6),
    "qpf_24h": (24, 24),
    "10m_wind_run_max": (1, 1),
    "2m_temp_0_24h_max": (1, 24),
    "2m_temp_0_24h_min": (1, 24),
    # The UH tracks (WOOF 2026-11-10): the 2-5 km UH maximum of every stored frame folded over 1 h, 3 h and the
    # whole run, as the ArWen route draws them (woof windowed uh_2to5km_*_max), so the routes draw the same maps.
    "uh_2to5km_1h_max": (1, 1),
    "uh_2to5km_3h_max": (1, 3),
    "uh_2to5km_run_max": (1, 1),
}
#: The windows ``--map-set full`` adds: 12 h precipitation, the hour's strongest wind, and the first day, second day and
#: two-day extremes of wind, 2 m temperature, dewpoint, relative humidity and vapour pressure deficit.
MORE_WINDOWS = {
    "qpf_12h": (12, 12),
    "10m_wind_1h_max": (1, 1),
    **{f"10m_wind_{hours}h_max": (1, need) for hours, need in (("0_24", 24), ("24_48", 48), ("0_48", 48))},
    **{f"2m_{field}_{hours}h_{which}": (1, need) for field in ("temp", "dewpoint", "rh", "vpd")
       for hours, need in (("0_24", 24), ("24_48", 48), ("0_48", 48)) for which in ("max", "min", "range")},
}
STANDARD_WINDOWS = tuple(WINDOWED_REQUIREMENTS)
MORE_WINDOWS = {slug: need for slug, need in MORE_WINDOWS.items() if slug not in STANDARD_WINDOWS}
WINDOWED_REQUIREMENTS = {**WINDOWED_REQUIREMENTS, **MORE_WINDOWS}
WINDOWED_PRODUCTS = tuple(WINDOWED_REQUIREMENTS)
#: The run's snowfall so far, at 10:1 and by the Kuchera ratio. They read the whole stored series, so they are drawn with
#: the windowed maps, but only on a view with snow in it (the snow row of REGIME_PRODUCTS). They need no even spacing:
#: every stored hour from F001 on closes one.
SNOWFALL_TOTALS = ("snow_10to1_total", "snow_kuchera_total")
#: Every map that reads the whole series rather than its own frame.
SERIES_PRODUCTS = WINDOWED_PRODUCTS + SNOWFALL_TOTALS
#: Windowed maps only a regional view draws: storm-scale swaths that a global view's spacing cannot hold.
REGIONAL_WINDOWED_PRODUCTS = ("uh_2to5km_1h_max", "uh_2to5km_3h_max", "uh_2to5km_run_max")
BASE_GLOBAL_PRODUCTS = GLOBAL_PRODUCTS
REGIONAL_EXTRA_PRODUCTS = (
    "2m_dewpoint_10m_winds",
    "500mb_height_winds",
    "850mb_temperature_height_winds",
    "850mb_height_winds",
    "925mb_height_winds",
    "mucape",
    # Total, low, middle and high cloud, a full-size map each. THE BREAKAGE THIS PREVENTS (Europe view, 16 Dec 2026
    # 13Z): the one cloud map drawn by default was `cloud_cover_levels`, three thumbnails on a 1104 x 427 sheet beside
    # maps of 1400 x 1000.
    "cloud_cover",
    "low_cloud_cover",
    "middle_cloud_cover",
    "high_cloud_cover",
    # 1 km AGL reflectivity and running-max updraft helicity (woof.hex.uh_layers), alone and over composite and
    # 1 km reflectivity.  A run without the UH fields names each UH map unavailable ("not stored"); none is drawn.
    "1km_reflectivity",
    "uh_0to1km",
    "uh_0to2km",
    "uh_0to3km",
    "uh_2to5km",
    "composite_reflectivity_uh0to1km",
    "composite_reflectivity_uh0to2km",
    "composite_reflectivity_uh0to3km",
    "composite_reflectivity_uh",
    "1km_reflectivity_uh0to1km",
    "1km_reflectivity_uh0to2km",
    "1km_reflectivity_uh0to3km",
    "1km_reflectivity_uh2to5km",
    # The severe-weather set the ArWen route draws on every regional run (WOOF 2026-11-15): mixed-layer CAPE, the
    # CIN of each parcel, 0-1 and 0-3 km storm-relative helicity, 0-1 and 0-6 km bulk shear, the fixed-layer
    # significant tornado parameter and 0-1 km EHI. THE BREAKAGE THIS PREVENTS (a hex region run against a
    # gfs-regional-3km run on the same gate, 2026-11-16): a hex region rendered surface and
    # most-unstable CAPE alone, with none of the shear, helicity or composite maps, though its frames carry
    # every field they need (HGT included).
    "mlcape",
    "sbcin",
    "mlcin",
    "mucin",
    "srh_0_1km",
    "srh_0_3km",
    "bulk_shear_0_1km",
    "bulk_shear_0_6km",
    "stp_fixed",
    "ehi_0_1km",
    # McCaul's total lightning threat and the 10 m gust, which the renderer also derives from a hex frame's own
    # columns (fork jacobbieker/woof PR 433; the rest of that PR's set was already here).
    "lightning_threat_3",
    "10m_wind_gusts",
    # Hail size: the hour's largest stone and the run's, from the hail model that runs by itself with cells finer than
    # 4 km, and at the ground from the microphysics (woof.hex.hailcast). THE BREAKAGE THIS PREVENTS: every such run
    # paid for the hail model and no hail map was drawn. A run without the fields names each one unavailable.
    "hail_max_hailcast",
    "hail_max_hailcast_run",
    "hail_max_surface",
    "hail_max_surface_run",
)
GLOBAL_PRODUCTS = BASE_GLOBAL_PRODUCTS + STANDARD_WINDOWS
REGIONAL_PRODUCTS = GLOBAL_PRODUCTS + REGIONAL_EXTRA_PRODUCTS

#: What ``--map-set full`` (the default) adds on every view: every other map a hex frame carries the fields for. THE
#: BREAKAGE THIS PREVENTS (0.7.13): the doors drew 15 to 49 maps where the same frames draw 118, so visibility, fog,
#: humidity aloft, heat index and fire weather were made only for someone who knew their names, while ArWen drew every
#: named map it could. Left out, and drawn when named: the ECAPE family (it doubles the time of a view), the single
#: wind and transport components, REPLACED_PRODUCTS, and maps that repeat another's shading without its winds.
MORE_PRODUCTS = (
    "2m_relative_humidity_10m_winds", "visibility", "fog_flag",
    "apparent_temperature_2m", "heat_index_2m", "wind_chill_2m", "wetbulb_2m", "wbgt_2m", "vpd_2m",
    "fire_weather_composite", "hot_dry_windy", "haines_low", "haines_mid", "haines_high",
    "100m_wind_speed", "2m_temperature_mslp_isobars", "mslp_10m_wind_speed",
    "olr", "snow_accumulation_liquid", "850mb_specific_humidity", "500mb_omega",
    "200mb_height_winds", "700mb_height_winds",
    "250mb_height_wind_speed", "300mb_height_wind_speed", "500mb_height_wind_speed",
    "200mb_temperature_height_winds", "250mb_temperature_height_winds", "300mb_temperature_height_winds",
    "500mb_temperature_height_winds", "600mb_temperature_height_winds", "700mb_temperature_height_winds",
    "200mb_rh_height_winds", "300mb_rh_height_winds", "500mb_rh_height_winds", "700mb_rh_height_winds",
    "850mb_rh_height_winds", "700mb_dewpoint_height_winds", "850mb_dewpoint_height_winds",
    "200mb_absolute_vorticity_height_winds", "300mb_absolute_vorticity_height_winds",
    "700mb_absolute_vorticity_height_winds", "850mb_absolute_vorticity_height_winds",
    "isotherm_height_minus10c", "isotherm_height_minus20c",
    "cloud_fraction_column_max", "cloud_water_column_max", "rain_water_column_max", "cloud_ice_column_max",
    "snow_column_max", "graupel_column_max",
)
#: Added on a regional view alone, beside MORE_PRODUCTS: vertical motion and lightning at a storm's own scale.
MORE_REGIONAL_PRODUCTS = ("1km_vertical_velocity", "3km_vertical_velocity", "lightning_threat_1", "lightning_threat_2",
                          "pr92_flash_rate", "hail_max_column", "hail_max_column_run")
#: The regional extras that are storm-scale, so the global view does not take them in the full set either.
STORM_SCALE = ("uh_", "_uh", "hail_", "lightning_", "1km_reflectivity")
#: What the full set adds to the global view: the regional extras a global spacing can hold, and MORE_PRODUCTS.
MORE_GLOBAL_PRODUCTS = tuple(p for p in REGIONAL_EXTRA_PRODUCTS if not any(w in p for w in STORM_SCALE)) + MORE_PRODUCTS

#: The maps a tropical cyclone's own view draws (woof.hex.tc_products): pressure and wind, the run's wind swath and
#: the satellite picture, each with the track, centres and wind radii drawn over it.
TC_PRODUCTS = ("mslp_10m_winds", "10m_wind_speed_and_direction", "10m_wind_run_max", "simulated_ir_satellite",
               "precipitable_water")

#: Maps a view gets because of what is in it: high ground, snow, sea ice. Each row is (why, the test on the view's
#: cells, the maps). A new regime is a row. THE BREAKAGE THIS PREVENTS (render-anywhere items 36 and 39, 22 Nov
#: 2026): at Everest and Lhasa, the world's highest snowfield, and over the Svalbard sea ice in polar night the
#: products door rendered no snow, terrain, freezing-level or sea-ice map, though the render door draws every one from
#: the same frames; only the California pipeline added three snow maps by hand.
MOUNTAIN_M = 1500.0
SNOW_DEPTH_M = 0.01
SEA_ICE_FRACTION = 0.15
#: A view whose cells are at least this share open water gets the sea-surface temperature map (render-anywhere item
#: 45: no hex map showed the sea a tropical cyclone, a polar low or a cold-air outbreak runs over).
OPEN_SEA_SHARE = 0.15
#: The 700 hPa surface stands near 3,000 m: a view where most ground is higher has it underground almost everywhere
#: (the Lhasa valley got an empty 700 hPa map), so the 700 hPa map is added only where most ground is below this.
LEVEL_700_GROUND_M = 2800.0
#: The 600 hPa surface stands near 4,200 m. A view whose ground reaches 3,000 m gets the 600 hPa map, the level read
#: over high ground (render-anywhere item 29: the Lhasa valley, ground at 550-650 hPa, was offered only 500 hPa above
#: its underground 850 and 700 hPa maps), unless most of its ground stands above 5,000 m, where 600 hPa is
#: underground almost everywhere; where it is underground in part, the map masks it.
LEVEL_600_MIN_GROUND_M = 3000.0
LEVEL_600_GROUND_M = 5000.0
REGIME_PRODUCTS = (
    ("high ground", "terrain", ("terrain_height", "freezing_level", "snow_depth_total", "categorical_snow",
                                "var:wrf_snow_level_ft")),
    ("high ground under 700 hPa", "terrain_700", ("700mb_temperature_height_winds",)),
    ("high ground under 600 hPa", "terrain_600", ("600mb_temperature_height_winds",)),
    # The two run totals read the accumulated snow and graupel every suite stores. The land model's own snowfall depth is
    # asked for only where a frame holds it (regime_products). THE BREAKAGE THIS PREVENTS (woof hex 0.7.13, a December
    # run over snow on the default suite): this row asked for the land model's depth alone, which only the RUC land
    # model writes, so the run gave snow on the ground and a yes/no snow map and no map of the snowfall.
    ("snow", "snow", ("snow_depth_total", "categorical_snow", "snow_column_max", *SNOWFALL_TOTALS,
                      "snowfall_window")),
    ("sea ice", "ice", ("var:wrf_seaice",)),
    ("open sea", "sea", ("var:wrf_sst",)),
)


#: The maps the refined-context view (the wider view around a zoom globe's core) leaves out under the opt-in "lite"
#: list (WOOF_HEX_VIEW_PRODUCTS=lite; by default every view draws every map, as 0.7.6 does): the parcel
#: family (surface, mixed-layer and most-unstable CAPE and CIN, with the fixed-layer STP and the 0-1 km EHI built on the
#: same three ascents) and the storm-relative helicity and bulk shear maps. The core view draws them on every run.
#: THE COST THIS REMOVES (zoom globe row, 96 -> 3 km zoom globe, 400 km core, convection_permitting, 6 h, gpuwm 3.0.14
#: + woof hex 0.7.6, 8 vCPU cloud machine, 10 Dec 2026): the context view had 62 maps where the live pair had 45, and its
#: catalog import (377-381 CPU s an hour over 1.30 M points) was the run's largest CPU stage; the parcel family cost 196
#: CPU s per forecast hour of it (the three ascents), helicity and shear 10, their drawing 0.65 s a map. The default keeps
#: every other map, the updraft-helicity set and the lightning threat included.
CONTEXT_LEFT_OUT = ("sbcape", "mlcape", "mucape", "sbcin", "mlcin", "mucin", "stp_fixed", "ehi_0_1km",
                    "srh_0_1km", "srh_0_3km", "bulk_shear_0_1km", "bulk_shear_0_6km")
#: The per-view product lists an order may name instead (the site's per-view table and the order's choice), as JSON
#: {view: [slugs]}: a view named draws only the members of its list, in the order the door builds; a view not named draws
#: its whole set. Unset, empty or "full": every view its whole set (the default). "standard" (opt-in, the quicker set):
#: every view what 0.7.13 drew by default, less MORE_PRODUCTS and MORE_WINDOWS. "lite" (opt-in): the standard set, with
#: refined-context less CONTEXT_LEFT_OUT too. ``woof hex products --map-set`` sets the same choice.
VIEW_PRODUCTS_ENV = "WOOF_HEX_VIEW_PRODUCTS"
MAP_SETS = ("full", "standard", "lite")
#: The table row that speaks for every view with no row of its own.
EVERY_VIEW = "*"


def view_products_table() -> dict:
    """{view: ("keep" | "drop", slugs)} from VIEW_PRODUCTS_ENV, else the default (every view whole). A value that is
    not "full", "standard", "lite" or a JSON object of slug lists stops the door with its reason (a run that silently
    made another set than the one ordered is the breakage)."""
    text = os.environ.get(VIEW_PRODUCTS_ENV, "").strip()
    if not text or text.lower() == "full":
        return {}
    if text.lower() == "standard":
        return standard_table()
    if text.lower() == "lite":
        table = standard_table()
        return {**table, "refined-context": ("drop", table[EVERY_VIEW][1] | frozenset(CONTEXT_LEFT_OUT))}
    try:
        table = json.loads(text)
    except ValueError as error:
        raise SystemExit(f"{VIEW_PRODUCTS_ENV} is not full, standard, lite or JSON: {error}") from None
    if not isinstance(table, dict) or not all(
            isinstance(v, list) and all(isinstance(p, str) for p in v) for v in table.values()):
        raise SystemExit(f"{VIEW_PRODUCTS_ENV} must be full, standard, lite or a JSON object of slug lists, got "
                         f"{text[:200]}")
    renamed = render_door.RENAMED_PRODUCTS
    return {str(view): ("keep", frozenset(renamed.get(p, p) for p in slugs)) for view, slugs in table.items()}


def standard_table() -> dict:
    """The view table of ``--map-set standard``: every view less what the full set adds to it."""
    added = frozenset(MORE_WINDOWS) | frozenset(MORE_PRODUCTS) | frozenset(MORE_REGIONAL_PRODUCTS)
    return {EVERY_VIEW: ("drop", added), "global": ("drop", added | frozenset(MORE_GLOBAL_PRODUCTS))}


def standard_only(name: str, products) -> tuple:
    """The members of ``products`` the standard set draws on view ``name``."""
    return view_kept(name, products, standard_table())


def view_kept(name: str, products, table: dict) -> tuple:
    """``products`` less what the view table leaves out of view ``name`` (all of them when the table has no row)."""
    row = table.get(name) or table.get(EVERY_VIEW)
    if row is None:
        return tuple(products)
    how, slugs = row
    return tuple(p for p in products if (p in slugs) == (how == "keep"))


def when_shown(name: str, table: dict) -> tuple:
    """The heat stress and wind chill maps view ``name`` draws only where a frame has something to show on them: all of
    them, less those the view's own list names."""
    how, slugs = table.get(name) or ("drop", frozenset())
    return tuple(p for p in render_door.HEAT_AND_COLD_PRODUCTS if how == "drop" or p not in slugs)


def view_named(name: str, products, table: dict) -> tuple:
    """:func:`view_kept`, and with it the maps view ``name``'s own list names that the default no longer draws
    (REPLACED_PRODUCTS): a list written for 0.7.13 that names ``precipitation_type`` still draws it."""
    how, slugs = table.get(name) or ("drop", frozenset())
    named = [p for p in REPLACED_PRODUCTS if p in slugs and p not in products] if how == "keep" else []
    return (*view_kept(name, products, table), *named)


def _view_cells(lat_deg, lon_deg, window: str, mesh) -> "object | None":
    """The mesh cells a view window frames (a boolean array), or None for a window this cannot read."""
    import numpy as np

    if window == "global":
        return np.ones(lat_deg.shape, dtype=bool)
    box = re.fullmatch(r"latlon:([-0-9.e]+),([-0-9.e]+),([-0-9.e]+),([-0-9.e]+)(,.*)?", window or "")
    if box is not None:
        south, north, west, east = (float(v) for v in box.groups()[:4])
        span = (east - west) % 360.0 or 360.0
        inside_lon = ((lon_deg - west) % 360.0) <= span + 1.0
        return (lat_deg >= south) & (lat_deg <= north) & inside_lon
    if window == "mesh":
        from .fine_regions import mesh_regions
        regions = mesh_regions(mesh)
        if not regions:
            return None
        window = regions[0]["window"]
    match = re.fullmatch(r"region:([-0-9.]+),([-0-9.]+),([0-9.]+),([0-9.]+)", window or "")
    if match is None:
        return None
    clat, clon, width, height = (float(v) for v in match.groups())
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    lat0, lon0 = math.radians(clat), math.radians(clon)
    cosc = np.sin(lat0) * np.sin(lat) + np.cos(lat0) * np.cos(lat) * np.cos(lon - lon0)
    east = EARTH_RADIUS_KM * np.cos(lat) * np.sin(lon - lon0)
    north = EARTH_RADIUS_KM * (np.cos(lat0) * np.sin(lat) - np.sin(lat0) * np.cos(lat) * np.cos(lon - lon0))
    return (cosc > 0) & (np.abs(east) <= 0.5 * width) & (np.abs(north) <= 0.5 * height)


def view_tiles(window: str, requested: str) -> str:
    """The ``--tiles`` mode a view is rendered with: the caller's for a regional window, ``none`` for the whole globe.

    THE BREAKAGE THIS PREVENTS (render-anywhere item 17, reopened by verify-2, 22 Nov 2026): the whole globe of a
    variable-resolution mesh is handed to the render door as a lat-lon window over every latitude and longitude
    (``latlon:-90,90,-180,179.8,0.2``, global_window), not as ``global``; the view took the caller's ``--tiles auto``
    for it, so the globe was rendered tiled and its click store was written on the picture's 0.2-degree grid: 1.42 GB
    for 4 frames at the Cape, 1.55 GB at Svalbard, as before the far-field store was made. The whole globe is never
    tiled, as ``--tiles`` says, whichever spelling its window takes."""
    return "none" if render_door.whole_sphere_window(window) else requested


def regime_fields(mesh, histories) -> "dict | None":
    """Per cell: latitude and longitude (degrees), terrain (m), and whether the run holds snow or sea ice there in its
    first or last frame. None when the frames cannot be read (no regime maps are added then)."""
    try:
        import numpy as np
        from netCDF4 import Dataset

        from .netcdf_lock import NETCDF

        frames = [Path(histories[0]), Path(histories[-1])] if histories else []
        with NETCDF, Dataset(mesh) as grid:
            lat = np.degrees(np.asarray(grid["latCell"][:], dtype=np.float64))
            lon = np.degrees(np.asarray(grid["lonCell"][:], dtype=np.float64))
        terrain = None
        snow = np.zeros(lat.shape, dtype=bool)
        ice = np.zeros(lat.shape, dtype=bool)
        water = None
        snowfall_depth = False
        for frame in frames:
            with NETCDF, Dataset(frame) as data:
                names = data.variables

                def read(name):
                    value = np.asarray(names[name][:], dtype=np.float64)
                    return value[0] if value.ndim > 1 and value.shape[0] == 1 else value

                if terrain is None:
                    if "zgrid" in names:
                        terrain = np.asarray(names["zgrid"][:, 0], dtype=np.float64)
                    elif "ter" in names:
                        terrain = read("ter")
                if "snowh" in names:
                    snow |= np.nan_to_num(read("snowh")) >= SNOW_DEPTH_M
                # Accumulated snow: metres of snow from the RUC land model, else mm of water from the microphysics.
                if "snowfallac" in names:
                    snowfall_depth = True
                    snow |= np.nan_to_num(read("snowfallac")) > 0.001
                if "snownc" in names:
                    snow |= np.nan_to_num(read("snownc")) > 0.1
                if "xice" in names:
                    ice |= np.nan_to_num(read("xice")) >= SEA_ICE_FRACTION
                if water is None and "xland" in names:
                    water = np.nan_to_num(read("xland")) > 1.5
                elif water is None and "landmask" in names:
                    water = np.nan_to_num(read("landmask")) < 0.5
        if terrain is None or terrain.shape != lat.shape:
            return None
        fields = {"lat": lat, "lon": lon, "terrain": terrain, "snow": snow, "ice": ice,
                  "snowfall_depth": snowfall_depth}
        if water is not None and water.shape == lat.shape:
            fields["water"] = water
        return fields
    except Exception:   # a frame this cannot read adds no regime maps; the standard set is drawn as before
        return None


def regime_products(fields, window: str, mesh) -> tuple[tuple[str, ...], list[str]]:
    """The regime maps a view adds (REGIME_PRODUCTS), and why."""
    if fields is None:
        return (), []
    cells = _view_cells(fields["lat"], fields["lon"], window, mesh)
    if cells is None or not cells.any():
        return (), []
    import numpy as np

    ground = fields["terrain"][cells]
    tests = {"terrain": bool(ground.max() >= MOUNTAIN_M),
             "terrain_700": bool(ground.max() >= MOUNTAIN_M and float(np.median(ground)) < LEVEL_700_GROUND_M),
             "terrain_600": bool(ground.max() >= LEVEL_600_MIN_GROUND_M
                                 and float(np.median(ground)) < LEVEL_600_GROUND_M),
             "snow": bool(fields["snow"][cells].any()), "ice": bool(fields["ice"][cells].any()),
             "sea": bool("water" in fields and float(np.mean(fields["water"][cells])) >= OPEN_SEA_SHARE)}
    added: list[str] = []
    why: list[str] = []
    absent = set() if fields.get("snowfall_depth", True) else {"snowfall_window"}
    for reason, test, products in REGIME_PRODUCTS:
        if tests[test]:
            why.append(reason)
            added += [p for p in products if p not in added and p not in absent]
    return tuple(added), why


def windowed_for_history(histories: list[Path], start: str) -> tuple[tuple[str, ...], dict[str, str]]:
    """The window products the stored frames can close, and why each other one is not requested.

    A frame's lead hour is its valid time minus the run start.  A window with spacing S and length L is
    requested when the run reaches L hours and every multiple of S up to the last stored lead is stored,
    so the renderer's every-hour / every-6-hour differencing never meets a gap.  Frames without a
    valid-time stamp leave the full set requested (the renderer names its own reasons).
    """

    parse = _parse_stamp
    stamps = [frame_stamp(path) for path in histories]
    if not histories or any(stamp is None for stamp in stamps):
        return WINDOWED_PRODUCTS, {}
    origin = parse(start)
    leads = {round((parse(stamp) - origin).total_seconds() / 3600.0, 6) for stamp in stamps}
    whole = {int(lead) for lead in leads if float(lead).is_integer() and lead >= 0}
    end = max(whole) if whole else 0
    requested, withheld = [], {}
    for slug, (spacing, length) in WINDOWED_REQUIREMENTS.items():
        missing = [h for h in range(0, end + 1, spacing) if h not in whole]
        if end < length:
            withheld[slug] = f"the run's stored frames reach F{end:03d}; this window needs {length} h"
        elif missing:
            withheld[slug] = (f"the history does not store every {spacing} h (first missing F{missing[0]:03d}); "
                              "store hourly frames (--history-every-minutes 60) to draw it")
        else:
            requested.append(slug)
    return tuple(requested), withheld

#: Where a mesh WITHOUT a refined region is also drawn regionally.  A view,
#: not a case: ground extents in km, dx from the mesh cells inside it.  One
#: close-up a continent: THE BREAKAGE THIS PREVENTS (woof hex 0.7.15, a 60 km
#: globe): South America, Africa, Asia and Australia had no map closer than
#: the whole globe, where North America and Europe had their own.
DEFAULT_REGIONS = {
    "north-america": "region:40,-97,7000,4600",
    "europe": "region:50,12,5200,3800",
    "south-america": "region:-20,-60,5600,7800",
    "africa": "region:2,20,8000,8200",
    "asia": "region:32,100,9000,6000",
    "australia": "region:-30,145,6400,4400",
}

#: Points a sounding and meteogram are drawn at when none are named.  A
#: refined mesh takes those inside its refined core; a uniform mesh takes
#: ``GLOBAL_POINTS``.
DEFAULT_POINTS = (
    ("Oklahoma City", 35.47, -97.52),
    ("Wichita", 37.69, -97.34),
    ("Dodge City", 37.76, -99.97),
    ("Kansas City", 39.10, -94.58),
    ("Amarillo", 35.22, -101.83),
    ("Tulsa", 36.15, -95.99),
    ("Denver", 39.74, -104.99),
    ("Chicago", 41.88, -87.63),
    ("Miami", 25.76, -80.19),
    ("London", 51.51, -0.13),
    ("Tokyo", 35.68, 139.69),
    ("Sydney", -33.87, 151.21),
    ("Sao Paulo", -23.55, -46.63),
    ("Nairobi", -1.29, 36.82),
    ("New Delhi", 28.61, 77.21),
)
#: The soundings of a uniform global mesh: one or two a continent.
#: THE BREAKAGE THIS PREVENTS (0.7.13, a 120 km globe): a globe drew Oklahoma
#: City, Wichita and Dodge City, two grid cells apart, beside London, Tokyo
#: and Sydney, and none in South America, Africa or India; an ensemble on a
#: globe drew six Plains cities.
GLOBAL_POINTS = tuple(p for name in ("Oklahoma City", "Sao Paulo", "London", "Nairobi", "New Delhi", "Tokyo",
                                     "Sydney") for p in DEFAULT_POINTS if p[0] == name)
DEFAULT_GLOBAL_POINT_COUNT = len(GLOBAL_POINTS)
EARTH_RADIUS_KM = 6371.229

#: Cities a LIMITED-AREA run takes its soundings at when none are named: the
#: ones on its mesh, nearest the domain centre first, at most
#: ``DEFAULT_REGION_POINT_COUNT``; a domain with none of them gets its centre.
#: THE BREAKAGE THIS PREVENTS (graded-plateau 1 km region,
#: 2026-10-24): a regional run fell back to the world set (London, Tokyo,
#: Sydney), rw_hex_points refused London as 7,025 km off the mesh, and that
#: one refusal took every sounding with it.
REGION_CITIES = DEFAULT_POINTS + (
    ("Dallas", 32.78, -96.80), ("Houston", 29.76, -95.37), ("San Antonio", 29.42, -98.49),
    ("Austin", 30.27, -97.74), ("Lubbock", 33.58, -101.85), ("Midland", 32.00, -102.08),
    ("El Paso", 31.76, -106.49), ("Albuquerque", 35.08, -106.65), ("Phoenix", 33.45, -112.07),
    ("Las Vegas", 36.17, -115.14), ("Salt Lake City", 40.76, -111.89), ("Omaha", 41.26, -95.93),
    ("Lincoln", 40.81, -96.68), ("Topeka", 39.05, -95.68), ("Des Moines", 41.59, -93.62),
    ("Sioux Falls", 43.55, -96.73), ("Rapid City", 44.08, -103.23), ("Bismarck", 46.81, -100.78),
    ("Minneapolis", 44.98, -93.27), ("Milwaukee", 43.04, -87.91), ("St. Louis", 38.63, -90.20),
    ("Springfield", 37.21, -93.29), ("Little Rock", 34.75, -92.29), ("Fort Smith", 35.39, -94.40),
    ("Shreveport", 32.53, -93.75), ("Memphis", 35.15, -90.05), ("Nashville", 36.16, -86.78),
    ("Jackson", 32.30, -90.18), ("Birmingham", 33.52, -86.80), ("Atlanta", 33.75, -84.39),
    ("New Orleans", 29.95, -90.07), ("Tampa", 27.95, -82.46), ("Jacksonville", 30.33, -81.66),
    ("Charlotte", 35.23, -80.84), ("Raleigh", 35.78, -78.64), ("Washington", 38.91, -77.04),
    ("Philadelphia", 39.95, -75.17), ("New York", 40.71, -74.01), ("Boston", 42.36, -71.06),
    ("Pittsburgh", 40.44, -79.99), ("Cleveland", 41.50, -81.69), ("Detroit", 42.33, -83.05),
    ("Indianapolis", 39.77, -86.16), ("Columbus", 39.96, -83.00), ("Cincinnati", 39.10, -84.51),
    ("Louisville", 38.25, -85.76), ("Seattle", 47.61, -122.33), ("Portland", 45.52, -122.68),
    ("San Francisco", 37.77, -122.42), ("Los Angeles", 34.05, -118.24), ("San Diego", 32.72, -117.16),
    ("Boise", 43.62, -116.20), ("Billings", 45.78, -108.50), ("Cheyenne", 41.14, -104.82),
    ("Anchorage", 61.22, -149.90), ("Honolulu", 21.31, -157.86), ("San Juan", 18.47, -66.11),
    ("Toronto", 43.65, -79.38), ("Montreal", 45.50, -73.57), ("Winnipeg", 49.90, -97.14),
    ("Calgary", 51.05, -114.07), ("Vancouver", 49.28, -123.12), ("Monterrey", 25.69, -100.32),
    ("Mexico City", 19.43, -99.13), ("Havana", 23.11, -82.37), ("Bogota", 4.71, -74.07),
    ("Lima", -12.05, -77.04), ("Santiago", -33.45, -70.67), ("Buenos Aires", -34.60, -58.38),
    ("Rio de Janeiro", -22.91, -43.17), ("Paris", 48.86, 2.35), ("Madrid", 40.42, -3.70),
    ("Lisbon", 38.72, -9.14), ("Dublin", 53.35, -6.26), ("Amsterdam", 52.37, 4.90),
    ("Brussels", 50.85, 4.35), ("Berlin", 52.52, 13.40), ("Munich", 48.14, 11.58),
    ("Zurich", 47.38, 8.54), ("Vienna", 48.21, 16.37), ("Rome", 41.90, 12.50), ("Milan", 45.46, 9.19),
    ("Warsaw", 52.23, 21.01), ("Prague", 50.08, 14.44), ("Budapest", 47.50, 19.04),
    ("Copenhagen", 55.68, 12.57), ("Stockholm", 59.33, 18.07), ("Oslo", 59.91, 10.75),
    ("Helsinki", 60.17, 24.94), ("Athens", 37.98, 23.73), ("Istanbul", 41.01, 28.98),
    ("Kyiv", 50.45, 30.52), ("Moscow", 55.76, 37.62), ("Cairo", 30.04, 31.24),
    ("Lagos", 6.52, 3.38), ("Johannesburg", -26.20, 28.05), ("Cape Town", -33.92, 18.42),
    ("Riyadh", 24.71, 46.68), ("Dubai", 25.20, 55.27), ("Tehran", 35.69, 51.39),
    ("Karachi", 24.86, 67.01), ("Mumbai", 19.08, 72.88), ("Kolkata", 22.57, 88.36),
    ("Dhaka", 23.81, 90.41), ("Bangkok", 13.76, 100.50), ("Singapore", 1.35, 103.82),
    ("Jakarta", -6.21, 106.85), ("Manila", 14.60, 120.98), ("Hong Kong", 22.32, 114.17),
    ("Shanghai", 31.23, 121.47), ("Beijing", 39.90, 116.41), ("Seoul", 37.57, 126.98),
    ("Osaka", 34.69, 135.50), ("Taipei", 25.03, 121.57), ("Perth", -31.95, 115.86),
    ("Brisbane", -27.47, 153.03), ("Melbourne", -37.81, 144.96), ("Darwin", -12.46, 130.84),
    ("Auckland", -36.85, 174.76),
)
DEFAULT_REGION_POINT_COUNT = 8
#: The sphere rw_hex_points measures distances on (rw_mpas MPAS_EARTH_RADIUS_M).
MPAS_EARTH_RADIUS_M = 6371229.0


def grid_sphere_radius(grid) -> float | None:
    """An open grid file's ``sphere_radius``, or ``None`` when it has none or it is not a positive number."""

    try:
        radius = float(getattr(grid, "sphere_radius"))
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return radius if math.isfinite(radius) and radius > 0.0 else None


def grid_length_to_earth_m(radius: float) -> float:
    """Metres on the Earth for one unit of a grid file's own lengths.

    A grid file's ``dcEdge`` (and the square root of its ``areaCell``) is in
    the units of its own sphere: metres on a grid already scaled to the
    Earth, radians of arc on the unit sphere a mesh generator writes
    (``sphere_radius = 1.0``; the zoom globes are such files).  The model
    scales every grid to the Earth when it starts, so a length there is the
    file's length times the Earth's radius over the file's.  The point
    check, the cell spacings behind the views and the brand's measured
    spacing all take their scale here, so maps, soundings and meteograms
    read one spacing off one grid.

    THE BREAKAGE THIS PREVENTS (a 240-to-60 km zoom globe, 2026-11-14): the
    brand's measured spacing read ``dcEdge`` as metres, the grid was a
    unit-sphere file (shortest edge 0.0077), and every sounding and
    meteogram of the run was headed "Variable-resolution globe to 0 km".
    """

    return 1.0 if radius == MPAS_EARTH_RADIUS_M else MPAS_EARTH_RADIUS_M / radius


def mesh_point_check(mesh, points) -> tuple[list, list, tuple[float, float]] | None:
    """``(on_mesh, off_mesh, (centre_lat, centre_lon))`` for ``points`` on a mesh, or ``None``.

    The rule is rw_hex_points' own (rw_mpas ``PointSampler``): a point is off
    the mesh when its nearest cell centre is further away than that cell's
    spacing, ``sqrt(2 * areaCell / sqrt(3))`` on the unit sphere times the
    MPAS radius.  ``off_mesh`` items are ``(name, lat, lon, nearest_km,
    spacing_km)``.  ``None`` when the mesh cannot be read; the caller then
    passes the points through and rw_hex_points decides.
    """
    if mesh is None:
        return None
    try:
        import numpy as np
        from netCDF4 import Dataset

        from .netcdf_lock import NETCDF
        with NETCDF, Dataset(mesh) as grid:
            lat = np.asarray(grid["latCell"][:], dtype=np.float64)
            lon = np.asarray(grid["lonCell"][:], dtype=np.float64)
            area = np.asarray(grid["areaCell"][:], dtype=np.float64)
            radius = grid_sphere_radius(grid)
    except (OSError, ValueError, KeyError, AttributeError, ImportError):
        return None
    if lat.size == 0 or radius is None:
        return None
    cells = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=1)
    mean = cells.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm > 0.0:
        centre = mean / norm
        centre_deg = (math.degrees(math.asin(max(-1.0, min(1.0, float(centre[2]))))),
                      math.degrees(math.atan2(float(centre[1]), float(centre[0]))))
        reach = float(np.arccos(np.clip(cells @ centre, -1.0, 1.0)).max())
    else:
        centre, centre_deg, reach = None, (0.0, 0.0), math.pi
    spacing_km = np.sqrt(2.0 * area / math.sqrt(3.0)) * grid_length_to_earth_m(radius) / 1000.0
    reach += float(spacing_km.max()) / (MPAS_EARTH_RADIUS_M / 1000.0)
    on_mesh, off_mesh = [], []
    for name, plat, plon in points:
        p, q = math.radians(plat), math.radians(plon)
        target = np.array((math.cos(p) * math.cos(q), math.cos(p) * math.sin(q), math.sin(p)))
        if centre is not None and math.acos(max(-1.0, min(1.0, float(centre @ target)))) > reach:
            # Beyond every cell plus the widest spacing: off the mesh, and the
            # distance to the domain edge is all a note needs.
            beyond = (math.acos(max(-1.0, min(1.0, float(centre @ target)))) - reach) * MPAS_EARTH_RADIUS_M / 1000.0
            off_mesh.append((name, plat, plon, None, beyond))
            continue
        dots = cells @ target
        index = int(np.argmax(dots))
        chord = float(np.linalg.norm(cells[index] - target))
        km = 2.0 * math.asin(max(0.0, min(1.0, chord / 2.0))) * MPAS_EARTH_RADIUS_M / 1000.0
        if km > float(spacing_km[index]):
            off_mesh.append((name, plat, plon, km, float(spacing_km[index])))
        else:
            on_mesh.append((name, plat, plon))
    return on_mesh, off_mesh, centre_deg


def region_default_points(check: tuple[list, list, tuple[float, float]],
                          requested: tuple[float, float] | None = None) -> list:
    """A limited-area run's default points: the place it was asked for (``requested``, else the domain's centre), then
    the cities of :data:`REGION_CITIES` on its mesh, nearest that place first."""

    on_mesh, _off, (clat, clon) = check
    name, lat, lon = "Domain centre", round(clat, 3), round(clon, 3)
    if requested is not None:
        name, (lat, lon) = point_products.REQUESTED_POINT, requested
    cities = sorted(on_mesh, key=lambda p: great_circle_km(lat, lon, p[1], p[2]))
    return point_products.centre_first(cities, name, lat, lon)[:DEFAULT_REGION_POINT_COUNT]

POINTS_ENV = engines.POINTS.env_names[0]


def add_label_arguments(parser) -> None:
    """``--model-label`` and ``--brand`` on a door that ends in the product
    stage, forwarded to ``woof hex products`` by :func:`label_argv`.

    THE BREAKAGE THIS PREVENTS (WOOF sounding labels, 2026-10-23): the
    products door took ``--model-label`` but ``woof hex global`` (and the
    region, variable-resolution, storm-following and ensemble doors) had no
    way to pass it, so every point sounding a host launched through a door
    said "hex 121 km" top left with nothing top right, whatever the host
    called the model.  Unset, nothing is forwarded and the products door
    keeps its own defaults."""

    parser.add_argument(
        "--model-label", default=None, metavar="NAME",
        help="the model the maps and soundings name, top left (e.g. 'WOOF-HEX-A'; "
             "the mesh spacing is added; a map's row takes 32 characters, a longer "
             "name ends in its whole words and '...'); forwarded to the product "
             "stage. Default: hex")
    parser.add_argument(
        "--brand", default=None, metavar="TEXT",
        help="bold text at the top right of every sounding and meteogram (e.g. "
             "'WOOF-HEX-A · Global 120 km · Init GFS 22 Oct 2026 00Z'); forwarded "
             "to the product stage. Default: composed from the run's own records "
             "(shape, finest spacing, init source and time)")
    add_view_label_argument(parser, forwarded=True)
    point_products.add_point_arguments(parser)


def add_view_label_argument(parser, *, forwarded: bool = False) -> None:
    """``--view-label VIEW=TEXT``: a view's map headline in a caller's words."""

    parser.add_argument(
        "--view-label", action="append", default=None, metavar="VIEW=TEXT",
        help="the headline of one view's maps (repeatable), e.g. 'refined-core=Core zoom 8-38 km'; "
             "'{spacing}' in TEXT becomes the spacing of the mesh cells the picture samples, "
             "'·' and '→' are drawn as ' ' and '-', at most 32 characters"
             + ("; forwarded to the product stage" if forwarded else "")
             + ". Default: the view's name (Core zoom, Around the core, Whole globe, Region, "
               "Moving core, or the view's own name) and the spacing the picture samples")


def label_argv(args) -> list[str]:
    """The ``woof hex products`` flags a door forwards for its labels and its point pictures."""

    argv: list[str] = []
    if getattr(args, "model_label", None):
        argv += ["--model-label", str(args.model_label)]
    if getattr(args, "brand", None):
        argv += ["--brand", str(args.brand)]
    for item in getattr(args, "view_label", None) or ():
        argv += ["--view-label", str(item)]
    return argv + point_products.point_argv(args)


# ---------------------------------------------------------------------------
# each view's headline name
# ---------------------------------------------------------------------------
#: What each view is called in its pictures' headline: the words the WOOF
#: site's grid menu uses for it (the site grid menu names, gridName and
#: messages productBrowser.grids), so the picture and the menu say one thing.
#: Any other view (north-america, europe, a --region NAME) is called by its
#: own name in title case, as the menu calls it (viewTitle).
VIEW_TITLES = {
    "refined-core": "Core zoom",
    "refined-context": "Around the core",
    "event": "Around the point",
    "region": "Region",
    "global": "Whole globe",
}
#: A storm-following run's core, which moves with what it follows.
MOVING_CORE_TITLE = "Moving core"
#: The widest text the converter puts in place of ``{spacing}`` ("12.5-128 km"):
#: a view's name is cut to its whole words that leave this much room.
SPACING_TEXT_ROOM = len("12.5-128 km")


def view_title(view: str, *, moving: bool = False) -> str:
    """The headline a view's pictures carry, for the converter to finish:
    ``Core zoom {spacing}`` -> ``Core zoom 8-38 km``, where the converter
    reads the spacing off the mesh cells that picture samples, finest first
    (rw_mpas_convert --grid-label).

    THE BREAKAGE THIS PREVENTS (2026-10-30): every view of a zoom globe
    was headlined by the WHOLE mesh's range and the picture grid's spacing,
    so the site's ``Core zoom · 8 → 38 km`` opened a picture titled ``(hex
    133-6.9 km) ... Δx 8.063 km`` and ``Around the core
    · 6 → 96 km`` one saying ``Δx 6.08 km``."""

    numbered = re.fullmatch(r"refined-core-(\d+)", view)
    if moving and view == "refined-core":
        name = MOVING_CORE_TITLE
    elif numbered:
        # a mesh's second, third... fine region (woof.hex.fine_regions)
        name = f"{VIEW_TITLES['refined-core']} {numbered.group(1)}"
    else:
        name = VIEW_TITLES.get(view) or " ".join(
            word[:1].upper() + word[1:] for word in re.split(r"[-_\s]+", view) if word)
    words = name.split()
    token = render_door.GRID_LABEL_SPACING_TOKEN
    while words and len(" ".join(words)) + 1 + SPACING_TEXT_ROOM > render_door.GRID_LABEL_MAX_CHARS:
        words.pop()
    return f"{' '.join(words)} {token}" if words else token


def fine_centre(mesh) -> tuple[float, float] | None:
    """(lat, lon) of a mesh's finest cells: a zoom globe's core (the largest of several apart), a limited-area mesh's
    middle; None for a globe of one spacing (its finest cells are everywhere) or a grid that cannot be read."""
    if mesh is None:
        return None
    apart = separate_regions(mesh)
    if apart:
        return apart[0]["lat"], apart[0]["lon"]
    try:
        import numpy as np
        from netCDF4 import Dataset

        from .netcdf_lock import NETCDF
        with NETCDF, Dataset(mesh) as grid:
            lat = np.asarray(grid["latCell"][:], dtype=np.float64)
            lon = np.asarray(grid["lonCell"][:], dtype=np.float64)
            area = np.asarray(grid["areaCell"][:], dtype=np.float64)
    except (OSError, ValueError, KeyError, IndexError, TypeError, ImportError):
        return None
    if area.size == 0:
        return None
    fine = area <= 1.6 * np.percentile(area, 0.5)
    xyz = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=1)[fine].mean(axis=0)
    norm = float(np.linalg.norm(xyz))
    if norm < 0.5:
        return None
    return math.degrees(math.asin(float(xyz[2]) / norm)), math.degrees(math.atan2(float(xyz[1]), float(xyz[0])))


#: The views a regional or zoom run's maps headline by their place (place_view_title), and the words around it.
PLACE_VIEWS = {"refined-core": "{place}", "region": "{place}", "refined-context": "Around {place}"}


def place_view_title(view: str, place: str | None, spacing: str | None = None, *, moving: bool = False) -> str | None:
    """A regional or zoom view's headline by its place: ``Oklahoma City 3-12 km``, ``Around Oklahoma City 3-96 km``.
    ``spacing`` is the view's own plain spacing where the door knows it (a limited-area mesh's, finest first), else the
    converter fills it from the cells the picture samples.  None for any other view, a run that follows a storm, or
    a run with no place.

    THE BREAKAGE THIS PREVENTS (row 854 of the 20 Dec 2026 list): a regional map's headline never said where it was,
    only ``Region`` or ``Core zoom`` and a spacing such as ``6.8-3 km``."""

    if not place or moving or view not in PLACE_VIEWS:
        return None
    token = render_door.GRID_LABEL_SPACING_TOKEN
    label = fit_view_label(f"{PLACE_VIEWS[view].format(place=place)} {token}")
    return label.replace(token, spacing) if spacing else label


def view_place(mesh, requested: tuple[float, float] | None) -> str | None:
    """The place a run's regional and core maps are headlined by: the one it was asked for, else its finest cells'."""
    from . import places

    centre = requested if requested is not None else fine_centre(mesh)
    return places.short_name(*centre) if centre is not None else None


def region_captions(fine) -> dict[str, str]:
    """The headline of each separate fine region's view: the region's name in the spec, else the place it is over.

    THE BREAKAGE THIS PREVENTS (``zoom --storms``, 23 Dec 2026): four storm areas in Florida, Europe and Africa have
    their mean in the Atlantic, and the map of the Florida one was headlined ``44.77N 23.23W 3-17 km``."""
    from . import places

    return {"refined-core" if i == 0 else f"refined-core-{i + 1}":
            fit_view_label(f"{r.get('name') or places.short_name(r['lat'], r['lon'])} "
                           f"{render_door.GRID_LABEL_SPACING_TOKEN}") for i, r in enumerate(fine)}


def caller_view_label(text: str) -> str:
    """A caller's headline for a view (``--view-label VIEW=TEXT``) as the
    picture draws it: the menu's separators made plain (``Core zoom · 8 → 38
    km`` -> ``Core zoom 8-38 km``: the map font draws ASCII), whitespace made
    one space, and held to the headline's limits.  Refused by name rather
    than dropped: rw_wrfbatch draws no label longer than 32 characters or
    holding '|', and the converter refuses one."""

    label = " ".join(str(text).replace("\u00b7", " ").split())
    label = re.sub(r"\s*\u2192\s*", "-", label)
    if not label:
        raise ProductDoorError("--view-label needs text after VIEW=")
    if any(ord(ch) < 32 or ch == "|" for ch in label):
        raise ProductDoorError(
            f"--view-label {label!r} holds a control character or '|', the map metadata row's separator")
    shortened = fit_view_label(label)
    if shortened != label:
        print(f"PRODUCTS view label {label!r} is longer than the map headline's "
              f"{render_door.GRID_LABEL_MAX_CHARS} characters once its spacing is filled in; drawn as {shortened!r}",
              flush=True)
    return shortened


#: Words a shortened headline does not end on ("Svalbard and the" reads as cut; "Svalbard" does not).
_LABEL_TAIL_WORDS = frozenset({"and", "the", "of", "to", "in", "on", "at", "by", "for", "a", "an", "&", "-",
                               "de", "del", "la", "le", "les", "du", "des", "et", "y", "e", "da", "do", "und"})


def fit_view_label(label: str) -> str:
    """A view headline cut to whole words so it fits the converter's 32 characters with its spacing filled in.

    ``{spacing}`` becomes the spacing of the cells the picture samples, which no caller can know ahead of the draw
    ("4.1-52 km", at most :data:`SPACING_TEXT_ROOM` characters), so the name before it keeps the room the widest
    spacing needs, as :func:`view_title` does for the door's own names. A label with no ``{spacing}`` is cut to its
    whole words and ``...``.

    THE BREAKAGE THIS PREVENTS (render-anywhere item 28, Svalbard, hex 0.6.2, 22 Nov 2026): ``--view-label
    "arctic=Svalbard and the Arctic {spacing}"`` is 23 characters as typed and passed this door's check (which
    filled in 8 characters), the converter filled in "4.1-52 km", refused the 33-character headline, and the whole
    view was lost: no map for any product or hour, ``failed_views=arctic``. A label never costs a view now."""

    limit = render_door.GRID_LABEL_MAX_CHARS
    token = render_door.GRID_LABEL_SPACING_TOKEN
    if token in label:
        head, _, tail = label.partition(token)
        room = limit - SPACING_TEXT_ROOM - len(tail.replace(token, ""))
        if len(head.rstrip()) + (1 if head.endswith(" ") else 0) <= room:
            return label
        words = head.split()
        while words and (len(" ".join(words)) + 1 > room or words[-1].lower() in _LABEL_TAIL_WORDS):
            words.pop()
        name = " ".join(words) if words else head.strip()[: max(0, room - 4)].rstrip() + "..."
        return f"{name} {token}{tail.replace(token, '')}".strip() if name else f"{token}{tail}"
    if len(label) <= limit:
        return label
    words = label.split()
    while words and (len(" ".join(words)) + 3 > limit or words[-1].lower() in _LABEL_TAIL_WORDS):
        words.pop()
    return (" ".join(words) if words else label[: limit - 3].rstrip()) + "..."


def view_labels(items) -> dict[str, str]:
    """``--view-label VIEW=TEXT`` items as ``{view: headline}``; a view named
    twice keeps its last text, as a repeated flag does."""

    labels: dict[str, str] = {}
    for item in items or ():
        view, sep, text = str(item).partition("=")
        if not sep:
            raise ProductDoorError(f"--view-label {item!r} is not VIEW=TEXT (refined-core=Core zoom 8-38 km)")
        labels[render_door.checked_view(view.strip())] = caller_view_label(text)
    return labels


def points_take_brand(points_exe: Path) -> bool:
    """Whether this ``rw_hex_points`` draws ``--brand``.

    THE BREAKAGE THIS PREVENTS: a ``rw_hex_points`` built before the flag
    refuses any flag it does not know ("unknown flag --brand"), so passing
    it unconditionally would cost every point picture on an older engine.
    Such a build draws without the brand and the products log says so."""

    try:
        probe = subprocess.run([str(points_exe), "--help"], capture_output=True,
                               text=True, errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return "--brand" in (probe.stdout or "") + (probe.stderr or "")


# ---------------------------------------------------------------------------
# the sounding brand, from the run's own records
# ---------------------------------------------------------------------------
#: The model a hex sounding names top right.  A sounding never shows a default
#: tool name or nothing there; the header comes from the run's own metadata on
#: every path.
BRAND_MODEL = "WOOF-HEX-A"
#: The brand with nothing known about the run, not even the model.
BRAND_FALLBACK = "WOOF"
BRAND_SHAPES = {
    "global": "Global",
    "variable-resolution": "Variable-resolution globe to",
    "region": "Region",
    "storm-following": "Storm-following",
}
_BRAND_SHAPES_WITHOUT_SPACING = {"variable-resolution": "Variable-resolution globe"}
#: Words a source's display name may lead with that name its agency, not the model.
_SOURCE_AGENCIES = {"NCEP", "ECMWF", "DWD", "NOAA"}
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def spacing_text(km, *, measured: bool = False) -> str | None:
    """``3``, ``120``, ``3.75``: a spacing in km as the brand writes it.

    A row's declared spacing is written as declared.  A spacing measured
    from the grid's edges is not a round number (a 120 km globe's median
    edge is 120.4 km), so it is written to the kilometre at 10 km and up,
    and to the nearest quarter kilometre below when it is that close."""

    try:
        km = float(km)
    except (TypeError, ValueError):
        return None
    if not (km > 0.0) or km != km or km == float("inf"):
        return None
    if measured:
        if km >= 10.0:
            km = float(round(km))
        else:
            quarter = round(km * 4.0) / 4.0
            km = quarter if quarter > 0 and abs(km - quarter) <= 0.05 * km else round(km, 2)
    return f"{round(km, 4):g}"


def brand_time(start: str | None) -> str | None:
    """``2026-10-23_18:00:00`` -> ``23 Oct 2026 18Z`` (``18:30Z`` off the hour)."""

    if not start:
        return None
    text = str(start).strip().replace("T", "_").rstrip("Z")
    for layout in ("%Y-%m-%d_%H:%M:%S", "%Y-%m-%d_%H:%M", "%Y-%m-%d_%H", "%Y%m%d%H"):
        try:
            when = _dt.datetime.strptime(text, layout)
            break
        except ValueError:
            continue
    else:
        return None
    hour = f"{when.hour:02d}" if when.minute == 0 else f"{when.hour:02d}:{when.minute:02d}"
    return f"{when.day} {_MONTHS[when.month - 1]} {when.year} {hour}Z"


def default_brand(*, shape: str | None = None, spacing_km=None, source: str | None = None,
                  start: str | None = None, model: str | None = BRAND_MODEL,
                  spacing_measured: bool = False) -> str:
    """The top-right text of a sounding when no ``--brand`` is given:
    ``WOOF-HEX-A · Storm-following 3 km · Init GFS 23 Oct 2026 18Z``.

    ``shape`` is one of :data:`BRAND_SHAPES` (global row, variable-resolution
    globe, limited-area region, storm-following).  A part the run does not
    record is dropped, never guessed: no source gives ``Init 23 Oct 2026
    18Z``, nothing at all gives ``WOOF-HEX-A``, and no model ``WOOF``.  Every
    door that ends in the product stage gets its brand here, so none can
    fall back to an empty top right."""

    parts = [str(model).strip() if model and str(model).strip() else BRAND_FALLBACK]
    km = spacing_text(spacing_km, measured=spacing_measured)
    if shape in BRAND_SHAPES:
        parts.append(f"{BRAND_SHAPES[shape]} {km} km" if km
                     else _BRAND_SHAPES_WITHOUT_SPACING.get(shape, BRAND_SHAPES[shape]))
    elif km:
        parts.append(f"{km} km")
    init = " ".join(p for p in (source, brand_time(start)) if p)
    if init:
        parts.append(f"Init {init}")
    return " · ".join(parts)


def _source_short_name(display_name: str) -> str | None:
    """``NCEP GFS 0.25 degree, cycle step 0`` -> ``GFS``; ``ECMWF IFS ENS open
    data ...`` -> ``IFS ENS``: the model words of a source row's display name."""

    words = display_name.split()
    while words and words[0] in _SOURCE_AGENCIES:
        words = words[1:]
    kept: list[str] = []
    for word in words:
        bare = word.rstrip(",;:")
        if not bare or not bare[0].isupper():
            break
        kept.append(bare)
        if bare != word:
            break
    return " ".join(kept) or None


def source_row(text: str | None, table: dict | None = None) -> dict | None:
    """The init-source row a receipt's ``init.source`` words name first, or ``None`` (:func:`brand_source`)."""

    if not text:
        return None
    if table is None:
        try:
            from . import init_sources
            table = init_sources.load_table()
        except Exception:  # noqa: BLE001 - no table, no source named
            return None
    rows = table.get("sources") or ()
    lowered = str(text).strip().lower()
    by_display = [row for row in rows if row.get("display_name")
                  and lowered.startswith(str(row["display_name"]).lower())]
    if by_display:
        return max(by_display, key=lambda r: len(r["display_name"]))
    token = re.split(r"[\s;,]+", lowered, maxsplit=1)[0].replace("_", "-")
    for row in rows:
        if token in {str(n).strip().lower().replace("_", "-")
                     for n in (row.get("id"), *row.get("aliases", ())) if n}:
            return row
    return None


def brand_source(text: str | None, table: dict | None = None) -> str | None:
    """The init source a receipt's ``init.source`` names, as the brand
    writes it (``GFS``, ``ERA5``, ``HRRR``), or ``None``.

    The doors write a source row's id or display name first (``gfs
    2026-10-23T18; global row ...``, ``gfs analysis; moving run member
    m0``), so the name is looked up in the init-source table; text that
    names no row (``staged analysis``) gives no source rather than a guess."""

    row = source_row(text, table)
    if row is None:
        return None
    return _source_short_name(str(row.get("display_name") or "")) or str(row["id"]).upper()


def moving_controller(forecast_dir: Path | None) -> dict | None:
    """The moving run's ``controller.json`` when ``forecast_dir`` is one of
    its segments (``<run>/segment-NNN/fc``), else ``None``."""

    if forecast_dir is None:
        return None
    segment = Path(forecast_dir).resolve().parent
    if not segment.name.startswith("segment-"):
        return None
    try:
        state = json.loads((segment.parent / "controller.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return state if isinstance(state, dict) and "segments" in state else None


def moving_window_history(forecast_dir: Path | None, histories: list[Path], mesh: Path,
                          init: Path | None) -> tuple[list[Path], dict[str, tuple[Path, Path | None]]]:
    """The closed prefix of this moving member, with each frame's own grid and init.

    Segment clocks retain the original run start, but a later segment stores only
    its own times. Window products need the earlier segments too. Never borrow a
    sibling roster member, a future segment, or a failed attempt beyond the next
    segment's start. At a shared time the newer segment's carried state wins.
    """
    return moving_window(forecast_dir, histories, mesh, init)[:2]


def moving_window(forecast_dir: Path | None, histories: list[Path], mesh: Path, init: Path | None,
                  ) -> tuple[list[Path], dict[str, tuple[Path, Path | None]], dict[str, tuple[Path, Path, Path | None]]]:
    """:func:`moving_window_history`, and for each move the older mesh's frame of the same time.

    The third item is ``{stamp: (frame, grid, init)}``: at that time the run went from this frame's mesh to the mesh
    of the frame the list holds. The two frames hold the same totals on two meshes, which is what joins the rain on
    either side of a move (:mod:`woof.hex.moving_totals`)."""
    sources = {str(p): (mesh, init) for p in histories}
    joins: dict[str, tuple[Path, Path, Path | None]] = {}
    if forecast_dir is None or moving_controller(forecast_dir) is None:
        return histories, sources, joins
    segment = Path(forecast_dir).resolve().parent
    stamps = [frame_stamp(p) for p in histories]
    if not stamps or any(s is None for s in stamps):
        return histories, sources, joins
    first = min(stamps)
    by_time = {}

    def begins(stamp, grid):
        # Frames of an attempt past this start are not the run's. A segment made again from the same start keeps the
        # older mesh's frame the first attempt met.
        for late in [s for s in joins if s > stamp]:
            del joins[late]
        older = by_time.get(stamp)
        if older is not None and stamp not in joins and Path(sources[str(older)][0]) != Path(grid):
            joins[stamp] = (older, *sources[str(older)])

    for previous in sorted(segment.parent.glob("segment-*")):
        if previous.name >= segment.name:
            continue
        try:
            record = json.loads((previous / "command.json").read_text(encoding="utf-8"))
            command = record["command"]
            grid = Path(command[command.index("--grid") + 1])
            initial = Path(command[command.index("--init") + 1])
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            raise ProductDoorError(f"cannot read moving window source {previous}/command.json: {error}") from error
        folder = previous / "fc"
        stored = (sorted(folder.glob("cuda-history.*.nc")) or sorted(folder.glob("history.*.nc"))
                  or native_output_frames(folder))
        earlier = [(frame_stamp(p), p) for p in stored]
        earlier = [(stamp, p) for stamp, p in earlier if stamp is not None]
        if earlier:
            begin = min(stamp for stamp, _ in earlier)
            begins(begin, grid)
            by_time = {stamp: p for stamp, p in by_time.items() if stamp < begin}
        for stamp, path in earlier:
            if stamp is not None and stamp <= first:
                by_time[stamp] = path
                sources[str(path)] = (grid, initial)
    begins(first, mesh)
    by_time = {stamp: p for stamp, p in by_time.items() if stamp < first}
    by_time.update({frame_stamp(p): p for p in histories})
    return [by_time[stamp] for stamp in sorted(by_time)], sources, joins


def _mesh_row_spacing(mesh_name: str | None, mesh: Path | None,
                      extra_rows=()) -> tuple[float | None, float | None]:
    """(finest, coarsest) km a registered mesh row declares for this run's mesh."""

    try:
        from . import mesh_rows
        files = [*mesh_rows.row_files(), *[Path(p) for p in extra_rows if p]]
        rows = [row for location in files if Path(location).is_file()
                for row in mesh_rows.read_rows(location)]
    except Exception:  # noqa: BLE001 - an unreadable row file names no spacing
        rows = []
    grid = str(mesh) if mesh is not None else None
    for row in rows:
        if (mesh_name and row.name == mesh_name) or (grid and row.grid == grid):
            fine = row.fine_dx_m or row.nominal_dx_m
            return (float(fine) / 1000.0 if fine else None,
                    float(row.background_km) if row.background_km else None)
    # The registered mesh by the name the run recorded, else by the name its grid file gives itself
    # (``x1.40962.grid.nc``). THE BREAKAGE THIS PREVENTS (0.7.13, a 120 km globe): a run that recorded no mesh name
    # was branded from the grid's measured median edge, 121.2 km, and every sounding and meteogram read
    # "Global 121 km" on the mesh registered and ordered as 120 km.
    names = [mesh_name] if mesh_name else []
    if mesh is not None:
        from .forecast_door import grid_mesh_name
        names.append(grid_mesh_name(Path(mesh)))
    for name in names:
        try:
            from .forecast_door import load_registry
            row = load_registry().get(name)
        except Exception:  # noqa: BLE001
            row = None
        if row is not None and row.nominal_dx_m:
            coarse = row.coarsest_dx_m or row.nominal_dx_m
            return float(row.nominal_dx_m) / 1000.0, float(coarse) / 1000.0
    return None, None


def registered_uniform_spacing(mesh_name: str | None, mesh: Path | None) -> str | None:
    """The spacing every view of a registered quasi-uniform mesh is headlined with (``"120 km"``), or ``None`` for a
    variable mesh or one no registered row names, whose views keep the converter's measured spacing.

    THE BREAKAGE THIS PREVENTS (0.7.15, a 120 km globe): the converter filled each view's ``{spacing}`` from the median
    cell edge it sampled, 121.2 km, so the maps read "Europe 121 km" and "North America 121 km" on the mesh registered
    and ordered as 120 km, beside soundings that read "Global 120 km"."""

    fine, coarse = _mesh_row_spacing(mesh_name, mesh)
    if not fine or not coarse or abs(fine - coarse) > 1e-6 * max(fine, coarse):
        return None
    # A registry row of a variable mesh may name only its finest spacing: the grid itself says whether it is uniform.
    return f"{fine:g} km" if mesh_is_uniform_globe(mesh) else None


def _mesh_file_spacing(mesh: Path | None) -> tuple[float | None, float | None]:
    """(finest, coarsest) km measured from the grid's own ``dcEdge``: the
    median edge on a uniform mesh (its nominal spacing), the shortest on a
    variable one.  The edges are in the units of the file's own sphere
    (``grid_length_to_earth_m``); a file that names no sphere is read as
    metres."""

    if mesh is None:
        return None, None
    try:
        import numpy as np
        from netCDF4 import Dataset

        from .netcdf_lock import NETCDF
        with NETCDF, Dataset(mesh) as grid:
            if "dcEdge" not in grid.variables:
                return None, None
            edges = np.asarray(grid["dcEdge"][:], dtype=np.float64)
            radius = grid_sphere_radius(grid)
    except Exception:  # noqa: BLE001 - not a readable grid
        return None, None
    if radius is not None:
        edges = edges * grid_length_to_earth_m(radius)
    edges = edges[edges > 0.0]
    if edges.size == 0:
        return None, None
    low, high = float(edges.min()), float(edges.max())
    fine = float(np.median(edges)) if high < 2.0 * low else low
    return fine / 1000.0, high / 1000.0


def init_source_receipt(init: Path | None) -> dict:
    """The ``init-source-receipt.json`` the init-source door wrote beside
    the run's init (``source`` row id, ``cycle``), or ``{}``."""

    if init is None:
        return {}
    try:
        doc = json.loads((Path(init).parent / "init-source-receipt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def run_brand_metadata(*, forecast_dir: Path | None, receipt: dict, mesh: Path | None,
                       limited_area: bool, uniform: bool | None,
                       start: str | None, init: Path | None = None) -> dict:
    """What a run records about itself for its brand: shape, finest spacing,
    init source and start, each ``None`` when the run does not record it.

    * shape: a segment of a moving run (its ``controller.json``) is
      storm-following; a limited-area mesh a region; else the refined-core
      view's verdict (``uniform``), else the declared or measured spacing
      range, decides global row against variable-resolution globe.
    * spacing: the mesh row the run was bound to (``$WOOF_HEX_MESH_ROWS``,
      a moving run's member rows, the built-in registry), else the grid.
    * source: the receipt's ``init.source``, through the init-source table,
      else the init-source receipt beside the init (a first look draws
      before the forecast receipt exists).
    * start: ``--simulation-start`` or the receipt's ``schedule.start_time``,
      else that init-source receipt's cycle."""

    controller = moving_controller(forecast_dir)
    member_rows = [m.get("mesh_rows") for m in ((controller or {}).get("members") or {}).values()
                   if isinstance(m, dict)]
    mesh_name = receipt_text(receipt, "mesh", "name")
    fine, coarse = _mesh_row_spacing(mesh_name, mesh, member_rows)
    measured = False
    if fine is None:
        fine, coarse = _mesh_file_spacing(mesh)
        measured = fine is not None
    if controller is not None:
        shape = "storm-following"
    elif limited_area:
        shape = "region"
    else:
        if uniform is None and fine and coarse:
            uniform = coarse < 2.0 * fine
        shape = None if uniform is None else ("global" if uniform else "variable-resolution")
    source = brand_source(receipt_text(receipt, "init", "source"))
    if source is None or not start:
        made = init_source_receipt(init)
        source = source or brand_source(made.get("source") if isinstance(made.get("source"), str) else None)
        start = start or (made.get("cycle") if isinstance(made.get("cycle"), str) else None)
    return {"shape": shape, "spacing_km": fine, "spacing_measured": measured,
            "source": source, "start": start}


def great_circle_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    return EARTH_RADIUS_KM * math.acos(max(-1.0, min(1.0, c)))


#: The request the MPAS suite route (woof.hex.mpasphys.forecast_v842) writes beside its stream files.
NATIVE_REQUEST = "native-physics-request.json"


def native_request(forecast_dir: Path | None) -> dict:
    """The MPAS suite route's own request for a run folder, or ``{}``."""

    if forecast_dir is None:
        return {}
    try:
        doc = json.loads((Path(forecast_dir) / NATIVE_REQUEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def native_output_frames(forecast_dir: Path) -> list[Path]:
    """The frames of the MPAS suite route's ``output`` stream, from the template its request names.

    THE BREAKAGE THIS PREVENTS: ``woof hex products RUN_DIR`` refused every MPAS suite run, because that
    route writes MPAS's own stream files (``output.$Y-$M-$D_$h.$m.$s.nc`` in a native deck,
    ``history.$Y-...`` from the Registry default) and the door only looked for ``cuda-history.*``/``history.*``
    (hexmx proof, 2026-10-16).  The stream's filename template is read from the run's own request, so any
    deck's naming is found without a guess.
    """

    for stream in native_request(forecast_dir).get("streams") or ():
        if not isinstance(stream, dict) or stream.get("name") != "output":
            continue
        template = str(stream.get("filename") or "")
        if not template or "output" not in (stream.get("directions") or ()):
            continue
        pattern = re.sub(r"\$[YMDhms]", "*", template)
        return sorted(p for p in Path(forecast_dir).glob(pattern) if p.is_file())
    return []


#: What rw_hex_points reads at the ground of every frame, each under the names a history may carry it by: a sounding
#: and a meteogram start from them.
POINT_GROUND = (("surface_pressure", "PSFC"), ("t2m", "t2", "T2"), ("q2", "Q2"), ("u10", "U10"), ("v10", "V10"))


def maps_in_tree(out_case: Path) -> int:
    """The maps a case's tree holds, whoever drew them (this pass, or the draws while the forecast ran); the point
    pictures are counted apart."""

    try:
        return sum(1 for png in Path(out_case).rglob("*.png") if png.relative_to(out_case).parts[0] != "points")
    except OSError:
        return 0


def histories_without_ground(histories: list[Path]) -> tuple[list[Path], list[str]]:
    """``(frames, names)``: the source's frames and the ground fields of :data:`POINT_GROUND` they lack, when its first
    or its last frame lacks one, else ``([], [])``.

    Two header reads by the Rust reader: every frame after the first comes from the forecast's own stream, so the last
    answers for them; the first is the start's (it may keep a 2 m temperature the stream never writes).

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.13, the `none` suite, a 1 h 3 km region, 21 Dec 2026): the frames had
    no t2m, q2, u10 or v10 (no surface layer), rw_hex_points refused ("carries no T2, which a sounding needs"), and
    the products ended with exit 1, every map drawn. Only surface_pressure was looked for.
    """

    from woof.netcdf_bridge import open_dataset

    if not histories:
        return [], []
    for frame in dict.fromkeys((Path(histories[0]), Path(histories[-1]))):
        try:
            names = set(open_dataset(frame).variables)
        except Exception:
            continue  # unreadable here: rw_hex_points names the defect itself
        absent = [ways[0] for ways in POINT_GROUND if not names & set(ways)]
        if absent:
            return [Path(p) for p in histories], absent
    return [], []


def discover_histories(source: Path) -> list[Path]:
    """History frames in a forecast output folder, valid-time order."""

    source = Path(source)
    found = (sorted(source.glob("cuda-history.*.nc")) or sorted(source.glob("history.*.nc"))
             or native_output_frames(source))
    if not found:
        raise ProductDoorError(
            f"{source} holds no cuda-history.*.nc or history.*.nc frame, nor the "
            f"output stream a {NATIVE_REQUEST} names; the "
            f"product door draws history frames and there are none to draw. "
            f"Point --forecast at the forecast door's --out folder or pass "
            f"--history.")
    return found


_STAMP = re.compile(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})[.:](\d{2})[.:](\d{2})")


def frame_stamp(path: Path) -> str | None:
    m = _STAMP.search(Path(path).name)
    if not m:
        return None
    y, mo, d, h, mi, s = m.groups()
    return f"{y}-{mo}-{d}_{h}:{mi}:{s}"


#: The maps a viewer opens on, in this order: fields that have content in every frame, the start included.
#: THE BREAKAGE THIS PREVENTS (hex 1 km LAM fast start, GFS 2025-05-19 18Z over Oklahoma City, 2026-10-23): a
#: cold start carries no hydrometeors, so the f000 composite reflectivity -- drawn 12.7 s into the forecast and
#: the map a viewer showed first -- was an empty map.  Reflectivity joins the opening maps from the first frame
#: that has echoes (``first_maps``), and a viewer that opens it starts on that frame.
FIRST_MAPS = ("2m_temperature_10m_winds", "10m_wind_speed_and_direction", "sbcape")
ECHO_MAP = "composite_reflectivity"
#: The weakest reflectivity that counts as an echo (dBZ): the first step of the renderer's reflectivity scale.
ECHO_DBZ = 10.0
#: Reflectivity as a history stores it: the 2-D column maximum where the run writes one, else the 3-D field.
ECHO_FIELDS = ("refl10cm_max", "refl10cm")
#: Values per read of the reflectivity scan, so a fine global mesh is read in cell blocks, not in one array.
ECHO_BLOCK_VALUES = 16_000_000


def _parse_stamp(stamp: str) -> _dt.datetime:
    return _dt.datetime.strptime(stamp.replace("T", "_").replace(".", ":")[:19], "%Y-%m-%d_%H:%M:%S")


def diag_companion(path: Path) -> Path | None:
    """The ``diag`` stream file written at the same time as a history frame, when it is on disk.

    The converter's rule (rw-mpas ``diag_companion``): the last ``history`` token of the name becomes ``diag``,
    in the same folder (``history.2025-05-19_13.00.00.nc`` -> ``diag.2025-05-19_13.00.00.nc``).
    """

    name = Path(path).name
    at = name.rfind("history")
    if at < 0:
        return None
    companion = Path(path).with_name(name[:at] + "diag" + name[at + len("history"):])
    return companion if companion.is_file() else None


def frame_echo_dbz(path: Path) -> float | None:
    """The strongest reflectivity in one history frame (dBZ), read by the Rust reader; None when none is stored.

    THE BREAKAGE THIS PREVENTS (case study 2025-05-19, H2, 2026-10-24): the MPAS-physics route writes MPAS-A's
    ``output`` stream as its history, which carries no reflectivity; MPAS writes ``refl10cm_max`` to the
    ``diag`` stream of the same time.  Reading the history alone found no echo in any frame, so the viewer never
    offered the reflectivity map.  A field the history lacks is read from its diag companion.
    """

    peak = _echo_dbz_in(Path(path))
    if peak is None:
        companion = diag_companion(Path(path))
        if companion is not None:
            peak = _echo_dbz_in(companion)
    return peak


def _echo_dbz_in(path: Path) -> float | None:
    import numpy as np
    from woof.netcdf_bridge import open_dataset

    dataset = open_dataset(Path(path))
    for name in ECHO_FIELDS:
        variable = dataset.variables.get(name)
        if variable is None or variable.size == 0:
            continue
        if variable.ndim < 2 or variable.size <= ECHO_BLOCK_VALUES:
            blocks = [np.asarray(variable[...], dtype=float)]
        else:
            # (Time, nCells, nVertLevels): blocks of cells, every level, so the peak is the column maximum.
            rows, columns = variable.shape[-2], variable.shape[-1]
            outer = max(1, variable.size // (rows * columns))
            step = max(1, ECHO_BLOCK_VALUES // (columns * outer))
            blocks = (np.asarray(variable.read_window(i0=0, ni=columns, j0=j0, nj=min(step, rows - j0)), dtype=float)
                      for j0 in range(0, rows, step))
        peak = None
        for block in blocks:
            finite = block[np.isfinite(block)]
            if finite.size:
                peak = float(finite.max()) if peak is None else max(peak, float(finite.max()))
        return peak
    return None


def first_maps(histories: list[Path], start: str, drawn) -> dict:
    """The maps a viewer opens on: ``FIRST_MAPS`` that were drawn, then reflectivity from its first echo.

    Frames are read in valid-time order and the scan stops at the first frame with an echo of ``ECHO_DBZ`` or
    more, so a run with storms at the start reads one frame.  A frame that cannot be read ends the scan with a
    note; nothing here can fail the products.
    """

    from .render_door import lead_token

    drawn = set(drawn or ())
    record: dict = {"maps": [slug for slug in FIRST_MAPS if slug in drawn], "echo_map": ECHO_MAP,
                    "echo_dbz": ECHO_DBZ, "reflectivity_from": None, "reflectivity_frame": None,
                    "reflectivity_peak_dbz": None}
    if ECHO_MAP not in drawn:
        return record
    for path in histories:
        try:
            peak = frame_echo_dbz(path)
        except Exception as error:  # the scan only orders the opening maps; the maps themselves are drawn
            record["note"] = f"reflectivity scan stopped at {Path(path).name}: {type(error).__name__}: {error}"
            break
        if peak is None or peak < ECHO_DBZ:
            continue
        stamp = frame_stamp(path)
        if stamp is None:
            record["note"] = f"{Path(path).name} has echoes but no valid-time stamp in its name"
            break
        seconds = (_parse_stamp(stamp) - _parse_stamp(start)).total_seconds()
        record.update(reflectivity_from=lead_token(int(round(seconds)), Path(path).name),
                      reflectivity_frame=Path(path).name, reflectivity_peak_dbz=round(peak, 1))
        record["maps"].append(ECHO_MAP)
        break
    return record


#: The receipt the forecast door writes beside its frames.
FORECAST_RECEIPT = "forecast-receipt.json"


def forecast_receipt(forecast_dir: Path | None) -> dict:
    """The forecast door's own receipt for a run folder, or ``{}``.

    It names the grid the run was bound to, the init it started from and its
    start time, which is everything this door needs besides the frames -- so
    after a forecast the command is ``woof hex products RUN/fc`` and nothing
    the forecast already knew has to be typed again."""

    if forecast_dir is None:
        return {}
    try:
        doc = json.loads((Path(forecast_dir) / FORECAST_RECEIPT).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        doc = None
    if isinstance(doc, dict):
        return doc
    # An MPAS suite run writes no forecast-receipt.json; its request names the same three things: the grid
    # (else the init, which carries the whole mesh), the init its input stream read, and its start; and the
    # door's --init-source text, which the brand names (run_brand_metadata).
    request = native_request(forecast_dir)
    if not request:
        return {}
    init = next((s.get("input_file") for s in request.get("streams") or ()
                 if isinstance(s, dict) and s.get("name") == "input" and s.get("input_file")), None)
    init = request.get("init") or init
    grid = request.get("grid") or init
    # The run's own start: a segment resumed from a checkpoint (--restart-from) starts at the checkpoint, and its
    # request carries the run's start as initial_time (equal to start on a run that did not resume), as the forecast
    # door's own product pass and the store record read it.  THE BREAKAGE THIS PREVENTS (resume-check
    # the recorded run, 10 Dec 2026): resumed from f042, every frame before f042 was refused by the converter
    # ("simulation start follows the frame valid time") and every end-pass view failed.
    start = request.get("initial_time") or request.get("start")
    source = request.get("init_source")
    synthesized: dict = {}
    if grid:
        synthesized["mesh"] = {"grid": str(grid)}
    if init or source:
        synthesized["init"] = {**({"path": str(init)} if init else {}),
                               **({"source": str(source)} if isinstance(source, str) and source else {})}
    if start:
        synthesized["schedule"] = {"start_time": str(start)}
    return synthesized


def mesh_is_limited_area(mesh) -> bool:
    """A mesh with boundary rings (bdyMaskCell > 0) is a limited-area mesh.

    THE BREAKAGE THIS PREVENTS (hex fast start, 2026-10-23): the first map of a 937.5 m LAM, drawn
    from its f000 frame with --history while the forecast ran (no receipt yet), also rendered a 2,030 km
    context view of a 405 km domain: 152 s (a 10.9 GB conversion) beside the 19 s mesh view.
    """
    if mesh is None:
        return False
    try:
        from netCDF4 import Dataset

        from .netcdf_lock import NETCDF
        with NETCDF, Dataset(mesh) as grid:
            return "bdyMaskCell" in grid.variables and int(grid["bdyMaskCell"][:].max()) > 0
    except (OSError, ValueError, KeyError):
        return False


def receipt_text(receipt: dict, *keys: str) -> str | None:
    """A nested string of the receipt (``mesh`` -> ``grid``), or ``None``."""

    value = receipt
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value if isinstance(value, str) and value else None


def receipt_run_start(forecast_dir: Path | None) -> str | None:
    """The run start a forecast folder's own receipt names, as ``YYYY-MM-DD_HH:MM:SS``, or ``None``.

    Read from the forecast door's ``forecast-receipt.json`` (or an MPAS suite run's request), then the WOOF-ArWen route's
    ``cuda-v841-forecast-receipt.json``: its ``schedule.start_time``, else a top-level ``start_time`` or
    ``simulation_start`` (or the request's)."""

    if forecast_dir is None:
        return None

    def stamped(value) -> str | None:
        found = _STAMP.search(value.replace("T", "_")) if isinstance(value, str) else None
        if not found:
            return None
        y, mo, d, h, mi, s = found.groups()
        return f"{y}-{mo}-{d}_{h}:{mi}:{s}"

    value = stamped(receipt_text(forecast_receipt(forecast_dir), "schedule", "start_time"))
    if value:
        return value
    for name in (FORECAST_RECEIPT, "cuda-v841-forecast-receipt.json"):
        path = Path(forecast_dir) / name
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        value = stamped(receipt_text(doc, "schedule", "start_time"))
        if value:
            return value
        for key in ("start_time", "simulation_start"):
            value = stamped(doc.get(key) or (doc.get("request") or {}).get(key))
            if value:
                return value
    return None


def simulation_start(explicit: str | None, forecast_dir: Path | None,
                     histories: list[Path]) -> str:
    """Run start: as given, else the forecast receipt's, else the earliest
    frame (a forecast writes its initial state as its first frame)."""

    if explicit:
        return explicit
    if forecast_dir is not None:
        value = receipt_text(forecast_receipt(forecast_dir), "schedule", "start_time")
        if value and _STAMP.search(value.replace("T", "_")):
            return value
        value = receipt_run_start(forecast_dir)
        if value:
            return value
    stamp = frame_stamp(histories[0])
    if stamp is None:
        raise ProductDoorError(
            f"no run start: {histories[0].name} carries no valid-time stamp and "
            f"no --simulation-start was given, so lead hours cannot be numbered")
    return stamp


def case_token(explicit: str | None, mesh: Path, start: str,
               mesh_name: str | None = None) -> str:
    """``<mesh-name>-<YYYYMMDDHH>`` unless named: read from the data, never a
    hardcoded case.  The mesh name is the one the forecast ran under when its
    receipt gives one (``mesh_name``), else the grid file's own name, else
    the folder that holds it -- a grid stored as ``ordered.grid.nc`` has no
    name of its own, and every such run was filed as ``mesh-<date>``
    (measured 2026-10-12 on the 30 km global case)."""

    if explicit:
        token = explicit
    else:
        stem = Path(mesh).name
        for suffix in (".nc", ".grid", ".static", ".init", ".ordered"):
            stem = stem.replace(suffix, "")
        stem = stem.replace("ordered", "").strip("._-")
        stem = (mesh_name or "").strip() or stem or Path(mesh).parent.name or "mesh"
        day = re.sub(r"[^0-9]", "", start)[:10]
        token = f"{stem}-{day}"
    token = re.sub(r"[^A-Za-z0-9._-]+", "-", token).strip("-")
    if not token:
        raise ProductDoorError("--case reduces to an empty folder name")
    return token


def resolve_points_exe(explicit: str | None, convert_exe: Path) -> Path:
    """``rw_hex_points``: as named, else the build that sits beside the
    converter in use (the three are built together, and a sounding should
    come from the same build as the map under it), else the shared engine
    ladder every door of this distribution reads."""

    named = explicit or any(os.environ.get(name) for name in
                            (*engines.POINTS.env_names, engines.POINTS.gpuwm_env))
    if not named:
        beside = Path(convert_exe).with_name(engines.POINTS.name)
        if beside.is_file():
            return beside
    try:
        return engines.resolve(engines.POINTS, explicit)
    except engines.EngineRefusal as error:
        raise ProductDoorError(
            f"{error}\n  # or draw the maps without the point pictures:\n"
            f"  woof hex products ... --no-points") from None


def parse_point_text(text: str) -> list[tuple[str, float, float]]:
    out = []
    for item in [s.strip() for s in text.split(";") if s.strip()]:
        name, _, coords = item.partition("@")
        lat, _, lon = coords.partition(",")
        try:
            out.append((name.strip(), float(lat), float(lon)))
        except ValueError:
            raise ProductDoorError(f"--points item {item!r} is not NAME@LAT,LON") from None
    return out


#: A mesh whose 95th-percentile cell spacing is more than this many times its 5th is variable-resolution (a zoom
#: globe or any refined mesh); a quasi-uniform mesh is within about 1.5.
VARIABLE_RESOLUTION_SPACING_RATIO = 2.0


def mesh_cell_spacing_km(mesh) -> "list[float] | None":
    """Each cell's spacing (km) from its area as a regular hexagon, or None when the grid cannot be read."""

    if mesh is None:
        return None
    try:
        from netCDF4 import Dataset

        from .netcdf_lock import NETCDF
        with NETCDF, Dataset(mesh) as grid:
            area = grid["areaCell"][:]
            radius = grid_sphere_radius(grid) or 1.0   # a file that names no sphere: the unit sphere's areas
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None
    scale = grid_length_to_earth_m(radius) / 1000.0
    return [math.sqrt(2.0 * float(a) / math.sqrt(3.0)) * scale for a in area]


def mesh_is_uniform_globe(mesh) -> bool:
    """A global mesh whose 95th-percentile cell spacing is within VARIABLE_RESOLUTION_SPACING_RATIO of its 5th: it has
    no refined region, so no refined-core view, and it draws the default regions. False when the grid cannot be read
    (the converter's own refusal then decides, as before).

    THE BREAKAGE THIS PREVENTS (woof hex 0.6.0 candidate, 2026-11-11): the door knew a mesh was uniform only from
    the converter refusing --window mesh with "no refined region". The converter rebuilt from engine f717cd5e2c
    (pinned by 36530ae5, so that `render` draws a global start) draws a uniform globe's whole sphere for --window mesh
    instead, so a plain 120 km x1.40962 forecast rendered a second globe titled "Core zoom 121 km" and a
    "refined-context" view where 0.5.0 rendered North America and Europe."""

    if mesh is None or mesh_is_limited_area(mesh):
        return False
    spacing = mesh_cell_spacing_km(mesh)
    if not spacing:
        return False
    ordered = sorted(spacing)
    low, high = ordered[len(ordered) // 20], ordered[(19 * len(ordered)) // 20]
    return low > 0.0 and high / low < VARIABLE_RESOLUTION_SPACING_RATIO


def global_window(mesh, size: str) -> tuple[str, str | None]:
    """The global view's window and, when it is not the mesh's own, why.

    ``global`` (the whole sphere at the mesh's median spacing) is right for a quasi-uniform mesh: the globe is its
    only view and the median is its spacing. A variable-resolution mesh's median is set by its refined cells, so its
    whole sphere would be converted at the refined spacing to fill one picture. THE BREAKAGE THIS PREVENTS (an
    Arizona 96 -> 3 km zoom globe, 800 km core, 36 h, 8 x RTX PRO 6000, woof hex 0.4.10, 2026-10-30): the median
    is the refined cells' few km, so the converter laid the sphere down at its 9-million-point ceiling, a 4240 x 2121
    grid at 9.4 km (11 GB of converted frame, 117 s of conversion a frame), drawn into an 1800 x 1000 picture of mostly
    48-96 km cells, and the globe was still converting 38 min after the forecast ended. Such a mesh's globe is drawn on the lat-lon grid of its picture's pixels (0.2 degrees
    across 1800 pixels); its refined region's own detail is the refined-core and refined-context views. Never finer
    than the mesh: a mesh whose median is coarser than a pixel keeps ``global``."""

    try:
        width = int(str(size).lower().split("x", 1)[0])
    except ValueError:
        return "global", None
    if width < 2 or width % 2:
        return "global", None
    spacing = mesh_cell_spacing_km(mesh)
    if not spacing:
        return "global", None
    ordered = sorted(spacing)
    low, high = ordered[len(ordered) // 20], ordered[(19 * len(ordered)) // 20]
    if low <= 0.0 or high / low < VARIABLE_RESOLUTION_SPACING_RATIO:
        return "global", None
    pixel_degrees = 360.0 / width
    median_degrees = ordered[len(ordered) // 2] / (math.pi * 6370.0 / 180.0)
    if median_degrees >= pixel_degrees:
        return "global", None
    east = 180.0 - pixel_degrees
    window = f"latlon:-90,90,-180,{east:.6g},{pixel_degrees:.6g}"
    why = (f"variable-resolution mesh (cell spacing {low:.1f}-{high:.1f} km, median {ordered[len(ordered) // 2]:.1f} km):"
           f" the globe drawn at its {width}-pixel picture's {pixel_degrees:.3g} degrees")
    return window, why


#: The widest context box, in km (its height is 0.7 of its width). THE BREAKAGE THIS PREVENTS (both-routes matrix,
#: woof hex 0.4.14 candidate, 2026-11-06): a 240 -> 60 km zoom globe's refined window is 5,886 km across, so the
#: context box at 8 x its half-extent was 23,547 x 16,483 km; rw_mpas_convert refuses a region wider than half a
#: meridian (pi x 6,370 km = 20,012 km), the view failed and the whole mesh-plan --run door exited 1 after a finished
#: forecast, on both physics routes. The cap is not the converter's own 20,012 km: at that width the box's corners lie
#: 12,200 km from its centre, past the quarter turn (10,006 km) where a Lambert cone stretches without bound and the
#: converter selects no cells (rw-mpas MESH_FOCUS_MAX_ANGULAR_RADIUS_RAD), so the picture's corners are stretched or
#: blank. At 16,394 km the corners sit at the quarter turn: the widest box whose every pixel is real ground on a
#: usable cone, still about three core widths for the widest core it frames. Not the global view instead: that view
#: is already drawn, on lat-lon, with the core off centre; the context's job is the core in its surroundings,
#: centred, on the same conformal cone as the core view, and the WOOF tree files it as its own view.
CONTEXT_MAX_EXTENT_KM = math.pi * 6370.0 / math.sqrt(1.0 + 0.7 ** 2)
#: The context box is this many times the core window's half-extent (four core widths), and never under 1,500 km.
CONTEXT_EXTENT_PER_HALF = 8.0
CONTEXT_MIN_EXTENT_KM = 1500.0


def context_extent_km(half_km: float) -> tuple[float, str | None]:
    """The context box's width around a core window of half-extent ``half_km``, and why when it was capped."""

    wanted = max(CONTEXT_MIN_EXTENT_KM, CONTEXT_EXTENT_PER_HALF * half_km)
    if wanted <= CONTEXT_MAX_EXTENT_KM:
        return wanted, None
    return CONTEXT_MAX_EXTENT_KM, (f"{wanted:.0f} km ({CONTEXT_EXTENT_PER_HALF:g} x the core's {half_km:.0f} km "
                                   f"half-extent) capped at {CONTEXT_MAX_EXTENT_KM:.0f} km, the widest box whose "
                                   f"corners stay within a quarter turn of the core")


#: Below this |latitude| the converter frames a region on lat-lon, not Lambert (rw-mpas
#: MESH_FOCUS_MIN_LAMBERT_LATITUDE_DEG); the context view there keeps the converter's own region window.
REGION_MIN_LAMBERT_LATITUDE = 10.0


def context_window(lat: float, lon: float, extent_km: float, size: str, core_dx_m: float | None) -> tuple[str, str | None]:
    """The refined-context view's window and, when it is not the converter's own region window, why.

    ``region:`` takes its dx from the median of the mesh cells inside it, which around a refined core is the core's
    own spacing, so the converter lays the whole context box down at the core's spacing (or at its 2000-points-a-side
    ceiling). THE BREAKAGE THIS PREVENTS (an Arizona 96 -> 3 km zoom globe, 800 km core, 36 h, 8 x RTX PRO 6000,
    woof hex 0.4.10, 2026-10-30): the 6,850 x 4,795 km context box was a 2000 x 1401 grid at 3.4 km (3.3 GB of
    converted frame, 40 s of conversion a frame) drawn into a 1400 x 1000 picture, 4.9 km a pixel, of a box that is
    the 6-48 km rings outside its middle. The same box is converted on the Lambert grid the converter would lay down
    with the picture's pixel as its dx (same centre, true latitudes and stand_lon), which is all one picture shows;
    the core's own detail is the refined-core view. Never finer than the core's window, and the converter's own
    window near the equator, where it frames regions on lat-lon."""

    region = f"region:{lat:.3f},{lon:.3f},{extent_km:.0f},{0.7 * extent_km:.0f}"
    try:
        width = int(str(size).lower().split("x", 1)[0])
    except ValueError:
        return region, None
    clat, clon = round(lat, 3), round(lon, 3)
    if width < 2 or abs(clat) < REGION_MIN_LAMBERT_LATITUDE:
        return region, None
    width_m, height_m = round(extent_km) * 1000.0, round(0.7 * extent_km) * 1000.0
    dx = width_m / (width - 1)
    if core_dx_m is not None and dx <= core_dx_m:
        return region, None
    nx = math.ceil(width_m / dx - 1e-9) + 1
    ny = math.ceil(height_m / dx - 1e-9) + 1
    hemi = 1.0 if clat >= 0.0 else -1.0
    half = min(5.0, 0.5 * abs(clat))
    truelat1, truelat2 = hemi * (abs(clat) - half), hemi * min(abs(clat) + half, 89.0)
    window = f"lambert:{clat!r},{clon!r},{dx!r},{nx},{ny},{truelat1!r},{truelat2!r},{clon!r}"
    why = (f"the {extent_km:.0f} x {0.7 * extent_km:.0f} km context box on {nx} x {ny} points at {dx / 1000.0:.2f} km, "
           f"the pixel of its {size} picture")
    return window, why


def live_view_manifest(out_case: Path, view: str) -> dict | None:
    """The newest render receipt a view of this tree holds whose converter window is known, or None."""

    newest = None
    for path in Path(out_case, view).glob("render-manifest*.json"):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            stamp = path.stat().st_mtime
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict) and ((doc.get("convert") or {}).get("window_spec")):
            if newest is None or stamp > newest[0]:
                newest = (stamp, doc)
    return newest[1] if newest else None


def window_centre(manifest: dict) -> tuple[float, float, float] | None:
    """(lat, lon, half-extent km) of a derived window, from the converter's
    own window spec as the render manifest recorded it (Lambert:
    centre/dx/nx/ny; the near-equatorial lat-lon fallback: its bounds)."""

    spec = (manifest.get("convert") or {}).get("window_spec")
    if isinstance(spec, str):
        try:
            spec = json.loads(spec)
        except ValueError:
            return None
    if not isinstance(spec, dict):
        return None
    try:
        if spec.get("kind") == "lambert":
            half = 0.5 * float(spec["dx_metres"]) * min(int(spec["nx"]), int(spec["ny"])) / 1000.0
            return float(spec["centre_lat"]), float(spec["centre_lon"]), half
        if spec.get("kind") == "latlon":
            south, north = float(spec["south"]), float(spec["north"])
            west, east = float(spec["west"]), float(spec["east"])
            lat = 0.5 * (south + north)
            half = 0.5 * min(north - south, (east - west) * math.cos(math.radians(lat))) * 111.195
            return lat, 0.5 * (west + east), half
    except (KeyError, TypeError, ValueError):
        return None
    return None


#: Default soundings a fine region takes from REGION_CITIES inside its own box, nearest its centre first.
FINE_REGION_POINT_COUNT = 3
#: The context view of separate fine regions: the box over all of them (twice the half-extent) and 30 per cent.
FINE_CONTEXT_PER_HALF = 2.6


def fine_union_centre(regions: list[dict]) -> tuple[float, float, float]:
    """(lat, lon, half-extent km) of the box over every fine region: what the context view frames."""
    xyz = [(math.cos(math.radians(r["lat"])) * math.cos(math.radians(r["lon"])),
            math.cos(math.radians(r["lat"])) * math.sin(math.radians(r["lon"])),
            math.sin(math.radians(r["lat"]))) for r in regions]
    mean = [sum(axis) / len(xyz) for axis in zip(*xyz)]
    norm = math.sqrt(sum(v * v for v in mean)) or 1.0
    lat = math.degrees(math.asin(max(-1.0, min(1.0, mean[2] / norm))))
    lon = math.degrees(math.atan2(mean[1], mean[0]))
    half = max(great_circle_km(lat, lon, r["lat"], r["lon"]) + 0.5 * max(r["width_km"], r["height_km"])
               for r in regions)
    return lat, lon, half


def fine_region_points(regions: list[dict]) -> list[tuple[str, float, float]]:
    """Each fine region's default soundings: the finest cell nearest its centre ("Core zoom centre", "Core zoom 2
    centre", ...), then the cities of REGION_CITIES inside its box, nearest its centre first."""
    points: list[tuple[str, float, float]] = []
    for number, region in enumerate(regions, start=1):
        reach = 0.5 * min(region["width_km"], region["height_km"])
        inside = sorted((p for p in REGION_CITIES
                         if great_circle_km(region["lat"], region["lon"], p[1], p[2]) <= reach),
                        key=lambda p: great_circle_km(region["lat"], region["lon"], p[1], p[2]))
        # The spec's own name for the region when it gives one (render-anywhere item 41), else the view's.
        name = region.get("name") or view_title(
            "refined-core" if number == 1 else f"refined-core-{number}").replace(
            render_door.GRID_LABEL_SPACING_TOKEN, "").strip()
        cell = region["centre_cell"]
        points += [p for p in point_products.centre_first(inside[:FINE_REGION_POINT_COUNT], f"{name} centre",
                                                          cell["lat"], cell["lon"]) if p not in points]
    return points


#: Memory one frame in flight is budgeted, as a multiple of its history
#: file.  MEASURED (2026-10-12, eight frames in flight): 78.2 GB resident
#: for 30 km global frames whose history files are 1.24 GB (7.9 files per
#: frame, G1) and 31.2 GB for 48-3 km patch frames of 0.57 GB (6.8);
#: the renderer's import of the converted frame is the peak.
FRAME_MEMORY_FACTOR = 8.0
#: The share of the host's available memory frames in flight may plan on.
FRAME_MEMORY_SHARE = 0.5
#: Host memory one renderer pass (rw_wrfbatch) is planned at, at the least.  MEASURED (hex 0.7.6 walk, test host,
#: 31 GB host, 120 km global with the ocean, 8 Dec 2026): the renderers the kernel killed held 9.6 and 11.7 GB
#: anonymous memory; one view at a time rendered all 3,401 maps at a 16,671 MiB peak for the whole stage.
RENDERER_MEMORY_BYTES = 12 * 1024 ** 3
#: The converter's own ceiling (``rw_mpas_convert --jobs`` takes 1-64). Memory and cores bound it before that.
#: THE BREAKAGE THIS PREVENTS (an Arizona zoom globe, 8 x RTX PRO 6000, 192 vCPU, 2 TB, woof hex 0.4.10,
#: 2026-10-30): a fixed ceiling of 8 held each view to 8 frames at a time on a host whose memory and cores carry
#: 28, so the whole-run maps' 37 conversions a view ran in five rounds after the forecast while most cores waited.
MAX_FRAME_JOBS = 64


def available_memory_bytes() -> int | None:
    """``MemAvailable`` from ``/proc/meminfo``; ``None`` where there is no
    such file (the door then runs one frame at a time)."""

    if sys.platform == "win32":
        from .windows_host import host_memory
        return host_memory()[1]
    try:
        with open("/proc/meminfo", encoding="ascii", errors="replace") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def auto_frame_jobs(histories: list[Path], view_jobs: int, *,
                    available: int | None = None, cpus: int | None = None) -> int:
    """Frames each view converts and imports at a time, from the host.

    Bounded by memory (half of what is available, shared by the views that
    draw side by side, at :data:`FRAME_MEMORY_FACTOR` history files per
    frame in flight), by cores (two per frame per view), by the number of
    frames and by :data:`MAX_FRAME_JOBS`.  One when the host's memory cannot
    be read: a guess that is too high is an out-of-memory kill at the end of
    a forecast."""

    if available is None:
        available = available_memory_bytes()
    if available is None or not histories:
        return 1
    cpus = cpus or os.cpu_count() or 1
    view_jobs = max(1, view_jobs)
    per_frame = FRAME_MEMORY_FACTOR * max(Path(h).stat().st_size for h in histories)
    by_memory = int(FRAME_MEMORY_SHARE * available // max(1.0, per_frame * view_jobs))
    by_cores = cpus // (2 * view_jobs)
    return max(1, min(by_memory, by_cores, len(histories), MAX_FRAME_JOBS))


def auto_renderer_jobs(histories: list[Path], view_jobs: int, *, available: int | None = None) -> int:
    """Renderer passes (rw_wrfbatch) the views may run at once.

    Each renderer sizes its own import lanes from three quarters of the host's available memory (no flag sets a
    smaller budget), so renderers side by side each plan on most of the host.  They are bounded here by half of what
    is available (the share :func:`auto_frame_jobs` plans the conversions on) at :data:`RENDERER_MEMORY_BYTES` or
    :data:`FRAME_MEMORY_FACTOR` history files each, whichever is more, and by the views drawn side by side.  One when
    the host's memory cannot be read.  The conversions are not held by this: they run side by side as before."""

    if available is None:
        available = available_memory_bytes()
    view_jobs = max(1, view_jobs)
    if available is None or not histories:
        return 1
    per_renderer = max(float(RENDERER_MEMORY_BYTES),
                       FRAME_MEMORY_FACTOR * max(Path(h).stat().st_size for h in histories))
    return max(1, min(view_jobs, int(FRAME_MEMORY_SHARE * available // per_renderer)))


def budget_plan(histories: list[Path], ceiling: int, gate_dir, *, meminfo=None,
                cpus: int | None = None) -> tuple[int, int, int, str] | None:
    """The products pass's views side by side, frames each view converts at a time and renderer passes at once, from
    the host-memory budget (first_look.ImportGate): the room under its target line beside what the host holds now, at
    the largest step any view of this run has been measured to take (its live draws' converters, imports and renders,
    GATE_DEFAULT_PEAK before any), with ``ceiling`` (--jobs) the most views. (views, frames, renderers, words); None
    where the host's memory cannot be read. Every step still waits at the budget for its own measured need, so a plan
    wider than the host's memory is held there, never run into it.

    THE BREAKAGE THIS PREVENTS (a zoom globe run, 18 Dec 2026, see first_look.BUDGET_TARGET): the door's --jobs 8
    made 8 views side by side, three series catalogs over all 73 frames at once, and the host ran out of memory."""
    from . import first_look

    total, available = (meminfo or first_look._meminfo)()
    if total is None or available is None:
        return None
    gate = first_look.ImportGate(gate_dir)
    room = available - (1.0 - first_look.BUDGET_TARGET) * total
    one = first_look.BUDGET_HARD * total - (total - available)
    step = gate.largest(below=one)
    gib = lambda value: f"{value / 2 ** 30:.1f} GiB"  # noqa: E731
    if step is None:
        # Nothing measured in this run yet (a pass with no live draws before it): the views --jobs names, each step
        # held at the budget at GATE_DEFAULT_PEAK until one of its kind is measured.
        views = max(1, int(ceiling))
        return (views, auto_frame_jobs(histories, views, cpus=cpus), auto_renderer_jobs(histories, views),
                f"host budget: no step measured in this run yet, so --jobs {ceiling} views, each step held at the "
                f"budget ({gib(max(0.0, room))} under the {first_look.BUDGET_TARGET:.0%} line of {gib(total)})")
    views = max(1, min(max(1, int(ceiling)), int(max(0.0, room) // step)))
    cpus = cpus or os.cpu_count() or 1
    per_frame = FRAME_MEMORY_FACTOR * max((Path(h).stat().st_size for h in histories), default=0)
    frames = max(1, min(int(max(0.0, room) // max(1.0, per_frame * views)), cpus // (2 * views),
                        len(histories) or 1, MAX_FRAME_JOBS))
    renderers = max(1, min(views, int(max(0.0, room) // max(step, RENDERER_MEMORY_BYTES))))
    words = (f"host budget: {gib(max(0.0, room))} under the {first_look.BUDGET_TARGET:.0%} line of {gib(total)}, "
             f"{gib(step)} the largest step measured a view; --jobs {ceiling} the ceiling")
    return views, frames, renderers, words


@contextlib.contextmanager
def host_budget_env(args):
    """The products pass's steps go through the host budget (first_look.ImportGate, the run's gate folder beside its
    --out, the one its live draws used): WOOF_HEX_IMPORT_GATE set for the pass where nothing set it, on a host with
    flock, unless WOOF_HEX_HOST_BUDGET=0, in a live draw (the first look names the gate to its draws itself, and
    WOOF_HEX_LIVE_IMPORT_GATE=0 keeps them out of it) or for an ensemble's aggregate maps."""
    from . import first_look

    forecast = getattr(args, "forecast", None) or getattr(args, "forecast_dir", None)
    out = Path(args.out) if getattr(args, "out", None) else (Path(forecast) / "products" if forecast else None)
    name = first_look.LIVE_IMPORT_GATE_ENV
    if (out is None or os.environ.get(name) or not first_look.BUDGET_ON or getattr(args, "ensemble", None)
            or os.environ.get("WOOF_HEX_LIVE_DRAW") == "1" or os.name != "posix"):
        yield None
        return
    os.environ[name] = str(out.parent / f"{out.name}.import-gate")
    try:
        yield os.environ[name]
    finally:
        os.environ.pop(name, None)


#: The first look's receipt (woof/hex/first_look.py), read by ``--live-frames``.
LIVE_FRAMES_SCHEMA = "gpuwm-hex.live-frames/v1"


def live_drawn(receipt: Path | str | None, out_case: Path, histories: list[Path], start: str) -> dict | None:
    """The frames the first look already rendered into THIS tree, or None (the full pass draws everything).

    THE BREAKAGE THIS PREVENTS (hex global 60 km 24 h, 2026-10-24): every hour was drawn while the forecast
    ran, then the full pass rendered all 25 frames again after it (81 s), so the run was done no sooner. A frame counts as
    drawn only when the receipt names this tree and case, the frame's size and mtime still match what was drawn (a
    forecast rerun in the same folder rewrites them), and pictures for its lead are on disk in the tree."""

    if not receipt:
        return None
    try:
        doc = json.loads(Path(receipt).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("schema") != LIVE_FRAMES_SCHEMA or not doc.get("out") or not doc.get("case"):
        return None
    try:
        if (Path(doc["out"]) / str(doc["case"])).resolve() != Path(out_case).resolve() or not Path(out_case).is_dir():
            return None
    except OSError:
        return None
    stat = doc.get("stat") or {}
    named = set(doc.get("drawn") or ())
    leads = {png.stem.rsplit("_", 1)[-1] for png in Path(out_case).rglob("*.png")
             if png.relative_to(out_case).parts[0] != "points"}
    origin = _parse_stamp(start)
    frames = []
    for path in histories:
        if path.name not in named:
            continue
        stamp = frame_stamp(path)
        try:
            st = path.stat()
        except OSError:
            continue
        if stamp is None or list(stat.get(path.name) or ()) != [st.st_size, st.st_mtime_ns]:
            continue
        seconds = int(round((_parse_stamp(stamp) - origin).total_seconds()))
        if render_door.lead_token(seconds, path.name) in leads:
            frames.append(path)
    if not frames:
        return None
    deferred = {}
    for view_name, entry in (doc.get("deferred") or {}).items() if isinstance(doc.get("deferred"), dict) else ():
        names = (entry or {}).get("frames") if isinstance(entry, dict) else entry
        if names:
            deferred[str(view_name)] = {str(n) for n in names}
    return {"receipt": str(receipt), "frames": frames, "products": {str(p) for p in doc.get("products") or ()},
            "windowed_live": doc.get("windowed_live") is True,
            # Views whose windowed maps the core lane has drawn hour by hour (first_look): the pass keeps them.
            "windowed_live_views": [str(v) for v in doc.get("windowed_live_views") or ()],
            # Each view's frames a live draw deferred to this pass beside the running forecast (BUDGET_DEFERRED_RC):
            # the pass draws them for that view.
            "deferred": deferred}


def _merge_views(parts: list[tuple[int, dict | None, str | None]]) -> tuple[int, dict | None, str | None]:
    """One view drawn in parts (the whole-run maps over every frame, the rest over the frames not drawn live), told
    as one: the first non-zero exit and refusal, the first manifest with the parts' counts summed and their drawn and
    unavailable products joined."""

    rc = next((r for r, _, _ in parts if r), 0)
    refusal = next((x for _, _, x in parts if x is not None), None)
    manifests = [m for _, m, _ in parts if m is not None]
    if not manifests:
        return rc, None, refusal
    merged = dict(manifests[0])
    counts: dict = {}
    drawn: list[str] = []
    unavailable: dict = {}
    for m in manifests:
        for key, value in (m.get("counts") or {}).items():
            counts[key] = counts.get(key, 0) + value if isinstance(value, (int, float)) else value
        listed = m.get("products_drawn") or ()
        for slug in (listed.split(",") if isinstance(listed, str) else listed):
            if slug and slug.strip() and slug.strip() not in drawn:
                drawn.append(slug.strip())
        unavailable.update(m.get("products_unavailable") or {})
    # A map one part had nothing to show on, and another part drew.
    unavailable = {slug: why for slug, why in unavailable.items()
                   if slug not in drawn or not str(why).startswith(render_door.NOTHING_TO_SHOW)}
    merged.update(counts=counts, products_drawn=",".join(drawn), products_unavailable=unavailable)
    # Each part wrote the store for its own frames: the hours any part could not write are the view's.
    lost = [row for m in manifests for row in ((m.get("columns") or {}).get("failed") or ())]
    if lost:
        merged["columns"] = {**(merged.get("columns") or {}), "failed": lost}
    return rc, merged, refusal


def _render_view(*, histories, mesh, init, start, out_case, scratch_root, view,
                 window, products, size, model_label, remap, exes, basemap_dir,
                 keep_scratch, frame_jobs=1, source_label=None, part="",
                 tiles="none", grid_label=None, frame_cache=None, draw_latest=False,
                 preserve_leads=None, incremental_import=False, history_sources=None, history_joins=None,
                 output_leads=None, overlays=None, columns=True, wind_arrows=None,
                 quiver_reference=None, when_shown=()) -> tuple[int, dict | None, str | None]:
    """One view through the render door in standard-set mode (``overlays``: a renderer --overlays file)."""

    args = argparse.Namespace(
        history=[str(p) for p in histories], mesh=str(mesh),
        init=str(init) if init else None, compose=None, compose_base_only=False,
        out=str(out_case), products=",".join(products), frames="all",
        window=window, view=view, model_label=model_label, source_label=source_label,
        grid_label=grid_label, field_set="full",
        label=None, simulation_start=start, size=size, heavy=False,
        nc_format="netcdf4", scratch=str(Path(scratch_root) / f"render-{view}{part}"),
        keep_scratch=keep_scratch, basemap_dir=basemap_dir,
        convert_exe=exes[0], renderer_exe=exes[1], remap=remap,
        standard_set=True, series=True, frame_jobs=frame_jobs, tiles=tiles, frame_cache=frame_cache,
        draw_latest=draw_latest, preserve_leads=preserve_leads, incremental_import=incremental_import,
        history_sources=history_sources, history_joins=history_joins, output_leads=output_leads,
        minimum_window_hours={**{p: spec[1] for p, spec in WINDOWED_REQUIREMENTS.items()},
                              **{p: 1 for p in SNOWFALL_TOTALS}},
        overlays=str(overlays) if overlays else None, columns=columns, wind_arrows=wind_arrows,
        quiver_reference=quiver_reference, when_shown=when_shown)
    print(f"PRODUCTS view={view} window={window}", flush=True)
    try:
        rc = render_door.run_render(args)
    except render_door.HostBudgetDeferral as error:
        return BUDGET_DEFERRED_RC, None, str(error)
    except render_door.HostBudgetRefusal as error:
        return BUDGET_REFUSED_RC, None, str(error)
    except render_door.ConverterRefusal as error:
        # The converter refused this view's window by name: the view cannot be drawn, the others still can.
        return VIEW_REFUSED_RC, None, str(error)
    except MpasPortError as error:
        return 2, None, str(error)
    except (OSError, ValueError) as error:
        # Views draw side by side: one view's file error is that view's
        # failure, named, and the others still deliver.
        return 2, None, f"{type(error).__name__}: {error}"
    manifests = sorted((Path(out_case) / view).glob("render-manifest*.json"),
                       key=lambda p: p.stat().st_mtime)
    manifest = None
    if manifests:
        try:
            manifest = json.loads(manifests[-1].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = None
    return rc, manifest, None


_LEAD_IN_NAME = re.compile(r"_(f\d{3}(?:h\d{2}m)?)\.png$")


_INDEX_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#f4f5f7;--panel:#ffffff;--ink:#1c2026;--dim:#5d6772;--line:#d5d9df;--pick:#1f5fbf;--pickink:#ffffff}
@media (prefers-color-scheme: dark){:root{--bg:#14171a;--panel:#1d2126;--ink:#e8eaed;--dim:#9aa3ab;--line:#353b42;--pick:#5b9bf0;--pickink:#0d1014}}
*{box-sizing:border-box}
body{margin:0;font:15px/1.4 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:12px 16px;border-bottom:1px solid var(--line)}
h1{font-size:18px;margin:0 0 2px}
header p{margin:0;color:var(--dim);font-size:13px}
main{display:flex;flex-wrap:wrap;gap:12px;padding:12px 16px}
nav{flex:0 0 250px;max-width:100%}
nav select{width:100%;padding:6px;font:inherit;margin-bottom:8px;background:var(--panel);color:var(--ink);border:1px solid var(--line)}
#products{max-height:70vh;overflow:auto;border:1px solid var(--line);background:var(--panel)}
#products button{display:block;width:100%;text-align:left;padding:6px 8px;font:inherit;font-size:13px;border:0;border-bottom:1px solid var(--line);background:none;color:var(--ink);cursor:pointer;overflow-wrap:anywhere}
#products button[aria-pressed=true]{background:var(--pick);color:var(--pickink)}
#products .group{padding:8px 8px 3px;font-size:12px;font-weight:600;color:var(--dim);border-bottom:1px solid var(--line)}
#stage{flex:1 1 520px;min-width:0}
#bar{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-bottom:8px}
#bar button{padding:5px 12px;font:inherit;border:1px solid var(--line);background:var(--panel);color:var(--ink);cursor:pointer}
#slider{flex:1 1 160px;min-width:120px}
#lead{font-variant-numeric:tabular-nums;min-width:8ch}
#frame{display:block;max-width:100%;height:auto;background:#fff;border:1px solid var(--line)}
#open{font-size:13px;color:var(--dim)}
</style></head><body>
<header><h1>__TITLE__</h1><p>woof hex maps of __CASE__, __TOTAL__ pictures. Choose a view and a map; the slider and the arrow keys step through its frames.</p></header>
<main>
<nav><label for="view">View</label><select id="view"></select><div id="products"></div></nav>
<section id="stage">
<div id="bar"><button id="prev" type="button">Previous</button><button id="play" type="button">Play</button><button id="next" type="button">Next</button>
<input id="slider" type="range" min="0" max="0" value="0" aria-label="Frame"><span id="lead"></span><a id="open" href="#">open picture</a></div>
<img id="frame" alt="">
</section>
</main>
<script>
const FIRST = __FIRST__;
const DATA = __DATA__;
const TITLES = __TITLES__;
const GROUPS = __GROUPS__;
const VIEWS = __VIEWS__;
const named = n => (TITLES[n] || [n, ''])[0];
const el = id => document.getElementById(id);
let view = Object.keys(DATA)[0], product = null, index = 0, timer = null;
function frames(){ return (DATA[view] || {})[product] || []; }
function show(){
  const f = frames(); if (!f.length) return;
  index = Math.max(0, Math.min(index, f.length - 1));
  el('frame').src = f[index][1]; el('frame').alt = named(product) + ' ' + f[index][0];
  el('open').href = f[index][1]; el('lead').textContent = f[index][0] + '  ' + (index + 1) + '/' + f.length;
  el('slider').max = f.length - 1; el('slider').value = index;
}
function pick(name){
  const before = frames()[index];
  const keepLead = before ? before[0] : null;
  product = name;
  const at = frames().findIndex(x => x[0] === keepLead);
  index = at >= 0 ? at : 0;
  // Reflectivity opens on its first frame with echoes: an earlier one (a cold start's f000) is an empty map.
  if (name === FIRST.echo_map && FIRST.reflectivity_from) {
    const echo = frames().findIndex(x => x[0] === FIRST.reflectivity_from);
    if (echo > index) index = echo;
  }
  for (const b of el('products').querySelectorAll('button')) b.setAttribute('aria-pressed', b.dataset.name === name);
  show();
}
function list(){
  const box = el('products'); box.textContent = '';
  const names = Object.keys(DATA[view]);
  const groupOf = n => (TITLES[n] || [n, GROUPS[GROUPS.length - 1]])[1];
  // The group of the map the page opens on comes first: groups in the order their first map is listed.
  const order = GROUPS.map(g => [names.findIndex(n => groupOf(n) === g), g]).filter(x => x[0] >= 0)
    .sort((a, b) => a[0] - b[0]).map(x => x[1]);
  for (const g of order) {
    const here = names.filter(n => groupOf(n) === g);
    const h = document.createElement('div'); h.className = 'group'; h.textContent = g; box.appendChild(h);
    for (const name of here) {
      const b = document.createElement('button'); b.type = 'button'; b.dataset.name = name; b.title = name;
      b.textContent = named(name) + ' (' + DATA[view][name].length + ')'; b.onclick = () => pick(name); box.appendChild(b);
    }
  }
  pick(Object.keys(DATA[view]).includes(product) ? product : Object.keys(DATA[view])[0]);
}
function step(d){ const n = frames().length; if (n) { index = (index + d + n) % n; show(); } }
function stop(){ if (timer) { clearInterval(timer); timer = null; el('play').textContent = 'Play'; } }
el('prev').onclick = () => { stop(); step(-1); };
el('next').onclick = () => { stop(); step(1); };
el('play').onclick = () => { if (timer) stop(); else { timer = setInterval(() => step(1), 600); el('play').textContent = 'Pause'; } };
el('slider').oninput = e => { stop(); index = +e.target.value; show(); };
document.addEventListener('keydown', e => { if (e.target.tagName === 'SELECT') return;
  if (e.key === 'ArrowLeft') { stop(); step(-1); } if (e.key === 'ArrowRight') { stop(); step(1); } });
const sel = el('view');
for (const name of Object.keys(DATA)) { const o = document.createElement('option'); o.value = name; o.textContent = VIEWS[name] || name; sel.appendChild(o); }
sel.onchange = () => { stop(); view = sel.value; list(); };
list();
</script></body></html>
"""


def index_tree(out_case: Path) -> dict[str, dict[str, list[list[str]]]]:
    """``{view: {product: [[caption, relative path], ...]}}`` for every
    picture under a case folder, frames in valid-day then lead order."""

    tree: dict[str, dict[str, list[list[str]]]] = {}
    out_case = Path(out_case)
    for view_dir in sorted(p for p in out_case.iterdir() if p.is_dir()):
        products: dict[str, list[list[str]]] = {}
        for product_dir in sorted(p for p in view_dir.iterdir() if p.is_dir()):
            # A tiled view (render --tiles) files each product's pictures under its tile:
            # <product>/full/<day>/ and <product>/<cut>/<day>/.  Each tile is its own entry
            # (the whole window keeps the product's own name), so the frames of one tile are
            # never interleaved with another's.
            groups = [(product_dir.name, product_dir)]
            tiled = [child for child in product_dir.iterdir()
                     if child.is_dir() and child.name in render_door.TILE_NAMES]
            if tiled:
                groups = [(product_dir.name if child.name == render_door.TILE_FULL
                           else f"{product_dir.name}/{child.name}", child)
                          for child in sorted(tiled, key=lambda c: render_door.TILE_NAMES.index(c.name))]
            for key, folder in groups:
                pictures = sorted(folder.rglob("*.png"),
                                  key=lambda p: (p.parent.name, p.name))
                rows = []
                for png in pictures:
                    lead = _LEAD_IN_NAME.search(png.name)
                    rows.append([lead.group(1) if lead else png.parent.name,
                                 png.relative_to(out_case).as_posix()])
                if rows:
                    products[key] = rows
        if products:
            tree[view_dir.name] = products
    return tree


COLUMNS_INDEX_SCHEMA = "gpuwm-hex.columns-index/v1"
COLUMNS_INDEX_NAME = "columns-index.json"


def _window_spec(record: dict, out_case: Path) -> dict | None:
    """A view's converter window, as the render manifest recorded it (the view's own record, else the
    render-manifest.json beside its maps, which a view drawn live has)."""
    spec = record.get("window_spec")
    if spec is None:
        try:
            doc = json.loads((Path(out_case) / record["view"] / "render-manifest.json").read_text(encoding="utf-8"))
            spec = (doc.get("convert") or {}).get("window_spec")
        except (OSError, ValueError, AttributeError):
            spec = None
    if isinstance(spec, str):
        try:
            spec = json.loads(spec)
        except ValueError:
            return None
    return spec if isinstance(spec, dict) else None


def write_columns_index(out_case: Path, views: list[dict]) -> Path | None:
    """``<case>/columns-index.json``: every view's any-point column store (column_store.py), finest grid first.

    Each view writes its own store beside its maps (``<case>/<view>/columns/<dNN>/<stamp>.wcol``, every output hour),
    and every store's own frame file names its grid ``d01``, so a reader cannot tell from the store's path which grid
    it holds. Here each is listed with its view, its spacing (km) and its window, and ranked finest first, so a
    sounding at a point is read from the finest grid that holds it and the whole globe outside a refined core. THE
    BREAKAGE THIS SERVES (WOOF production, 2026-10-28): a reader that filed every store by the frame's ``d01`` took a
    96 -> 3 km zoom globe's ~25 km globe for its 3 km core. Nothing is written when no view has a store."""

    rows = []
    for record in views:
        name = record.get("view")
        folder = Path(out_case) / str(name) / "columns"
        if not name or name == "points" or not folder.is_dir():
            continue
        files = sorted(f for f in folder.glob("d[0-9][0-9]/*.wcol") if f.stat().st_size > 0)
        if not files:
            continue
        # The view is finished: fold its hourly files into each grid's point-forecast series (column_store.py).
        from .column_store import write_series
        series = write_series(folder)
        series_files = sorted(folder.glob("d[0-9][0-9]/series.wser"))
        spec = _window_spec(record, out_case) or {}
        spacing = None
        try:
            if spec.get("dx_metres"):
                spacing = round(float(spec["dx_metres"]) / 1000.0, 3)
            elif spec.get("spacing_degrees"):
                spacing = round(float(spec["spacing_degrees"]) * 111.195, 3)
        except (TypeError, ValueError):
            spacing = None
        bounds = None
        if spec.get("kind") == "latlon":
            try:
                bounds = [float(spec["west"]), float(spec["south"]), float(spec["east"]), float(spec["north"])]
            except (KeyError, TypeError, ValueError):
                bounds = None
        centre = window_centre({"convert": {"window_spec": spec}}) if spec else None
        rows.append({
            "view": name,
            "window": record.get("window"),
            "folder": "/".join((name, "columns", files[0].parent.name)),
            "spacing_km": spacing,
            "bounds": bounds,
            "centre": ({"lat": round(centre[0], 4), "lon": round(centre[1], 4), "half_extent_km": round(centre[2], 1)}
                       if centre else None),
            "valid_times": [f"{f.stem[0:4]}-{f.stem[4:6]}-{f.stem[6:8]}T{f.stem[9:11]}:{f.stem[11:13]}:{f.stem[13:15]}Z"
                            for f in files],
            "bytes": sum(f.stat().st_size for f in files),
            "series": ["/".join((name, "columns", s.parent.name, s.name)) for s in series_files],
            "series_receipt": {k: series.get(k) for k in ("files", "bytes", "seconds", "skipped", "error")
                               if series.get(k) is not None},
        })
    if not rows:
        return None
    rows.sort(key=lambda r: (r["spacing_km"] is None, r["spacing_km"] or 0.0, r["view"]))
    for rank, row in enumerate(rows):
        row["rank"] = rank
    path = Path(out_case) / COLUMNS_INDEX_NAME
    render_door.atomic_write_text(path, json.dumps({"schema": COLUMNS_INDEX_SCHEMA, "order": "finest first",
                                                    "views": rows}, indent=2, sort_keys=True) + "\n")
    return path


def start_words(start: str) -> str:
    """``2026-12-16_12:00:00`` -> ``2026-12-16 12:00 UTC``; a start that does not parse is kept as it is."""
    match = re.match(r"(\d{4}-\d{2}-\d{2})[_T ](\d{2}):(\d{2})", str(start or ""))
    return f"{match.group(1)} {match.group(2)}:{match.group(3)} UTC" if match else str(start or "")


def spacing_words(fine: float, coarse: float) -> str:
    """``3-96 km`` finest first, ``121 km`` for a mesh whose cells are one size."""
    def km(value: float) -> str:
        return f"{value:.1f}".rstrip("0").rstrip(".") if value < 10.0 else f"{value:.0f}"
    if coarse < fine * VARIABLE_RESOLUTION_SPACING_RATIO:
        return f"{km(0.5 * (fine + coarse))} km"
    return f"{km(fine)}-{km(coarse)} km"


def index_title(mesh, views: list[dict], start: str, requested: tuple[float, float] | None = None,
                out_case: Path | None = None) -> str:
    """The products page's headline: the place, the mesh's spacing and the run's start, ``Oklahoma City, Oklahoma \u00b7
    3-96 km \u00b7 run start 2026-12-20 12:00 UTC``.  The place is the one the run was asked for, else the centre of its
    finest view's window; a globe with neither is the whole globe.

    THE BREAKAGE THIS PREVENTS (row 750 of the 20 Dec 2026 list): the page was titled by its folder,
    ``x1.40962-2026121612``, which names neither the place nor the spacing."""

    from . import places

    where = None
    if requested is not None:
        where = places.name_of(*requested)
    else:
        for record in views:
            if record.get("view") in ("refined-core", "region", "event") and not record.get("refusal"):
                spec = _window_spec(record, out_case) if out_case is not None else record.get("window_spec")
                centre = window_centre({"convert": {"window_spec": spec}}) if spec else None
                if centre is not None:
                    where = places.name_of(centre[0], centre[1])
                    break
    if where is None:
        where = "Whole globe" if any(record.get("view") == "global" for record in views) else "Forecast"
    parts = [where[:1].upper() + where[1:]]
    spacing = sorted(mesh_cell_spacing_km(mesh) or ())
    if spacing:
        parts.append(spacing_words(spacing[0], spacing[-1]) if len(spacing) < 20 else
                     spacing_words(spacing[len(spacing) // 200], spacing[-1 - len(spacing) // 200]))
    parts.append(f"run start {start_words(start)}")
    return " \u00b7 ".join(parts)


def write_index(out_case: Path, case: str, start: str, first: dict | None = None,
                title: str | None = None) -> Path | None:
    """``<case>/index.html``: a one-file viewer over every delivered
    picture -- view, product, a frame slider and play.  Built from the tree
    as it is on disk, so it shows what was delivered and nothing else; the
    links are relative and the page loads nothing from the network, so the
    case folder can be copied anywhere and still open.  It lists and opens
    on the ``first`` maps (``first_maps``) and opens reflectivity on its
    first frame with echoes.  The page is headed ``title`` (:func:`index_title`), each view by its name on the map
    (:func:`view_title`) and each map by what it shows, its button in a group (woof.hex.map_titles)."""

    from . import map_titles

    tree = index_tree(out_case)
    if not tree:
        return None
    first = first or {"maps": list(FIRST_MAPS), "echo_map": ECHO_MAP, "reflectivity_from": None}
    leading = list(first.get("maps") or [])
    if first.get("echo_map") and first["echo_map"] not in leading:
        leading.append(first["echo_map"])  # no echoes yet: still listed right after the opening maps
    rank = {slug: position for position, slug in enumerate(leading)}
    # "global" first, then the mesh's own views, points last.
    order = sorted(tree, key=lambda name: (name == "points", name != "global", name))
    data = {name: {product: tree[name][product]
                   for product in sorted(tree[name], key=lambda p: (rank.get(p, len(rank)), map_titles.title(p), p))}
            for name in order}
    opening = {"echo_map": first.get("echo_map"), "reflectivity_from": first.get("reflectivity_from")}
    total = sum(len(rows) for products in tree.values() for rows in products.values())
    titles = {product: [map_titles.title(product), map_titles.group(product)]
              for products in data.values() for product in products}
    names = {name: ("Points" if name == "points" else
                    view_title(name).replace(render_door.GRID_LABEL_SPACING_TOKEN, "").strip() or name)
             for name in data}
    headline = title or f"{case} \u00b7 run start {start_words(start)}"
    page = (_INDEX_PAGE
            .replace("__TITLE__", _html.escape(headline))
            .replace("__CASE__", _html.escape(case))
            .replace("__TOTAL__", str(total))
            .replace("__TITLES__", json.dumps(titles).replace("</", "<\\/"))
            .replace("__GROUPS__", json.dumps(map_titles.group_order()).replace("</", "<\\/"))
            .replace("__VIEWS__", json.dumps(names).replace("</", "<\\/"))
            .replace("__FIRST__", json.dumps(opening).replace("</", "<\\/"))
            .replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
    path = Path(out_case) / "index.html"
    render_door.atomic_write_text(path, page)
    return path


def store_switched_off(environ=None) -> bool:
    """WOOF_HEX_STORE set to off, 0, no or false: keep no store (the products door's keep and the forecast door's
    follower), as --no-store does."""
    value = (os.environ if environ is None else environ).get("WOOF_HEX_STORE", "").strip().lower()
    return value in ("off", "0", "no", "false")


#: In a live draw (WOOF_HEX_LIVE_DRAW=1) every view but these runs its converters and renderers this much lower in CPU
#: priority (nice), so a later hour's core maps go ahead of an earlier hour's context and globe on a full host. Kept
#: under first_look.LIVE_ROOM_NICE (15), which counts as idle. THE WAIT THIS REMOVES (woof hex 0.7.6, 96 -> 3 km
#: zoom globe on 8 cores, 9 Dec 2026): each hour's core maps waited behind the hour before's 1.3-1.6 M-point context
#: and globe imports; the core is the view opened first.
CORE_FIRST_VIEWS = ("refined-core",)
BEHIND_THE_CORE_NICE = 4


def live_part(environ=None) -> str:
    """The part of one frame's live draw this process draws (WOOF_HEX_LIVE_PART, set by first_look's core lane, read
    only in a live draw): "core" the refined-core view alone, "rest" every other view, "" the whole frame."""
    environ = os.environ if environ is None else environ
    if environ.get("WOOF_HEX_LIVE_DRAW") != "1":
        return ""
    value = environ.get("WOOF_HEX_LIVE_PART", "").strip().lower()
    return value if value in ("core", "rest") else ""


def live_core_series(environ=None) -> list[Path]:
    """The frames over which this core-lane part (core or rest) draws its views' windowed maps at its hour
    (WOOF_HEX_LIVE_SERIES, set by first_look), in time order; [] outside a part or with fewer than two."""
    environ = os.environ if environ is None else environ
    if live_part(environ) not in ("core", "rest"):
        return []
    series = [Path(p) for p in environ.get("WOOF_HEX_LIVE_SERIES", "").split(os.pathsep) if p.strip()]
    return series if len(series) >= 2 else []


def hourly_window_view(name: str) -> bool:
    """The views whose windowed maps a core-lane part draws at its hour: the core (core part) and the globe, the
    context and further fine regions (rest part). Never a tropical cyclone's view: its windows follow the storm
    (moving_window_history), which only the products pass draws. THE BREAKAGE THIS PREVENTS (rec5 and rec6, 9 Dec
    2026): the cyclone views took the hourly path in the rest parts, made 29 windowed maps each on a fixed window that
    no run had before, and lost their f001 column files."""
    return name in ("refined-core", "global", "refined-context") or name.startswith("refined-core-")


def windows_drawn_live(live: dict | None, name: str) -> bool:
    """Whether this run's core-lane parts have drawn view ``name``'s windowed maps hour by hour (first_look records
    refined-core for core parts and rest-part-views for every view a rest part draws)."""
    views = (live or {}).get("windowed_live_views") or ()
    rest_view = name in ("global", "refined-context") or name.startswith("refined-core-")
    return name in views or (rest_view and "rest-part-views" in views)


def view_product_lists(windowed) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(global, regional)``: every map a view of each kind draws before the view table thins it (the full set)."""
    everywhere = tuple(p for p in windowed if p not in REGIONAL_WINDOWED_PRODUCTS)
    return (tuple(dict.fromkeys((*BASE_GLOBAL_PRODUCTS, *everywhere, *MORE_GLOBAL_PRODUCTS))),
            tuple(dict.fromkeys((*BASE_GLOBAL_PRODUCTS, *windowed, *REGIONAL_EXTRA_PRODUCTS, *MORE_PRODUCTS,
                                 *MORE_REGIONAL_PRODUCTS))))


def windowed_alone(products) -> tuple[str, ...]:
    """The windowed maps of a product list, and nothing else: an incremental series import of them reads no snowfall
    replay (rw_wrfbatch refuses an incremental import that integrates snowfall over neighbouring frames)."""
    return tuple(p for p in products if p in SERIES_PRODUCTS)


def closes_an_hour(history: Path, start: str) -> bool:
    """Whether a frame is at a whole forecast hour, where the windowed maps close; a frame with no time in its name
    counts as one, so the renderer gives its own reason."""
    stamp = frame_stamp(history)
    return stamp is None or (_parse_stamp(stamp) - _parse_stamp(start)).total_seconds() % 3600 == 0


class _SeriesLock:
    """One incremental series import of a view at a time (flock on the view's shared import store)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self):
        import fcntl
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a")
        with step_watch.waiting():      # another draw's import holds it
            fcntl.flock(self.handle, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        self.handle.close()
        return False


def behind_the_core(name: str, environ=None) -> int | None:
    """Lower the calling thread's CPU priority (and so every process it starts) by BEHIND_THE_CORE_NICE, up to 14, when
    this is a live draw and ``name`` is not a core view; returns the new nice, or None when left alone."""
    environ = os.environ if environ is None else environ
    if environ.get("WOOF_HEX_LIVE_DRAW") != "1" or name in CORE_FIRST_VIEWS:
        return None
    try:
        tid = threading.get_native_id()
        now = os.getpriority(os.PRIO_PROCESS, tid)
        target = min(14, now + BEHIND_THE_CORE_NICE)
        if target > now:
            os.setpriority(os.PRIO_PROCESS, tid, target)
        return target
    except (AttributeError, OSError):
        return None


def run_products(args) -> int:
    from . import first_look

    chosen = getattr(args, "map_set", None)
    if chosen:  # the live draws and the opening pictures this pass starts read the same choice
        os.environ[VIEW_PRODUCTS_ENV] = chosen
    render_door.set_units(args)
    if first_look.beside_forecast():
        # A first-look draw beside the running forecast: the kernel takes it, never the forecast, if the host still runs
        # out of memory (its converters and renderers inherit this); the products pass draws it again.
        first_look.yield_to_the_forecast()
    # Every step of the pass through the host budget (host_budget_env): the live draws' measured peaks plan it.
    # A step that does nothing is stopped and named, and so is the pass when nothing in it moves (woof.hex.step_watch).
    try:
        with host_budget_env(args), step_watch.watching("PRODUCTS"), step_watch.step(step_watch.THE_PASS):
            return _run_products(args)
    except MpasPortError as error:
        # Refused before any view was drawn: the forecast's folder says so, with the command that draws it.
        named = getattr(args, "forecast", None) or getattr(args, "forecast_dir", None)
        if named and Path(named).is_dir() and os.environ.get("WOOF_HEX_LIVE_DRAW") != "1":
            from . import drawing_programs
            drawing_programs.write(named, [drawing_programs.row("maps, soundings and meteograms",
                                                                str(error).splitlines()[0])],
                                   drawing_programs.command(named, getattr(args, "out", None),
                                                            getattr(args, "case", None)))
        raise


def _run_products(args) -> int:
    if getattr(args, "ensemble", None):
        # Experimental, opt-in: an ensemble's aggregate maps and scoring manifest (woof.hex.ensemble_products).
        from .ensemble_products import run_from_args
        return run_from_args(args)
    started = time.monotonic()
    named = getattr(args, "forecast", None)
    positional = getattr(args, "forecast_dir", None)
    if named and positional and Path(named) != Path(positional):
        raise ProductDoorError(
            f"two forecast folders were given ({positional} and --forecast "
            f"{named}); the door draws one run")
    forecast_dir = Path(named or positional) if (named or positional) else None
    receipt = forecast_receipt(forecast_dir)
    run_receipt = receipt
    from .chem_transport import product_slugs
    chemistry_products = product_slugs(forecast_dir)
    if args.history:
        histories = [Path(p) for p in args.history]
    elif forecast_dir is not None:
        histories = discover_histories(forecast_dir)
    else:
        raise ProductDoorError("give --forecast DIR (the forecast door's --out) or --history FILE...")
    for path in histories:
        if not path.is_file():
            raise ProductDoorError(f"--history names a missing file: {path}")
    # What the forecast already recorded is read from its receipt; a flag
    # still wins, and a path the receipt names that is no longer there (the
    # run folder was copied without its mesh) is refused as the receipt's.
    mesh_text = args.mesh or receipt_text(receipt, "mesh", "grid")
    if not mesh_text:
        raise ProductDoorError(
            "no mesh: --mesh was not given and the forecast folder carries no "
            f"{FORECAST_RECEIPT} naming the grid the run was bound to. The "
            "converter places the mesh's cells on the render grid from it; "
            "pass --mesh GRID.nc.")
    mesh = Path(mesh_text)
    uniform_spacing = registered_uniform_spacing(receipt_text(receipt, "mesh", "name"), mesh)
    mesh_source = "--mesh" if args.mesh else f"{FORECAST_RECEIPT} (mesh.grid)"
    if not mesh.is_file():
        raise ProductDoorError(
            f"{mesh_source} names a missing file: {mesh}. The converter places the "
            f"mesh's cells on the render grid from it; give the run's grid file "
            f"with --mesh.")
    # --init, else the receipt's init while it is there, else the run's own meta/zgrid.nc (woof.hex.run_vertical).
    from .run_vertical import resolve_init
    init, init_from = resolve_init(args.init, receipt_text(receipt, "init", "path"), forecast_dir, histories)
    if init_from.startswith("the run's own"):
        print(f"PRODUCTS zgrid from {init_from}: {init}", flush=True)
    if init is not None and not init.is_file():
        init_source = "--init" if args.init else f"{FORECAST_RECEIPT} (init.path)"
        raise ProductDoorError(
            f"{init_source} names a missing file: {init}. zgrid, the column "
            f"heights behind the pressure-level maps and the soundings, lives "
            f"there; pass --init INIT.nc.")
    start = simulation_start(args.simulation_start, forecast_dir, histories)
    window_histories, history_sources, history_joins = moving_window(forecast_dir, histories, mesh, init)
    windowed, windows_not_requested = windowed_for_history(window_histories, start)
    global_products, regional_products = view_product_lists(windowed)
    for slug, reason in windows_not_requested.items():
        print(f"PRODUCTS window not requested: {slug}: {reason}", flush=True)
    case = case_token(args.case, mesh, start,
                      receipt_text(receipt, "mesh_binding", "mesh")
                      or receipt_text(receipt, "admission", "mesh"))
    if args.out:
        out_root = Path(args.out)
    elif forecast_dir is not None:
        out_root = forecast_dir / "products"
    else:
        raise ProductDoorError(
            "no --out: with --history there is no forecast folder to file "
            "the products beside, so name the delivered tree's root")
    args.out = str(out_root)
    out_case = Path(args.out) / case
    scratch_root = Path(args.scratch) if args.scratch else Path(args.out).parent / (Path(args.out).name + ".products-scratch")
    # Frames converted once a view and reused by later passes of this run (render_door.convert_frames_cached): the
    # live draws fill it, the full pass reads it and removes it.
    # ("scratch" in its name: hosts that file a run's frames, such as the WOOF worker, skip such folders.)
    frame_cache = Path(args.out).parent / (Path(args.out).name + ".frame-cache-scratch") / case
    render_door.refuse_scratch_inside_out(scratch_root, Path(args.out))
    out_case.mkdir(parents=True, exist_ok=True)
    convert_exe = render_door.resolve_convert_exe(args.convert_exe)
    renderer_exe = render_door.resolve_renderer_exe(args.renderer_exe)
    render_door.wind_arrow_arguments(args, renderer_exe)  # refused here, before a frame is converted
    exes = (str(convert_exe), str(renderer_exe))
    print(f"PRODUCTS case={case} frames={len(histories)} start={start} out={out_case}", flush=True)
    live = live_drawn(getattr(args, "live_frames", None), out_case, histories, start)
    live_names = {p.name for p in (live or {}).get("frames", ())}
    redraw = [p for p in histories if p.name not in live_names]
    if live is not None:
        print(f"PRODUCTS live: {len(live_names)} of {len(histories)} frames already drawn while the forecast ran; "
              f"this pass keeps completed maps and fills missing products for {len(redraw)} frame(s)", flush=True)
    # The opening maps (first_maps): the reflectivity scan reads frames beside the views, off their path.
    opening: dict = {}
    opening_scan = threading.Thread(
        target=lambda: opening.update(first_maps(histories, start, (*FIRST_MAPS, ECHO_MAP))),
        name="first-maps", daemon=True)
    opening_scan.start()

    views: list[dict] = []
    # Views this run leaves out by design, each with why (a wide core's context box): the manifest's views_not_drawn.
    views_not_drawn: list[dict] = []
    # Each view's map headline: the caller's words where given, else the view's
    # own name and the spacing its pictures sample (view_title).
    captions = view_labels(getattr(args, "view_label", None))
    moving = moving_controller(forecast_dir) is not None
    # A regional or zoom view is headlined by its place; a limited-area mesh's spacing is the door's own, finest first.
    place = view_place(mesh, point_products.requested_point(args, out_case))
    region_spacing = None
    if place is not None and mesh_is_limited_area(mesh):
        spacing = sorted(mesh_cell_spacing_km(mesh) or ())
        if spacing:
            region_spacing = spacing_words(spacing[len(spacing) // 200], spacing[-1 - len(spacing) // 200])

    regimes = regime_fields(mesh, histories)
    view_products = view_products_table()
    # An installed renderer built before the one map of precipitation type draws the four-panel sheet in its place.
    one_type_map = render_door.engine_accepts(renderer_exe, PRECIPITATION_TYPE_MAP[4:])

    # Steps the host budget did not run (render_door.HostBudgetRefusal), each named with its view, part and figures: the
    # manifest's budget_refused. A whole-run or windowed part so refused draws nothing and its view stands; in a live
    # draw any other part so refused fails, so the products pass draws that frame again.
    budget_refused: list[dict] = []
    # Live steps the host budget deferred beside the running forecast (BUDGET_DEFERRED_RC): the manifest's
    # budget_deferred, and the run's gate folder's deferral list, which the first look carries to the products pass.
    budget_deferred: list[dict] = []
    live_draw = os.environ.get("WOOF_HEX_LIVE_DRAW") == "1"

    def settled(name, part, result, frames=None):
        rc, manifest, refusal = result
        if rc == BUDGET_DEFERRED_RC:
            from . import first_look

            kind = part.lstrip("-") or "frames"
            names = [Path(p).name for p in frames or ()]
            budget_deferred.append({"view": name, "part": kind, "frames": names, "reason": refusal})
            gate = os.environ.get(first_look.LIVE_IMPORT_GATE_ENV)
            if gate:
                first_look.record_deferral(gate, name, kind, names, refusal or "")
            print(f"PRODUCTS view={name} part={kind} deferred to the products pass: {refusal}", flush=True)
            return 0, None, None
        if rc != BUDGET_REFUSED_RC:
            return result
        budget_refused.append({"view": name, "part": part.lstrip("-") or "frames", "reason": refusal})
        print(f"PRODUCTS view={name} part={part.lstrip('-') or 'frames'} not drawn: {refusal}", flush=True)
        if live_draw and part not in ("-windowed", "-series"):
            return 2, None, refusal
        return 0, None, None

    def registered_label(label):
        # A registered quasi-uniform mesh names its own spacing on every view (registered_uniform_spacing).
        if label and uniform_spacing:
            return label.replace(render_door.GRID_LABEL_SPACING_TOKEN, uniform_spacing)
        return label

    def view(name, window, products, size, tiles=None, overlays=None, frames=None):
        view_started = time.monotonic()
        behind_the_core(name)
        extra, why = regime_products(regimes, window, mesh)
        if extra:
            products = tuple(dict.fromkeys((*products, *extra)))
            print(f"PRODUCTS view={name} adds {', '.join(extra)} ({', '.join(why)})", flush=True)
        storm_scale = set(REGIONAL_EXTRA_PRODUCTS) <= set(products)
        products = tuple(PRECIPITATION_TYPE_SHEET if p == PRECIPITATION_TYPE_MAP and not one_type_map else p
                         for p in products)
        wanted = view_named(name, products, view_products)
        left_out = [p for p in products if p not in wanted]
        if left_out:
            print(f"PRODUCTS view={name} leaves out {', '.join(left_out)} (WOOF_HEX_VIEW_PRODUCTS)",
                  flush=True)
        products = wanted
        if tiles is None:
            tiles = view_tiles(window, getattr(args, "tiles", "auto"))
        common = dict(mesh=mesh, init=init, start=start, out_case=out_case, scratch_root=scratch_root, view=name,
                      grid_label=registered_label(captions.get(name)
                                                  or place_view_title(name, place,
                                                                      region_spacing if name == "region" else None,
                                                                      moving=moving)
                                                  or view_title(name, moving=moving)),
                      window=window, size=size, model_label=args.model_label, remap=args.remap, exes=exes,
                      basemap_dir=args.basemap_dir, keep_scratch=args.keep_scratch, frame_jobs=frame_jobs,
                      source_label=getattr(args, "source_label", None), tiles=tiles,
                      frame_cache=frame_cache, overlays=overlays, wind_arrows=getattr(args, "wind_arrows", None),
                      quiver_reference=getattr(args, "quiver_reference", None),
                      when_shown=when_shown(name, view_products))

        def draw(**kwargs):
            # Every part through the host budget's settlement (settled): a refused step is named, never a failed run.
            result = _render_view(**kwargs)
            if result[0] == BUDGET_REFUSED_RC and not live_draw:
                # A host that cannot hold the import of every map draws the standard set, never nothing.
                fewer = standard_only(name, kwargs["products"])
                if fewer and len(fewer) < len(kwargs["products"]):
                    print(f"PRODUCTS view={name} draws the standard maps alone: {result[2]}", flush=True)
                    result = _render_view(**{**kwargs, "products": fewer, "part": kwargs.get("part", "") + "-standard"})
            return settled(name, kwargs.get("part", ""), result, kwargs.get("histories"))

        if frames is not None and list(frames) != list(histories):
            # A tropical cyclone named in this draw: its view draws every frame since its track began, the earlier
            # hours included (woof.hex.tc_products.named_at), so a named storm's view starts where its track starts.
            rc, manifest, refusal = draw(histories=list(frames), products=tuple(products) + chemistry_products,
                                         **common)
        elif getattr(args, "draw_latest", False) or (live is not None and live.get("windowed_live")):
            preserve = None if live is None else [render_door.lead_token(
                int((_parse_stamp(frame_stamp(p)) - _parse_stamp(start)).total_seconds()), p.name)
                for p in live["frames"]]
            rc, manifest, refusal = draw(histories=histories,
                products=view_kept(name, tuple(dict.fromkeys((*products, *(
                    p for p in WINDOWED_PRODUCTS
                    if p not in REGIONAL_WINDOWED_PRODUCTS or storm_scale)))
                ), view_products) + chemistry_products,
                draw_latest=getattr(args, "draw_latest", False), preserve_leads=preserve,
                incremental_import=True, **common)
        elif live is None and window_histories == histories and hourly_window_view(name) and live_core_series():
            # A core-lane part: the hour's maps, and beside them the view's windowed maps at this hour over every hour
            # closed so far, imported incrementally into the view's shared store (one import at a time). THE WAIT THIS
            # REMOVES (woof hex 0.7.6 zoom globe, 9 Dec 2026): the windowed maps came from the products pass after
            # the forecast, so the core set closed at 752 s, 200 s after the core's last hour, and the context view's
            # series import (96 CPU s) was the run's last 29 s.
            # The hour's own maps first (its frame converted into the frame cache), then the windows over the series,
            # whose earlier frames the earlier parts converted: no two conversions of one frame at once.
            hour = draw(histories=histories, products=tuple(products) + chemistry_products, **common)
            parts = [hour]
            # The windows the series closes (a one-frame draw's own product list requests none of them).
            series = live_core_series()
            windowed = tuple(p for p in view_kept(name, windowed_alone(windowed_for_history(series, start)[0]), view_products)
                             if name != "global" or p not in REGIONAL_WINDOWED_PRODUCTS)
            windowed += tuple(p for p in products if p in SNOWFALL_TOTALS and len(series) > 1)
            # A frame between two hours closes no window: with maps every 15 minutes this part drew nothing at three
            # frames in four, counted them as failed, and the products pass drew those frames a second time.
            if windowed and closes_an_hour(series[-1], start):
                with _SeriesLock(Path(frame_cache) / name / "import-store.lock"):
                    # No column store here: the hour's draw just wrote its hour's, and the earlier hours' are kept.
                    # THE COST THIS REMOVES (rec5, 9 Dec 2026): the context's windowed part rewrote every hour's store,
                    # 119.5 CPU s, and the globe's converted its column grid again, 27 CPU s, in the run's last minute.
                    parts.append(draw(histories=series, products=windowed, part="-windowed",
                                      draw_latest=True, incremental_import=True, columns=False, **common))
            rc, manifest, refusal = _merge_views(parts)
        elif live is None and window_histories == histories:
            rc, manifest, refusal = draw(
                histories=histories, products=tuple(products) + chemistry_products, **common)
        else:
            # The frames drawn live keep their pictures (the same door rendered them, byte for byte); this pass draws
            # the windowed maps, which need the whole series, and every map of the frames no live draw took, side
            # by side. A view with nothing else to draw redraws the last frame, so it still names its window.
            whole_run = tuple(p for p in products if p in SERIES_PRODUCTS)
            per_frame = tuple(p for p in products if p not in SERIES_PRODUCTS) + chemistry_products
            # The frames no live draw took, and this view's frames a live draw deferred to this pass.
            deferred_here = ((live or {}).get("deferred") or {}).get(name) or set()
            rest = ([p for p in histories if p.name not in live_names or p.name in deferred_here]
                    if live is not None else histories) or ([] if whole_run else histories[-1:])
            jobs_here = []
            if whole_run and live is not None and windows_drawn_live(live, name):
                # The live core-lane parts have drawn these hour by hour into the view's incremental store: the pass
                # keeps every map they made (preserve_leads) and draws only the leads none did, from the same store.
                jobs_here.append(dict(histories=window_histories, products=whole_run, part="-series",
                                      incremental_import=True, preserve_leads=[render_door.lead_token(
                                          int((_parse_stamp(frame_stamp(p)) - _parse_stamp(start)).total_seconds()),
                                          p.name) for p in live["frames"]]))
            elif whole_run:
                moving_options = {}
                if window_histories != histories:
                    origin = _parse_stamp(start)
                    moving_options = dict(history_sources=history_sources, history_joins=history_joins, output_leads={
                        int((_parse_stamp(frame_stamp(p)) - origin).total_seconds()) for p in histories})
                jobs_here.append(dict(histories=window_histories, products=whole_run, part="-series",
                                      **moving_options))
            if rest:
                jobs_here.append(dict(histories=rest, products=per_frame, part="-rest"))
            results: list = [None] * len(jobs_here)

            def part(index):
                with step_watch.step(f"view {name}"):
                    result = draw(**jobs_here[index], **common)
                if (jobs_here[index]["part"] == "-series" and result[0] and result[2]
                        and result[2].startswith("none of the standard products")):
                    result = (0, None, None)  # no whole-run map this history can draw: not a failed view
                results[index] = result

            helpers = [threading.Thread(target=part, args=(i,), name=f"view-{name}-part{i}")
                       for i in range(1, len(jobs_here))]
            for helper in helpers:
                helper.start()
            part(0)
            for helper in helpers:
                helper.join()
            if not any(r for r, _, _ in results) and all(m is None for _, m, _ in results):
                results.append(draw(histories=histories[-1:], products=per_frame, part="-rest", **common))
            rc, manifest, refusal = _merge_views(results)
        record = {"view": name, "window": window, "rc": rc, "refusal": refusal,
                  "elapsed_seconds": round(time.monotonic() - view_started, 3)}
        from .column_store import missing_line
        record["soundings_missing"] = missing_line((manifest or {}).get("columns"))
        record["soundings_unavailable"] = ((manifest or {}).get("columns") or {}).get("unavailable")
        if refusal is not None and "no refined region" not in refusal:
            print(f"PRODUCTS view={name} refused: {refusal}", flush=True)
        if manifest is not None:
            record.update({
                "counts": manifest.get("counts"),
                "products_drawn": manifest.get("products_drawn"),
                "products_unavailable": manifest.get("products_unavailable"),
                "window_description": (manifest.get("convert") or {}).get("window_description"),
                "window_spec": (manifest.get("convert") or {}).get("window_spec"),
                "remap": (manifest.get("convert") or {}).get("remap"),
                "product_remap": (manifest.get("convert") or {}).get("product_remap"),
                "precipitation_budget": (manifest.get("convert") or {}).get("precipitation_budget"),
                "tiles": ({"why": manifest["tiles"].get("why"),
                           "cuts": [{key: cut.get(key) for key in ("name", "window", "rc", "counts",
                                                                   "elapsed_seconds")}
                                    for cut in manifest["tiles"].get("cuts") or []]}
                          if manifest.get("tiles") else None),
            })
        views.append(record)
        return rc, manifest, refusal

    # Views are independent passes over the same frames (their own window,
    # their own scratch), so they draw side by side.  MEASURED (G1,
    # 2026-10-12, nine 30 km frames): one after another the three views took
    # 25 min 54 s, most of it each view's own import.
    # What the point pictures need is asked for BEFORE any view is drawn: a
    # missing rw_hex_points or --init used to be discovered after every map
    # was on disk, minutes into the command.
    points_exe = None
    if not args.no_points:
        points_exe = resolve_points_exe(args.points_exe, convert_exe)
        if init is None:
            raise ProductDoorError(
                "soundings need the run's --init (zgrid, the column heights, "
                "lives there and nowhere else); pass --init or --no-points")
    extra_regions: dict[str, str] = {}
    for item in args.region or []:
        name, _, spec = item.partition("=")
        if not spec:
            raise ProductDoorError(f"--region {item!r} is not NAME=region:CLAT,CLON,W_KM,H_KM")
        extra_regions[render_door.checked_view(name)] = spec

    jobs = max(1, int(getattr(args, "jobs", 3) or 1))
    requested = getattr(args, "frame_jobs", None)
    gate_dir = os.environ.get("WOOF_HEX_IMPORT_GATE")
    plan = budget_plan(histories, jobs, gate_dir) if gate_dir and not live_draw else None
    if plan is not None:
        # The products pass (and the worker's retry) plans from the host budget; --jobs is the ceiling on views.
        jobs, frame_jobs, renderer_jobs, plan_words = plan
        frame_jobs = frame_jobs if requested in (None, "auto") else render_door.checked_frame_jobs(requested)
    else:
        plan_words = None
        if requested in (None, "auto"):
            frame_jobs = auto_frame_jobs(histories, jobs)
        else:
            frame_jobs = render_door.checked_frame_jobs(requested)
        renderer_jobs = auto_renderer_jobs(histories, jobs)
    print(f"PRODUCTS views side by side={jobs} frames at a time per view={frame_jobs} "
          f"renderer passes at a time={renderer_jobs}" + (f" ({plan_words})" if plan_words else ""), flush=True)
    renderer_gate = render_door.renderer_slots(renderer_jobs)
    renderer_gate.__enter__()
    pool = ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="view")
    pending = []
    # A LIMITED-AREA run holds data inside its own domain only, and the mesh
    # view frames all of it.  THE BREAKAGE THIS PREVENTS (woof hex regional,
    # 2026-10-20, a 43,360-cell cull, 3 h, 4 frames): the
    # global view converted every frame onto a whole-globe window at the
    # cull's own spacing (35 GB per frame, 1,444 s for the conversion) and
    # the 1,500 km context view another 550 s, together 131 GB of scratch,
    # to draw maps that are empty outside a 270 km domain; the mesh view of
    # the same frames took 61 s.  Named --region views are still drawn.
    limited_area = (receipt_text(receipt, "admission", "configuration") == "limited-area"
                    or mesh_is_limited_area(mesh))
    if limited_area:
        print("PRODUCTS limited-area run: the mesh view frames the whole domain; "
              "no global or context view", flush=True)
    # The run's kept store (woof.hex.store_record), beside the views: every hour on every view of the mesh, each with the
    # planes of the 'globe' keep profile (what the globe's tiles, the soundings, the catalog's maps and hex's own var:
    # maps read; every plane with --store-record-all), under <case>/store, kept after the maps so any map or layer can
    # be drawn again without the raw files
    # (`woof hex redraw`). An hour already kept from the same history file is not kept twice, so the live draws of a
    # running forecast extend it hour by hour. THE BREAKAGE THIS PREVENTS (store-is-the-record ground, 23 Nov 2026):
    # the door imported each view into a scratch store and deleted it with the scratch once the maps were drawn, so
    # no hex run kept a store.
    store_future = None
    # WOOF_HEX_STORE=off keeps no store, as --no-store does, for a host that never keeps one: the WOOF worker uploads
    # the maps, the column store and the export and removes the run folder, so a kept store is never read. THE COST
    # THIS REMOVES (woof hex 0.7.6, 96 -> 3 km zoom globe, 6 h, 8 cores, 9 Dec 2026): six tier views
    # converted and imported every hour, 2,124 of the run's 10,175 CPU s, beside the maps on the same cores.
    if not getattr(args, "no_store", False) and not store_switched_off():
        from . import store_record

        def keep_store() -> dict:
            with step_watch.step("the kept store"):
                return keep_the_store()

        def keep_the_store() -> dict:
            try:
                # THE BREAKAGE THIS PREVENTS (globe-keep values check, 27 Nov 2026): the store this stage started was
                # kept by the default profile whatever the forecast door was asked (--store-record-all was dropped).
                record = store_record.Record(
                    out_case, mesh=mesh, init=init, start=start, case=case, convert_exe=convert_exe,
                    renderer_exe=renderer_exe, model_label=args.model_label, heavy=False, limited_area=limited_area,
                    keep_profile=store_record.keep_profile_of(args),
                    keep_planes=store_record.reader_planes(forecast_dir))
                summary = store_record.keep_histories(record, histories)
                index = record.refresh_index()
                return {"root": str(record.root), **summary, "bytes": index.get("bytes"),
                        "hours": index.get("hours_in_every_view"), "views": [v["name"] for v in record.views]}
            except (store_record.StoreError, OSError, ValueError, KeyError) as error:
                print(f"PRODUCTS store not kept: {error}", flush=True)
                return {"refusal": str(error)}

        store_future = ThreadPoolExecutor(max_workers=1, thread_name_prefix="store").submit(keep_store)
    # A live draw split in two by the live drawer (first_look core lane): "core" draws the refined-core view alone,
    # "rest" every other view (the context placed from the core's window already on disk). See live_part.
    part = live_part()
    if part:
        print(f"PRODUCTS live part {part}: " + ("the refined-core view alone" if part == "core"
                                               else "every view but refined-core"), flush=True)
    if not args.no_global and not limited_area and part != "core":
        globe, globe_why = global_window(mesh, args.global_size)
        if globe_why:
            print(f"PRODUCTS global window {globe}: {globe_why}", flush=True)
        pending.append(pool.submit(view, "global", globe, global_products, args.global_size, "none"))
    refined_centre = None
    mesh_uniform = None
    fine = None
    # A fine region that covers most of the globe (fine_regions.wide_window answers 'global-mesh') is drawn as a uniform
    # globe is: the global view at the mesh's spacing shows it, and the default regions zoom in.
    globe_wide = None if (args.no_mesh_view or limited_area or separate_regions(mesh)) else wide_window(mesh)
    globe_wide = globe_wide if globe_wide is not None and globe_wide[0].startswith("global") else None
    if not args.no_mesh_view and not limited_area and globe_wide is not None:
        views.append({"view": "refined-core", "window": globe_wide[0], "rc": 0, "elapsed_seconds": 0.0,
                      "refusal": None, "note": f"the fine region is the globe's: {globe_wide[1]}"})
        views_not_drawn.append({"view": "refined-core", "why": globe_wide[1]})
        mesh_uniform = True
        print(f"PRODUCTS refined-core not drawn: {globe_wide[1]}; the global view and the default regions instead",
              flush=True)
        regions = dict(DEFAULT_REGIONS)
    elif not args.no_mesh_view and not limited_area and mesh_is_uniform_globe(mesh):
        # A quasi-uniform globe has no refined region, so no refined-core view: decided here from the mesh, not from
        # the converter refusing --window mesh (the converter of 0.6.0 draws the whole sphere for it instead).
        views.append({"view": "refined-core", "window": "mesh", "rc": 0, "elapsed_seconds": 0.0,
                      "refusal": "no refined region: the mesh's cell spacing is uniform to within a factor "
                                 f"{VARIABLE_RESOLUTION_SPACING_RATIO:g} (95th over 5th percentile)",
                      "note": "uniform mesh: no refined region to frame"})
        mesh_uniform = True
        print("PRODUCTS uniform mesh: no refined-core view; default regions instead", flush=True)
        regions = dict(DEFAULT_REGIONS)
    elif not args.no_mesh_view:
        # Separate fine regions (Singapore and Sabah, the Cape and the Southern Ocean): the core view frames the
        # largest (render_door, window 'mesh'), each other region is a view of its own, the context view frames them
        # all, and each region has its default points (woof.hex.fine_regions; render-anywhere item 4).
        fine = None if limited_area else separate_regions(mesh)
        if fine is not None:
            print(f"PRODUCTS fine regions: {len(fine)} separate; " + "; ".join(
                f"{'refined-core' if i == 0 else f'refined-core-{i + 1}'} {r['window']} ({r['cells']} cells)"
                for i, r in enumerate(fine)), flush=True)
            # A region the spec names is headlined by its name (render-anywhere item 41), unless the caller gave one.
            # Any other is headlined by its own place, and the context, which frames them all, by none of them.
            captions = {**region_captions(fine), **captions}
            if point_products.requested_point(args, out_case) is None:
                place = None
        # A limited-area run's core at its own detail (limited_area_window); every other mesh keeps the converter's.
        core_window, core_why = render_door.limited_area_window(mesh) if limited_area else ("mesh", None)
        if core_why:
            print(f"PRODUCTS refined-core window {core_window}: {core_why}", flush=True)
        on_disk = live_view_manifest(out_case, "refined-core") if part == "rest" else None
        core_future = (pool.submit(view, "refined-core", core_window, regional_products, args.regional_size)
                       if on_disk is None else None)
        # The context view is placed from the core's window. When the live draws of this run already rendered the core
        # into this tree, its window is on disk, so the context starts beside the core's whole-run maps instead of
        # after them. THE BREAKAGE THIS PREVENTS (an Arizona zoom globe, 8 x RTX PRO 6000, woof hex 0.4.10,
        # 2026-10-30): after the forecast the context view, the slowest, waited for the core view's 37 conversions
        # and its renders before its own first conversion began. A live draw of one frame (--history) has the same
        # window on disk from the frame before it. THE BREAKAGE THAT PREVENTS (Arizona 800 km core, 12 h, four
        # cards): every frame's context waited for its core, so a draw took 85 s beside a forecast hour's
        # 38 s, and the box sat 86 s with four cards idle after the last step for the last frame's draw.
        drawn_core = (live_view_manifest(out_case, "refined-core")
                      if live is not None or getattr(args, "history", None) else None)
        if drawn_core is not None:
            if core_future is not None:
                pending.append(core_future)
            rc, manifest, refusal = 0, drawn_core, None
        else:
            rc, manifest, refusal = core_future.result()
        if refusal is not None and "no refined region" in refusal:
            mesh_uniform = True
            # A uniform mesh has no refined region: the converter refuses
            # --window mesh by that name.  Not a failure of this run.
            core = next(v for v in views if v["view"] == "refined-core")
            core["rc"] = 0
            core["note"] = "uniform mesh: no refined region to frame"
            print("PRODUCTS uniform mesh: no refined-core view; default regions instead", flush=True)
            regions = dict(DEFAULT_REGIONS)
        else:
            regions = {}
            if manifest is not None:
                refined_centre = window_centre(manifest)
                mesh_uniform = False
            if fine is not None:
                # The other fine regions are views of their own; the context view frames them all.
                for number, region in enumerate(fine[1:], start=2):
                    regions[f"refined-core-{number}"] = region["window"]
                refined_centre = fine_union_centre(fine)
            # A core too wide for a projected window is drawn on lat-lon over the whole fine region
            # (fine_regions.wide_window); a context box around it, capped at CONTEXT_MAX_EXTENT_KM, would be a smaller
            # picture of the same ground, and the global view is already its context.
            wide_core = None if (fine is not None or limited_area) else wide_window(mesh)
            if refined_centre is not None and not limited_area and wide_core is not None:
                south, north, west, east = (float(v) for v in wide_core[0].split(":", 1)[1].split(",")[:4])
                why = ("the refined-core view already frames the whole fine region on lat-lon "
                       f"({south:.1f} to {north:.1f} N, {west:.1f} to {east:.1f} E), wider than any context box; "
                       "the global view is its context")
                views_not_drawn.append({"view": "refined-context", "why": why})
                print(f"PRODUCTS refined-context not drawn: {why}", flush=True)
            elif refined_centre is not None and not limited_area:
                lat, lon, half = refined_centre
                # Separate fine regions: the context frames all of them with a margin, not 8 times their spread.
                extent, capped = (context_extent_km(half) if fine is None
                                  else (min(CONTEXT_MAX_EXTENT_KM, max(CONTEXT_MIN_EXTENT_KM,
                                                                       FINE_CONTEXT_PER_HALF * half)), None))
                if capped:
                    print(f"PRODUCTS context box {capped}", flush=True)
                core_spec = (manifest.get("convert") or {}).get("window_spec") if manifest else None
                core_dx = core_spec.get("dx_metres") if isinstance(core_spec, dict) else None
                regions["refined-context"], context_why = context_window(
                    lat, lon, extent, args.regional_size, float(core_dx) if core_dx else None)
                if context_why:
                    print(f"PRODUCTS context window {regions['refined-context']}: {context_why}", flush=True)
    else:
        regions = {}
    regions.update(extra_regions)
    if part == "core":
        regions = {}
    for name, spec in regions.items():
        # The context view around a refined core is one picture, never tiles. THE BREAKAGE THIS PREVENTS (an
        # Arizona 96 -> 3 km zoom globe, 800 km core, 36 h, 8 x RTX PRO 6000, woof hex 0.4.10, 2026-10-30): the
        # 6,850 x 4,795 km context window takes its dx from the median of the cells inside it, which is the core's
        # 3 km, so its 2000 x 1401 grid was "wider than its 1400 x 1000 picture" and --tiles auto cut it into six
        # more passes: 2,996 maps where 0.4.9 rendered 477, still drawing 31 min after the core view was done. Outside
        # the core that window holds the 6-48 km rings, which one 1400-pixel picture (4.9 km a pixel) already
        # shows; the core's own 3 km detail is the refined-core view. The WOOF worker files <view>/<product>/<day>/
        # and reads a tile segment as the day. Tiles stay on a view whose mesh is that fine throughout: the mesh
        # view of a limited-area or uniform mesh (RRFS conus3km) and a named --region; --tiles regional still
        # cuts every regional view, this one included.
        tiles = "none" if name == "refined-context" and getattr(args, "tiles", "auto") == "auto" else None
        pending.append(pool.submit(view, name, spec, regional_products, args.regional_size, tiles))

    # Tropical cyclones the run holds: each track is a view of its own, drawn with its track, centres and wind radii
    # (woof.hex.tc_products, render-anywhere item 25). A run with none gets no such view; a frame that cannot be read
    # costs only this product, named in the manifest.
    cyclones: dict = {}
    # With a live-frames receipt the end pass draws the cyclone views over the frames no live draw took: each live draw
    # made its own hour's, and the hours none reached had none (resume check, 10 Dec 2026:
    # f059..f090 of three cyclone views after a resume from f090).
    tc_draw = histories if live is None else redraw
    tc_deferred = {n for view_name, names in ((live or {}).get("deferred") or {}).items()
                   if view_name.startswith("tropical-cyclone") for n in names}
    if live is not None and tc_deferred:
        # and the frames a live draw deferred for a cyclone view (BUDGET_DEFERRED_RC)
        tc_draw = [p for p in histories if p.name not in live_names or p.name in tc_deferred]
    if not getattr(args, "draw_latest", False) and len(tc_draw) >= 1 and part != "core":
        try:
            from . import tc_products
            # Naming needs the frames before this draw's own (a live hour's draw names one frame): every frame of the
            # run so far is judged, each frame's centres found once (tc_products._cached_centres).
            lead_of = lambda path: (_parse_stamp(frame_stamp(path)) - _parse_stamp(start)).total_seconds()  # noqa: E731
            series = tc_products.frames_through(tc_draw, lead_of)
            found = tc_products.find_tracks(series, lead_of, vertical=init,
                                            cache=out_case / ".tropical-cyclone-centres")
            named = tc_products.named_tracks(found)
            tracks = [track for track, _ in named]
            unnamed = [t for t in found if all(t is not n for n in tracks)]
            written = tc_products.write_tracks(tracks, out_case / "tropical-cyclones.json", start=start,
                                               candidates=unnamed, named_leads=[lead for _, lead in named])
            cyclones = {"file": str(written), "tracks": len(tracks), "candidates": len(unnamed)}
            print(f"PRODUCTS tropical cyclones: {len(tracks)} named track(s) over {len(series)} frame(s)" + "".join(
                f"; tc-{i} {t[0]['lat']:.1f},{t[0]['lon']:.1f} -> {t[-1]['lat']:.1f},{t[-1]['lon']:.1f}, "
                f"min {min(f['mslp_hpa'] for f in t):.1f} hPa, max {max(f['vmax10_kt'] for f in t):.0f} kt, "
                f"named f{int(round(lead)):03d}"
                for i, (t, lead) in enumerate(named, start=1)) + "".join(
                f"; not named: {t[0]['lat']:.1f},{t[0]['lon']:.1f} {len(t)} fix(es), "
                f"min {min(f['mslp_hpa'] for f in t):.1f} hPa, max {max(f['vmax10_kt'] for f in t):.0f} kt"
                for t in unnamed), flush=True)
            here = {lead_of(p) for p in tc_draw}
            for number, (track, named_lead) in enumerate(named, start=1):
                name = tc_products.view_name(number)
                if not any(lead >= track[0]["lead_hours"] * 3600.0 - 1.0 for lead in here):
                    continue  # this draw's frames all come before the track began
                frames = None
                if any(abs(lead - named_lead * 3600.0) < 1.0 for lead in here):
                    # Named in this draw: the view also draws the track's earlier hours, which no draw has drawn.
                    frames = [p for p in series if lead_of(p) in here
                              or lead_of(p) >= track[0]["lead_hours"] * 3600.0 - 1.0]
                if frames is None and live is not None:
                    # The end pass: the frames no live draw took, from the track's start.
                    frames = [p for p in tc_draw if lead_of(p) >= track[0]["lead_hours"] * 3600.0 - 1.0]
                overlay = Path(scratch_root) / f"{name}.overlays.json"
                overlay.parent.mkdir(parents=True, exist_ok=True)
                overlay.write_text(json.dumps(tc_products.track_overlays(track)) + "\n", encoding="utf-8")
                captions.setdefault(name, fit_view_label(
                    f"Tropical cyclone {number} {render_door.GRID_LABEL_SPACING_TOKEN}"))
                pending.append(pool.submit(view, name, tc_products.track_window(track),
                                           TC_PRODUCTS if live is None else tuple(
                                               p for p in TC_PRODUCTS if p not in WINDOWED_PRODUCTS),
                                           args.regional_size, "none", overlay, frames))
        except Exception as error:  # noqa: BLE001 -- one missing product, named, never the run's maps
            if type(error).__name__ == "NotTrackable":
                cyclones = {"skipped": str(error)}
                print(f"PRODUCTS tropical cyclones not tracked: {error}", flush=True)
            else:
                cyclones = {"error": f"{type(error).__name__}: {error}"}
                print(f"PRODUCTS tropical cyclones not found: {cyclones['error']}", flush=True)

    def draw_points() -> dict:
        with step_watch.step("the point pictures"):
            return draw_the_points()

    def draw_the_points() -> dict:
        points_started = time.monotonic()
        lacking, absent = histories_without_ground(histories)
        if lacking:
            # THE BREAKAGE THIS PREVENTS (hexmx proof, 2026-10-16): an MPAS suite run's history carries no
            # surface_pressure (the suite route does not write that diag field yet; its receipt lists it under
            # missing_fields), so rw_hex_points refused and the whole products command exited 1 with every map
            # drawn.  A sounding and a meteogram need the ground fields (histories_without_ground), so the point
            # pictures are skipped for such a source, said once, and the maps stand.
            reason = (f"the frames carry no {', '.join(absent)}, which a sounding and a meteogram start from"
                      + (" (a run without a surface layer writes no 2 m or 10 m fields)"
                         if set(absent) - {"surface_pressure"} else "")
                      + f"; point pictures skipped for this source ({len(lacking)} frames)")
            print(f"POINTS skipped: {reason}", flush=True)
            return {"rc": 0, "skipped": reason, "points": [],
                    "elapsed_seconds": round(time.monotonic() - points_started, 3)}
        dropped: list[dict] = []
        requested = point_products.requested_point(args, out_case)
        if args.points:
            points = parse_point_text(args.points)
        elif limited_area and (check := mesh_point_check(mesh, REGION_CITIES)) is not None:
            points = region_default_points(check, requested)
            print(f"POINTS default: {len(points)} on this limited-area mesh: "
                  + ", ".join(name for name, _, _ in points), flush=True)
        elif fine is not None:
            points = fine_region_points(fine)
            if requested is not None:
                points = point_products.centre_first(points, point_products.REQUESTED_POINT, *requested)
            print(f"POINTS default: {len(points)} over {len(fine)} fine regions: "
                  + ", ".join(name for name, _, _ in points), flush=True)
        elif refined_centre is not None:
            lat, lon, half = refined_centre
            radius = max(150.0, 0.9 * half)
            points = [p for p in DEFAULT_POINTS if great_circle_km(lat, lon, p[1], p[2]) <= radius]
            points = point_products.centre_first(points, *(
                ("Refined core centre", lat, lon) if requested is None
                else (point_products.REQUESTED_POINT, *requested)))
        else:
            points = list(GLOBAL_POINTS)
            if requested is not None:
                points = point_products.centre_first(points, point_products.REQUESTED_POINT, *requested)
        if limited_area and (check := mesh_point_check(mesh, points)) is not None:
            # A point off a limited-area mesh is dropped with a note and the
            # rest are drawn: rw_hex_points refuses the whole list over one
            # off-mesh point (graded-plateau 1 km region, 2026-10-24).
            points = check[0]
            for name, plat, plon, km, spacing in check[1]:
                where = (f"{km:.1f} km from the nearest cell centre, beyond that cell's {spacing:.1f} km spacing"
                         if km is not None else f"{spacing:.0f} km beyond the domain edge")
                note = f"{name} ({plat:.2f}, {plon:.2f}) is off this limited-area mesh: {where}"
                dropped.append({"name": name, "lat": plat, "lon": plon, "note": note})
                print(f"POINTS dropped: {note}", flush=True)
            if not points:
                reason = "every point is off this limited-area mesh; no sounding or meteogram drawn"
                print(f"POINTS skipped: {reason}", flush=True)
                return {"rc": 0, "skipped": reason, "points": [], "dropped": dropped,
                        "elapsed_seconds": round(time.monotonic() - points_started, 3)}
        raw = scratch_root / "points"
        raw.mkdir(parents=True, exist_ok=True)
        receipt = raw / "points.json"
        # The line the start's licence asks for follows the model's name: a sounding is a picture of the run as its maps
        # are. Not the brand, at the right: the drawer refuses one over 120 characters, and a named row reaches that.
        from .start_credit import for_maps, on_source
        origin = _parse_stamp(start)
        cadence = point_products.cadence_hours(
            ((_parse_stamp(frame_stamp(p)) - origin).total_seconds() for p in histories), args.sounding_every_hours)
        # A live draw's soundings are of its own frame; its meteogram covers every hour closed so far.
        earlier = point_products.live_series(histories)
        meteogram_too = not earlier or point_products.METEOGRAM_HISTORY in point_products.abi_words(points_exe)
        command = [str(points_exe), "--mesh", str(mesh), "--init", str(init),
                   "--out-dir", str(raw), "--simulation-start", start,
                   "--model-label", on_source(args.model_label, for_maps(init, histories, forecast_dir)),
                   "--sounding-every-hours", f"{cadence:.10g}",
                   "--points", ";".join(f"{n}@{la},{lo}" for n, la, lo in points),
                   "--json", str(receipt)]
        # The top right is never a default tool name or nothing.  THE BREAKAGE
        # THIS PREVENTS: a storm-following run (GFS 2026-10-23 18Z) rendered its
        # soundings with an empty top right because no door step passed
        # --brand.  An explicit --brand still wins; else the run's own records.
        brand = getattr(args, "brand", None)
        brand_from = "--brand"
        if not brand:
            metadata = run_brand_metadata(
                forecast_dir=forecast_dir, receipt=run_receipt, mesh=mesh,
                limited_area=limited_area, uniform=mesh_uniform, init=init,
                start=args.simulation_start or receipt_text(run_receipt, "schedule", "start_time"))
            brand = default_brand(**metadata)
            brand_from = "run metadata"
        if points_take_brand(points_exe):
            command += ["--brand", brand]
            print(f"POINTS brand ({brand_from}): {brand}", flush=True)
        else:
            print(f"POINTS brand not drawn: {points_exe} predates --brand; "
                  "install the woof release that carries it", flush=True)
        if not meteogram_too:
            command.append("--soundings-only")
        elif earlier:
            command += ["--meteogram-history", *[str(p) for p in earlier]]
        command += ["--history", *[str(p) for p in histories]]
        print("POINTS $ " + " ".join(command), flush=True)
        try:
            result = step_watch.run_watched(command, what="the point pictures (soundings and meteograms)")
        except step_watch.StepStalled as error:
            print(f"POINTS refused: {error}", flush=True)
            return {"rc": step_watch.STALLED_RC, "points": points, "dropped": dropped, "invocation": command,
                    "brand": brand, "brand_from": brand_from, "refusal": str(error),
                    "elapsed_seconds": round(time.monotonic() - points_started, 3)}
        for line in (result.stdout or "").splitlines():
            if line.startswith(("POINT\t", "METEOGRAM\t", "FINISHED\t", "POINTS MISSING\t")):
                print(f"POINTS {line}", flush=True)
        points_record = {"rc": result.returncode, "points": points, "dropped": dropped, "invocation": command,
                         "brand": brand, "brand_from": brand_from,
                         "elapsed_seconds": round(time.monotonic() - points_started, 3)}
        if result.returncode != 0:
            tail = [l for l in (result.stderr or "").splitlines() if l.strip()]
            points_record["refusal"] = tail[-1] if tail else f"exit {result.returncode}"
            print(f"POINTS refused: {points_record['refusal']}", flush=True)
        else:
            try:
                drawn = json.loads(receipt.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                drawn = None
            points_record["placed"], points_record["receipt"] = point_products.place(
                raw, out_case, start, drawn, requested=requested, live=live_draw)
            points_record["points_exe_sha256"] = render_door.sha256_file(points_exe)
        return points_record

    # The point pictures read the same frames as the views and wait on none
    # of them, so they draw beside the regional views.
    points_future = None if args.no_points else pool.submit(draw_points)
    try:
        for future in pending:
            future.result()
        points_record = points_future.result() if points_future is not None else None
        pool.shutdown()
    finally:
        renderer_gate.__exit__(None, None, None)
    store_summary = store_future.result() if store_future is not None else {"skipped": "--no-store"}
    order = ["global", "refined-core", *regions]
    views.sort(key=lambda v: order.index(v["view"]) if v["view"] in order else len(order))
    if not args.keep_scratch:
        shutil.rmtree(scratch_root, ignore_errors=True)
        if not getattr(args, "keep_frame_cache", False):
            shutil.rmtree(frame_cache, ignore_errors=True)
            try:
                frame_cache.parent.rmdir()  # the run's cache folder, once no case is left in it
            except OSError:
                pass

    rendered = sum((v.get("counts") or {}).get("rendered", 0) for v in views)
    opening_scan.join()
    drawn = set((live or {}).get("products", ()))
    for v in views:
        listed = v.get("products_drawn") or ()
        drawn.update(p.strip() for p in (listed.split(",") if isinstance(listed, str) else listed) if p)
    if opening:
        opening["maps"] = [slug for slug in opening["maps"] if slug in drawn]
        if opening["reflectivity_from"]:
            print(f"PRODUCTS reflectivity has echoes from {opening['reflectivity_from']} "
                  f"({opening['reflectivity_peak_dbz']} dBZ)", flush=True)
        print(f"PRODUCTS opening maps: {', '.join(opening['maps']) or 'none'}", flush=True)
    # A view the converter refused by name (its window cannot be drawn) does not fail a run whose other views were made:
    # it is named in refused_views with the converter's reason, and the run ends 0. With nothing else drawn it fails.
    preserved_maps = sum((v.get("counts") or {}).get("preserved", 0) for v in views)
    refused_views = [{"view": v["view"], "window": v.get("window"), "reason": v.get("refusal")}
                     for v in views if v.get("rc") == VIEW_REFUSED_RC]
    if refused_views and not rendered + preserved_maps:
        refused_views = []
    failed_views = [v["view"] for v in views if v.get("rc") not in (0, None)
                    and not (v.get("rc") == VIEW_REFUSED_RC and refused_views)]
    from .wave_products import render as render_waves
    # Wave frames live in the forecast directory (<forecast>/waves/native). A products run
    # given only --history files has no forecast directory and so no wave frames.
    wave_products = None if forecast_dir is None else render_waves(forecast_dir, mesh, out_case,
        domain="mesh" if limited_area else "global",
        bounds=None if limited_area else (-180,180,-89.5,89.5))
    from .coupled_ocean_products import render as render_ocean
    # A coupled run's ocean state files live in <forecast>/coupled-ocean; an uncoupled run has none and draws nothing.
    ocean_products = None if forecast_dir is None or limited_area else render_ocean(forecast_dir, out_case)
    if ocean_products is not None:
        print(f"PRODUCTS coupled ocean maps={len(ocean_products['maps'])} "
              f"products={','.join(ocean_products['products'])}", flush=True)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "case": case,
        "simulation_start": start,
        "mesh": str(mesh),
        "init": str(init) if init else None,
        "histories": [str(p) for p in histories],
        "layout": "<out>/<case>/<domain>/<product>/<valid-day>/ ; points: <out>/<case>/points/<sounding|meteogram>-<point>/<day>/",
        "remap": args.remap,
        "view_jobs": jobs,
        "frame_jobs": frame_jobs,
        "renderer_jobs": renderer_jobs,
        "views": views,
        "tropical_cyclones": cyclones,
        "points": points_record,
        "chemistry_products": list(chemistry_products),
        "wave_products": wave_products,
        **({"coupled_ocean_products": ocean_products} if ocean_products is not None else {}),
        "windows_not_requested": windows_not_requested,
        "maps_rendered": rendered,
        "first_maps": opening or None,
        "live_frames": ({"receipt": live["receipt"], "drawn_live": sorted(live_names),
                         "drawn_here": [p.name for p in redraw]} if live is not None else None),
        "failed_views": failed_views,
        "refused_views": refused_views,
        "views_not_drawn": views_not_drawn,
        "budget_refused": budget_refused,
        "budget_deferred": budget_deferred,
        "budget_plan": plan_words,
        "store": store_summary,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    index = write_index(out_case, case, start, opening or None,
                        title=index_title(mesh, views, start, point_products.requested_point(args, out_case), out_case))
    manifest["index"] = index.name if index is not None else None
    columns_index = write_columns_index(out_case, views)
    manifest["columns_index"] = columns_index.name if columns_index is not None else None
    if columns_index is not None:
        print(f"PRODUCTS columns index {columns_index}", flush=True)
    path = out_case / "products-manifest.json"
    render_door.atomic_write_text(path, json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n")
    if index is not None:
        print(f"PRODUCTS index {index}", flush=True)
    soundings = len((points_record or {}).get("placed") or [])
    # The store's state is on the last line too. THE BREAKAGE THIS PREVENTS (store-is-the-record proof, 24 Nov 2026):
    # a run whose store stopped at F000 ended its log "failed_views=none", so nothing said the record was short.
    if store_summary.get("skipped"):
        store_state = "off"
    elif store_summary.get("refusal"):
        store_state = "NOT-KEPT"
    elif store_summary.get("refused"):
        store_state = f"INCOMPLETE({store_summary['refused']}-view-hours-not-kept)"
    else:
        store_state = "kept"
    # The maps drawn while the forecast ran are the run's too. THE BREAKAGE THIS PREVENTS (a 1 h held_suarez run on a
    # 3 km region, 21 Dec 2026): both frames were drawn live, 199 maps, and the line read "maps=0", which read as a run
    # that drew none.
    drawn_live = max(0, maps_in_tree(out_case) - rendered) if live is not None else 0
    print(f"PRODUCTS done maps={rendered}" + (f" drawn_live={drawn_live}" if live is not None else "")
          + f" point_pictures={soundings} failed_views={','.join(failed_views) or 'none'} store={store_state} "
          f"manifest={path}", flush=True)
    for refused in refused_views:
        # One line a view, the converter's own reason on it: the run ends 0 with the views it could draw.
        print(f"PRODUCTS refused view={refused['view']}: {refused['reason']}", flush=True)
    for refused in budget_refused:
        # One line a step the host budget did not run, with its measured need and the host's figures.
        print(f"PRODUCTS budget refused view={refused['view']} part={refused['part']}: {refused['reason']}", flush=True)
    for deferred in budget_deferred:
        print(f"PRODUCTS budget deferred view={deferred['view']} part={deferred['part']} "
              f"frames={','.join(deferred['frames'])}: {deferred['reason']}", flush=True)
    if store_summary.get("refusal"):
        print(f"PRODUCTS store NOT KEPT: {store_summary['refusal']}", flush=True)
    if store_summary.get("root"):
        print(f"PRODUCTS store {store_summary['root']}: hours {store_summary.get('hours')}, "
              f"{(store_summary.get('bytes') or 0) / 1e6:.0f} MB, {store_summary.get('refused', 0)} view-hours "
              f"not kept", flush=True)
    for v in views:
        if v.get("soundings_missing"):
            print(f"PRODUCTS view={v['view']} {v['soundings_missing']}", flush=True)
    if forecast_dir is not None and not live_draw:
        # What this pass could not draw, beside the forecast's frames; a pass that drew it all takes an earlier
        # pass's record away (woof.hex.drawing_programs).
        from . import drawing_programs
        undrawn = drawing_programs.of_manifest(manifest)
        drawing_programs.write(forecast_dir, undrawn, drawing_programs.command(forecast_dir, out_root, args.case))
        for item in undrawn:
            print(f"PRODUCTS not drawn: {item['products']}: {item['why']}", flush=True)
    if failed_views or (points_record is not None and points_record.get("rc")):
        return 1
    if store_summary.get("refusal") or store_summary.get("refused"):
        return 1
    preserved = sum((v.get("counts") or {}).get("preserved", 0) for v in views)
    # A live draw whose views were deferred to the products pass (budget_deferred) has not failed: the pass draws them.
    return 0 if rendered + preserved + soundings + drawn_live > 0 or (live_draw and budget_deferred) else 1


def add_products_arguments(parser) -> None:
    parser.add_argument("forecast_dir", nargs="?", default=None, metavar="RUN_DIR",
                        help="the forecast door's --out folder: its history frames, and its "
                             "receipt, which names the mesh, the init and the start time, so "
                             "after a forecast this one argument is the whole command")
    parser.add_argument("--forecast", default=None, metavar="DIR",
                        help="the same folder, by flag")
    parser.add_argument("--history", nargs="+", default=None, metavar="FILE",
                        help="history frames, instead of --forecast")
    parser.add_argument("--mesh", default=None, metavar="FILE",
                        help="the run's grid file (cell centres, connectivity, areas). "
                             "Default: the grid the forecast receipt names")
    parser.add_argument("--init", default=None, metavar="FILE",
                        help="the run's init file: zgrid for pressure-level maps and soundings. "
                             "Default: the init the forecast receipt names")
    parser.add_argument("--out", default=None, metavar="DIR",
                        help="delivered tree root: <out>/<case>/<domain>/<product>/<valid-day>/. "
                             "Default: <RUN_DIR>/products")
    parser.add_argument("--case", default=None,
                        help="case folder name (default: <mesh>-<YYYYMMDDHH> from the data)")
    parser.add_argument("--simulation-start", default=None, metavar="YYYY-MM-DD_HH:MM:SS")
    parser.add_argument("--region", action="append", metavar="NAME=region:CLAT,CLON,W_KM,H_KM",
                        help="an extra regional view (repeatable); dx from the mesh cells inside it")
    point_products.add_point_arguments(parser)
    parser.add_argument("--requested-point", type=point_products.parse_requested, default=None, metavar="LAT,LON",
                        help="the place the run was asked for: without --points its sounding and meteogram come first, "
                             "before the cities (the doors pass it)")
    parser.add_argument("--remap", default=render_door.REMAP_AUTO, choices=render_door.REMAP_CHOICES,
                        help="see `woof hex render --help`; default: product (linear state, "
                             "conservative precipitation)")
    parser.add_argument("--model-label", default=render_door.DEFAULT_MODEL_LABEL,
                        help="the model the maps and soundings name, top left (the mesh "
                             "spacing is added, e.g. 'hex 121 km'; a map's row takes 32 "
                             "characters, a longer name ends in its whole words and '...'); "
                             "default: hex")
    parser.add_argument("--brand", default=None, metavar="TEXT",
                        help="bold text at the top right of every sounding and meteogram, "
                             "e.g. 'WOOF-HEX-A · Global 120 km · Init GFS 22 Oct 2026 00Z' "
                             "(at most 120 characters); default: composed from the run's own "
                             "records (products_door.default_brand)")
    parser.add_argument("--source-label", default=None, metavar="TEXT",
                        help="source credit printed on each map (1-160 printable ASCII "
                             "characters), e.g. which ensemble member it came from; default: "
                             "WOOF-HEX-A and the version, where the renderer supports it")
    render_door.add_wind_arrow_arguments(parser)
    render_door.add_units_argument(parser)
    add_view_label_argument(parser)
    parser.add_argument("--map-set", default=None, choices=MAP_SETS,
                        help="which maps every view draws: full (default), every map the run carries the fields for; "
                             "standard, the shorter set of 0.7.13, for a quicker pass; lite, the standard set with the "
                             "parcel, helicity and shear maps left out of a zoom globe's wider view. Neither draws "
                             f"the ECAPE family. Default: {VIEW_PRODUCTS_ENV}, else full")
    parser.add_argument("--global-size", default="1800x1000")
    parser.add_argument("--regional-size", default="1400x1000")
    parser.add_argument("--jobs", type=int, default=3, metavar="N",
                        help="views drawn side by side (default 3; each is its own "
                             "converter and renderer pass over the frames). Their renderer "
                             "passes run side by side only where the host's available memory "
                             "carries them (12 GB each at the least); otherwise one at a time "
                             "while the conversions stay side by side")
    parser.add_argument("--frame-jobs", default="auto", metavar="N|auto",
                        help="frames each view converts and imports at a time. auto "
                             "(default): from the host's available memory and cores "
                             "(8 history files of memory per frame in flight, half of "
                             "what is available, at most 8); 1 where memory cannot be read")
    parser.add_argument("--tiles", default="auto", choices=render_door.TILE_MODES,
                        help="regional tiles on the regional views (see `woof hex render --tiles`): "
                             "auto (default) adds the six cuts where a view has more grid points "
                             "across than its picture has pixels (a 3 km CONUS domain); regional "
                             "always; none never. The global view is never tiled")
    parser.add_argument("--no-global", action="store_true")
    parser.add_argument("--no-mesh-view", action="store_true")
    parser.add_argument("--no-points", action="store_true")
    parser.add_argument("--draw-latest", action="store_true",
                        help="import this history prefix incrementally and draw only its latest frame, including windows")
    parser.add_argument("--live-frames", default=None, metavar="FILE",
                        help="the first look's live-frames.json: frames it rendered into this tree keep their maps; "
                             "this pass draws missing maps and the points (the doors pass it)")
    parser.add_argument("--scratch", default=None, metavar="DIR")
    parser.add_argument("--keep-scratch", action="store_true")
    parser.add_argument("--no-store", action="store_true",
                        help="do not keep the run's store (<case>/store: every hour on every view of the mesh, with "
                             "the 'globe' keep profile's planes, which `woof hex redraw` draws the globe's layers, "
                             "the soundings and every offered map from after the raw files are gone); kept by default")
    parser.add_argument("--store-record-all", dest="record_all", action="store_true",
                        help="the store this stage starts keeps every plane the importer can make (the 'all' keep "
                             "profile, as woof hex store --record-all); default: the 'globe' profile. Neither "
                             "imports the ECAPE family")
    parser.add_argument("--keep-frame-cache", action="store_true",
                        help="leave this run's converted frames for a later pass to reuse (the live draws pass it; "
                             "the full pass reuses them and removes them)")
    parser.add_argument("--basemap-dir", default=None, metavar="DIR")
    parser.add_argument("--convert-exe", default=None, metavar="FILE")
    parser.add_argument("--renderer-exe", default=None, metavar="FILE")
    parser.add_argument("--points-exe", default=None, metavar="FILE")
    from .ensemble_products import add_ensemble_arguments
    add_ensemble_arguments(parser)


def add_products_parser(commands) -> None:
    parser = commands.add_parser(
        "products",
        help="forecast history -> the standard product set (maps, soundings, "
             "meteograms) through the Rust renderer, on any mesh")
    add_products_arguments(parser)
    parser.set_defaults(handler=run_products)
