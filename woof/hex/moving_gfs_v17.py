"""gfs_v17 in a moving region: the GFS host's own state carried to the new member (EXPERIMENTAL, opt-in).

A moving region continues on a new member mesh through the conservative overlap operator
(:mod:`woof.hex.moving_physics`). A gfs_v17 run keeps most of its physics state in the GFS host
(``woof.core.gfs_v17_host``, or the binary32 pool), which the column suite exports under
``seam/scalars/gfs_v17_host``. This module carries that state with the same operator, one table row per kind
of field:

=============  ========================================================================================
row            how the new member gets it
=============  ========================================================================================
geography      the new member's own start (``<init>.gfs_v17.nc``, built for the member's own mesh):
               position, cell size, terrain, the drag's orography statistics, land/lake/sea fractions,
               soil, vegetation and slope types, deep soil temperature, the ozone and water-vapour
               forcing weights, aerosol climatology, the random numbers
surface        one coherent donor column per new cell, the one the MPAS land state uses
               (:func:`woof.hex.moving_physics.land_state_donors`: the largest overlap whose land, sea-ice,
               soil, vegetation and glacier roles match): the Noah-MP state (soil temperature and water,
               snow layers, canopy, vegetation carbon, aquifer), the NSST profile (reference temperature,
               the warm layer and cool skin, the mixed-layer terms), sea ice and its snow, and each surface
               type's skin temperature and roughness. Never averaged: averaging soil water from a wet and a
               dry soil type, or a warm-layer profile from two water columns, breaks their own budgets.
               One exception, as on every suite: land's skin temperature is an area mean over the old land cells
               of its donor's kind (bare, under snow, land ice; :func:`woof.hex.moving_physics.mean_over_like`).
atmosphere     area overlap with height interpolation, as the MPAS atmospheric rows: every
               (level, column) and (interface, column) array and every tracer plane, which is how ozone
               and the sub-grid TKE (tracers of the GFS state) move with the region
category       the largest-overlap donor (integer arrays: cloud base and top indices, the PBL top, flags)
area mean      area overlap (every other column array: fluxes, accumulations, 2 m diagnostics)
unset slots    a column array that holds an unset slot anywhere (a value that is not finite, or the fill
               value a surface-type field keeps where that surface type is absent: 9.97e36, 9.99e20) is
               never averaged: every new cell takes it from its coherent surface donor, as the surface row
shared         the first owner class's value (arrays without a column axis, equal in every class)
class          the new class's own value (anything that depends on the class's columns or step: its
               column counts, step length and radiation step count)
=============  ========================================================================================

The host's step counter is the new class's step at the move's time, as the seam's own is.

A surface-type field (``..._over_land``, ``..._over_water``, ``..._over_ice``, the Noah-MP drag coefficients)
belongs to the surface row by name, and any other field with unset slots joins it (above).

The surface donor of a column must also hold the GFS host's own surface type of the new cell (``sea_land_ice_mask``:
land, open water or sea ice; and land ice, a land column of the land-ice vegetation type, which runs Noah-MP's
glacier branch). Where the MPAS-role donor does not, the largest overlapping old cell that does is taken. Where none
lies under the new cell, open water takes the nearest that does and land or sea ice the member's own start; the receipt
counts each.

THE BREAKAGE THIS PREVENTS (surface types and unset slots; 4 Dec 2026, 60 km with a 15 km moving region, GFS
3 Dec 00Z): the first move averaged 52 fields holding fill values as area means, so a coastal or ice-edge cell that
overlapped one old cell of each type took half of the 9.97e36 fill as its friction velocity, drag coefficients and
humidity over land, water or ice; 13 columns of the middle class gave NaN in every tendency eight steps later.

THE BREAKAGE THIS PREVENTS: the move copied the first old class's whole GFS host state into every new class (it
rode in the seam's scalars), so the new host was restored from another mesh's columns: it stopped on "gfs_v17_host
restart shape (N, L) != live (M, L)", or with an equal count ran every column on another cell's soil, ocean and
ozone.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence

import numpy as np

KEY = "gfs_v17_host"

#: Fixed by the place: the new member's own start holds them for its own cells.
GEOGRAPHY = frozenset((
    "latitude", "longitude", "latitude_in_degree", "longitude_in_degree", "sine_of_latitude", "cosine_of_latitude",
    "cell_area", "characteristic_grid_lengthscale", "height_above_mean_sea_level",
    "unfiltered_height_above_mean_sea_level", "area_type", "sea_land_ice_mask", "sea_land_ice_mask_cice",
    "land_area_fraction", "land_area_fraction_for_microphysics", "lake_area_fraction", "lake_depth",
    "sea_area_fraction", "soil_type_classification", "soil_type_classification_save",
    "vegetation_type_classification", "vegetation_type_classification_save", "surface_slope_classification",
    "surface_slope_classification_save", "soil_color_classification", "soil_color_classification_save",
    "max_vegetation_area_fraction", "min_vegetation_area_fraction", "vegetation_area_fraction",
    "upper_bound_of_max_albedo_assuming_deep_snow", "deep_soil_temperature",
    "volume_fraction_of_condensed_water_in_soil_at_wilting_point", "threshold_volume_fraction_of_condensed_water_in_soil",
    "flag_for_using_lake_model", "flag_for_cice", "flag_nonzero_land_surface_fraction",
    "flag_nonzero_lake_surface_fraction", "random_number", "map_of_block_column_number_to_global_i_index",
    "map_of_block_column_number_to_global_j_index", "grid_size_related_coefficient_used_in_scale_sensitive_schemes",
    "grid_size_related_coefficient_used_in_scale_sensitive_schemes_complement",
    "grid_sensitive_critical_cloud_top_entrainment_instability_criteria", "surface_roughness_length_from_wave_model",
))
#: Name parts of the same row: the drag's sub-grid orography statistics and the forcing-data interpolation.
GEOGRAPHY_PARTS = ("subgrid_orography", "latitude_index", "latitude_interpolation_weight", "forcing_data",
                   "aerosol_tracers_MG", "aerosol_number_concentration")

#: The coherent column state of the surface: Noah-MP, the NSST profile, sea ice, snow, the tile skins and roughness.
SURFACE = frozenset((
    # Noah-MP
    "air_temperature_in_canopy", "air_vapor_pressure_in_canopy", "canopy_intercepted_ice_mass",
    "canopy_intercepted_liquid_water", "canopy_temperature", "canopy_water_amount",
    "depth_from_snow_surface_at_bottom_interface", "dimensionless_age_of_surface_snow",
    "fast_soil_pool_mass_content_of_carbon", "slow_soil_pool_mass_content_of_carbon", "fine_root_mass_content",
    "leaf_mass_content", "stem_mass_content", "wood_mass_content", "ground_temperature", "leaf_area_index",
    "stem_area_index", "lwe_thickness_of_ice_in_surface_snow", "lwe_thickness_of_liquid_water_in_surface_snow",
    "number_of_snow_layers", "normalized_soil_wetness", "snow_mass_on_previous_timestep", "soil_moisture_content",
    "soil_temperature", "surface_albedo_assuming_deep_snow_on_previous_timestep", "temperature_in_surface_snow",
    "total_water_storage_in_aquifer", "volume_fraction_of_condensed_water_in_soil",
    "volume_fraction_of_unfrozen_water_in_soil", "volumetric_equilibrium_soil_moisture",
    "volumetric_soil_moisture_between_soil_bottom_and_water_table", "water_storage_in_aquifer",
    "water_storage_in_aquifer_and_saturated_soil", "water_storage_in_lake", "water_table_depth",
    "water_table_recharge_assuming_deep", "water_table_recharge_assuming_shallow", "wet_canopy_area_fraction",
    "surface_snow_area_fraction", "surface_snow_area_fraction_over_land", "surface_snow_area_fraction_over_ice",
    "surface_snow_thickness_water_equivalent_over_land", "surface_snow_thickness_water_equivalent_over_ice",
    "water_equivalent_accumulated_snow_depth_over_land", "water_equivalent_accumulated_snow_depth_over_ice",
    "lwe_surface_snow", "lwe_thickness_of_surface_snow_amount",
    # NSST
    "reference_sea_surface_temperature", "sea_surface_temperature", "surface_skin_temperature_for_nsst",
    "diurnal_thermocline_layer_thickness", "heat_content_in_diurnal_thermocline",
    "molecular_sublayer_temperature_correction_in_sea_water", "molecular_sublayer_thickness_in_sea_water",
    "coefficient_c_0", "coefficient_c_d", "coefficient_w_0", "coefficient_w_d",
    "control_for_diurnal_thermocline_calculation", "free_convection_layer_thickness_in_sea_water",
    "derivative_of_diurnal_thermocline_layer_thickness_wrt_surface_skin_temperature",
    "derivative_of_heat_content_in_diurnal_thermocline_wrt_surface_skin_temperature",
    "sea_water_salinity_in_diurnal_thermocline", "x_current_in_diurnal_thermocline",
    "y_current_in_diurnal_thermocline", "mean_change_over_depth_in_sea_water_temperature",
    "ocean_mixed_layer_thickness", "x_ocean_current", "y_ocean_current",
    # sea ice
    "sea_ice_area_fraction_of_sea_area_fraction", "sea_ice_thickness", "temperature_in_ice_layer",
    "flag_nonzero_sea_ice_surface_fraction", "flag_nonzero_wet_surface_fraction",
    # every surface type's skin and roughness
    "surface_skin_temperature", "surface_skin_temperature_over_land", "surface_skin_temperature_over_water",
    "surface_skin_temperature_over_ice", "surface_skin_temperature_after_iteration_over_land",
    "surface_skin_temperature_after_iteration_over_water", "surface_skin_temperature_after_iteration_over_ice",
    "surface_roughness_length", "surface_roughness_length_over_land", "surface_roughness_length_over_water",
    "surface_roughness_length_over_ice", "surface_longwave_emissivity_over_land",
    "surface_longwave_emissivity_over_ice", "surface_longwave_emissivity_over_water",
))
#: Name parts of the surface row: fields that hold a value only where their own surface type is present.
SURFACE_PARTS = ("_over_land", "_over_water", "_over_ice", "_for_noahmp", "_in_canopy")
#: Open water's temperatures, long names and surface-table names: they stand on the member's own reference temperature
#: (:func:`settle_water`). The warm layer and cool skin of the NSST profile are departures from it and move as they are.
WATER_REFERENCE = "reference_sea_surface_temperature"
WATER_TEMPERATURES = (
    WATER_REFERENCE, "sea_surface_temperature", "surface_skin_temperature", "surface_skin_temperature_for_nsst",
    "surface_skin_temperature_over_water", "surface_skin_temperature_after_iteration_over_water")
WATER_TEMPERATURE_ROWS = ("tsfc", "tsfco", "tsfc_wat", "tsurf_wat")
#: Land's skin temperature, long names and surface-table names, and its snow (kg m-2): the skin after a move is the area
#: mean over the old land cells of the donor's kind (woof.hex.moving_physics.mean_over_like).
LAND_SKIN = ("surface_skin_temperature", "surface_skin_temperature_over_land",
             "surface_skin_temperature_after_iteration_over_land")
LAND_SKIN_ROWS = ("tsfc", "tsfcl", "tsurf_lnd")
SNOW = ("lwe_thickness_of_surface_snow_amount", "weasd")
#: A value at or above this magnitude is an unset slot (the netCDF fill 9.97e36, the GFS host's 9.99e20), never data.
UNSET_MAGNITUDE = 1.0e15
#: The GFS host's own surface type of a column (0 open water, 1 land, 2 sea ice): the array, else the pool's row.
SURFACE_TYPE = ("sea_land_ice_mask", "slmsk")
#: The GFS host's vegetation type (long name, surface-table name). A land column of the land-ice type runs Noah-MP's
#: glacier branch, any other land column its soil branch, so the two are different surface types for the donor.
VEGETATION_TYPE = ("vegetation_type_classification", "vegtype")
#: GFS v17's land-ice vegetation type: IGBP-modified MODIS (ivegsrc 1), noahmp_tables' isice_table.
GFS_LAND_ICE_VEGTYPE = 15
#: surface_type's code for land ice (sea_land_ice_mask 1 with the land-ice vegetation type); 0, 1 and 2 are the mask's.
LAND_ICE = 3

#: The binary32 pool keeps its aliased surface fields as rows of one buffer (woof.core.gfs_surface.FIELDS).
SURFACE_ROWS = {
    "geography": frozenset(("garea", "landfrac", "lakefrac", "oceanfrac", "vegtype", "vegtype_save", "shdmax",
                            "slmsk", "islmsk", "islmsk_cice", "flag_cice", "frland", "z0rl_wav", "dry", "wet", "icy",
                            "vfrac", "sigmaf", "zvfun")),
    "surface": frozenset(("tsfc", "tsfco", "tsfcl", "tisfc", "tsfc_wat", "tsurf_wat", "tsurf_lnd", "tsurf_ice",
                          "zorl", "zorlo", "zorll", "zorli", "hice", "cice", "tiice1", "tiice2", "weasd", "weasd_lnd",
                          "weasd_ice", "snowd", "snowd_lnd", "snowd_ice", "usfco", "vsfco", "semis_wat",
                          "semis_lnd", "semis_ice")),
    "category": frozenset(("flag_iter", "flag_guess", "flag_lakefreeze")),
}
#: Scalars and arrays that depend on the class's own columns or step, beyond those that differ between old classes.
CLASS_SCALARS = frozenset((
    "horizontal_dimension", "horizontal_loop_extent", "number_of_points_in_x_direction_for_this_MPI_rank",
    "number_of_x_points_for_current_cubed_sphere_tile", "timestep_for_physics", "timestep_for_dynamics",
    "number_of_timesteps_between_shortwave_radiation_calls",
    "number_of_timesteps_between_longwave_radiation_calls",
))
ROWS = ("geography", "surface", "atmosphere", "category", "area mean")


def row_of(name: str, value: np.ndarray, nlev: int) -> str:
    """The table row a column array of the GFS host belongs to (column on the last axis)."""
    if name in GEOGRAPHY or any(part in name for part in GEOGRAPHY_PARTS):
        return "geography"
    if name in SURFACE or any(part in name for part in SURFACE_PARTS):
        return "surface"
    if np.issubdtype(value.dtype, np.integer) or value.dtype == np.bool_:
        return "category"
    if value.ndim >= 2 and value.shape[-2] in (nlev, nlev + 1):
        return "atmosphere"
    return "area mean"


def has_unset(values: np.ndarray) -> bool:
    """True when a float array holds an unset slot: a value that is not finite, or a fill value."""
    values = np.asarray(values)
    if values.dtype.kind != "f":
        return False
    finite = np.isfinite(values)
    return bool((~finite).any() or (np.abs(values[finite]) >= UNSET_MAGNITUDE).any())


def _host_field(state: Mapping[str, Any], names: tuple[str, str]) -> np.ndarray | None:
    """One column field of a GFS host export, by its long name in the arrays or its name in the surface table."""
    arrays = state.get("arrays") or {}
    if names[0] in arrays:
        return np.asarray(arrays[names[0]], dtype=np.float64)
    if state.get("surface") is not None:
        from woof.core import gfs_surface as _gs
        if names[1] in _gs.FIELDS:
            return np.asarray(state["surface"])[list(_gs.FIELDS).index(names[1])].astype(np.float64)
    return None


def surface_type(state: Mapping[str, Any]) -> np.ndarray | None:
    """The GFS host's own surface type per column: open water 0, land 1, sea ice 2 (sea_land_ice_mask, rounded) and
    land ice 3 (land of the land-ice vegetation type); None when the export holds no mask.

    THE BREAKAGE LAND ICE PREVENTS (18 Dec 2026, gfs_v17, 15 km region in a 60 km globe, GFS 3 Dec 2026 00Z, the first
    move at 1800 s): at the ice-sheet and glacier edges of Greenland, Baffin Island and the Coast Mountains, MPAS's
    static calls a cell land ice where the GFS start does not (vegetation 1, 7, 18 or 19 on soil 3 or 6). The donor
    that holds the MPAS roles was then a GFS land-ice column: soil water 1.0, all of it frozen, at 263 K. Noah-MP's soil
    branch on that state gave non-finite soil water in 13 columns of the middle class in its first step after the move,
    and the dynamics refused with 657,580 non-finite densities one coarse step later."""
    kind = _host_field(state, SURFACE_TYPE)
    if kind is None:
        return None
    kind = np.rint(kind).astype(np.int64)
    vegetation = _host_field(state, VEGETATION_TYPE)
    if vegetation is not None:
        kind = np.where((kind == 1) & (np.rint(vegetation).astype(np.int64) == GFS_LAND_ICE_VEGTYPE), LAND_ICE, kind)
    return kind


def unit_cells(mesh: Any) -> np.ndarray | None:
    """The mesh's cell centres as unit vectors (cells, 3), or None when the mesh carries no xCell/yCell/zCell."""
    arrays = getattr(mesh, "arrays", None) or {}
    if not all(key in arrays for key in ("xCell", "yCell", "zCell")):
        return None
    xyz = np.stack([np.asarray(arrays[key], dtype=np.float64) for key in ("xCell", "yCell", "zCell")], axis=-1)
    return xyz / np.linalg.norm(xyz, axis=-1, keepdims=True)


def match_surface_type(donors: np.ndarray, columns: np.ndarray, target_type: np.ndarray | None,
                       source_type: np.ndarray | None, overlap: Any, *, source_xyz: np.ndarray | None = None,
                       target_xyz: np.ndarray | None = None, radius_m: float = 6371229.0,
                       trees: dict | None = None) -> tuple[np.ndarray, dict]:
    """Surface donors whose GFS surface type is the new cell's: where the given donor's is not, the largest
    overlapping old cell of the new cell's type; where no overlapping old cell holds that type, the nearest old cell
    that does (great circle), as woof.hex.moving_physics.land_state_donors falls back for the MPAS roles.
    Returns (donors, counts).

    THE BREAKAGE THE NEAREST DONOR PREVENTS (18 Dec 2026: gfs_v17, 15 km region in a 60 km globe, GFS 3 Dec 2026 00Z,
    the first move at 1800 s): 112 new cells had no overlapping old cell of their own GFS surface type (land cells at
    islands and coasts over old water cells, water over old land, sea ice over old water). Their whole surface state
    came from a column of another type: a land column read Noah-MP soil at 0 K with no soil water from an open-water
    donor. 300 s after the move the dynamics refused with 657,580 non-finite density values."""
    donors = np.array(donors, dtype=np.int64, copy=True)
    counts = {"checked": 0, "replaced": 0, "nearest": 0, "nearest_distance_max_km": 0.0, "unmatched": 0}
    if target_type is None or source_type is None:
        return donors, counts
    counts["checked"] = int(donors.size)
    wrong = np.flatnonzero(source_type[donors] != target_type)
    matrix = overlap if getattr(overlap, "format", None) == "csr" else overlap.tocsr()
    trees = {} if trees is None else trees
    for column in wrong:
        row = int(columns[column])
        start, end = int(matrix.indptr[row]), int(matrix.indptr[row + 1])
        candidates = np.asarray(matrix.indices[start:end], dtype=np.int64)
        same = np.flatnonzero(source_type[candidates] == target_type[column])
        if same.size:
            data = np.asarray(matrix.data[start:end])
            donors[column] = candidates[same[np.argmax(data[same])]]
            counts["replaced"] += 1
            continue
        kind = int(target_type[column])
        if source_xyz is not None and target_xyz is not None:
            if kind not in trees:
                from scipy.spatial import cKDTree
                available = np.flatnonzero(source_type == kind)
                trees[kind] = (available, cKDTree(source_xyz[available]) if available.size else None)
            available, tree = trees[kind]
            if tree is not None:
                chord, index = tree.query(target_xyz[row])
                donors[column] = available[int(index)]
                counts["nearest"] += 1
                counts["nearest_distance_max_km"] = max(
                    counts["nearest_distance_max_km"], float(2 * np.arcsin(min(chord / 2, 1)) * radius_m / 1000))
                continue
        counts["unmatched"] += 1
    return donors, counts


def _vertical(values: np.ndarray, weights: Any, nlev: int) -> np.ndarray:
    """Height-interpolated area overlap of (..., level or interface, cells), one plane at a time."""
    layer = getattr(weights, "layer_intensive", None)
    interface = getattr(weights, "interface_intensive", None)
    flat = values.reshape(-1, values.shape[-2], values.shape[-1])
    out = []
    for plane in flat:
        if plane.shape[0] == nlev + 1 and interface is not None:
            out.append(interface(plane))
        elif layer is not None:
            out.append(layer(plane))
        else:
            out.append(weights.intensive(plane))
    mapped = np.stack(out, axis=0)
    return mapped.reshape((*values.shape[:-1], mapped.shape[-1])).astype(values.dtype)


def _target_columns(layout: Any, ncol: int, garbage_donor: int | None) -> np.ndarray:
    """The global cell of each of the new class's ``ncol`` host columns (a limited-area class ends with native's
    garbage column, a copy of its donor cell)."""
    ids = np.asarray(layout.cell_l2g, dtype=np.int64)
    if ncol == ids.size + 1:
        where = np.flatnonzero(ids == garbage_donor) if garbage_donor is not None else np.array([], np.int64)
        return np.append(ids, ids[where[0]] if where.size == 1 else ids[-1])
    if ncol != ids.size:
        raise ValueError(f"gfs_v17 moving remap: the new class host holds {ncol} columns, its layout {ids.size}")
    return ids


def settle_water(state: dict, fresh: Mapping[str, Any], old_reference: np.ndarray | None) -> int:
    """Open water on the new member's own reference temperature, with its donor's departures (warm layer, cool skin).

    ``old_reference`` is the donor column's reference temperature. Without the NSST scheme the reference is the sea
    surface temperature itself. Returns the number of columns moved by more than 0.1 K.

    THE BREAKAGE THIS PREVENTS: the reference temperature of the GFS ocean skin does not change in a forecast, and a
    move gave each new water cell its donor's for the rest of the run: with a 12 km region off Cape Hatteras in a 60 km
    globe (GFS 15 Dec 2026 00Z) up to 5 K away in the region, and 783 of the globe's water cells more than 1 K away."""
    own, kind = _water_reference(fresh), surface_type(fresh)
    if own is None or old_reference is None or kind is None:
        return 0
    held = (own > 100.0) & (own < 400.0) & (old_reference > 100.0) & (old_reference < 400.0)
    shift = np.where((kind == 0) & held, own - old_reference, 0.0)

    def moved(values: np.ndarray) -> np.ndarray:
        words = np.asarray(values, dtype=np.float64)
        return np.where((words > 100.0) & (words < 400.0), words + shift, words).astype(np.asarray(values).dtype)

    for name in WATER_TEMPERATURES:
        if name in state["arrays"] and np.shape(state["arrays"][name])[-1:] == shift.shape:
            state["arrays"][name] = moved(state["arrays"][name])
    if state.get("surface") is not None:
        from woof.core import gfs_surface as _gs
        for index, name in enumerate(_gs.FIELDS):
            if name in WATER_TEMPERATURE_ROWS:
                state["surface"][index] = moved(state["surface"][index])
    return int(np.count_nonzero(np.abs(shift) > 0.1))


def _water_reference(state: Mapping[str, Any]) -> np.ndarray | None:
    """The reference temperature of an export's water columns; without an NSST profile, its sea surface temperature."""
    value = (state.get("arrays") or {}).get(WATER_REFERENCE)
    if value is not None and np.any(np.asarray(value) > 100.0):
        return np.asarray(value, dtype=np.float64).reshape(-1)
    value = _host_field(state, ("sea_surface_temperature", "tsfco"))
    return None if value is None else value.reshape(-1)


def carry(sources: Sequence[Mapping[str, Any]], fresh: Mapping[str, Any], *, payload_layouts: Sequence[Any],
          weights: Any, layout: Any, donors: np.ndarray, step: int, garbage_donor: int | None = None,
          cache: dict | None = None, source_mesh: Any = None, target_mesh: Any = None,
          ocean_evolves: bool = False) -> tuple[dict, dict]:
    """The new class host's state: ``fresh`` (the new host's own export, from its member's start) with every
    carried field mapped from the old classes' exports ``sources`` by its table row. ``donors`` are the surface
    donors (global old cells) of the new class's local cells (``land_state_donors``). Open water then stands on the
    new member's own reference temperature (:func:`settle_water`), unless an ocean service moves it
    (``ocean_evolves``). Returns (state, receipt)."""
    from .moving_physics import (donors_from_elsewhere, dry_land_kind, gather_owner_columns, largest_donors,
                                 mean_over_like)

    if cache is None:
        cache = {}
    n_source = len(weights.source_area)
    schema = fresh.get("schema")
    if any(source.get("schema") != schema for source in sources):
        raise ValueError("gfs_v17 moving remap: the old classes and the new class run different GFS hosts "
                         f"({sorted({str(s.get('schema')) for s in sources})} against {schema})")
    nlev = int(fresh["nlev"])
    ncol = int(fresh["ncol"])
    columns = _target_columns(layout, ncol, garbage_donor)
    local = np.asarray(layout.cell_l2g, dtype=np.int64)
    surface_donors = np.asarray(donors, dtype=np.int64)
    if ncol == local.size + 1:
        surface_donors = np.append(surface_donors, surface_donors[np.flatnonzero(local == columns[-1])[0]])
    largest = cache.get("largest")
    if largest is None:
        largest = cache["largest"] = largest_donors(weights)

    def gathered(get):
        return gather_owner_columns([get(source) for source in sources], payload_layouts, n_source)[0]

    # The surface donor must hold the new cell's own GFS surface type (land, open water, sea ice).
    old_type = None
    if all(surface_type(source) is not None for source in sources):
        old_type = gathered(lambda source: surface_type(source)).reshape(-1)
    if "unit_cells" not in cache:
        cache["unit_cells"] = (unit_cells(source_mesh), unit_cells(target_mesh))
    source_xyz, target_xyz = cache["unit_cells"]
    radius = float(((getattr(source_mesh, "attrs", None) or {}).get("sphere_radius")) or 6371229.0)
    new_type = surface_type(fresh)
    surface_donors, type_counts = match_surface_type(surface_donors, columns, new_type, old_type,
                                                     weights.overlap, source_xyz=source_xyz, target_xyz=target_xyz,
                                                     radius_m=radius, trees=cache.setdefault("type_trees", {}))
    # Land or sea ice with nothing of its kind under it is the member's own: the start holds Noah-MP's cold start, the
    # ice and the snow.  THE BREAKAGE THIS PREVENTS (240 km globe, 15 Jan 2026): the nearest old column of its type gave
    # them, up to 3,349 km away.
    alone = np.zeros(ncol, dtype=bool)
    if new_type is not None:
        alone = donors_from_elsewhere(weights, surface_donors, columns)
        if old_type is not None:
            alone |= old_type[surface_donors] != new_type      # no old column of its type anywhere
        alone &= new_type != 0
    type_counts["columns_from_the_start"] = int(alone.sum())

    unmixed = []

    def whole_map(row: str, name: str, whole: np.ndarray) -> np.ndarray:
        """Map a gathered old field onto every new cell (rows other than the surface row)."""
        if row == "category":
            return whole[..., largest]
        if row == "atmosphere":
            return _vertical(whole, weights, nlev)
        return weights.intensive(whole).astype(whole.dtype)

    state = deepcopy({k: v for k, v in fresh.items() if k not in ("arrays", "surface", "olr")})
    state["arrays"] = dict(fresh["arrays"])
    counts = {row: 0 for row in ROWS + ("shared", "class")}
    for name, value in fresh["arrays"].items():
        value = np.asarray(value)
        olds = [np.asarray(source["arrays"].get(name)) if name in source["arrays"] else None for source in sources]
        if any(old is None for old in olds):
            raise ValueError(f"gfs_v17 moving remap: old class state lacks {name!r}")
        if value.ndim == 0 or value.shape[-1] != ncol:
            same = all(old.shape == olds[0].shape and np.array_equal(old, olds[0]) for old in olds)
            if same and olds[0].shape == value.shape:
                state["arrays"][name] = olds[0].copy()
                counts["shared"] += 1
            else:
                counts["class"] += 1
            continue
        row = own_row = row_of(name, value, nlev)
        if row == "geography":
            counts[row] += 1
            continue
        cached = cache.setdefault("arrays", {})
        unset = cache.setdefault("unset", {})
        if row not in ("surface", "category") and name not in unset:
            unset[name] = any(has_unset(old) for old in olds)
        if unset.get(name):
            row = "surface"          # an unset slot is never averaged: the coherent surface donor's column
            unmixed.append(name)
        counts[row] += 1
        if row != "surface" and name in cached:
            whole = cached[name]
        else:
            whole = gathered(lambda source, name=name: np.asarray(source["arrays"][name]))
            if row != "surface":
                whole = cached[name] = whole_map(row, name, whole)
        out = whole[..., surface_donors] if row == "surface" else whole[..., columns]
        if out.shape != value.shape:
            raise ValueError(f"gfs_v17 moving remap: {name} maps to {out.shape}, the new host holds {value.shape}")
        state["arrays"][name] = np.ascontiguousarray(out.astype(value.dtype, copy=False))
        if own_row == "surface" and alone.any():
            state["arrays"][name] = np.where(alone, value, state["arrays"][name])
    if fresh.get("surface") is not None:
        from woof.core import gfs_surface as _gs
        table = np.array(fresh["surface"], copy=True)
        old = gathered(lambda source: np.asarray(source["surface"]))
        for index, name in enumerate(_gs.FIELDS):
            row = own_row = next((r for r, names in SURFACE_ROWS.items() if name in names), "area mean")
            if row == "geography":
                counts[row] += 1
                continue
            plane = old[index]
            if row != "surface" and has_unset(plane):
                row = "surface"
                unmixed.append(f"surface:{name}")
            counts[row] += 1
            table[index] = (plane[surface_donors] if row == "surface"
                            else whole_map(row, f"surface:{name}", plane)[columns])
            if own_row == "surface":
                table[index][alone] = np.asarray(fresh["surface"])[index][alone]
        state["surface"] = table
    land_means = 0
    if old_type is not None and new_type is not None and all(_host_field(source, SNOW) is not None for source in sources):
        land = lambda kind: np.isin(kind, (1, LAND_ICE))
        snow = gathered(lambda source: _host_field(source, SNOW)).reshape(-1)
        kind = dry_land_kind(land(old_type), snow, old_type == LAND_ICE)
        new_kind = np.where(land(new_type) & ~alone, kind[surface_donors], 0)
        mean = mean_over_like(weights.overlap.tocsr()[columns], kind, new_kind)
        for name in LAND_SKIN:
            if name in state["arrays"] and np.shape(state["arrays"][name]) == (ncol,):
                held, whole = state["arrays"][name], gathered(lambda source: np.asarray(source["arrays"][name]))
                state["arrays"][name] = mean(whole.reshape(-1), held).astype(held.dtype)
        if state.get("surface") is not None:
            for index, name in enumerate(_gs.FIELDS):
                if name in LAND_SKIN_ROWS:
                    state["surface"][index] = mean(old[index], state["surface"][index])
        land_means = int((new_kind > 0).sum())
    references = [_water_reference(source) for source in sources]
    settled = 0
    if not ocean_evolves and all(value is not None for value in references):
        by_source = {id(source): value for source, value in zip(sources, references)}
        old_reference = gathered(lambda source: by_source[id(source)]).reshape(-1)
        settled = settle_water(state, fresh, old_reference[surface_donors])
    if fresh.get("olr") is not None and all(source.get("olr") is not None for source in sources):
        olr = gathered(lambda source: np.asarray(source["olr"]))
        state["olr"] = np.ascontiguousarray(whole_map("area mean", "olr", olr)[..., columns])
    else:
        state["olr"] = fresh.get("olr")
    # Scalars: the old classes' shared value (the run's clock, its switches), the new class's own where the old
    # classes differ from one another or the value counts the class's columns or step.
    scalars = dict(fresh.get("scalars") or {})
    for key in scalars:
        olds = [(source.get("scalars") or {}).get(key) for source in sources]
        if key in CLASS_SCALARS:
            continue
        if all(_equal(old, olds[0]) for old in olds):
            scalars[key] = deepcopy(olds[0])
    state["scalars"] = scalars
    state["kdt"] = int(step)
    state["radiation_ran"] = bool(sources[0].get("radiation_ran", False))
    state["views"] = list(fresh.get("views") or sources[0].get("views") or ())
    receipt = {"rows": counts, "columns": ncol, "kdt": int(step), "schema": schema,
               "surface_donor_for_unset_slots": sorted(set(unmixed)),
               "surface_type_donors": type_counts, "water_columns_settled": settled, "land_skin_means": land_means,
               "surface_donor": "woof.hex.moving_physics.land_state_donors (role-matched coherent column), "
                                "then the GFS surface type (sea_land_ice_mask): the largest overlapping old cell "
                                "of that type, else the member's own start (open water: the nearest)"}
    return state, receipt


def _equal(a: Any, b: Any) -> bool:
    try:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return np.array_equal(np.asarray(a), np.asarray(b))
        return bool(a == b)
    except Exception:  # noqa: BLE001 - incomparable values are not equal
        return False


def new_class_host(backend: Any) -> Any:
    """Build the new class's GFS host from its member's start (the suite builds it lazily at its first step; the
    remap needs its geography now) and return its export. None when the backend does not run the gfs_v17 group."""
    seam = getattr(backend, "_seam", None)
    if seam is None or not getattr(seam, "_gfs_group", False):
        return None
    return build_host(seam).export_state()


def build_host(seam: Any) -> Any:
    """The seam's GFS host, built as the suite builds it at its first step when there is none yet."""
    if getattr(seam, "_gfs_host", None) is None:
        from woof import numerics
        from woof.core.gfs_v17_pool_f32 import fp32_pool_enabled

        if fp32_pool_enabled(numerics.mode()):
            from woof.core.gfs_v17_pool_f32 import GfsV17HostF32 as Host
        else:
            from woof.core.gfs_v17_host import GfsV17Host as Host
        seam._gfs_host = Host(ncol=seam._ncol, nlev=seam._nz, dt=seam._dt, numerics=numerics.mode(),
                              **seam._gfs_args)
    return seam._gfs_host
