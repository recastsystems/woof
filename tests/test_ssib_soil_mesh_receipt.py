"""SSiB (``sf_surface_physics = 8``) prepares on a route that declares a soil mesh.

SSiB's registered ``soil_ingest`` geometry sets ``texture_downscale = false``,
so on any route that declares a soil-state source mesh (GFS, ERA5 and every
other gridded source at a finer target) the moisture reconstitution is
declined and its receipt still rides out.  The receipt's policy line read the
geometry's ``wrf_reference`` key, which the registered row does not have (its
WRF citation is ``wrf_source``, share/module_soil_pre.F), so preparation
stopped with ``KeyError: 'wrf_reference'`` before any SSiB forecast could
start from a gridded source.
"""
from __future__ import annotations

import numpy as np
import pytest

from woof.ingest.horiz import interpolate_era5_to_lambert
from woof.ingest.ruc_soil import preprocess_land_surface_soil
from woof.ingest.soil_downscale import SoilMeshPlan
from woof.physics_registry import column_surface_contract

from test_skin_temperature_other_surface import (
    _LATITUDE,
    _LONGITUDE,
    _NumpyBackend,
    _grid,
    _snapshot,
)

_TEMPERATURES = ("ST000007", "ST007028", "ST028100", "ST100289")
_MOISTURES = ("SM000007", "SM007028", "SM028100", "SM100289")


def _land_fields():
    """A 0.25 degree all-land source mapped onto the 3 km test grid."""
    shape = (_LATITUDE.size, _LONGITUDE.size)
    snapshot = _snapshot(np.ones(shape))
    fields = dict(snapshot.fields)
    for i, name in enumerate(_TEMPERATURES):
        fields[name] = np.full(shape, 290.0 - 1.5 * i)
    lon2, lat2 = np.meshgrid(_LONGITUDE, _LATITUDE)
    for i, name in enumerate(_MOISTURES):
        fields[name] = 0.18 + 0.02 * i + 0.01 * np.sin(lat2 + lon2)
    snapshot = type(snapshot)(
        valid_time=snapshot.valid_time, levels_hpa=snapshot.levels_hpa,
        latitude=snapshot.latitude, longitude=snapshot.longitude,
        fields=fields)
    grid = _grid()
    land = np.ones(grid.latlon_mass()[0].shape, dtype=bool)
    met = interpolate_era5_to_lambert(
        snapshot, grid, target_landmask=land, backend=_NumpyBackend())
    return met.fields, land


def _ssib(fields, land, **extra):
    return preprocess_land_surface_soil(
        fields, sf_surface_physics=8, num_soil_layers=3,
        soil_type=np.full(land.shape, 6.0),          # loam
        deep_soil_temperature=np.full(land.shape, 288.0),
        landmask=land.astype(np.float64), **extra)


def test_ssib_prepares_on_a_route_that_declares_a_soil_mesh():
    ingest = column_surface_contract(8)["soil_ingest"]
    assert ingest["texture_downscale"] is False
    fields, land = _land_fields()
    # The GFS 0.25 degree mesh measured against a 3 km target.
    mesh = SoilMeshPlan(0.25, 0.25, 0.027, 0.027)
    state = _ssib(fields, land, soil_mesh=mesh)
    receipt = state.soil_texture_downscale
    assert receipt["applied"] is False
    assert receipt["selected_geometry_policy"] == (
        "Noah texture buckets are not applied to the registered node state; "
        + ingest["wrf_source"])
    # The declined reconstitution leaves SSiB's node state exactly what a
    # route with no mesh prepares.
    plain = _ssib(fields, land)
    for name in ("soil_temperature", "soil_moisture", "liquid_moisture",
                 "deep_soil_temperature", "tsk"):
        np.testing.assert_array_equal(
            np.asarray(getattr(state, name)), np.asarray(getattr(plain, name)),
            err_msg=name)
    assert np.asarray(state.soil_moisture).shape[0] == len(ingest["depths_m"])
