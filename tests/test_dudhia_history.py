"""Dudhia returns the angle used by its shortwave call even without SWUPT."""
import pytest

from woof.config import RunConfig
from woof.core.preflight import physics_field_names_2d
from woof.core.physics_inventory import radiation_boundary_flux_names


@pytest.mark.parametrize("lw,sw,land", [(1, 1, 2), (0, 1, 2), (0, 1, 3)])
def test_dudhia_prices_one_held_coszen_without_boundary_fluxes(lw, sw, land):
    cfg = RunConfig(nx=8, ny=8, nz=10, dx=3000., dy=3000., ztop=10000.,
                    dt=10., run_seconds=20., ra_lw_physics=lw, ra_sw_physics=sw,
                    sf_surface_physics=land)
    assert not radiation_boundary_flux_names(cfg)
    assert physics_field_names_2d(cfg).count("coszen") == 1


@pytest.mark.parametrize("lw,sw,expected", [(0, 0, 0), (1, 0, 0), (4, 4, 1)])
def test_other_radiation_inventories_unchanged(lw, sw, expected):
    cfg = RunConfig(nx=8, ny=8, nz=10, dx=3000., dy=3000., ztop=10000.,
                    dt=10., run_seconds=20., ra_lw_physics=lw, ra_sw_physics=sw,
                    sf_surface_physics=2)
    assert physics_field_names_2d(cfg).count("coszen") == expected
