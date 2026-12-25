"""A child made from a parent's history takes the parent's sea-ice thickness.

Breakage this prevents: the child left ICETHICK in the parent's file and started its ice 1 m thick.  Thin new ice (0.27 m
in Hudson Bay on 22 December 2025) then had a surface 1.5 K colder in the child than in the parent it came from.
"""
from datetime import datetime
import sys
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from conftest import requires_netcdf_bridge
from woof.offline_child import OfflineChildPlacement, ice_thickness_on_child
from test_downscale_cli import _add_parent_surface
from test_offline_child import _history

WHEN = datetime(2025, 12, 22, 12)
PLACE = OfflineChildPlacement(parent_nx=20, parent_ny=18, child_nx=12, child_ny=9, parent_grid_ratio=3,
                              i_parent_start=6, j_parent_start=6)


def _parent(path, *, thickness=True):
    """All sea: ice of 0.27 m west of column 8, open water east of it, where the history says 1 m."""
    _history(path, WHEN, ny=18, nx=20)
    _add_parent_surface(path, ny=18, nx=20)
    ice = np.zeros((18, 20), np.float32)
    ice[:, :8] = 0.9
    with netCDF4.Dataset(path, "a") as dataset:
        dataset["LU_INDEX"][:], dataset["LANDMASK"][:] = 17.0, 0.0
        if "HGT" not in dataset.variables:
            dataset.createVariable("HGT", "f4", ("Time", "south_north", "west_east"))[:] = 0.0
        for name, value in (("SEAICE", ice), ("ICETHICK", np.where(ice > 0, np.float32(0.27), np.float32(1.0)))):
            if name == "SEAICE" or thickness:
                dataset.createVariable(name, "f4", ("Time", "south_north", "west_east"))[:] = value[None]
    return path


def _derived(path):
    from woof.offline_child import derive_child_surface_from_parent
    return derive_child_surface_from_parent(path, placement=PLACE, num_soil_layers=4)


def _own_geography(path):
    from woof.offline_child_geography import surface_on_child_geography
    flat = np.zeros((9, 12), np.float32)
    static = {"LU_INDEX": flat + 17, "LANDMASK": flat, "SCT_DOM": flat + 14, "TMN": flat + 271,
              "GREENFRAC": np.zeros((12, 9, 12), np.float32)}
    geography = SimpleNamespace(fields=static, landuse_attrs=dict(
        MMINLU="MODIFIED_IGBP_MODIS_NOAH", ISWATER=17, ISLAKE=21, ISICE=15))
    return surface_on_child_geography(path, placement=PLACE, geography=geography, num_soil_layers=4, valid_time=WHEN,
                                      terrain_child=flat)


@requires_netcdf_bridge
@pytest.mark.parametrize("surface", (_derived, _own_geography))
def test_the_child_has_the_parents_thickness(tmp_path, surface):
    fields = surface(_parent(tmp_path / "wrfout_d01_2025-12-22_12_00_00")).fields
    ice, thick = fields["SEAICE"] > 0, fields["ICETHICK"]
    assert ice.any() and not ice.all()
    np.testing.assert_allclose(thick[ice], 0.27, rtol=1e-6)     # the pack's edge too: open water's 1 m is no ice
    assert (thick[~ice] == 0).all()                             # none: a cell that freezes later is not given one


@requires_netcdf_bridge
@pytest.mark.parametrize("surface", (_derived, _own_geography))
def test_a_history_without_a_thickness_is_read_as_before(tmp_path, surface):
    fields = surface(_parent(tmp_path / "wrfout_d01_2025-12-22_12_00_00", thickness=False)).fields
    assert "ICETHICK" not in fields and (fields["SEAICE"] > 0).any()


def test_the_physics_start_is_given_it(monkeypatch):
    from woof.config import RunConfig
    from woof.core import physics
    from woof.offline_child_run import _initialize_child_physics

    cfg = RunConfig(nx=4, ny=4, nz=2, dx=1000.0, dy=1000.0, ztop=1000.0, dt=1.0, run_seconds=30.0, ra_lw_physics=0,
                    ra_sw_physics=0)
    grid = np.ones((4, 4), dtype=np.float32)
    fields = {"LU_INDEX": grid * 17, "LANDMASK": grid * 0, "ISLTYP": grid * 14, "SNOW": grid * 0, "TSK": grid * 262,
              "TSLB": np.full((4, 4, 4), 268.0, np.float32), "SMOIS": np.ones((4, 4, 4), np.float32),
              "VEGFRA": grid * 0, "TMN": grid * 271, "SEAICE": grid, "ICETHICK": grid * np.float32(0.27)}
    seen = {}

    def attach(child, config, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(fields={})

    monkeypatch.setattr(physics, "initialize_physics", attach)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace())
    surface = SimpleNamespace(fields=fields, identity=dict(MMINLU="MODIFIED_IGBP_MODIS_NOAH", ISWATER=17, ISLAKE=21,
                                                           ISICE=15, ISOILWATER=14))
    _initialize_child_physics(None, cfg, SimpleNamespace(fields={"XLAT": grid * 58, "XLONG": grid * -85}), surface, WHEN)
    np.testing.assert_array_equal(seen["ice_thickness"], fields["ICETHICK"])


def test_no_ice_beside_a_column_gives_no_thickness():
    ice = np.array([[1.0, 0.0, 0.0]], np.float32)
    got = ice_thickness_on_child(np.array([[0.5, 1.0, 1.0]], np.float32), ice, lambda f: (f[:, :-1] + f[:, 1:]) / 2)
    np.testing.assert_array_equal(got, np.array([[0.5, 0.0]], np.float32))
