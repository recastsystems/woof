"""hrrrv5 on a globe with coarse cells runs scale-aware Grell-Freitas in them, and no scheme in its fine ones.

THE BREAKAGE (0.7.13): the documented 96 to 3 km zoom globe ran NOAA's 3 km deck, which has no convection scheme, in every
cell, so its 10 to 96 km cells made no convective rain."""
from __future__ import annotations

import numpy as np
import pytest

OFF_BELOW = "config_hex_convection_off_below_m"


def _mesh(path, spacing_km, *, region=False):
    from netCDF4 import Dataset

    spacing = np.asarray(spacing_km, dtype=np.float64) / 6371.229
    area = spacing ** 2 * np.sqrt(3.0) / 2.0
    share = 4.0 * np.pi / area.sum()              # as many cells of each size as fill the unit sphere
    area = np.repeat(area, int(np.ceil(share)))
    with Dataset(path, "w") as grid:
        grid.sphere_radius = 1.0
        grid.createDimension("nCells", area.size)
        grid.createVariable("areaCell", "f8", ("nCells",))[:] = area
        grid.createVariable("dcEdge", "f8", ("nCells",))[:] = np.sqrt(area)
        if region:
            grid.createVariable("bdyMaskCell", "i4", ("nCells",))[:] = np.arange(area.size) % 8
    return path


def _config(grid, *flags):
    from woof.hex.cli import build_parser
    from woof.hex.mpasphys.forecast_v842 import native_route

    arguments = build_parser().parse_args(["forecast", "--init", "missing.nc", "--grid", str(grid),
                                           "--physics-suite=hrrrv5", *flags])
    arguments.init = None
    return native_route(arguments, default_mode="correct")[0]


@pytest.fixture(scope="module")
def zoom(tmp_path_factory):
    return _mesh(tmp_path_factory.mktemp("mesh") / "zoom.nc", [300.0, 960.0, 960.0, 960.0])


def test_the_coarse_cells_of_a_globe_convect_and_the_fine_ones_do_not(zoom, capsys):
    config = _config(zoom)
    assert config.selectors["convection"] == "cu_grell_freitas"
    assert config.options[OFF_BELOW] == 5000
    assert config.selectors["microphysics"] == "mp_tempo"
    assert "Grell-Freitas runs in the cells over 5 km" in capsys.readouterr().err


@pytest.mark.parametrize("flags,scheme", [
    (["--physics-mode=exact"], "off"), (["--physics=config_convection_scheme=off"], "off"),
    (["--convection=off"], "off"), (["--convection=ntiedtke"], "cu_ntiedtke")])
def test_noaas_own_run_and_a_named_scheme_are_kept(zoom, flags, scheme):
    config = _config(zoom, *flags)
    assert config.selectors["convection"] == scheme and OFF_BELOW not in config.options


def test_a_region_keeps_noaas_deck(tmp_path):
    config = _config(_mesh(tmp_path / "region.nc", [300.0, 960.0], region=True))
    assert config.selectors["convection"] == "off" and OFF_BELOW not in config.options


def test_the_widest_cell_is_read_from_a_grid_on_the_unit_sphere(zoom):
    from argparse import Namespace
    from woof.hex.mpasphys.forecast_v842 import globe_coarsest_dx_m

    assert globe_coarsest_dx_m(Namespace(init=None, grid=zoom, static=None)) == pytest.approx(960_000, rel=0.06)
    assert globe_coarsest_dx_m(Namespace(init=None, grid=None, static=None)) is None
