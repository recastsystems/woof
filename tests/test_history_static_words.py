"""Every run's files carry the fixed grid words WRF always writes (20 Dec 2026).

An ordinary run's wrfout had no soil layer depths, no vertical-grid numbers
beyond ZNU and ZNW and no directional map factors, so programs written for
WRF's files stopped on it. Only a run started from a WRF file wrote them.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.config import RunConfig
from woof.io.history_layout import (
    live_state_history_fields, metadata_history_fields, produced_history_shapes)

VERTICAL = ("FNM", "FNP", "RDNW", "RDN", "DNW", "DN", "C1H", "C2H", "C3H", "C4H",
            "C1F", "C2F", "C3F", "C4F", "CF1", "CF2", "CF3", "CFN", "CFN1")
GRID = ("MAPFAC_MX", "MAPFAC_MY", "MAPFAC_UX", "MAPFAC_UY", "MAPFAC_VX", "MAPFAC_VY",
        "MF_VX_INV", "CLAT", "RDX", "RDY", "RESM")
BASE = ("T00", "P00", "TLP", "TISO", "TLP_STRAT", "P_STRAT")


def _run(**changes):
    return RunConfig(**{**dict(nx=12, ny=9, nz=6, dx=3000., dy=3000., ztop=16000., dt=15., run_seconds=60.,
                               map_proj=1, moist=True, mp_physics=8, sf_surface_physics=2), **changes})


def _grid():
    from woof.static.lambert import LambertGrid
    return LambertGrid(41.5, -92.0, 41.5, 41.5, -92.0, 3000., 3000., e_we=13, e_sn=10)


@pytest.mark.parametrize("scheme,layers", [(2, 4), (4, 4), (3, 9), (1, 5)])
def test_every_start_writes_the_soil_layers_of_its_land_scheme(scheme, layers):
    run = _run(sf_surface_physics=scheme, num_soil_layers=layers)
    shapes = produced_history_shapes(run)
    assert set(VERTICAL + GRID + BASE + ("ZS", "DZS")) <= set(shapes)
    assert shapes["ZS"] == shapes["DZS"] == (layers,)
    assert shapes["C1H"] == (6,) and shapes["C1F"] == (7,) and shapes["CF1"] == ()
    assert shapes["MAPFAC_UX"] == (9, 13) and shapes["MF_VX_INV"] == (10, 12)
    static = {name: np.zeros((9, 12)) for name in ("HGT_M", "LANDMASK", "LU_INDEX")}
    fields = metadata_history_fields(_grid(), static, run)
    assert {name: np.shape(fields[name]) for name in fields} == {name: shapes[name] for name in fields}
    if scheme in (2, 4):
        np.testing.assert_allclose(fields["DZS"], (0.1, 0.3, 0.6, 1.0))
        np.testing.assert_allclose(fields["ZS"], (0.05, 0.25, 0.7, 1.5))
    elif scheme == 3:
        np.testing.assert_allclose(fields["ZS"], (0., .01, .04, .1, .3, .6, 1., 1.6, 3.))


def test_the_grid_words_are_the_model_s_own():
    static = {name: np.zeros((9, 12)) for name in ("HGT_M", "LANDMASK", "LU_INDEX")}
    grid, run = _grid(), _run()
    fields = metadata_history_fields(grid, static, run)
    for name in ("MAPFAC_MX", "MAPFAC_MY"):
        np.testing.assert_array_equal(fields[name], grid.mapfac_m())
    np.testing.assert_allclose(fields["MF_VX_INV"] * np.float32(grid.mapfac_v()), 1.0, rtol=2e-7)
    np.testing.assert_array_equal(fields["CLAT"], fields["XLAT"])
    assert float(fields["RDX"]) == np.float32(1. / 3000.) and float(fields["T00"]) == run.base_temp
    assert float(fields["RESM"]) == np.float32((1 - run.epssm) / (1 + run.epssm))


def test_the_vertical_numbers_come_from_the_state():
    words = {name.lower(): np.arange(3, dtype=np.float32) + n for n, name in enumerate(VERTICAL[:14])}
    state = SimpleNamespace(**words, cf1=np.float32(2.), cf2=np.float32(-1.5), cf3=np.float32(.5),
                            cfn=np.float32(1.5), cfn1=np.float32(-.5), znu=words["c1h"], znw=words["c1f"], p_top=5000.)
    fields = live_state_history_fields(state)
    for name in VERTICAL[:14]:
        assert fields[name] is words[name.lower()]
    assert [float(fields[n]) for n in VERTICAL[14:]] == [2., -1.5, .5, 1.5, -.5]
