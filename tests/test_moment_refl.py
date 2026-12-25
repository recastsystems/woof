"""CAM 5.1, FAST_SBM, Eta Ferrier and MAD-WRF runs wrote no REFL_10CM (20 Dec 2026)."""
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

SCHEMES = (11, 30, 95, 96)
SHAPE = (3, 4, 5)


@pytest.fixture(autouse=True)
def _fast_numerics(monkeypatch):
    """The summed sizes are the fast numerics' field.  The battery runs strict numerics, where these schemes
    write WRF's zeros (tests/test_strict_numerics_wrf_defaults.py)."""
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", "fast")


def test_a_run_with_one_of_these_schemes_writes_reflectivity():
    from woof.core.physics_inventory import REFL_10CM_MICROPHYSICS, WRF_INACTIVE_REFL_MICROPHYSICS
    from woof.core.refl import SCHEME_NATIVE_REFL_10CM
    assert set(SCHEMES) <= set(REFL_10CM_MICROPHYSICS) and set(SCHEMES) <= set(SCHEME_NATIVE_REFL_10CM)
    assert {11, 95, 96} <= WRF_INACTIVE_REFL_MICROPHYSICS  # strict keeps WRF's zeros


def test_strict_history_keeps_wrf_s_list():
    import os, subprocess, sys
    code = "from woof.core.physics_inventory import REFL_10CM_MICROPHYSICS as r; print(sorted({11,30,95,96} & set(r)))"
    run = subprocess.run([sys.executable, "-c", code], env={**os.environ, "GPUWM_WRF_EXACT": "1"},
                         capture_output=True, text=True, check=True)
    assert run.stdout.strip() == "[]"


def _state(cp, kelvin, **fields):
    from woof.core import constants as c
    full = lambda value: cp.full(SHAPE, value, cp.float32)
    slots = {}
    state = SimpleNamespace(p=full(8.e4), thb=full(kelvin * (c.P0 / 8.e4) ** c.RCP), thp=full(0), alt=full(1.),
                            scratch=lambda shape, name: slots.setdefault(name, cp.zeros(shape, cp.float32)))
    for name, value in fields.items():
        setattr(state, name, full(value) if np.isscalar(value) else value)
    return state


def _dbz(state, mp):
    from woof.core.moment_refl import reflectivity
    return float(reflectivity(state, SimpleNamespace(mp_physics=mp))[1, 2, 3])


def _marshall_palmer(water, intercept, density=1000.):
    slope = (np.pi * density * intercept / water) ** .25
    melted = (density / 1000.) ** 2
    return 10 * np.log10(720 * intercept / slope ** 7 * 1e18 * melted)


@requires_gpu
def test_the_field_is_the_sixth_moment_of_each_scheme_s_particles():
    import cupy as cp
    warm, cold = 290., 260.
    # 1 g of rain per m3 on the 8e6 slope is 43 dBZ for every bulk scheme.
    rain = _marshall_palmer(1.e-3, 8.e6)
    number = 8.e6 / (np.pi * 1000 * 8.e6 / 1.e-3) ** .25
    assert _dbz(_state(cp, warm, qr=1.e-3, nr=number), 11) == pytest.approx(rain, abs=.02)
    assert _dbz(_state(cp, warm, qr=1.e-3, nr=0.), 11) == pytest.approx(rain, abs=.02)
    assert _dbz(_state(cp, warm, qr=1.e-3, qs=0., f_rimef_phy=1.), 95) == pytest.approx(rain, abs=.02)
    # Snow scatters as ice below freezing and as water above it.
    for mp, extra in ((11, {"ns": 5.e3}), (95, {"f_rimef_phy": 1.}), (96, {})):
        snow = _dbz(_state(cp, cold, qs=5.e-4, **extra), mp)
        assert 10 < snow < 35, (mp, snow)
        assert _dbz(_state(cp, 274.5, qs=5.e-4, **extra), mp) > _dbz(_state(cp, 272.5, qs=5.e-4, **extra), mp) + 5
    # MAD-WRF snow at WRF's single-moment slope and 100 kg m-3.
    want = _marshall_palmer(5.e-4, 2.e6 * np.exp(.12 * 13.15), 100.) + 10 * np.log10(.224)
    assert _dbz(_state(cp, cold, qs=5.e-4), 96) == pytest.approx(want, abs=.05)
    # Clear air is the common floor.
    for mp in SCHEMES:
        assert _dbz(_state(cp, warm, qr=0., qs=0., f_rimef_phy=1.), mp) == pytest.approx(-35)


@requires_gpu
def test_the_bins_are_summed_and_a_bulk_start_agrees_with_them():
    import cupy as cp
    from woof.core.fast_sbm_bulk_start import bins_from_bulk, mass_grid_kg
    mass = mass_grid_kg()
    bins = cp.zeros((142, *SHAPE), cp.float32)
    bins[20] = 1.e-3  # one size of rain drop
    diameter = np.cbrt(6 * mass[20] / (np.pi * 1000)) * 1000
    want = 10 * np.log10(1.e-3 / mass[20] * diameter ** 6)
    assert _dbz(_state(cp, 290., fast_sbm_bins=bins), 30) == pytest.approx(want, abs=.01)
    bins[86], bins[20] = 1.e-3, 0  # the same mass as graupel, below freezing
    assert _dbz(_state(cp, 260., fast_sbm_bins=bins), 30) == pytest.approx(want + 10 * np.log10(.224), abs=.01)
    # The analysis frame has bulk masses only; the bins the first step makes of them agree.
    bulk = dict(qc=0., qr=5.e-4, qi=0., qs=3.e-4, qg=4.e-4)
    empty = _dbz(_state(cp, 260., fast_sbm_bins=cp.zeros_like(bins), **bulk), 30)
    bins[:99] = bins_from_bulk(cp, {k: cp.full(SHAPE, v, cp.float32) for k, v in bulk.items()},
                               cp.ones(SHAPE, cp.float32), cp.ones(SHAPE[1:], cp.float32))
    assert empty == pytest.approx(_dbz(_state(cp, 260., fast_sbm_bins=bins, **bulk), 30), abs=1.5)


@requires_gpu
@pytest.mark.parametrize("scheme", (30, 95, 96, 7, 26, 27, 38, 50, 51, 52, 53, 56))
def test_whole_steps_write_the_radar_and_hail_fields(scheme):
    """The model's own step fills REFL_10CM and the hail sizes for each scheme that lacked one of them."""
    import cupy as cp
    from woof.core import dycore, hail
    from woof.core.refl import consume_refl_10cm
    from test_restart import _physics_state
    from woof.table_assets import TableAssetError
    state, cfg, _driver = _physics_state(
        cp, nx=16, ny=12, mp_physics=scheme, ra_physics=0, cu_physics=0, sf_sfclay_physics=0,
        sf_surface_physics=0, bl_pbl_physics=0, hailcast_opt=1)
    # Rain below and rimed ice above, as each scheme carries them.
    for name, value in (("qr", 2.e-3), ("nr", 5.e3), ("qs", 5.e-4), ("ns", 5.e3), ("qg", 3.e-3), ("ng", 1.e3),
                        ("qh", 2.e-3), ("nh", 50.), ("qi", 3.e-3), ("ni", 2.e3), ("qir", 2.9e-3), ("qib", 4.e-6),
                        ("qvolg", 6.e-6), ("vg", 6.e-6), ("qt", 5.e-3),
                        ("f_rain_phy", .8)):
        field = getattr(state, name, None)
        if field is not None:
            field[4:9] = cp.float32(value)
    try:
        dycore.step(state, cfg)
    except TableAssetError:
        pytest.skip("the 643 MiB hail-aware Thompson table is not staged")
    dycore.step(state, cfg, refl_10cm_due=True)
    dbz = consume_refl_10cm(state)
    assert bool(cp.isfinite(dbz).all()) and -37 < float(dbz.min())  # P3's own floor is -36.99
    assert 10 < float(dbz.max()) < 90
    if scheme not in (30, 95, 96):
        largest = float(state.scratch((cfg.ny, cfg.nx), "hail_max2d").max())
        assert .001 < largest < .2, largest
        assert set(hail.PSD_SLOTS) <= set(hail.scratch_shapes(cfg))
