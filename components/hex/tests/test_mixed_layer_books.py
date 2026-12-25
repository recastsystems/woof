"""Hex's own mixed layer (and the column ocean built on the same text) keeps the heat it is given in a default run."""
from importlib.resources import files

import numpy as np
import pytest

from woof.hex.ocean_mixed_layer import configuration

KEYS = ("water_density", "water_heat_capacity", "ice_density", "latent_heat", "ice_conductivity", "snow_conductivity",
        "salinity_psu", "stratification_k_m", "max_depth_m", "new_ice_thickness_m", "basal_exchange", "water_albedo",
        "ice_albedo", "snow_albedo", "emissivity", "snow_density")
TEXT = files("woof.hex").joinpath("kernels/ocean_mixed_layer.cu").read_text()


def test_the_engine_leaves_the_text_as_written(monkeypatch):
    """The breakage: rewritten to 32 bits, a 50 m layer warmed by 0.125 C in ten days of +25 W/m2 for 0.101 C."""
    from woof import fp32
    if "GPUWM_OWN_WIDTHS" not in open(fp32.__file__, encoding="utf-8").read():
        pytest.skip("this woof has no word for a text that keeps its own widths")
    monkeypatch.setattr(fp32, "active", lambda *a, **k: True)
    assert fp32.source_for(TEXT) == TEXT
    from woof.hex.mpasphys.ocean_pwp_v842 import CUDA_SOURCE
    column = files("woof.hex").joinpath("kernels/ocean_pwp.cuh").read_text()
    for text in (column + TEXT, column + CUDA_SOURCE):           # the two physics routes' column ocean
        assert fp32.source_for(text) == text


def _run(cp, *, dt, days, net=0.0, snow_mm_day=0.0, n=256):
    from woof.hex.ocean_mixed_layer import _kernel_for_device
    p = configuration({})
    f = lambda v: cp.full(n, v, cp.float32)
    d = lambda v: cp.full(n, v, cp.float64)
    T, H, V, A = d(290.0), d(50.0), d(0.0), d(0.0)
    U, W, Ti, swe, E, entr, res = d(0), d(0), d(290.0), d(0), d(0), d(0), d(0)
    melt, basal, flux = f(0), f(0), f(0)
    tail = cp.asarray([p[k] for k in KEYS], cp.float64)
    kernel = _kernel_for_device()
    for _ in range(int(round(days * 86400 / dt))):
        lw = (net / p["emissivity"] + 5.67051e-8 * T ** 4).astype(cp.float32)
        kernel(((n + 127) // 128,), (128,), (np.int32(n), np.float32(dt), np.float32(.02), f(1), T, H, U, W, d(290.0),
               d(50.0), V, A, Ti, swe, E, entr, res, melt, basal, flux, f(1e-4), f(0), lw, f(0), f(0), f(0), f(0), f(0),
               f(0), f(0), f(288), f(1e5), f(.01), f(.01), f(snow_mm_day * dt / 86400), f(1.0), tail))
    heat = p["water_density"] * p["water_heat_capacity"] * float((H * (T - 290.0)).mean())
    return p, heat, float(E.mean()), float(entr.mean())


@pytest.fixture
def card():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as absent:
        pytest.skip(str(absent))
    return cp


@pytest.mark.gpu
@pytest.mark.parametrize("dt", (18.0, 90.0))
def test_the_layer_keeps_the_heat_it_is_given(card, dt):
    p, heat, given, _ = _run(card, dt=dt, days=2, net=25.0)
    assert given == pytest.approx(25.0 * 2 * 86400, rel=2e-3)
    assert heat == pytest.approx(given, rel=2e-3)


@pytest.mark.gpu
def test_snow_on_open_water_takes_its_melting_heat(card):
    """5 mm a day for two days: 10 kg/m2 of snow, 333.5 kJ for each."""
    p, heat, given, _ = _run(card, dt=90.0, days=2, snow_mm_day=5.0)
    assert given == pytest.approx(-10.0 * p["latent_heat"], rel=2e-3)
    assert heat == pytest.approx(given, rel=2e-3)


@pytest.mark.gpu
def test_the_snow_on_the_last_ice_melts_in_the_water(card):
    """The breakage: with the last ice its snow vanished, and 10.0 MJ/m2 of melting heat with it (30 kg/m2)."""
    from woof.hex.ocean_mixed_layer import _kernel_for_device
    cp, n, p = card, 4, configuration({})
    f, d = (lambda v: cp.full(n, v, cp.float32)), (lambda v: cp.full(n, v, cp.float64))
    T, H, V, A, swe = d(276.0), d(50.0), d(.02), d(1.0), d(.03)
    E, entr, res = d(0), d(0), d(0)
    tf = 273.15 - .054 * p["salinity_psu"]
    c, li = p["water_density"] * p["water_heat_capacity"], p["ice_density"] * p["latent_heat"]
    books = lambda: float((c * H * (T - tf) - li * V - 1000 * p["latent_heat"] * A * swe)[0])
    start, tail, kernel = books(), cp.asarray([p[k] for k in KEYS], cp.float64), _kernel_for_device()
    hu, hv, Ti, melt, basal, flux, hfx, lh = d(0), d(0), d(270.0), f(0), f(0), f(0), f(0), f(0)
    given = 0.0
    for _ in range(400):
        if float(V[0]) <= 0:
            break
        before = float(E[0])
        kernel((1,), (128,), (np.int32(n), np.float32(600), np.float32(.02), f(1), T, H, hu, hv, d(276.0), d(50.0), V, A,
               Ti, swe, E, entr, res, melt, basal, flux, f(0), f(0), f(300), hfx, lh, f(0), f(0), f(.3), f(5), f(0),
               f(270), f(1e5), f(0), f(0), f(0), f(0), tail))
        given += float(E[0]) - before
    assert float(V[0]) == 0.0 and float(swe[0]) == 0.0
    # the kernel's own balance leaves nothing over, and the last snow cooled the water
    assert abs(float(res[0])) < 1.0
    assert books() - start == pytest.approx(given + float(entr[0]) + 1000 * p["latent_heat"] * .03, abs=2e4)


@pytest.mark.gpu
@pytest.mark.parametrize("sr,net,expected", ((0.0, 25.0, 25.0 * 2 * 86400), (1.0, 0.0, -10.0 * 3.3358e5)))
def test_the_column_ocean_of_the_mpas_route(card, sr, net, expected):
    """+25 W/m2 for two days, and 5 mm a day of snow: the 40 layers hold just that. In 32 bits they held 0.04 % of it."""
    from woof.hex.mpasphys import ocean_pwp_v842 as route
    from woof.hex.ocean_pwp import KEYS as names, configuration as pwp
    cp, n, dt, p = card, 256, 90.0, pwp({})
    nz = int(p["levels"])
    f = lambda v: cp.full(n, v, cp.float32)
    columns, diagnostics = cp.zeros((n, 4, nz)), cp.zeros((n, 4))
    kernel, params = route._kernel(), cp.asarray([p[k] for k in names], cp.float64)
    sst, tsk, wind = f(295), f(295), cp.zeros((1, n), cp.float32)
    out, first = [f(0) for _ in range(4)], None
    start = 295.0 - np.maximum(0.0, (np.arange(nz) + .5) * p["layer_m"] - 30.0) * .05
    for _ in range(int(2 * 86400 / dt)):
        glw = (net + 5.67051e-8 * (columns[:, 0, 0] if first else cp.full(n, 295.0)) ** 4).astype(cp.float32)
        first = True
        kernel(((n + 127) // 128,), (128,), (np.int32(n), np.float64(dt), np.float64(dt), np.float64(7.292e-5),
               np.float64(30.0), np.float64(.05), f(2), f(0), np.uint64(0), f(0), f(0), f(0), f(0), glw, f(1), f(0),
               wind, np.int64(1), wind, np.int64(1), f(1e5), f(288), f(0), f(5 * dt / 86400), f(sr), f(.5),
               columns, params, diagnostics, sst, tsk, *out))
    held = float((columns[0, 0] - cp.asarray(start)).sum()) * p["layer_m"] * p["density"] * p["heat_capacity"]
    assert held == pytest.approx(expected, rel=5e-3)
