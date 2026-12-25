"""woof.ad.torch.weathernext: WeatherNext 2 frames to and from a WOOF-ArWen domain keep the gradient (CPU, float64).

THE BREAKAGE THIS PREVENTS: a layout map that is right in value and wrong in derivative (a detached array, a
transposed stencil, a sign in the wind turn) passes every forecast check and silently corrupts every gradient
taken through it.  The dot tests compare the map's forward-mode derivative with its reverse-mode one on random
directions; the Taylor tests show the remainder of the first-order expansion falling as the square of the step
(ratio 4 when the step halves), which a wrong gradient cannot do.  The real-domain proof (a 3 km WOOF-ArWen domain
started from a WeatherNext 2 0.25 degree forecast, the engine's native adjoint in the loop) is in docs/ad-torch.md.
"""
import json
import subprocess
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
#: No device is opened here.  The card leg is the one with the [torch] extra installed, and it selects -m gpu.
pytestmark = pytest.mark.gpu

from woof.ad.torch.weathernext import (ArwenGeometry, FrameLayout, WeatherNextMap,  # noqa: E402
                                        LONG_NAMES, LEVELS_HPA)

T, Z, U, V, Q, MSL = (LONG_NAMES[k] for k in ("T", "Z", "U", "V", "Q", "MSL"))
G = 9.81


def _geometry(nz=14, ny=30, nx=40, dx=25000.0, beta=0.06):
    """A small domain near 42N 95W whose grid axes are turned beta radians north of east (as a Lambert grid's are
    away from its standard longitude), terrain 0 to 900 m, a hybrid-like vertical coordinate, a resting base state."""
    r = 6370e3
    lat0, lon0 = 42.0, -95.0

    def latlon(i, j):
        x, y = (i - nx / 2) * dx, (j - ny / 2) * dx
        xe, yn = x * np.cos(beta) - y * np.sin(beta), x * np.sin(beta) + y * np.cos(beta)
        lat = lat0 + np.degrees(yn / r)
        return lat, lon0 + np.degrees(xe / (r * np.cos(np.radians(lat))))

    jm, im = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    lat, lon = latlon(im, jm)
    ju, iu = np.meshgrid(np.arange(ny), np.arange(nx + 1) - 0.5, indexing="ij")
    lat_u, lon_u = latlon(iu, ju)
    jv, iv = np.meshgrid(np.arange(ny + 1) - 0.5, np.arange(nx), indexing="ij")
    lat_v, lon_v = latlon(iv, jv)
    ht = 450.0 + 450.0 * np.sin(im / nx * 3.0) * np.cos(jm / ny * 2.0)
    znw = np.linspace(1.0, 0.0, nz + 1) ** 1.3
    p_top = 5000.0
    b = np.clip((znw - 0.2) / 0.8, 0, 1) ** 2            # terrain-following below, pressure-like aloft
    c3f, c4f = b, (znw - b) * (1e5 - p_top)
    znu = 0.5 * (znw[1:] + znw[:-1])
    bh = np.clip((znu - 0.2) / 0.8, 0, 1) ** 2
    c3h, c4h = bh, (znu - bh) * (1e5 - p_top)
    dnw = np.diff(znw)
    c1h = np.diff(c3f) / dnw
    c2h = np.diff(c4f) / dnw
    mub = 1e5 * np.exp(-ht / 8000.0) - p_top
    pf = c3f[:, None, None] * mub + c4f[:, None, None] + p_top
    phb = G * ht + 287.0 * 280.0 * np.log(pf[0] / pf)    # isothermal 280 K base
    return ArwenGeometry(lat=lat, lon=lon, lat_u=lat_u, lon_u=lon_u, lat_v=lat_v, lon_v=lon_v,
                         cosa=np.full((ny, nx), np.cos(beta)), sina=np.full((ny, nx), np.sin(beta)), ht=ht,
                         c1h=c1h, c2h=c2h, c3h=c3h, c4h=c4h, c3f=c3f, c4f=c4f, dnw=dnw, p_top=p_top, mub=mub,
                         phb=phb, thb=np.full(1, 300.0), use_theta_m=0, hypsometric_opt=2, margin=2)


def _frame(layout):
    """Smooth analytic fields on a regular global grid in WeatherNext 2's layout (batch of one); the geopotential
    is the hydrostatic integral of the virtual temperature, as a real frame's nearly is."""
    lat = np.radians(layout.lat_deg)[:, None]
    lon = np.radians(layout.lon_deg)[None, :]
    p = np.asarray(layout.levels_hpa)[:, None, None] * 100.0
    wave = np.sin(3 * lon) * np.cos(lat) ** 2
    temp = 216.0 + 72.0 * (p / 1e5) ** 0.6 + 4.0 * wave - 8.0 * np.sin(lat) ** 2
    q = 0.014 * (p / 1e5) ** 3 * (0.6 + 0.4 * np.cos(lat) ** 2)
    tv = temp * (1.0 + 0.608 * q)
    lnp = np.log(p)
    zgeo = np.empty(np.broadcast_shapes(temp.shape, tv.shape))
    zgeo[-1] = G * (110.0 + 60.0 * wave + 30.0 * np.cos(2 * lat))
    for k in range(len(p) - 2, -1, -1):
        zgeo[k] = zgeo[k + 1] + 287.0 * 0.5 * (tv[k] + tv[k + 1]) * (lnp[k + 1] - lnp[k])
    u = 8.0 + 18.0 * (1 - p / 1e5) * np.cos(lat) + 3.0 * np.sin(2 * lon)
    v = 4.0 * np.cos(2 * lon) * np.cos(lat) + 2.0 * (p / 1e5)
    msl = 101300.0 + 900.0 * wave
    shape = (len(layout.levels_hpa),) + layout.shape
    out = {T: temp, Z: zgeo, U: u, V: v, Q: q}
    frame = {k: torch.tensor(np.broadcast_to(x, shape)[None].copy(), dtype=torch.float64) for k, x in out.items()}
    frame[MSL] = torch.tensor(np.broadcast_to(msl, layout.shape)[None].copy(), dtype=torch.float64)
    return frame


@pytest.fixture(scope="module")
def mapping():
    return WeatherNextMap(FrameLayout.regular(181, 360), _geometry(), dtype=torch.float64)


def _directions(x, gen, scales):
    """Random point-wise directions; humidity's are relative (5 % of the field, so no step drives it negative and
    into the map's clamp at zero, a kink no Taylor test can pass)."""
    out = {}
    for k, v in x.items():
        r = torch.randn(v.shape, generator=gen, dtype=v.dtype)
        out[k] = r * v * scales[k] if k in (Q, "qv") else r * scales.get(k, 1.0)
    return out


FRAME_SCALES = {T: 0.5, Z: 20.0, U: 0.5, V: 0.5, Q: 0.05, MSL: 30.0}
ENGINE_SCALES = {"u": 0.5, "v": 0.5, "thp": 0.5, "mup": 30.0, "php": 20.0, "qv": 0.05}
#: Steps of the Taylor tests: small enough that few columns cross a pressure level (the interpolation's kinks).
STEPS = (0.02, 0.01, 0.005, 0.0025)


def _dot_test(fn, x, scales_in, seed):
    gen = torch.Generator().manual_seed(seed)
    keys = list(x)
    dx = _directions(x, gen, scales_in)
    xs = tuple(x[k] for k in keys)
    out, jdx = torch.func.jvp(lambda *a: fn(dict(zip(keys, a))), xs, tuple(dx[k] for k in keys))
    dy = {k: torch.nan_to_num(torch.randn(v.shape, generator=gen, dtype=v.dtype)) for k, v in out.items()}
    leaves = tuple(t.detach().clone().requires_grad_(True) for t in xs)
    y = fn(dict(zip(keys, leaves)))
    s = sum((torch.nan_to_num(y[k]) * dy[k]).sum() for k in y)
    grads = torch.autograd.grad(s, leaves, allow_unused=True)
    lhs = sum((torch.nan_to_num(jdx[k]) * dy[k]).sum() for k in jdx).item()
    rhs = sum((g * dx[k]).sum() for g, k in zip(grads, keys) if g is not None).item()
    return lhs, rhs


def _taylor(fn, x, scales_in, seed, hs=STEPS):
    gen = torch.Generator().manual_seed(seed)
    keys = list(x)
    dx = _directions(x, gen, scales_in)
    y0 = fn(x)
    w = {k: torch.nan_to_num(torch.randn(v.shape, generator=gen, dtype=v.dtype)) for k, v in y0.items()}

    def J(xx):
        y = fn(xx)
        return sum((torch.nan_to_num(y[k]) * w[k]).sum() for k in y)

    leaves = {k: v.detach().clone().requires_grad_(True) for k, v in x.items()}
    j0 = J(leaves)
    grads = torch.autograd.grad(j0, [leaves[k] for k in keys], allow_unused=True)
    slope = sum((g * dx[k]).sum() for g, k in zip(grads, keys) if g is not None).item()
    rem = []
    for h in hs:
        jh = J({k: x[k] + h * dx[k] for k in keys}).item()
        rem.append(abs(jh - j0.item() - h * slope))
    return [rem[i] / rem[i + 1] for i in range(len(rem) - 1)], rem, slope


def test_layout_is_read_from_the_model_configuration_and_from_the_other_packages_schemas():
    cfg = types.SimpleNamespace(
        input_variables=("temperature", "geopotential", "u_component_of_wind", "v_component_of_wind",
                         "vertical_velocity", "specific_humidity", "2m_temperature", "mean_sea_level_pressure",
                         "10m_v_component_of_wind", "10m_u_component_of_wind", "sea_surface_temperature",
                         "100m_u_component_of_wind", "100m_v_component_of_wind", "geopotential_at_surface",
                         "land_sea_mask", "year_progress_sin", "year_progress_cos", "day_progress_sin",
                         "day_progress_cos"),
        target_variables=("temperature", "geopotential", "u_component_of_wind", "v_component_of_wind",
                          "vertical_velocity", "specific_humidity", "2m_temperature", "mean_sea_level_pressure",
                          "10m_v_component_of_wind", "10m_u_component_of_wind", "sea_surface_temperature",
                          "100m_u_component_of_wind", "100m_v_component_of_wind", "total_precipitation_6hr"),
        static_variables=("geopotential_at_surface", "land_sea_mask"),
        forcing_variables=("year_progress_sin", "year_progress_cos", "day_progress_sin", "day_progress_cos"),
        global_variables=("year_progress_sin", "year_progress_cos"),
        atmospheric_variables=("temperature", "geopotential", "u_component_of_wind", "v_component_of_wind",
                               "vertical_velocity", "specific_humidity"),
        pressure_levels=LEVELS_HPA, grid_latitudes=721, grid_longitudes=1440)
    layout = FrameLayout.from_config(cfg)
    assert layout.shape == (721, 1440) and layout.levels_hpa == tuple(float(p) for p in LEVELS_HPA)
    assert layout.level_keys == cfg.atmospheric_variables
    assert layout.surface_keys == cfg.input_variables[6:13] and layout.static_keys == cfg.static_variables
    assert layout.lat_deg[0] == -90.0 and layout.lat_deg[-1] == 90.0 and layout.lon_deg[-1] == 359.75
    # WOOF-RDA's StateSchema and hex's WeatherGrid describe the same frame; either is read as it stands.
    rda = types.SimpleNamespace(level_keys=layout.level_keys, surface_keys=layout.surface_keys,
                                static_keys=layout.static_keys, levels_hpa=LEVELS_HPA,
                                lat_deg=np.linspace(-90, 90, 721), lon_deg=np.arange(1440) * 0.25)
    hexgrid = types.SimpleNamespace(latitude=torch.arange(-90.0, 90.25, 0.25), longitude=torch.arange(0.0, 360.0, 0.25),
                                    levels=LEVELS_HPA, paired=False)
    for other in (FrameLayout.of(rda), FrameLayout.of(hexgrid), FrameLayout.of(cfg)):
        assert other.shape == layout.shape and other.levels_hpa == layout.levels_hpa
        assert np.array_equal(other.lat_deg, layout.lat_deg) and np.array_equal(other.lon_deg, layout.lon_deg)
    with pytest.raises(ValueError, match="south to north"):
        FrameLayout.of(types.SimpleNamespace(**{**vars(rda), "lat_deg": np.linspace(90, -90, 721)}))


def test_layout_of_the_transformers_weathernext2_configuration():
    """Transformers' own WeatherNext2Config (the [weathernext2] extra) gives the frame the map is built for."""
    pytest.importorskip("transformers")
    from transformers import WeatherNext2Config
    layout = FrameLayout.from_config(WeatherNext2Config())
    assert layout.shape == (721, 1440) and layout.levels_hpa == tuple(float(p) for p in LEVELS_HPA)
    assert {T, Z, U, V, Q} <= set(layout.level_keys) and MSL in layout.surface_keys
    assert "total_precipitation_6hr" not in layout.surface_keys and "land_sea_mask" in layout.static_keys


def test_to_arwen_gives_the_engine_shapes_and_a_hydrostatic_column(mapping):
    frame = _frame(mapping.layout)
    out = mapping.to_arwen(frame)
    nz, ny, nx = mapping.geometry.shape
    assert {k: tuple(v.shape) for k, v in out.items()} == {
        "u": (nz, ny, nx + 1), "v": (nz, ny + 1, nx), "thp": (nz, ny, nx), "mup": (ny, nx),
        "php": (nz + 1, ny, nx), "qv": (nz, ny, nx)}
    assert all(torch.isfinite(v).all() for v in out.values())
    assert float(out["php"][0].abs().max()) == 0.0                         # the ground is the terrain
    col = mapping.columns(out)
    # surface pressure equals the frame's pressure where its geopotential meets the terrain (log-p in z)
    assert float(col["ps"].min()) > 85000.0 and float(col["ps"].max()) < 106000.0
    assert torch.all(col["p_full"][1:] < col["p_full"][:-1])


def test_a_round_trip_returns_the_frame_inside_the_domain(mapping):
    """to_arwen then from_arwen gives the frame back at the frame points inside the domain, to interpolation error:
    the wind turn, the potential temperature, the vapour and the hydrostatic geopotential agree in convention."""
    frame = _frame(mapping.layout)
    back = mapping.from_arwen(mapping.to_arwen(frame), parent=frame)
    sup = mapping.support
    assert int(sup.sum()) > 10
    lev = [list(mapping.layout.levels_hpa).index(p) for p in (300.0, 500.0, 700.0)]
    for key, tol in ((T, 0.6), (U, 0.6), (V, 0.6), (Z, 9.81 * 8.0), (Q, 4e-4)):
        diff = (back[key][0][lev] - frame[key][0][lev])[:, sup]
        assert float(diff.abs().max()) < tol, (key, float(diff.abs().max()))
    # outside the domain every value is the parent's, to the bit
    for key in (T, U, V, Z, Q, MSL):
        outside = ~sup if back[key].ndim == 3 else ~sup[None].expand(back[key].shape[1], -1, -1)
        assert torch.equal(back[key][0][outside], frame[key][0][outside])
    above = ~mapping.level_support
    assert torch.equal(back[T][0][above], frame[T][0][above])
    nan = mapping.from_arwen(mapping.to_arwen(frame))
    assert torch.isnan(nan[T][0][:, ~sup]).all() and torch.isfinite(nan[T][0][mapping.level_support][:, sup]).all()


@pytest.mark.parametrize("seed", (0, 1))
def test_to_arwen_dot(mapping, seed):
    frame = _frame(mapping.layout)
    lhs, rhs = _dot_test(mapping.to_arwen, frame, FRAME_SCALES, seed)
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), abs(rhs)), (lhs, rhs)


@pytest.mark.parametrize("seed", (0, 1))
def test_from_arwen_dot(mapping, seed):
    fields = {k: v.detach() for k, v in mapping.to_arwen(_frame(mapping.layout)).items()}
    lhs, rhs = _dot_test(mapping.from_arwen, fields, ENGINE_SCALES, seed)
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), abs(rhs)), (lhs, rhs)


def test_to_arwen_taylor(mapping):
    """The remainder falls as the step squared (ratio 4 per halving); the map is nonlinear in geopotential and
    humidity (surface pressure, dry mass, the levels' pressures), linear in temperature and wind."""
    ratios, rem, slope = _taylor(mapping.to_arwen, _frame(mapping.layout), FRAME_SCALES, 3)
    assert abs(slope) > 0 and all(3.9 < r < 4.1 for r in ratios), (ratios, rem)


def test_from_arwen_taylor(mapping):
    fields = {k: v.detach() for k, v in mapping.to_arwen(_frame(mapping.layout)).items()}
    ratios, rem, slope = _taylor(mapping.from_arwen, fields, ENGINE_SCALES, 4)
    assert abs(slope) > 0 and all(3.9 < r < 4.1 for r in ratios), (ratios, rem)


def test_a_wrong_gradient_fails_the_dot_test(mapping):
    """The dot test can fail: the same map with its reverse pass scaled by 1.5 does not pass."""
    class Scaled(torch.autograd.Function):
        @staticmethod
        def forward(x):
            return x.clone()

        @staticmethod
        def setup_context(ctx, inputs, output):
            pass

        @staticmethod
        def backward(ctx, g):
            return 1.5 * g

        @staticmethod
        def jvp(ctx, t):
            return t

    def broken(frame):
        return mapping.to_arwen({**frame, T: Scaled.apply(frame[T])})

    lhs, rhs = _dot_test(broken, _frame(mapping.layout), FRAME_SCALES, 0)
    assert abs(lhs - rhs) > 1e-3 * max(abs(lhs), abs(rhs))


def test_the_default_import_path_does_not_load_the_map():
    """``import woof`` and ``import woof.ad.torch`` load neither this module, PyTorch nor Transformers."""
    code = ("import sys, json, woof, woof.ad.torch; "
            "print(json.dumps([m in sys.modules for m in ('woof.ad.torch.weathernext', 'torch', 'transformers')]))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout.strip().splitlines()[-1]) == [False, False, False]
