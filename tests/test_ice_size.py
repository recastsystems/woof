"""Particle sizes for the radiation tables (woof.core.ice_size).  CPU only: the preparation kernel's own text is
compiled for the processor."""
from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import ice_size, rrtmg_legacy_prep as ref

ICE = 1.5 / 0.917                                  # optical depth of 1 g/m2 of solid ice with r = 1 um: 2 x area
KERNEL = Path(ref.__file__).with_name("kernels") / "rrtmg_legacy_prep.cu"

SHIM = """
#include <cmath>
#include <cstdint>
using std::isnan;
#define __device__ static inline
#define __forceinline__
#define __global__
struct Dim { int x; };
static Dim blockIdx, threadIdx; static const Dim blockDim = {1};
static inline float rp_add(float a, float b) { return a + b; }
static inline float rp_sub(float a, float b) { return a - b; }
static inline float rp_mul(float a, float b) { return a * b; }
static inline float rp_div(float a, float b) { return a / b; }
"""


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    """``build(on) -> rp_prep`` of the shipped kernel text, one column after the other."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    folder = tmp_path_factory.mktemp("rp")
    text = KERNEL.read_text(encoding="utf-8")
    text = re.sub(r"__device__ __forceinline__ float rp_(add|sub|mul|div)\(.*?\n\}\n", "", text, flags=re.S)
    parameters = re.search(r"void rp_prep\((.*?)\) \{", text, re.S)[1]
    names = [p.split()[-1] for p in parameters.replace(" RP_ICE_SIZE_ARGS", "").split(",")]

    def build(on):
        name = folder / f"rp{int(on)}"
        call = ", ".join(names + (["xl", "xi", "xs", "ps", "xc", "xf"] if on else []))
        name.with_suffix(".cc").write_text(
            SHIM + text + f'\nextern "C" void columns({parameters}) {{\n'
            f"    for (blockIdx.x = 0; blockIdx.x < ncol; ++blockIdx.x) rp_prep({call});\n}}\n")
        subprocess.run([compiler, "-std=c++17", "-O1", "-ffp-contract=off", "-shared", "-fPIC", "-w",
                        *(["-DRP_ICE_SIZE=1"] if on else []), str(name.with_suffix(".cc")), "-o",
                        str(name.with_suffix(".so"))], check=True)
        return ctypes.CDLL(str(name.with_suffix(".so")))
    return build


def prepare(library, sizes, *, t, cloud, qc, qi, qs, rc=None, ri=None, rs=None, dp=50.0, cam=None, land=1.0):
    """One layer per column through ``rp_prep``: water, ice and snow paths (g/m2) and the sizes they are looked up at.
    Mixing ratios in kg/kg, radii in um, ``dp`` the layer's thickness in hPa."""
    n = np.size(qc)
    f = lambda x: np.ascontiguousarray(np.broadcast_to(np.asarray(0.0 if x is None else x, np.float32), (n,))).copy()
    has = [int(r is not None) for r in (rc, ri, rs)]
    flags = (2, 3) if not any(has) else (5, 5) if has[2] or (has[0] and has[1]) else (4, 4) if has[1] else (3, 3)
    level = lambda bottom, top: np.ascontiguousarray(np.tile(np.array([bottom, top], np.float32), (n, 1)))
    out = {k: np.zeros(shape, np.float32) for k, shape in dict(
        pl=(n, 3), tl=(n, 3), pa=(n, 2), ta=(n, 2), hg=(n, 2), hv=(n, 2), ov=(n, 2), o31=n, pd=n, cl=(n, 2),
        cw=(n, 2), iw=(n, 2), snw=(n, 2), rel=(n, 2), rei=(n, 2), res=(n, 2)).items()}
    metres = lambda r: f(r) * np.float32(1.0e-6)
    arrays = [f(3.0e4), level(3.0e4 + 50 * dp, 3.0e4 - 50 * dp), f(t), level(t, t), f(500.0), f(1.0e-5), f(qc), f(0.0),
              f(qi), f(qs), f(cloud), f(0.0), metres(rc), metres(ri), metres(rs),
              f(cam and cam[0]), f(cam and cam[1]), f(land), f(0.0), f(0.0),
              ref._RETAB, ref._PPROF, ref._TPROF, ref._O3WRK, ref._PPWRKH, *out.values()]
    arrays = [np.ascontiguousarray(a, np.float32) for a in arrays[:-len(out)]] + arrays[-len(out):]
    pointer = ctypes.POINTER(ctypes.c_float)
    args = [ctypes.c_int(x) for x in (n, 1, 2, 1, 1, 0, 1, 1, 1, 1, *has, *flags, 0, 0, int(cam is not None))]
    args += [ctypes.c_float(9.81)] + [a.ctypes.data_as(pointer) for a in arrays]
    args += [] if sizes is None else [ctypes.c_float(float(x)) for x in ref.table_sizes(sizes)]
    library.columns(*args)
    return {k: out[k][:, 0] for k in ("cw", "iw", "snw", "rel", "rei", "res")}


# ---- the tables ------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def visible():
    """Extinction (m2/g) of the legacy code at 0.44-0.63 um by its own size (um): ice and snow, droplets."""
    from woof.core import rrtmg_legacy
    tables = rrtmg_legacy._sw_tables()
    ice, water = np.asarray(tables.extice3), np.asarray(tables.extliq1)
    ice, water = (ice if ice.shape[0] == 46 else ice.T)[:, 9], (water if water.shape[0] == 58 else water.T)[:, 9]
    return (lambda size: np.interp(size, 5.0 + 3.0 * np.arange(46), ice),
            lambda size: np.interp(size, 2.5 + np.arange(58), water))


def test_the_legacy_tables_are_laid_out_in_fus_size_and_in_the_droplet_radius(visible):
    ice, water = visible
    r = np.array([15.0, 30.0, 45.0, 60.0, 90.0])
    assert ice(ice_size.DGE_PER_RADIUS * r) * r == pytest.approx(ICE, rel=0.01)
    assert np.all(ice(r) * r > 1.45 * ICE)                                         # the radius itself: 1.54 times too thick
    assert water(r[:3]) * r[:3] == pytest.approx(1.5, rel=0.06)


def test_rrtmgps_ice_table_is_laid_out_in_the_diameter():
    netcdf = pytest.importorskip("netCDF4")
    from woof import data_assets
    path = Path(data_assets.data_path("data/rrtmgp/rrtmgp-clouds-sw-bnd.nc")) if hasattr(data_assets, "data_path") else None
    if path is None or not path.exists():
        import woof_data
        path = Path(woof_data.__file__).parent / "data/rrtmgp/rrtmgp-clouds-sw-bnd.nc"
    with netcdf.Dataset(path) as nc:
        ext, limits = nc["extice"][:].data, nc["bnd_limits_wavenumber"][:].data
    band = int(np.flatnonzero((limits[:, 0] <= 18000.0) & (limits[:, 1] > 18000.0))[0])
    r = np.array([15.0, 30.0, 45.0, 60.0, 90.0])
    ext = ext if ext.shape[-1] == 18 else np.moveaxis(ext, int(np.argmax(np.array(ext.shape) == 18)), -1)
    row = ext[1, band] if ext.shape[1] == 14 else ext[band, 1]
    assert np.interp(2.0 * r, np.linspace(10.0, 180.0, 18), row) * r == pytest.approx(ICE, rel=0.06)


# ---- the rows: mass and area summed over each scheme's own particles ---------------------------------------------------
D = np.geomspace(1.0e-7, 0.2, 60001)                                                # m


def total(f):
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(D)))


def r_of(mass, area, number):
    """3 V/(4 A) of solid ice, um."""
    return 1.0e6 * 3.0 * total(mass * number) / 917.0 / (4.0 * total(area * number))


DISC = np.pi / 4.0 * D ** 2
sphere = lambda density: np.pi / 6.0 * density * D ** 3
half = lambda number: 0.5e6 * total(D ** 3 * number) / total(D ** 2 * number)      # half of M3/M2, um


@pytest.mark.parametrize("name, kind, mass, handed", [
    ("THOMPSON", "ice", sphere(890.0), half),
    ("NSSL", "ice", sphere(900.0), half), ("NSSL", "snow", sphere(100.0), half),
    ("MORRISON", "ice", sphere(500.0), half), ("MORRISON", "snow", sphere(100.0), half),
    ("CAM_MG", "ice", sphere(500.0), half), ("MILBRANDT", "ice", 440.0 * D ** 3, half),
    ("WSM", "snow", sphere(100.0), lambda n: half(n) / 3.0), ("WDM", "snow", sphere(100.0), lambda n: half(n) / 3.0),
    ("MILBRANDT", "snow", 0.1597 * D ** 2.078, half),
    ("THOMPSON", "snow", 0.069 * D ** 2, half)])
def test_a_row_gives_the_radius_of_the_schemes_own_mass_and_area(name, kind, mass, handed):
    for slope in (800.0, 3000.0, 12000.0, 40000.0):
        number = np.exp(-slope * D)
        if (name, kind) == ("THOMPSON", "snow"):                                    # its two gamma terms (Field et al. 2005)
            number = 490.6 * np.exp(-20.78 * slope * D / 10) + 17.46 * (slope * D / 10) ** 0.6357 * np.exp(-3.29 * slope * D / 10)
        got = ice_size.solid(np, np.array([handed(number)], np.float32), getattr(getattr(ice_size, name), kind))
        assert got[0] == pytest.approx(r_of(mass, DISC, number), rel=2e-3)


def test_goddards_snow_has_the_density_of_its_size():
    for slope in (900.0, 3000.0, 12000.0, 30000.0):
        number = np.exp(-slope * D)                                                 # times N0; density in g/cm3, slope in 1/cm
        density = 0.3
        for _ in range(60):
            density = min(0.9, 0.001996 * ((slope / 100.0) ** 4 / (np.pi * density)) ** 0.2995)
        got = ice_size.solid(np, np.array([1.5e6 / slope], np.float32), ice_size.GODDARD.snow)
        assert got[0] == pytest.approx(r_of(sphere(1000.0 * density), DISC, number), rel=2e-3)


def test_the_droplets_of_the_wsm_family_are_the_ones_of_wdm():
    """WSM takes (pi/6 rho N/q)^(1/3) for the slope of an exponential distribution, whose slope is (pi rho N/q)^(1/3)."""
    n, q = 3.0e8, 4.0e-4                                                            # per m3, kg/m3
    slope = (np.pi * 1000.0 * n / q) ** (1.0 / 3.0)
    handed = 1.5e6 / (np.pi / 6.0 * 1000.0 * n / q) ** (1.0 / 3.0)
    number = np.exp(-slope * D)
    assert ice_size.WSM.droplet * handed == pytest.approx(half(number), rel=1e-3)
    assert ice_size.WDM.droplet == ice_size.THOMPSON.droplet == 1.0


# ---- the legacy preparation ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mp_physics", sorted(ice_size.ROWS))
def test_the_optical_depth_is_twice_the_area_of_the_ice(host, visible, mp_physics):
    """Fails on WRF's words: Thompson's 40 um ice is 1.5 times too thick there, its 300 um snow six times too thin.
    Within the 6 percent the table loses between its entries 3 um apart, at the smallest sizes."""
    sizes, (ice, water) = ice_size.row(mp_physics), visible
    one_ice, cam = mp_physics in (50, 51, 52, 53, 55), mp_physics == 11
    r, n = np.array([12.0, 25.0, 40.0, 70.0, 130.0, 300.0, 700.0], np.float32), 7
    q = np.full(n, 2.0e-5)
    kw = dict(t=235.0, cloud=1.0, qc=0 * q, qi=q, qs=0 * q if one_ice else 2 * q)
    if cam:
        kw.update(cam=(np.full(n, 10.0), r))
        path = 3 * q
    else:
        kw.update(rc=np.full(n, 10.0), ri=r, rs=None if one_ice else r)
        path = q
    got = prepare(host(True), sizes, **kw)
    grams = path * 50.0e2 / 9.81 * 1000.0
    solid = lambda rule: np.maximum(ice_size.solid(np, r, rule), 5.0 / ice_size.DGE_PER_RADIUS)
    if one_ice:
        assert got["snw"] * ice(got["res"]) == pytest.approx(ICE * grams / solid(sizes.ice), rel=0.06)
        return
    assert got["iw"] * ice(got["rei"]) == pytest.approx(ICE * grams / solid(sizes.ice), rel=0.06)
    if not cam:
        assert got["snw"] * ice(got["res"]) == pytest.approx(ICE * 2 * grams / solid(sizes.snow), rel=0.06)
    if mp_physics == 28:
        old = prepare(host(False), None, **kw)
        thick = old["iw"] * ice(old["rei"]) / (ICE * grams / solid(sizes.ice))
        thin = old["snw"] * ice(old["res"]) / (ICE * 2 * grams / solid(sizes.snow))
        assert 1.4 < thick[2] < 1.6 and thin[5] < 0.2 and thin[1] > 4.0


def test_layers_without_a_size_take_the_temperature_table_and_flakes(host):
    t = np.array([200.0, 220.0, 240.0, 260.0], np.float32)
    kw = dict(t=t, cloud=1.0, qc=np.full(4, 1e-5), qi=np.full(4, 1e-5), qs=np.full(4, 1e-5), rc=2.49, ri=4.99, rs=9.99)
    old, new = prepare(host(False), None, **kw), prepare(host(True), ice_size.THOMPSON, **kw)
    assert np.array_equal(new["rel"], old["rel"]) and np.all(old["rel"] == np.float32(7.5))
    assert new["rei"] == pytest.approx(ice_size.TABLE_DGE * old["rei"], rel=1e-6)
    assert np.all(old["res"] == 10.0) and new["res"] == pytest.approx(ice_size.DGE_PER_RADIUS * 71.854, rel=1e-4)


def columns(n=4000, seed=7):
    rng = np.random.default_rng(seed)
    radius = lambda lo, hi, floor: np.where(rng.random(n) < 0.15, floor, np.exp(rng.uniform(np.log(lo), np.log(hi), n)))
    return dict(t=rng.uniform(181.0, 300.0, n).astype(np.float32), cloud=np.where(rng.random(n) < 0.2, 0.0, rng.random(n)),
                qc=rng.uniform(0, 1e-4, n), qi=rng.uniform(0, 1e-4, n), qs=rng.uniform(0, 1e-3, n),
                rc=radius(2.6, 50.0, 2.49), ri=radius(5.1, 400.0, 4.99), rs=radius(10.2, 999.0, 9.99),
                land=np.where(rng.random(n) < 0.5, 1.0, 2.0))


@pytest.mark.parametrize("name", [None, "THOMPSON", "WSM", "WDM", "NSSL", "GODDARD", "P3", "ISHMAEL"])
def test_the_kernel_and_its_numpy_twin_agree(host, name):
    """Bit for bit, WRF's words with the fix off included; Goddard's snow goes through each library's own power."""
    kw, sizes = columns(), None if name is None else getattr(ice_size, name)
    if name in ("P3", "ISHMAEL"):
        kw["rs"] = None
    got = prepare(host(sizes is not None), sizes, **kw)
    c = lambda x: np.asarray(x, np.float32)[:, None]
    m = lambda k: None if kw[k] is None else (c(kw[k]) * np.float32(1e-6)).astype(np.float32)
    n = len(kw["t"])
    inflg, iceflg, rec, rei, res, qs, qi = ref._effective_radii_b(
        np, 1, 1, 1, int(kw["rs"] is not None), c(kw["t"]), c(kw["cloud"]), np.asarray(kw["land"], np.float32), m("rc"), m("ri"),
        m("rs"), c(kw["qi"]), c(kw["qs"]), c(kw["qi"]), sizes=sizes)
    pdel = np.full((n, 1), np.float32(325.0) - np.float32(275.0), np.float32)
    zero = np.zeros(n, np.float32)
    cw, iw, snw, rel, rice, rsnow, _ = ref._cloud_properties_b(
        np, iceflg, inflg, c(kw["qc"]), qi, qs, c(kw["cloud"]), pdel, c(kw["t"]), 9.81, np.asarray(kw["land"], np.float32),
        zero, zero, rec, rei, res, sizes=sizes)
    for key, want in dict(cw=cw, iw=iw, snw=snw, rel=rel, rei=rice, res=rsnow).items():
        if name == "GODDARD" and key in ("snw", "res"):
            assert got[key] == pytest.approx(want[:, 0], rel=1e-6)
        else:
            assert np.array_equal(got[key], want[:, 0]), key


# ---- RTE+RRTMGP -----------------------------------------------------------------------------------------------------------
def test_ice_and_snow_in_one_table_keep_the_area_each_shows():
    qi, qs = np.array([1e-5, 1e-5, 0.0, 1e-5, 0.0], np.float32), np.array([1e-5, 1e-3, 2e-5, 0.0, 0.0], np.float32)
    ri, rs = np.array([20, 20, 30, 150, 30], np.float32), np.array([72, 72, 184, 72, 72], np.float32)
    diameter, share = ice_size.ice_and_snow(np, qi, qs, ri, rs)
    assert diameter.dtype == share.dtype == np.float32
    assert 2 * share[:4] * (qi + qs)[:4] / diameter[:4] == pytest.approx((qi / ri + qs / rs)[:4], rel=1e-5)
    assert np.all((diameter >= 10) & (diameter <= 180)) and share[2] < 1 and share[0] == 1


# ---- which runs take it ------------------------------------------------------------------------------------------------------
def test_every_scheme_that_hands_sizes_to_radiation_has_a_row():
    from woof.core import rrtmg_legacy, rrtmgp
    handing = {mp for mp, hands in rrtmg_legacy._MP_DECLARES_RADII.items() if hands} | {11}
    sized = {mp for mp, scheme in rrtmgp._MP_CLOUD_OPTICS_SCHEME.items() if scheme not in ("kessler", "ferrier", "gsfcgce")}
    assert not (handing | sized) - set(ice_size.ROWS)
    with pytest.raises(NotImplementedError, match="mp_physics=77 hands particle sizes"):
        ice_size.row(77)


@pytest.mark.parametrize("how, on", [({}, True), ({"WOOF_ICE_SIZE": "0"}, False), ({"GPUWM_NUMERICS": "strict"}, False),
                                     ({"GPUWM_WRF_EXACT": "1"}, False), ({"WOOF_FAST_DEFAULTS": "0"}, False),
                                     ({"WOOF_FAST_DEFAULTS": "", "WOOF_ICE_SIZE": "1"}, True), ({"WOOF_FAST_DEFAULTS": ""}, False)])
def test_a_plain_run_takes_it_and_strict_and_exact_runs_keep_wrfs_words(monkeypatch, how, on):
    pytest.importorskip("cupy")
    from woof.core import regional_speed
    for name in ("WOOF_ICE_SIZE", "GPUWM_NUMERICS", "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")
    for name, value in how.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "strict" if how.get("GPUWM_NUMERICS") == "strict" else "fast")
    cfg = SimpleNamespace(mp_physics=28, physics_mode="default")
    monkeypatch.setattr("woof.correct_mode.resolution_of", lambda cfg: SimpleNamespace(mode="default"))
    assert (ice_size.active_row(cfg, 28) is ice_size.THOMPSON) is on
    assert ice_size.column_options(SimpleNamespace(mp_physics=55)) == ({"solid_radius": True} if on else {})
    assert ice_size.column_options(cfg) == {}


def test_shadows_and_farms_read_solid_ice(monkeypatch):
    radii = {"effc": np.float32([2.49, 12.0]), "effi": np.float32([4.99, 40.0]), "effs": np.float32([9.99, 300.0])}
    cfg = SimpleNamespace(mp_physics=8)
    monkeypatch.setattr(ice_size, "enabled", lambda cfg: False)
    assert ice_size.surface_radii(np, cfg, 8, radii) is radii
    monkeypatch.setattr(ice_size, "enabled", lambda cfg: True)
    got = ice_size.surface_radii(np, cfg, 8, radii)
    assert [float(got[k][0]) for k in got] == pytest.approx([2.49, 4.99, 9.99])          # no size: those codes' own fallback
    assert [float(got[k][1]) for k in got] == pytest.approx([12.0, 40.0 * 890 / 917, 71.854], rel=1e-4)
    assert ice_size.surface_radii(np, cfg, 27, radii) is radii                            # a scheme that hands none
