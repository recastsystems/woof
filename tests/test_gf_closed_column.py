"""Grell-Freitas closes the heat of its column in the default numerics.

The breakage this prevents: WRF v4.8.0's Grell-Freitas-Li, word for word, loses heat in every deep column. It cools the
air by the heat that melts its frozen precipitation without having released the heat that froze it, it hands ice out with
the heat of a liquid, and it adds the heat of a loss of wind that nobody takes from the wind. Over the 72 real 12 km columns
of the native capture (tests/data/oracles/gfl_wrf480_strict239) the 48 raining ones are open by -23 W/m2 on average and by
343 W/m2 at worst.

The sum, in the scheme's own layer masses: cp dT + Lv dqv = Lf dqi. The rain leaves the column as liquid.
"""
import ctypes
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / "tests/data/oracles/gfl_wrf480_strict239"
sys.path.insert(0, str(ROOT / "tools/gfl_873b414"))
LF = 3.33e5
LEVELS = ("u", "v", "w", "t", "q", "rho", "p", "pi", "p8w", "dz8w", "rqvften", "rthften", "rthblten", "rqvblten", "rthraten")
OUT = ("rthcuten", "rqvcuten", "rqccuten", "rqicuten", "rucuten", "rvcuten")


def _capture():
    from replay_gfl import read_pre
    return read_pre(ORACLE / "pre.bin")


def _open_heat(pre, out, nz, model_layers=False):
    """W/m2 made (+) or lost (-) per column, W/m2 of heating, and the water left over in kg/m2/s."""
    lev = {k: np.asarray(pre[k], float)[0].T for k in ("p", "p8w", "pi")}
    p, face = lev["p"][:, :nz], lev["p8w"]
    edges = (face[:, :nz + 1] if model_layers else        # the scheme cuts at the mean pressure of two levels
             np.concatenate([face[:, :1], 0.5 * (p[:, 1:] + p[:, :-1]), p[:, -1:]], axis=1))
    mass = (edges[:, :-1] - edges[:, 1:]) / 9.81
    total = {k: (np.asarray(out[k], float)[:, :nz] * mass).sum(1) for k in OUT[1:4]}
    heat = 1004.0 * (np.asarray(out["rthcuten"], float)[:, :nz] * lev["pi"][:, :nz] * mass).sum(1)
    water = sum(total.values()) + np.asarray(out["pratec"], float)
    return heat + 2.5e6 * total["rqvcuten"] - LF * total["rqicuten"], heat, water


def _host(scheme, tmp_path, name, columns=None):
    """The scheme's text built for the CPU and run on the captured columns, or on ``columns`` (field -> [level, column])."""
    from woof.core import gfl_873b414 as gfl
    source, library = tmp_path / f"{name}.cpp", tmp_path / f"{name}.so"
    source.write_text("#define GF_HOST_WITNESS\n#include <cmath>\n" + gfl._SUPPORT + "\n" + scheme + "\n" + gfl._ENTRY)
    subprocess.run(["g++", "-std=c++17", "-O1", "-ffp-contract=off", "-w", "-shared", "-fPIC", "-o", str(library), str(source)],
                   check=True)
    d, a, (ncol, _, _) = _capture()
    if columns is not None:
        ncol = columns["t"].shape[-1]
        a = {k: columns[k][None] if k in columns else np.zeros_like(np.asarray(v)[..., :1]).repeat(ncol, -1) for k, v in a.items()}
    f = {}
    for key in gfl.FIELDS:
        if key in gfl.SCALAR_FIELDS or key == "dxcell":
            f[key] = np.asarray([d[key]], np.int32 if key in gfl.INTEGER_FIELDS else np.float32)
        else:
            f[key] = np.ascontiguousarray(np.asarray(a[key])[0].T).copy()
    pointers = np.array([f[k].ctypes.data for k in gfl.FIELDS], np.uint64)
    strides = np.array([0 if f[k].size == 1 else f[k].itemsize * (f[k].shape[1] if f[k].ndim == 2 else 1)
                        for k in gfl.FIELDS], np.uint64)
    capacity = 1 << 27
    words = [np.zeros(capacity, np.uint8), np.zeros(ncol, np.uint32), np.zeros(ncol, np.uint64),
             np.array([d[k] for k in ("kms", "kme", "kds", "kde", "kts", "kte")], np.int32), np.zeros(1, np.uint32)]
    ptr = lambda x: ctypes.c_void_p(x.ctypes.data)
    ctypes.CDLL(str(library)).gfl_columns_host(ctypes.c_int(ncol), ptr(pointers), ptr(strides), ptr(words[0]),
                                               ctypes.c_ulonglong(capacity), *map(ptr, words[1:]))
    return d, a, f


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a C++ compiler")
def test_no_heat_is_made_from_wind_the_wind_keeps(tmp_path):
    """Convection that stays warmer than freezing has no ice: its whole surplus is the heat of a wind loss nobody books."""
    from woof.core import gfl_873b414 as gfl
    from woof.core.gf_closed_column import close_column_heat
    d, a, stock = _host(gfl._SCHEME_SOURCE, tmp_path, "stock")
    lost, heat, _ = _open_heat(a, stock, d["kte"])
    warm = (np.abs(heat) > 1) & (np.where(stock["rthcuten"] != 0, np.asarray(a["t"])[0].T, 999.0).min(1) > 273.16)
    assert warm.sum() >= 5 and (lost[warm] > 0.05).all() and lost[warm].max() > 15
    d, a, closed = _host(close_column_heat(gfl._SCHEME_SOURCE), tmp_path, "closed")
    lost, _, _ = _open_heat(a, closed, d["kte"])
    assert np.abs(lost[warm]).max() < 0.05


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a C++ compiler")
def test_the_closed_text_makes_no_heat_and_wrfs_does(tmp_path):
    from woof.core import gfl_873b414 as gfl
    from woof.core.gf_closed_column import close_column_heat, ice_heat
    d, a, stock = _host(gfl._SCHEME_SOURCE, tmp_path, "stock")
    lost, heat, water = _open_heat(a, stock, d["kte"])
    raining = np.abs(heat) > 1
    assert raining.sum() == 48 and lost[raining].mean() < -20 and lost.min() < -300
    assert np.abs(water).max() < 1e-8

    d, a, closed = _host(close_column_heat(gfl._SCHEME_SOURCE), tmp_path, "closed")
    exner = np.asarray(a["pi"])[0].T
    closed["rthcuten"] = ice_heat(closed["rthcuten"], closed["rqicuten"], np.where(exner > 0, exner, 1))
    lost, heat, water = _open_heat(a, closed, d["kte"])
    assert np.abs(lost).max() < 0.5 and np.abs(water).max() < 1e-8


def _deep_rain_only(scheme):
    """``pratec`` without the rain of the mid-level and shallow clouds, which hold no ice: theirs lands as a liquid."""
    total = "(((pret[(long long) i + offset_802] + pretm[(long long) i + offset_806]) + prets[(long long) i + offset_810]));"
    assert scheme.count(total) == 1
    return scheme.replace(total, "pret[(long long) i + offset_802];")


def _split(scheme, liquid):
    """The scheme with one liquid share for all precipitation that forms below freezing (its own rises from 0 at 250 K to 1 at 273 K)."""
    at = "p_liq_ice[((long long) k * stride_262 + offset_263) + (long long) i] = "
    assert scheme.count(at + "0.0f;") == 1 and scheme.count(at + "D_6088;") == 1
    return scheme.replace(at + "0.0f;", f"{at}{liquid}f;").replace(at + "D_6088;", f"{at}{liquid}f;")


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a C++ compiler")
@pytest.mark.parametrize("liquid", [0.0, 0.4, None])
def test_snow_that_never_lands_leaves_no_heat_behind(tmp_path, liquid):
    """Over frozen ground the snow that lands leaves its heat of freezing in the air.  What evaporated on the way used to
    leave it too: +3 to +5.5 W/m2 in the mean of the raining columns, 11 at worst.  24 columns of a real 12 km run, 33 K colder."""
    from woof.core import gfl_873b414 as gfl
    from woof.core.gf_closed_column import close_column_heat, ice_heat
    with np.load(ROOT / "tests/data/gfl_snow_columns.npz") as z:
        columns = {k: z[k] for k in z.files}
    text = _deep_rain_only(close_column_heat(gfl._SCHEME_SOURCE))
    d, a, cold = _host(text if liquid is None else _split(text, liquid), tmp_path, "cold", columns)
    exner = np.asarray(a["pi"])[0].T
    cold["rthcuten"] = ice_heat(cold["rthcuten"], cold["rqicuten"], np.where(exner > 0, exner, 1))
    left, heat, _ = _open_heat(a, cold, d["kte"])
    snowing = (columns["t"][0] < 273.16) & (cold["pratec"] > 0) & (np.abs(heat) > 1)
    assert snowing.sum() >= 20
    frozen = LF * cold["pratec"][snowing]
    if liquid is None:                                  # the scheme's own share, somewhere between all liquid and all ice
        assert (left[snowing] > -0.05).all() and (left[snowing] < frozen + 0.05).all()
    else:
        assert np.abs(left[snowing] - (1 - liquid) * frozen).max() < 0.05


def _supply(tmp_path, *defines):
    """cp dT + Lv dr of the boundary layer as gf.cu and g3.cu sum it over dp/g, and the captured columns."""
    d, a, (ncol, _, _) = _capture()
    nz = d["kte"]
    lev = {k: np.asarray(a[k], "f4")[0][:nz] for k in LEVELS}
    source, library = tmp_path / "supply.cpp", tmp_path / ("supply" + "".join(defines) + ".so")
    source.write_text('#include "gf_host_harness.cpp"\n' + """
extern "C" void supply(const float* lv, const float* sc, const int* ii, int n, int nz, float* out) {
    std::vector<float> lev(GF_DRV_NLEV * nz), sca(GF_DRV_NSCA);
    std::vector<int> isca(GF_DRV_NISCA);
    for (int c = 0; c < n; ++c) {
        host_gf_gfdrv_stage(lv + c * GF_DRV_NIN_LEV * nz, sc + c * GF_DRV_NIN_SCA, ii + 3 * c, lev.data(), sca.data(), isca.data(), 0, 1, nz);
        for (int k = 1; k <= nz; ++k)       // slot 22 of the driver's region, dhdt
            out[c * nz + k - 1] = gf_ws_storage[((size_t)(GFWS_SLOT_COUNT_COL + 22) * GF_KP + k) * GFWS_LANES];
    }
}
""")
    subprocess.run(["g++", "-std=c++17", "-O1", "-ffp-contract=off", "-w", "-shared", "-fPIC", *defines, f"-I{ROOT / 'woof/core/kernels'}",
                    f"-I{ROOT / 'tools/gf_wrf461_oracle'}", "-o", str(library), str(source)], check=True)
    from woof.core import gf
    named = {"qv": "q"}
    lv = np.ascontiguousarray(np.stack([lev[named.get(k, k)].T for k in gf._IN_LEV], axis=1), dtype="f4")
    one = lambda k: np.full(ncol, d[k]) if np.isscalar(d.get(k)) else np.asarray(a[k])[0]
    sc = np.zeros((ncol, len(gf._IN_SCA)), "f4")
    for n, k in enumerate(gf._IN_SCA[:4]):
        sc[:, n] = np.asarray(a[k])[0]
    sc[:, 4], sc[:, 5] = d["dt"], d["dxcell"]
    ii = np.stack([np.asarray(a["kpbl"])[0], np.ones(ncol), np.zeros(ncol)], axis=1).astype("i4")
    out = np.zeros((ncol, nz), "f4")
    ptr = lambda x: ctypes.c_void_p(np.ascontiguousarray(x).ctypes.data)
    ii = np.ascontiguousarray(ii)
    ctypes.CDLL(str(library)).supply(ptr(lv), ptr(sc), ptr(ii), ncol, nz, ptr(out))
    return out.T.astype(float), {k: v.astype(float) for k, v in lev.items()}


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a C++ compiler")
def test_the_boundary_layers_vapour_is_weighed_as_the_layer_gets_it(tmp_path):
    """The boundary-layer closure sums over dp/g, the moist air, what is given per dry air: 1/(1+r) of it reaches the layer.
    WRF leaves the factor out, 1 % and more of the vapour's share in humid air."""
    def by_hand(lev, frame):
        return 1004.0 * lev["rthblten"] * lev["pi"] + 2.5e6 * lev["rqvblten"] / frame
    wrf, lev = _supply(tmp_path)
    humid = np.abs(lev["rqvblten"]) > 1e-8
    scale = (2.5e6 * np.abs(lev["rqvblten"]) + 1004.0 * np.abs(lev["rthblten"]))[humid]
    assert humid.sum() > 100
    assert (np.abs(wrf - by_hand(lev, 1.0))[humid] / scale).max() < 1e-3        # (cp and Lv of the scheme)
    closed, _ = _supply(tmp_path, "-DGF_CLOSED_BUDGET")
    assert (np.abs(closed - by_hand(lev, 1.0 + lev["q"]))[humid] / scale).max() < 1e-3
    assert (np.abs(closed - wrf)[humid] / scale).max() > 0.01


def test_the_li_text_weighs_that_vapour_too():
    from woof.core import gf_closed_column as closed, gfl_873b414 as gfl
    text = closed.close_column_heat(gfl._SCHEME_SOURCE)
    assert text.count(closed._SUPPLY_PER_MOIST_AIR) == 1 and closed._VAPOUR_SUPPLY not in text


def test_the_edit_refuses_a_text_it_does_not_know():
    from woof.core.gf_closed_column import close_column_heat
    with pytest.raises(ValueError, match="moved"):
        close_column_heat("void nothing() {}")


@pytest.mark.gpu
@pytest.mark.parametrize("version", ["gfl_873b414", "wrf_461", "grell_devenyi"])
def test_the_forecast_adapter_closes_heat_and_water(version, monkeypatch):
    """What the physics driver receives, from the real adapter on the card."""
    cp = pytest.importorskip("cupy")
    from woof import numerics, wrf_exact
    if wrf_exact.ENABLED:
        pytest.skip("strict numerics keeps WRF's words")
    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    from woof.core.gf import GrellDevenyi, GrellFreitas
    from woof.core.gfl import GrellFreitasLi
    d, a, (ncol, _, _) = _capture()
    nz = d["kte"]
    lev = lambda k, n=nz: cp.asarray(np.ascontiguousarray(np.asarray(a[k])[0][:n].reshape(n, 1, ncol)))
    sfc = lambda k: cp.asarray(np.ascontiguousarray(np.asarray(a[k])[0].reshape(1, ncol)))
    state = SimpleNamespace(p=lev("p"), w=lev("w", nz + 1), ht=sfc("ht"), qi=cp.zeros((nz, 1, ncol), cp.float32), use_theta_m=0,
                            elapsed_seconds=144.0, rthften=None, rqvften=None)
    atmosphere = {"u": lev("u"), "v": lev("v"), "temperature": lev("t"), "qv": lev("q"), "pressure": lev("p"), "exner": lev("pi"),
                  "rho": lev("rho"), "dz": lev("dz8w"), "p_interface": lev("p8w", nz + 1)}
    driver = SimpleNamespace(rthratenlw=lev("rthraten"), rthratensw=cp.zeros_like(state.p), gf_rthdynten=lev("rthften"),
                             gf_rqvdynten=lev("rqvften"), gf_rthblten=lev("rthblten"), gf_rqvblten=lev("rqvblten"))
    fields = {k: sfc(k) for k in ("hfx", "qfx", "xland", "gsw", "kpbl")}
    cfg = SimpleNamespace(dt=float(d["dt"]), dx=float(d["dxcell"]), gf_closed_column=True, clos_choice=d["ichoice_deep"], ishallow=d["ishallow_g3"],
                          use_theta_m=0, cu_physics=93 if version == "grell_devenyi" else 3, cu_rad_feedback=False, ra_lw_physics=4, ra_sw_physics=4, spp_conv=0,
                          lightning_option=0, convtrans_avglen_m=30.0, use_adaptive_time_step=False, specified=False, nested=False, open_x=False, open_y=False)
    adapter = {"gfl_873b414": GrellFreitasLi, "wrf_461": GrellFreitas, "grell_devenyi": GrellDevenyi}[version]()
    adapter.bind_driver(driver)
    if version == "grell_devenyi":      # its save lanes, and the averages of its cloud that nothing here reads
        from woof.core import g3, gf
        zeros = lambda *shape: cp.zeros(shape, cp.float32)
        fields |= {"gd_band": cp.full((1, ncol), 2, cp.int32), "gd_lev": zeros(6, nz, 1, ncol),
                   "gd_sfc": zeros(len(gf.GD_OUT_SCA), 1, ncol), "gd_isfc": cp.zeros((len(gf.GD_OUT_ISCA), 1, ncol), cp.int32)}
        fields |= {k: zeros(1, ncol) for k in ("gd_cloud_a", "qc_cu", "gd_cloud2_a", "qi_cu", "gd_cldfr", "raincv_a", "raincv_b",
                                               "g3_diag_clock")}
        atmosphere |= {"qc": cp.zeros_like(state.p), "qi": state.qi}
        monkeypatch.setattr(g3, "run_g3_diag", lambda *_, **__: None)
        driver.fields = fields
    result = adapter(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg)
    host = lambda x: cp.asnumpy(x).reshape(nz, ncol).T
    out = {k: host(getattr(result, k)) for k in OUT[:4]}
    rain = result.pratec if version == "grell_devenyi" else result.rainc / float(d["dt"])     # a rate, or one call's amount
    out["pratec"] = cp.asnumpy(rain).reshape(ncol)
    lost, heat, water = _open_heat(a, out, nz, model_layers=True)
    assert (np.abs(heat) > 1).sum() >= 5
    # wrf_461 and Grell-Devenyi write their heat with constants of their own (cp 1004.5, latent heat 2.5e6 or 2.55e6).
    assert np.abs(lost).max() < 0.015 * np.abs(heat).max()
    assert 3600 * np.abs(water).max() < 0.01 * 3600 * out["pratec"].max()
