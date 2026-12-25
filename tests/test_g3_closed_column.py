"""Grell 3D's column code (cu_physics = 5) closes heat and water under ``gf_closed_column``.

The breakage this prevents: WRF v4.6.1's module_cu_g3.F shares Grell-Devenyi's faults (tests/test_gd_closed_column.py) and
adds one. Under its own comment "take out cloud liquid water for detrainment" (:1606-1628) it forms qco - qrco and then
hands on qco, so the cloud water a plume leaves behind is given once as cloud and once more as vapour.

The kernel is built for the CPU behind the shim of the Grell-Devenyi harness and run on the real 12 km columns of the native
Grell-Freitas-Li capture.

The second test judges what comes after the column (g3_spread): WRF shares the heating with the neighbours, caps it at 200 K
a day where it arrives and cuts the rain of that one cell, which lost 4 to 5 % of the rain's water over a real 12 km domain.
"""
import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools/gfl_873b414")]
CALL = """
extern "C" void columns(int n, int nz, const float* a, const float* w, const float* s, const int* kp, float* apr, float* lev,
                        float* sfc, int* isfc, float* xf, float* pr) {
    int slots = 0; g3_slot_count(&slots);
    std::vector<float> ws((size_t)slots * (nz + 1));
    for (int c = 0; c < n; ++c)
        g3_column(a, w, s, kp, apr, lev, sfc, isfc, xf, pr, ws.data(), 1, c, n, 1, nz, 0, n - 1, 0, 0, 0, 1, 0, 1, 60.f,
                  12000.f, 2.5e6f, 7.f * 287.f / 2.f, 9.81f, 461.6f);
}
extern "C" void supply(int n, int nz, const float* a, const float* w, const float* s, const int* kp, float* apr, float* lev,
                       float* sfc, int* isfc, float* xf, float* pr, float* out) {
    int slots = 0; g3_slot_count(&slots);
    std::vector<float> ws((size_t)slots * (nz + 1));
    for (int c = 0; c < n; ++c) {
        g3_column(a, w, s, kp, apr, lev, sfc, isfc, xf, pr, ws.data(), 1, c, n, 1, nz, 0, n - 1, 0, 0, 0, 1, 0, 1, 60.f,
                  12000.f, 2.5e6f, 7.f * 287.f / 2.f, 9.81f, 461.6f);
        for (int k = 1; k <= nz; ++k) out[c * nz + k - 1] = ws[(size_t)G3S_dhdt * (nz + 1) + k];
    }
}
extern "C" void shared(int nx, int ny, int nz, int avedx, const float* a, const float* w, const float* s, const int* kp, float* apr,
                       float* lev, float* sfc, int* isfc, float* xf, float* pr, float* rt, float* rq, float* rc, float* ri,
                       float* rain, float* rate) {
    int slots = 0; g3_slot_count(&slots);
    std::vector<float> ws((size_t)slots * (nz + 1));
    const int band = (nx - 8) * (ny - 8);
    const size_t p = (size_t)nx * ny, f = p * nz;
    for (int c = 0; c < band; ++c)
        g3_column(a, w, s, kp, apr, lev, sfc, isfc, xf, pr, ws.data(), 1, c, nx, ny, nz, 4, nx - 5, 4, ny - 5, 0, avedx, 0, 1,
                  60.f, 12000.f, 2.5e6f, 7.f * 287.f / 2.f, 9.81f, 461.6f);
    for (size_t k = 0; k < f; ++k) { rc[k] = lev[5 * f + k]; ri[k] = lev[6 * f + k]; }
    for (size_t k = 0; k < p; ++k) { rain[k] = sfc[k]; rate[k] = sfc[p + k]; }
#ifdef G3_CLOSED_BUDGET
    std::vector<float> cut(p, 0.f);
#define G3_SHARED , a + 4 * f, cut.data()
#else
#define G3_SHARED
#endif
    for (int c = 0; c < band; ++c)
        g3_spread(lev, a + 5 * f, a + 3 * f, rt, rq, rc, ri, rain, rate, ws.data(), 1, c, nx, ny, nz, 4, nx - 5, 4, ny - 5,
                  avedx, 1, 60.f G3_SHARED);
#ifdef G3_CLOSED_BUDGET
    for (size_t c = 0; c < p; ++c) {
        blockIdx.x = (int)c;
        g3_rain_share(lev, a + 4 * f, s, cut.data(), rc, ri, rain, rate, nx, ny, nz, avedx, 1);
    }
    blockIdx.x = 0;
#endif
}
"""


def _library(tmp_path, *defines):
    shim = (ROOT / "tools/gd_wrf461_oracle/gd_host_harness.cpp").read_text(encoding="utf-8")
    source, library = tmp_path / "g3.cpp", tmp_path / ("g3" + "".join(defines) + ".so")
    source.write_text(shim[:shim.index("static FILE* fin;")].replace("gd.cu", "g3.cu") + CALL, encoding="utf-8")
    subprocess.run(["g++", "-std=c++17", "-O2", "-ffp-contract=off", "-w", "-shared", "-fPIC", *defines,
                    f"-I{ROOT / 'woof/core/kernels'}", "-o", str(library), str(source)], check=True)
    return ctypes.CDLL(str(library))


def _real_columns():
    from woof.core import g3
    from replay_gfl import read_pre
    d, a, (ncol, _, _) = read_pre(ROOT / "tests/data/oracles/gfl_wrf480_strict239/pre.bin")
    nz = d["kte"]
    level = lambda k: np.asarray(a[k])[0][:nz].reshape(nz, 1, ncol).astype("f4")
    surface = lambda k: np.asarray(a[k])[0].reshape(1, ncol).astype("f4")
    pi = level("pi")
    lanes = {"u": level("u"), "v": level("v"), "t": level("t"), "q": level("q"), "p": level("p"), "pi": pi, "rho": level("rho"),
             "rthften": (level("rthften") + level("rthraten") + level("rthblten")) * pi,
             "rqvften": level("rqvften") + level("rqvblten"), "rthblten": level("rthblten"), "rqvblten": level("rqvblten")}
    lev_in = np.ascontiguousarray(np.stack([lanes[k] for k in g3.LEV_IN]))
    p8w = np.asarray(a["p8w"])[0][0].reshape(1, ncol).astype("f4")
    sfc_in = np.ascontiguousarray(np.stack([p8w, surface("ht"), surface("xland"), surface("gsw")]))
    return lev_in, np.ascontiguousarray(level("w")), sfc_in, np.asarray(a["kpbl"])[0].reshape(1, ncol).astype("i4")


def _layer_mass(lev_in, sfc_in):
    p = lev_in[4].astype(float)
    edges = np.concatenate([0.5 * (sfc_in[:1] + p[:1]), 0.5 * (p[1:] + p[:-1]), p[-1:]])
    return (edges[:-1] - edges[1:]) / 9.81


def _open(tmp_path, *defines):
    """Per raining column: heat + Lv dq over the heating, and water made over the rain."""
    from woof.core import g3
    lev_in, w, sfc_in, kpbl = _real_columns()
    _, nz, _, ncol = lev_in.shape
    zeros = lambda *shape: np.zeros(shape, "f4")
    lev, sfc = zeros(len(g3.LEV_OUT), nz, 1, ncol), zeros(len(g3.SFC_OUT), 1, ncol)
    arrays = (lev_in, w, sfc_in, kpbl,
              zeros(8, 1, ncol), lev, sfc, np.zeros((len(g3.ISFC_OUT), 1, ncol), "i4"), zeros(144, 1, ncol), zeros(144, 1, ncol))
    _library(tmp_path, *defines).columns(ncol, nz, *(ctypes.c_void_p(x.ctypes.data) for x in arrays))
    out = {k: lev[n, :, 0].astype(float) for n, k in enumerate(g3.LEV_OUT)}
    mass = _layer_mass(lev_in, sfc_in)[:, 0]
    total = lambda x: (x * mass).sum(0)
    heat = 1004.5 * total(out["cugd_tten"] + out["cugd_ttens"])
    vapour = total(out["cugd_qvten"] + out["cugd_qvtens"])
    rain = sfc[g3.SFC_OUT.index("pratec_g3"), 0].astype(float)
    water = vapour + total(out["rqccuten_g3"]) + total(out["rqicuten_g3"]) + rain
    on = rain > 0
    assert on.sum() >= 5
    return (heat + 2.5e6 * vapour)[on] / heat[on], water[on] / rain[on]


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a C++ compiler")
def test_the_closed_column_makes_no_heat_and_no_water(tmp_path):
    heat, water = _open(tmp_path)
    print(np.round(heat, 4), np.round(water, 4))
    assert np.abs(heat).max() > 0.03 and np.median(np.abs(water)) > 0.03      # WRF's words
    heat, water = _open(tmp_path, "-DG3_CLOSED_BUDGET")
    print(np.round(heat, 4), np.round(water, 4))
    assert np.abs(heat).max() < 1e-3 and np.abs(water).max() < 0.015


def _shared(tmp_path, avedx, *defines):
    """Per capture column, 4 x 4 of it raining amid the same air at rest: heat and water of the whole domain over its heating
    and its rain, and the part of the rain the cap leaves."""
    from woof.core import g3
    lev_in, w, sfc_in, kpbl = _real_columns()
    _, nz, _, ncol = lev_in.shape
    n = 24
    library, books = _library(tmp_path, *defines), []
    for wet in range(ncol):
        f4 = lambda *shape: np.zeros(shape, "f4")
        put = lambda x: np.ascontiguousarray(np.broadcast_to(x[..., 0, wet][..., None, None], x.shape[:-2] + (n, n)).copy())
        inputs, up, ground, layer = put(lev_in), put(w), put(sfc_in), put(kpbl)
        calm = np.ones((n, n), bool); calm[10:14, 10:14] = False
        inputs[7:, :, calm] = 0.0; up[:, calm] = 0.0        # no forcing, no convection, the same air
        lev, sfc = f4(len(g3.LEV_OUT), nz, n, n), f4(len(g3.SFC_OUT), n, n)
        out = [f4(nz, n, n) for _ in range(4)] + [f4(n, n), f4(n, n)]
        arrays = (inputs, up, ground, layer, f4(8, n, n), lev, sfc, np.zeros((len(g3.ISFC_OUT), n, n), "i4"),
                  f4(144, n, n), f4(144, n, n), *out)
        library.shared(n, n, nz, avedx, *(ctypes.c_void_p(x.ctypes.data) for x in arrays))
        theta, vapour, cloud, ice, _, rate = (x.astype(float) for x in out)
        before = float(sfc[g3.SFC_OUT.index("pratec_g3")].sum())
        if before <= 0:
            continue
        mass = _layer_mass(inputs, ground)
        warming = theta * inputs[5]
        heat = 1004.5 * (warming * mass).sum()
        water = ((vapour + cloud + ice) * mass).sum() + rate.sum()
        assert np.abs(warming).max() * 86400 < 200.1
        books.append((100 * (heat + 2.5e6 * (vapour * mass).sum()) / heat, 100 * water / rate.sum(), rate.sum() / before))
    return np.array(books)


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a C++ compiler")
@pytest.mark.parametrize("avedx", [1, 3])
def test_the_cap_on_the_shared_heating_loses_no_rain(tmp_path, avedx):
    wrf = _shared(tmp_path, avedx)
    closed = _shared(tmp_path, avedx, "-DG3_CLOSED_BUDGET")
    print(np.round(wrf, 2), np.round(closed, 4), sep="\n")
    assert len(closed) >= 5 and np.abs(wrf[:, 1]).max() > 2             # WRF's words
    assert np.abs(closed[:, :2]).max() < 0.01
    if avedx == 1:
        assert closed[:, 2].min() < 0.96 and closed[:, 2].max() > 0.9999     # capped columns and untouched ones


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a C++ compiler")
def test_the_boundary_layers_vapour_is_weighed_as_the_layer_gets_it(tmp_path):
    """The boundary-layer closure sums cp dT + Lv dr over dp/g, the moist air; dr is given per dry air (tests/test_gf_closed_column.py)."""
    lev_in, w, sfc_in, kpbl = _real_columns()
    _, nz, _, ncol = lev_in.shape
    heat = 1004.5 * lev_in[9, :, 0].astype(float) * lev_in[5, :, 0]
    vapour = 2.5e6 * lev_in[10, :, 0].astype(float)
    humid = np.abs(vapour) > 0.02
    seen = {}
    for defines in ((), ("-DG3_CLOSED_BUDGET",)):
        library = _library(tmp_path, *defines)
        seen[defines] = np.zeros((ncol, nz), "f4")
        zeros = lambda *shape: np.zeros(shape, "f4")
        arrays = (lev_in, w, sfc_in, kpbl, zeros(8, 1, ncol), zeros(9, nz, 1, ncol), zeros(7, 1, ncol),
                  np.zeros((4, 1, ncol), "i4"), zeros(144, 1, ncol), zeros(144, 1, ncol), seen[defines])
        library.supply(ncol, nz, *(ctypes.c_void_p(x.ctypes.data) for x in arrays))
        frame = 1 + (lev_in[3, :, 0].astype(float) if defines else 0.0)
        got = seen[defines].T
        assert humid.sum() > 100
        assert (np.abs(got - heat - vapour / frame)[humid] / (np.abs(heat) + np.abs(vapour))[humid]).max() < 1e-4
    change = np.abs(seen[()] - seen[("-DG3_CLOSED_BUDGET",)]).T[humid] / np.abs(vapour)[humid]
    assert change.max() > 0.01
