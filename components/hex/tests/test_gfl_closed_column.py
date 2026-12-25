# SPDX-License-Identifier: Apache-2.0
"""GL2: Grell-Freitas-Li's column gets back the heat that froze its ice, no heat from wind the wind keeps, and each model layer
what the scheme booked for it (woof.hex.mpasphys.rrfs.gfl_closed_column).  The hand-over of both Grell-Freitas generations gives the
ice they detrain its heat of fusion (gf_plume_budget.on_model_layers).

THE BREAKAGE THIS PREVENTS: raining columns lose 28 W/m2 on average and up to 436 W/m2 of heat, and the column and the rain gauge
part by a quarter of a per cent of the convective rain.

The scheme's own text and the hand-over's, compiled for the processor, run on built columns."""
from __future__ import annotations

import ctypes as ct
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import gf_plume_budget as budget
from woof.hex.mpasphys.rrfs import cu_gfl_bf6a4b0 as gfl
from woof.hex.mpasphys.rrfs import gfl_closed_column as closed
from test_older_cumulus_budgets import NZ, _columns, _every, _library

N, G, CP, LV, DAY = 640, 9.80616, 1004.0, 2.5e6, 86400.0
RATES = ("rthcuten", "rqvcuten", "rqccuten", "rqicuten")


def _fields(c):
    f4 = np.float32
    level = lambda a: np.ascontiguousarray(np.concatenate([a[:NZ], a[NZ - 1:NZ]]).T, f4)
    f = {}
    for name in gfl.FIELDS:
        kind = np.int32 if name in gfl.INTEGER_FIELDS else f4
        f[name] = (np.zeros(1, kind) if name in gfl.SCALAR_FIELDS else np.zeros(N, kind) if name in gfl.SURFACE_FIELDS
                   else np.zeros((N, 1, NZ + 1) if name == "chem3d_in" else (N, NZ + 1), kind))
    z = np.concatenate([[0.0], np.cumsum(c["dz"][:, 0].astype(float))]); mid = 0.5 * (z[1:] + z[:-1])[:, None]
    low, rise = np.exp(-mid / 800.0) * np.ones((1, N)), 0.5 * (c["w"][1:] + c["w"][:-1])
    for name, value in dict(u=c["u"], v=0 * c["u"], t=c["t"], q=c["qv"], rho=c["rho"], p=c["p"], pi=c["pi"], dz8w=c["dz"], rqvften=5e-8 * low,
                            rthften=-np.clip(rise, 0, None) * 3e-3 + 6e-5 * low, rthblten=6e-5 * low, rqvblten=5e-8 * low, rthraten=0 * low - 2e-5).items():
        f[name] = level(value)
    f["p8w"], f["w"] = (np.ascontiguousarray(c[k].T, f4) for k in ("p8", "w"))
    for name, value in dict(xland=1 + np.arange(N) % 2, hfx=150.0, qfx=1.2e-4, gsw=500.0, dxcell=12000.0, areacell=1.247e8, kpbl=8).items():
        f[name][...] = value
    for name, value in dict(itimestep=100, dt=60.0, xlv=LV, cp=1004.5, g=G, r_v=461.6, ishallow_g3=1).items():
        f[name][...] = value
    return f


def _run(scheme, work, name, c, fields=None):
    compiler = shutil.which("g++") or pytest.skip("host C++ compiler unavailable")
    source, library = work / (name + ".cpp"), work / (name + ".so")
    source.write_text("#define GF_HOST_WITNESS\n#include <cmath>\n" + gfl._SUPPORT + scheme + gfl._ENTRY)
    subprocess.run([compiler, "-std=c++17", "-O1", "-ffp-contract=off", "-w", "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
    f, p = fields or _fields(c), lambda a: ct.c_void_p(a.ctypes.data)
    N, NZ = f["t"].shape[0], f["t"].shape[1] - 1
    where = np.array([f[k].ctypes.data for k in gfl.FIELDS], np.uint64)
    step = np.array([0 if k in gfl.SCALAR_FIELDS else f[k].strides[0] for k in gfl.FIELDS], np.uint64)
    scratch, words = np.zeros(1 << 27, np.uint8), [np.zeros(N, np.uint32), np.zeros(N, np.uint64)]
    pbl, bounds, saved = b"bl_mynnedmf", np.array([1, NZ + 1, 1, NZ + 1, 1, NZ], np.int32), np.zeros(1, np.uint32)
    ct.CDLL(str(library)).gfl_columns_host(ct.c_int(N), ct.c_int(NZ), p(where), p(step), ct.c_char_p(pbl), ct.c_longlong(len(pbl)), p(scratch),
                                           ct.c_ulonglong(scratch.size), *map(p, words), ct.c_float(12000.0), p(bounds), p(saved))
    out = {k: f[k][:, :NZ].T.astype(np.float32).copy(order="C") for k in RATES}
    for k in RATES[:2]:
        out[k] += f["sub3d_" + k][:, :NZ].T
    return out, f["pratec"].astype(float)


def _heat_and_water(c, out, rain):
    m = c["mass"]
    q = {k: out[k].astype(float) for k in RATES}
    heat = (m * (CP * c["pi"] * q["rthcuten"] + LV * q["rqvcuten"] - budget.XLF * q["rqicuten"])).sum(0)
    return heat, (m * (q["rqvcuten"] + q["rqccuten"] + q["rqicuten"])).sum(0) + rain


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    work, c = tmp_path_factory.mktemp("gfl"), _columns()
    fork, closing = _run(gfl._SCHEME_SOURCE, work, "fork", c), _run(closed.close_column_heat(gfl._SCHEME_SOURCE), work, "closed", c)
    hand = _library(budget.SOURCE, work, "hand")
    out, rain = {k: v.copy() for k, v in closing[0].items()}, closing[1]
    p, one, row = lambda a: a.ctypes.data_as(ct.c_void_p), ct.c_longlong(1), ct.c_longlong(N)
    faces = c["p8"].astype(np.float32)
    _every(hand, hand.gf_on_model_layers, N * NZ, ct.c_int(N), ct.c_int(NZ), p(c["p"]), row, one, p(faces), row, one,
           *(x for k in RATES for x in (p(out[k]), row, one)), p(c["pi"]), row, one, ct.c_float(budget.XLF / CP), ct.c_float(G / 9.81))
    return c, fork, (out, rain)


def test_the_forks_column_loses_heat_and_rains_more_than_it_loses(runs):
    c, fork, _ = runs
    heat, water = _heat_and_water(c, *fork)
    raining, ice = fork[1] * DAY > 1.0, fork[0]["rqicuten"].any(0)
    assert raining.sum() > 60 and (raining & ice).sum() > 20
    assert heat[raining].mean() < -5.0 and heat[raining].min() < -60.0
    assert abs(water[raining].sum()) > 1e-3 * fork[1][raining].sum()


def test_the_closed_column_keeps_its_heat_and_rains_what_it_loses(runs):
    c, fork, done = runs
    heat, water = _heat_and_water(c, *done)
    active = np.abs(done[0]["rthcuten"]).any(0)
    assert active.sum() > 60
    # rounding, and the scheme's top cloud face lying within the model's highest layer it touches
    assert np.abs(heat[active]).max() < 1.0 and abs(heat[active].mean()) < 0.05
    assert abs(water[active].sum()) < 2e-5 * done[1].sum() and np.abs(water[active]).max() * DAY < 0.01
    # the same columns rain: the plumes are not touched
    assert ((fork[1] > 0) == (done[1] > 0)).mean() > 0.98


def _deep_rain_only(scheme):
    """``pratec`` without the rain of the mid-level and shallow clouds, which hold no ice: theirs lands as a liquid."""
    total = "(((pret[(long long) i + offset_841] + pretm[(long long) i + offset_845]) + prets[(long long) i + offset_849]));"
    assert scheme.count(total) == 1
    return scheme.replace(total, "pret[(long long) i + offset_841];")


def _split(scheme, liquid):
    """The scheme with one liquid share for all precipitation that forms below freezing (its own rises from 0 at 250 K to 1 at 273 K)."""
    at = "p_liq_ice[((long long) k * stride_262 + offset_263) + (long long) i] = "
    assert scheme.count(at + "0.0f;") == 1 and scheme.count(at + "D_6088;") == 1
    return scheme.replace(at + "0.0f;", f"{at}{liquid}f;").replace(at + "D_6088;", f"{at}{liquid}f;")


@pytest.mark.parametrize("liquid", [0.0, 0.4, None])
def test_snow_that_never_lands_leaves_no_heat_behind(tmp_path, liquid):
    """Over frozen ground the snow that lands leaves its heat of freezing in the air.  What evaporated on the way used to leave it
    too, up to 7.5 W/m2 in these 24 columns of a real 12 km run, 33 K colder than they were."""
    with np.load(Path(__file__).parent / "data/gfl_snow_columns.npz") as z:
        real = {k: z[k] for k in z.files}
    n, f = real["t"].shape[1], {}
    for name, a in _fields(_columns()).items():
        f[name] = (np.ascontiguousarray(real[name].T.astype(a.dtype)) if name in real else a if a.shape == (1,) else a[:n].copy() if a.ndim == 1
                   else np.zeros((n, *a.shape[1:-1], real["t"].shape[0]), a.dtype))
    text = _deep_rain_only(closed.close_column_heat(gfl._SCHEME_SOURCE))
    out, rain = _run(text if liquid is None else _split(text, liquid), tmp_path, "snow", None, f)
    nz = out["rthcuten"].shape[0]
    p, face = real["p"][:nz].astype(float), real["p8w"].astype(float)
    edges = np.concatenate([face[:1], 0.5 * (p[1:] + p[:-1]), p[-1:]])        # the scheme's own layers
    column = lambda a: (a.astype(float) * (edges[:-1] - edges[1:]) / 9.81).sum(0)
    # the hand-over gives the detrained ice its heat, so ice is no entry here
    left = CP * column(out["rthcuten"] * real["pi"][:nz]) + LV * column(out["rqvcuten"])
    snowing = (real["t"][0] < 273.16) & (rain > 0)
    assert snowing.sum() >= 20
    left, frozen = left[snowing], budget.XLF * rain[snowing]
    if liquid is None:                                  # the scheme's own share, somewhere between all liquid and all ice
        assert (left > -0.05).all() and (left < frozen + 0.05).all()
    else:
        assert np.abs(left - (1 - liquid) * frozen).max() < 0.05


def test_exact_mode_keeps_the_forks_text_and_launches_nothing():
    plain, corrected = gfl.cuda_source(), gfl.cuda_source(("GL2",))
    assert plain == gfl.cuda_source(()) and "GL2" not in plain and corrected != plain and corrected.count("GL2 (") == 1
    assert closed.requested(SimpleNamespace(corrections=())) == () and closed.requested(SimpleNamespace(corrections=("WB6", "GL2"))) == ("GL2", "WB6")
    budget.on_model_layers(SimpleNamespace(corrections=("WB6",)), None, None, None, 64, 55, finding="GL2")      # would fail on None


def test_a_changed_source_is_refused():
    for gone in (closed._WIND_HEAT, closed._MELTING_LINE):
        with pytest.raises(RuntimeError, match="GL2"):
            closed.close_column_heat(gfl._SCHEME_SOURCE.replace(gone, " ", 1))


def test_both_fork_tables_run_it_and_the_pack_holds_its_kernel():
    from woof.hex.mpasphys.rrfs.fork_corrections import FORK_CORRECTIONS
    from woof.hex.physics_suites import load_table
    assert FORK_CORRECTIONS["GL2"]["schemes"] == ("cu_grell_freitas_li",) and "GL2" in gfl.CORRECTIONS
    for route in ("mpasphys_rrfs", "mpasphys_rrfs_44c0849"):
        assert "GL2" in load_table()[route]["slots"]["convection"]["cuda_entries"]["cu_grell_freitas_li"]["corrections"]
    from pathlib import Path
    import woof.hex
    rows = (Path(woof.hex.__file__).parent / "cuda_backend/aot_build.py").read_text()
    assert re.search(r'for gfl_corrections in \(\(\), \("GL2", "WB6"\)\)', rows)
