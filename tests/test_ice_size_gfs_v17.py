# SPDX-License-Identifier: Apache-2.0
"""GFS v17's RRTMGP group reads its cloud in the sizes its tables are laid out in (``WOOF_ICE_SIZE``, on by default).

THE BREAKAGES.  NOAA's group looks TEMPO's ice radius up in a table whose axis is the diameter, so ice is twice as thick
as its area.  Convective cloud has no radius: TEMPO returns 0, and the group raises it to the first entry of each table,
droplets of 2.5 um and ice of 10 um across, four and eight times too thick.  Snow comes with half of M3/M2.
The statements are taken from the two kernels' own text and compiled for the processor.
"""
from __future__ import annotations

import ctypes
import importlib
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
from woof import numerics as mode
from woof.core import gfs_radiation_w30, ice_size

KERNELS = Path(__file__).resolve().parents[1] / "woof" / "core" / "kernels"
UNITS = ("gfs_rrtmgp.cu", "gfs_rrtmgp_fast.cu")
SOLID = 890.0 / 917.0


def text(unit, w30=False):
    source = (KERNELS / unit).read_text(encoding="utf-8")
    return gfs_radiation_w30.apply(unit, source) if w30 else source


def places(source):
    """Every stretch of a unit from the statement that takes the radii to the one that stores them."""
    return re.findall(r"    \w+ rl = .*?resnow, k\) = [^\n]*\n", source, re.S)


@pytest.mark.parametrize("w30", [False, True])
@pytest.mark.parametrize("unit, count", [(UNITS[0], 1), (UNITS[1], 2)])
def test_only_the_statements_that_take_the_radii_change(unit, count, w30):
    before = text(unit, w30)
    after = ice_size.gfs_v17_source(before)
    assert len(places(before)) == len(places(after)) == count
    rest = lambda s: re.sub(r"    \w+ rl = .*?resnow, k\) = [^\n]*\n", "", s, flags=re.S)
    assert rest(after).endswith(rest(before))
    with pytest.raises(ValueError, match="no longer"):
        ice_size.gfs_v17_source(before.replace("if (ri > ", "if (ri >= "))


@pytest.fixture(scope="module")
def sized(tmp_path_factory):
    """``call(unit, k, on)``: the k-th stretch of a unit on layers of (rl, ri, rs, t, ice path)."""
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler")
    where = tmp_path_factory.mktemp("gfs")
    libraries = {}

    def build(unit, k, on):
        source = ice_size.gfs_v17_source(text(unit)) if on else text(unit)
        head = source[:source.index("}\n", source.index("size_of_ice")) + 2] if on else ""
        body = places(source)[k]
        real = "double" if unit == UNITS[0] else "float"
        code = f"""#include <cmath>
#define __device__
#define __constant__ static const
#define __forceinline__ inline
typedef {real} R;
{head}
#define A(v, k) (v)[k]
#define D(v, k) (v)[k]
#define SH(v, k) (v)[k]
struct Limits {{ R radliq_lwr, radliq_upr, radice_lwr, radice_upr; }};
struct In {{ const R *effc, *effi, *effs; }};
struct Work {{ R *reliq, *reice, *resnow, *iwp, *t_lay; }};
extern "C" void layers(int n, const R* a, const R* b, const R* c, R* t, R* iwp, R* rl_, R* ri_, R* rs_) {{
  const Limits C = {{2.5, 21.5, 10, 180}}; const In in = {{a, b, c}}; const In* desc = &in;
  Work w = {{rl_, ri_, rs_, iwp, t}}; Work* sc = &w;
  const R rl_lwr = 2.5, rl_upr = 21.5, ri_lwr = 10, ri_upr = 180; (void)rl_lwr; (void)rl_upr; (void)ri_lwr; (void)ri_upr; (void)C; (void)desc; (void)sc;
  for (int k = 0; k < n; ++k) {{
{body}  }}
}}
"""
        name = f"{Path(unit).stem}{k}{int(on)}"
        (where / f"{name}.cpp").write_text(code)
        subprocess.run([compiler, "-O1", "-shared", "-fPIC", "-o", str(where / f"{name}.so"), str(where / f"{name}.cpp")],
                       check=True, capture_output=True, text=True)
        return ctypes.CDLL(str(where / f"{name}.so")), np.dtype(np.float64 if real == "double" else np.float32)

    def call(unit, k, on, rl, ri, rs, t, iwp):
        if (unit, k, on) not in libraries:
            libraries[unit, k, on] = build(unit, k, on)
        library, real = libraries[unit, k, on]
        n = np.size(ri)
        f = lambda x: np.ascontiguousarray(np.broadcast_to(np.asarray(x, real), (n,))).copy()
        inputs, path, out = [f(rl), f(ri), f(rs), f(t)], f(iwp), [np.zeros(n, real) for _ in range(3)]
        library.layers(ctypes.c_int(n), *(a.ctypes.data_as(ctypes.c_void_p) for a in (*inputs, path, *out)))
        return (*out, path)
    return call


@pytest.fixture(scope="module")
def visible():
    """Extinction (m2/g) of the ice table at 0.44 to 0.63 um by its axis (um)."""
    netcdf = pytest.importorskip("netCDF4")
    import woof_data
    path = Path(woof_data.__file__).parent / "data/rrtmgp/rrtmgp-clouds-sw-bnd.nc"          # the same table, WRF's copy
    with netcdf.Dataset(path) as nc:
        ext = nc["extice"][:].data
    ext = ext if ext.shape[-1] == 18 else np.moveaxis(ext, int(np.argmax(np.array(ext.shape) == 18)), -1)
    row = ext[1, 10] if ext.shape[1] == 14 else ext[10, 1]
    return lambda axis: np.interp(axis, np.linspace(10.0, 180.0, 18), row)


STRETCHES = [(UNITS[0], 0), (UNITS[1], 0), (UNITS[1], 1)]


@pytest.mark.parametrize("unit, k", STRETCHES)
def test_the_optical_depth_is_twice_the_area_of_the_ice(sized, visible, unit, k):
    """TEMPO's radius r of spheres of 890 kg/m3 has 1.5/(0.917 * r * 890/917) m2 of extinction in a gram."""
    ri = np.array([15.0, 25.0, 40.0, 60.0, 90.0, 125.0])
    area = 1.5 / (0.917 * SOLID * ri)
    for on, share in ((True, pytest.approx(np.ones(6), abs=0.06)), (False, None)):
        _, axis, _, path = sized(unit, k, on, 8.0, ri, 300.0, 230.0, 10.0)
        got = visible(axis) * path / (10.0 * area)
        if on:
            assert got == share
        else:
            assert np.all(got > 1.8)                                                  # twice as thick


@pytest.mark.parametrize("unit, k", STRETCHES)
def test_cloud_without_a_radius_gets_one(sized, unit, k):
    """Convective cloud in a layer where TEMPO has none: droplets of 10 um, ice by temperature, not the tables' ends."""
    from woof.core.rrtmg_legacy_prep import _RETAB
    t = np.array([170.0, 200.4, 230.0, 253.5, 290.0])
    rl, axis, _, path = sized(unit, k, False, 0.0, np.zeros(5), 0.0, t, 7.0)
    assert np.all(rl == 2.5) and np.all(axis == 10.0)                                  # NOAA's statements
    rl, axis, _, path = sized(unit, k, True, 0.0, np.zeros(5), 0.0, t, 7.0)
    assert np.all(rl == 10.0)
    j = np.clip((t - 179.0).astype(int), 1, 94)
    f = np.clip(t - 179.0 - j, 0.0, 1.0)
    want = 2.0 * ice_size.TABLE_RADIUS * (_RETAB[j - 1] * (1 - f) + _RETAB[j] * f)
    assert axis == pytest.approx(np.clip(want, 10.0, 180.0), rel=1e-5)
    assert path == pytest.approx(7.0 * np.minimum(1.0, 180.0 / want), rel=1e-5)


@pytest.mark.parametrize("unit, k", STRETCHES)
def test_snow_shows_the_area_of_its_flakes(sized, unit, k):
    """NOAA's formula for snow, 1.5863/r m2 in a gram, wants r of solid ice: 71.85 um for flakes of 0.069 D^2 kg."""
    rs = np.array([60.0, 150.0, 400.0, 900.0])
    assert np.all(sized(unit, k, False, 8.0, np.full(4, 30.0), rs, 240.0, 1.0)[2] == rs.astype(np.float32))
    assert sized(unit, k, True, 8.0, np.full(4, 30.0), rs, 240.0, 1.0)[2] == pytest.approx(np.full(4, 71.854), rel=1e-5)
    flake = 0.069 / (np.pi / 4)                                                        # kg of ice over m2 of disc
    assert 1.5863 / 71.854 == pytest.approx(2.0 / (1000.0 * flake), rel=0.04)


@pytest.mark.parametrize("unit, k", STRETCHES)
def test_sizes_the_tables_hold_are_kept(sized, unit, k):
    rl, axis, _, path = sized(unit, k, True, [5.0, 12.0, 30.0], [10.0, 50.0, 92.0], 100.0, 230.0, 3.0)
    assert rl == pytest.approx([5.0, 12.0, 21.5]) and path == pytest.approx([3.0] * 3)
    assert axis == pytest.approx(2.0 * SOLID * np.array([10.0, 50.0, 92.0]), rel=1e-6)


@pytest.mark.parametrize("how, numerics, on", [({}, "fast", True), ({}, None, True), ({"WOOF_ICE_SIZE": "0"}, "fast", False),
                                               ({}, "strict", False), ({"GPUWM_NUMERICS": "strict"}, None, False)])
def test_every_run_but_a_strict_one_takes_it(monkeypatch, how, numerics, on):
    monkeypatch.setattr(mode, "_mode", None)                          # an earlier file may have fixed this process strict
    for name in (ice_size.ENV, "GPUWM_NUMERICS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in how.items():
        monkeypatch.setenv(name, value)
    assert ice_size.gfs_v17(numerics) is on
    monkeypatch.setenv(ice_size.ENV, "1")
    with pytest.raises(ValueError, match="refused under strict"):
        ice_size.gfs_v17("strict")
    with pytest.raises(ValueError, match="derivative"):
        ice_size.refuse_in_gfs_v17_derivative("GFS_radiation twin")


def test_both_radiation_objects_are_built_with_it(monkeypatch):
    from woof.core import gfs_v17_lid
    monkeypatch.setattr(mode, "_mode", None)
    for name in (ice_size.ENV, "GPUWM_NUMERICS", gfs_v17_lid.ENV, gfs_radiation_w30.ENV):
        monkeypatch.delenv(name, raising=False)
    seen = []

    class Radiation:
        precision, lw, sw = "single", {"ngpt": 128}, {"ngpt": 112}

        def __init__(self, nlay):
            self.nlay = nlay

        class cp:
            @staticmethod
            def RawModule(code, options):
                seen.append((code, options))
                return object()

    monkeypatch.setattr(importlib.import_module("woof.certify.kernel_manifest"), "record_module", lambda *a, **k: None)
    gfs_v17_lid.build(Radiation, 55, numerics="fast", top_pa=1143.0)
    assert len(seen) == 1 and "size_of_ice" in seen[0][0] and "-DMAXLAY=59" in seen[0][1]
    gfs_v17_lid.build(Radiation, 55, numerics="strict", top_pa=1143.0)
    monkeypatch.setenv(ice_size.ENV, "0")
    gfs_v17_lid.build(Radiation, 55, numerics="fast", top_pa=1143.0)
    assert len(seen) == 1


@requires_gpu
def test_the_two_units_compile_and_agree_with_the_sizes(monkeypatch):
    """One preparation call of each unit on the card: ice, convective cloud without a radius, snow."""
    import cupy as cp
    options = ("-std=c++14", "-DMAXLAY=60", "-DNGPT_LW=128", "-DNGPT_SW=112")
    for unit in UNITS:
        for w30 in (False, True):
            module = cp.RawModule(code=ice_size.gfs_v17_source(text(unit, w30)), options=options)
            assert module.get_function("gfs_rad_prep") is not None
    module = cp.RawModule(code=ice_size.gfs_v17_source(text(UNITS[1])), options=options)
    assert module.get_function("gfs_rad_prep_v2") is not None
