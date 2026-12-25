"""The updraft-helicity maxima see a storm on either side of the equator (woof.core.uh_diag.own_hemisphere).

THE BREAKAGE THIS PREVENTS: WRF folds only positive w times zeta. A storm south of the equator turns clockwise, so
UP_HELI_MAX and its 0-1, 0-2 and 0-3 km layers stayed 0 under it: nothing on the single maps, nothing on the ensemble maps, and
a nest that follows helicity never moved. A storm and its clockwise twin (both winds reversed, the same updraft) now leave
the same numbers, each on its own side of the equator.
"""
import ctypes
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from woof import numerics
from woof.core import kernels, uh_diag

NZ, NY, NX = 24, 16, 18


def _storm(turn):
    """A rotating updraft over flat ground: ``turn`` +1 counterclockwise, -1 clockwise."""
    y, x = np.mgrid[0:NY + 1, 0:NX + 1].astype(np.float32)
    swirl = lambda y, x: np.exp(-((y - 8.0) ** 2 + (x - 9.0) ** 2) / 9.0)
    z = np.arange(NZ + 1, dtype=np.float32) * 400.0
    one = lambda *shape: np.ones(shape, np.float32)
    u = -turn * 8.0 * (y[:NY] + 0.5 - 8.0) * swirl(y[:NY] + 0.5, x[:NY])
    v = turn * 8.0 * (x[:, :NX] + 0.5 - 9.0) * swirl(y[:, :NX], x[:, :NX] + 0.5)
    w = 20.0 * swirl(y[:NY, :NX] + 0.5, x[:NY, :NX] + 0.5)
    scratch = {}
    state = SimpleNamespace(
        u=np.repeat(u[None], NZ, 0).astype(np.float32), v=np.repeat(v[None], NZ, 0).astype(np.float32),
        w=np.repeat(w[None], NZ + 1, 0).astype(np.float32), php=np.zeros((NZ + 1, NY, NX), np.float32), phb=z * np.float32(9.81),
        msfu=one(NY, NX + 1), msfv=one(NY + 1, NX), ht=np.zeros((NY, NX), np.float32),
        dn=np.full(NZ, -1.0 / NZ, np.float32), dnw=np.full(NZ, -1.0 / NZ, np.float32),
        fnm=np.full(NZ, 0.5, np.float32), fnp=np.full(NZ, 0.5, np.float32), cf1=1.5, cf2=-0.5, cf3=0.0,
        f=np.full((NY, NX), turn * 8.0e-5, np.float32),
        scratch=lambda shape, name: scratch.setdefault(name, np.zeros(shape, np.float32)), existing_scratch=scratch.get)
    for suffix in ("01", "02", "03"):
        state.scratch((NY, NX), "up_heli_max" + suffix)
    return state


def _maxima(turn):
    state = _storm(turn)
    cfg = SimpleNamespace(nz=NZ, ny=NY, nx=NX, dx=3000.0, dy=3000.0, specified=True, nested=False, open_x=False, open_y=False,
                          gsd_diagnostics=0, uh_layers=1, nwp_diagnostics=1)
    uh_diag.update_up_heli_max(state, cfg)
    return {name: state.existing_scratch("up_heli_max" + name) for name in ("", "01", "02", "03")}


def test_a_storm_and_its_southern_twin_leave_the_same_numbers(monkeypatch):
    monkeypatch.setattr(uh_diag, "own_hemisphere", lambda: True)
    north, south = _maxima(+1), _maxima(-1)
    for name, values in north.items():
        assert values.max() > 40.0, name
        np.testing.assert_array_equal(values, south[name], err_msg=name)


def test_strict_numerics_keep_wrfs_fold(monkeypatch):
    monkeypatch.setattr(numerics, "peek", lambda: "strict")
    north, south = _maxima(+1), _maxima(-1)
    # What is left in the south is the weak turning of the other sense around the storm.
    assert all(south[name].max() < 0.35 * north[name].max() for name in north)
    assert south[""][8, 9] == 0.0 < 40.0 < north[""][8, 9]


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++ to compile the kernel text for the CPU")
def test_the_two_kernels_fold_as_the_host_does(tmp_path):
    from test_noah_rain_on_snow import SHIM
    columns = "for (blockDim.x = 1, blockIdx.x = 0; blockIdx.x < ny * nx; ++blockIdx.x) "
    code = {}
    for unit, call in (("uh_diag", """extern "C" void fold(const float* uh, const float* use, float* most, float* least, const float* f,
                                       int own, int ny, int nx) { %suh_smooth_max(uh, use, most, f, own, ny, nx); }"""),
                       ("gsd_helicity", """extern "C" void fold(const float* uh, const float* use, float* most, float* least, const float* f,
                                       int own, int ny, int nx) { %sgsd_uh_fold(uh, use, most, least, f, own, ny, nx); }""")):
        (tmp_path / f"{unit}.cpp").write_text(SHIM + "using std::max;\n" + kernels.module_source(unit) + call % columns, encoding="utf-8")
        subprocess.run(["g++", "-std=c++17", "-O1", "-w", "-fPIC", "-shared", "-o", str(tmp_path / f"{unit}.so"),
                        str(tmp_path / f"{unit}.cpp")], check=True)
        code[unit] = ctypes.CDLL(str(tmp_path / f"{unit}.so")).fold
    rng = np.random.default_rng(3)
    uh = (rng.standard_normal((NY, NX)) * 140.0).astype(np.float32)
    use = (rng.random((NY, NX)) > 0.2).astype(np.float32)
    f = np.where(np.arange(NY)[:, None] < NY // 2, -8.0e-5, 8.0e-5).astype(np.float32) * np.ones((1, NX), np.float32)
    at = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    for own in (0, 1):
        most, forks, least, host = (np.zeros((NY, NX), np.float32) for _ in range(4))
        code["uh_diag"](at(uh), at(use), at(most), at(least), at(f), own, NY, NX)
        code["gsd_helicity"](at(uh), at(use), at(forks), at(least), at(f), own, NY, NX)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(uh_diag, "own_hemisphere", lambda: bool(own))
            uh_diag.apply_uh_smoother_max_np(uh, use > 0, host, f)
        inside = (slice(1, -1), slice(1, -1))
        np.testing.assert_array_equal(most[inside], host[inside])
        np.testing.assert_array_equal(forks[inside], host[inside])
        assert least.min() < 0.0 and most[1:NY // 2].max() > 0.0
