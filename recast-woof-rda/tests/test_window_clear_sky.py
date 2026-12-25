"""A cloudless column of the window's radiation has no cloud (up to 1.2.11 it had one of optical depth 1.6). No card needed."""
import ctypes
import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip("cupy")
from woof_rda.engines.fourdvar.pbl_sfclay_lsm_rad_ad import _RAD_CUDA_SRC  # noqa: E402

NZ = 50
CXX = shutil.which("c++") or shutil.which("g++")
pytestmark = pytest.mark.skipif(CXX is None, reason="needs a C++ compiler")
HOST = """
#include <cmath>
#define __device__
#define __global__
#define __forceinline__ inline
#define __restrict__
struct One { int x; };
static One blockIdx{0}, blockDim{1}, threadIdx{0};
"""
IN = ("theta", "qv", "qc", "qi", "qs", "qg", "rho", "exner", "dz", "dp", "tskin", "cosz", "keep")


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    d = tmp_path_factory.mktemp("rad")
    (d / "rad.cpp").write_text(HOST + _RAD_CUDA_SRC)
    subprocess.run([CXX, "-std=c++17", "-O2", "-shared", "-fPIC", "-o", str(d / "rad.so"), str(d / "rad.cpp")], check=True)
    return ctypes.CDLL(str(d / "rad.so"))


def column(cosz=0.95):
    z = np.linspace(100.0, 19900.0, NZ)
    p = 1e5 * np.exp(-z / 8000.0)
    ex = (p / 1e5) ** (287.0 / 1004.5)
    t = np.maximum(300.0 - 6.5e-3 * z, 215.0)
    c = dict(theta=t / ex, qv=0.014 * np.exp(-z / 2500.0), rho=p / 287.0 / t, exner=ex, dz=np.full(NZ, 400.0),
             dp=9.81 * p / 287.0 / t * 400.0, tskin=[302.0], cosz=[cosz], keep=[1.0])
    c.update({k: np.zeros(NZ) for k in ("qc", "qi", "qs", "qg")})
    return {k: np.asarray(v, np.float32) for k, v in c.items()}


def _call(fn, head, arrays):
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    fn(ctypes.c_int(NZ), ctypes.c_int(1), ctypes.c_float(20.0), *(p(a) for a in head), ctypes.c_int(1), *(p(a) for a in arrays))


def forward(lib, c):
    out, sw, lw = np.zeros(NZ, np.float32), np.zeros(1, np.float32), np.zeros(1, np.float32)
    _call(lib.rad_swlw_fwd_f32, [c[k] for k in IN], (out, sw, lw))
    return out, float(sw[0]), float(lw[0])


@pytest.mark.parametrize("cosz", [0.95, 0.2])
def test_no_water_is_no_cloud(lib, cosz):
    c = column(cosz)
    sun = forward(lib, c)[1]
    mu = 0.03 * np.log1p(np.exp(np.float64(cosz) / 0.03))
    vapour_cm = 0.1 * float((c["rho"] * c["dz"] * c["qv"]).sum())
    clear = 1361.0 * mu * 0.78 * np.exp(-0.08 / (mu + 0.08) - 0.035 * (vapour_cm + 0.05) ** 0.3)
    assert sun == pytest.approx(clear, rel=2e-3)          # before: 0.84 of it at midday, 0.63 with a low sun


def test_a_real_cloud_still_dims_the_sun(lib):
    c = column()
    clear = forward(lib, c)[1]
    c["qc"][3:8] = 3e-4
    assert forward(lib, c)[1] < 0.35 * clear


def test_the_backward_sweep_is_the_slope_of_the_forward_one(lib):
    c = column()
    c["qc"][3:6], c["qi"][25:30], c["qs"][18:22] = 1.5e-6, 2e-6, 8e-7
    adj = {k: np.zeros(1 if k == "tskin" else NZ, np.float32) for k in ("theta", "qv", "qc", "qi", "qs", "qg", "tskin", "rho", "exner", "dp")}
    _call(lib.rad_swlw_ad_f32, [c[k] for k in IN], [np.zeros(NZ, np.float32), np.ones(1, np.float32), np.zeros(1, np.float32), *adj.values()])
    for k, step in (("qc", 4e-7), ("qi", 4e-7), ("qs", 4e-7), ("qv", 0.05 * c["qv"])):
        d = np.broadcast_to(np.asarray(step, np.float32), NZ)
        up, down = ({**c, k: c[k] + s * d} for s in (np.float32(1), np.float32(-1)))
        true = (forward(lib, up)[1] - forward(lib, down)[1]) / 2
        assert float((adj[k] * d).sum()) == pytest.approx(true, rel=0.03), k
