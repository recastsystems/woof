"""Near-dropless trace rain no longer blows up the microphysics reverse (WOOF-RDA 1.2.5). Runs without a card.

The production kernels are compiled by the host compiler, and the production wrapper runs around a stand-in scheme whose
fall term depends on rain per drop, as TEMPO's does, so its sensitivity to the rain number goes as 1 / nr.
"""
import ctypes
import re
import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip("cupy")

from woof_rda.engines.fourdvar import inner_loop_model as I, pbl_sfclay_lsm_rad_ad as P  # noqa: E402
from woof_rda.engines.fdcheck import judged  # noqa: E402

SHIM = """#include <math.h>
#define __global__
struct Dim {int x;}; static Dim blockIdx{0}, blockDim{1}, threadIdx{0};
"""


@pytest.fixture()
def kernels(tmp_path):
    cxx = shutil.which("c++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("no host C++ compiler")
    src, wraps, kinds = P._SMOOTH_TEMPO_CUDA_SRC, [], {}
    for name, text in re.findall(r'extern "C" __global__ void (\w+)\(([^)]*)\)', src):
        params = [" ".join(p.split()) for p in text.split(",")]
        names = [re.search(r"(\w+)$", p).group(1) for p in params]
        kinds[name] = ["p" if "*" in p else ("i" if " int " in f" {p} " else "f") for p in params]
        wraps.append(f'extern "C" void h_{name}(int n_, {", ".join(params)}) '
                     f'{{ for (threadIdx.x = 0; threadIdx.x < n_; ++threadIdx.x) {name}({", ".join(names)}); }}')
    lib = tmp_path / "k.so"
    subprocess.run([cxx, "-std=c++17", "-O1", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(lib), "-x", "c++", "-"],
                   input=SHIM + src + "\n".join(wraps), text=True, check=True)
    so = ctypes.CDLL(str(lib))

    def get(name):
        def launch(grid, block, args):
            c = [ctypes.c_void_p(a.ctypes.data) if k == "p" else (ctypes.c_int(int(a)) if k == "i" else ctypes.c_float(float(a)))
                 for a, k in zip(args, kinds[name], strict=True)]
            getattr(so, "h_" + name)(ctypes.c_int(int(args[0])), *c)
        return launch
    return get


class _FallScheme:
    """theta passes; rain out = qr + 1e-4 * log(nr / 1e3) where rain is present: d(qr)/d(nr) = 1e-4 / nr."""
    mp_tend_lim, dt = 10.0, 25.0

    def forward(self, theta, pressure, z, w, sp, *, keep_for_ad=True):
        self.n = sp["nr"].astype(np.float64)
        out = dict(sp, qr=(sp["qr"] + 1e-4 * np.log(self.n / 1e3)).astype(np.float32))
        return {"theta": theta, "theta0": theta, "theta_phy": theta, "species": out, "surface": None, "inside": theta > 0}

    def ad(self, rec, a_theta, a_sp, a_sfc):
        return {"theta": a_theta, "species": dict(a_sp, nr=(a_sp["nr"] + a_sp["qr"] * 1e-4 / self.n).astype(np.float32))}


@pytest.fixture()
def twin(kernels, monkeypatch):
    monkeypatch.setattr(P, "cp", np)
    monkeypatch.setattr(I, "cp", np)
    monkeypatch.setattr(P, "_get_mod", lambda key, src: type("M", (), {"get_function": staticmethod(kernels)}))
    return I.SmoothZeroTapeTempoPhase2(_FallScheme(), q_scale=5e-6)


def _state(qr, nr):
    qr, nr = np.atleast_2d(np.float32(qr)), np.atleast_2d(np.float32(nr))
    z = np.zeros_like(qr)
    return np.full_like(qr, 300.0), {"qv": z + 1e-2, "qc": z, "qr": qr, "qi": z, "qs": z, "qg": z, "ni": z, "nr": nr}


def _step(twin, th, sp):
    return twin.forward(th, th, th, th, sp, keep_for_ad=True)


def test_growth_at_near_dropless_trace_rain_is_bounded(twin):
    th, sp = _state([1.2e-7, 1.2e-7], [2.3e-6, 2.0e3])    # the spiking point of a real analysis; the same rain, sound
    rec = _step(twin, th, sp)
    seed = {k: np.zeros_like(v) for k, v in sp.items()}
    seed["qr"] = np.ones_like(th)
    a = twin.ad(rec, np.zeros_like(th), seed)["species"]["nr"]
    assert 1e-4 / 2.3e-6 > 40.0                            # the sensitivity without the floor, per drop
    assert abs(a[0, 0]) < 0.02
    assert a[0, 1] == pytest.approx(1e-4 / 2.0e3, rel=1e-3)


def test_real_rain_keeps_its_number(twin):
    q = np.geomspace(1e-7, 1e-2, 400)
    fewest = q / (P.RAIN_FLOOR_DROP_MASS / 10.0)           # the fewest drops the scheme itself keeps for this rain
    th, sp = _state(q, fewest)
    _step(twin, th, sp)
    assert np.abs(twin.phase2.n / sp["nr"] - 1.0).max() < 0.0051


def test_the_reverse_is_the_transpose_of_the_floored_step(twin):
    rng = np.random.default_rng(3)
    q = 10.0 ** rng.uniform(-7, -3, 500)
    th, sp = _state(q, q / P.RAIN_FLOOR_DROP_MASS * 10.0 ** rng.uniform(-2, 3, 500))
    rec = _step(twin, th, sp)
    y = {k: rng.normal(size=v.shape).astype(np.float32) for k, v in sp.items()}
    y["nr"] = y["nr"] * 1e-7
    a = twin.ad(rec, np.zeros_like(th), y)["species"]
    num = den = 0.0
    n_judged = 0
    for name in ("qr", "nr"):                             # centred differences of the same forward, point by point
        h = 1e-3 * sp[name]
        up, dn = (_step(twin, th, dict(sp, **{name: (sp[name] + s * h).astype(np.float32)}))["species"] for s in (1, -1))
        fd = sum((up[k].astype(np.float64) - dn[k]) * y[k] for k in ("qr", "nr"))
        got = a[name].astype(np.float64) * ((sp[name] + h).astype(np.float32).astype(np.float64) - (sp[name] - h).astype(np.float32))
        j = judged(fd)                                    # a point whose difference is exactly 0 is not judged
        n_judged += int(j.sum())
        num += ((fd - got)[j] ** 2).sum()
        den += (fd[j] ** 2).sum()
    assert n_judged > 0 and np.sqrt(num / den) < 5e-3


def test_no_rain_and_missing_drops_stay_finite(twin):
    th, sp = _state([0.0, 0.0, -1e-9, 1e-12, 1e-4], [0.0, 5.0, 5.0, 0.0, 0.0])
    twin.phase2.ad = lambda rec, at, asp, s: {"theta": at, "species": dict(asp)}
    twin.phase2.forward = lambda t, p, z, w, s, keep_for_ad=True: {"theta": t, "theta0": t, "theta_phy": t, "species": dict(s), "surface": None, "inside": t > 0}
    rec = _step(twin, th, sp)
    assert rec["species"]["nr"][0, :3].tolist() == [0.0, 5.0, 5.0]
    back = twin.ad(rec, np.zeros_like(th), {k: np.ones_like(v) for k, v in sp.items()})["species"]
    assert all(np.isfinite(v).all() for v in back.values())
    assert back["nr"][0, :3].tolist() == [1.0, 1.0, 1.0]
