# SPDX-License-Identifier: Apache-2.0
"""The compiled engine's tangent of theta_vertical_flux_f32 is the transpose of its reverse to binary32 rounding on a
column whose current and saved theta are close (the case of every dynamics substep after the first).

THE BREAKAGE THIS PREVENTS (gfs_v17 window, 240 km, GFS 2024-05-21 00Z, default path, 3 Dec 2026): the binary32
tangent formed d flux / d rw as (interpolated theta) - (interpolated saved theta), two values of about 300 K that
differ by the step's theta change, while the reverse forms the same coefficient in binary64; the tangent was off by
up to 8e-4 and the door's end-of-window ice-number pair read -195.53 roundings against a bar of 4."""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    _CARDS = cp.cuda.runtime.getDeviceCount()
except Exception:   # no driver or no visible card: these checks need one
    _CARDS = 0
if not _CARDS:
    pytest.skip("needs a CUDA card", allow_module_level=True)

from woof.hex.ad.compiled import engine as E   # noqa: E402
from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fg   # noqa: E402

KNAME = "theta_vertical_flux_f32"
EPS32 = 2.0 ** -23


def _launch_args(nlev: int = 40, ncells: int = 2048, seed: int = 3):
    rng = np.random.default_rng(seed)
    z = np.linspace(0.0, 1.0, nlev)[:, None]
    theta = (295.0 + 40.0 * z + 0.5 * rng.standard_normal((nlev, ncells))).astype(np.float32)
    # the saved theta of the substep: the current one less a step's change of 0.01 to 1 K
    theta_saved = (theta - rng.uniform(0.01, 1.0, (nlev, ncells))).astype(np.float32)
    rw = (1e-2 * rng.standard_normal((nlev + 1, ncells))).astype(np.float32)
    rw_saved = (rw + 1e-3 * rng.standard_normal((nlev + 1, ncells))).astype(np.float32)
    rw[0], rw[-1], rw_saved[0], rw_saved[-1] = 0.0, 0.0, 0.0, 0.0
    fzm = rng.uniform(0.4, 0.6, nlev + 1).astype(np.float32)
    fzp = (1.0 - fzm).astype(np.float32)
    flux = np.zeros((nlev + 1, ncells), np.float32)
    dev = [cp.asarray(a) for a in (theta, theta_saved, rw, rw_saved, fzm, fzp, flux)]
    return [np.int32(nlev), np.int32(ncells), np.float32(0.25), *dev]


def _pair(eng, entry, args, precision):
    """<cot, J x> against <J^T cot, x> in binary32 roundings of the pair, x on rw alone (argument 5)."""
    n = int(args[0]) + 1
    count = n * int(args[1])
    meta = eng._build_meta(((count + 255) // 256,), (256,), args, {})
    rng = cp.random.default_rng(7)
    x = {5: (1e-3 * rng.standard_normal(args[5].shape)).astype(cp.float32)}
    words = {"precision": precision} if precision else {}
    y = entry.jvp({i: a for i, a in enumerate(args) if isinstance(a, cp.ndarray)}, x, meta, **words)
    cot = rng.standard_normal(args[9].shape) * (1.0 + 100.0 * (rng.random(args[9].shape) < 0.01))
    lhs = float(cp.sum(cot * cp.asarray(y[9], dtype=cp.float64)))
    grads = {}

    def gv(arr, create=True):
        key = int(arr.data.ptr)
        if key not in grads:
            if not create:
                return None
            grads[key] = cp.zeros(arr.shape, dtype=cp.float64)
        return grads[key]

    def ag(arr, delta):
        gv(arr)[...] += cp.asarray(delta, dtype=cp.float64).reshape(arr.shape)
    assert fg.dispatch_fast_gather_bwd(KNAME, list(args), {9: cot.copy()}, ag, gv, mesh_cache=fg.MeshTransposeCache(),
                                       grad_dtype=cp.float64, primal_precision="f32", assume_geometry_static=True)
    rhs = float(cp.sum(grads[int(args[5].data.ptr)] * x[5].astype(cp.float64)))
    return (rhs - lhs) / (EPS32 * max(abs(lhs), abs(rhs)))


def test_theta_vertical_flux_tangent_is_the_transpose_of_its_reverse():
    assert KNAME in E.TANGENT_BINARY64_KERNELS
    args = _launch_args()
    with E.NativeCompiledAdjointEngine() as eng:
        entry = eng.registry[KNAME]
        # the engine's choice (binary64 for this kernel): inside the door's bar of 4 roundings
        assert abs(_pair(eng, entry, args, "f64")) <= 4.0
        # the binary32 form the engine no longer takes: the breakage itself, far outside the bar
        assert abs(_pair(eng, entry, args, None)) > 4.0
