# SPDX-License-Identifier: Apache-2.0
"""In an engine whose tangent is binary64 (tangent_precision "f64", the gfs_v17 window's tangent), the scalar
transport and its flux limiter keep the binary32 tangent rule, so their branches are the binary32 forward's.

THE BREAKAGE THIS PREVENTS (gfs_v17 window, 240 km, GFS 2024-05-21 00Z, default path, 1 step, 4 Dec 2026): with the
transport rules run in binary64, the door's start-of-window TKE pair read 1,897.39 roundings (bar 4); with them kept
in binary32 it read -0.34. A transport rule works out the forward's values again to choose its branches. Where the
binary32 forward rounded a limiter ratio onto exactly 1, the binary64 rule sees a ratio just above or just below 1
and can take the other branch of the clamp, so its tangent is no longer the transpose of the reverse."""
from __future__ import annotations

import json
from pathlib import Path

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
from woof.hex.ad.compiled.kernels import mpas_dycore_ad   # noqa: E402

FCT = "fct_scale"
EPS32 = 2.0 ** -23
SCALE_IN, SCALE_OUT = 7, 8


def _case(n: int = 8192, seed: int = 3):
    """fct_scale on n cells (1 tracer, 1 level) whose incoming ratio the binary32 forward rounds to exactly 1.

    incoming = (maximum x density - mass) / (scale_in + 1e-20). With density 1 and scale_in set to the binary32
    value of maximum - mass, the binary32 ratio is exactly 1 (the clamp min(1, ratio) sits on its branch point),
    while the binary64 ratio is (exact maximum - mass) / (its binary32 rounding), just above or just below 1.
    The outgoing ratio, mass / 1, is well inside (0, 1)."""
    rng = np.random.default_rng(seed)
    mx = rng.uniform(1.0, 2.0, n).astype(np.float32)
    mass = rng.uniform(0.0, 0.5, n).astype(np.float32)
    exact = mx.astype(np.float64) - mass.astype(np.float64)
    num = exact.astype(np.float32)
    assert np.mean(num.astype(np.float64) != exact) > 0.5   # most cells: binary64 sees a ratio other than 1
    D = cp.asarray
    arrays = [D(np.zeros(n, np.float32)), D(mx), D(np.ones(n, np.float32)), D(mass), D(num),
              D(np.full(n, -1.0, np.float32))]
    return n, arrays


def _args(n, arrays):
    return [np.int32(1), np.int32(1), np.int32(n)] + list(arrays)


def _noop(grid, block, kargs, **kw):   # the pair needs the forward's inputs, which these values are
    return None


def _pair(tangent_precision) -> float:
    """<cot, T x> through the engine's tangent against <x, R cot> through the rule's binary32 reverse (the one the
    engine's reverse runs for this kernel), x on every input, in binary32 roundings of the pair."""
    n, arrays = _case()
    rng = cp.random.default_rng(7)
    xs = [rng.standard_normal(a.shape).astype(cp.float32) for a in arrays]
    cots = {SCALE_IN: rng.standard_normal(n), SCALE_OUT: rng.standard_normal(n)}
    kargs = _args(n, arrays)
    grid, block = ((n + 255) // 256,), (256,)
    with E.NativeCompiledAdjointEngine(tangent_precision=tangent_precision) as eng:
        eng.tl_active = True
        for a, x in zip(arrays, xs):
            eng.set_tl(a, x)
        eng.run_cuda_tl_launch(_noop, FCT, grid, block, kargs, {})
        lhs = sum(float(cp.sum(c * eng.tl_view(kargs[i]).astype(cp.float64))) for i, c in cots.items())
        eng.tl_active = False
        meta = eng._build_meta(grid, block, kargs, {})
        entry = eng.registry[FCT]
    inputs = {i: a for i, a in enumerate(kargs) if isinstance(a, cp.ndarray)}
    grads = entry.bwd(inputs, {i: c.astype(cp.float32) for i, c in cots.items()}, meta)
    rhs = sum(float(cp.sum(grads[i].astype(cp.float64) * x.astype(cp.float64)))
              for i, x in zip(range(3, 9), xs) if grads.get(i) is not None)
    return (rhs - lhs) / (EPS32 * max(abs(lhs), abs(rhs)))


def test_transport_table_is_the_generated_transport_family():
    meta = json.loads((Path(mpas_dycore_ad.GEN_DIR) / "mpas_transport_v841_ad_meta.json").read_text())
    names = {k["name"] for k in meta["kernels"]}
    assert E.TANGENT_BINARY32_KERNELS == names


def test_binary64_tangent_keeps_the_limiter_on_the_forward_branch(monkeypatch):
    # the engine's choice: the limiter's tangent in binary32 within a binary64 tangent: inside the door's bar of 4
    assert abs(_pair("f64")) <= 4.0
    # the binary32 tangent engine: the same rule, the same answer
    assert abs(_pair("f32")) <= 4.0
    # the limiter's rule in binary64: the clamp takes the other branch where the binary32 ratio was exactly 1
    monkeypatch.setattr(E, "TANGENT_BINARY32_KERNELS", frozenset())
    assert abs(_pair("f64")) > 4.0
