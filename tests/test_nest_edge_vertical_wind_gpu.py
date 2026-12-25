"""A nest's edge pulls its vertical wind toward the table, not toward the table over the map factor.

The boundary table holds mass * w / map factor.  WRF compares it with mass * w (relax_bdy_dry -> mass_weight takes no map
factor), so a nest whose wind equals its table was still pulled, by the map factor's distance from one.  Default
numerics divides both; strict keeps WRF's form.  The regional adjoint's copy of the kernel changes with it.
"""

import numpy as np
import pytest

from conftest import requires_gpu

NZ, NY, NX, WIDTH = 4, 20, 24, 5


def _arguments(cp, w, msft, table, *, mup=None):
    zeros = cp.zeros((NZ, NY, NX), dtype=cp.float32)
    column = lambda value: cp.full(NZ, value, dtype=cp.float32)
    plane = lambda value: cp.full((NY + 1, NX + 1), value, dtype=cp.float32)
    pack = lambda array: cp.ascontiguousarray(array.astype(cp.float32))
    west, east = pack(table[:, :, :WIDTH]), pack(table[:, :, ::-1][:, :, :WIDTH])
    south, north = pack(table[:, :WIDTH]), pack(table[:, ::-1][:, :WIDTH])
    sides = [side for value in (west, east, south, north) for side in (value, cp.zeros_like(value))]
    weights = cp.asarray([0.0, 1e-2, 7e-3, 3e-3, 0.0], dtype=cp.float32)
    frame = sum(2 * (NX - 2 * d) + 2 * (NY - 2 * d - 2) for d in range(WIDTH))
    return [zeros.copy(), zeros.copy(), cp.full((NY, NX), 9e4, dtype=cp.float32),
            cp.zeros((NY, NX), dtype=cp.float32) if mup is None else mup,
            zeros, zeros, w, zeros, column(300.0), zeros, zeros, column(1.0), column(0.0), column(0.7), column(50.0),
            msft, plane(1.0), plane(1.0), *sides, weights, weights / 5, np.float32(0.0), np.int32(WIDTH), np.int32(1),
            np.int32(WIDTH - 1), np.int32(1), np.int32(0), np.int32(0), np.int32(0), np.int32(1), np.int32(0),
            np.int32(6), np.int32(NZ), np.int32(NY), np.int32(NX), np.int32(frame), np.int32(15)]


def _fields(cp):
    rng = np.random.default_rng(7)
    w = cp.asarray(rng.normal(0, 3, (NZ, NY, NX)).astype(np.float32))
    msft = cp.asarray((1.0 + 0.03 * rng.random((NY, NX))).astype(np.float32))
    return rng, w, msft, (0.7 * 9e4 + 50.0) * w.astype(cp.float64) / msft[None]


def _forward(cp, arguments):
    from woof.core.kernels import _load_module_preserving_subnormals, module_source

    unit = _load_module_preserving_subnormals("lbc_state", module_source("lbc_state"), ("-std=c++17",))
    count = int(arguments[42]) * NZ
    unit.get_function("state_specified_relaxation")(((count + 127) // 128,), (128,), tuple(arguments))
    return arguments[0]


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("strict", [False, True])
def test_a_wind_equal_to_its_table_is_left_alone(monkeypatch, strict):
    import cupy as cp

    monkeypatch.setattr("woof.numerics.is_strict", lambda: strict)
    _, w, msft, table = _fields(cp)
    pull = float(cp.abs(_forward(cp, _arguments(cp, w, msft, table))).max())
    # The strongest weight here is 1e-2 a second: WRF's form pulls by up to 3 % of mass * w times it.
    assert pull > 5.0 if strict else pull < 0.05, pull


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("strict", [False, True])
def test_the_adjoint_and_the_tangent_follow_the_forward_kernel(monkeypatch, strict):
    import cupy as cp

    from woof.ad.regional.families.diff_lbc import handlers

    monkeypatch.setattr("woof.numerics.is_strict", lambda: strict)
    rng, w, msft, table = _fields(cp)
    arguments = _arguments(cp, w, msft, 0 * table)
    # The relaxation is linear in w when the table is zero, so its own answer is its derivative along w.
    truth = _forward(cp, list(arguments)).astype(cp.float64)
    tangent = handlers.jvp_state_specified_relaxation(None, _arguments(cp, w, msft, 0 * table), {6: w.astype(cp.float64)})[0]
    assert float(cp.abs(tangent - truth).max()) < 1e-5 * float(cp.abs(truth).max())
    cotangent = cp.asarray(rng.normal(size=(NZ, NY, NX)))
    gradients = {n: cp.zeros((NZ, NY, NX)) for n in (0, 1, 6)}
    gradients[3] = cp.zeros((NY, NX))
    handlers.bwd_state_specified_relaxation(None, _arguments(cp, w, msft, 0 * table), {0: cotangent}, gradients)
    left, right = float((cotangent * tangent).sum()), float((gradients[6] * w).sum())
    assert left == pytest.approx(right, rel=1e-6)
