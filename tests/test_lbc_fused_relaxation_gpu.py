"""The one-pass held relaxation (``clear_specified == 2``) against the two-call form it replaces.

The two-call form: a held call (``clear_specified=True``) into a zeroed buffer, then an apply call that
adds it (``add_held``).  The one pass writes the same words, signed zeros included: the specified rows get
``specified + 0``, the relaxed frame ``tend + held``, the interior ``tend + 0``.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from conftest import requires_gpu

from test_nest_coupler import _DeviceState, _State, _run

pytestmark = [requires_gpu, pytest.mark.gpu]


@pytest.fixture(autouse=True)
def _default_paths(monkeypatch):
    """Take the default (fast numerics) paths without switching the process's numerics.

    The battery runs strict numerics (tests/conftest.py), where these paths stand down.  Switching
    the mode inside the process would leave kernels compiled in one mode for later tests of the other,
    so the tests read the mode as fast only where these paths ask; every kernel compiles with the
    same options in both arms of each comparison.
    """
    from woof import numerics
    monkeypatch.setattr(numerics, "is_strict", lambda: False)

_TARGET = {"theta": "thp", "phi": "php"}


def _state(cp, rng, nx=40, ny=33):
    run = _run(nx, ny, nested=True, grid_id=2)
    host = _State(run, moisture_fields=("qv",))
    for name in ("u", "v", "w", "thp", "php", "qv"):
        value = getattr(host, name)
        value[...] = rng.normal(0.0, 2.0, value.shape).astype(np.float32)
    host.mup[...] = rng.normal(0.0, 200.0, host.mup.shape).astype(np.float32)
    host.msft[...] = rng.uniform(0.9, 1.1, host.msft.shape).astype(np.float32)
    return run, _DeviceState(host, cp)


def _boundary(cp, rng, shape, width):
    from woof.ingest.lateral_bc import _DeviceFieldBoundary, _DeviceSideBoundary
    nz, ny, nx = shape

    def side(s):
        value = rng.normal(0.0, 2.0, s).astype(np.float32)
        tendency = rng.normal(0.0, 0.01, s).astype(np.float32)
        value.flat[::7] = -0.0                  # specified rows that are negative zero
        tendency.flat[::7] = -0.0
        return _DeviceSideBoundary(cp.asarray(value), cp.asarray(tendency))

    return _DeviceFieldBoundary(west=side((nz, ny, width)), east=side((nz, ny, width)),
                                south=side((nz, width, nx)), north=side((nz, width, nx)))


def _tendency(cp, rng, shape):
    t = rng.normal(0.0, 1e-3, shape).astype(np.float32)
    t.flat[::5] = -0.0                          # interior and frame negative zeros
    return cp.asarray(t)


@pytest.mark.parametrize("name", ["u", "v", "w", "theta", "phi", "qv"])
@pytest.mark.parametrize("nested", [True, False])
def test_one_pass_writes_the_two_call_words(name, nested):
    cp = pytest.importorskip("cupy")
    from woof.ingest.lateral_bc import _weights, apply_specified_relaxation
    rng = np.random.default_rng(7)
    run, state = _state(cp, rng)
    target = getattr(state, _TARGET.get(name, name))
    width = 5
    boundary = _boundary(cp, rng, target.shape, width)
    fcx, gcx = _weights(width, 1, 4, 3.0, 0.0, wrf_real=nested)
    weights = (cp.asarray(fcx), cp.asarray(gcx))
    common = dict(dtbc=np.float32(1.5), dt=3.0, spec_zone=1, relax_zone=4, spec_exp=0.0)
    source = cp.asarray(rng.normal(0.0, 2.0, target.shape).astype(np.float32)) if nested else None
    source_mup = (cp.asarray(rng.normal(0.0, 200.0, state.mup.shape).astype(np.float32))
                  if nested else None)
    divide = name in ("theta", "phi")
    start = _tendency(cp, rng, target.shape)

    two = start.copy()
    held = cp.zeros_like(two)
    apply_specified_relaxation(target, held, boundary, **common, apply_relax=True,
                               state=state, field_name=name, weights=weights,
                               clear_specified=True, divide_msf=divide,
                               source_field=source, source_mup=source_mup)
    apply_specified_relaxation(target, two, boundary, **common, apply_relax=False,
                               state=state, field_name=name, weights=weights, add_held=held)

    one = start.copy()
    apply_specified_relaxation(target, one, boundary, **common, apply_relax=True,
                               state=state, field_name=name, weights=weights,
                               clear_specified=2, divide_msf=divide,
                               source_field=source, source_mup=source_mup)
    a, b = cp.asnumpy(one), cp.asnumpy(two)
    np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))
    # The case reaches the signed zeros: the start's interior negative zeros
    # leave the two-call form as +0, and so they leave the one pass.
    inner = (slice(None), slice(5, -5), slice(5, -5))
    s = cp.asnumpy(start)[inner]
    assert (np.signbit(s) & (s == 0)).any()
    assert not (np.signbit(b[inner]) & (b[inner] == 0)).any()


def test_the_regional_adjoint_tape_keeps_the_two_call_form(monkeypatch):
    from woof.core import launch_observer
    from woof import numerics
    from woof.ingest.lateral_bc import fused_relaxation_enabled
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    assert fused_relaxation_enabled()
    monkeypatch.setattr(launch_observer, "OBSERVER", lambda *a, **k: None)
    assert not fused_relaxation_enabled()
    monkeypatch.setattr(launch_observer, "OBSERVER", None)
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    assert not fused_relaxation_enabled()
