# tests/test_geopotential_edge_symmetry_gpu.py
"""A forced domain with x and y exchanged gets the same geopotential forcing, exchanged.

The breakage this prevents: WRF's ``rhs_ph`` gives the third row from a specified edge its fourth-order
advection of geopotential and leaves the third column without any, so a domain's west and east edges moved
no geopotential along x at i = 2 and nx - 3 (3 km real case: up to 1.1 m/s of wind, 2.0 m/s of w and 29 Pa
of column mass in one 15 s step against the same domain transposed).  Strict numerics keeps WRF's words.
Listed in tools/battery/fast_files.txt: the relations hold in the arithmetic users get.
"""
import dataclasses
import os
import subprocess
import sys
import types

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = pytest.mark.gpu

_COLUMN = ("rdnw", "fnm", "fnp", "c1f", "c2f")


def _fast_only():
    from woof import numerics
    if numerics.is_strict():
        pytest.skip("strict numerics keeps WRF's third column (the test below reads it there)")


def _case(order):
    from woof.verify.npref import random_acoustic_state
    state, cfg = random_acoustic_state(seed=23, nz=9, ny=15, nx=19, hybrid_opt=2, hill_height=700.0,
                                       msf_amp=0.1)
    return state, dataclasses.replace(cfg, h_sca_adv_order=order, specified=True, spec_zone=1,
                                      relax_zone=4, spec_bdy_width=5)


def _exchanged(state, cfg):
    """The same state with x and y exchanged: u and v (and their map factors) change places."""
    import cupy as cp
    turn = lambda a: cp.ascontiguousarray(cp.swapaxes(a, -1, -2))
    other = types.SimpleNamespace(cfn=state.cfn, cfn1=state.cfn1, has_msf=state.has_msf)
    for name in _COLUMN:
        setattr(other, name, getattr(state, name))
    for name in ("w", "php", "mup", "mub2d", "msft", "p", "rph_t"):
        setattr(other, name, turn(getattr(state, name)))
    other.phb = turn(state.phb) if state.phb.ndim == 3 else state.phb
    other.u, other.v = turn(state.v), turn(state.u)
    other.msfu, other.msfv = turn(state.msfv), turn(state.msfu)
    return other, dataclasses.replace(cfg, nx=cfg.ny, ny=cfg.nx, dx=cfg.dy, dy=cfg.dx)


def _forcing(kernel, state, cfg, ww):
    import cupy as cp
    from woof.core import dycore, dycore_fast
    from woof.core.state import mu_at_u_faces, mu_at_v_faces
    state.rph_t[...] = 0
    if kernel == "fused":
        dycore_fast.launch_slow_geopotential(state, cfg, ww)
    elif kernel == "faces":
        mu = state.mub2d + state.mup
        dycore.add_rhs_ph_hadv(state, cfg, mu_at_u_faces(mu), mu_at_v_faces(mu))
    else:
        dycore._launch_slow_geopotential(state, cfg, ww, add_vertical=True)
    return cp.asnumpy(state.rph_t).astype(np.float64)


@requires_gpu
@pytest.mark.parametrize("kernel, order", [("fused", 5), ("ordinary", 5), ("faces", 5), ("ordinary", 6),
                                           ("ordinary", 4), ("ordinary", 3)])
def test_geopotential_forcing_of_an_exchanged_domain_is_the_exchanged_forcing(kernel, order):
    import cupy as cp
    _fast_only()
    state, cfg = _case(order)
    ww = cp.asarray(np.random.default_rng(3).normal(0.0, 2.0, state.w.shape), dtype=state.w.dtype)
    got = _forcing(kernel, state, cfg, ww)
    other, other_cfg = _exchanged(state, cfg)
    back = _forcing(kernel, other, other_cfg, cp.ascontiguousarray(cp.swapaxes(ww, -1, -2)))
    back = np.swapaxes(back, -1, -2)
    scale = np.abs(got).max()
    apart = np.abs(got - back).max(axis=(0, 1)) / scale
    assert apart.max() < 2e-5, f"columns {np.flatnonzero(apart > 2e-5)} differ by {apart.max():.2g} of the forcing"
    assert np.abs(got[1:, 1:-1, 2]).max() > 1e-3 * scale


@requires_gpu
def test_strict_numerics_keeps_the_empty_third_column():
    """WRF's own answer, word for word: no x advection of geopotential at i = 2 and nx - 3."""
    script = """
import sys; sys.path[:0] = ['tests', '.']
import cupy as cp, numpy as np
import test_geopotential_edge_symmetry_gpu as t
state, cfg = t._case(5)
state.v[...] = 0
got = t._forcing('faces', state, cfg, None)
assert np.all(got[:, :, [2, -3]] == 0) and np.abs(got[:, :, 3]).max() > 0
print('kept')
"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    done = subprocess.run([sys.executable, "-c", script], cwd=root, capture_output=True, text=True, timeout=300,
                          env={**os.environ, "GPUWM_NUMERICS": "strict"})
    assert done.returncode == 0 and "kept" in done.stdout, done.stderr[-2000:]


@requires_gpu
def test_adjoint_and_tangent_follow_the_third_column():
    """The tangent is the derivative of the kernel, and the adjoint is the tangent's transpose, edges included."""
    import cupy as cp
    from woof.ad.regional.families.dycore_core import handlers
    from woof.core import dycore
    _fast_only()
    state, cfg = _case(5)
    nz, ny, nx = state.p.shape
    ww = cp.asarray(np.random.default_rng(3).normal(0.0, 2.0, state.w.shape), dtype=state.w.dtype)
    state.rph_t[...] = 0
    args = (state.rph_t, ww, state.w, state.u, state.v, state.php, state.phb, state.mup, state.mub2d,
            state.rdnw, state.fnm, state.fnp, state.c1f, state.c2f, state.cfn, state.cfn1, state.msft,
            state.msfu, state.msfv, np.float32(0.25 / cfg.dx), np.float32(0.25 / cfg.dy),
            np.int32(state.has_msf), np.int32(1), np.int32(1), np.int32(dycore.geopotential_edge(cfg)),
            np.int32(5), np.int32(1), np.int32(state.phb.ndim == 3), np.int32(nz), np.int32(ny), np.int32(nx))
    rng = np.random.default_rng(9)
    # The columns' own inputs alone, so the interior cannot hide the edge.
    band = np.zeros(nx + 1)
    band[:5] = 1.0
    tangents = {}
    for slot, size in ((3, 0.5), (4, 0.5), (5, 20.0), (7, 20.0)):
        shape = args[slot].shape
        tangents[slot] = cp.asarray(size * rng.standard_normal(shape) * band[:shape[-1]])
    tangent = handlers._jvp_slow_geopotential(None, args, dict(tangents))[0]

    def primal(sign):
        moved = types.SimpleNamespace(**{n: getattr(state, n) for n in _COLUMN})
        for name in ("w", "phb", "mub2d", "msft", "msfu", "msfv", "p", "cfn", "cfn1", "has_msf"):
            setattr(moved, name, getattr(state, name))
        for name, slot in (("u", 3), ("v", 4), ("php", 5), ("mup", 7)):
            setattr(moved, name, (getattr(state, name) + sign * tangents[slot]).astype(np.float32))
        moved.rph_t = cp.zeros_like(state.rph_t)
        dycore._launch_slow_geopotential(moved, cfg, ww, add_vertical=True)
        return cp.asnumpy(moved.rph_t).astype(np.float64)

    centred = 0.5 * (primal(1.0) - primal(-1.0))
    tangent_host = cp.asnumpy(tangent)
    scale = np.abs(tangent_host[:, :, 2]).max()
    assert np.abs(centred - tangent_host)[1:, 1:-1, 2].max() < 0.02 * scale
    cotangent = cp.asarray(rng.standard_normal(state.rph_t.shape))
    left = float((cotangent * tangent).sum())
    grads = {}
    handlers._bwd_slow_geopotential(None, args, {0: cotangent}, grads)
    right = sum(float((grads[slot] * tangents[slot]).sum()) for slot in tangents)
    assert abs(left - right) < 1e-9 * max(abs(left), 1.0)
