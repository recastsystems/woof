# SPDX-License-Identifier: Apache-2.0
"""The regional Smagorinsky rules (diff_lbc ``wrf_smag2d_km``) take the forward's binary32 branches.

Breakage this prevents: the handwritten tangent and reverse re-decided ``strain > def_limit`` (and the viscosity cap
and the slope factor) in binary64.  With ``mlen = 32768``, ``d11 = 2 * float32(0.001)``, ``d22 = d12 = 0`` the
forward's binary32 strain equals its binary32 limit (1e-3f) exactly and the forward divides by ``alpha``; the
binary64 limit 1e-3 is smaller, so both derivatives divided by ``alpha**2``: half the forward's coefficient where
alpha = 2.  Here alpha is read off the forward itself (two forward runs), and the tangent and the reverse of
d xkmh / d d11 must equal the forward's own branch.  A random-field dot test keeps the pair transposes.
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu

NZ, NY, NX = 2, 4, 6
MLEN = 32768.0
C_S = 0.25


def _forward():
    from woof.ad.kernels import forward_options
    from woof.core import kernels
    from woof.cuda_subnormals import MARKER, install
    install()
    mod = cp.RawModule(code=MARKER + kernels.module_source("smag2d"), options=tuple(forward_options("smag2d")))
    mod.compile()
    return mod.get_function("wrf_smag2d_km")


def _pre(d11, d22=None, d12=None, seed=None, nx=NX, ny=NY, bx=0, by=0):
    NX, NY = nx, ny
    f = lambda a: cp.asarray(np.asarray(a, np.float32))
    rng = np.random.default_rng(seed) if seed is not None else None
    z3 = lambda *s: np.zeros(s, np.float32)
    k = np.arange(NZ + 1, dtype=np.float32)[:, None, None]
    i = np.arange(NX)[None, None, :]
    phb = 9.81 * 3000.0 * k + z3(NZ + 1, NY, NX)
    php = 9.81 * 6000.0 * (i % 2) + z3(NZ + 1, NY, NX)        # the same at every level: a slope of 2 dz per dx
    if rng is not None:
        php = php + rng.standard_normal(php.shape).astype(np.float32) * 9.81 * 300.0
    pre = [f(z3(NZ, NY, NX + 1)), f(z3(NZ, NY + 1, NX)), f(z3(NZ + 1, NY, NX)), f(php), f(phb),
           f(np.ones((NZ, NY, NX), np.float32)), f(z3(NZ, NY, NX)),
           f(np.ones((NY, NX))), f(np.ones((NY, NX + 1))), f(np.ones((NY + 1, NX))),
           f(np.full(NZ + 1, 0.5)), f(np.full(NZ + 1, 0.5)), f(np.full(NZ + 1, -0.1)), f(np.full(NZ + 1, -0.1)),
           1.0 / MLEN, 1.0 / MLEN, MLEN, MLEN, 1.5, -0.6, 0.1, 0,
           C_S, 1.0 / 3.0,
           f(d11), f(d22 if d22 is not None else z3(NZ, NY, NX)), f(d12 if d12 is not None else z3(NZ, NY, NX)),
           cp.zeros((NZ, NY, NX), cp.float32), cp.zeros((NZ, NY, NX), cp.float32),
           NZ, NY, NX, 1, bx, by]
    return tuple(pre)


def _run_forward(fn, pre):
    args = []
    for idx, a in enumerate(pre):
        if isinstance(a, cp.ndarray):
            args.append(a)
        elif idx in (21, 29, 30, 31, 32, 33, 34):
            args.append(np.int32(a))
        else:
            args.append(np.float32(a))
    fn(((NX + 15) // 16, (NY + 7) // 8, NZ), (16, 8, 1), tuple(args))
    return pre[27].get().astype(np.float64)


def test_the_tie_takes_the_forward_branch_in_the_tangent_and_the_reverse():
    from woof.ad.regional.families.diff_lbc import handlers as H
    fwd = _forward()
    tie = np.full((NZ, NY, NX), np.float32(2.0) * np.float32(0.001), np.float32)
    high = np.full((NZ, NY, NX), np.float32(4.0) * np.float32(0.001), np.float32)
    km_tie = _run_forward(fwd, _pre(tie))
    km_high = _run_forward(fwd, _pre(high))
    # forward: at the tie km = raw / alpha, at twice the strain km = 2 raw / alpha**2 (raw doubles exactly)
    alpha = 2.0 * km_tie / km_high
    assert np.all(alpha > 1.5), alpha
    want = C_S * C_S * MLEN * MLEN * 0.5 / alpha        # d km / d d11 on the forward's branch (d strain / d d11 = 1/2)
    assert np.all(C_S * C_S * MLEN * MLEN * 0.001 < 10.0 * MLEN)    # not capped
    pre = _pre(tie)
    meta = {"grid": (1, 1, 1), "block": (1, 1, 1)}
    out = H.jvp_wrf_smag2d_km(meta, pre, {24: cp.ones((NZ, NY, NX), cp.float64)})
    tl = out[27].get()
    assert np.allclose(tl, want, rtol=1e-5, atol=0.0), (tl.ravel()[:4], want.ravel()[:4])
    grads = {}
    H.bwd_wrf_smag2d_km(meta, pre, {27: cp.ones((NZ, NY, NX), cp.float64)}, grads)
    ad = grads[24].get()
    assert np.allclose(ad, want, rtol=1e-5, atol=0.0), (ad.ravel()[:4], want.ravel()[:4])


def test_the_branch_kernel_reads_the_forward_decisions():
    from woof.ad.regional.smag_branches import smag2d_km_branches
    tie = np.full((NZ, NY, NX), np.float32(2.0) * np.float32(0.001), np.float32)
    high = np.full((NZ, NY, NX), np.float32(4.0) * np.float32(0.001), np.float32)
    b_tie = smag2d_km_branches(_pre(tie)).get()
    b_high = smag2d_km_branches(_pre(high)).get()
    assert np.all((b_tie & 4) == 0) and np.all((b_high & 4) == 4)
    assert np.all((b_tie & 2) == 2) and np.all((b_tie & 1) == 0)


@pytest.mark.parametrize("seed", [3, 4])
def test_random_fields_dot_test(seed):
    from woof.ad.regional.families.diff_lbc import handlers as H
    rng = np.random.default_rng(seed)
    d = [(rng.standard_normal((NZ, NY, NX)) * 2e-3).astype(np.float32) for _ in range(3)]
    pre = _pre(d[0], d[1], d[2], seed=seed)
    meta = {"grid": (1, 1, 1), "block": (1, 1, 1)}
    dx = {3: cp.asarray(rng.standard_normal((NZ + 1, NY, NX)) * 50.0)}
    for idx in (24, 25, 26):
        dx[idx] = cp.asarray(rng.standard_normal((NZ, NY, NX)) * 1e-3)
    out = H.jvp_wrf_smag2d_km(meta, pre, {i: v.copy() for i, v in dx.items()})
    w = {27: cp.asarray(rng.standard_normal((NZ, NY, NX))), 28: cp.asarray(rng.standard_normal((NZ, NY, NX)))}
    lhs = sum(float(cp.sum(out[o] * w[o])) for o in w)
    s = sum(float(cp.sum(cp.abs(out[o] * w[o]))) for o in w)
    grads = {}
    H.bwd_wrf_smag2d_km(meta, pre, {o: v.copy() for o, v in w.items()}, grads)
    rhs = sum(float(cp.sum(grads[i] * dx[i])) for i in dx if i in grads)
    s += sum(float(cp.sum(cp.abs(grads[i] * dx[i]))) for i in dx if i in grads)
    assert abs(lhs - rhs) <= 1e-12 * s, (lhs, rhs, s)


@pytest.mark.parametrize("nx,bx,ny,by", [(2, 1, 4, 0), (1, 0, 4, 0), (1, 1, 4, 0), (6, 0, 2, 1)])
def test_a_narrow_grid_is_refused_by_name_or_transposes(nx, bx, ny, by):
    """Closed width two, periodic width one and closed width one: the reverse's slope gathers miscounted there
    (audit P2).  The reverse either refuses such a grid by name or is the tangent's transpose."""
    from woof.ad.regional.families.diff_lbc import handlers as H
    from woof.ad.regional.recorder import RefusedKernel
    rng = np.random.default_rng(nx * 10 + ny)
    shape = (NZ, ny, nx)
    d = [(rng.standard_normal(shape) * 2e-3).astype(np.float32) for _ in range(3)]
    pre = _pre(d[0], d[1], d[2], seed=5, nx=nx, ny=ny, bx=bx, by=by)
    meta = {"grid": (1, 1, 1), "block": (1, 1, 1)}
    dx = {3: cp.asarray(rng.standard_normal((NZ + 1, ny, nx)) * 50.0)}
    for idx in (24, 25, 26):
        dx[idx] = cp.asarray(rng.standard_normal(shape) * 1e-3)
    out = H.jvp_wrf_smag2d_km(meta, pre, {i: v.copy() for i, v in dx.items()})
    w = {27: cp.asarray(rng.standard_normal(shape)), 28: cp.asarray(rng.standard_normal(shape))}
    lhs = sum(float(cp.sum(out[o] * w[o])) for o in w)
    s = sum(float(cp.sum(cp.abs(out[o] * w[o]))) for o in w)
    grads = {}
    try:
        H.bwd_wrf_smag2d_km(meta, pre, {o: v.copy() for o, v in w.items()}, grads)
    except RefusedKernel as e:
        assert "Smagorinsky" in str(e) and "wide" in str(e)
        return
    rhs = sum(float(cp.sum(grads[i] * dx[i])) for i in dx if i in grads)
    s += sum(float(cp.sum(cp.abs(grads[i] * dx[i]))) for i in dx if i in grads)
    assert abs(lhs - rhs) <= 1e-12 * s, (nx, bx, ny, by, lhs, rhs, s)
