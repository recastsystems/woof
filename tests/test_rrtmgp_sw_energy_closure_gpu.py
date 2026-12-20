"""The default RTE shortwave solver keeps a non-absorbing cloud non-absorbing (gpuwm 3.0.16).

THE BREAKAGE: ``rrtmgp_rte_default.cu`` evaluated RTE's PIFM coefficients in
binary32 with the upstream floor k = sqrt(max((gamma1 - gamma2) *
(gamma1 + gamma2), 1e4 * epsilon)).  For ssa = 1, gamma1 - gamma2 = 2 (1 - ssa)
is zero and the floor holds k at 0.0345, so a thick water deck absorbed
sunlight: tau 40 at mu0 0.95 took 50.1 W/m2 of 1293 W/m2 and left 73.4 W/m2 at
the surface where float64 of the same equations gives 90.9 W/m2; tau 120 took
110.5 W/m2 and left 5.1 against 31.6.  gfs_rrtmgp.cu met the same floor and
solves in binary64.  The default unit now writes the coefficients in
h = 1 - ssa (``rte_sw_pifm``) and holds the float64 answer in binary32.

The strict unit (rrtmgp_rte.cu, wrf_exact) keeps the upstream binary32 build's
arithmetic, floor included; nothing here runs it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from conftest import requires_gpu

NLAY = 50
INC = 1361.0


def _ref64(tau, ssa, g, mu0):
    """Float64 PIFM + adding (mo_rte_solver_kernels.F90 sw_dif_and_source and
    adding), top_at_1, black surface, float64 floors.  Returns (toa_up,
    surface_down_total) per column."""
    ncol, nlay = tau.shape
    eps = np.finfo(np.float64).eps
    min_k, min_mu0 = 1e4 * eps, np.sqrt(eps)
    out = np.zeros((ncol, 2))
    for c in range(ncol):
        rdif = np.zeros(nlay); tdif = np.zeros(nlay)
        sup = np.zeros(nlay); sdn = np.zeros(nlay)
        direct = np.zeros(nlay + 1)
        direct[0] = INC * mu0[c]
        for lay in range(nlay):
            t, w, gg = tau[c, lay], min(ssa[c, lay], 1.0), g[c, lay]
            g1 = (8 - w * (5 + 3 * gg)) * .25
            g2 = 3 * (w * (1 - gg)) * .25
            k = np.sqrt(max((g1 - g2) * (g1 + g2), min_k))
            e = np.exp(-t * k)
            rt = 1 / (k * (1 + e * e) + g1 * (1 - e * e))
            rdif[lay] = rt * g2 * (1 - e * e)
            tdif[lay] = rt * 2 * k * e
            mu = max(min_mu0, mu0[c])
            kmu = k * mu
            d = 1 - kmu * kmu
            d = d if abs(d) >= eps else eps
            rt = w * rt / d
            g3 = (2 - 3 * mu * gg) * .25
            g4 = 1 - g3
            a1, a2 = g1 * g4 + g2 * g3, g1 * g3 + g2 * g4
            tn = np.exp(-t / mu)
            rdir = rt * ((1 - kmu) * (a2 + k * g3) - (1 + kmu) * (a2 - k * g3) * e * e
                         - 2 * (k * g3 - a2 * kmu) * e * tn)
            tdir = -rt * ((1 + kmu) * (a1 + k * g4) * tn - (1 - kmu) * (a1 - k * g4) * e * e * tn
                          - 2 * (k * g4 + a1 * kmu) * e)
            rdir = max(0.0, min(rdir, 1 - tn))
            tdir = max(0.0, min(tdir, 1 - tn - rdir))
            sup[lay], sdn[lay] = rdir * direct[lay], tdir * direct[lay]
            direct[lay + 1] = tn * direct[lay]
        alb = np.zeros(nlay + 1); src = np.zeros(nlay + 1); den = np.zeros(nlay)
        for lay in range(nlay - 1, -1, -1):
            den[lay] = 1 / (1 - rdif[lay] * alb[lay + 1])
            alb[lay] = rdif[lay] + tdif[lay] ** 2 * alb[lay + 1] * den[lay]
            src[lay] = sup[lay] + tdif[lay] * den[lay] * (src[lay + 1] + alb[lay + 1] * sdn[lay])
        dn = 0.0
        for lay in range(nlay):
            dn = (tdif[lay] * dn + rdif[lay] * src[lay + 1] + sdn[lay]) * den[lay]
        out[c] = src[0], dn + direct[nlay]
    return out


def _columns():
    """A 10-layer water deck in a thin non-absorbing column, delta-scaled
    optics given directly (HG g 0.85 -> 0.85/1.85)."""
    cases = [(w, tc, mu)
             for w in (1.0, 1.0 - 1e-6, 1.0 - 1e-5, 0.9999, 0.999)
             for tc in (2.0, 10.0, 40.0, 120.0)
             for mu in (0.25, 0.55, 0.95)]
    ncol = len(cases)
    tau = np.full((ncol, NLAY), 1e-3)
    ssa = np.ones((ncol, NLAY))
    g = np.zeros((ncol, NLAY))
    mu0 = np.zeros(ncol)
    for c, (w, tc, mu) in enumerate(cases):
        tau[c, 30:40] = tc / 10
        ssa[c, 30:40] = w
        g[c, 30:40] = 0.85 / 1.85
        mu0[c] = mu
    return cases, tau, ssa, g, mu0


def _solve(tau, ssa, g, mu0):
    import cupy as cp
    from woof.core import rrtmgp
    ncol = tau.shape[0]
    f32 = lambda a: cp.asarray(a[:, :, None], dtype=cp.float32)
    res = rrtmgp.sw_rte(f32(tau), f32(ssa), f32(g), cp.asarray(mu0, dtype=cp.float32),
                        cp.zeros((ncol, 1), cp.float32), cp.zeros((ncol, 1), cp.float32),
                        cp.full((ncol, 1), INC, cp.float32), top_at_1=True)
    return cp.asnumpy(res.flux_up), cp.asnumpy(res.flux_dn)


def _closure_report():
    cases, tau, ssa, g, mu0 = _columns()
    up, dn = _solve(tau, ssa, g, mu0)
    ref = _ref64(tau, ssa, g, mu0)
    rows = []
    for c, (w, tc, mu) in enumerate(cases):
        rows.append(dict(ssa=w, tau=tc, mu0=mu,
                         absorbed=float(INC * mu - up[c, 0] - dn[c, NLAY]),
                         toa_up=float(up[c, 0]), sfc_dn=float(dn[c, NLAY]),
                         ref_toa_up=float(ref[c, 0]), ref_sfc_dn=float(ref[c, 1])))
    return rows


def _check(rows):
    for r in rows:
        where = f"ssa={r['ssa']!r} tau={r['tau']} mu0={r['mu0']}"
        if r["ssa"] == 1.0:
            # Nothing in the column absorbs: TOA in = TOA up + surface down.
            assert abs(r["absorbed"]) < 0.02, (where, r)
        assert abs(r["sfc_dn"] - r["ref_sfc_dn"]) < 0.05, (where, r)
        assert abs(r["toa_up"] - r["ref_toa_up"]) < 0.05, (where, r)


@requires_gpu
def test_default_sw_solver_matches_float64_and_absorbs_nothing_in_a_conservative_cloud(monkeypatch):
    import woof.wrf_exact as exact
    monkeypatch.setattr(exact, "ENABLED", False)
    _check(_closure_report())


@requires_gpu
@pytest.mark.parametrize("env", [{"GPUWM_NUMERICS": "fast"},
                                 {"GPUWM_NUMERICS": "fast", "GPUWM_RRTMG_FAST": "1"}],
                         ids=["fast-numerics", "rrtmg-fast-form"])
def test_a_plain_fast_process_closes_the_same_way(env):
    """A plain run compiles the default unit under fast numerics; GPUWM_RRTMG_FAST=1
    patches it further (kernels/fast/rrtmgp_rte_default.cu.diff).  Both carry the
    same two-stream function.  One process per mode: the mode is fixed at its
    first compile, and this suite's own processes are strict."""
    # conftest (imported by this module) sets GPUWM_NUMERICS=strict; the child
    # restores its own environment after the import and before any compile.
    code = ("import json, os, sys; sys.path.insert(0, %r); import test_rrtmgp_sw_energy_closure_gpu as t;"
            "os.environ.update(json.loads(%r)); print(json.dumps(t._closure_report()))"
            % (os.path.dirname(os.path.abspath(__file__)), json.dumps(env)))
    child = dict(os.environ, **env)
    child.pop("GPUWM_WRF_EXACT", None)
    out = subprocess.run([sys.executable, "-c", code], env=child, capture_output=True, text=True,
                         timeout=900)
    assert out.returncode == 0, out.stderr[-4000:]
    _check(json.loads(out.stdout.strip().splitlines()[-1]))


@requires_gpu
def test_edge_inputs_stay_finite(monkeypatch):
    """ssa one unit above 1 (delta scaling and the gas + cloud sum can round
    there), k mu0 = 1 (where the upstream form divides by its epsilon) and
    a night column."""
    import woof.wrf_exact as exact
    monkeypatch.setattr(exact, "ENABLED", False)
    above_one = float(np.nextafter(np.float32(1.0), np.float32(2.0)))
    # ssa 0.5, g 0: h = 0.5, a = 0.375, k = 2 sqrt(0.4375); mu0 = 1/k.
    k = 2.0 * np.sqrt(0.5 * (0.5 + 0.375))
    ncol = 3
    tau = np.full((ncol, NLAY), 1e-3)
    ssa = np.ones((ncol, NLAY))
    g = np.zeros((ncol, NLAY))
    tau[:, 30:40] = 4.0
    ssa[0, 30:40] = above_one
    g[0, 30:40] = 0.85 / 1.85
    ssa[1, 30:40] = 0.5
    mu0 = np.array([0.6, 1.0 / k, 0.0])
    up, dn = _solve(tau, ssa, g, mu0)
    assert np.isfinite(up).all() and np.isfinite(dn).all()
    assert abs(INC * mu0[0] - up[0, 0] - dn[0, NLAY]) < 0.02
    # The float64 upstream form is itself ill-conditioned exactly at k mu0 = 1
    # (it divides by epsilon); compare with it 2e-5 away, where it is not.
    near = np.array([float(np.float32(mu0[1])) * (1 + 2e-5)])
    ref = _ref64(tau[1:2], ssa[1:2], g[1:2], near)
    assert abs(dn[1, NLAY] - ref[0, 1]) < 0.05 and abs(up[1, 0] - ref[0, 0]) < 0.05
    assert (up[2] == 0).all() and (dn[2] == 0).all()
