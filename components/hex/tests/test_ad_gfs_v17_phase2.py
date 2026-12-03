# SPDX-License-Identifier: Apache-2.0
"""TEMPO in the coupled gfs_v17 step (woof.hex.ad.gfs_v17_coupled phase two) and the clamp rule it needs.

THE BREAKAGE THIS PREVENTS: the coupled step built a microphysics twin and never recorded or used it, so its
forward, tangent and adjoint carried no TEMPO; and the post-transport clamp before phase two had no derivative
rule, so the compiled engine ran it as an unhandled kernel and carried the tangent of every clamped carrier."""
from __future__ import annotations

import inspect

import pytest

cp = pytest.importorskip("cupy")


def _meta(n, apply):
    return {"arg_specs": [{"kind": "scalar", "value": n, "dtype": "int32"},
                          {"kind": "scalar", "value": apply, "dtype": "int32"}]}


def test_clamp_rule_is_registered_and_holds_the_clamped_words():
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as M
    reg = M.load_registry()
    e = reg["clamp_wsm6_v841_f32"]
    assert e.active_in_indices == [2] and e.active_out_indices == [2] and e.inout_indices == [2]
    v = cp.asarray([1.0, -0.0, -1e-30, 2.0, -3.0, 0.0], dtype=cp.float32)
    d = cp.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=cp.float32)
    meta = _meta(6, 1)
    out = e.jvp({2: v}, {2: d}, meta)[2]
    assert cp.asnumpy(out).tolist() == [1.0, 0.0, 0.0, 4.0, 0.0, 6.0]
    back = e.bwd({2: v}, {2: d.astype(cp.float64)}, meta)[2]
    assert cp.asnumpy(back).tolist() == [1.0, 0.0, 0.0, 4.0, 0.0, 6.0]
    fwd = e.fwd({2: v}, meta)[2]
    assert cp.asnumpy(fwd).tolist() == [1.0, 0.0, 0.0, 2.0, 0.0, 0.0]
    same = e.jvp({2: v}, {2: d}, _meta(6, 0))[2]     # the validation pass changes nothing
    assert cp.asnumpy(same).tolist() == cp.asnumpy(d).tolist()


def test_lagged_heating_rule_is_registered_and_is_the_carry_s_derivative():
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as M
    e = M.load_registry()["add_lagged_diabatic_theta_v842_f32"]
    assert e.active_in_indices == [2, 3, 4] and e.active_out_indices == [4] and e.inout_indices == [4]
    meta = {"arg_specs": [{"kind": "scalar", "value": 2, "dtype": "int32"},
                          {"kind": "scalar", "value": 3, "dtype": "int32"}]}
    rho = cp.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=cp.float32)
    heat = cp.asarray([[0.5, -1.0, 2.0], [0.0, 1.0, -0.5]], dtype=cp.float32)
    tend = cp.asarray([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=cp.float32)
    d_rho, d_heat, d_tend = (cp.full((2, 3), v, dtype=cp.float32) for v in (0.1, 0.2, 0.3))
    out = e.jvp({2: rho, 3: heat, 4: tend}, {2: d_rho, 3: d_heat, 4: d_tend}, meta)[4]
    want = d_tend + d_rho * heat + rho * d_heat
    assert cp.allclose(out, want, rtol=0, atol=1e-6)
    g = cp.asarray([[1.0, -2.0, 0.5], [3.0, 0.0, -1.0]], dtype=cp.float64)
    back = e.bwd({2: rho, 3: heat, 4: tend}, {4: g}, meta)
    assert cp.allclose(back[2], g * heat) and cp.allclose(back[3], g * rho) and cp.allclose(back[4], g)


def test_the_coupled_step_runs_phase_two_in_forward_tangent_and_adjoint():
    from woof.hex.ad import gfs_v17_coupled as C
    rec = inspect.getsource(C.CoupledGfsV17Adjoint.record_forward)
    tl = inspect.getsource(C.CoupledGfsV17Adjoint.run_tl)
    ad = inspect.getsource(C.CoupledGfsV17Adjoint.run_ad)
    assert "_phase2_forward" in rec and "diabatic=self._lagged" in rec
    assert "_phase2_tl" in tl and "diabatic=diabatic" in tl
    assert "_phase2_ad" in ad and "diabatic=diabatic" in ad
    assert "dynamics_and_phase2" in dir(C.CoupledGfsV17Adjoint)
