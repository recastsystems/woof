# SPDX-License-Identifier: Apache-2.0
"""The step after the microphysics in the coupled gfs_v17 window (woof.hex.ad.gfs_v17_coupled, gfs_v17_window).

THE BREAKAGE THIS PREVENTS: the coupled step ran TEMPO and never handed its surface precipitation to the GFS pool
(the forecast host's GFS_MP_generic_post and maximum_hourly_diagnostics after the microphysics), so the land surface
of every later step ran on the start file's precipitation, forward and derivative: a tangent or a gradient through
the window carried no response of the soil or of the surface fluxes to the rain of an earlier step.

The engine's twin is faked here (its own tests are the engine's tests/test_ad_gfs_v17_after_microphysics.py); what
is checked is the window's part: the order of the calls, the column chunks, what is carried and what is not.
The real-column proof is tools/ad/gfs_v17_mp_post_check.py."""
from __future__ import annotations

import inspect

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def test_the_coupled_step_runs_the_step_after_the_microphysics_in_forward_tangent_and_adjoint():
    from woof.hex.ad import gfs_v17_coupled as C
    from woof.hex.ad import gfs_v17_window as W
    rec = inspect.getsource(C.CoupledGfsV17Adjoint.record_forward)
    tl = inspect.getsource(C.CoupledGfsV17Adjoint.run_tl)
    ad = inspect.getsource(C.CoupledGfsV17Adjoint.run_ad)
    wad = inspect.getsource(W.Window.run_ad)
    fwd = inspect.getsource(W.Window._forward_from)
    assert rec.index("_phase2_forward") < rec.index("self._after_microphysics(k, rec2)")
    assert tl.index("_phase2_tl") < tl.index("after_microphysics_tl")
    for text in (ad, wad):
        assert text.index("after_microphysics_ad") < text.index("_phase2_ad(k, xbar, a_rate, a_surface)")
    assert "self.dynamics_and_phase2(ext, self.obs_cache, k)" in fwd
    assert "a_surface" in inspect.getsource(C.CoupledGfsV17Adjoint._phase2_ad)


def test_a_gate_sub_chain_of_slots_runs_no_step_after_the_microphysics():
    from woof.hex.ad import gfs_v17_coupled as C
    op = C.StepPhysicsOperator(slots=(), allow_partial_slots_for_gate=True)
    assert not op.runs_after_microphysics()
    op.after_microphysics(0, {}, 360.0)            # nothing to do, and nothing read
    assert op.after_microphysics_tl(0, {}, None, 360.0) is None
    assert op.after_microphysics_ad(0, None, 360.0) == (None, None)
    assert C.StepPhysicsOperator().runs_after_microphysics()


class _FakeTwin:
    """Stands for woof.ad.gfs_v17.after_microphysics.AfterMicrophysics: tprcp = 2 rain + the step's count."""

    def __init__(self):
        self.calls = []

    def record(self, f, surface, *, kdt, dt, keep=True):
        assert "air_temperature" in f and "tracer_concentration" in f     # the atmosphere phase one left
        rain = cp.asarray(surface["rain_precip"], dtype=cp.float64)
        f["tprcp"] = 2.0 * rain + kdt
        self.calls.append((kdt, int(rain.size), bool(keep)))
        return {"shapes": {"tprcp": (int(rain.size),)}, "rain": rain.copy()} if keep else None

    def tl(self, snap, d, dsurface):
        d["tprcp"] = 2.0 * cp.asarray(dsurface["rain_precip"], dtype=cp.float64)

    def ad(self, snap, a):
        g = 2.0 * a["tprcp"]
        a["tprcp"] = cp.zeros_like(g)
        return {"rain_precip": g}


def _window_physics(ncol=5, chunk=2):
    from woof.hex.ad import gfs_v17_window as W
    op = W.WindowPhysics(chunk_cols=chunk)
    op.ncol = ncol
    op._after_mp_twin = _FakeTwin()
    chunks = W.column_chunks(ncol, chunk)
    for c, sl in enumerate(chunks):
        n = sl.stop - sl.start
        op.carried[c] = {"soil": np.full(n, float(c)), "kdt": 1}
        op.after_atm[c] = {"air_temperature": np.ones((3, n)), "tracer_concentration": np.ones((2, 3, n))}
    return W, op, chunks


def test_the_window_runs_it_chunk_by_chunk_and_carries_what_it_wrote():
    W, op, chunks = _window_physics()
    rain = cp.asarray([1.0, 2.0, 3.0, 4.0, 5.0])
    op.after_microphysics(0, {"rain_precip": rain}, 360.0)
    assert op._after_mp_twin.calls == [(1, 2, True), (1, 2, True), (1, 1, True)]
    got = np.concatenate([op.carried[c]["tprcp"] for c in range(len(chunks))])
    assert got.tolist() == [3.0, 5.0, 7.0, 9.0, 11.0]
    for c in range(len(chunks)):
        assert "air_temperature" not in op.carried[c] and "tracer_concentration" not in op.carried[c]
        assert isinstance(op.carried[c]["tprcp"], np.ndarray) and op.carried[c]["soil"][0] == float(c)
    assert op.after_atm == {} and len(op.ck_mp[0]) == len(chunks)
    assert isinstance(op.ck_mp[0][0]["rain"], np.ndarray) and op.ck_mp[0][1]["rain"].tolist() == [3.0, 4.0]


def test_a_nudged_forward_keeps_no_record():
    W, op, chunks = _window_physics()
    op.keep = False
    op.after_microphysics(0, {"rain_precip": cp.ones(5)}, 360.0)
    assert op.ck_mp == [] and all(not keep for _, _, keep in op._after_mp_twin.calls)
    assert np.concatenate([op.carried[c]["tprcp"] for c in range(len(chunks))]).tolist() == [3.0] * 5


def test_tangent_and_adjoint_go_through_the_chunks_and_are_a_transpose_pair():
    W, op, chunks = _window_physics()
    op.after_microphysics(0, {"rain_precip": cp.arange(5.0)}, 360.0)
    dsurface = {"rain_precip": cp.asarray([1.0, -2.0, 0.5, 4.0, 3.0])}
    pools = op.after_microphysics_tl(0, dsurface, None, 360.0)
    tl = np.concatenate([pools[c][1]["tprcp"] for c in range(len(chunks))])
    assert tl.tolist() == [2.0, -4.0, 1.0, 8.0, 6.0]
    w = np.asarray([0.5, 1.0, -1.0, 2.0, 0.25])
    seed = {c: (pools[c][0], {"tprcp": w[sl].copy()}) for c, sl in enumerate(chunks)}
    asurface, back = op.after_microphysics_ad(0, seed, 360.0)
    lhs = float(np.sum(w * tl))
    rhs = float(cp.sum(asurface["rain_precip"] * dsurface["rain_precip"]))
    assert lhs == rhs
    assert all(not np.any(back[c][1]["tprcp"]) for c in range(len(chunks)))    # the overwritten field's adjoint
    # no pool adjoint yet (the window's last step with a seed on the state only): nothing to hand TEMPO
    assert op.after_microphysics_ad(0, None, 360.0) == (None, None)
