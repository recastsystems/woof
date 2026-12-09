# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for ``TempoPhase2`` ``ad_mode`` ("full" | "damped" | "passthrough").

Verifies:
1. Default ``ad_mode="full"`` and ``ad_damping_scale=1.0`` validation and fail-fast ``ValueError``
   for invalid settings.
2. Exact word-identical forward/TL/AD behavior of ``ad_mode="full"`` relative to the unpatched
   reference implementation.
3. Exact identity pass-through ``L = I, L^T = I`` for ``ad_mode="passthrough"`` with full
   unmodified nonlinear forward, zero twin TL/AD calls, zero amplification, and zero FP64
   promotion for FP32 inputs.
4. Trajectory-frozen pure-FP32 smooth activity damping ``w = 1 / (1 + r^2)`` for
   ``ad_mode="damped"``: strict linearity, zero-weight / non-finite safety, exact discrete
   self-adjointness ``<TL(dx), y> == <dx, AD(y)>`` (including composition with
   ``AdStabilizationPolicy``), and bounded amplification over a 30-step stiff precipitating
   column reverse integration.
"""
from __future__ import annotations

import inspect
import numpy as np
import pytest

from woof.ad.gfs_v17.stabilize import AdStabilizationPolicy
from woof.ad.tempo_gfs import phase2 as P2
from woof.ad.tempo_gfs import runtime as R


class _StubRuntime:
    """CPU NumPy stub for ``TempoRuntime.exner``."""

    def __init__(self, rcp: float = 0.2857143, p0: float = 100000.0):
        self.rcp = float(rcp)
        self.p0 = float(p0)

    def exner(self, p32: np.ndarray, pii: np.ndarray) -> None:
        pii[...] = np.power(p32 / np.float32(self.p0), np.float32(self.rcp)).astype(np.float32)


class _StubColumnTwin:
    """Exact differentiable CPU column microphysics twin with configurable active-precip stiffness.

    Models a nonlinear microphysics column map ``y = f(x)`` together with its exact analytical
    Jacobian ``J = df/dx`` and exact transpose ``J^T``, supporting both quiescent columns
    (smooth near-identity sensitivity) and stiff active-precipitation/sedimentation columns
    (large ``d(qr_out)/d(qr_in)`` amplification).
    """

    def __init__(self, nz: int, ncol: int, *, active_cols: tuple[int, ...] = (1,),
                 precip_gain: float = 10.0, latent_dtheta: float = 2.0, dqr_active: float = 1.0e-3):
        self.nz = int(nz)
        self.ncol = int(ncol)
        self.active_cols = set(active_cols)
        self.precip_gain = float(precip_gain)
        self.latent_dtheta = float(latent_dtheta)
        self.dqr_active = float(dqr_active)
        self.record_calls = 0
        self.tl_calls = 0
        self.adj_calls = 0

        # Build an exact per-column linear Jacobian J[c] of shape (nout, nin) so that
        # TL = J @ xd and AD = J.T @ yb are exact discrete transposes to machine precision.
        self.nin = len(R.IN_FIELDS) * self.nz
        self.nout = len(R.OUT_FIELDS) * self.nz + len(R.OUT_SURFACE)
        in_idx = {k: i for i, k in enumerate(R.IN_FIELDS)}
        out_idx = {k: i for i, k in enumerate(R.OUT_FIELDS)}

        self.jac = np.zeros((self.ncol, self.nout, self.nin), dtype=np.float64)
        for c in range(self.ncol):
            J = self.jac[c]
            # Base identity on (t, species)
            for k in R.OUT_FIELDS:
                io = out_idx[k] * self.nz
                ii = in_idx[k] * self.nz
                for z in range(self.nz):
                    J[io + z, ii + z] = 1.0
            # Mild smooth physical cross-couplings (t <-> qv, pressure/w/dz -> t, qc -> qr, surface rain)
            for z in range(self.nz):
                J[out_idx["t"] * self.nz + z, in_idx["qv"] * self.nz + z] += 150.0
                J[out_idx["t"] * self.nz + z, in_idx["p"] * self.nz + z] += 1.0e-5
                J[out_idx["t"] * self.nz + z, in_idx["w"] * self.nz + z] += 0.05
                J[out_idx["t"] * self.nz + z, in_idx["dz"] * self.nz + z] += 1.0e-4
                J[out_idx["qr"] * self.nz + z, in_idx["qc"] * self.nz + z] += 0.15
                J[out_idx["qv"] * self.nz + z, in_idx["t"] * self.nz + z] -= 1.0e-5
            # Surface rain sensitivity to lowest-level qr and qi
            sfc_base = len(R.OUT_FIELDS) * self.nz
            J[sfc_base + 0, in_idx["qr"] * self.nz + 0] = 250.0
            J[sfc_base + 1, in_idx["qi"] * self.nz + 0] = 120.0
            J[sfc_base + 5, in_idx["t"] * self.nz + 0] = -0.01

            if c in self.active_cols:
                # Active precipitating/sedimentation column: stiff diagonal & vertical sedimentation coupling
                for z in range(self.nz):
                    J[out_idx["qr"] * self.nz + z, in_idx["qr"] * self.nz + z] = self.precip_gain
                    J[out_idx["qi"] * self.nz + z, in_idx["qi"] * self.nz + z] = 0.5 * self.precip_gain
                    if z + 1 < self.nz:
                        J[out_idx["qr"] * self.nz + z, in_idx["qr"] * self.nz + z + 1] += 0.25 * self.precip_gain

    def record(self, fields: dict, ctx, cols: np.ndarray, *, keep: bool = True,
               replay=None, log_branches: bool = False, prune: bool = True) -> dict:
        self.record_calls += 1
        cols_i = np.asarray(cols, dtype=np.int32)
        n = int(cols_i.size)
        nz = self.nz
        yout = np.zeros((self.nout, n), dtype=np.float64)
        out_idx = {k: i for i, k in enumerate(R.OUT_FIELDS)}

        for local_j, c in enumerate(cols_i):
            c_int = int(c)
            for k in R.OUT_FIELDS:
                io = out_idx[k] * nz
                yout[io:io + nz, local_j] = fields[k][:, c_int]
            if c_int in self.active_cols:
                # Active precipitation/latent-heating increments on nonlinear trajectory
                yout[out_idx["t"] * nz:(out_idx["t"] + 1) * nz, local_j] += self.latent_dtheta
                yout[out_idx["qr"] * nz:(out_idx["qr"] + 1) * nz, local_j] += self.dqr_active
                yout[out_idx["qv"] * nz:(out_idx["qv"] + 1) * nz, local_j] -= 0.5 * self.dqr_active
                sfc_base = len(R.OUT_FIELDS) * nz
                yout[sfc_base + 0, local_j] = 1.25
                yout[sfc_base + 5, local_j] = 0.20

        return {"yout": yout, "nout": self.nout, "cols": cols_i}

    def tl(self, rec: dict, xd: np.ndarray) -> np.ndarray:
        self.tl_calls += 1
        cols = rec["cols"]
        yd = np.empty((self.nout, cols.size), dtype=np.float64)
        for local_j, c in enumerate(cols):
            yd[:, local_j] = self.jac[int(c)] @ xd[:, local_j]
        return yd

    def adj(self, rec: dict, yb: np.ndarray) -> np.ndarray:
        self.adj_calls += 1
        cols = rec["cols"]
        xb = np.empty((self.nin, cols.size), dtype=np.float64)
        for local_j, c in enumerate(cols):
            xb[:, local_j] = self.jac[int(c)].T @ yb[:, local_j]
        return xb


def _make_phase2(
    nz: int = 6,
    ncol: int = 3,
    *,
    ad_mode: str = "full",
    ad_damping_scale: float = 1.0,
    stabilize_policy: AdStabilizationPolicy | None = None,
    n_sub: int = 2,
    precip_gain: float = 10.0,
    active_cols: tuple[int, ...] = (1,),
) -> tuple[P2.TempoPhase2, _StubColumnTwin]:
    """Construct a CPU-only ``TempoPhase2`` instance wired to ``_StubRuntime`` and ``_StubColumnTwin``."""
    if ad_mode not in P2.AD_MODES:
        raise ValueError(f"Invalid ad_mode={ad_mode!r}; expected one of {P2.AD_MODES}")
    sc = float(ad_damping_scale)
    if not np.isfinite(sc) or sc <= 0.0:
        raise ValueError(f"Invalid ad_damping_scale={ad_damping_scale!r}; expected finite > 0")

    obj = object.__new__(P2.TempoPhase2)
    obj.nz = int(nz)
    obj.dt = 90.0
    obj.n_sub = int(n_sub)
    obj.sub_dt = obj.dt / obj.n_sub
    obj.mp_tend_lim = 10.0
    obj.tile = 2  # exercises multi-tile sweeps
    obj.stabilize_policy = AdStabilizationPolicy.disabled() if stabilize_policy is None else stabilize_policy
    obj.ad_mode = str(ad_mode)
    obj.ad_damping_scale = sc
    obj.g = np.float32(9.80665)
    obj.rcp = float(np.float32(287.0 / 1004.5))
    obj.p0 = float(np.float32(100000.0))
    obj.rt = _StubRuntime(rcp=obj.rcp, p0=obj.p0)
    tw = _StubColumnTwin(nz, ncol, active_cols=active_cols, precip_gain=precip_gain)
    obj.tw = tw
    obj.cfg = None
    obj.ctx = None
    return obj, tw


def _make_state(nz: int = 6, ncol: int = 3, seed: int = 42):
    rng = np.random.default_rng(seed)
    theta = (295.0 + 4.0 * np.arange(nz, dtype=np.float32)[:, None] + rng.uniform(-0.5, 0.5, (nz, ncol))).astype(np.float32)
    pressure = (98000.0 - 9000.0 * np.arange(nz, dtype=np.float32)[:, None] + np.zeros((nz, ncol), dtype=np.float32)).astype(np.float32)
    z_if = (500.0 * np.arange(nz + 1, dtype=np.float32)[:, None] + np.zeros((nz + 1, ncol), dtype=np.float32)).astype(np.float32)
    w_if = rng.normal(0.0, 0.2, (nz + 1, ncol)).astype(np.float32)
    species = {
        "qv": np.full((nz, ncol), 8.0e-3, dtype=np.float32),
        "qc": np.full((nz, ncol), 2.0e-4, dtype=np.float32),
        "qr": np.full((nz, ncol), 1.0e-4, dtype=np.float32),
        "qi": np.full((nz, ncol), 5.0e-5, dtype=np.float32),
        "qs": np.full((nz, ncol), 5.0e-5, dtype=np.float32),
        "qg": np.full((nz, ncol), 1.0e-5, dtype=np.float32),
        "ni": np.full((nz, ncol), 1.0e3, dtype=np.float32),
        "nr": np.full((nz, ncol), 1.0e3, dtype=np.float32),
    }
    return theta, pressure, z_if, w_if, species


def _make_pert(nz: int = 6, ncol: int = 3, seed: int = 101, dtype=np.float64):
    rng = np.random.default_rng(seed)
    dtheta = rng.normal(0.0, 1.0, (nz, ncol)).astype(dtype)
    dpressure = rng.normal(0.0, 10.0, (nz, ncol)).astype(dtype)
    dz_if = rng.normal(0.0, 0.5, (nz + 1, ncol)).astype(dtype)
    dw_if = rng.normal(0.0, 0.1, (nz + 1, ncol)).astype(dtype)
    dspecies = {k: rng.normal(0.0, 1.0e-4, (nz, ncol)).astype(dtype) for k in P2.SPECIES}
    return dtheta, dpressure, dz_if, dw_if, dspecies


def _make_cot(nz: int = 6, ncol: int = 3, seed: int = 202, dtype=np.float64):
    rng = np.random.default_rng(seed)
    atheta = rng.normal(0.0, 1.0, (nz, ncol)).astype(dtype)
    aspecies = {k: rng.normal(0.0, 1.0, (nz, ncol)).astype(dtype) for k in P2.SPECIES}
    asurface = {k: rng.normal(0.0, 1.0, (ncol,)).astype(dtype) for k in P2.SURFACE}
    return atheta, aspecies, asurface


def _inner_out(tl_out: dict, atheta, aspecies: dict, asurface: dict) -> float:
    acc = float(np.sum(np.asarray(tl_out["theta"], dtype=np.float64) * np.asarray(atheta, dtype=np.float64)))
    for k in P2.SPECIES:
        acc += float(np.sum(np.asarray(tl_out["species"][k], dtype=np.float64) * np.asarray(aspecies[k], dtype=np.float64)))
    for k in P2.SURFACE:
        acc += float(np.sum(np.asarray(tl_out["surface"][k], dtype=np.float64) * np.asarray(asurface[k], dtype=np.float64)))
    return acc


def _inner_in(dtheta, dpressure, dz_if, dw_if, dspecies: dict, ad_out: dict) -> float:
    acc = float(np.sum(np.asarray(dtheta, dtype=np.float64) * np.asarray(ad_out["theta"], dtype=np.float64)))
    acc += float(np.sum(np.asarray(dpressure, dtype=np.float64) * np.asarray(ad_out["pressure"], dtype=np.float64)))
    acc += float(np.sum(np.asarray(dz_if, dtype=np.float64) * np.asarray(ad_out["z_interface"], dtype=np.float64)))
    acc += float(np.sum(np.asarray(dw_if, dtype=np.float64) * np.asarray(ad_out["w_interface"], dtype=np.float64)))
    for k in P2.SPECIES:
        acc += float(np.sum(np.asarray(dspecies[k], dtype=np.float64) * np.asarray(ad_out["species"][k], dtype=np.float64)))
    return acc


def test_init_signature_defaults_and_validation():
    sig = inspect.signature(P2.TempoPhase2.__init__)
    assert sig.parameters["ad_mode"].default == "full"
    assert sig.parameters["ad_damping_scale"].default == 1.0

    # Fail-fast validation before runtime / GPU allocation
    for bad_mode in ("invalid", "", "FULL", "identity", None):
        with pytest.raises(ValueError, match="Invalid ad_mode"):
            P2.TempoPhase2(nz=6, dt=90.0, ad_mode=bad_mode)

    for bad_scale in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="Invalid ad_damping_scale"):
            P2.TempoPhase2(nz=6, dt=90.0, ad_mode="damped", ad_damping_scale=bad_scale)


def test_full_mode_word_identical_to_unpatched_reference():
    """Default ``ad_mode='full'`` must match unpatched v3.0.13 semantics bit-for-bit."""
    nz, ncol = 6, 3
    p2_full, _ = _make_phase2(nz, ncol, ad_mode="full")
    # Simulate an unpatched instance lacking the ad_mode attribute altogether
    p2_legacy, _ = _make_phase2(nz, ncol, ad_mode="full")
    delattr(p2_legacy, "ad_mode")
    delattr(p2_legacy, "ad_damping_scale")

    state = _make_state(nz, ncol)
    pert = _make_pert(nz, ncol)
    cot = _make_cot(nz, ncol)

    rec_full = p2_full.forward(*state)
    rec_leg = p2_legacy.forward(*state)
    assert set(rec_full.keys()) == set(rec_leg.keys())
    assert "ad_damping_w_mp" not in rec_full
    assert np.array_equal(rec_full["theta"], rec_leg["theta"])
    for k in P2.SPECIES:
        assert np.array_equal(rec_full["species"][k], rec_leg["species"][k])
    for k in P2.SURFACE:
        assert np.array_equal(rec_full["surface"][k], rec_leg["surface"][k])

    tl_full = p2_full.tl(rec_full, *pert)
    tl_leg = p2_legacy.tl(rec_leg, *pert)
    assert np.array_equal(tl_full["theta"], tl_leg["theta"])
    for k in P2.SPECIES:
        assert np.array_equal(tl_full["species"][k], tl_leg["species"][k])
    for k in P2.SURFACE:
        assert np.array_equal(tl_full["surface"][k], tl_leg["surface"][k])

    ad_full = p2_full.ad(rec_full, *cot)
    ad_leg = p2_legacy.ad(rec_leg, *cot)
    for k in ("theta", "pressure", "z_interface", "w_interface"):
        assert np.array_equal(ad_full[k], ad_leg[k])
    for k in P2.SPECIES:
        assert np.array_equal(ad_full["species"][k], ad_leg["species"][k])


def test_passthrough_mode_exact_identity_zero_f64_and_unmodified_forward():
    nz, ncol = 6, 3
    p2_full, _ = _make_phase2(nz, ncol, ad_mode="full")
    p2_pass, tw_pass = _make_phase2(nz, ncol, ad_mode="passthrough")

    state = _make_state(nz, ncol)
    rec_full = p2_full.forward(*state)
    rec_pass = p2_pass.forward(*state)

    # Forward runs 100% unmodified full nonlinear TEMPO Phase-2
    assert np.array_equal(rec_pass["theta"], rec_full["theta"])
    for k in P2.SPECIES:
        assert np.array_equal(rec_pass["species"][k], rec_full["species"][k])
    for k in P2.SURFACE:
        assert np.array_equal(rec_pass["surface"][k], rec_full["surface"][k])

    # Pure FP32 inputs stay pure FP32 (zero FP64 promotion) and zero twin TL/AD calls
    pert_f32 = _make_pert(nz, ncol, dtype=np.float32)
    cot_f32 = _make_cot(nz, ncol, dtype=np.float32)
    tl_out = p2_pass.tl(rec_pass, *pert_f32)
    ad_out = p2_pass.ad(rec_pass, *cot_f32)

    assert tw_pass.tl_calls == 0
    assert tw_pass.adj_calls == 0

    assert tl_out["theta"].dtype == np.float32
    assert np.array_equal(tl_out["theta"], pert_f32[0])
    for k in P2.SPECIES:
        assert tl_out["species"][k].dtype == np.float32
        assert np.array_equal(tl_out["species"][k], pert_f32[4][k])
    for k in P2.SURFACE:
        assert tl_out["surface"][k].dtype == np.float32
        assert np.all(tl_out["surface"][k] == 0.0)

    assert ad_out["theta"].dtype == np.float32
    assert np.array_equal(ad_out["theta"], cot_f32[0])
    for k in ("pressure", "z_interface", "w_interface"):
        assert ad_out[k].dtype == np.float32
        assert np.all(ad_out[k] == 0.0)
    for k in P2.SPECIES:
        assert ad_out["species"][k].dtype == np.float32
        assert np.array_equal(ad_out["species"][k], cot_f32[1][k])

    # Exact dot-test (0.0 error)
    lhs = _inner_out(tl_out, *cot_f32)
    rhs = _inner_in(*pert_f32, ad_out)
    assert abs(lhs - rhs) <= 1e-14 * max(abs(lhs), abs(rhs), 1.0)


@pytest.mark.parametrize("ad_mode", ("full", "damped", "passthrough"))
@pytest.mark.parametrize("use_stab", (False, True))
def test_exact_tl_ad_dot_product_all_modes(ad_mode: str, use_stab: bool):
    """Verify ``<TL(dx), y> == <dx, AD(y)>`` to machine precision across all 3 modes."""
    nz, ncol = 6, 3
    pol = (
        AdStabilizationPolicy(enabled=True, tempo_increment_damping=True)
        if use_stab
        else AdStabilizationPolicy.disabled()
    )
    p2, _ = _make_phase2(nz, ncol, ad_mode=ad_mode, stabilize_policy=pol)
    state = _make_state(nz, ncol)
    pert = _make_pert(nz, ncol, seed=303)
    cot = _make_cot(nz, ncol, seed=404)

    rec = p2.forward(*state)
    tl_out = p2.tl(rec, *pert)
    ad_out = p2.ad(rec, *cot)

    lhs = _inner_out(tl_out, *cot)
    rhs = _inner_in(*pert, ad_out)
    rel_err = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1.0)
    assert rel_err < 1e-13, f"mode={ad_mode} stab={use_stab}: lhs={lhs} rhs={rhs} rel_err={rel_err:.3e}"


def test_damped_mode_weights_linearity_and_safe_zero():
    nz, ncol = 6, 3
    p2_full, _ = _make_phase2(nz, ncol, ad_mode="full")
    p2_damp, _ = _make_phase2(nz, ncol, ad_mode="damped")

    state = _make_state(nz, ncol)
    rec_full = p2_full.forward(*state)
    rec_damp = p2_damp.forward(*state)

    # Forward nonlinear outputs are bit-for-bit identical
    assert np.array_equal(rec_damp["theta"], rec_full["theta"])
    for k in P2.SPECIES:
        assert np.array_equal(rec_damp["species"][k], rec_full["species"][k])

    # Weights are pure FP32, bounded in [0, 1], 1.0 on quiescent cols, strongly damped on active col 1
    w_mp = rec_damp["ad_damping_w_mp"]
    w_sfc = rec_damp["ad_damping_w_sfc"]
    assert w_mp.dtype == np.float32
    assert w_sfc.dtype == np.float32
    assert np.all((w_mp >= 0.0) & (w_mp <= 1.0))
    assert np.allclose(w_mp[:, 0], 1.0, atol=1e-6)
    assert np.allclose(w_mp[:, 2], 1.0, atol=1e-6)
    assert float(np.max(w_mp[:, 1])) < 0.005

    # Strict linearity of TL and AD in damped mode
    a, b = 1.7, -0.6
    p1 = _make_pert(nz, ncol, seed=11)
    p2_in = _make_pert(nz, ncol, seed=22)
    p_comb = (
        a * p1[0] + b * p2_in[0],
        a * p1[1] + b * p2_in[1],
        a * p1[2] + b * p2_in[2],
        a * p1[3] + b * p2_in[3],
        {k: a * p1[4][k] + b * p2_in[4][k] for k in P2.SPECIES},
    )
    t1 = p2_damp.tl(rec_damp, *p1)
    t2 = p2_damp.tl(rec_damp, *p2_in)
    tc = p2_damp.tl(rec_damp, *p_comb)
    assert np.allclose(tc["theta"], a * t1["theta"] + b * t2["theta"], rtol=1e-13, atol=1e-13)
    for k in P2.SPECIES:
        assert np.allclose(tc["species"][k], a * t1["species"][k] + b * t2["species"][k], rtol=1e-13, atol=1e-13)

    # Zero-weight safety: w == 0 multiplied by Inf never yields NaN
    w_zero = np.zeros((nz, ncol), dtype=np.float32)
    x_inf = np.full((nz, ncol), np.inf, dtype=np.float64)
    prod = P2._safe_mul(w_zero, x_inf, np)
    assert np.all(np.isfinite(prod)) and np.all(prod == 0.0)


def test_multistep_30_step_active_precip_amplification_bounded():
    """30-step reverse integration across a stiff active-precip column proves boundedness."""
    nz, ncol = 6, 3
    n_steps = 30
    state = _make_state(nz, ncol, seed=77)

    results = {}
    for mode in ("full", "damped", "passthrough"):
        p2, _ = _make_phase2(nz, ncol, ad_mode=mode, n_sub=1, precip_gain=10.0, active_cols=(1,))
        rec = p2.forward(*state)
        dtype = np.float32 if mode == "passthrough" else np.float64
        atheta = np.zeros((nz, ncol), dtype=dtype)
        aspecies = {k: np.zeros((nz, ncol), dtype=dtype) for k in P2.SPECIES}
        aspecies["qr"][:, :] = dtype(1.0)

        max_aqr_active = []
        max_aqr_quiet = []
        for _ in range(n_steps):
            back = p2.ad(rec, atheta, aspecies, None)
            atheta = back["theta"]
            aspecies = back["species"]
            max_aqr_active.append(float(np.max(np.abs(aspecies["qr"][:, 1]))))
            max_aqr_quiet.append(float(np.max(np.abs(aspecies["qr"][:, 0]))))
        results[mode] = (max_aqr_active[-1], max_aqr_quiet[-1], np.all(np.isfinite(aspecies["qr"])))

    full_active, full_quiet, full_fin = results["full"]
    damp_active, damp_quiet, damp_fin = results["damped"]
    pass_active, pass_quiet, pass_fin = results["passthrough"]

    assert full_fin and damp_fin and pass_fin
    # Unregularized full mode blows up exponentially across 30 reverse steps (~1e30+)
    assert full_active > 1.0e20
    # Damped mode keeps active-precip sensitivity strictly bounded while preserving quiescent col
    assert damp_active < 5.0
    assert damp_quiet == pytest.approx(full_quiet, rel=1e-6)
    # Passthrough mode keeps exact unit identity (zero amplification)
    assert pass_active == 1.0
    assert pass_quiet == 1.0
