# SPDX-License-Identifier: Apache-2.0
"""CPU unit & verification tests for the GFS v17 60-step moist-physics AD stabilization."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from woof.ad.gfs_v17 import stabilize as ST
from woof.ad.gfs_v17 import step as STEP
from woof.ad.gfs_v17.interstitials import SlotTwin
from woof.ad.gfs_v17.stabilize import (
    AdStabilizationPolicy,
    apply_phase1_damping,
    apply_phase2_damping_ad_split,
    apply_phase2_damping_tl,
    compute_pbl_column_weight,
    compute_phase1_weights,
    compute_phase2_weights,
    field_norm_stats,
    format_telemetry_line,
    state_telemetry_record,
)


class _DummyDerivPool(dict):
    def __init__(self, shapes):
        super().__init__()
        self.shapes = dict(shapes)

    def __call__(self, std: str):
        if std not in self:
            self[std] = np.zeros(self.shapes[std], dtype=np.float64)
        return self[std]


class _DynamicOutputSlotTwin(SlotTwin):
    """Mimics SamfChainSlotTwin / SuiteInterstitial2Gen / SuiteInterstitial3Gen / PblGenericPostGen:
    inherits SlotTwin.outputs = () and implements outputs_for(f)."""

    slot = "samfdeepcnv"
    reads = ("qi",)
    inputs = ("qi",)
    # Intentionally inherits SlotTwin.outputs == ()!

    def __init__(self, *, stabilize_policy=None):
        self.stabilize_policy = stabilize_policy
        self.tl_calls = 0
        self.ad_calls = 0

    def outputs_for(self, f):
        return ("qi_save",)

    def tl(self, f, d):
        self.tl_calls += 1
        d("qi_save")[...] = d("qi")

    def ad(self, f, a):
        self.ad_calls += 1
        a("qi")[...] += a("qi_save")
        a("qi_save")[...] = 0.0


def test_step_dispatch_fix_no_silent_skip_in_analytical_fast_mode(monkeypatch):
    """Regression test for a review finding: dynamic outputs_for(f) slots MUST NOT be skipped
    when WOOF_GFS_V17_ANALYTICAL_AD=1."""
    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")
    monkeypatch.setattr(STEP, "step_schedule", lambda microphysics=False: (("samfdeepcnv", 0),))
    monkeypatch.setattr(STEP, "registered_twins", lambda check_pins=True: {"samfdeepcnv": _DynamicOutputSlotTwin})
    monkeypatch.setattr(STEP, "coverage", lambda microphysics=False, outside=False: {"have": ["samfdeepcnv"], "missing": [], "stale": {}})
    monkeypatch.setattr("woof.ad.gfs_v17.pool.snapshot", lambda f, names: {n: np.array(f[n], copy=True) for n in names if n in f})
    monkeypatch.setattr(STEP, "pool_shapes", lambda f: {k: v.shape for k, v in f.items() if hasattr(v, "shape")} | {STEP.OWN: frozenset()})

    fwd_calls = []

    def fake_binding(state, ctx):
        fwd_calls.append(ctx.iteration)
        state.fields["qi_save"] = state.fields["qi"].copy()

    st_twin = STEP.GfsV17StepTwin({"samfdeepcnv": fake_binding}, microphysics=False)
    state = SimpleNamespace(fields={"qi": np.array([[1.0e-4, 2.0e-4]]), "qi_save": np.zeros((1, 2))})
    ctx = SimpleNamespace(iteration=0)

    st_twin.record(state, ctx)
    assert len(fwd_calls) == 1
    assert st_twin.records[0][2] is not None, "Dynamic outputs_for slot was silently skipped!"
    st_twin.assert_no_silent_skips()

    d = _DummyDerivPool({"qi": (1, 2), "qi_save": (1, 2)})
    d("qi")[...] = np.array([[1.0e-5, -2.0e-5]])
    st_twin.tl(d)
    assert np.allclose(d("qi_save"), d("qi"))
    st_twin.assert_no_silent_skips(direction="tl")

    a = _DummyDerivPool({"qi": (1, 2), "qi_save": (1, 2)})
    a("qi_save")[...] = np.array([[3.0, -4.0]])
    st_twin.ad(a)
    assert np.allclose(a("qi"), np.array([[3.0, -4.0]]))
    assert np.allclose(a("qi_save"), 0.0)
    st_twin.assert_no_silent_skips(direction="ad")

    receipt = st_twin.dispatch_receipt()
    assert receipt["samfdeepcnv"] == {"forward": 1, "recorded": 1, "tl": 1, "ad": 1}

    # Verify assert_no_silent_skips catches a synthetic skip
    st_twin.slot_counts["samfdeepcnv"]["tl"] = 0
    with pytest.raises(RuntimeError, match="silent dispatch skip"):
        st_twin.assert_no_silent_skips(direction="tl")


def test_interstitial3_interstitial4_ice_number_cancellation_repro(monkeypatch):
    """With Interstitial 3 restored in fast mode, unchanged ice cancels K(T)*(dqi - dqi_saved) == 0
    instead of injecting a ~1.51e6 dNi spike in one cell."""
    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")
    r_ice_um = 20.0
    k_coeff = 27.0 / (math.pi * 890.0 * (2.0 * r_ice_um * 1.0e-6) ** 3)  # ~1.5088425e11

    class _Inter3(SlotTwin):
        slot = "GFS_suite_interstitial_3"
        reads = ("qi",)

        def outputs_for(self, f):
            return ("qi_save",)

        def tl(self, f, d):
            d("qi_save")[...] = d("qi")

        def ad(self, f, a):
            a("qi")[...] += a("qi_save")
            a("qi_save")[...] = 0.0

    class _Inter4(SlotTwin):
        slot = "GFS_suite_interstitial_4"
        reads = ("qi", "qi_save", "ni")
        outputs = ("ni",)

        def tl(self, f, d):
            d("ni")[...] = d("ni") + k_coeff * (d("qi") - d("qi_save"))

        def ad(self, f, a):
            ani = a("ni").copy()
            a("qi")[...] += k_coeff * ani
            a("qi_save")[...] -= k_coeff * ani

    monkeypatch.setattr(
        STEP, "step_schedule",
        lambda microphysics=False: (("GFS_suite_interstitial_3", 0), ("GFS_suite_interstitial_4", 0)),
    )
    monkeypatch.setattr(
        STEP, "registered_twins",
        lambda check_pins=True: {"GFS_suite_interstitial_3": _Inter3, "GFS_suite_interstitial_4": _Inter4},
    )
    monkeypatch.setattr(
        STEP, "coverage",
        lambda microphysics=False, outside=False: {
            "have": ["GFS_suite_interstitial_3", "GFS_suite_interstitial_4"], "missing": [], "stale": {}
        },
    )
    monkeypatch.setattr("woof.ad.gfs_v17.pool.snapshot", lambda f, names: {n: np.array(f[n], copy=True) for n in names if n in f})
    monkeypatch.setattr(STEP, "pool_shapes", lambda f: {k: v.shape for k, v in f.items() if hasattr(v, "shape")} | {STEP.OWN: frozenset()})

    bindings = {
        "GFS_suite_interstitial_3": lambda st, ctx: st.fields.__setitem__("qi_save", st.fields["qi"].copy()),
        "GFS_suite_interstitial_4": lambda st, ctx: None,
    }
    st_twin = STEP.GfsV17StepTwin(bindings, microphysics=False)
    state = SimpleNamespace(fields={"qi": np.array([1.0e-4]), "qi_save": np.zeros(1), "ni": np.array([1.0e4])})
    st_twin.record(state, SimpleNamespace(iteration=0))

    d = _DummyDerivPool({"qi": (1,), "qi_save": (1,), "ni": (1,)})
    d("qi")[...] = 1.0e-5
    st_twin.tl(d)
    assert abs(float(d("ni")[0])) == 0.0

    a = _DummyDerivPool({"qi": (1,), "qi_save": (1,), "ni": (1,)})
    a("ni")[...] = 1.0
    st_twin.ad(a)
    assert abs(float(a("qi")[0])) == 0.0
    assert abs(float(a("qi_save")[0])) == 0.0
    st_twin.assert_no_silent_skips(direction="tl")
    st_twin.assert_no_silent_skips(direction="ad")


def test_policy_env_parsing_and_defaults():
    p_off = AdStabilizationPolicy.from_env({})
    assert not p_off.enabled
    assert not p_off.samf_held_massflux
    assert not p_off.tempo_held_precip
    assert not p_off.tempo_increment_damping
    assert not p_off.phase1_tendency_damping
    assert not p_off.satmedmf_held_massflux
    assert not p_off.satmedmf_damping
    assert not p_off.pool_f64_tracers
    assert p_off.grad_precision is None
    assert p_off.lagged_rate_scale == 1.0
    assert not p_off.telemetry

    p_on = AdStabilizationPolicy.from_env({"WOOF_AD_STABILIZE": "1"})
    assert p_on.enabled
    assert p_on.samf_held_massflux
    assert p_on.tempo_held_precip
    assert p_on.tempo_increment_damping
    assert p_on.phase1_tendency_damping
    assert p_on.satmedmf_held_massflux
    assert p_on.satmedmf_damping
    assert p_on.pool_f64_tracers
    assert p_on.grad_precision == "f64"
    assert p_on.telemetry
    assert p_on.cache_key() != p_off.cache_key()

    p_custom = AdStabilizationPolicy.from_env({
        "WOOF_AD_STABILIZE": "1",
        "WOOF_AD_STAB_W_MIN": "0.05",
        "WOOF_AD_STAB_LAGGED_RATE_SCALE": "0.25",
        "WOOF_AD_STAB_SAMF_HELD_MF": "0",
        "WOOF_AD_TELEMETRY": "0",
    })
    assert p_custom.w_min == pytest.approx(0.05)
    assert p_custom.lagged_rate_scale == pytest.approx(0.25)
    assert not p_custom.samf_held_massflux
    assert not p_custom.telemetry
    assert p_custom.cache_key() != p_on.cache_key()

    with pytest.raises(ValueError):
        AdStabilizationPolicy.from_env({"WOOF_AD_STABILIZE": "1", "WOOF_AD_STAB_W_MIN": "1.5"})
    with pytest.raises(ValueError):
        AdStabilizationPolicy.from_env({"WOOF_AD_STABILIZE": "1", "WOOF_AD_STAB_GRAD_PREC": "f16"})


def test_shared_twins_cache_isolation_across_policies(monkeypatch):
    """Switching stabilization policy in the same process must never reuse a twin built under another policy."""
    monkeypatch.setattr(STEP, "step_schedule", lambda microphysics=False: (("samfdeepcnv", 0),))
    monkeypatch.setattr(STEP, "registered_twins", lambda check_pins=True: {"samfdeepcnv": _DynamicOutputSlotTwin})
    monkeypatch.setattr(STEP, "coverage", lambda microphysics=False, outside=False: {"have": ["samfdeepcnv"], "missing": [], "stale": {}})

    shared: dict = {}
    p_off = AdStabilizationPolicy.from_env({})
    p_on = AdStabilizationPolicy.from_env({"WOOF_AD_STABILIZE": "1"})

    s1 = STEP.GfsV17StepTwin({}, shared_twins=shared, stabilize_policy=p_off)
    tw_off = s1.twins["samfdeepcnv"]
    assert tw_off.stabilize_policy == p_off

    s2 = STEP.GfsV17StepTwin({}, shared_twins=shared, stabilize_policy=p_off)
    assert s2.twins["samfdeepcnv"] is tw_off

    s3 = STEP.GfsV17StepTwin({}, shared_twins=shared, stabilize_policy=p_on)
    tw_on = s3.twins["samfdeepcnv"]
    assert tw_on is not tw_off
    assert tw_on.stabilize_policy == p_on


def test_samf_slot_twin_policy_binding():
    from woof.ad.gfsv17_convection.slots import SamfChainSlotTwin

    p_off = AdStabilizationPolicy.from_env({})
    p_on = AdStabilizationPolicy.from_env({"WOOF_AD_STABILIZE": "1"})
    assert SamfChainSlotTwin(stabilize_policy=p_off).held_massflux is False
    assert SamfChainSlotTwin(stabilize_policy=p_on).held_massflux is True
    assert SamfChainSlotTwin(held_massflux=False, stabilize_policy=p_on).held_massflux is False
    assert SamfChainSlotTwin(held_massflux=True, stabilize_policy=p_off).held_massflux is True


@pytest.mark.parametrize("coupled_moist", [True, False])
@pytest.mark.parametrize("w_min", [0.0, 0.1])
def test_phase1_damping_exact_linear_transpose_and_chunk_invariance(coupled_moist, w_min):
    rng = np.random.default_rng(42)
    nz, nc = 12, 24
    pol = AdStabilizationPolicy(
        enabled=True,
        phase1_tendency_damping=True,
        coupled_moist_weight=coupled_moist,
        w_min=w_min,
    )
    keys = ("dtheta", "du", "dv", "dqv", "dqi", "dni", "dsgs_tke")
    tend_fwd = {k: np.zeros((nz, nc), dtype=np.float64) for k in keys}
    # Quiet columns [0:12], active ITCZ convective cores [12:24]
    tend_fwd["dtheta"][:, 12:] = rng.normal(0.0, 5.0e-3, (nz, 12))
    tend_fwd["dqv"][:, 12:] = rng.normal(0.0, 5.0e-6, (nz, 12))
    tend_fwd["dqi"][:, 12:] = rng.normal(0.0, 2.0e-6, (nz, 12))
    tend_fwd["dni"][:, 12:] = rng.normal(0.0, 1.0e4, (nz, 12))
    tend_fwd["du"][:, 12:] = rng.normal(0.0, 4.0e-3, (nz, 12))
    tend_fwd["dsgs_tke"][:, 12:] = rng.normal(0.0, 1.0e-2, (nz, 12))

    w_full = compute_phase1_weights(tend_fwd, pol)
    assert w_full is not None
    # Quiet columns must remain exact 1.0
    for k in keys:
        assert np.all(w_full[k][:, :12] == 1.0)
        assert np.all(w_full[k] >= w_min) and np.all(w_full[k] <= 1.0)
    if coupled_moist:
        assert np.array_equal(w_full["dtheta"], w_full["dqv"])
        assert np.array_equal(w_full["dtheta"], w_full["dqi"])
        assert np.array_equal(w_full["dtheta"], w_full["dni"])
        assert np.array_equal(w_full["du"], w_full["dv"])

    # Bitwise chunk invariance
    for sl in (slice(0, 7), slice(7, 17), slice(17, 24)):
        w_chunk = compute_phase1_weights({k: v[:, sl] for k, v in tend_fwd.items()}, pol)
        for k in keys:
            assert np.array_equal(w_chunk[k], w_full[k][:, sl])

    # Exact linear transpose with rectangular random map P: R^m -> R^(len(keys)*nz*nc)
    n_in = 17
    n_out_each = nz * nc
    mats = {k: rng.standard_normal((n_out_each, n_in)) for k in keys}
    x = rng.standard_normal(n_in)
    y = {k: rng.standard_normal((nz, nc)) for k in keys}

    dtend_raw = {k: (mats[k] @ x).reshape(nz, nc) for k in keys}
    dtend_stab = apply_phase1_damping(dtend_raw, w_full)
    lhs = sum(float(np.sum(dtend_stab[k] * y[k])) for k in keys)

    y_stab = apply_phase1_damping(y, w_full)
    x_bar = sum(mats[k].T @ y_stab[k].ravel() for k in keys)
    rhs = float(np.dot(x, x_bar))
    rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
    assert rel < 1.0e-14

    # Nonfinite forward tendency maps cleanly to w_min without producing NaN
    tend_nf = {"dtheta": np.array([[np.nan, np.inf, 0.0]])}
    w_nf = compute_phase1_weights(tend_nf, pol)
    assert np.allclose(w_nf["dtheta"], np.array([[w_min, w_min, 1.0]]))


@pytest.mark.parametrize("w_min", [0.0, 0.15, 1.0])
def test_phase2_increment_damping_exact_linear_transpose_and_bypass(w_min):
    """Exact algebraic transpose of L = B + W (J - B) for TempoPhase2 state + surface outputs."""
    rng = np.random.default_rng(123)
    nz, nc = 8, 10
    species = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
    sfc_keys = ("rain_precip", "snow_liquid_equiv_precip", "frozen_fraction")
    pol = AdStabilizationPolicy(enabled=True, tempo_increment_damping=True, w_min=w_min)

    theta0 = np.full((nz, nc), 300.0)
    theta_out = theta0.copy()
    theta_out[:, 5:] += rng.normal(0.0, 2.5, (nz, 5))
    sp_in = {k: np.full((nz, nc), 1.0e-4) for k in species}
    sp_out = {k: v.copy() for k, v in sp_in.items()}
    for k in species:
        sp_out[k][:, 5:] += rng.normal(0.0, 5.0e-4 if k not in ("ni", "nr") else 5.0e5, (nz, 5))

    w_mp, w_sfc = compute_phase2_weights(theta0, theta_out, sp_in, sp_out, pol)
    assert w_mp is not None and w_sfc is not None
    # Quiet columns [0:5] have exact w == 1.0
    assert np.all(w_mp[:, :5] == 1.0)
    assert np.all(w_sfc[:5] == 1.0)
    if w_min < 1.0:
        assert float(np.min(w_mp[:, 5:])) < 0.5

    # Build arbitrary non-symmetric linear operator J mapping (theta, p, species) -> (theta, species, surface)
    n_cell = nz * nc
    in_keys = ("theta", "p") + species
    out_state_keys = ("theta",) + species
    n_in = len(in_keys) * n_cell
    n_out = len(out_state_keys) * n_cell + len(sfc_keys) * nc
    J = rng.standard_normal((n_out, n_in)) * 0.2

    dx_in = {k: rng.standard_normal((nz, nc)) for k in in_keys}
    x_vec = np.concatenate([dx_in[k].ravel() for k in in_keys])
    y_raw_vec = J @ x_vec

    raw_out = {"theta": y_raw_vec[:n_cell].reshape(nz, nc), "species": {}, "surface": {}}
    off = n_cell
    for k in species:
        raw_out["species"][k] = y_raw_vec[off:off + n_cell].reshape(nz, nc)
        off += n_cell
    for s in sfc_keys:
        raw_out["surface"][s] = y_raw_vec[off:off + nc].reshape(nc)
        off += nc

    tl_stab = apply_phase2_damping_tl(dx_in["theta"], {k: dx_in[k] for k in species}, raw_out, w_mp, w_sfc)

    # Random cotangents on outputs
    a_th = rng.standard_normal((nz, nc))
    a_sp = {k: rng.standard_normal((nz, nc)) for k in species}
    a_sfc = {s: rng.standard_normal(nc) for s in sfc_keys}

    lhs = float(np.sum(tl_stab["theta"] * a_th))
    lhs += sum(float(np.sum(tl_stab["species"][k] * a_sp[k])) for k in species)
    lhs += sum(float(np.sum(tl_stab["surface"][s] * a_sfc[s])) for s in sfc_keys)

    at_j, aq_j, asfc_j, at_byp, aq_byp = apply_phase2_damping_ad_split(a_th, a_sp, a_sfc, w_mp, w_sfc)
    y_bar_vec = np.concatenate(
        [at_j.ravel()] + [aq_j[k].ravel() for k in species] + [asfc_j[s].ravel() for s in sfc_keys]
    )
    x_bar_vec = J.T @ y_bar_vec
    ad_out = {}
    off = 0
    for k in in_keys:
        ad_out[k] = x_bar_vec[off:off + n_cell].reshape(nz, nc).copy()
        off += n_cell
    if at_byp is not None:
        ad_out["theta"] += at_byp
        for k in species:
            ad_out[k] += aq_byp[k]

    rhs = sum(float(np.sum(dx_in[k] * ad_out[k])) for k in in_keys)
    rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
    assert rel < 1.0e-14


def test_pbl_column_damping_exact_linear_transpose():
    rng = np.random.default_rng(77)
    ncol, nz = 16, 10
    pol = AdStabilizationPolicy(enabled=True, satmedmf_damping=True, w_min=0.05)
    f_snap = {
        "kinematic_surface_upward_sensible_heat_flux_reduced_by_surface_roughness_and_vegetation":
            np.concatenate([np.zeros(8), np.full(8, 0.45)]),
        "surface_upward_specific_humidity_flux": np.concatenate([np.zeros(8), np.full(8, 4.0e-4)]),
        "bulk_richardson_number_at_lowest_model_level": np.concatenate([np.full(8, 0.5), np.full(8, -5.0)]),
    }
    w_pbl = compute_pbl_column_weight(f_snap, pol)
    assert w_pbl is not None
    assert np.all(w_pbl[:8] == 1.0)
    assert np.all(w_pbl[8:] < 0.15) and np.all(w_pbl[8:] >= 0.05)

    M = rng.standard_normal((ncol, nz, nz))
    dx = rng.standard_normal((ncol, nz))
    dy = rng.standard_normal((ncol, nz))
    tl = np.einsum("cij,cj->ci", M, dx) * w_pbl[:, None]
    ad = np.einsum("cji,cj->ci", M, dy * w_pbl[:, None])
    lhs = float(np.sum(tl * dy))
    rhs = float(np.sum(dx * ad))
    assert abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30) < 1.0e-14


def test_fp64_overflow_proof_telemetry():
    huge = np.array([1.0e200, 2.0e200, -2.0e200], dtype=np.float64)
    st = field_norm_stats(huge)
    assert st["nonfinite"] == 0
    assert st["max_abs"] == pytest.approx(2.0e200)
    assert st["l2"] == pytest.approx(3.0e200, rel=1e-14)
    assert st["rms"] == pytest.approx(math.sqrt(3.0) * 1.0e200, rel=1e-14)

    bad = np.array([[1.0, np.nan], [np.inf, -2.0]], dtype=np.float64)
    st_bad = field_norm_stats(bad)
    assert st_bad["finite"] == 2
    assert st_bad["nonfinite"] == 2
    assert st_bad["first_nonfinite_flat"] == 1
    assert st_bad["l2"] == pytest.approx(math.sqrt(5.0), rel=1e-14)

    rec = state_telemetry_record(
        5, "ad_step_end",
        {"rho_theta": np.ones((4, 6)), "scalars": np.ones((3, 4, 6)) * 2.0},
        scalar_names=("qv", "qi", "ni"),
        slot_counts={"samfdeepcnv": {"forward": 1, "recorded": 1, "tl": 1, "ad": 1}},
    )
    assert rec["total_nonfinite"] == 0
    assert set(rec["fields"]["scalars_by_species"].keys()) == {"qv", "qi", "ni"}
    line = format_telemetry_line(rec)
    assert "[ad-telemetry] step=5 stage=ad_step_end nonfinite=0" in line


def test_60_step_synthetic_tropical_convection_stabilization_growth_bound():
    """60-step coupled benchmark modeling localized ITCZ convective cores (~10^6 per 6 steps)
    alongside quiet mid-latitude columns:
      - Unstabilized overflows FP32 (> 3.4e38) well before 60 steps.
      - Stabilized stays 100% finite over all 60 steps, preserves quiet columns identically,
        and passes exact 60-step whole-window <TL, dy> == <dx, AD> to < 1e-13 (FP64) & < 1e-6 (FP32)."""
    rng = np.random.default_rng(2026)
    nsteps = 60
    nz, nc = 6, 12
    # Columns 0..7 quiet CONUS (mild stable dynamics + small tendency); 8..11 tropical ITCZ deep convection
    pol_on = AdStabilizationPolicy(enabled=True, phase1_tendency_damping=True, tempo_increment_damping=True, w_min=0.0)
    pol_off = AdStabilizationPolicy.disabled()

    # Fixed per-step forward tendencies & microphysics increments + local column Jacobians
    # Unregularized tropical core has local singular value ~10.0 per step (~10^6 per 6 steps -> 10^60 in 60 steps!)
    step_data = []
    for _ in range(nsteps):
        tend_fwd = {"dtheta": np.zeros((nz, nc)), "dqv": np.zeros((nz, nc))}
        tend_fwd["dtheta"][:, 8:] = 1.5e-2   # strong tropical convective heating (15x scale -> w ~ 1/226)
        tend_fwd["dqv"][:, 8:] = -1.5e-5
        th0 = np.full((nz, nc), 300.0)
        th1 = th0.copy()
        th1[:, 8:] += 6.0                    # strong microphysics heating (12x scale -> w_mp ~ 1/145)
        sp0 = {"qv": np.full((nz, nc), 0.01)}
        sp1 = {"qv": sp0["qv"].copy()}
        sp1["qv"][:, 8:] -= 3.0e-3
        # Column-local linear maps (quiet ~ O(0.05), tropical ~ O(10.0) unregularized)
        J_p1 = np.zeros((nc, 2 * nz, 2 * nz))
        J_p2 = np.zeros((nc, 2 * nz, 2 * nz))
        for c in range(nc):
            amp = 10.0 if c >= 8 else 0.03
            Q1, _ = np.linalg.qr(rng.standard_normal((2 * nz, 2 * nz)))
            Q2, _ = np.linalg.qr(rng.standard_normal((2 * nz, 2 * nz)))
            J_p1[c] = amp * Q1
            J_p2[c] = np.eye(2 * nz) + amp * Q2
        step_data.append((tend_fwd, th0, th1, sp0, sp1, J_p1, J_p2))

    def run_window(policy: AdStabilizationPolicy, dx0: np.ndarray, dyN: np.ndarray, dtype=np.float64):
        x = dx0.astype(dtype).copy()
        weights = []
        for tend_fwd, th0, th1, sp0, sp1, J_p1, J_p2 in step_data:
            w1 = compute_phase1_weights(tend_fwd, policy)
            w2, _ = compute_phase2_weights(th0, th1, sp0, sp1, policy)
            weights.append((w1, w2))
            # Step TL: x_mid = x + W1 * (J_p1 @ x), x_next = (1 - W2) * x_mid + W2 * (J_p2 @ x_mid)
            p1_raw = np.einsum("cij,cj->ci", J_p1, x)
            if w1 is not None:
                w1_vec = np.concatenate([w1["dtheta"].T, w1["dqv"].T], axis=1)
                p1_eff = p1_raw * w1_vec
            else:
                p1_eff = p1_raw
            x_mid = (x + p1_eff).astype(dtype)
            p2_raw = np.einsum("cij,cj->ci", J_p2, x_mid)
            if w2 is not None:
                w2_vec = np.concatenate([w2.T, w2.T], axis=1)
                x = ((1.0 - w2_vec) * x_mid + w2_vec * p2_raw).astype(dtype)
            else:
                x = p2_raw.astype(dtype)

        # Reverse AD
        g = dyN.astype(dtype).copy()
        for k in reversed(range(nsteps)):
            _, _, _, _, _, J_p1, J_p2 = step_data[k]
            w1, w2 = weights[k]
            if w2 is not None:
                w2_vec = np.concatenate([w2.T, w2.T], axis=1)
                g_mid = ((1.0 - w2_vec) * g + np.einsum("cji,cj->ci", J_p2, w2_vec * g)).astype(dtype)
            else:
                g_mid = np.einsum("cji,cj->ci", J_p2, g).astype(dtype)
            if w1 is not None:
                w1_vec = np.concatenate([w1["dtheta"].T, w1["dqv"].T], axis=1)
                g = (g_mid + np.einsum("cji,cj->ci", J_p1, w1_vec * g_mid)).astype(dtype)
            else:
                g = (g_mid + np.einsum("cji,cj->ci", J_p1, g_mid)).astype(dtype)
        return x, g

    dx0 = rng.standard_normal((nc, 2 * nz))
    dyN = rng.standard_normal((nc, 2 * nz))

    # Unstabilized in FP32 overflows into Inf/NaN!
    tl_off_f32, ad_off_f32 = run_window(pol_off, dx0, dyN, dtype=np.float32)
    assert not (np.all(np.isfinite(tl_off_f32)) and np.all(np.isfinite(ad_off_f32)))

    # Stabilized in FP64 AND FP32 stays 100% finite and preserves exact transpose!
    tl_on_f64, ad_on_f64 = run_window(pol_on, dx0, dyN, dtype=np.float64)
    assert np.all(np.isfinite(tl_on_f64)) and np.all(np.isfinite(ad_on_f64))
    assert field_norm_stats(ad_on_f64)["max_abs"] < 1.0e5
    lhs64 = float(np.sum(tl_on_f64 * dyN))
    rhs64 = float(np.sum(dx0 * ad_on_f64))
    assert abs(lhs64 - rhs64) / max(abs(lhs64), abs(rhs64), 1e-30) < 1.0e-13

    tl_on_f32, ad_on_f32 = run_window(pol_on, dx0, dyN, dtype=np.float32)
    assert np.all(np.isfinite(tl_on_f32)) and np.all(np.isfinite(ad_on_f32))
    lhs32 = float(np.sum(tl_on_f32.astype(np.float64) * dyN))
    rhs32 = float(np.sum(dx0 * ad_on_f32.astype(np.float64)))
    assert abs(lhs32 - rhs32) / max(abs(lhs32), abs(rhs32), 1e-30) < 1.0e-6

    # Quiet columns [0:8] are IDENTICAL between stabilized and unstabilized!
    tl_off_f64, ad_off_f64 = run_window(pol_off, dx0, dyN, dtype=np.float64)
    assert np.allclose(tl_on_f64[:8], tl_off_f64[:8], rtol=1e-13, atol=1e-13)
    assert np.allclose(ad_on_f64[:8], ad_off_f64[:8], rtol=1e-13, atol=1e-13)


def test_r2_critical1_convective_transportable_tracers_fp64_cancellation():
    """Review finding: Interstitial 3 copies qi through convective_transportable_tracers[0]
    before writing ice_water_mixing_ratio_save. With convective_transportable_tracers promoted in
    HIGH_CANCELLATION_F64_FIELDS, an FP32-default pool preserves EXACT 0.0 ice-number cancellation!"""
    assert "convective_transportable_tracers" in ST.HIGH_CANCELLATION_F64_FIELDS
    assert "ice_water_mixing_ratio_save" in ST.HIGH_CANCELLATION_F64_FIELDS
    assert "tracer_concentration" in ST.HIGH_CANCELLATION_F64_FIELDS

    r_ice_um = 20.0
    k_coeff = 27.0 / (math.pi * 890.0 * (2.0 * r_ice_um * 1.0e-6) ** 3)  # ~1.5088425e11

    class _MixedDtypePool(dict):
        def __init__(self, shapes, f64_fields):
            super().__init__()
            self.shapes = dict(shapes)
            self.f64_fields = frozenset(f64_fields)

        def __call__(self, std):
            if std not in self:
                dt = np.float64 if std in self.f64_fields else np.float32
                self[std] = np.zeros(self.shapes[std], dtype=dt)
            return self[std]

    def run_chain(f64_fields):
        shapes = {
            "tracer_concentration": (2, 1),
            "convective_transportable_tracers": (1, 1),
            "ice_water_mixing_ratio_save": (1,),
        }
        # TL: Interstitial 3 (qi -> conv_tr[0] -> qi_save), then Interstitial 4 (ni += K*(qi - qi_save))
        d = _MixedDtypePool(shapes, f64_fields)
        d("tracer_concentration")[0, 0] = 1.0e-5
        d("convective_transportable_tracers")[0, :] = d("tracer_concentration")[0, :]
        d("ice_water_mixing_ratio_save")[:] = d("convective_transportable_tracers")[0, :]
        d("tracer_concentration")[1, :] += k_coeff * (d("tracer_concentration")[0, :] - d("ice_water_mixing_ratio_save")[:])
        tl_dni = float(d("tracer_concentration")[1, 0])

        # AD: reverse of Interstitial 4 then Interstitial 3
        a = _MixedDtypePool(shapes, f64_fields)
        a("tracer_concentration")[1, 0] = 1.0
        ani = a("tracer_concentration")[1, :].copy()
        a("tracer_concentration")[0, :] += k_coeff * ani
        a("ice_water_mixing_ratio_save")[:] -= k_coeff * ani
        a("convective_transportable_tracers")[0, :] += a("ice_water_mixing_ratio_save")[:]
        a("ice_water_mixing_ratio_save")[:] = 0.0
        a("tracer_concentration")[0, :] += a("convective_transportable_tracers")[0, :]
        a("convective_transportable_tracers")[0, :] = 0.0
        ad_qi = float(a("tracer_concentration")[0, 0])
        return tl_dni, ad_qi

    # Without convective_transportable_tracers promoted: FP32 rounding breaks cancellation!
    tl_bad, ad_bad = run_chain(ST.HIGH_CANCELLATION_F64_FIELDS - {"convective_transportable_tracers"})
    assert abs(tl_bad) > 1e-3 and abs(ad_bad) > 1e2

    # With full HIGH_CANCELLATION_F64_FIELDS: EXACT 0.0 in BOTH TL and AD!
    tl_ok, ad_ok = run_chain(ST.HIGH_CANCELLATION_F64_FIELDS)
    assert tl_ok == 0.0 and ad_ok == 0.0


def test_r2_zero_weight_inf_safety_and_strict_json_telemetry():
    """Review fixes: zero weight never yields 0*Inf=NaN; telemetry is strict JSON-safe."""
    import json

    # Phase-1 zero weight against Inf
    w1 = {"dtheta": np.array([[0.0, 0.5]])}
    out1 = apply_phase1_damping({"dtheta": np.array([[np.inf, 4.0]])}, w1)
    assert np.all(np.isfinite(out1["dtheta"]))
    assert out1["dtheta"][0, 0] == 0.0 and out1["dtheta"][0, 1] == 2.0

    # Phase-2 zero weight against Inf raw output
    w_mp = np.array([[0.0, 1.0]])
    w_sfc = np.array([0.0, 1.0])
    dth0 = np.array([[3.0, 5.0]])
    dq0 = {"qv": np.array([[1.0, 2.0]])}
    raw = {"theta": np.array([[np.inf, 7.0]]), "species": {"qv": np.array([[np.inf, 9.0]])}, "surface": {"rain": np.array([np.inf, 2.0])}}
    tl_out = apply_phase2_damping_tl(dth0, dq0, raw, w_mp, w_sfc)
    assert np.all(np.isfinite(tl_out["theta"]))
    assert tl_out["theta"][0, 0] == 3.0 and tl_out["theta"][0, 1] == 7.0
    assert tl_out["surface"]["rain"][0] == 0.0 and tl_out["surface"]["rain"][1] == 2.0

    # Strict JSON telemetry for FP64 L2 overflow (2 * 1.7e308) and all-NaN
    st_ovf = field_norm_stats(np.array([1.7e308, 1.7e308], dtype=np.float64))
    assert st_ovf["l2_overflow"] is True and st_ovf["l2"] is None and st_ovf["rms"] == pytest.approx(1.7e308)
    st_nan = field_norm_stats(np.array([np.nan, np.inf], dtype=np.float64))
    assert st_nan["max_abs"] is None and st_nan["l2"] is None and st_nan["nonfinite"] == 2
    # Must serialize with allow_nan=False!
    json.dumps({"ovf": st_ovf, "nan": st_nan}, allow_nan=False)


def test_r2_policy_direct_validation_and_step_edge_cases(monkeypatch):
    """Review fixes: direct policy validation, repeated TL receipt, orphan tail refusal,
    and constructor ValueError propagation."""
    with pytest.raises(ValueError, match="enabled=False"):
        AdStabilizationPolicy(enabled=False, samf_held_massflux=True)
    with pytest.raises(ValueError, match="w_min"):
        AdStabilizationPolicy(enabled=True, w_min=-0.1)
    with pytest.raises(ValueError, match="phase1_scales"):
        AdStabilizationPolicy(enabled=True, phase1_scales=(("dtheta", 0.0),))

    p_on = AdStabilizationPolicy.from_env({"WOOF_AD_STABILIZE": "1"})
    assert "phase1_scales" in p_on.to_dict()
    modes_f32 = p_on.effective_modes(analytical_f32=True)
    assert modes_f32["samf"] == "held_massflux" and modes_f32["tempo"] == "increment_damping"

    # Constructor ValueError must propagate (not be swallowed by _instantiate_twin)
    class _BadTwin(SlotTwin):
        def __init__(self, *, stabilize_policy=None):
            raise ValueError("intentional policy error")

    with pytest.raises(ValueError, match="intentional policy error"):
        STEP._instantiate_twin(_BadTwin, p_on)

    # Repeated TL calls on one recorded step must reset per-sweep count (no false silent-skip!)
    monkeypatch.setattr(STEP, "step_schedule", lambda microphysics=False: (("samfdeepcnv", 0),))
    monkeypatch.setattr(STEP, "registered_twins", lambda check_pins=True: {"samfdeepcnv": _DynamicOutputSlotTwin})
    monkeypatch.setattr(STEP, "coverage", lambda microphysics=False, outside=False: {"have": ["samfdeepcnv"], "missing": [], "stale": {}})
    monkeypatch.setattr("woof.ad.gfs_v17.pool.snapshot", lambda f, names: {n: np.array(f[n], copy=True) for n in names if n in f})
    monkeypatch.setattr(STEP, "pool_shapes", lambda f: {k: v.shape for k, v in f.items() if hasattr(v, "shape")} | {STEP.OWN: frozenset()})
    st_twin = STEP.GfsV17StepTwin({"samfdeepcnv": lambda st, ctx: None}, microphysics=False)
    st_twin.record(SimpleNamespace(fields={"qi": np.zeros((1, 2))}), SimpleNamespace(iteration=0))
    d = _DummyDerivPool({"qi": (1, 2), "qi_save": (1, 2)})
    st_twin.tl(d)
    st_twin.tl(d)
    st_twin.assert_no_silent_skips(direction="tl")
    assert st_twin.dispatch_receipt()["samfdeepcnv"]["tl"] == 1


def test_safe_mul_warning_free_under_errstate_invalid_raise():
    from woof.ad.gfs_v17 import stabilize as ST

    w = np.array([0.0, 0.5, 0.0, 1.0], dtype=np.float64)
    x = np.array([np.inf, 4.0, np.nan, -2.0], dtype=np.float64)
    with np.errstate(invalid="raise"):
        out = ST._safe_mul(w, x, np)
    np.testing.assert_allclose(out, [0.0, 2.0, 0.0, -2.0], rtol=0.0, atol=0.0)


def test_state_telemetry_recursive_pool_flat_chunked_and_4tuple():
    from woof.ad.gfs_v17 import stabilize as ST

    state = {"rho_theta": np.ones((2, 3), dtype=np.float64)}
    # 1. Flat dict
    rec_flat = ST.state_telemetry_record(
        0, "ad_step_end", state,
        pool={"qi": np.array([1.0, np.nan, 2.0], dtype=np.float64)},
    )
    cp_f = rec_flat["fields"]["carried_pool"]
    assert cp_f["nonfinite"] == 1
    assert cp_f["arrays_checked"] == 1
    assert cp_f["first_nonfinite_key"] == "qi"
    assert cp_f["first_nonfinite_flat"] == 1
    assert rec_flat["total_nonfinite"] == 1

    # 2. Chunked dict + 4-tuple host-staged checkpoint
    chunked_pool = {
        0: ({"qi": (2,)}, {"qi": np.array([1.0, 3.0], dtype=np.float64)}, "float64", ("qi",)),
        1: ({"qi": (2,)}, {"qi": np.array([2.0, np.inf], dtype=np.float64)}, "float64", ("qi",)),
    }
    rec_ch = ST.state_telemetry_record(1, "ad_step_end", state, pool=chunked_pool)
    cp_c = rec_ch["fields"]["carried_pool"]
    assert cp_c["nonfinite"] == 1
    assert cp_c["arrays_checked"] == 2
    assert cp_c["first_nonfinite_key"] == "1.qi"
    assert cp_c["first_nonfinite_flat"] == 1
    assert cp_c["max_abs"] == 3.0
    assert rec_ch["total_nonfinite"] == 1
