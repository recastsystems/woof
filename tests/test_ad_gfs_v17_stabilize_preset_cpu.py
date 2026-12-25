# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the opt-in long-window stabilization settings of the gfs_v17 adjoint: the two held switches
(Noah-MP phase change, GSL orographic drag) reaching their slot twins, and the 6 h preset (species gains, activity
scale multiplier, lagged-rate scale) applied as an exact transpose pair.  Everything here is off by default."""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from woof.ad.gfs_v17 import stabilize as ST
from woof.ad.gfs_v17 import step as STEP
from woof.ad.gfs_v17.stabilize import (
    AdStabilizationPolicy,
    apply_phase1_damping,
    apply_phase2_damping_ad_split,
    apply_phase2_damping_tl,
    compute_phase1_weights,
    compute_phase2_weights,
)

ON = {"WOOF_AD_STABILIZE": "1"}


# -- the policy -------------------------------------------------------------------------------------------------------

def test_default_policy_unchanged_and_new_fields_off():
    p = AdStabilizationPolicy.from_env({})
    assert p.enabled is False
    assert p.noahmp_held_phase_change is False and p.drag_held_orographic is False
    assert p.species_gains == () and p.preset == "default"
    assert p.effective_modes(analytical_f32=False)["noahmp"] == "exact"
    assert p.effective_modes(analytical_f32=False)["drag"] == "exact"
    # WOOF_AD_STABILIZE=1 alone: the 3.0.9 setting, word for word (scales, gains, lagged rate, holds)
    q = AdStabilizationPolicy.from_env(ON)
    assert q.lagged_rate_scale == 1.0 and q.species_gains == ()
    assert q.phase1_scales == ST.DEFAULT_PHASE1_SCALES and q.phase2_scales == ST.DEFAULT_PHASE2_SCALES
    assert q.pbl_scales == ST.DEFAULT_PBL_SCALES
    assert q.noahmp_held_phase_change is False and q.drag_held_orographic is False


def test_held_switches_from_env_and_refusals():
    p = AdStabilizationPolicy.from_env({**ON, "WOOF_AD_STAB_NOAHMP_HELD_PHASE_CHANGE": "1"})
    assert p.noahmp_held_phase_change is True and p.drag_held_orographic is False
    q = AdStabilizationPolicy.from_env({**ON, "WOOF_AD_STAB_DRAG_HELD_ORO": "1"})
    assert q.drag_held_orographic is True and q.noahmp_held_phase_change is False
    assert p.cache_key() != q.cache_key() != AdStabilizationPolicy.from_env(ON).cache_key()
    assert p.effective_modes(analytical_f32=False)["noahmp"] == "held_phase_change"
    assert q.effective_modes(analytical_f32=True)["drag"] == "held_orographic"
    for key in ("WOOF_AD_STAB_NOAHMP_HELD_PHASE_CHANGE", "WOOF_AD_STAB_DRAG_HELD_ORO"):
        with pytest.raises(ValueError, match=key):
            AdStabilizationPolicy.from_env({key: "1"})
    with pytest.raises(ValueError, match="noahmp_held_phase_change"):
        AdStabilizationPolicy(enabled=False, noahmp_held_phase_change=True)
    with pytest.raises(ValueError, match="drag_held_orographic"):
        AdStabilizationPolicy(enabled=False, drag_held_orographic=True)


def test_preset_6h_from_env():
    p = AdStabilizationPolicy.from_env({"WOOF_AD_STAB_PRESET": "6h"})
    assert p.enabled is True and p.preset == "6h"
    assert p.lagged_rate_scale == 0.25
    assert dict(p.species_gains) == {"ni": 0.0, "nr": 0.0, "qr": 0.25, "qs": 0.25, "qg": 0.25}
    for got, base in ((p.phase1_scales, ST.DEFAULT_PHASE1_SCALES), (p.phase2_scales, ST.DEFAULT_PHASE2_SCALES),
                      (p.pbl_scales, ST.DEFAULT_PBL_SCALES)):
        assert [k for k, _ in got] == [k for k, _ in base]
        assert all(v == 0.25 * b for (_, v), (_, b) in zip(got, base))
    assert p.gain("ni") == 0.0 and p.gain("qr") == 0.25 and p.gain("qv") == 1.0 and p.gain("qc") == 1.0
    # the same with WOOF_AD_STABILIZE=1 spelled out
    assert AdStabilizationPolicy.from_env({**ON, "WOOF_AD_STAB_PRESET": "6h"}) == p
    # overrides
    o = AdStabilizationPolicy.from_env({"WOOF_AD_STAB_PRESET": "6h", "WOOF_AD_STAB_NUMBER_GAIN": "0.5",
                                        "WOOF_AD_STAB_PRECIP_GAIN": "1", "WOOF_AD_STAB_SCALE_MULT": "1",
                                        "WOOF_AD_STAB_LAGGED_RATE_SCALE": "0.5"})
    assert dict(o.species_gains) == {"ni": 0.5, "nr": 0.5} and o.lagged_rate_scale == 0.5
    assert o.phase1_scales == ST.DEFAULT_PHASE1_SCALES
    # refusals by name
    with pytest.raises(ValueError, match="WOOF_AD_STAB_PRESET"):
        AdStabilizationPolicy.from_env({"WOOF_AD_STAB_PRESET": "6h", "WOOF_AD_STABILIZE": "0"})
    with pytest.raises(ValueError, match="WOOF_AD_STAB_PRESET"):
        AdStabilizationPolicy.from_env({"WOOF_AD_STAB_PRESET": "12h"})
    with pytest.raises(ValueError):
        AdStabilizationPolicy(enabled=True, species_gains=(("ni", 1.5),))
    with pytest.raises(ValueError):
        AdStabilizationPolicy(enabled=True, species_gains=(("theta", 0.5),))
    with pytest.raises(ValueError, match="species_gains"):
        AdStabilizationPolicy(enabled=False, species_gains=(("ni", 0.0),))
    assert p.to_dict()["preset"] == "6h" and p.to_dict()["species_gains"]["ni"] == 0.0


# -- the held switches reach both slot twins ------------------------------------------------------------------------

def _install_fake(monkeypatch, modname: str, clsname: str, store: list):
    import importlib
    mod = importlib.import_module(modname)

    class Fake:
        def __init__(self, *a, **kw):
            store.append(kw)

    monkeypatch.setattr(mod, clsname, Fake)
    return Fake


@pytest.mark.parametrize("fast", [False, True])
def test_noahmp_slot_twin_builds_its_twin_with_the_held_switch(monkeypatch, fast):
    from woof.ad.gfsv17.noahmp_slots import NoahmpDrv
    if fast:
        monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")
    else:
        monkeypatch.delenv("WOOF_GFS_V17_ANALYTICAL_AD", raising=False)
    made: list = []
    if fast:
        _install_fake(monkeypatch, "woof.ad.gfsv17.noahmp_fast", "NoahmpAdFastTwin", made)
    else:
        _install_fake(monkeypatch, "woof.ad.gfsv17.noahmp", "NoahmpGFSTwin", made)
    on = AdStabilizationPolicy.from_env({**ON, "WOOF_AD_STAB_NOAHMP_HELD_PHASE_CHANGE": "1"})
    for pol, want in ((AdStabilizationPolicy.from_env({}), False), (AdStabilizationPolicy.from_env(ON), False),
                      (on, True)):
        tw = STEP._instantiate_twin(NoahmpDrv, pol)
        assert tw.stabilize_policy == pol and tw.held_phase_change is want
        tw._get_twin()
        assert made[-1]["held_phase_change"] is want


@pytest.mark.parametrize("fast", [False, True])
def test_drag_slot_twin_builds_its_twin_with_the_held_switch(monkeypatch, fast):
    from woof.ad.gfsv17_drag_photochem import slots as DS
    if fast:
        monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")
    else:
        monkeypatch.delenv("WOOF_GFS_V17_ANALYTICAL_AD", raising=False)
    made: list = []
    if fast:
        _install_fake(monkeypatch, "woof.ad.gfsv17_drag_photochem.drag_fast", "UgwpAdFastTwin", made)
    else:
        _install_fake(monkeypatch, "woof.ad.gfsv17_drag_photochem.drag", "GfsV17DragTwin", made)
    monkeypatch.setattr(DS, "_binary64", lambda drag: drag)
    # no card in a CPU test: a stand-in cupy whose device query fails as the slot expects
    fake_cp = types.ModuleType("cupy")

    class _RtErr(Exception):
        pass

    fake_cp.cuda = types.SimpleNamespace(runtime=types.SimpleNamespace(CUDARuntimeError=_RtErr),
                                         Device=lambda: (_ for _ in ()).throw(_RtErr()))
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)
    on = AdStabilizationPolicy.from_env({**ON, "WOOF_AD_STAB_DRAG_HELD_ORO": "1"})
    drag = object()
    rec = {DS.DRAG_FORWARD: {"drag": drag, "statics": {}, "geometry": {}}}
    for pol, want in ((AdStabilizationPolicy.from_env({}), False), (AdStabilizationPolicy.from_env(ON), False),
                      (on, True)):
        tw = STEP._instantiate_twin(DS.Ugwpv1Gsldrag, pol)
        assert tw.stabilize_policy == pol and tw.held_orographic is want
        tw._build_twin(rec)
        assert made[-1]["held_orographic"] is want


def test_step_twin_hands_the_policy_to_both_slot_twins(monkeypatch):
    """Through GfsV17StepTwin, as the window builds its physics: each policy reaches both twins, and a twin built
    under one policy is never reused under another (shared cache keyed by the policy)."""
    from woof.ad.gfsv17.noahmp_slots import NoahmpDrv
    from woof.ad.gfsv17_drag_photochem.slots import Ugwpv1Gsldrag
    sched = (("noahmpdrv", 1), ("ugwpv1_gsldrag", 0))
    monkeypatch.setattr(STEP, "step_schedule", lambda microphysics=False: sched)
    monkeypatch.setattr(STEP, "registered_twins",
                        lambda check_pins=True: {"noahmpdrv": NoahmpDrv, "ugwpv1_gsldrag": Ugwpv1Gsldrag})
    monkeypatch.setattr(STEP, "coverage", lambda microphysics=False, outside=False:
                        {"have": ["noahmpdrv", "ugwpv1_gsldrag"], "missing": [], "stale": {}})
    shared: dict = {}
    both = AdStabilizationPolicy.from_env({**ON, "WOOF_AD_STAB_NOAHMP_HELD_PHASE_CHANGE": "1",
                                           "WOOF_AD_STAB_DRAG_HELD_ORO": "1"})
    off = AdStabilizationPolicy.from_env({})
    s_on = STEP.GfsV17StepTwin({}, shared_twins=shared, stabilize_policy=both)
    s_off = STEP.GfsV17StepTwin({}, shared_twins=shared, stabilize_policy=off)
    assert s_on.twins["noahmpdrv"].held_phase_change is True
    assert s_on.twins["ugwpv1_gsldrag"].held_orographic is True
    assert s_off.twins["noahmpdrv"].held_phase_change is False
    assert s_off.twins["ugwpv1_gsldrag"].held_orographic is False
    assert s_on.twins["noahmpdrv"] is not s_off.twins["noahmpdrv"]


def test_column_door_builds_slot_twins_under_the_process_policy():
    """The column door (woof adjoint-test --suite gfs_v17 --columns) gates each slot twin as the step builds it,
    so its dot test reads the held switch the user set."""
    import inspect
    from woof.ad.gfs_v17 import columns as COL
    src = inspect.getsource(COL.run_columns)
    assert "_instantiate_twin(twins[scheme], AdStabilizationPolicy.from_env())" in src
    assert "twins[scheme]()" not in src


# -- the 6 h preset as an exact transpose pair ----------------------------------------------------------------------

def _rel(a, b, scale=None):
    """|a - b| over max(|a|, |b|), or over ``scale`` (|L dx| |y|, the Cauchy-Schwarz bound of either side) for a
    random pair whose two sides may cancel."""
    den = max(abs(a), abs(b), 1e-300) if scale is None else scale
    return abs(a - b) / den


def _norm(d):
    return float(np.sqrt(sum(float(np.sum(np.asarray(v, np.float64) ** 2)) for v in d.values())))


def test_preset_phase1_weights_gains_and_exact_transpose():
    rng = np.random.default_rng(7)
    shape = (55, 333)
    pol = AdStabilizationPolicy.from_env({"WOOF_AD_STAB_PRESET": "6h"})
    base = AdStabilizationPolicy.from_env(ON)
    scales = dict(ST.DEFAULT_PHASE1_SCALES)
    tend = {k: rng.standard_normal(shape) * scales[k] * rng.uniform(0, 4, shape)
            for k in ("dtheta", "du", "dv", "dqv", "dqc", "dqr", "dqi", "dqs", "dqg", "dni", "dnr", "dsgs_tke")}
    w = compute_phase1_weights(tend, pol)
    w0 = compute_phase1_weights(tend, base)
    # the 6 h weight is at most the plain one (smaller scales damp more), number tendencies held, precip x 0.25
    assert all(np.all(w[k] <= w0[k] + 1e-15) for k in ("dtheta", "dqv", "du"))
    assert np.all(w["dni"] == 0.0) and np.all(w["dnr"] == 0.0)
    assert np.allclose(w["dqr"], 0.25 * w["dqv"], rtol=0, atol=0)
    assert np.array_equal(w["dqc"], w["dqv"])           # coupled moist weight, gain 1
    dx = {k: rng.standard_normal(shape) for k in tend}
    y = {k: rng.standard_normal(shape) for k in tend}
    ldx = apply_phase1_damping(dx, w)
    lty = apply_phase1_damping(y, w)
    lhs = sum(float(np.sum(ldx[k] * y[k])) for k in tend)
    rhs = sum(float(np.sum(dx[k] * lty[k])) for k in tend)
    assert _rel(lhs, rhs, _norm(ldx) * _norm(y)) <= 1e-14          # random pair
    ltl = apply_phase1_damping(ldx, w)                                # squares pair: y = L dx
    lhs2 = sum(float(np.sum(ldx[k] * ldx[k])) for k in tend)
    rhs2 = sum(float(np.sum(dx[k] * ltl[k])) for k in tend)
    assert _rel(lhs2, rhs2) <= 1e-14


def test_preset_phase2_gains_exact_transpose_and_number_passthrough():
    rng = np.random.default_rng(11)
    nz, nc = 55, 401
    pol = AdStabilizationPolicy.from_env({"WOOF_AD_STAB_PRESET": "6h"})
    species = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
    scales = dict(ST.DEFAULT_PHASE2_SCALES)
    th0 = 300.0 + rng.standard_normal((nz, nc))
    th1 = th0 + rng.standard_normal((nz, nc)) * 0.5
    q_in = {k: np.abs(rng.standard_normal((nz, nc))) * scales.get(k, 1e-4) for k in species}
    q_out = {k: q_in[k] + rng.standard_normal((nz, nc)) * scales.get(k, 1e-4) for k in species}
    w_mp, w_sfc = compute_phase2_weights(th0, th1, q_in, q_out, pol)
    w_base, _ = compute_phase2_weights(th0, th1, q_in, q_out, AdStabilizationPolicy.from_env(ON))
    assert np.all(w_mp <= w_base + 1e-15) and np.any(w_mp < w_base)
    gains = dict(pol.species_gains)
    surface = ("rain_precip", "snow_liquid_equiv_precip")
    dth0 = rng.standard_normal((nz, nc))
    dq0 = {k: rng.standard_normal((nz, nc)) for k in species}
    raw = {"theta": rng.standard_normal((nz, nc)), "species": {k: rng.standard_normal((nz, nc)) for k in species},
           "surface": {k: rng.standard_normal(nc) for k in surface}}
    out = apply_phase2_damping_tl(dth0, dq0, raw, w_mp, w_sfc, gains=gains)
    # g = 0: the number tangents pass through TEMPO unchanged
    assert np.array_equal(out["species"]["ni"], dq0["ni"]) and np.array_equal(out["species"]["nr"], dq0["nr"])
    yth = rng.standard_normal((nz, nc))
    yq = {k: rng.standard_normal((nz, nc)) for k in species}
    ys = {k: rng.standard_normal(nc) for k in surface}
    at_j, aq_j, as_j, at_b, aq_b = apply_phase2_damping_ad_split(yth, yq, ys, w_mp, w_sfc, gains=gains)
    lhs = (float(np.sum(out["theta"] * yth)) + sum(float(np.sum(out["species"][k] * yq[k])) for k in species)
           + sum(float(np.sum(out["surface"][k] * ys[k])) for k in surface))
    rhs = (float(np.sum(raw["theta"] * at_j)) + float(np.sum(dth0 * at_b))
           + sum(float(np.sum(raw["species"][k] * aq_j[k])) + float(np.sum(dq0[k] * aq_b[k])) for k in species)
           + sum(float(np.sum(raw["surface"][k] * as_j[k])) for k in surface))
    ny = _norm({"t": yth, **yq, **ys})
    nl = _norm({"t": out["theta"], **out["species"], **out["surface"]})
    assert _rel(lhs, rhs, nl * ny) <= 1e-14                           # random pair
    # squares pair: y = L x
    at_j, aq_j, as_j, at_b, aq_b = apply_phase2_damping_ad_split(out["theta"], out["species"], out["surface"],
                                                                 w_mp, w_sfc, gains=gains)
    lhs2 = nl * nl
    rhs2 = (float(np.sum(raw["theta"] * at_j)) + float(np.sum(dth0 * at_b))
            + sum(float(np.sum(raw["species"][k] * aq_j[k])) + float(np.sum(dq0[k] * aq_b[k])) for k in species)
            + sum(float(np.sum(raw["surface"][k] * as_j[k])) for k in surface))
    assert _rel(lhs2, rhs2) <= 1e-14
    # without gains the functions are the 3.0.9 ones, word for word
    o0 = apply_phase2_damping_tl(dth0, dq0, raw, w_mp, w_sfc)
    o1 = apply_phase2_damping_tl(dth0, dq0, raw, w_mp, w_sfc, gains={})
    assert all(np.array_equal(o0["species"][k], o1["species"][k]) for k in species)


def test_mp_tempo_and_phase2_pass_the_same_gains_both_ways():
    """MpTempo (the step's microphysics slot) and TempoPhase2 (the window's phase two) apply the policy's gains in
    the tangent and in the adjoint alike."""
    import inspect
    from woof.ad.tempo_gfs import phase2 as P2
    from woof.ad.tempo_gfs import slots as TS
    tl_src, ad_src = inspect.getsource(P2.TempoPhase2.tl), inspect.getsource(P2.TempoPhase2.ad)
    assert "gains=dict(pol.species_gains)" in tl_src and "gains=dict(pol.species_gains)" in ad_src
    cls = next(c for c in vars(TS).values() if isinstance(c, type) and hasattr(c, "_stab_weights"))
    tl_src, ad_src = inspect.getsource(cls.tl), inspect.getsource(cls.ad)
    for s in (tl_src, ad_src):
        assert 'pol.gain("qv")' in s and "pol.gain(k)" in s


# -- the 6 h preset is one name for the whole setting (the doors' --ad-preset 6h) -----------------------------------

def test_preset_6h_sets_both_holds_and_the_python_name_matches():
    p = AdStabilizationPolicy.from_preset("6h")
    assert p == AdStabilizationPolicy.from_env({"WOOF_AD_STAB_PRESET": "6h"})
    assert p.noahmp_held_phase_change is True and p.drag_held_orographic is True
    assert p.grad_precision == "f64" and p.pool_f64_tracers is True
    assert p.samf_held_massflux and p.tempo_held_precip and p.satmedmf_held_massflux
    modes = p.effective_modes(analytical_f32=False)
    assert modes["noahmp"] == "held_phase_change" and modes["drag"] == "held_orographic" and modes["preset"] == "6h"
    # each hold is overridden by its own setting, as the gains are
    o = AdStabilizationPolicy.from_preset("6h", {"WOOF_AD_STAB_NOAHMP_HELD_PHASE_CHANGE": "0",
                                                 "WOOF_AD_STAB_DRAG_HELD_ORO": "0"})
    assert o.noahmp_held_phase_change is False and o.drag_held_orographic is False
    for bad in ("default", "12h"):
        with pytest.raises(ValueError, match="no stabilisation preset"):
            AdStabilizationPolicy.from_preset(bad)
    # WOOF_AD_STABILIZE=1 alone holds neither (the 3.0.9 setting)
    q = AdStabilizationPolicy.from_env(ON)
    assert q.noahmp_held_phase_change is False and q.drag_held_orographic is False
