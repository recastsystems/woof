"""GPUWM_DYCORE_FAST_SLOW's kernels stay the ordinary ones to rounding, and its stage-1 seed is exactly zero.

Each fused kernel runs beside the ordinary launches on the same balanced state (terrain, hybrid coordinate,
map factors, Coriolis, water in every column): the equation of state, the stage's large-step forcing
(pressure gradient, w buoyancy, Coriolis and curvature, geopotential) and the acoustic seed.  The difference
must be at the rounding level and not zero (so the switch really selects the fused kernels).

The breakages these prevent: a fused kernel that solves another equation (a dropped term, a face on the wrong
side, the boundary ring forced, a species left out of the w loading) passing as merely "value-changing"; and a
stage-1 seed that is not the zero the ordinary kernels form there.
"""
import dataclasses

import numpy as np
import pytest

from conftest import requires_gpu


def _rel(a, b):
    import cupy as cp
    a, b = cp.asnumpy(a).astype(np.float64), cp.asnumpy(b).astype(np.float64)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-30))


def _state(*, moist, specified, mp_physics=8, seed=11):
    import cupy as cp
    from woof.verify.npref import random_acoustic_state
    state, cfg = random_acoustic_state(seed=seed, nz=12, ny=37, nx=45, hybrid_opt=2, hill_height=300.0,
                                       msf_amp=0.1, f_amp=1e-4, moist=moist,
                                       mp_physics=mp_physics if moist else 0)
    if moist:
        rng = np.random.default_rng(5)
        scales = {"qv": 1.2e-2, "qc": 5e-4, "qr": 3e-4, "qi": 1e-4, "qs": 2e-4, "qg": 1e-4}
        for name, scale in scales.items():
            target = getattr(state, name, None)
            if target is not None:
                target[...] = cp.asarray(scale * rng.random(target.shape), dtype=target.dtype)
    # Fifth-order horizontal advection, as on every real domain the switch covers.
    cfg = dataclasses.replace(cfg, h_sca_adv_order=5, h_mom_adv_order=5)
    if specified:
        cfg = dataclasses.replace(cfg, specified=True, spec_zone=1, relax_zone=4, spec_bdy_width=5)
    return state, cfg


def _switch(monkeypatch, on):
    from woof.core import dycore_fast
    monkeypatch.setattr(dycore_fast, "slow_enabled", lambda on=on: on)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("moist", [True, False])
def test_fast_equation_of_state_is_the_ordinary_one_to_rounding(moist, monkeypatch):
    """``calc_p_alpha_3d_fast`` against ``calc_p_alpha``: p, al and alt finite, p moved, all within 1e-5."""
    from woof.core import diagnostics, dycore
    if dycore.WRF_EXACT:
        pytest.skip("strict numerics refuses the switch")
    out = []
    for on in (False, True):
        state, cfg = _state(moist=moist, specified=True)   # built with the ordinary EOS in both arms
        _switch(monkeypatch, on)
        diagnostics.update_diagnostics(state, cfg.hypsometric_opt)
        out.append({name: getattr(state, name).copy() for name in ("p", "al", "alt")})
    for name in ("p", "al", "alt"):
        assert np.isfinite(out[1][name].get()).all(), name
        assert _rel(out[1][name], out[0][name]) < 1e-5, name
    assert _rel(out[1]["p"], out[0]["p"]) > 0.0, "the fast EOS gave the ordinary words: it did not run"


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("specified", [True, False], ids=["specified", "periodic"])
@pytest.mark.parametrize("moist,mp_physics", [(True, 8), (True, 1), (False, 0)],
                         ids=["thompson_cqw", "kessler_species", "dry"])
def test_fast_slow_forcing_is_the_ordinary_one_to_rounding(specified, moist, mp_physics, monkeypatch):
    """``dycore._add_slow_tendencies`` with the fused forcing against the ordinary launches on the same stage:
    ru_t, rv_t, rw_t and rph_t finite, not all equal, within 1e-6 of the ordinary forcing relative to each
    field's largest value; rth_t (advection only) unchanged.  Measured: 1.8e-7 at most, against 1.3e-3 for the
    delivered geopotential kernel, which divided by the face map factors where the ordinary one multiplies and
    added a fourth-order x arm on the third column from a specified edge."""
    import cupy as cp
    from woof.core import dycore, dycore_fast
    from woof.core.acoustic import prepare_moist_cq
    if dycore.WRF_EXACT:
        pytest.skip("strict numerics refuses the switch")
    fields = ("ru_t", "rv_t", "rw_t", "rph_t", "rth_t")
    # The fused form runs in fast numerics alone, whose forced edge moves geopotential along x in the third column as
    # along y (dycore.geopotential_edge); the suite's strict pin would give the ordinary arm WRF's edge instead.
    monkeypatch.setattr(dycore, "geopotential_edge", lambda cfg: 2 if cfg.specified else 0)
    out = []
    for on in (False, True):
        _switch(monkeypatch, False)
        state, cfg = _state(moist=moist, specified=specified, mp_physics=mp_physics)
        _switch(monkeypatch, on)
        assert dycore_fast.slow_applies(state, cfg)
        for name in fields:
            getattr(state, name)[...] = 0
        ru, rv, ww = dycore.stage_fluxes(state, cfg, first_stage=True)
        dycore._add_slow_tendencies(state, cfg, ru, rv, ww, cq=prepare_moist_cq(state, cfg))
        cp.cuda.runtime.deviceSynchronize()
        out.append({name: getattr(state, name).copy() for name in fields})
    moved = 0.0
    for name in fields[:4]:
        assert np.isfinite(out[1][name].get()).all(), name
        rel = _rel(out[1][name], out[0][name])
        assert rel < 1e-6, (name, rel)
        moved = max(moved, rel)
    assert moved > 0.0, "the fused forcing gave the ordinary words: it did not run"
    np.testing.assert_array_equal(out[1]["rth_t"].get(), out[0]["rth_t"].get())


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("specified", [True, False], ids=["specified", "periodic"])
def test_fast_acoustic_seed_is_zero_on_stage_one_and_the_ordinary_seed_after(specified):
    """The fused seed's first call (RK stage 1, time-t copies equal to the stage state) writes what the
    ordinary kernels form there, value for value (zero); its later calls form the ordinary seed to rounding
    (1e-4 of each field's largest value: the seeds are differences of coupled products, and the fused kernel
    contracts them into multiply-adds where the ordinary one rounds each product)."""
    import cupy as cp
    from woof.core import dycore, dycore_fast
    if dycore.WRF_EXACT:
        pytest.skip("strict numerics refuses the switch")
    pp = ("u_pp", "v_pp", "w_pp", "th_pp", "ph_pp", "mu_pp", "al_pp", "p_pp", "p_pp_old")
    pairs = (("u0", "u"), ("v0", "v"), ("w0", "w"), ("thp0", "thp"), ("php0", "php"), ("mup0", "mup"))

    def seeded(stage_one):
        state, cfg = _state(moist=True, specified=specified)
        rng = np.random.default_rng(9)
        for old, new in pairs:
            source = getattr(state, new)
            # Later stages: time-t copies as far from the stage state as the state's own perturbations, so
            # each seed (a difference of coupled products near 3e7 for theta) is not mostly cancellation.
            jitter = 0.0 if stage_one else float(cp.abs(source).max() + 1.0)
            getattr(state, old)[...] = source + cp.asarray(
                jitter * rng.standard_normal(source.shape), dtype=source.dtype)
        return state, cfg

    for stage_one in (True, False):
        state, cfg = seeded(stage_one)
        dycore._prepare_small_step_init_launch(state, cfg)()
        ordinary = {name: getattr(state, name).copy() for name in pp}
        state, cfg = seeded(stage_one)
        for name in pp:
            getattr(state, name)[...] = np.nan
        launch = dycore_fast.prepare_small_step_init(state, cfg)
        launch()
        if not stage_one:
            launch()
        cp.cuda.runtime.deviceSynchronize()
        for name in pp:
            fast, ref = getattr(state, name).get(), ordinary[name].get()
            assert np.isfinite(fast).all(), name
            if stage_one:
                assert (fast == 0.0).all() and (ref == 0.0).all(), name
            else:
                assert _rel(getattr(state, name), ordinary[name]) < 1e-4, name
