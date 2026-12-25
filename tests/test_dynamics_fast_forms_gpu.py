"""The dynamics' fast forms (GPUWM_DYCORE_FAST_* and WOOF-ArWen+) against the ordinary kernels, under every option they accept.

THE BREAKAGE THIS PREVENTS (3.0.20): WOOF-ArWen+'s packed scalars left the ring next to the specified boundary out of the
moisture tendency the cumulus schemes read; every test of them held the options of one suite.  Here each option of the
dynamics is changed by itself, on terrain up to 2.5 km high, and the difference is judged by size and by one-sided shift
against what one bit in the start does (tests/fast_form_columns.py)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from conftest import requires_gpu
from fast_form_columns import faults, nudge

pytestmark = [requires_gpu, pytest.mark.gpu]

BASE = dict(diff_opt=2, km_opt=4, diff_6th_opt=2, diff_6th_factor=0.12, diff_6th_slopeopt=1, damp_opt=3, dampcoef=0.2,
            zdamp=5000.0, moist_adv_opt=1, scalar_adv_opt=1, epssm=0.1, h_sca_adv_order=5, h_mom_adv_order=5,
            specified=True, spec_zone=1, relax_zone=4, spec_bdy_width=5)
NESTED = dict(specified=False, nested=True)
PERIODIC = dict(specified=False, nested=False)
#: Flat ground (a base state of one column), no map factors, no water, and the schemes of the other water loadings.
STATES = [dict(hill=0.0), dict(msf=0.0), dict(hill=0.0, msf=0.0), dict(moist=False), dict(mp_physics=1), dict(mp_physics=18),
          dict(hill=0.0, msf=0.0, **PERIODIC)]
MIXING = [{}, dict(hill=2500.0), dict(diff_6th_opt=1), dict(diff_6th_opt=0), dict(diff_6th_slopeopt=0),
          dict(diff_6th_factor2=0.05), dict(diff_6th_form="wrf_471"), dict(moist_mix6_off=True), dict(rain_mix6_off=True),
          dict(tracer_mix6_off=True), dict(tracer_mix2_off=True), dict(tke_mix6_off=True), dict(mix_upper_bound=0.05),
          dict(mix_isotropic=1), dict(mix_full_fields=True), dict(mix_full_fields=False), dict(c_s=0.1), dict(khdif=50.0),
          dict(hybrid_opt=0), dict(use_theta_m=1), dict(spec_zone=2, spec_bdy_width=6), NESTED, PERIODIC]
STEP = [{}, dict(hill=2500.0), dict(damp_opt=0), dict(damp_opt=1), dict(damp_opt=2), dict(momentum_adv_opt=3), dict(emdiv=0.01),
        dict(moist_cq=False), dict(w_damping=1, w_crit_cfl=0.02), dict(w_damping=2, w_crit_cfl=0.02), dict(rk_ord=2),
        dict(hypsometric_opt=2), dict(v_mom_adv_order=5), dict(v_mom_adv_order=2), dict(v_mom_adv_order=4),
        dict(v_sca_adv_order=5), dict(v_sca_adv_order=2), dict(v_sca_adv_order=4), dict(smdiv=0.0), dict(epssm=0.5),
        dict(time_step_sound=6), dict(moist_adv_opt=0), dict(moist_adv_opt=2), dict(scalar_adv_opt=0), dict(scalar_adv_opt=2),
        dict(moist_adv_opt=3), dict(moist_adv_opt=4), dict(scalar_adv_opt=3), dict(scalar_adv_opt=4),
        dict(moist_adv_opt=4, scalar_adv_opt=4, momentum_adv_opt=3), dict(moist_adv_opt=4, scalar_adv_opt=4, zadvect_implicit=1),
        dict(top_lid=True), dict(hybrid_opt=0), dict(h_sca_adv_order=3), dict(h_mom_adv_order=3), dict(h_sca_adv_order=6),
        dict(zadvect_implicit=1), dict(use_theta_m=1), dict(diff_6th_opt=0), dict(diff_opt=1),
        dict(spec_zone=2, spec_bdy_width=6), dict(relax_zone=2), NESTED, PERIODIC, *STATES]
FORMS = {"fast dycore": ("1", ()), "WOOF-ArWen+": ("1", ("ADVECTION", "MIXING", "RK3_SLOW", "ACOUSTIC", "SCALARS"))}
WATER = {"qv": 1.2e-2, "qc": 5e-4, "qr": 3e-4, "qi": 1e-4, "qs": 2e-4, "qg": 1e-4}
MOVING = ("u", "v", "w", "thp", "php", "mup")

_named = lambda options: ",".join(f"{k}={v}" for k, v in options.items()) or "base"


def _water(state):
    return {name: scale for name, scale in WATER.items() if getattr(state, name, None) is not None}


def start(changes, seed=None):
    """Terrain, map factors, Coriolis, a jet through the damping layer, and rough water, on a bounded domain."""
    import cupy as cp
    from woof.config import RunConfig
    from woof.verify.npref import random_acoustic_state
    known = {f.name for f in dataclasses.fields(RunConfig)}
    changes = dict(changes)
    hill, hybrid = changes.pop("hill", 300.0), changes.pop("hybrid_opt", 2)
    msf, moist, scheme = changes.pop("msf", 0.1), changes.pop("moist", True), changes.pop("mp_physics", 8)
    options = {k: v for k, v in {**BASE, **changes}.items()}
    assert not set(options) - known, sorted(set(options) - known)
    state, cfg = random_acoustic_state(seed=11, nz=16, ny=37, nx=45, hybrid_opt=hybrid, hill_height=hill, msf_amp=msf,
                                       f_amp=1e-4, moist=moist, mp_physics=scheme if moist else 0)
    cfg = dataclasses.replace(cfg, **options)
    rng = np.random.default_rng(5)
    for name, scale in _water(state).items():
        getattr(state, name)[...] = cp.asarray(scale * rng.random(state.p.shape) ** 3, dtype=cp.float32)
    state.u[-5:] *= 3.0
    if seed is not None:
        noise = np.random.default_rng(seed)
        for name in (*MOVING, *_water(state)):
            nudge(getattr(state, name), noise)
    for name in (*MOVING, *_water(state)):
        getattr(state, name + "0")[...] = getattr(state, name)
    state.rqvften, state.rthften = cp.zeros_like(state.p), cp.zeros_like(state.p)
    return state, cfg


@pytest.fixture
def forms(monkeypatch):
    """``choose(name)`` selects a form (None: ordinary); ``launched`` names the fused kernels asked for."""
    from woof import numerics
    from woof.core import arwen_plus, arwen_plus_acoustic, arwen_plus_advection, arwen_plus_mixing, arwen_plus_rk3_slow
    from woof.core import dycore, dycore_fast, moist, scalar_pack
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setitem(arwen_plus.PART_SUITE, "ARWEN_PLUS_MIXING",
                        {k: v for k, v in arwen_plus.PART_SUITE["ARWEN_PLUS_MIXING"].items() if k != "bl_pbl_physics"})
    launched, parts, stage = set(), [()], moist.advance_scalars_stage
    monkeypatch.setattr(arwen_plus, "on", lambda part, cfg=None: part in parts[0] and (cfg is None or arwen_plus.holds(part, cfg)))

    def note(owner, name, part):
        real = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda *a, **k: launched.add(part) or real(*a, **k))
    note(arwen_plus_acoustic, "get_acoustic_kernel", "ACOUSTIC")
    note(arwen_plus_advection, "_kernels", "ADVECTION")
    note(arwen_plus_mixing, "compute_smag_hd_fast", "MIXING")
    note(arwen_plus_rk3_slow, "_module", "RK3_SLOW")
    note(arwen_plus_rk3_slow, "launch_slow_forcing_fused", "SLOW_FORCING")
    note(scalar_pack, "advance", "SCALARS")
    kernel = dycore_fast.get_kernel
    monkeypatch.setattr(dycore_fast, "get_kernel", lambda unit, name, **tier: launched.add(name) or kernel(unit, name, **tier))

    def bounded(state, cfg, *a, **k):
        """The outer cells a real run's boundary table gives: put back after every stage, for this state has no table."""
        out = stage(state, cfg, *a, **k)
        if cfg.specified or cfg.nested:
            for name in _water(state):
                now, then = getattr(state, name), getattr(state, name + "0")
                for ring in range(cfg.spec_zone):
                    for edge in (np.s_[:, ring], np.s_[:, -1 - ring], np.s_[:, :, ring], np.s_[:, :, -1 - ring]):
                        now[edge] = then[edge]
        return out
    monkeypatch.setattr(moist, "advance_scalars_stage", bounded)
    if hasattr(dycore, "advance_scalars_stage"):
        monkeypatch.setattr(dycore, "advance_scalars_stage", bounded)
    monkeypatch.setattr(dycore, "apply_state_lateral_boundaries", lambda *a, **k: None)
    monkeypatch.setattr(dycore, "apply_state_boundary_values", lambda *a, **k: None)
    monkeypatch.setattr(dycore, "apply_microphysics", lambda *a, **k: None)

    def choose(name):
        fast, chosen = FORMS[name] if name else ("0", ())
        monkeypatch.setenv("WOOF_FAST_DEFAULTS", fast)
        parts[0] = tuple("ARWEN_PLUS_" + part for part in chosen)
        launched.clear()
    choose.stage = stage
    return choose, launched


def state_maps(options):
    return options.get("msf", 0.1) != 0.0


def _host(fields):
    import cupy as cp
    return {name: cp.asnumpy(array).astype(np.float64) for name, array in fields.items()}


def _step(changes, seed=None):
    from woof.core import dycore
    state, cfg = start(changes, seed)
    outer = {name: getattr(state, name).copy() for name in MOVING}
    for _ in range(1 if "hill" in changes else 2):          # rough winds over 2.5 km of relief do not last two steps
        dycore.step(state, cfg)
        if cfg.specified or cfg.nested:
            for name, then in outer.items():
                now = getattr(state, name)
                for ring in range(cfg.spec_zone):
                    for edge in (np.s_[..., ring, :], np.s_[..., -1 - ring, :], np.s_[..., ring], np.s_[..., -1 - ring]):
                        now[edge] = then[edge]
    return _host({name: getattr(state, name) for name in (*MOVING, *_water(state), "p", "alt", "rqvften", "rthften")})


def _judge(ordinary, fast, nudged):
    """The outermost rows belong to the boundary table, which this state has not."""
    inside = lambda fields: {k: a[..., 2:-2, 2:-2] for k, a in fields.items()}
    return faults(inside(ordinary), inside(fast), inside(nudged))


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("options", STEP, ids=_named)
def test_the_fused_step_is_the_ordinary_step(forms, options, form):
    choose, launched = forms
    choose(None)
    ordinary, nudged = _step(options), _step(options, seed=3)
    assert not launched and np.isfinite(ordinary["w"]).all()
    moved = "qv" if "qv" in ordinary else "thp"
    assert np.abs(ordinary[moved] - _host({"q": getattr(start(options)[0], moved)})["q"]).max() > 1e-4, "nothing moved"
    choose(form)
    fast = _step(options)
    assert any((fast[name] != ordinary[name]).any() for name in ("u", "thp", moved)), "both runs were one form"
    if form == "WOOF-ArWen+":
        cfg = start(options)[1]         # the fused advection leaves these to the ordinary kernels, and says so
        advects = ((cfg.specified or cfg.nested) and cfg.h_sca_adv_order == cfg.h_mom_adv_order == 5
                   and {cfg.v_sca_adv_order, cfg.v_mom_adv_order} <= {3, 5})
        maps, fifth = state_maps(options), cfg.h_sca_adv_order == 5      # without maps the ordinary acoustic step stays
        expected = ({"ACOUSTIC"} if maps else set()) | ({"RK3_SLOW"} if fifth else set()) | (
            {"SLOW_FORCING"} if maps and fifth and not cfg.use_theta_m else set()) | ({"ADVECTION"} if advects else set())
        assert {part for part in launched if part.isupper()} - {"MIXING", "SCALARS"} == expected, launched
    said = _judge(ordinary, fast, nudged)
    assert not said, "; ".join(said)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("options", MIXING, ids=_named)
def test_the_fused_mixing_is_the_ordinary_mixing(forms, options, form):
    """Smagorinsky mixing and the sixth-order filter, which the fused form takes only with a boundary-layer scheme."""
    from woof.core import dycore
    choose, launched = forms

    def held(seed=None):
        state, cfg = start({"bl_pbl_physics": 5, **options}, seed)
        if seed is not None:       # both forms diffuse theta, a number near 300 held to 3e-5 K, not the perturbation
            base = state.thb if state.thb.ndim == 3 else state.thb[:, None, None]
            theta = state.thp + base
            nudge(theta, np.random.default_rng(seed + 1))
            state.thp[...] = state.thp0[...] = theta - base
        dycore.prepare_fixed_tendencies(state, cfg)
        return _host({name: array for name, array in state._scratch.items()
                      if name.startswith("smag_r") and getattr(array, "ndim", 0) == 3})
    choose(None)
    ordinary, nudged = held(), held(seed=3)
    assert len(ordinary) >= 9 and not launched
    choose(form)
    fast = held()
    assert form != "WOOF-ArWen+" or "MIXING" in launched, "the fused mixing did not run"
    said = _judge(ordinary, fast, nudged)
    assert not said, "; ".join(said)


#: The scalar transport alone, where a whole step will not go: updraughts through several layers a step (face Courant
#: numbers to 4 either way, where the fluxes sum whole cells), boundary tables, both vertical orders, no map factors.
STAGE = [dict(v_sca_adv_order=order, courant=courant, **edges) for order in (3, 5) for courant in (0.4, 4.0)
         for edges in ({}, NESTED, PERIODIC)] + [dict(msf=0.0, courant=4.0), dict(msf=0.0, v_sca_adv_order=5, courant=4.0)]
#: WRF's WENO fluxes in the last stage, with the limiter (4) and for either array alone.
STAGE += [dict(moist_adv_opt=4, scalar_adv_opt=4, courant=courant, **edges) for courant in (0.4, 4.0)
          for edges in ({}, NESTED, PERIODIC)] + [dict(moist_adv_opt=1, scalar_adv_opt=4, courant=0.4),
                                                  dict(moist_adv_opt=4, scalar_adv_opt=1, v_sca_adv_order=5, courant=0.4)]


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("options", STAGE, ids=_named)
def test_the_fused_scalar_transport_is_the_ordinary_transport(forms, monkeypatch, options, form):
    from types import SimpleNamespace
    import cupy as cp
    from woof.ingest import lateral_bc
    choose, launched = forms

    def moved(seed=None):
        changes = dict(options)
        courant = changes.pop("courant")
        state, cfg = start(changes, seed)
        nz, ny, nx = state.p.shape
        rng, noise = np.random.default_rng(9), np.random.default_rng(seed)
        mass, dt = float(state.mub2d.mean()), 12.0

        def field(*shape, scale=1.0, base=0.0):
            array = cp.asarray(scale * (2.0 * rng.random(shape) - 1.0) + base, dtype=cp.float32)
            if seed is not None:
                nudge(array, noise)
            return array
        thinnest = 1.0 / float(state.rdnw.max())
        ru, rv = (field(*shape, scale=0.3 * mass * cfg.dx / dt) for shape in ((nz, ny, nx + 1), (nz, ny + 1, nx)))
        ww = field(nz + 1, ny, nx, scale=courant * mass * thinnest / dt)
        if not (cfg.specified or cfg.nested):
            ru[..., -1], rv[:, -1] = ru[..., 0], rv[:, 0]
        state.mup0[...] = state.mup
        state.mup += field(ny, nx, scale=10.0)
        names = [*_water(state), "nr", "ni"]
        for name in ("nr", "ni"):
            getattr(state, name)[...] = getattr(state, name + "0")[...] = field(nz, ny, nx, scale=5e3, base=5e3)
        size = {name: float(getattr(state, name).max()) for name in names}
        sources = {name: field(nz, ny, nx, scale=1e-5 * mass * size[name]) for name in names}
        held = {name: field(nz, ny, nx, scale=1e-5 * mass * size[name]) for name in names[:3]}
        side = lambda *shape, scale: SimpleNamespace(value=field(*shape, scale=0.5 * scale, base=scale),
                                                     tendency=field(*shape, scale=scale / 600.0))
        width, tables = cfg.spec_bdy_width, {}
        for name in names if cfg.nested else ("qv", "qc"):
            scale = 0.5 * mass * size[name]
            tables[name] = SimpleNamespace(west=side(nz, ny, width, scale=scale), east=side(nz, ny, width, scale=scale),
                                           south=side(nz, width, nx, scale=scale), north=side(nz, width, nx, scale=scale))
        if cfg.specified or cfg.nested:
            state.lateral_boundaries = SimpleNamespace(seam_sides=())
            state._lateral_boundary_device = SimpleNamespace(weights={}, next_weight_slot=0, scratch_slots=set(),
                                                             device_nbytes=0, clock=None)
            monkeypatch.setattr(lateral_bc, "_active_device_interval",
                                lambda state, cfg: (SimpleNamespace(fields=tables), 60.0, 12.0, 0.0))
        physics = SimpleNamespace(scalar_for=sources.get)
        for stage, part in enumerate((dt / 3, dt / 2, dt)):
            choose.stage(state, cfg, ru, rv, ww, part, final=stage == 2, apply_relax=stage == 0,
                         physics_tendencies=physics, fixed_tendencies=held, export_advective_forcing=stage == 0)
        return _host({**{name: getattr(state, name) for name in names}, "rqvften": state.rqvften})
    choose(None)
    ordinary, nudged = moved(), moved(seed=3)
    assert not launched and all(ordinary[name].min() >= 0.0 for name in ordinary if name != "rqvften")
    choose(form)
    fast = moved()
    fused = {"pd_fluxes_fast", "pd_scale_phlow_2d", "pd_apply_divlow_2d"}
    packed = form == "WOOF-ArWen+" and not PERIODIC.items() <= options.items()
    assert "SCALARS" in launched if packed else fused <= launched, launched
    said = faults(ordinary, fast, nudged)
    assert not said, "; ".join(said)
