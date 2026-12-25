"""WENO transport (options 3 and 4) of every scalar array, and of arrays that do not share an option.

THE BREAKAGE THIS PREVENTS.  WRF gives each of its arrays (moist, scalar, chem, tracer, TKE) an option of its own.  A
run with moist_adv_opt = 3 and scalar_adv_opt = 1 stopped on its first last stage: the numbers asked for the limiter's
face arrays, which were made for the moisture's option alone.  Chemistry, passive tracers and TKE had no WENO form.
Here one field is carried by one array under every pair of options, and by one array after another under one option:
what it becomes depends on its own option and on nothing else.
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]

NZ, NY, NX, DT = 14, 21, 27, 12.0
EDGES = {"specified": dict(specified=True, spec_zone=1, relax_zone=4, spec_bdy_width=5), "open": dict(open_x=True, open_y=True),
         "periodic": {}}


@pytest.fixture(params=["fast", "strict"])
def numerics_mode(request, monkeypatch):
    from woof import numerics
    monkeypatch.setenv("GPUWM_NUMERICS", request.param)
    monkeypatch.setattr(numerics, "_mode", request.param)
    return request.param


def _state(edges, **options):
    """Map factors, a hybrid column, rough winds and one field with a sharp edge, dry cells and a value near nothing."""
    import cupy as cp
    from woof.verify.npref import random_acoustic_state
    scheme = options.pop("mp_physics", 8)
    base = {name: options.pop(name) for name in ("km_opt", "tracer_opt", "chem_sets") if name in options}
    state, cfg = random_acoustic_state(seed=3, nz=NZ, ny=NY, nx=NX, hybrid_opt=2, hill_height=300.0, msf_amp=0.05,
                                       f_amp=1e-4, moist=True, mp_physics=scheme)
    cfg = dataclasses.replace(cfg, **{"h_sca_adv_order": 5, **EDGES[edges], **options, **base})
    rng = np.random.default_rng(17)
    q = 1e-3 * (1.0 + 0.4 * rng.standard_normal((NZ, NY, NX)))
    q[:, 6:12, 8:16] *= 5.0
    q[:, :, 3:6] = 0.0
    q[:, 14:, 18:] = 3e-12
    field = cp.asarray(np.maximum(q, 0.0), dtype=cp.float32)
    mass, thinnest = float(state.mub2d.mean()), 1.0 / float(state.rdnw.max())
    wave = lambda *shape, scale: cp.asarray(scale * (2.0 * rng.random(shape) - 1.0), dtype=cp.float32)
    ru = wave(NZ, NY, NX + 1, scale=0.2 * mass * cfg.dx / DT)
    rv = wave(NZ, NY + 1, NX, scale=0.2 * mass * cfg.dx / DT)
    rw = wave(NZ + 1, NY, NX, scale=0.2 * mass * abs(thinnest) / DT)
    rw[0] = rw[-1] = 0.0
    if edges == "periodic":
        ru[..., -1], rv[:, -1] = ru[..., 0], rv[:, 0]
    state.mup0[...] = state.mup
    state.mup += wave(NY, NX, scale=10.0)
    source = wave(NZ, NY, NX, scale=1e-9 * mass)
    return state, cfg, field, (ru, rv, rw), source


def _last_stage(state, cfg, winds, held=None, physics=None):
    from woof.core.moist import advance_scalars_stage
    advance_scalars_stage(state, cfg, *winds, DT, final=True, apply_relax=False, fixed_tendencies=held,
                          physics_tendencies=None if physics is None else SimpleNamespace(scalar_for=physics.get))


def _numbers_and_masses(edges, moist, scalar, strict_order, monkeypatch, **options):
    from woof.core import moist as module
    state, cfg, field, winds, source = _state(edges, moist_adv_opt=moist, scalar_adv_opt=scalar, **options)
    if strict_order:
        monkeypatch.setattr(module, "WRF_EXACT", True)
    names = [name for name in module.moist_species(state)]
    for name in names:
        getattr(state, name)[...] = getattr(state, name + "0")[...] = field
    _last_stage(state, cfg, winds, held={name: source for name in names}, physics={name: source for name in names})
    import cupy as cp
    return {name: cp.asnumpy(getattr(state, name)) for name in names}


@pytest.mark.parametrize("edges", EDGES)
@pytest.mark.parametrize("order", ["ordinary", "wrf-order"])
def test_each_array_is_moved_by_its_own_option(edges, order, numerics_mode, monkeypatch):
    """Every pair of options of the two microphysics arrays: a mass equals the mass of the run where both arrays took
    the mass's option, a number likewise, bit for bit; with 0 and 1 alone the numbers follow the moisture, as before."""
    strict_order = order == "wrf-order"
    move = lambda moist, scalar: _numbers_and_masses(edges, moist, scalar, strict_order, monkeypatch)
    same = {option: move(option, option) for option in (0, 1, 2, 3, 4)}
    for option, fields in same.items():
        assert all(np.isfinite(field).all() for field in fields.values()), option
        # one field, one option: every species of both arrays became the same
        words = {name: field.tobytes() for name, field in fields.items() if name not in ("qv",)}
        assert len(set(words.values())) == 1, option
    assert len({fields["qr"].tobytes() for fields in same.values()}) == 5, "two options moved it alike"
    for moist in (0, 1, 2, 3, 4):
        for scalar in (0, 1, 2, 3, 4):
            if moist == scalar:
                continue
            got = move(moist, scalar)
            numbers = scalar if {moist, scalar} & {2, 3, 4} else moist
            assert got["qr"].tobytes() == same[moist]["qr"].tobytes(), (moist, scalar)
            assert got["nr"].tobytes() == same[numbers]["nr"].tobytes(), (moist, scalar)


@pytest.mark.parametrize("option", [0, 1, 3, 4])
@pytest.mark.parametrize("edges", EDGES)
def test_a_passive_tracer_moves_as_the_moisture_of_its_option(edges, option, numerics_mode):
    """``tracer_adv_opt`` 3 and 4.  The TR17 tracers are signed and take no floor: a field near 1, which needs none."""
    import cupy as cp
    state, cfg, field, winds, source = _state(edges, moist_adv_opt=option, tracer_adv_opt=option, tracer_opt=2)
    field = field + 1.0
    state.tr17_1, state.tr17_10 = cp.array(field), cp.array(field)
    state.qc[...] = state.qc0[...] = field
    _last_stage(state, cfg, winds, held={"tr17_1": source, "qc": source})
    want, got = cp.asnumpy(state.qc), cp.asnumpy(state.tr17_1)
    assert np.isfinite(got).all() and not np.array_equal(got, cp.asnumpy(field))
    # The limiter's fused passes end in the floor the tracers do not take, so theirs is the ordinary one: equal to rounding.
    np.testing.assert_allclose(got, want, rtol=3e-6, atol=2e-6)      # of a field near 1


@pytest.mark.parametrize("option", [1, 3, 4])
@pytest.mark.parametrize("edges", EDGES)
@pytest.mark.parametrize("km_opt", [2, 5])
def test_tke_moves_as_the_moisture_of_its_option(edges, option, km_opt, numerics_mode):
    """``tke_adv_opt`` 3 and 4.  Without a source both closures' budgets are the moisture's; with one, km_opt = 2 folds
    it before the limiter (1 and 4) and 3 adds it in the update, as the moisture does."""
    import cupy as cp
    from woof.core.moist import advance_tke_stage
    state, cfg, field, winds, source = _state(edges, moist_adv_opt=option, km_opt=km_opt, bl_pbl_physics=0)
    object.__setattr__(cfg, "tke_adv_opt", option)
    source = source if km_opt == 2 else None
    state.tke, state.tke0 = cp.array(field), cp.array(field)
    state.qc[...] = state.qc0[...] = field
    _last_stage(state, cfg, winds, held=None if source is None else {"qc": source})
    advance_tke_stage(state, cfg, *winds, DT, final=True, fixed_tendency=source)
    inside = np.s_[:, 1:-1, 1:-1] if edges == "specified" else np.s_[:]
    want, got = cp.asnumpy(state.qc)[inside], cp.asnumpy(state.tke)[inside]
    assert np.isfinite(got).all() and got.min() >= 0.0
    np.testing.assert_allclose(got, want, rtol=3e-6, atol=1e-9)


def test_tke_refuses_a_transport_it_does_not_carry():
    import cupy as cp
    from woof.core.moist import advance_tke_stage
    state, cfg, field, winds, _ = _state("periodic", km_opt=2)
    state.tke, state.tke0 = cp.array(field), cp.array(field)
    object.__setattr__(cfg, "tke_adv_opt", 2)
    with pytest.raises(ValueError, match="tke_adv_opt = 2"):
        advance_tke_stage(state, cfg, *winds, DT, final=True)


WHOLE = dict(momentum_adv_opt=3, moist_adv_opt=4, scalar_adv_opt=4, h_mom_adv_order=5, v_mom_adv_order=5, h_sca_adv_order=5,
             v_sca_adv_order=5)


@pytest.mark.parametrize("options", [{}, dict(scalar_adv_opt=3), dict(moist_adv_opt=3, scalar_adv_opt=1)],
                         ids=["4-and-4", "4-and-3", "3-and-1"])
def test_two_cards_write_the_words_of_one(options):
    """A domain split over cards (here twice the same one): the rows they exchange are as wide as WENO reaches."""
    from tilestream.ranks_gate import config, integrate
    integrate(dataclasses.replace(config(nx=96, ny=80, nz=12), **{**WHOLE, **options}), mode="threads", nsteps=3)


@pytest.mark.parametrize("feedback", [0, 1])
@pytest.mark.parametrize("options", [{}, dict(moist_adv_opt=3, scalar_adv_opt=3), dict(moist_adv_opt=1, scalar_adv_opt=4)],
                         ids=["4-and-4", "3-and-3", "1-and-4"])
def test_a_nest_steps_with_weno_under_an_open_parent(feedback, options, monkeypatch):
    """NSSL's two-moment scheme (18, whose authors name 4 and 4) in a supercell started from a sounding, with open edges and
    a nest over its updraught, in both forms of feedback: finite, nothing below zero, and not the positive-definite run."""
    from datetime import datetime
    import cupy as cp
    from woof import numerics
    from woof.config import RunConfig, validate_run_config
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.model import execute_experiment
    from woof.core.moist import moist_species
    from woof.core.nest import NestCoupler
    from woof.experiment import DomainConfig, ExperimentConfig, ProjectionConfig, VerticalConfig
    from woof.verify.cases import wk82
    from woof.verify.cases.nest_ideal_common import assemble_idealized_tree, consume_history_reflectivity
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    # A warm bubble that condenses within the minutes run here.
    monkeypatch.setattr(wk82, "BUBBLE_DELT", 6.0)

    def ends(**changes):
        cfg = validate_run_config(RunConfig(
            nx=48, ny=48, nz=40, dx=1000.0, dy=1000.0, ztop=16000.0, dt=6.0, run_seconds=360.0, moist=True, mp_physics=18,
            km_opt=4, c_s=0.25, damp_opt=3, zdamp=4000.0, dampcoef=0.2, open_x=True, open_y=True, emdiv=0.01,
            time_step_sound=6, output_interval_s=360.0, **{**WHOLE, **changes}))
        coord = make_vertical_coord(cfg.nz)
        root = wk82.build(cfg, coord, make_base_state(coord, lambda z: wk82.wk82_sounding(z)[0], p_surf=cfg.p_surf,
                                                      ztop=cfg.ztop))
        child = dataclasses.replace(cfg, nx=54, ny=54, dx=cfg.dx / 3, dy=cfg.dy / 3, dt=2.0, open_x=False, open_y=False,
                                    nested=True, grid_id=2)
        place = dict(history_interval_s=360.0)
        exp = ExperimentConfig(
            name="storm", start_time=datetime(1982, 5, 20), run_seconds=360.0, vertical=VerticalConfig((), 0.0, 1, 0.2),
            projection=ProjectionConfig("lambert", 35.0, -97.0, 30.0, 60.0, -97.0), restart_interval_s=0.0, feedback=feedback,
            domains=(DomainConfig(grid_id=1, parent_id=0, i_parent_start=1, j_parent_start=1, parent_grid_ratio=1,
                                  parent_time_step_ratio=1, run=cfg, time_step=6, **place),
                     DomainConfig(grid_id=2, parent_id=1, i_parent_start=16, j_parent_start=16, parent_grid_ratio=3,
                                  parent_time_step_ratio=3, run=child, **place)))
        model = assemble_idealized_tree(exp, root, coupler_factory=lambda node: NestCoupler(node, feedback=feedback))
        execute_experiment(model, history_handler=lambda _m, node, ticks: consume_history_reflectivity(node, ticks))
        assert model.node(2).coupler.feedback == feedback
        out = {}
        for number in (1, 2):
            state = model.node(number).state
            for name in ("w", "thp", *moist_species(state)):
                field = cp.asnumpy(getattr(state, name))
                assert np.isfinite(field).all(), (number, name)
                assert name in ("w", "thp") or field.min() >= 0.0, (number, name)
                out[number, name] = field
        return out
    weno, limited = ends(**options), ends(moist_adv_opt=1, scalar_adv_opt=1)
    for number in (1, 2):
        assert weno[number, "w"].max() > 3.0 and weno[number, "qc"].max() > 1e-4
        assert (weno[number, "qc"] != limited[number, "qc"]).any() and (weno[number, "thp"] != limited[number, "thp"]).any()
