"""moist_adv_opt = 2 and scalar_adv_opt = 2: WRF's monotonic moisture transport.

The kernel (``advect_scalar_mono``) shipped for the smoke scalars only
(``chem_adv_opt = 2``), and a WRF setup that asked for it for moisture was
refused, WRF's own 4 km examples among them; a configuration file that said 2
ran the ordinary transport without a word.
"""
import dataclasses

import numpy as np
import pytest

from woof.config import RunConfig, validate_run_config


def _cfg(**changes):
    values = dict(nx=24, ny=12, nz=8, dx=3000., dy=3000., ztop=12000., dt=20.,
                  run_seconds=60., moist=True, mp_physics=8)
    return RunConfig(**(values | changes))


@pytest.mark.parametrize("name", ["moist_adv_opt", "scalar_adv_opt"])
def test_the_value_is_admitted_and_what_it_cannot_run_with_is_named(name):
    validate_run_config(_cfg(**{name: 2}))
    with pytest.raises(ValueError, match=f"{name} = 5: .* another value would run as the ordinary"):
        validate_run_config(_cfg(**{name: 5}))
    with pytest.raises(ValueError, match="set h_sca_adv_order = 5"):
        validate_run_config(_cfg(**{name: 2}, h_sca_adv_order=3))
    with pytest.raises(ValueError, match="set v_sca_adv_order = 3 or 5"):
        validate_run_config(_cfg(**{name: 2}, v_sca_adv_order=4))


def test_each_array_follows_its_own_option_and_older_runs_are_unchanged():
    from woof.core.moist import species_adv_opt
    both = _cfg(moist_adv_opt=2, scalar_adv_opt=1)
    assert [species_adv_opt(both, name) for name in ("qv", "qi", "qh", "nr", "ni")] == [2, 2, 2, 1, 1]
    numbers = _cfg(moist_adv_opt=1, scalar_adv_opt=2)
    assert [species_adv_opt(numbers, name) for name in ("qv", "qi", "nr", "ni")] == [1, 1, 2, 2]
    # With 0 and 1 only, the numbers keep following moist_adv_opt, as before.
    for moist in (0, 1):
        for scalar in (0, 1):
            old = _cfg(moist_adv_opt=moist, scalar_adv_opt=scalar)
            assert {species_adv_opt(old, name) for name in ("qv", "qi", "nr", "ni")} == {moist}


@pytest.mark.parametrize("name", ["moist_adv_opt", "scalar_adv_opt"])
def test_its_memory_and_its_kernel_are_planned(name):
    from woof.core.chem_context import MONO_IMPLICIT_SLOT, MONO_SCRATCH_SLOTS
    from woof.core.preflight import scratch_slot_registry
    slots = scratch_slot_registry(_cfg(**{name: 2}))
    assert {*MONO_SCRATCH_SLOTS, MONO_IMPLICIT_SLOT, "pd_fxl", "pd_fzc"} <= set(slots)
    assert not set(MONO_SCRATCH_SLOTS) & set(scratch_slot_registry(_cfg()))


def _state(cp, cfg):
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.state import init_at_rest
    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, lambda z: np.full_like(z, 300.), cfg.p_surf, cfg.ztop)
    state = init_at_rest(cfg, coord, base)
    # A square block of moist air and of rain drops in a uniform background.
    block = np.zeros((cfg.nz, cfg.ny, cfg.nx), dtype=np.float32)
    block[2:5, 3:9, 6:12] = 1.
    for name, low, high in (("qv", .002, .012), ("nr", 1e3, 5e4)):
        getattr(state, name)[:] = cp.asarray(low + (high - low) * block, dtype=cp.float32)
    state.mup0[:] = state.mup
    return state


def _advance(cp, state, cfg, steps, u=20.):
    from woof.core.moist import advance_scalars_stage
    mass = state.c1h[:, None, None] * state.mub2d[None] + state.c2h[:, None, None]
    ru = cp.zeros_like(state.u)
    ru[:, :, :-1] = u * mass
    ru[:, :, -1] = ru[:, :, 0]
    rv, ww = cp.zeros_like(state.v), cp.zeros_like(state.w)
    for _ in range(steps):
        for name in ("qv", "nr"):
            getattr(state, name + "0")[:] = getattr(state, name)
        for dt_eff, final in ((cfg.dt / 3., False), (cfg.dt / 2., False), (cfg.dt, True)):
            advance_scalars_stage(state, cfg, ru, rv, ww, dt_eff=dt_eff, final=final)
    return ru, rv, ww


@pytest.mark.gpu
def test_the_monotonic_transport_makes_no_new_extremes():
    """A square block carried 40 steps: the positive-definite transport overshoots it, this one does not."""
    cp = pytest.importorskip("cupy")
    extremes = {}
    for option in (1, 2):
        cfg = _cfg(moist_adv_opt=option, scalar_adv_opt=option)
        state = _state(cp, cfg)
        total = [float(getattr(state, name).astype(cp.float64).sum()) for name in ("qv", "nr")]
        _advance(cp, state, cfg, 40)
        extremes[option] = [(float(getattr(state, name).min()), float(getattr(state, name).max()))
                            for name in ("qv", "nr")]
        for name, before in zip(("qv", "nr"), total):
            # The uniform level mass makes the plain sum the carried mass.
            after = float(getattr(state, name).astype(cp.float64).sum())
            np.testing.assert_allclose(after, before, rtol=2e-6)
    print(extremes)
    for (low, high), (least, most) in zip(((.002, .012), (1e3, 5e4)), extremes[2]):
        assert least >= low * (1. - 2e-6) and most <= high * (1. + 2e-6)
        assert most > .6 * high
    (least, most), _ = extremes[1]
    assert most > .012 * 1.01 or least < .002 * .99


@pytest.mark.gpu
@pytest.mark.parametrize("edges", ["periodic", "specified"])
def test_the_final_stage_is_the_wrf_routine(edges):
    """One final stage against the word-for-word WRF reference of the kernel's own test."""
    cp = pytest.importorskip("cupy")
    from woof.core.chem_advect_mono import np_advect_mono
    from woof.core.moist import advance_scalars_stage
    cfg = _cfg(moist_adv_opt=2, scalar_adv_opt=2, specified=edges == "specified")
    state = _state(cp, cfg)
    state.qv0[:], state.nr0[:] = state.qv, state.nr
    before = {name: cp.asnumpy(getattr(state, name)) for name in ("qv", "nr")}
    mass = state.c1h[:, None, None] * state.mub2d[None] + state.c2h[:, None, None]
    ru, rv, ww = cp.zeros_like(state.u), cp.zeros_like(state.v), cp.zeros_like(state.w)
    ru[:, :, :-1], rv[:, :-1, :] = 25. * mass, -12. * mass
    ru[:, :, -1], rv[:, -1, :] = ru[:, :, 0], rv[:, 0, :]
    ww[1:-1] = 3.
    host = lambda x: np.ascontiguousarray(cp.asnumpy(x))
    column = host(state.mub2d + state.mup)
    advance_scalars_stage(state, cfg, ru, rv, ww, dt_eff=cfg.dt, final=True, apply_relax=False)
    from types import SimpleNamespace
    coord = SimpleNamespace(**{name: host(getattr(state, name)) for name in ("c1h", "c2h", "rdnw", "fnm", "fnp")})
    for name, q in before.items():
        result = np_advect_mono(
            q=q, q0=q, ru=host(ru), rv=host(rv), rw=host(ww), rw_implicit=np.zeros_like(host(ww)),
            mut=column, mu_old=host(state.mup0), mub=host(state.mub2d), coord=coord, dx=cfg.dx, dy=cfg.dy,
            dt=cfg.dt, tend=np.zeros_like(q), msft=np.ones_like(column), msfty=np.ones_like(column),
            open_x=edges == "specified", open_y=edges == "specified", boundary="specified",
            v_order=cfg.v_sca_adv_order)
        levels = coord.c1h[:, None, None] * column[None] + coord.c2h[:, None, None]
        expected = q + cfg.dt * result["tendency"] / levels
        got = host(getattr(state, name))
        inside = (slice(None), slice(2, -2), slice(2, -2)) if edges == "specified" else ...
        assert np.abs(expected - q)[inside].max() > .01 * q.max()
        np.testing.assert_allclose(got[inside], expected[inside], rtol=3e-6)
