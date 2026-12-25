"""``lbc_outflow``: where the wind leaves a specified domain its edge passes the model's own air out.

What the served tables do on a card is tests/test_lateral_outflow_gpu.py; here, which runs take the rule, what
it is called in a configuration and what it costs in a memory plan.
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest


def _config(**changes):
    from woof.config import RunConfig
    return RunConfig(nx=24, ny=20, nz=6, dx=3000., dy=3000., ztop=12000., dt=15., run_seconds=3600., moist=True,
                     specified=True, spec_zone=1, relax_zone=4, spec_bdy_width=5, **changes)


@pytest.fixture
def fast(monkeypatch):
    from woof import numerics
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    monkeypatch.setattr(numerics, "peek", lambda: "fast")


def test_a_specified_root_takes_the_rule_in_fast_numerics(fast, monkeypatch):
    """Named breakage: an edge the wind leaves by held the frames' air and grew a line of storms."""
    from woof import numerics, wrf_exact
    from woof.ingest import lateral_outflow as rule
    cfg = _config()
    assert cfg.lbc_outflow == "model"
    for ask in (rule.applies, rule.planned):
        assert ask(cfg)
        assert not ask(replace(cfg, lbc_outflow="forcing"))
        assert not ask(replace(cfg, specified=False, nested=True))
        assert not ask(replace(cfg, relax_timescale_s=600.0))       # woof downscale --point's own zone
    monkeypatch.setattr(wrf_exact, "ENABLED", True)
    assert not rule.applies(cfg) and not rule.planned(cfg)
    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    monkeypatch.setattr(numerics, "peek", lambda: "strict")
    assert not rule.applies(cfg) and not rule.planned(cfg)


def test_a_state_takes_it_only_while_it_steps_its_own_edge(fast, monkeypatch):
    from woof.core import launch_observer
    from woof.ingest import lateral_outflow as rule
    cfg = _config()

    def state(**changes):
        record = dict(clock=object(), rolling=False, outflow_served=False)
        sides = changes.pop("seam_sides", ())
        extra = {name: changes.pop(name) for name in ("_dfi_boundary_start", "_host_setup_state") if name in changes}
        return SimpleNamespace(_lateral_boundary_device=SimpleNamespace(**{**record, **changes}),
                               lateral_boundaries=SimpleNamespace(seam_sides=sides), **extra)

    assert rule.active(state(), cfg)
    assert rule.active(state(seam_sides=("east", "north")), cfg)                        # a tile at two sides
    assert not rule.active(state(seam_sides=("west", "east", "south", "north")), cfg)   # a tile at none
    assert not rule.active(state(outflow_served=True), cfg)      # a packed member's tables carry it already
    assert not rule.active(state(rolling=True), cfg)
    assert not rule.active(state(_dfi_boundary_start=0.0), cfg)
    assert not rule.active(state(_host_setup_state=True), cfg)
    monkeypatch.setattr(launch_observer, "OBSERVER", lambda *a, **k: None)
    assert rule.active(state(), cfg)     # the adjoint records the edge the forecast has, and differentiates it


@pytest.mark.parametrize("dt", [15, 54])
def test_a_state_stepped_without_a_domain_clock_has_the_run_s_boundary_clock(fast, dt):
    """Named breakage: the sensitivity door's state had no clock, so its edge was WRF's zone: on a real 3 km case
    its forecast's 10 m wind was up to 7.9 m/s from ``woof run``'s in the outer 8 rows after 15 minutes.

    Steps of 54 s pass the hour inside a step; both clocks then start at the time since that hour."""
    import numpy as np
    from woof.core.clock import DomainClock
    from woof.ingest import lateral_bc
    cfg = replace(_config(), dt=float(dt))
    starts = (0.0, 3600.0)
    record = SimpleNamespace(clock=None, rolling=False, outflow_served=False)
    state = SimpleNamespace(
        elapsed_seconds=0.0, _lateral_boundary_device=record,
        lateral_boundaries=SimpleNamespace(seam_sides=(), interval_at=lambda t: SimpleNamespace(
            start_seconds=max(s for s in starts if s <= t))))
    lateral_bc.bind_state_clock(state, cfg)
    run = DomainClock(SimpleNamespace(step_ticks=dt, dt_fp32=np.float32(dt), lbc_interval_ticks=3600,
                                      lbc_round_ticks=dt if 3600 % dt else 1), 1, 10**6)
    for step in range(7200 // dt):
        if run.lbc_reset_due():
            run.mark_force()
        run.prepare_step()
        lateral_bc.enter_step(state)
        assert record.clock.elapsed_seconds == run.elapsed_seconds
        assert record.clock.dtbc_launch_fp32 == run.dtbc_launch_fp32
        assert record.clock.dtbc_launch_fp32.dtype == np.float32
        run.advance()
        state.elapsed_seconds += cfg.dt
    lateral_bc.bind_state_clock(state, cfg)                      # a clock that is there stays
    assert type(record.clock) is lateral_bc.StateClock
    record.clock = run
    lateral_bc.bind_state_clock(state, cfg)
    lateral_bc.enter_step(state)
    assert record.clock is run


def test_the_key_is_refused_by_name_and_absent_from_identity_at_its_default():
    from woof.checkpoint_identity import CAMPAIGN_IMPLICIT_RUN_KEYS
    from woof.config import ConfigurationRefused, validate_run_config
    from woof.ingest.prepared_cache import PREPARATION_INERT_RUN_FIELDS
    from woof.io.restart import configuration_echo
    cfg = _config()
    with pytest.raises(ConfigurationRefused, match="lbc_outflow must be"):
        validate_run_config(replace(cfg, lbc_outflow="wrf"))
    assert CAMPAIGN_IMPLICIT_RUN_KEYS["lbc_outflow"] == "model"
    assert "lbc_outflow" not in configuration_echo(cfg)
    assert configuration_echo(replace(cfg, lbc_outflow="forcing"))["lbc_outflow"] == "forcing"
    assert "run.lbc_outflow" in PREPARATION_INERT_RUN_FIELDS


def test_the_served_tables_are_in_the_memory_plan(fast):
    """Named breakage: a run admitted without them stops on an unplanned scratch slot at its first step."""
    from woof.core.preflight import lbc_interval_values, scratch_slot_registry
    from woof.ingest.lateral_outflow import shape_values, weight_values
    cfg = _config()
    slots = scratch_slot_registry(cfg, n_lbc_intervals=2)
    assert slots["lbc_outflow_tables"] == (lbc_interval_values(cfg),)
    assert slots["lbc_outflow_weight"] == (weight_values(cfg),) == (2*6*24,)
    assert slots["lbc_outflow_shape"] == (shape_values(cfg),) == (6*24,)
    plain = scratch_slot_registry(replace(cfg, lbc_outflow="forcing"), n_lbc_intervals=2)
    assert not [name for name in plain if name.startswith("lbc_outflow")]
