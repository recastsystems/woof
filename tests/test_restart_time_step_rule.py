"""What a restart may change, the time step of a fixed-step run included.

The breakage: a forecast on a fixed step that went unstable at hour 20 could
not go on from its checkpoint at a shorter step ("dt: restart=15.0 run=10.0"),
so its 20 hours were run again.  docs/public/RESTARTS.md states the rules;
these tests hold the engine to them.
"""

from __future__ import annotations

import dataclasses
from dataclasses import replace
from types import SimpleNamespace

import pytest

from woof.config import RunConfig
from woof.core import model as core_model
from woof.io import restart
from woof.io.restart import (CONFIG_RUN_LENGTH_FIELDS, RestartMismatchError,
                              _require_config_match)


def _cfg(**overrides):
    return replace(RunConfig(12, 12, 8, 1000., 1000., 10000., 6., 60.),
                   **overrides)


@pytest.mark.parametrize("step", (4.0, 7.5))
def test_a_fixed_step_run_goes_on_at_another_step_and_says_so(step, capsys):
    cfg = _cfg()
    _require_config_match(dataclasses.asdict(cfg),
                          replace(cfg, dt=step, time_step_sound=6), "checkpoint")
    said = " ".join(capsys.readouterr().err.split())
    assert f"dt 6.0 -> {step}" in said
    assert "time_step_sound" in said


def test_a_step_does_not_carry_another_change_with_it():
    cfg = _cfg()
    with pytest.raises(ValueError) as refusal:
        _require_config_match(dataclasses.asdict(cfg),
                              replace(cfg, dt=4.0, epssm=0.3), "checkpoint")
    assert "epssm" in str(refusal.value)
    assert "dt:" not in str(refusal.value)


def test_the_clock_mode_still_binds():
    cfg = _cfg()
    with pytest.raises(ValueError, match="use_adaptive_time_step"):
        _require_config_match(dataclasses.asdict(cfg),
                              replace(cfg, use_adaptive_time_step=True), "checkpoint")


def _identity(step, *, sound=4, adaptive=False, nx=100):
    return {"experiment_identity": {"domains": [
                {"grid_id": 1, "time_step": int(step),
                 "time_step_fract_num": 0, "time_step_fract_den": 1,
                 "run": {"dt": step, "time_step_sound": sound, "nx": nx,
                         "use_adaptive_time_step": adaptive}},
                {"grid_id": 2, "time_step": None,
                 "run": {"dt": step / 3, "time_step_sound": sound, "nx": nx,
                         "use_adaptive_time_step": adaptive}}]},
            "execution_plan": {"domains": [
                {"grid_id": 1, "dt_s": step, "nx": nx,
                 "physics_cadences": {"radt": {"steps": 900 / step}}}]}}


@pytest.mark.parametrize("live, same", [
    (_identity(10.0, sound=6), True),
    (_identity(10.0, nx=120), False),
    (_identity(10.0, adaptive=True), False),
])
def test_the_run_identity_is_compared_without_a_fixed_step(live, same):
    header = {"experiment_fingerprint_components": _identity(15.0)}
    model = SimpleNamespace(_experiment_fingerprint_components=live)
    assert restart._identity_matches_under_current_rules(header, model) is same


def test_an_adaptive_run_keeps_its_configured_step_in_the_identity():
    header = {"experiment_fingerprint_components": _identity(15.0, adaptive=True)}
    model = SimpleNamespace(
        _experiment_fingerprint_components=_identity(10.0, adaptive=True))
    assert not restart._identity_matches_under_current_rules(header, model)


def test_the_checkpoint_time_is_read_in_the_new_steps_ticks():
    # 15 s counts in whole seconds, 7.5 s in halves.
    header = {"elapsed_ticks": 72000, "domain_start_ticks": 0, "tick_den": 1}
    live = restart._on_live_ticks(header, 2, 1)
    assert (live["elapsed_ticks"], live["tick_den"]) == (144000, 2)
    assert header["tick_den"] == 1
    assert restart._on_live_ticks(header, 1, 1) is header
    adaptive = {**header, "adaptive_clock": {"step_ticks": 15}}
    assert restart._on_live_ticks(adaptive, 2, 1) is adaptive
    with pytest.raises(RestartMismatchError, match="0.5 s"):
        restart._on_live_ticks({"elapsed_ticks": 1, "tick_den": 2}, 1, 1)


def test_a_step_that_does_not_reach_the_checkpoint_names_ones_that_do():
    assert restart._dividing_steps(72000.0, 7.0) == "5 s, 6 s, 8 s"


def test_output_and_checkpoint_cadence_and_run_length_may_change():
    cfg = _cfg(output_interval_s=300.0, restart_interval_s=3600.0)
    stored = dataclasses.asdict(cfg)
    _require_config_match(stored, replace(cfg, output_interval_s=900.0,
                                           restart_interval_s=1800.0,
                                           run_seconds=120.0), "checkpoint")


def test_what_the_restart_guide_promises_stays_true():
    # Run length, history cadence and checkpoint cadence (per run).
    for name in ("run_seconds", "output_interval_s", "restart_interval_s"):
        assert name in CONFIG_RUN_LENGTH_FIELDS
        assert name in core_model.RESTART_TOLERATED_RUN_FIELDS
    # Each domain's history cadence and window.
    for name in ("history_interval_s", "history_begin_s", "history_end_s"):
        assert name in core_model.RESTART_TOLERATED_DOMAIN_FIELDS
    # The step may change, and stays in the fingerprint so no digest moves.
    assert core_model.RESTART_STEP_RUN_FIELDS == ("dt", "time_step_sound")
    assert "dt" not in core_model.RESTART_TOLERATED_RUN_FIELDS


def test_the_physics_setup_follows_the_step_and_keeps_the_minutes(monkeypatch):
    """Breakage: every check of the configuration let 15 s go on at 10 s, and the
    physics setup refused it, because it holds radiation's 15 minutes as 150 steps."""

    def setup(cfg, minutes=15.0):
        steps = round(minutes * 60 / cfg.dt)
        return {"schema_version": restart.PHYSICS_SETUP_SCHEMA_VERSION,
                "configuration_sha256": restart._configuration_fingerprint(cfg),
                "driver": {"class": "PhysicsDriver", "cadence": {
                    "radt_minutes": minutes, "stepra": steps, "radt_seconds": steps * cfg.dt}}}

    def resume(run, minutes=15.0):
        monkeypatch.setattr(restart, "physics_setup_identity", lambda _state, cfg: setup(cfg, minutes))
        restart._require_physics_setup_match(header, None, run, "checkpoint")

    cfg = _cfg()
    header = {"config": dataclasses.asdict(cfg), "physics_setup": setup(cfg)}
    header["physics_setup_fingerprint"] = restart._json_sha256(header["physics_setup"])
    resume(cfg)
    resume(replace(cfg, dt=4.0))
    with pytest.raises(RestartMismatchError, match="driver"):
        resume(replace(cfg, dt=4.0), minutes=10.0)
    with pytest.raises(RestartMismatchError, match="configuration_sha256, driver"):
        resume(replace(cfg, dt=4.0, epssm=0.3))
