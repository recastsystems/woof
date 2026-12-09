"""What a restart may change, and why the time step is not one of them.

The breakage: on 3 Dec 2026 a 200 m run could not move to a longer time
step at an hourly checkpoint, the refusal did not say why, and it was not
clear before the run whether a restart keeps the 5-minute output and the
hourly checkpoints going.  docs/public/RESTARTS.md states the answer;
these tests hold the engine to it.
"""

from __future__ import annotations

import dataclasses
from dataclasses import replace

import pytest

from woof.config import RunConfig
from woof.core import model as core_model
from woof.io.restart import (CONFIG_RUN_LENGTH_FIELDS, DT_RESTART_NOTICE,
                              _require_config_match)


def _cfg(**overrides):
    return replace(RunConfig(12, 12, 8, 1000., 1000., 10000., 6., 60.),
                   **overrides)


def test_a_changed_time_step_is_refused_with_the_reason_and_what_to_do():
    cfg = _cfg()
    stored = dataclasses.asdict(cfg)
    with pytest.raises(ValueError) as refusal:
        _require_config_match(stored, replace(cfg, dt=7.5), "checkpoint")
    text = str(refusal.value)
    assert "dt: restart=6.0 run=7.5" in text
    assert DT_RESTART_NOTICE in text
    for remedy in ("start a new run from the beginning", "woof downscale",
                   "use_adaptive_time_step = true"):
        assert remedy in text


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
    # The time step is not tolerated anywhere.
    assert "dt" not in CONFIG_RUN_LENGTH_FIELDS
    assert "dt" not in core_model.RESTART_TOLERATED_RUN_FIELDS
