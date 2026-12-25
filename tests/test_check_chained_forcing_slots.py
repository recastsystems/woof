"""`woof check` prices the one forcing interval every forecast holds.

Breakage this prevents: on a 96 GB RTX PRO 6000 (94.42 GiB free) `woof check`
refused the full-grid CONUS HRRR recipe by 0.50 GiB because it priced every hourly
boundary interval on the card, while `woof go` holds one.  Nested and split runs
kept the whole schedule until 3.0.20, in the run and in the price.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from woof.ingest.boundary_stream import chained_resident_forcing_slots

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs" / "recipes" / "conus_hrrr_configuration.toml"


def _exp(domains=1, devices_enabled=False):
    return SimpleNamespace(domains=[object()] * domains,
                           devices=SimpleNamespace(enabled=devices_enabled))


def test_every_route_holds_one_slot():
    assert chained_resident_forcing_slots(_exp(), environ={}) == 1
    assert chained_resident_forcing_slots(_exp(), environ={"WOOF_CHAINED_PREP": "0"}) == 1
    assert chained_resident_forcing_slots(_exp(domains=2), environ={}) == 1
    assert chained_resident_forcing_slots(_exp(devices_enabled=True), environ={}) == 1


def test_a_nested_forecasts_price_does_not_grow_with_its_length():
    from dataclasses import replace

    from woof.core.preflight import estimate_experiment
    from woof.experiment import load_experiment

    exp = load_experiment(ROOT / "configs" / "cyclone_nest_slots_12km.toml")
    prices = {hours: estimate_experiment(
        replace(exp, run_seconds=3600.0 * hours),
        forcing_interval_seconds=3600.0).peak_envelope_bytes for hours in (18, 48)}
    assert len(exp.domains) > 1 and prices[18] == prices[48]


def _check(env_extra):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", **env_extra}
    return subprocess.run(
        [sys.executable, "-m", "woof", "check", str(RECIPE), "--devices", "1",
         "--free-gib", "94.42", "--vram-gib", "94.97", "--explain"],
        capture_output=True, text=True, env=env, cwd=ROOT, timeout=300)


def test_check_admits_full_hrrr_on_one_96gb_card_as_go_does():
    chained = _check({})
    assert chained.returncode == 0, chained.stdout + chained.stderr
    assert "fits the 93.92 GiB budget" in chained.stdout
    whole = _check({"WOOF_CHAINED_PREP": "0"})
    assert whole.returncode == 0, whole.stdout + whole.stderr
