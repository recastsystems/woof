"""gfs_v17 runs the binary32 fast path by default (0.7.6); GPUWM_HEX_GFS_V17_FAST_DEFAULT=0, GPUWM_FWD_SPEED=0 or
strict numerics keeps binary64.

Measured before the change: at 60 km from GFS 2026-12-08 12Z the binary64 default and GPUWM_FWD_SPEED=1 with the
three binary32 GFS columns agree to 0.1 K at the hottest land cells. These tests hold the switch logic: what the default sets, what keeps binary64, and
that both doors call it before anything reads a switch. CPU.
"""
from __future__ import annotations

import argparse

import pytest

from woof.hex import device_admission, turbo_controls
from woof.hex.turbo_controls import (FAST_PART_SWITCHES, GFS_V17_FAST_DEFAULT_MARK, apply_gfs_v17_fast_default,
                                    strict_proof_environment)


def test_a_plain_gfs_v17_run_takes_binary32_with_the_three_gfs_columns_and_no_experimental_part():
    env = {}
    assert apply_gfs_v17_fast_default("gfs_v17", env) is True
    assert env == {"GPUWM_FWD_SPEED": "1", "WOOF_SATMEDMF_FAST_FLOAT": "1", "WOOF_SATMEDMF_SCALAR_PROMOTE": "1",
                   "WOOF_SAS_FAST_FLOAT": "1", **{name: "0" for name in FAST_PART_SWITCHES},
                   GFS_V17_FAST_DEFAULT_MARK: "1"}
    assert device_admission.admission_suite("gfs_v17", env) == "gfs_v17:binary32"


@pytest.mark.parametrize("env", [
    {GFS_V17_FAST_DEFAULT_MARK: "0"},               # the documented way back to the 0.7.5 default
    {GFS_V17_FAST_DEFAULT_MARK: "off"},
    {"GPUWM_FWD_SPEED": "0"},                       # the binary64 lane by the umbrella's own word
    {"WOOF_HEX_NUMERICS": "strict"},               # strict numerics: the proof lane
    {"GPUWM_NUMERICS": "strict"},
])
def test_the_binary64_lane_is_kept_by_its_switch_and_by_strict_numerics(env):
    before = dict(env)
    assert apply_gfs_v17_fast_default("gfs_v17", env) is False
    assert env == before
    assert device_admission.admission_suite("gfs_v17", env) == "gfs_v17"


def test_held_off_the_switches_a_run_sees_are_exactly_the_old_default():
    """GPUWM_HEX_GFS_V17_FAST_DEFAULT=0 adds no speed word: the engine and the door read what 0.7.5 read."""
    env = {GFS_V17_FAST_DEFAULT_MARK: "0", "PATH": "/bin"}
    apply_gfs_v17_fast_default("gfs_v17", env)
    assert turbo_controls.speed_switches_in_force(env) == {GFS_V17_FAST_DEFAULT_MARK: "0"}


def test_a_switch_the_user_set_is_never_overridden():
    env = {"WOOF_SAS_FAST_FLOAT": "0", "WOOF_HEX_FAST_NATIVE_MATH": "1"}
    assert apply_gfs_v17_fast_default("gfs_v17", env) is True
    assert env["WOOF_SAS_FAST_FLOAT"] == "0" and env["WOOF_HEX_FAST_NATIVE_MATH"] == "1"
    env = {"GPUWM_FWD_SPEED": "1"}
    assert apply_gfs_v17_fast_default("gfs_v17", env) is False
    assert GFS_V17_FAST_DEFAULT_MARK not in env


@pytest.mark.parametrize("suite", [None, "hrrrv5", "convection_permitting", "arwen_mpas_column", "tempo_edmf"])
def test_other_suites_are_unchanged(suite):
    env = {}
    assert apply_gfs_v17_fast_default(suite, env) is False
    assert env == {}


def test_a_strict_proof_process_starts_without_the_default_switches():
    env = {}
    apply_gfs_v17_fast_default("gfs_v17", env)
    env["PATH"] = "/bin"
    assert strict_proof_environment(env) == {"PATH": "/bin"}


def test_the_process_default_reads_the_numerics_mode(monkeypatch):
    from woof.hex import numerics
    for name in ("GPUWM_FWD_SPEED", "WOOF_HEX_NUMERICS", "GPUWM_NUMERICS", GFS_V17_FAST_DEFAULT_MARK,
                 "WOOF_SATMEDMF_FAST_FLOAT", "WOOF_SATMEDMF_SCALAR_PROMOTE", "WOOF_SAS_FAST_FLOAT",
                 *FAST_PART_SWITCHES):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    assert apply_gfs_v17_fast_default("gfs_v17") is False
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    assert apply_gfs_v17_fast_default("gfs_v17") is True
    import os
    assert os.environ["GPUWM_FWD_SPEED"] == "1" and os.environ[GFS_V17_FAST_DEFAULT_MARK] == "1"


def test_the_forecast_door_applies_the_default_before_its_run(monkeypatch):
    """run_forecast sets the words before training_smooth.run (the history codec, admission and the engine)."""
    from woof.hex import forecast_door, numerics, training_smooth
    for name in ("GPUWM_FWD_SPEED", "WOOF_HEX_NUMERICS", "GPUWM_NUMERICS", GFS_V17_FAST_DEFAULT_MARK):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    seen = {}

    def fake_run(arguments, inner):
        import os
        seen["speed"] = os.environ.get("GPUWM_FWD_SPEED")
        seen["mark"] = os.environ.get(GFS_V17_FAST_DEFAULT_MARK)
        return 0

    monkeypatch.setattr(training_smooth, "run", fake_run)
    monkeypatch.setattr(forecast_door, "write_run_vertical", lambda arguments: None)
    args = argparse.Namespace(physics_suite="gfs_v17", out=None)
    assert forecast_door.run_forecast(args) == 0
    assert seen == {"speed": "1", "mark": "1"}


def test_the_global_door_says_binary32_is_the_default_on_its_first_line(monkeypatch):
    from woof.hex import global_door, numerics
    for name in ("GPUWM_FWD_SPEED", "WOOF_HEX_NUMERICS", "GPUWM_NUMERICS", GFS_V17_FAST_DEFAULT_MARK):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    assert apply_gfs_v17_fast_default("gfs_v17") is True
    assert "binary32, the gfs_v17 default" in global_door._gfs_v17_precision_words()
