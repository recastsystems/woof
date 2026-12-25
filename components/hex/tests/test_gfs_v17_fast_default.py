"""Every suite runs the binary32 fast path by default (0.7.15; gfs_v17 since 0.7.6). WOOF_HEX_FAST_DEFAULT=0 returns
every suite to its 0.7.13 default, WOOF_HEX_GFS_V17_FAST_DEFAULT=0 gfs_v17 alone; GPUWM_FWD_SPEED=0 and strict
numerics keep the binary64 lane.

These tests hold the switch logic: what the default sets, what keeps binary64, that both doors call it before
anything reads a switch, and that a fast part a run does not take is named on one printed line. CPU.
"""
from __future__ import annotations

import argparse
import os

import pytest

from woof.hex import device_admission, numerics, turbo_controls
from woof.hex.turbo_controls import (FAST_DEFAULT_MARK, FAST_FRONT_DOOR_MEMBERS, FAST_PART_SWITCHES,
                                    GFS_V17_FAST_DEFAULT_MARK, apply_fast_default, apply_gfs_v17_fast_default,
                                    strict_proof_environment)

SUITES = [None, "hrrrv5", "convection_permitting", "gfs_v17", "arwen_mpas_column", "tempo_edmf"]
WORDS = {"GPUWM_FWD_SPEED": "1", "WOOF_SATMEDMF_FAST_FLOAT": "1", "WOOF_SATMEDMF_SCALAR_PROMOTE": "1",
         "WOOF_SAS_FAST_FLOAT": "1", "WOOF_BINARY32": "1", "WOOF_FAST_DEFAULTS": "1", FAST_DEFAULT_MARK: "1"}


@pytest.fixture
def plain(monkeypatch):
    """A process as a plain run has it: no speed or numerics word (the suite itself runs strict, tests/conftest.py)."""
    for name in [n for n in os.environ if n.startswith(("GPUWM_", "WOOF_", "ARWEN_"))]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(turbo_controls, "_NOT_TAKEN", {})
    yield monkeypatch
    for name in (*WORDS, GFS_V17_FAST_DEFAULT_MARK):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("suite", SUITES)
def test_a_plain_run_of_every_suite_takes_binary32(suite):
    env = {}
    assert apply_fast_default(suite, env) is True
    assert env == {**WORDS, **({GFS_V17_FAST_DEFAULT_MARK: "1"} if suite == "gfs_v17" else {})}
    assert device_admission.admission_suite("gfs_v17", env) == "gfs_v17:binary32"


@pytest.mark.parametrize("suite", SUITES)
def test_a_plain_process_has_every_fast_part_on(plain, suite):
    assert not turbo_controls.fwd_speed_enabled()
    assert apply_fast_default(suite) is True
    assert turbo_controls.fwd_speed_enabled() and turbo_controls.fast_dycore_enabled()
    for check in (turbo_controls.fast_physics_enabled, turbo_controls.fast_native_math_enabled,
                  turbo_controls.fast_gfs_fold_enabled, turbo_controls.moving_budget_gpu_enabled):
        assert check()
    from woof.hex.mpasphys.binary32_source import form
    assert form() == "fast"


@pytest.mark.parametrize("env", [
    {FAST_DEFAULT_MARK: "0"},                       # the one switch back to the 0.7.13 default, for every suite
    {FAST_DEFAULT_MARK: "off"},
    {"GPUWM_FWD_SPEED": "0"},                       # the binary64 lane by the umbrella's own word
    {"WOOF_HEX_NUMERICS": "strict"},               # strict numerics: the proof lane
    {"GPUWM_NUMERICS": "strict"},
    {"GPUWM_WRF_EXACT": "1"},
])
@pytest.mark.parametrize("suite", SUITES)
def test_the_binary64_lane_is_kept_by_the_switch_and_by_strict_numerics(suite, env):
    before = dict(env)
    assert apply_fast_default(suite, env) is False
    assert env == before
    assert device_admission.admission_suite("gfs_v17", env) == "gfs_v17"


def test_the_gfs_v17_switch_holds_off_that_suite_alone():
    env = {GFS_V17_FAST_DEFAULT_MARK: "0", "PATH": "/bin"}
    assert apply_fast_default("gfs_v17", env) is False
    assert turbo_controls.speed_switches_in_force(env) == {GFS_V17_FAST_DEFAULT_MARK: "0"}
    assert apply_fast_default("hrrrv5", env) is True


def test_a_switch_the_user_set_is_never_overridden():
    env = {"WOOF_SAS_FAST_FLOAT": "0", "WOOF_HEX_FAST_NATIVE_MATH": "0"}
    assert apply_fast_default("hrrrv5", env) is True
    assert env["WOOF_SAS_FAST_FLOAT"] == "0" and env["WOOF_HEX_FAST_NATIVE_MATH"] == "0"
    env = {"GPUWM_FWD_SPEED": "1"}
    assert apply_fast_default("hrrrv5", env) is False
    assert FAST_DEFAULT_MARK not in env


def test_the_gfs_v17_name_of_0_7_6_sets_nothing_for_another_suite():
    env = {}
    assert apply_gfs_v17_fast_default("hrrrv5", env) is False and env == {}
    assert apply_gfs_v17_fast_default("gfs_v17", env) is True


@pytest.mark.parametrize("suite", ["hrrrv5", "gfs_v17"])
def test_a_strict_proof_process_starts_without_the_default_switches(suite):
    env = {}
    apply_fast_default(suite, env)
    env["PATH"] = "/bin"
    assert strict_proof_environment(env) == {"PATH": "/bin"}


def test_the_process_default_reads_the_numerics_mode(plain):
    plain.setattr(numerics, "_mode", "strict")
    assert apply_fast_default("hrrrv5") is False
    assert "GPUWM_FWD_SPEED" not in os.environ
    plain.setattr(numerics, "_mode", "fast")
    assert apply_fast_default("hrrrv5") is True
    assert os.environ["GPUWM_FWD_SPEED"] == "1" and os.environ[FAST_DEFAULT_MARK] == "1"


@pytest.mark.parametrize("suite", ["gfs_v17", "hrrrv5", "convection_permitting"])
def test_the_forecast_door_applies_the_default_before_its_run(plain, suite):
    """run_forecast sets the words before training_smooth.run (the history codec, admission and the engine)."""
    from woof.hex import forecast_door, training_smooth
    seen = {}

    def fake_run(arguments, inner):
        seen.update({name: os.environ.get(name) for name in ("GPUWM_FWD_SPEED", FAST_DEFAULT_MARK)})
        return 0

    plain.setattr(training_smooth, "run", fake_run)
    plain.setattr(forecast_door, "write_run_vertical", lambda arguments: None)
    assert forecast_door.run_forecast(argparse.Namespace(physics_suite=suite, out=None)) == 0
    assert seen == {"GPUWM_FWD_SPEED": "1", FAST_DEFAULT_MARK: "1"}


def test_the_global_door_says_binary32_is_the_default_on_its_first_line(plain):
    from woof.hex import global_door
    assert apply_fast_default("gfs_v17") is True
    assert "binary32, the default" in global_door._gfs_v17_precision_words()


def test_a_plan_prices_the_state_the_run_will_take():
    """THE BREAKAGE THIS PREVENTS: a plan process holds no speed word, the door sets them, so a plan that read its own
    environment asked the binary64 lane's memory for a run that takes more."""
    planned = device_admission.planned_fast_memory("hrrrv5", "limited-area", numerics="fast", environ={})
    door = device_admission.fwd_speed_memory_factor("mpas", "hrrrv5", "limited-area", {"GPUWM_FWD_SPEED": "1"})
    assert planned == door and planned[1] is not None
    for numerics_word, env in (("strict", {}), ("fast", {FAST_DEFAULT_MARK: "0"}), ("fast", {"GPUWM_WRF_EXACT": "1"})):
        assert device_admission.planned_fast_memory("hrrrv5", "limited-area", numerics=numerics_word,
                                                    environ=env) == (1.0, None)


def test_a_fast_part_a_run_does_not_take_is_named_once(plain, capsys):
    turbo_controls.fast_part_not_taken("the fast acoustic step", "outside fast mode nothing is owed a line")
    assert capsys.readouterr().err == "" and turbo_controls.fast_parts_not_taken() == {}
    apply_fast_default("hrrrv5")
    for _ in range(3):
        turbo_controls.fast_part_not_taken("the fast acoustic step", "a halo exchanger it does not take")
    assert capsys.readouterr().err == ("fast mode: the fast acoustic step not taken: a halo exchanger it does not "
                                       "take\n")
    assert list(turbo_controls.fast_parts_not_taken()) == ["the fast acoustic step"]


def test_a_part_or_the_default_switched_off_is_said_at_the_door(plain, capsys):
    assert turbo_controls.announce_fast_parts_off() == ()
    plain.setenv(FAST_DEFAULT_MARK, "0")
    assert len(turbo_controls.announce_fast_parts_off()) == 1
    plain.delenv(FAST_DEFAULT_MARK)
    plain.setenv("GPUWM_FWD_SPEED", "1")
    what = {row[0]: row[2] for row in FAST_FRONT_DOOR_MEMBERS}
    for name in FAST_PART_SWITCHES:
        plain.setenv(name, "0")
    assert turbo_controls.announce_fast_parts_off() == tuple(
        f"fast mode: {what[row[0]]} not taken: {row[0]}=0" for row in FAST_FRONT_DOOR_MEMBERS
        if row[0] in FAST_PART_SWITCHES)
    assert capsys.readouterr().err.count("fast mode:") == 1 + len(FAST_PART_SWITCHES)
