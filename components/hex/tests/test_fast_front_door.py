"""GPUWM_FWD_SPEED is the one switch for the fastest supported configuration (docs/fast-mode.md).

THE GAP THESE HOLD SHUT (0.7.6): the 60 km gfs_v17 fast figures were measured with GPUWM_FWD_SPEED=1 and the
engine's three binary32 GFS column words, which the umbrella did not set, so the umbrella alone was not the measured
configuration. The member list lives in one place (turbo_controls.FAST_FRONT_DOOR_MEMBERS) and in the docs; the
two are checked against each other both ways, and every hex member is checked to follow the umbrella.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from woof.hex import turbo_controls as tc

DOC = Path(__file__).resolve().parents[1] / "docs" / "fast-mode.md"


def _doc_section_switches(heading: str) -> set[str]:
    text = DOC.read_text(encoding="utf-8")
    section = text.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
    return set(re.findall(r"^\| `([A-Z0-9_]+)` \|", section, flags=re.M))


def test_the_member_table_and_the_docs_agree_both_ways():
    code = {row[0] for row in tc.FAST_FRONT_DOOR_MEMBERS}
    assert _doc_section_switches("Members") == code


def test_the_switches_outside_and_the_docs_agree_both_ways():
    code = {row[0] for row in tc.OUTSIDE_FRONT_DOOR}
    assert _doc_section_switches("Not members") == code


def test_every_fast_part_and_engine_word_is_a_member():
    members = {row[0] for row in tc.FAST_FRONT_DOOR_MEMBERS}
    assert set(tc.FAST_PART_SWITCHES) <= members
    assert set(tc.FWD_SPEED_ENGINE_WORDS) <= members
    assert not members & {row[0] for row in tc.OUTSIDE_FRONT_DOOR}


_HEX_MEMBERS = {
    "WOOF_HEX_FAST_DYCORE": lambda: tc.fast_dycore_enabled(),
    "WOOF_HEX_FAST_IO": lambda: tc.fast_io_enabled(),
    "WOOF_HEX_WARM_PARENT_INCLUDES": lambda: tc.warm_parent_includes_enabled(),
    "WOOF_HEX_PREPARE_OVERLAP": lambda: tc.prepare_overlap_enabled(),
    "WOOF_HEX_DEFER_RUC_SYNC": lambda: tc.defer_ruc_sync_enabled(),
    "WOOF_HEX_VALIDATE_CADENCE": lambda: tc.validate_cadence() == 0,
    "WOOF_HEX_FAST_PHYSICS": lambda: tc.fast_physics_enabled(),
    "WOOF_HEX_FAST_NATIVE_MATH": lambda: tc.fast_native_math_enabled(),
    "WOOF_HEX_FAST_GFS_FOLD": lambda: tc.fast_gfs_fold_enabled(),
    "WOOF_HEX_MOVING_BUDGET_GPU": lambda: tc.moving_budget_gpu_enabled(),
}


@pytest.fixture
def clean_env(monkeypatch):
    names = {row[0] for row in tc.FAST_FRONT_DOOR_MEMBERS} | {"GPUWM_FWD_SPEED", "WOOF_HEX_NUMERICS",
                                                              "GPUWM_NUMERICS"}
    for name in names:
        monkeypatch.delenv(name, raising=False)
    # the process's numerics mode is cached once read (woof.hex.numerics._mode); a test earlier in the same worker
    # that chose strict would otherwise make every member refuse the umbrella here (G0 leg B, 7 Dec 2026)
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "_mode", "fast")
    return monkeypatch


def test_every_hex_member_of_the_table_has_a_check_here():
    hex_members = {row[0] for row in tc.FAST_FRONT_DOOR_MEMBERS if row[1] == "woof hex"}
    assert hex_members == set(_HEX_MEMBERS)


@pytest.mark.parametrize("name", sorted(_HEX_MEMBERS))
def test_each_hex_member_follows_the_umbrella(clean_env, name):
    check = _HEX_MEMBERS[name]
    assert not check(), f"{name} is on with no switch set"
    clean_env.setenv("GPUWM_FWD_SPEED", "1")
    assert check(), f"{name} does not follow GPUWM_FWD_SPEED=1"


def test_the_umbrella_sets_the_engine_words_the_user_left_unset(clean_env):
    env = {"GPUWM_FWD_SPEED": "1", "WOOF_SAS_FAST_FLOAT": "0"}
    applied = tc.apply_fwd_speed_engine_words(env)
    assert env["WOOF_SATMEDMF_FAST_FLOAT"] == "1"
    assert env["WOOF_SATMEDMF_SCALAR_PROMOTE"] == "1"
    assert env["WOOF_SAS_FAST_FLOAT"] == "0"          # the user's own word is kept
    assert set(applied) == {"WOOF_SATMEDMF_FAST_FLOAT", "WOOF_SATMEDMF_SCALAR_PROMOTE", "WOOF_BINARY32",
                            "WOOF_FAST_DEFAULTS"}


@pytest.mark.parametrize("env,argv", [
    ({}, ()),
    ({"GPUWM_FWD_SPEED": "0"}, ()),
    ({"GPUWM_FWD_SPEED": "1", "WOOF_HEX_NUMERICS": "strict"}, ()),
    ({"GPUWM_FWD_SPEED": "1"}, ("forecast", "--numerics", "strict")),
    ({"GPUWM_FWD_SPEED": "1"}, ("forecast", "--numerics=strict")),
])
def test_no_engine_word_without_the_umbrella_or_under_strict(env, argv):
    env = dict(env)
    assert tc.apply_fwd_speed_engine_words(env, argv=argv) == ()
    assert not set(tc.FWD_SPEED_ENGINE_WORDS) & set(env)


def test_the_console_door_applies_the_engine_words_before_any_door(clean_env, capsys):
    from woof.hex import cli
    for name in tc.FWD_SPEED_ENGINE_WORDS:
        clean_env.delenv(name, raising=False)
    clean_env.setenv("GPUWM_FWD_SPEED", "1")
    assert cli.main(["version"]) == 0
    import os
    assert all(os.environ.get(name) == "1" for name in tc.FWD_SPEED_ENGINE_WORDS)


def test_a_strict_proof_process_starts_without_the_engine_words():
    env = {"GPUWM_FWD_SPEED": "1", "WOOF_SAS_FAST_FLOAT": "1", "WOOF_SATMEDMF_FAST_FLOAT": "1",
           "WOOF_SATMEDMF_SCALAR_PROMOTE": "1", "PATH": "/bin"}
    assert tc.strict_proof_environment(env) == {"PATH": "/bin"}


def test_a_receipt_records_only_speed_and_numerics_switches():
    env = {"GPUWM_FWD_SPEED": "1", "WOOF_SAS_FAST_FLOAT": "1", "WOOF_HEX_NO_ROLLBACK": "1",
           "GPUWM_HEX_FAST_SOMETHING_NEW": "1", "WOOF_HEX_MYNN_FAST_ARENA_MB": "256", "HOME": "/srv/x",
           "GPUWM_SOME_TOKEN": "secret", "WOOF_HEX_CACHE_ROOT": "/private/path"}
    assert tc.speed_switches_in_force(env) == {
        "GPUWM_FWD_SPEED": "1", "GPUWM_HEX_FAST_SOMETHING_NEW": "1", "WOOF_HEX_MYNN_FAST_ARENA_MB": "256",
        "WOOF_HEX_NO_ROLLBACK": "1", "WOOF_SAS_FAST_FLOAT": "1"}


def test_the_engine_members_follow_the_umbrella(clean_env):
    pool = pytest.importorskip("woof.core.gfs_v17_pool_f32")
    assert not pool.fp32_pool_enabled("fast")
    assert not pool.fast_forward_enabled("fast")
    clean_env.setenv("GPUWM_FWD_SPEED", "1")
    assert pool.fp32_pool_enabled("fast")
    assert pool.fast_forward_enabled("fast")
