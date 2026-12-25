"""`woof hex tc-verify` stopped with "executable unavailable" beside a woof that downloads the same program."""
import argparse
import subprocess

import pytest

from woof.hex import cli, tc_verify


@pytest.fixture
def no_program(monkeypatch):
    monkeypatch.delenv("WOOF_TC_VERIFY", raising=False)
    monkeypatch.setattr(tc_verify.shutil, "which", lambda name: None)


def _run(*argv):
    parsed = cli.build_parser("tc-verify").parse_args(["tc-verify", *argv])
    return parsed.handler(parsed)


def test_the_program_is_fetched_on_first_use_through_the_engine(no_program, monkeypatch):
    from woof import bridges

    here, ran = [], []
    monkeypatch.setattr(bridges, "find_artifact", lambda env, name, **k: here[0] if here else None)
    monkeypatch.setattr(bridges, "fetch_on_demand", lambda name: here.append("/bridges/" + name) or True)
    monkeypatch.setattr(subprocess, "run", lambda argv, check: ran.append(argv) or argparse.Namespace(returncode=0))
    assert _run("score", "--manifest", "m.json") == 0
    assert ran == [["/bridges/tc-verify", "score", "--manifest", "m.json"]]


def test_without_a_connection_the_message_gives_the_command(no_program, monkeypatch):
    from woof import bridges

    monkeypatch.setattr(bridges, "find_artifact", lambda *a, **k: None)
    monkeypatch.setattr(bridges, "fetch_on_demand", lambda name: False)
    with pytest.raises(ValueError, match="woof fetch-bridges"):
        _run("score")


def test_the_list_holds_what_works_in_every_install(monkeypatch):
    monkeypatch.setattr(cli, "__getattr__", lambda name: None)
    shown = cli.build_parser().format_help()
    listed = shown[:shown.index("Not in the list")]
    assert "oracle-gate" not in listed and "\n    ask " not in listed and ",ask" not in listed
    assert "gate (needs a source checkout)" in " ".join(shown.split())
    assert "\n    global " in listed and "\n    tc-verify " in listed
    for name in ("ask", "oracle-gate"):
        assert name in cli.build_parser()._subparsers._group_actions[0].choices   # each still runs by name


def test_a_checkout_lists_the_gate(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "__getattr__", lambda name: tmp_path)
    assert "\n    oracle-gate " in cli.build_parser().format_help()
