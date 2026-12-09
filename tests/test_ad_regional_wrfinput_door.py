"""The regional adjoint's real-domain door: ``--wrfinput DIR`` on ``woof sensitivity`` and ``woof adjoint-test``.

Breakage this prevents:
- a real-data start folder that the adjoint cannot differentiate (an option
  outside the suite, a nest, a warm start, a folder that is not there) reaching
  the card and running a forward with no derivative, or a restart's state
  being replaced by the cold start without a word: each is refused by name on
  the CPU, before the card is used, and the command exits 2;
- the real domain's name not carrying its folder and spin-up, so the gates'
  reference process (which loads cases.py by path) would build another state
  than the adjoint recorded;
- a built-in case's command changing when the flag is absent;
- the case list in the commands' help drifting from the case table (the help
  once listed four cases while the table had five).
CPU only: the folder reader and the adjoint are stand-ins.
"""
import argparse
import dataclasses
import json
import pathlib
import types

import numpy as np
import pytest

from woof.ad import cli as adcli
from woof.ad.regional import cases as C
from woof.ad.regional.cases import CASES, case_config


def _parser():
    p = argparse.ArgumentParser(prog="woof")
    adcli.register_cli(p.add_subparsers(dest="command"))
    return p


def _run(argv):
    args = _parser().parse_args(argv)
    return args.func(args)


def _stand_in_run(folder, cfg, domains=1, restart=None, feedback=1):
    exp = types.SimpleNamespace(domains=[types.SimpleNamespace(run=cfg)] * domains,
                                start_time="2024-05-21 18:00:00", feedback=feedback)
    return types.SimpleNamespace(directory=folder, experiment=exp, restart_paths=restart)


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "real start"
    d.mkdir()
    return d


@pytest.fixture
def suite_cfg():
    return dataclasses.replace(case_config(CASES["storm32"]), nx=200, ny=200, nz=49)


def _reader(monkeypatch, run):
    import woof.wrfinput_door as door
    calls = []

    def resolve(directory, **kw):
        calls.append(kw)
        return run
    monkeypatch.setattr(door, "resolve_wrfinput_run", resolve)
    return calls


def test_every_case_is_named_in_both_commands_help():
    p = _parser()
    subs = next(a for a in p._actions if isinstance(a, argparse._SubParsersAction))
    for name in ("adjoint-test", "sensitivity"):
        case_help = next(a.help for a in subs.choices[name]._actions if a.dest == "case")
        for case in CASES:
            assert case in case_help, (name, case)
        assert any(a.dest == "wrfinput" for a in subs.choices[name]._actions)


def test_the_real_case_name_carries_its_folder_and_spinup(folder):
    name = C.real_case(folder, 241)
    assert C.parse_real_case(name) == (folder.resolve(), 241)
    assert C.parse_real_case("storm32") is None
    assert str(folder.resolve()) in C.case_note(name) and "241" in C.case_note(name)
    # a Windows drive letter's colon stays in the folder
    assert C.parse_real_case("wrfinput:0:C:/runs/storm200") == (pathlib.Path("C:/runs/storm200"), 0)
    with pytest.raises(ValueError):
        C.parse_real_case("wrfinput:x:/a")
    with pytest.raises(ValueError):
        C.real_case(folder, -1)


def test_the_reference_process_reads_the_same_name(folder):
    from woof.ad.regional import reference
    mod = reference._cases()
    assert mod.parse_real_case(C.real_case(folder, 5)) == (folder.resolve(), 5)


def test_build_case_restores_the_folder_with_its_spinup(monkeypatch, folder):
    seen = []
    monkeypatch.setattr(C, "_build_wrfinput", lambda f, s, o=None: seen.append((f, s, o)) or ("state", "cfg"))
    assert C.build_case(C.real_case(folder, 7)) == ("state", "cfg")
    assert C.build_case(C.real_case(folder, 7), spinup=0)
    assert seen == [(folder.resolve(), 7, None), (folder.resolve(), 0, None)]


@pytest.mark.parametrize("argv,words", [
    (["sensitivity", "storm32", "--wrfinput", "X", "--steps", "1", "--measure", "thp"], "not both"),
    (["sensitivity", "storm32", "--spinup", "3", "--steps", "1", "--measure", "thp"], "--wrfinput only"),
    (["sensitivity", "--steps", "1", "--measure", "thp"], "or --wrfinput DIR"),
    (["adjoint-test", "--spinup", "3", "--kernels"], "--wrfinput only"),
    (["adjoint-test", "--wrfinput", "X", "--kernels"], "belong to the kernel self-test"),
    (["adjoint-test", "storm32", "--wrfinput", "X"], "not both"),
])
def test_usage_is_refused_in_one_line(argv, words, capsys):
    assert _run(argv) == 2
    assert words in capsys.readouterr().out


@pytest.mark.parametrize("command", ["sensitivity", "adjoint-test"])
def test_a_missing_folder_is_refused_by_name(command, tmp_path, capsys):
    extra = ["--steps", "1", "--measure", "thp"] if command == "sensitivity" else []
    assert _run([command, "--wrfinput", str(tmp_path / "nowhere"), *extra]) == 2
    out = capsys.readouterr().out
    assert "nowhere" in out and "no such folder" in out


@pytest.mark.parametrize("option,value", [("bl_pbl_physics", 5), ("mp_physics", 28), ("cu_physics", 1),
                                          ("sf_surface_physics", 3), ("ra_rrtmg_variant", "rrtmg_legacy")])
@pytest.mark.parametrize("command", ["sensitivity", "adjoint-test"])
def test_a_folder_outside_the_suite_is_refused_by_name_before_the_card(monkeypatch, folder, suite_cfg, capsys,
                                                                       command, option, value):
    calls = _reader(monkeypatch, _stand_in_run(folder, dataclasses.replace(suite_cfg, **{option: value})))
    import woof.ad.regional.cases as cases
    monkeypatch.setattr(cases, "_build_wrfinput", lambda *a, **k: pytest.fail("the card was reached"))
    extra = ["--steps", "1", "--measure", "thp"] if command == "sensitivity" else []
    assert _run([command, "--wrfinput", str(folder), *extra]) == 2
    out = capsys.readouterr().out
    assert option in out and "not supported by the regional adjoint" in out
    assert calls == [{"rrtmg_variant": "rte-rrtmgp"}]


@pytest.mark.parametrize("domains,restart,words", [(2, None, "2 domains"), (1, {1: "wrfrst_d01"}, "warm start")])
def test_a_nest_or_a_warm_start_is_refused_by_name(monkeypatch, folder, suite_cfg, capsys, domains, restart, words):
    _reader(monkeypatch, _stand_in_run(folder, suite_cfg, domains, restart))
    assert _run(["sensitivity", "--wrfinput", str(folder), "--steps", "1", "--measure", "thp"]) == 2
    assert words in capsys.readouterr().out


def test_sensitivity_runs_a_real_folder_through_the_door(monkeypatch, folder, suite_cfg, tmp_path, capsys):
    _reader(monkeypatch, _stand_in_run(folder, suite_cfg))
    from woof.ad.regional import door
    seen = {}

    def stand_in(case, steps, measure, *, slots=None, regularisation=None, held=(), checkpoints="card", **_):
        seen.update(case=case, steps=steps, measure=measure, slots=slots, held=held, checkpoints=checkpoints)
        g = np.ones((49, 200, 200))
        return {"meta": {"case": case, "steps": steps, "measure": measure, "J": 1.5, "seconds": 2.0},
                "gradients": {"thp": g}, "start": {"thp": g}}
    monkeypatch.setattr(door, "sensitivity", stand_in)
    out = tmp_path / "sens.npz"
    rc = _run(["sensitivity", "--wrfinput", str(folder), "--spinup", "241", "--steps", "6", "--slots", "2",
               "--measure", "thp:0-9,80-119,80-119", "--out", str(out)])
    assert rc == 0
    printed = capsys.readouterr().out
    assert "real domain 200 x 200 x 49" in printed and "after 241 engine step(s)" in printed
    assert C.parse_real_case(seen["case"]) == (folder.resolve(), 241)
    assert seen["steps"] == 6 and seen["slots"] == 2
    z = np.load(out)
    assert z["g_thp"].shape == (49, 200, 200)
    assert C.parse_real_case(json.loads(str(z["__meta__"]))["case"]) == (folder.resolve(), 241)


def _no_card_needed(monkeypatch):
    """The door's stand-ins run without a card: the card's architecture and the proof check are stood in for too."""
    from woof.ad import kernels
    from woof.ad.regional import session
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_120")
    monkeypatch.setattr(session, "attach", lambda **kw: None)


def test_adjoint_test_runs_the_gates_on_a_real_folder(monkeypatch, folder, suite_cfg, capsys):
    _no_card_needed(monkeypatch)
    _reader(monkeypatch, _stand_in_run(folder, suite_cfg))
    from woof.ad.regional import gates
    seen = {}
    monkeypatch.setattr(gates, "adjoint_test", lambda case, steps, **kw: seen.update(case=case, steps=steps)
                        or {"passed": True})
    monkeypatch.setattr(gates, "summary_lines", lambda r: ["verdict: PASS"])
    assert _run(["adjoint-test", "--wrfinput", str(folder), "--steps", "1", "--directions", "smooth-dyn"]) == 0
    assert C.parse_real_case(seen["case"]) == (folder.resolve(), 0) and seen["steps"] == [1]
    assert "verdict: PASS" in capsys.readouterr().out


def test_a_built_in_case_is_unchanged_without_the_flag(monkeypatch, capsys):
    _no_card_needed(monkeypatch)
    from woof.ad.regional import gates
    seen = {}
    monkeypatch.setattr(gates, "adjoint_test", lambda case, steps, **kw: seen.update(case=case) or {"passed": True})
    monkeypatch.setattr(gates, "summary_lines", lambda r: [])
    assert _run(["adjoint-test", "storm32-msf"]) == 0
    assert seen["case"] == "storm32-msf"


def test_a_one_way_nest_runs_d01_alone_with_one_line(monkeypatch, folder, suite_cfg, capsys):
    from woof.ad.regional import door
    _reader(monkeypatch, _stand_in_run(folder, suite_cfg, 2, None, feedback=0))
    shape = door.check_wrfinput(folder)
    assert shape["nx"] == int(suite_cfg.nx)
    assert "feedback = 0 (one-way nesting)" in capsys.readouterr().err
