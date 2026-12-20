"""The per-step RUNNING progress beat never makes the stepping thread wait on the disk.

Breakage (HEX-ARWEN-CHAIN-2026-12-18, finding 10): the prepared domain-tree runner wrote ``evidence/progress.json``
from the stepping thread at every root step (482 times in the chain's 12 h 12 km + 3 km West run, RTX 5090), on the
disk the run's own history frames and restart sets keep busy.  py-spy put 104.5 s of a 337.5 s forecast loop in that
write's fsync on gpuwm 3.0.17, and with the fsync dropped, 52.6 s in the rename that replaces the file: the card
idled while the model thread waited.  The tree runner now hands the beat to one writer thread (``_ProgressBeats``),
newest wins; the single-domain runner, which publishes every 60th step, no longer fsyncs it.  A status change
(restoring, compiling, PASS, failure) is still fsynced, and no beat lands after it.
"""

from __future__ import annotations

import ast
import json
import os
import threading
import time
from pathlib import Path

import pytest

import woof.prepared_domain_tree_forecast as tree
import woof.prepared_single_domain_forecast as single
import woof.supervisor as supervisor

ROUTES = (tree, single)


def _count_fsyncs(monkeypatch):
    calls = []
    real = os.fsync

    def counting(fd):
        calls.append(fd)
        return real(fd)

    monkeypatch.setattr(os, "fsync", counting)
    monkeypatch.setattr(supervisor.os, "fsync", counting)
    return calls


@pytest.mark.parametrize("route", ROUTES, ids=lambda module: module.__name__.rsplit(".", 1)[-1])
def test_a_running_beat_is_replaced_without_fsync(tmp_path, monkeypatch, route):
    calls = _count_fsyncs(monkeypatch)
    path = tmp_path / "progress.json"
    route._atomic_json(path, {"status": "RUNNING", "outer_step": 1}, heartbeat=True, durable=False)
    assert json.loads(path.read_text()) == {"outer_step": 1, "status": "RUNNING"}
    assert calls == []
    route._atomic_json(path, {"status": "RUNNING", "outer_step": 2}, heartbeat=True, durable=False)
    assert json.loads(path.read_text())["outer_step"] == 2
    assert not [p for p in tmp_path.iterdir() if p.name != "progress.json"], "a temporary was left behind"


@pytest.mark.parametrize("route", ROUTES, ids=lambda module: module.__name__.rsplit(".", 1)[-1])
def test_a_status_change_is_still_fsynced(tmp_path, monkeypatch, route):
    calls = _count_fsyncs(monkeypatch)
    route._atomic_json(tmp_path / "progress.json", {"status": "PASS"}, heartbeat=True)
    assert calls, "a durable publication must reach the disk"


def test_a_beat_never_waits_for_the_disk(tmp_path, monkeypatch):
    """The stepping thread's beat returns at once while the write is stuck; the newest payload lands after."""
    release = threading.Event()
    real = tree._atomic_json

    def stuck(path, payload, **kwargs):
        release.wait(10)
        return real(path, payload, **kwargs)

    monkeypatch.setattr(tree, "_atomic_json", stuck)
    beats = tree._ProgressBeats(tmp_path / "progress.json")
    started = time.perf_counter()
    for step in range(1, 201):
        beats.beat({"status": "RUNNING", "outer_step": step})
    assert time.perf_counter() - started < 0.5, "a beat waited for the disk"
    release.set()
    beats.close()
    assert json.loads((tmp_path / "progress.json").read_text())["outer_step"] == 200
    assert beats.superseded > 0 and beats.written <= 2 and beats.failed == 0


def test_no_beat_lands_after_close_and_a_failed_write_is_said_once(tmp_path, monkeypatch, capsys):
    beats = tree._ProgressBeats(tmp_path / "progress.json")
    beats.beat({"status": "RUNNING", "outer_step": 1})
    beats.close()
    tree._atomic_json(tmp_path / "progress.json", {"status": "PASS"}, heartbeat=True)
    beats.beat({"status": "RUNNING", "outer_step": 2})
    time.sleep(0.05)
    assert json.loads((tmp_path / "progress.json").read_text()) == {"status": "PASS"}

    def broken(path, payload, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(tree, "_atomic_json", broken)
    failing = tree._ProgressBeats(tmp_path / "other.json")
    for step in range(3):
        failing.beat({"status": "RUNNING", "outer_step": step})
        time.sleep(0.02)
    failing.close()
    assert failing.failed >= 1
    assert capsys.readouterr().err.count("progress beat not written") == 1


def _calls(module, name):
    source = Path(module.__file__).read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            func = node.func
            spelled = (func.id if isinstance(func, ast.Name)
                       else f"{getattr(func.value, 'id', '?')}.{func.attr}" if isinstance(func, ast.Attribute)
                       else None)
            if spelled == name:
                yield node


def _status(call) -> str | None:
    for arg in call.args[1:2]:
        if isinstance(arg, ast.Dict):
            for key, value in zip(arg.keys, arg.values):
                if isinstance(key, ast.Constant) and key.value == "status" and isinstance(value, ast.Constant):
                    return value.value
        if isinstance(arg, ast.Name):
            return "payload:" + arg.id
    return None


def _durable(call) -> bool:
    for keyword in call.keywords:
        if keyword.arg == "durable":
            return not (isinstance(keyword.value, ast.Constant) and keyword.value.value is False)
    return True


def test_the_tree_runner_writes_no_beat_from_the_stepping_thread():
    # _ProgressBeats' own writer (``self.path``) is the one place a beat is written, on its thread.
    direct = [call.lineno for call in _calls(tree, "_atomic_json")
              if _status(call) in ("RUNNING", "payload:payload")
              and not (isinstance(call.args[0], ast.Attribute) and call.args[0].attr == "path")]
    assert not direct, f"RUNNING beats written in place at lines {direct}"
    assert len(list(_calls(tree, "beats.beat"))) >= 2  # the root-step beat and the seam-wait beat
    closes = [call.lineno for call in _calls(tree, "beats.close")]
    passes = [call.lineno for call in _calls(tree, "_atomic_json") if _status(call) == "PASS"]
    assert closes and passes and max(closes) < min(passes), (closes, passes)


def test_the_single_domain_beat_skips_the_fsync_and_no_status_change_does():
    calls = list(_calls(single, "_atomic_json"))
    running = [call for call in calls if _status(call) in ("RUNNING", "payload:payload")]
    assert running, "the per-step RUNNING beat was not found"
    assert all(not _durable(call) for call in running), [call.lineno for call in running if _durable(call)]
    others = [call for call in calls if call not in running and not _durable(call)]
    assert not others, [(call.lineno, _status(call)) for call in others]
