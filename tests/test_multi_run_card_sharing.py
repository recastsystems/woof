"""EXPERIMENTAL [card_sharing] in woof multi-run: counted card lock and MPS.

Breakage the counted lock prevents: two runs that share a card both price
the whole card while each is still preparing (neither has used its memory
yet, so free memory cannot see the other) and run out of card memory.  Each
slot records its priced reservation, and a run is priced against the other
holders' unused reservations.  Without [card_sharing] every path is the
ordinary exclusive lock, unchanged.
"""
from __future__ import annotations

import json
import os
import subprocess
from types import SimpleNamespace

import pytest

import woof.multi_run as multi_run
import woof.supervisor as supervisor
from woof.multi_run import child_environment, load_plan, resolve_devices
from woof.supervisor import (GPU_SLOTS_ENV, GPUAlreadyLockedError, GPUFileLock, GPUIdentity,
                              GPUSlotLock, card_lock, lock_admission_reservation,
                              requested_card_slots)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="counted card lock is POSIX only")


def _inventory():
    return (GPUIdentity("GPU-alpha", "600.00", "card alpha", 0),
            GPUIdentity("GPU-beta", "600.00", "card beta", 1))


def _plan(tmp_path, devices, sharing=None):
    lines = ['schema = "gpuwm.multi-run-plan/v1"', 'summary = "s.json"', 'preflight = "off"']
    if sharing is not None:
        lines += ["[card_sharing]"] + [f"{k} = {json.dumps(v)}" for k, v in sharing.items()]
    for index, device in enumerate(devices):
        suffix = chr(ord("a") + index)
        (tmp_path / f"config_{suffix}.toml").write_text("[experiment]\nname = 'fixture'\n")
        lines += ["", "[[run]]", f'name = "run_{suffix}"', f"device = {device}",
                  f'config = "config_{suffix}.toml"', f'outdir = "out_{suffix}"',
                  f'scratch = "scratch_{suffix}"', f'cache = "cache_{suffix}"']
    path = tmp_path / "plan.toml"
    path.write_text("\n".join(lines) + "\n")
    return load_plan(path)


def test_without_card_sharing_two_runs_on_one_card_are_still_refused(tmp_path):
    plan = _plan(tmp_path, (0, 0))
    assert (plan.runs_per_card, plan.mps) == (1, False)
    with pytest.raises(ValueError, match="unique physical device"):
        resolve_devices(plan, _inventory())


def test_card_sharing_admits_up_to_runs_per_card_and_names_the_next(tmp_path):
    plan = _plan(tmp_path, (0, 0, 1), {"runs_per_card": 2})
    runs = resolve_devices(plan, _inventory())
    assert [run.card_slots for run in runs] == [2, 2, 2]
    shared = [run for run in runs if run.gpu.uuid == "GPU-alpha"]
    assert shared[0].mps_pipe == shared[1].mps_pipe == shared[0].spec.scratch_dir / "cuda-mps"
    assert runs[2].mps_pipe is None  # alone on its card: no MPS daemon for it
    env = child_environment(runs[0], {"PATH": "x"})
    assert env[GPU_SLOTS_ENV] == "2"
    assert env["CUDA_MPS_PIPE_DIRECTORY"].endswith("cuda-mps/pipe")
    (tmp_path / "three").mkdir()
    plan3 = _plan(tmp_path / "three", (0, 0, 0), {"runs_per_card": 2})
    with pytest.raises(ValueError, match="runs_per_card = 2"):
        resolve_devices(plan3, _inventory())


def test_ordinary_plan_child_environment_has_no_sharing_words(tmp_path):
    run = resolve_devices(_plan(tmp_path, (0,)), _inventory())[0]
    env = child_environment(run, {"PATH": "x"})
    assert GPU_SLOTS_ENV not in env and "CUDA_MPS_PIPE_DIRECTORY" not in env


@pytest.mark.parametrize("table, words", [
    ({"runs_per_card": 0}, "whole number"), ({"runs_per_card": 2, "mps": "yes"}, "true or false"),
    ({"bogus": 1}, "unknown keys")])
def test_card_sharing_table_refusals(tmp_path, table, words):
    with pytest.raises(ValueError, match=words):
        _plan(tmp_path, (0,), table)


def test_requested_card_slots_reads_the_switch():
    assert requested_card_slots({}) == 1
    assert requested_card_slots({GPU_SLOTS_ENV: "3"}) == 3
    with pytest.raises(supervisor.SupervisorError):
        requested_card_slots({GPU_SLOTS_ENV: "two"})


def test_card_lock_is_the_ordinary_lock_unless_slots_are_asked(monkeypatch, tmp_path):
    monkeypatch.delenv(GPU_SLOTS_ENV, raising=False)
    assert type(card_lock("GPU-x", path=tmp_path / "l")) is GPUFileLock
    monkeypatch.setenv(GPU_SLOTS_ENV, "2")
    assert type(card_lock("GPU-x", path=tmp_path / "l")) is GPUSlotLock


def test_slot_lock_counts_and_excludes_an_exclusive_run(tmp_path):
    path = tmp_path / "gpu.lock"
    first = GPUSlotLock("GPU-x", slots=2, reservation_bytes=5 << 30, path=path, run_id="a").acquire()
    second = GPUSlotLock("GPU-x", slots=2, reservation_bytes=7 << 30, path=path, run_id="b").acquire()
    assert {first.slot, second.slot} == {0, 1}
    with pytest.raises(GPUAlreadyLockedError, match="all 2 run slots"):
        GPUSlotLock("GPU-x", slots=2, path=path).acquire()
    # An ordinary run is refused while slots are held, as two ordinary runs are.
    with pytest.raises(GPUAlreadyLockedError):
        GPUFileLock("GPU-x", path=path).acquire()
    others = first.others()
    assert [(r["run_id"], r["reservation_bytes"]) for r in others] == [("b", 7 << 30)]
    second.release()
    assert first.others() == []
    first.release()
    ordinary = GPUFileLock("GPU-x", path=path).acquire()
    with pytest.raises(GPUAlreadyLockedError, match="does not share its card"):
        GPUSlotLock("GPU-x", slots=2, path=path).acquire()
    ordinary.release()


def test_admission_prices_the_other_holders_unused_reservations(tmp_path, monkeypatch):
    path = tmp_path / "gpu.lock"
    me = GPUSlotLock("GPU-x", slots=3, reservation_bytes=4 << 30, path=path, run_id="me").acquire()
    other = GPUSlotLock("GPU-x", slots=3, reservation_bytes=10 << 30, path=path, run_id="o").acquire()
    # The other holder's record carries this test's pid; say it holds 3 GiB now.
    monkeypatch.setattr(supervisor, "query_compute_processes", lambda uuid: (
        SimpleNamespace(pid=os.getpid(), used_gpu_memory_mib=3 * 1024),))
    assert lock_admission_reservation(me, 4 << 30) == (4 << 30) + (7 << 30)
    assert lock_admission_reservation(GPUFileLock("GPU-x", path=tmp_path / "o.lock"), 4 << 30) == 4 << 30
    other.release()
    me.release()


def test_mps_daemon_that_never_starts_stops_the_group_by_name(tmp_path):
    plan = _plan(tmp_path, (0, 0), {"runs_per_card": 2})
    runs = resolve_devices(plan, _inventory())

    class Dead:
        def poll(self):
            return 1

        def wait(self, timeout=None):
            return 1

    with pytest.raises(ValueError, match="MPS control daemon .* did not start"):
        multi_run.start_card_mps(runs, popen=lambda *a, **k: Dead(), timeout_s=0.2)


def test_mps_daemon_starts_once_per_shared_card_and_is_quit(tmp_path):
    plan = _plan(tmp_path, (0, 0), {"runs_per_card": 2})
    runs = resolve_devices(plan, _inventory())
    started, quits = [], []

    class Live:
        def __init__(self, command, env, **_):
            started.append((command, env["CUDA_VISIBLE_DEVICES"]))
            (tmp_path / "scratch_a" / "cuda-mps" / "pipe" / "control").touch()
            self.alive = True

        def poll(self):
            return None if self.alive else 0

        def wait(self, timeout=None):
            self.alive = False
            return 0

    daemons = multi_run.start_card_mps(runs, popen=Live)
    assert started == [(["nvidia-cuda-mps-control", "-f"], "GPU-alpha")]
    multi_run.stop_card_mps(daemons, run=lambda command, **kwargs: quits.append(kwargs["input"]))
    assert quits == [b"quit\n"]
