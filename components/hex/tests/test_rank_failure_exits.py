"""A rank process whose command fails reports it and exits, so the supervisor stops the other ranks within seconds.

THE BREAKAGE THIS GUARDS (global 10 km L127 tempo_edmf, 8 rank processes on 8 B300 cards, 2026-11-27): rank 6 raised
inside its step 907, sent its error reply and went back to wait for a next command.  Rank 0 was inside the same step,
waiting on halo rounds rank 6 would never send, so it never read the reply; no process had exited, so the supervisor
(woof.hex.rank_processes.RankProcesses._watch) saw nothing, and seven ranks held their cards at full use until the run
was killed by hand.
"""
from __future__ import annotations

import socket
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from woof.hex import rank_processes as rp
from woof.hex.drivers import samehost_rank_group_v841 as group

pytestmark = pytest.mark.skipif(not rp.supported()[0], reason="needs Linux memfd and fd passing")


class _Transport:
    def __init__(self):
        self.aborted = []

    def abort(self, reason):
        self.aborted.append(reason)

    def close(self):
        pass


def _start_worker(monkeypatch, fail_on):
    transport = _Transport()
    ctx = SimpleNamespace(transport=transport, gc=None, frame_sender=None, sync_seconds=0.0, sync_calls=0)
    # The worker imports these from woof.hex.rank_processes when it starts; in a test thread neither may act on
    # the test process (a parent-death signal on pytest itself, a kernel-store environment).
    monkeypatch.setattr(rp, "set_parent_death_signal", lambda: None)
    monkeypatch.setattr(rp, "install_parent_kernel_store", lambda: None)
    monkeypatch.setattr(group, "_child_context", lambda rank, spec, request: ctx)

    def call(ctx, name, kwargs):
        if name == fail_on:
            raise ValueError("WOOF-ArWen NoahMP census/provenance differs from executed layout authority: (test)")
        return {"called": name}

    monkeypatch.setattr(group, "_child_call", call)
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    out_parent, out_child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    spec = '{"step": %d, "output": %d}' % (child.detach(), out_child.detach())
    result = {}
    thread = threading.Thread(target=lambda: result.setdefault("code", group.worker("t", 6, spec)), daemon=True)
    thread.start()
    link = rp.Link(parent, timeout=10.0, name="0-6")
    link.send({"request": True})
    return link, thread, result, transport, out_parent


def test_a_failed_command_replies_with_the_error_and_ends_the_rank(monkeypatch):
    link, thread, result, transport, _out = _start_worker(monkeypatch, "advance")
    link.send(("call", "clock", {}))
    assert link.recv()[0] == "ok"                     # a passing command keeps the rank serving
    began = time.monotonic()
    link.send(("call", "advance", {"step": 907}))
    reply = link.recv()
    assert reply[0] == "error" and "census/provenance differs" in reply[1]
    thread.join(5.0)
    assert not thread.is_alive(), "the failed rank went back to wait for a command instead of exiting"
    assert result["code"] == 1 and time.monotonic() - began < 5.0
    assert link.recv()[0] == "closed"                 # its closing record still reaches rank 0
    assert transport.aborted and "rank 6" in transport.aborted[0]


def test_a_rank_that_exits_with_code_one_stops_its_peers_and_releases_rank0(monkeypatch):
    """The exit is what the supervisor acts on: the other ranks are stopped and the failure callback runs."""
    sleep = [sys.executable, "-c", "import time; time.sleep(60)"]
    fail = [sys.executable, "-c", "import sys, time; time.sleep(0.5); sys.exit(1)"]
    import subprocess

    supervisor = rp.RankProcesses([0, 0, 0], {0: [1, 2], 1: [0, 2], 2: [0, 1]}, module="unused", timeout=5.0, job="t")
    supervisor.rank0_grace = None
    supervisor.processes = {1: subprocess.Popen(fail), 2: subprocess.Popen(sleep)}
    seen = []
    supervisor.on_failure(lambda reason: seen.append((reason, supervisor.processes[2].poll(), time.monotonic())))
    began = time.monotonic()
    for rank, process in supervisor.processes.items():
        watcher = threading.Thread(target=supervisor._watch, args=(rank, process), daemon=True)
        watcher.start()
        supervisor._watchers.append(watcher)
    for watcher in supervisor._watchers:
        watcher.join(15.0)
    assert seen and seen[0][0].startswith("rank 1 process") and "code 1" in seen[0][0]
    assert seen[0][1] is not None                     # the live peer was stopped before rank 0's release
    assert seen[0][2] - began < 10.0
