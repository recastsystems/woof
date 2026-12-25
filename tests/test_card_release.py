"""The card is handed back when the model stops, not when the command ends.

Breakage: ``woof go`` hosts the forecast in its own process and kept the
domain's whole pool while the last maps were drawn on the CPU, one to several
minutes a run with the card at 0 % and nothing else able to start on it.
"""
from __future__ import annotations

import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

from woof import card_release


@pytest.fixture(autouse=True)
def _no_queue(monkeypatch):
    for name in ("CARD_QUEUE_GPU_DONE", "CARD_QUEUE_LEASE_PID", "CARD_QUEUE_PHASE",
                 card_release.PREFIX_ENV, *card_release.CPU_ONLY):
        monkeypatch.setenv(name, "set-so-it-is-restored")
        monkeypatch.delenv(name)


class _Pool:
    def __init__(self, held):
        self.held = held

    def total_bytes(self):
        return self.held

    def free_all_blocks(self):
        self.held = 0


def _fake_cupy(held):
    """Two cards, the pool of each, and what an array is."""
    pools, current = [_Pool(b) for b in held], [0]
    touched = []

    class Device:
        def __init__(self, index):
            self.index = index

        def __enter__(self):
            self.before, current[0] = current[0], self.index

        def __exit__(self, *_):
            current[0] = self.before

        def synchronize(self):
            touched.append(self.index)

    return SimpleNamespace(
        ndarray=type("ndarray", (), {}), pools=pools, touched=touched,
        get_default_memory_pool=lambda: pools[current[0]],
        get_default_pinned_memory_pool=lambda: _Pool(0),
        fft=SimpleNamespace(config=SimpleNamespace(
            get_plan_cache=lambda: SimpleNamespace(clear=lambda: None))),
        cuda=SimpleNamespace(Device=Device, is_available=lambda: True,
                             runtime=SimpleNamespace(getDeviceCount=lambda: len(pools))))


def test_every_card_this_run_used_is_freed_and_no_other_is_opened(monkeypatch, capsys):
    cp = _fake_cupy([3 * 2**30, 0])
    monkeypatch.setitem(__import__("sys").modules, "cupy", cp)
    result = card_release.give_back()
    assert result["freed_bytes"] == 3 * 2**30 and result["queue_told"] is False
    assert cp.pools[0].held == 0 and cp.touched == [0]
    assert "card free: 3.0 GiB handed back" in capsys.readouterr().out
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_recorded_step_graphs_go_with_the_domain(monkeypatch):
    """Seen on a 6 h run: twenty recorded Thompson calls held 12 GB after the last step, outside the default pool."""
    import sys

    cp, gone = _fake_cupy([2**30, 0]), []
    monkeypatch.setitem(sys.modules, "cupy", cp)
    note = lambda what: lambda: gone.append((what, list(cp.touched)))  # noqa: E731
    monkeypatch.setitem(sys.modules, "woof.core.rk3_graph", SimpleNamespace(clear_graphs=note("rk3")))
    monkeypatch.setitem(sys.modules, "woof.core.microphysics_aerosol",
                        SimpleNamespace(_MP28_GRAPH=SimpleNamespace(clear=note("thompson"))))
    assert card_release.give_back()["freed_bytes"] == 2**30
    assert gone == [("rk3", [0]), ("thompson", [0])]      # after the card's last work, never during it


def test_the_failed_loops_frames_let_go_of_the_domain(monkeypatch):
    """A failed forecast's traceback holds the loop's locals until it is dropped."""
    import weakref

    class Domain:
        pass

    seen = []

    def loop():
        domain = Domain()
        seen.append(weakref.ref(domain))
        raise FloatingPointError("non-finite")

    try:
        loop()
    except FloatingPointError as failure:
        assert seen[0]() is not None
        card_release.give_back(error=failure)
        assert seen[0]() is None
        assert failure.__traceback__ is not None


def test_a_finished_models_arrays_are_dropped_by_name(monkeypatch):
    cp = _fake_cupy([0])
    monkeypatch.setitem(__import__("sys").modules, "cupy", cp)
    Engine = type("Engine", (), {"__module__": "woof.core.state"})
    Other = type("Other", (), {"__module__": "somewhere.else"})
    state, other = Engine(), Other()
    state.u, state.nx, state.fields = cp.ndarray(), 500, {"t": cp.ndarray(), "n": 3}
    state.tables, state.model, other.kept = [cp.ndarray()], state, cp.ndarray()
    state.other = other
    assert card_release.drop_arrays(state) == 3
    assert (state.u, state.nx, state.fields, state.tables) == (None, 500, {"t": None, "n": 3}, [None])
    assert other.kept is not None


def test_a_queue_with_a_marker_file_is_told_once_by_its_own_command(monkeypatch, tmp_path):
    marker = tmp_path / "done"
    monkeypatch.setenv("CARD_QUEUE_GPU_DONE", str(marker))
    monkeypatch.setenv("CARD_QUEUE_LEASE_PID", "1")
    assert card_release.give_back()["queue_told"] is False and not marker.exists()
    monkeypatch.setenv("CARD_QUEUE_LEASE_PID", str(os.getppid()))
    assert card_release.give_back(declare=False)["queue_told"] is False and not marker.exists()
    assert card_release.give_back()["queue_told"] is True
    assert marker.read_text() == f"{os.getpid()}\n"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


def test_a_queue_with_a_request_file_answers_under_a_sites_own_prefix(monkeypatch, tmp_path):
    request = tmp_path / f"phase-{os.getppid()}-ab12.json"
    monkeypatch.setenv(card_release.PREFIX_ENV, "SITE_")
    monkeypatch.setenv("SITE_PHASE", str(request))

    def queue():
        for _ in range(200):
            if request.exists():
                asked = json.loads(request.read_text())
                request.with_name(request.name + ".ack").write_text(json.dumps({"seq": asked["seq"]}))
                return
            time.sleep(0.02)

    thread = threading.Thread(target=queue)
    thread.start()
    assert card_release.give_back()["queue_told"] is True
    thread.join()
    asked = json.loads(request.read_text())
    assert (asked["phase"], asked["keep_mib"], asked["pid"]) == ("cpu", 0, os.getpid())
