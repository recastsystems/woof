"""[devices] hosts (EXPERIMENTAL): the host list, the rank deal, the links and
the host-store windows, without a card.  The cross-host halos and the
forecast itself are proven by tests/test_multihost_gate_gpu.py and the runs in
the record."""
from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import multihost
from woof.core.devices import DeviceOptions


def test_without_hosts_the_split_is_one_machine_and_unchanged():
    options = DeviceOptions(count=2, ids=(0, 0))
    assert options.hosts is None
    assert options.to_mapping() == {"count": 2, "ids": [0, 0]}
    assert "hosts" not in options.to_json()
    assert options.local_ranks() == (0, 1)
    assert options.local_device_ids() == (0, 0)
    assert DeviceOptions.from_mapping({"count": 2}).to_mapping() == {"count": 2}


def test_hosts_deal_ranks_in_order_and_round_trip():
    options = DeviceOptions.from_mapping({"count": 4, "grid": "1x4", "hosts": "a:0-1,b:2+5"})
    assert options.hosts == (("a", (0, 1)), ("b", (2, 5)))
    assert options.device_ids() == (0, 1, 2, 5)
    assert options.host_of_rank() == (0, 0, 1, 1)
    mapping = options.to_mapping()
    assert mapping["hosts"] == "a:0+1,b:2+5"
    assert DeviceOptions.from_mapping(json.loads(json.dumps(mapping))) == options
    assert options.to_json()["experimental"] == "hosts"


def test_a_joined_host_owns_its_own_ranks(monkeypatch):
    options = DeviceOptions(count=4, grid=(2, 2), hosts="a:0-1,b:0-1")
    assert options.local_ranks() == (0, 1)
    monkeypatch.setenv(multihost.ENV_JOIN, json.dumps({"host": 1}))
    assert multihost.host_index() == 1
    assert options.local_ranks() == (2, 3)
    assert options.local_device_ids() == (0, 1)


@pytest.mark.parametrize("table, words", [
    ({"count": 2, "hosts": "a:0-1"}, "names one host"),
    ({"count": 3, "hosts": "a:0,b:0"}, "lists 2 cards but count = 3"),
    ({"count": 2, "hosts": "a:0,b:0", "ids": [0, 0]}, "leave ids out"),
    ({"count": 2, "hosts": "a:0,b:0", "domains": [1]}, "runs one domain"),
    ({"count": 3, "hosts": "a:0+0,b:1"}, "names a card twice"),
    ({"count": 2, "hosts": "a:0,a:1"}, "twice"),
])
def test_hosts_refusals_name_what_they_prevent(table, words):
    with pytest.raises(ValueError, match=words):
        DeviceOptions.from_mapping(table)


def test_restart_maps_to_the_joined_hosts_own_copy(tmp_path):
    run = tmp_path / "run"
    mine = multihost.joined_outdir(run, 1) / "restart" / "ck.nc"
    mine.parent.mkdir(parents=True)
    mine.write_bytes(b"x")
    assert multihost.map_restart(run / "restart" / "ck.nc", 1) == mine
    stamped = multihost.joined_outdir(run, 1) / "gpuwmrst_d01_13_00_00__bbbb.npz"
    stamped.write_bytes(b"x")
    assert multihost.map_restart(run / "gpuwmrst_d01_13_00_00__aaaa.npz", 1) == stamped
    other = tmp_path / "elsewhere" / "ck.nc"
    assert multihost.map_restart(other, 1) == other


def _pair(monkeypatch, tmp_path):
    """A first host and one joined host in this process, linked over loopback."""
    monkeypatch.setenv(multihost.ENV_ADDRESS, "127.0.0.1")
    monkeypatch.setenv("NCCL_HOSTID", "test")   # the launcher sets it; restored after
    hosts = tuple(multihost.parse_hosts("local0:0,local1:0"))
    first = multihost.LaunchSession(hosts, runner_argv=["--outdir", str(tmp_path / "o")],
                                    outdir=tmp_path / "o", timeout=30)
    join = dict(address="127.0.0.1", port=first.rendezvous.port, token=first.token,
                host=1, hosts=multihost.hosts_text(hosts), timeout=30)
    box = {}
    thread = threading.Thread(target=lambda: box.setdefault(
        "joined", multihost.JoinedHost(hosts, join)))
    thread.start()
    first.connect_links()
    thread.join(30)
    return first, box["joined"]


def _both(first, joined, call):
    out = {}
    thread = threading.Thread(target=lambda: out.setdefault(1, call(joined)))
    thread.start()
    out[0] = call(first)
    thread.join(30)
    return out[0], out[1]


def test_allgather_gives_every_host_every_row_in_host_order(monkeypatch, tmp_path):
    first, joined = _pair(monkeypatch, tmp_path)
    try:
        a, b = _both(first, joined, lambda s: s.allgather(
            "ctl", "t", bytes([s.host_index]) * (3 + s.host_index), meta={"h": s.host_index}))
        for rows in (a, b):
            assert [m for m, _ in rows] == [{"h": 0}, {"h": 1}]
            assert [bytes(p) for _, p in rows] == [b"\x00" * 3, b"\x01" * 4]
    finally:
        # The joined side first: a joined host whose first host goes away
        # stops its process (the lifeline), as it should in a run.
        joined.finish()
        first.close()


def test_hosts_at_different_operations_stop_instead_of_mixing(monkeypatch, tmp_path):
    first, joined = _pair(monkeypatch, tmp_path)
    try:
        errors = []

        def call(session):
            try:
                return session.allgather("ctl", "download" if session.host_index else "drain", b"x")
            except multihost.MultiHostError as error:
                errors.append(str(error))
                session.links["ctl"][1].close() if session.host_index == 0 else None
        _both(first, joined, call)
        assert any("left lockstep" in e for e in errors)
    finally:
        # The joined side first: a joined host whose first host goes away
        # stops its process (the lifeline), as it should in a run.
        joined.finish()
        first.close()


def test_store_windows_land_where_the_ranks_wrote_them(monkeypatch, tmp_path):
    """Each host writes its rank's window; after the share both stores are whole."""
    first, joined = _pair(monkeypatch, tmp_path)
    try:
        truth = {"t": np.arange(3 * 6 * 8, dtype=np.float32).reshape(3, 6, 8),
                 "s": np.arange(6 * 9, dtype=np.int32).reshape(6, 9)}

        def window(name, x0, x1):
            item = truth[name].dtype.itemsize
            depth = truth[name].shape[0] if truth[name].ndim == 3 else 1
            return SimpleNamespace(name=name, depth=depth, dst_y=0, height=6,
                                   dst_x=x0 * item, w_bytes=(x1 - x0) * item)

        halves = {0: [window("t", 0, 4), window("s", 0, 5)],
                  1: [window("t", 4, 8), window("s", 5, 9)]}

        def call(session):
            store = {k: np.zeros_like(v) for k, v in truth.items()}
            for copy in halves[session.host_index]:
                region = multihost._region_view(store[copy.name], copy.depth, 0, 6,
                                                copy.dst_x, copy.dst_x + copy.w_bytes)
                region[...] = multihost._region_view(truth[copy.name], copy.depth, 0, 6,
                                                     copy.dst_x, copy.dst_x + copy.w_bytes)
            plan = SimpleNamespace(copies=halves[session.host_index])
            regions = multihost.plan_regions(plan, store)
            multihost.share_store(session, "frame", [(0, regions)], [store])
            return store
        a, b = _both(first, joined, call)
        for store in (a, b):
            for name, value in truth.items():
                assert np.array_equal(store[name], value), name
    finally:
        # The joined side first: a joined host whose first host goes away
        # stops its process (the lifeline), as it should in a run.
        joined.finish()
        first.close()


def test_step_channel_refuses_a_second_thread(monkeypatch, tmp_path):
    first, joined = _pair(monkeypatch, tmp_path)
    try:
        first._step_thread = -1
        with pytest.raises(multihost.MultiHostError, match="another thread"):
            first.allgather("step", "x", b"")
    finally:
        # The joined side first: a joined host whose first host goes away
        # stops its process (the lifeline), as it should in a run.
        joined.finish()
        first.close()


def test_far_rank_shapes_follow_the_slab_plan():
    from tilestream.crosshost import far_arrays
    near = SimpleNamespace(cny=10, cnx=20)
    far = SimpleNamespace(cny=10, cnx=23)
    arrays = {"mass": np.zeros((5, 10, 20), np.float32), "u": np.zeros((5, 10, 21), np.float32),
              "v": np.zeros((10, 11, 20), np.float32), "z": np.zeros(5, np.float32)}
    out = far_arrays(arrays, near, far, list(arrays))
    assert out["mass"].shape == (5, 10, 23)
    assert out["u"].shape == (5, 10, 24)
    assert out["v"].shape == (10, 11, 23)
    assert out["z"] is arrays["z"]


def test_the_first_host_address_follows_an_ssh_alias_and_never_guesses_loopback(monkeypatch):
    """An ssh alias the resolver does not know is resolved as ssh resolves it; no route is refused by name (the
    3.0.15 proof: the fallback was 127.0.1.1, this machine's own host name on Ubuntu)."""
    import subprocess
    from woof.core import multihost

    def shown(argv, **kwargs):
        assert argv[:2] == ["ssh", "-G"]
        hostname = "127.0.0.1" if argv[2] == "alias-of-this-box.invalid" else argv[2]
        return subprocess.CompletedProcess(argv, 0, stdout=f"user testuser\nhostname {hostname}\nport 22\n", stderr="")

    monkeypatch.setattr(multihost.subprocess, "run", shown)
    assert multihost._route_address("alias-of-this-box.invalid") == "127.0.0.1"
    with pytest.raises(multihost.MultiHostError, match=multihost.ENV_ADDRESS):
        multihost._route_address("nowhere.invalid")


def test_ssh_mock_uses_a_synthetic_account():
    """A local login in the saved ssh -G response would ship in the source archive."""
    import inspect

    example = inspect.getsource(test_the_first_host_address_follows_an_ssh_alias_and_never_guesses_loopback)
    assert r"user testuser\nhostname" in example


def _hosts(monkeypatch, tmp_path, count):
    """A first host and ``count - 1`` joined hosts in this process, over loopback."""
    monkeypatch.setenv(multihost.ENV_ADDRESS, "127.0.0.1")
    monkeypatch.setenv("NCCL_HOSTID", "test")   # the launcher sets it; restored after
    hosts = tuple(multihost.parse_hosts(",".join(f"local{i}:0" for i in range(count))))
    first = multihost.LaunchSession(hosts, runner_argv=["--outdir", str(tmp_path / "o")],
                                    outdir=tmp_path / "o", timeout=30)
    box, threads = {}, []
    for host in range(1, count):
        join = dict(address="127.0.0.1", port=first.rendezvous.port, token=first.token,
                    host=host, hosts=multihost.hosts_text(hosts), timeout=30)
        thread = threading.Thread(target=lambda h=host, j=join: box.setdefault(
            h, multihost.JoinedHost(hosts, j)))
        thread.start()
        threads.append(thread)
    first.connect_links()
    for thread in threads:
        thread.join(30)
    return [first] + [box[host] for host in range(1, count)]


def _close(sessions):
    # The joined sides first: a joined host whose first host goes away
    # stops its process (the lifeline), as it should in a run.
    for session in sessions[1:]:
        session.finish()
    sessions[0].close()


_TRUTH = {"t": np.arange(3 * 6 * 8, dtype=np.float32).reshape(3, 6, 8),
          "s": np.arange(6 * 9, dtype=np.int32).reshape(6, 9)}


def _own_windows(host, count):
    """Host ``host``'s columns of every member (a 1 x count split), written
    into a store of zeros; returns (store, writes) as a scatter leaves them."""
    store = {k: np.zeros_like(v) for k, v in _TRUTH.items()}
    regions = []
    for name, value in _TRUTH.items():
        nx, item = value.shape[-1], value.dtype.itemsize
        depth = value.shape[0] if value.ndim == 3 else 1
        x0, x1 = host * nx // count, (host + 1) * nx // count
        region = (name, depth, 0, 6, x0 * item, x1 * item)
        multihost._region_view(store[name], *region[1:])[...] = (
            multihost._region_view(_TRUTH[name], *region[1:]))
        regions.append(region)
    return store, [(0, regions)]


def _whole(store):
    return all(np.array_equal(store[name], value) for name, value in _TRUTH.items())


def test_frame_windows_cross_on_their_own_thread_while_the_caller_steps_on(monkeypatch, tmp_path):
    """The stepping thread queues a frame's share and goes on, before the
    frame's copies have landed and before the other host has reached the
    frame; the frame's reader waits for it, and then both stores are whole.

    THE BREAKAGE THIS PREVENTS: the stepping thread moved every frame's
    windows between hosts itself (38.7 and 42.7 s per hourly frame on 16
    cards on two machines), so the model stood still while each frame
    crossed."""
    sessions = _hosts(monkeypatch, tmp_path, 2)
    try:
        first, joined = sessions
        copies_landed = threading.Event()
        late = {}

        def joined_host():
            time.sleep(0.5)    # the other host reaches the frame later
            store, writes = _own_windows(1, 2)
            share = joined.frame_shares().submit("download-1", lambda: None, writes, [store])
            share.wait()
            late["store"] = store

        thread = threading.Thread(target=joined_host)
        thread.start()
        store, writes = _own_windows(0, 2)
        started = time.perf_counter()
        share = first.frame_shares().submit("download-1", copies_landed.wait, writes, [store])
        queued = time.perf_counter() - started
        assert queued < 0.2, queued
        assert not share.done
        copies_landed.set()
        share.wait()
        thread.join(30)
        assert _whole(store) and _whole(late["store"])
        receipt = first.receipt()
        assert receipt["frame_shares"]["shares"] == 1
        assert receipt["frame_shares"]["bytes_received"] > 0
        assert receipt["exchanges"]["frame"] == 1
        # Nothing of the frame went through the stepping thread's channel.
        assert receipt["exchanges"]["step"] == 0
    finally:
        _close(sessions)


def test_frame_windows_reach_every_host_of_three(monkeypatch, tmp_path):
    """Three hosts: each host's windows reach the other two (the first host
    sends each joined host the windows of the others)."""
    sessions = _hosts(monkeypatch, tmp_path, 3)
    try:
        stores, threads = {}, []

        def share(session):
            store, writes = _own_windows(session.host_index, 3)
            multihost.share_store(session, "download-0", writes, [store], channel="frame")
            stores[session.host_index] = store

        for session in sessions[1:]:
            threads.append(threading.Thread(target=share, args=(session,)))
            threads[-1].start()
        share(sessions[0])
        for thread in threads:
            thread.join(30)
        assert sorted(stores) == [0, 1, 2]
        assert all(_whole(store) for store in stores.values())
    finally:
        _close(sessions)


def test_a_failed_frame_share_stops_its_reader_and_every_later_share(monkeypatch, tmp_path):
    sessions = _hosts(monkeypatch, tmp_path, 2)
    try:
        def broken():
            raise RuntimeError("copy failed")

        for session in sessions:
            store, writes = _own_windows(session.host_index, 2)
            failed = session.frame_shares().submit("download-1", broken, writes, [store])
            with pytest.raises(multihost.MultiHostError, match="copy failed"):
                failed.wait()
            later = session.frame_shares().submit("download-2", lambda: None, writes, [store])
            with pytest.raises(multihost.MultiHostError, match="earlier frame share failed"):
                later.wait()
    finally:
        _close(sessions)


def test_frame_channel_refuses_a_second_thread(monkeypatch, tmp_path):
    sessions = _hosts(monkeypatch, tmp_path, 2)
    try:
        sessions[0]._frame_thread = -1
        with pytest.raises(multihost.MultiHostError, match="another thread"):
            sessions[0].exchange_windows("frame", "x", [], [], lambda row: None)
    finally:
        _close(sessions)
