"""DWD objects move on kept-alive connections, ten in flight, wider on a slow hour, waited out on 429/503.

THE BREAKAGE THIS PREVENTS: a recorded run (26 Nov 2026; ICON-D2 Regional, WOOF-ArWen, 600 x 500 km at
51.0N 9.5E, 3 km, 6 h, a us-east-2 box) spent 15.5 of its 18 minutes fetching.  Its 4,796 objects are one GRIB2
message each, 0.07-0.8 MB; ``woof go`` moved ten at a time, each in its own Rust object-door process
(``fetch._route_stream_downloader``) on a new TCP and TLS connection, so every object paid about 1.2 s before its
first useful byte.  The slow-hour widening never fired: no object reached its 1 MB sample floor.

The fix (the engine fold of the site's 2.9.13 group icon-d2-fetch-2913): opendata.dwd.de's ``host_policy`` row says
``keep_alive``, ``concurrent`` 10 and a ``throttle`` row (429/503: a doubling, jittered 2-60 s wait, up to 600 s per
file), and its widening samples files of 0.5 MB and more.  ``woof go`` moves a ``keep_alive`` host's objects with
the Python transport, whose whole-object GETs stream on kept-alive connections
(:func:`woof.probe_connections.kept_alive_get`, :class:`~woof.probe_connections.StreamedResponse`).  Every other
host keeps its transport exactly as before.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from urllib.request import Request

import pytest

from woof import (fetch, fetch_endpoints, fetch_pool, fetch_routes, probe_connections,
                   rustwx_fetch)
from woof.fetch_endpoints import Endpoint, TransferRefusal

DWD = "opendata.dwd.de"
#: A payload that passes the route's GRIB check (leading magic, end marker).
SMALL = b"GRIB" + bytes(70_000) + b"7777"
#: About the size of an ICON-D2 model level (0.55 MB: over the 0.5 MB floor, under the old 1 MB one).
LEVEL = b"GRIB" + bytes(550_000) + b"7777"
PIECE = 64 * 1024


class _Host:
    """A local HTTP/1.1 server that counts the TCP connections it accepted."""

    def __init__(self, *, statuses=None, slow_s_per_piece=0.2, hold_after=None, hold_until=0):
        self.statuses = {path: list(answers) for path, answers in (statuses or {}).items()}
        self.connections = 0
        self.requests: list[tuple[str, str | None]] = []
        self.active = self.most = self.slow_started = 0
        # Slow answers past the first ``hold_after`` stay open until ``hold_until`` overlap, so the overlap
        # is the client's width and not how quickly a busy machine starts its threads.
        self.overlap = threading.Event()
        self.lock = threading.Lock()
        host = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self):
                super().setup()
                with host.lock:
                    host.connections += 1

            def log_message(self, *args):
                pass

            def do_GET(self):
                with host.lock:
                    host.requests.append((self.path, self.headers.get("Range")))
                    answers = host.statuses.get(self.path)
                    status = answers.pop(0) if answers and len(answers) > 1 else (answers[0] if answers else 200)
                if status != 200:
                    body = b"slow down"
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = LEVEL if self.path.startswith("/slow/") else SMALL
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Last-Modified", "Thu, 26 Nov 2026 07:00:00 GMT")
                self.end_headers()
                if body is SMALL:
                    self.wfile.write(body)
                    return
                with host.lock:
                    host.active += 1
                    host.most = max(host.most, host.active)
                    host.slow_started += 1
                    held = hold_after is not None and host.slow_started > hold_after
                    if host.most >= hold_until:
                        host.overlap.set()
                if held:
                    host.overlap.wait(30)
                try:   # a slow hour: about 0.3 MB/s on every connection, as DWD served on 26 Nov 09:17Z
                    for at in range(0, len(body), PIECE):
                        self.wfile.write(body[at:at + PIECE])
                        time.sleep(slow_s_per_piece)
                finally:
                    with host.lock:
                        host.active -= 1

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        # A client that closes a half-read answer breaks the slow writer's pipe: expected, not a failure.
        self.server.handle_error = lambda *_args: None
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.netloc = f"127.0.0.1:{self.server.server_address[1]}"
        self.base = f"http://{self.netloc}"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


def _clear_caches():
    for cached in (fetch_endpoints.host_caps, fetch_endpoints.throttle_policy, fetch_endpoints.transfer_watch):
        cached.cache_clear()


@pytest.fixture
def served(monkeypatch, tmp_path):
    """Start local hosts; ``dwd=True`` gives one opendata.dwd.de's own host_policy row."""

    for name in ("http_proxy", "HTTP_PROXY", "no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    # Its own box connection slots, so another woof process on the machine cannot narrow the pool.
    monkeypatch.setenv("WOOF_FETCH_CONNECTION_DIR", str(tmp_path / "slots"))
    monkeypatch.delenv("WOOF_FETCH_MAX_CONNECTIONS", raising=False)
    policy = dict(fetch_endpoints._policy())
    monkeypatch.setattr(fetch_endpoints, "_policy", lambda: MappingProxyType(policy))
    _clear_caches()
    probe_connections.close_idle()
    made: list[_Host] = []

    def start(*, dwd: bool = True, **kwargs) -> _Host:
        host = _Host(**kwargs)
        if dwd:
            policy[host.netloc] = policy[DWD]
        made.append(host)
        _clear_caches()
        return host

    yield start
    probe_connections.close_idle()
    for host in made:
        host.stop()
    monkeypatch.undo()
    _clear_caches()


def _get(url, dest):
    return fetch_routes._download_object(url, dest, magic="GRIB")


# --------------------------------------------------------------------------
# The route table's DWD row
# --------------------------------------------------------------------------

def test_dwd_host_row_keeps_connections_alive_caps_ten_and_backs_off():
    _clear_caches()
    row = fetch_endpoints._policy()[DWD]
    assert row["keep_alive"] is True and row["concurrent"] == 10
    assert fetch_endpoints.host_worker_cap(DWD, 24) == 10
    assert fetch_pool.host_worker_cap(DWD, 24) == 10
    watch = fetch_endpoints.transfer_watch(DWD)
    assert (watch.sample, watch.sample_min_bytes, watch.wide_files_in_flight) == (10, 500_000, 24)
    assert watch.wide_below_bytes_per_s == 1_000_000
    throttle = fetch_endpoints.throttle_policy(DWD)
    assert throttle.statuses == (429, 503) and throttle.codes == ()
    assert (throttle.first_wait_s, throttle.max_wait_s, throttle.budget_s) == (2, 60, 600)
    # Doubling from 2 s, capped at 60 s, the upper half drawn at random.
    assert [throttle.wait(n, 1.0) for n in (1, 2, 3, 4, 5, 6, 7)] == [2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0]
    assert [throttle.wait(n, 0.0) for n in (1, 2, 6)] == [1.0, 2.0, 30.0]
    # Only DWD's host is kept alive: every other host keeps its transport exactly as before.
    assert [host for host, raw in fetch_endpoints._policy().items() if raw.get("keep_alive")] == [DWD]
    # The planner's pin is the table as shipped.
    assert fetch_routes.packaged_route_table_sha256() == fetch_routes.ROUTE_TABLE_SHA256


@pytest.mark.parametrize("source", ["icon", "icon-eu", "icon-d2"])
def test_every_dwd_v1_start_moves_from_the_kept_alive_host(source):
    plan = fetch_routes.resolve_request(source, cycle=datetime(2026, 11, 26, 6), hours=6,
                                        now=datetime(2026, 11, 26, 9))
    hosts = {endpoint.host for endpoint in plan.ladder} | {
        fetch_pool.host_key(obj.url) for obj in plan.objects if getattr(obj, "url", None)}
    assert hosts == {DWD}
    assert all(probe_connections.keep_alive_host(host) for host in hosts)
    assert all("/weather/nwp/v1/m/" in endpoint.base for endpoint in plan.ladder)


def test_whole_object_gets_to_a_keep_alive_host_are_streamed(monkeypatch):
    for name in ("https_proxy", "HTTPS_PROXY", "no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    url = f"https://{DWD}/weather/nwp/v1/m/icon-d2/p/T/lvt1/150/lv1/30/r/2026-11-26T06:00/s/PT006H00M.grib2"
    assert probe_connections.kept_alive_get(Request(url))
    # A Range (the rest of a slow file, on purpose on a fresh connection), a HEAD, a body, another host: no.
    assert not probe_connections.kept_alive_get(Request(url, headers={"Range": "bytes=100-"}))
    assert not probe_connections.kept_alive_get(Request(url, method="HEAD"))
    assert not probe_connections.kept_alive_get(Request(url, data=b"x"))
    assert not probe_connections.kept_alive_get(Request("https://noaa-gfs-bdp-pds.s3.amazonaws.com/a.grib2"))
    monkeypatch.setenv("https_proxy", "http://proxy.example:3128")
    assert not probe_connections.kept_alive_get(Request(url))


# --------------------------------------------------------------------------
# A kept-alive GET reuses its connection
# --------------------------------------------------------------------------

def test_kept_alive_gets_reuse_one_connection_and_move_the_same_bytes(served, tmp_path):
    host = served()
    entries = [_get(f"{host.base}/o{i}.grib2", tmp_path / f"o{i}.grib2") for i in range(20)]
    assert [e["bytes"] for e in entries] == [len(SMALL)] * 20
    assert all((tmp_path / f"o{i}.grib2").read_bytes() == SMALL for i in range(20))
    assert host.connections == 1


def test_ten_workers_open_at_most_ten_connections_for_forty_objects(served, tmp_path):
    host = served()
    jobs = [fetch_pool.TransferJob(name=f"o{i}", url=f"{host.base}/o{i}.grib2",
                                   action=lambda i=i: _get(f"{host.base}/o{i}.grib2", tmp_path / f"o{i}.grib2"))
            for i in range(40)]
    entries, receipt = fetch_pool.run_transfers(jobs, workers=24)
    assert len(entries) == 40
    # concurrent 10 holds the host to ten in flight whatever the pool asked for, each on a kept connection:
    # the pool applies the table's cap to the host the table gained here, not a copy taken at import.
    assert receipt["host_caps"] == {host.netloc: 10}
    assert host.connections <= 10


def test_a_host_without_keep_alive_keeps_one_connection_per_object(served, tmp_path):
    host = served(dwd=False)
    for i in range(5):
        _get(f"{host.base}/o{i}.grib2", tmp_path / f"o{i}.grib2")
    assert host.connections == 5


def test_a_body_left_unread_closes_its_connection(served):
    host = served()
    response = probe_connections.probe_urlopen(Request(f"{host.base}/slow/half.grib2"), timeout=10)
    assert isinstance(response, probe_connections.StreamedResponse)
    assert response.read(1000)[:4] == b"GRIB"
    response.close()        # half-read: never asked again on that connection
    whole = probe_connections.probe_urlopen(Request(f"{host.base}/o1.grib2"), timeout=10)
    assert whole.read() == SMALL
    whole.close()
    again = probe_connections.probe_urlopen(Request(f"{host.base}/o2.grib2"), timeout=10)
    assert again.read() == SMALL
    again.close()
    assert host.connections == 2


def test_gpuwm_go_door_sends_a_keep_alive_host_through_the_python_transport(served, tmp_path, monkeypatch):
    host = served()
    other = served(dwd=False)
    door: list[str] = []

    class ObjectDoor(Exception):
        pass

    def object_door(argv, **_kwargs):
        door.append(argv[argv.index("--url") + 1])
        raise ObjectDoor(argv[argv.index("--url") + 1])

    monkeypatch.setattr(rustwx_fetch, "find_fetch_bin", lambda: Path("rw_fetch"))
    monkeypatch.setattr(rustwx_fetch, "_idle_capable", lambda *_a: True)
    monkeypatch.setattr(rustwx_fetch, "_run", object_door)
    monkeypatch.setattr(fetch, "_stream_capable", lambda *_a: True)
    monkeypatch.setattr(fetch, "_stat_identity", lambda path: (str(path),))
    plan = fetch_routes.resolve_request("icon-d2", cycle=datetime(2026, 11, 26, 6), hours=1,
                                        now=datetime(2026, 11, 26, 9))
    download = fetch._route_stream_downloader(plan, SimpleNamespace(fetch_workers=None))
    assert download is not None and download.route_transport
    for i in range(12):
        entry = download(f"{host.base}/o{i}.grib2", tmp_path / f"o{i}.grib2", magic="GRIB")
        assert entry["bytes"] == len(SMALL)
    assert door == [] and host.connections == 1
    # Every other host keeps the object door.
    with pytest.raises(ObjectDoor):
        download(f"{other.base}/x.grib2", tmp_path / "x.grib2", magic="GRIB")
    assert door == [f"{other.base}/x.grib2"]


# --------------------------------------------------------------------------
# Ten in flight, widened to 24 on a slow hour for objects of 0.5 MB and more
# --------------------------------------------------------------------------

def _widening(sample_min_bytes):
    watch = fetch_endpoints.TransferWatch(
        host=DWD, idle_s=20, slow_after_s=6, slow_below_bytes_per_s=200_000, fresh_connections=2,
        wide_files_in_flight=24, wide_below_bytes_per_s=1_000_000, sample=10,
        sample_min_bytes=sample_min_bytes, why="")
    turns = fetch_pool._HostTurns(10, list(range(40)))
    return fetch_pool._Widening(watch, turns, 24), turns


@pytest.mark.parametrize("floor, widens", [(500_000, True), (1_000_000, False)])
def test_slow_model_levels_widen_on_the_half_megabyte_floor(floor, widens):
    widening, _turns = _widening(floor)
    for _ in range(10):     # ten 0.65 MB model levels at 0.3 MB/s each
        widening.landed({"bytes": 650_000}, 650_000 / 300_000)
    assert (widening.widened is not None) is widens
    if widens:
        assert widening.widened["files_in_flight"] == 24 and widening.widened["after_files"] == 10


def test_a_fast_hour_keeps_ten():
    widening, _turns = _widening(500_000)
    for _ in range(30):     # 1.5 MB/s a connection: a normal hour
        widening.landed({"bytes": 650_000}, 650_000 / 1_500_000)
    assert widening.widened is None


def test_a_slow_hour_moves_twenty_four_at_once_end_to_end(served, tmp_path):
    host = served(hold_after=10, hold_until=24)
    jobs = [fetch_pool.TransferJob(name=f"s{i}", url=f"{host.base}/slow/s{i}.grib2",
                                   action=lambda i=i: _get(f"{host.base}/slow/s{i}.grib2",
                                                           tmp_path / f"s{i}.grib2"))
            for i in range(40)]
    entries, receipt = fetch_pool.run_transfers(jobs, workers=10)
    assert len(entries) == 40 and all(e["bytes"] == len(LEVEL) for e in entries)
    widened = receipt["host_widened"][host.netloc]
    assert widened["files_in_flight"] == 24 and widened["after_files"] == 10, receipt
    assert host.most == 24
    assert host.connections <= 24


# --------------------------------------------------------------------------
# 429 / 503: waited out on the doubling back-off, up to 600 s a file
# --------------------------------------------------------------------------

def _ladder(host):
    return (Endpoint(name="dwd", base=host.base, retention_hours=24, why="test"),)


def test_429_and_503_are_waited_out_and_the_file_lands(served, tmp_path):
    host = served(statuses={"/t.grib2": [503, 429, 200]})
    waits: list[float] = []
    lines: list[str] = []
    endpoint, entry = fetch_endpoints.ask_along_ladder(
        _ladder(host), lambda ep: _get(f"{ep.base}/t.grib2", tmp_path / "t.grib2"),
        label="fetch icon-d2", name="t.grib2", progress=lines.append, delay=fetch_routes._retry_delay,
        pause=waits.append, jitter=lambda: 1.0)
    assert entry["bytes"] == len(SMALL) and (tmp_path / "t.grib2").read_bytes() == SMALL
    assert waits == [2.0, 4.0]
    assert any("is throttling this client" in line for line in lines)
    # The short refusals were read, so the same connection carried all three asks.
    assert host.connections == 1 and len(host.requests) == 3


def test_a_host_that_keeps_refusing_is_held_to_six_hundred_seconds(served, tmp_path):
    host = served(statuses={"/t.grib2": [503]})
    waits: list[float] = []
    with pytest.raises(TransferRefusal) as refused:
        fetch_endpoints.ask_along_ladder(
            _ladder(host), lambda ep: _get(f"{ep.base}/t.grib2", tmp_path / "t.grib2"),
            label="fetch icon-d2", name="t.grib2", progress=lambda _line: None,
            delay=fetch_routes._retry_delay, pause=waits.append, jitter=lambda: 1.0)
    assert waits[:6] == [2.0, 4.0, 8.0, 16.0, 32.0, 60.0]
    assert sum(waits) == pytest.approx(600.0)
    assert "600 s the route table allows" in str(refused.value)
    assert len(host.requests) == len(waits) + 1
