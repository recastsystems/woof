"""The CF archive fetch is polite to its server (woof/cf_archive_fetch.py).

THE BREAKAGE THIS PREVENTS (26 Nov 2026): NOAA PSL's THREDDS subset service answered HTTP 429 to every 20CRv3 request
from our addresses for hours after release checks asked it for hundreds of starts at once; each refused file was
retried five times within 80 s, every ensemble member downloaded the same files again, and every 20CRv3 start failed.
These tests run a local server that answers 429 and check: Retry-After is honoured, a refusal holds every caller of
the machine off the host, at most the table's number of requests to one host run at once, one download serves every
caller of the same URL, the rest of an acquisition is not asked once one file is refused for good, and the final
error names the service. No network beyond 127.0.0.1.
"""
from __future__ import annotations

import http.server
import threading
import time
from pathlib import Path

import pytest

from woof import cf_archive_fetch as cf

BODY = b"CDF\x01" + b"\x00" * 2048


class Server:
    """A local archive: ``script`` gives, per request number (from 0), (status, headers, delay seconds)."""

    def __init__(self, script):
        self.script = script
        self.requests: list[tuple[float, str, str]] = []
        self.inflight = 0
        self.most = 0
        self.lock = threading.Lock()
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                with owner.lock:
                    n = len(owner.requests)
                    owner.requests.append((time.time(), self.path, self.headers.get("User-Agent", "")))
                    owner.inflight += 1
                    owner.most = max(owner.most, owner.inflight)
                try:
                    status, headers, delay = owner.script(n, self.path)
                    time.sleep(delay)
                    body = BODY if status == 200 else b"<html>429 Too Many Requests</html>"
                    self.send_response(status)
                    for key, value in headers.items():
                        self.send_header(key, value)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                finally:
                    with owner.lock:
                        owner.inflight -= 1

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}{path}"


@pytest.fixture(autouse=True)
def private_state(tmp_path, monkeypatch):
    monkeypatch.setenv(cf.STATE_ENV, str(tmp_path / "state"))
    monkeypatch.setenv(cf.CACHE_ENV, str(tmp_path / "cache"))
    monkeypatch.setenv("WOOF_FETCH_LOCK_ROOT", str(tmp_path / "locks"))
    monkeypatch.delenv(cf.WAIT_ENV, raising=False)


def policy(**over):
    return {**cf.COURTESY_DEFAULTS, "service": "the test archive", **over}


def test_the_table_row_is_polite_and_the_env_can_stretch_the_budget(monkeypatch):
    p = cf.courtesy("20crv3-cf")
    assert p["max_concurrent"] == 1
    assert min(p["backoff_seconds"]) >= 60 and p["wait_budget_seconds"] >= 600  # minutes, not seconds
    assert "psl.noaa.gov" in p["service"]
    monkeypatch.setenv(cf.WAIT_ENV, "3600")
    assert cf.courtesy("20crv3-cf")["wait_budget_seconds"] == 3600


def test_retry_after_is_honoured_and_held_machine_wide(tmp_path):
    script = lambda n, path: (429, {"Retry-After": "2"}, 0) if n == 0 else (200, {}, 0)
    with Server(script) as server:
        url = server.url("/thredds/ncss/air.2015.nc?var=air")
        cf._download(url, tmp_path / "air.nc", policy(backoff_seconds=[60]))
        times = [t for t, _, _ in server.requests]
    assert len(times) == 2
    assert times[1] - times[0] >= 1.9  # the server's 2 s, not the table's 60 s and not at once
    assert (tmp_path / "air.nc").read_bytes() == BODY
    assert all(agent.startswith("woof/") for _, _, agent in server.requests)


def test_a_refusal_holds_every_caller_off_the_host(tmp_path):
    with Server(lambda n, path: (200, {}, 0)) as server:
        began = time.time()  # before the cooldown starts, so a loaded host cannot shorten what is measured
        cf.mark_cooldown("127.0.0.1", 2.0, 429)
        # The recorded hold ends at least 2 s after `began`, read against that instant: on a loaded Stage 1 host
        # the state file's atomic write alone took 1.84 s, so a wall-clock reading here measured the host.
        assert cf.cooldown_left("127.0.0.1", clock=lambda: began) >= 2.0
        cf._download(server.url("/f.nc"), tmp_path / "f.nc", policy())
        assert server.requests[0][0] - began >= 1.8  # nothing was sent during another caller's cooldown


def test_refused_for_good_names_the_service_and_asks_a_bounded_number_of_times(tmp_path):
    with Server(lambda n, path: (429, {}, 0)) as server:
        with pytest.raises(RuntimeError) as caught:
            cf._download(server.url("/air.2015.nc"), tmp_path / "air.nc",
                         policy(backoff_seconds=[0.5, 1.0], wait_budget_seconds=30))
        asked = len(server.requests)
    text = str(caught.value)
    assert text.startswith("CF archive acquisition failed after bounded retries: the test archive refused it: "
                           "HTTP 429 Too Many Requests 3 times")
    assert "gave no Retry-After" in text and "Try again later" in text
    assert asked == 3  # once, then once after each of the two backoffs: never a burst
    assert not (tmp_path / "air.nc").exists() and not (tmp_path / "air.nc.part").exists()


def test_a_wait_past_the_budget_is_not_waited(tmp_path):
    with Server(lambda n, path: (429, {"Retry-After": "600"}, 0)) as server:
        began = time.time()
        # A 60 s budget and half of it as the bound: a loaded host's cooldown write alone has taken 1.84 s, and
        # a refusal that waits out the budget instead still reads twice the bound.
        with pytest.raises(RuntimeError, match="the service asked for"):
            cf._download(server.url("/a.nc"), tmp_path / "a.nc", policy(wait_budget_seconds=60))
        assert time.time() - began < 30 and len(server.requests) == 1


def test_requests_to_one_host_never_exceed_its_cap(tmp_path):
    with Server(lambda n, path: (200, {}, 0.3)) as server:
        threads = [threading.Thread(target=cf._download, args=(server.url(f"/v{i}.nc"), tmp_path / f"v{i}.nc",
                                                                   policy(max_concurrent=1)))
                   for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(server.requests) == 4 and server.most == 1
    # Each answer waits until two requests are in flight at once: a fixed 0.3 s let a loaded host start the second
    # request after the first had been answered. A cap held to one never gets there; the first wait to give up lets
    # the rest through.
    two = threading.Event()

    def together(n, path):
        if server.inflight >= 2:
            two.set()
        if not two.wait(30):
            two.set()
        return 200, {}, 0

    with Server(together) as server:
        threads = [threading.Thread(target=cf._download, args=(server.url(f"/w{i}.nc"), tmp_path / f"w{i}.nc",
                                                                   policy(max_concurrent=2)))
                   for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert server.most == 2


def test_one_download_serves_every_caller_of_the_same_url(tmp_path):
    with Server(lambda n, path: (200, {}, 0.3)) as server:
        url = server.url("/thredds/ncss/hgt.2015.nc?var=hgt&north=44")
        members = [tmp_path / f"member{i}" / "hgt.2015.nc" for i in range(3)]
        for m in members:
            m.parent.mkdir()
        threads = [threading.Thread(target=cf._fetch, args=(url, m, policy())) for m in members]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert cf._fetch(url, tmp_path / "rerun.nc", policy()) is True  # a rerun asks nobody
        assert len(server.requests) == 1
    assert all(m.read_bytes() == BODY for m in members)


def test_cache_off_downloads_each_time(tmp_path, monkeypatch):
    monkeypatch.setenv(cf.CACHE_ENV, "off")
    with Server(lambda n, path: (200, {}, 0)) as server:
        for i in range(2):
            assert cf._fetch(server.url("/x.nc"), tmp_path / f"x{i}.nc", policy()) is False
        assert len(server.requests) == 2


def test_after_one_file_is_refused_the_rest_are_not_asked(tmp_path):
    # Two workers over 13 files, the archive refusing the third for good: the first refusal is raised and files
    # not yet started are never asked.
    refuse = lambda n, path: (429, {}, 0) if "f2." in path else (200, {}, 0.2)
    with Server(refuse) as server:
        items = [server.url(f"/f{i}.nc") for i in range(13)]

        def transfer(url, stop):
            cf._fetch(url, tmp_path / url.rsplit("/", 1)[-1], policy(backoff_seconds=[0.3], wait_budget_seconds=20),
                      stop=stop)
            return url

        with pytest.raises(RuntimeError, match="HTTP 429"):
            cf.transfer_all(items, transfer, 2)
        asked = {path for _, path, _ in server.requests}
    assert "/f2.nc" in asked
    assert len(asked) <= 5, sorted(asked)  # f0..f2 and at most the two that were in flight



def test_a_refused_file_asks_again_before_any_new_file_starts(tmp_path):
    # 3.0.11 R5 on a loaded node: the refusal's cooldown spanned the other worker's slot poll, that worker took the
    # one slot first and kept it file after file, and all 13 files were asked before the refusal was settled. A slow
    # first file puts the cooldown across that poll here, on any machine.
    def script(n, path):
        if "f2." in path:
            return 429, {}, 0
        return 200, {}, 0.8 if "f0." in path else 0.2

    with Server(script) as server:
        items = [server.url(f"/f{i}.nc") for i in range(13)]

        def transfer(url, stop):
            cf._fetch(url, tmp_path / url.rsplit("/", 1)[-1], policy(backoff_seconds=[0.3], wait_budget_seconds=20),
                      stop=stop)
            return url

        with pytest.raises(RuntimeError, match="HTTP 429"):
            cf.transfer_all(items, transfer, 2)
        order = [path for _, path, _ in server.requests]
    assert order[-2:] == ["/f2.nc", "/f2.nc"], order  # its second ask came next, and nothing after it
    assert order.count("/f2.nc") == 2, order  # files asked before its first ask are the host's scheduling


def test_a_refusal_is_held_before_its_turn_is_freed(tmp_path, monkeypatch):
    # The 3.0.18 cut's Windows partition on a loaded node: the refused file freed its turn first and wrote the hold
    # after it. That write took longer than the hold, so the other worker asked for every remaining file meanwhile.
    # The write is slow here on any machine; from the refusal on, only the refused file may be asked.
    written = cf._json

    def slow(path, document):
        if path.name.endswith(".cooldown.json"):
            time.sleep(1.5)
        return written(path, document)

    monkeypatch.setattr(cf, "_json", slow)
    refuse = lambda n, path: (429, {}, 0) if "f2." in path else (200, {}, 0.05)
    with Server(refuse) as server:
        items = [server.url(f"/f{i}.nc") for i in range(13)]

        def transfer(url, stop):
            cf._fetch(url, tmp_path / url.rsplit("/", 1)[-1], policy(backoff_seconds=[0.3], wait_budget_seconds=20),
                      stop=stop)
            return url

        with pytest.raises(RuntimeError, match="HTTP 429"):
            cf.transfer_all(items, transfer, 2)
        order = [path for _, path, _ in server.requests]
    assert order[order.index("/f2.nc"):] == ["/f2.nc", "/f2.nc"], order


def test_transfer_all_keeps_order_when_everything_arrives():
    assert cf.transfer_all(list(range(6)), lambda item, stop: item * 2, 3) == [0, 2, 4, 6, 8, 10]
