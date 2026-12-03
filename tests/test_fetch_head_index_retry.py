"""The byte-range transport's header and index requests are asked again on a new connection.

THE BREAKAGE THIS PREVENTS (WOOF hex start sweep, 25 Nov 2026, gpuwm 2.9.13 on a rented card machine): an HRDPS start fetches GFS's
deep soil (``woof.ingest.deep_soil_donor``) for its seven hours at once through
``tools.download_hrrr_native_subset``. One HEAD answered ``RemoteDisconnected: Remote end closed connection without
response`` on both candidate GFS cycles and the start stopped ("deep soil donor gfs unavailable"), while the objects
answered 200 from the same box a minute later. The byte ranges retried; the HEAD and the ``.idx`` GET did not, and the
kept-alive probe pool's one retry "on a new connection" could take another idle connection the host had closed too.

Every server here is a local socket that drops connections on purpose; nothing reaches the network.
"""

from __future__ import annotations

import http.client
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from woof import fetch_pool, probe_connections
from tools import download_hrrr_native_subset as transport


def _record(sequence: int, variable: str, level: str, size: int) -> tuple[bytes, str]:
    body = b"GRIB" + bytes([sequence]) * (size - 8) + b"7777"
    return body, f"{sequence}:{{offset}}:d=2026112512:{variable}:{level}:anl:"


class _Bucket:
    """One GRIB2 object and its .idx, served with byte ranges; ``drop`` names the requests whose first asking is
    answered by closing the connection without a response (what S3 did), ``silent_close`` closes every connection
    after its answer without saying so (a host's idle timeout)."""

    def __init__(self, *, drop=(), silent_close=False, missing=()):
        records = [_record(1, "TMP", "2 m above ground", 40), _record(2, "TSOIL", "0.1-0.4 m below ground", 64),
                   _record(3, "SOILW", "0.1-0.4 m below ground", 48), _record(4, "UGRD", "10 m above ground", 32)]
        self.payload = b"".join(body for body, _ in records)
        offset, lines = 0, []
        for body, line in records:
            lines.append(line.format(offset=offset))
            offset += len(body)
        self.index = ("\n".join(lines) + "\n").encode("ascii")
        self.wanted = records[1][0] + records[2][0]
        self.drop = set(drop)
        self.missing = set(missing)
        self.asked: list[tuple[str, str]] = []
        self.connections = 0
        bucket = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self):
                super().setup()
                bucket.connections += 1

            def log_message(self, *args):
                pass

            def _kind(self):
                if self.command == "HEAD":
                    return "head"
                if self.path.endswith(".idx"):
                    return "index"
                return "range" if self.headers.get("Range") else "get"

            def _maybe_drop(self) -> bool:
                kind = self._kind()
                bucket.asked.append((kind, self.path))
                if kind in bucket.drop:
                    bucket.drop.discard(kind)
                    self.close_connection = True
                    return True
                return False

            def _send(self, status, body, headers=(), write=True):
                self.send_response(status)
                for key, value in headers:
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if write:
                    self.wfile.write(body)
                if bucket.silent_close:
                    self.close_connection = True

            def do_HEAD(self):
                if self._maybe_drop():
                    return
                if self.path in bucket.missing:
                    self._send(404, b"", write=False)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(bucket.payload)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                if bucket.silent_close:
                    self.close_connection = True

            def do_GET(self):
                if self._maybe_drop():
                    return
                if self.path.endswith(".idx"):
                    self._send(200, bucket.index)
                    return
                first, last = (int(v) for v in self.headers["Range"].split("=", 1)[1].split("-"))
                body = bucket.payload[first:last + 1]
                self._send(206, body, [("Content-Range", f"bytes {first}-{last}/{len(bucket.payload)}")])

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.handle_error = lambda request, address: None  # the dropped connections, on purpose
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def bucket(monkeypatch):
    for name in ("http_proxy", "HTTP_PROXY", "no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    probe_connections.close_idle()
    waits: list[float] = []
    # The retry waits (2, 4, ... s) are recorded, not slept.
    monkeypatch.setattr(fetch_pool, "sleep_unless_stopped", lambda seconds, **_: waits.append(seconds))
    made = []

    def start(**kwargs):
        made.append(_Bucket(**kwargs))
        made[-1].waits = waits
        return made[-1]

    yield start
    probe_connections.close_idle()
    for one in made:
        one.stop()


def test_a_dropped_head_and_a_dropped_index_are_asked_again(bucket):
    host = bucket(drop={"head", "index"})
    url = f"{host.base}/gfs.20261125/12/atmos/gfs.t12z.pgrb2.0p25.f010"
    headers = transport._head(url)
    assert int(headers["content-length"]) == len(host.payload)
    payload, _ = transport._request_bytes(url + ".idx")
    assert payload == host.index
    assert [kind for kind, _ in host.asked] == ["head", "head", "index", "index"]
    assert host.waits == [2.0, 2.0]


def test_a_missing_object_is_not_asked_again(bucket):
    host = bucket(missing={"/gone"})
    with pytest.raises(HTTPError) as caught:
        transport._head(f"{host.base}/gone")
    assert caught.value.code == 404
    assert [kind for kind, _ in host.asked] == ["head"] and host.waits == []


def test_the_retries_end_after_the_shared_attempt_budget(bucket, monkeypatch):
    from woof import fetch_endpoints

    host = bucket()
    host.drop = type("Always", (set,), {"__contains__": lambda self, item: item == "head",
                                         "discard": lambda self, item: None})()
    with pytest.raises((http.client.RemoteDisconnected, ConnectionError)):
        transport._head(f"{host.base}/always-dropped")
    assert len(host.asked) == fetch_endpoints.TRANSIENT_ATTEMPTS
    assert host.waits == [2.0, 4.0, 8.0, 16.0]


def test_the_deep_soil_donor_fetch_survives_one_dropped_connection_of_each_kind(bucket, tmp_path):
    from woof.ingest import deep_soil_donor

    host = bucket(drop={"head", "index", "range"})
    donor = {"source_id": "gfs", "transport": {
        "url": host.base + "/gfs.{cycle:%Y%m%d}/{cycle:%H}/atmos/gfs.t{cycle:%H}z.pgrb2.0p25.f{lead:03d}",
        "index_suffix": ".idx",
        "records": [["TSOIL", "0.1-0.4 m below ground"], ["SOILW", "0.1-0.4 m below ground"]]}}
    path, fetched = deep_soil_donor._fetch(donor, datetime(2026, 11, 25, 12), 10, tmp_path)
    assert path.read_bytes() == host.wanted
    assert fetched["records"] == 2 and fetched["cached"] is False
    kinds = [kind for kind, _ in host.asked]
    assert kinds.count("head") == 2 and kinds.count("index") == 2 and kinds.count("range") == 2


def test_the_probe_pool_retries_a_stale_connection_on_a_new_one(bucket):
    """Two idle connections the host has closed (its idle timeout, both at once): the old retry took the second
    stale one and raised ``RemoteDisconnected``; the retry now opens a new connection."""

    host = bucket(silent_close=True)
    url = f"{host.base}/gfs.t12z.pgrb2.0p25.f003"
    key = probe_connections._key(url)
    for _ in range(2):
        connection = http.client.HTTPConnection("127.0.0.1", host.server.server_address[1], timeout=5)
        connection.request("HEAD", "/prime")
        connection.getresponse().read()
        probe_connections._give_back(key, connection)
    time.sleep(0.2)  # the host has closed both by now
    opened = host.connections
    response = probe_connections.probe_urlopen(Request(url, method="HEAD"), timeout=5)
    assert response.status == 200
    assert host.connections == opened + 1
