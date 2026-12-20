"""Every single-try download of hexcore goes through one transient-failure retry with a length check (woof.hex.net_retry).

THE BREAKAGE (woof hex 0.7.10 release, 17 Dec 2026): a flaky network stopped three release legs at fetches that tried
once.  Those three were fixed where they broke; the other download sites below still tried once, or kept a body that
the connection cut short of its Content-Length.  Each test here serves the site one passing fault (a reset, a 503 or a
body cut in half) and then the whole answer: on the old code the site stops or keeps the cut body; on the new code it
asks again and gets the whole body.  A permanent answer (404) is still taken at once.
"""
from __future__ import annotations

import hashlib
import http.client
import http.server
import io
import socket
import ssl
import tarfile
import threading
import types
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import pytest

from woof.hex import (chem_emissions, global_cycle, hrrr_surface_carry, moving_members, net_retry, preset_prepare,
                     s2s_climatology, s2s_energy, s2s_products, s2s_reference, stochastic_gfs)
from woof.hex.gfs_v17_rows import era5, gefs
from woof.hex.hillclimb import bench_correction
from woof.hex.obs_referee.acquire import ContentAddressedCache

BODY = bytes(range(256)) * 40


class Faulty:
    """A local HTTP server: each path answers its planned faults first ("reset", "503", "short", "404"), then whole."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.plans: dict[str, list[str]] = {}
        self.calls: list[tuple[str, str]] = []
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def answer(self, head):
                path = self.path.split("?", 1)[0]
                owner.calls.append((self.command, path))
                plan = owner.plans.get(path) or []
                what = plan.pop(0) if plan else "ok"
                body = owner.files.get(path)
                if what == "reset":            # the connection closes with no answer
                    self.close_connection = True
                    return
                if body is None or what == "404":
                    self.send_error(404)
                    return
                if what == "503":
                    self.send_error(503)
                    return
                status, part, first = 200, body, 0
                wanted = self.headers.get("Range")
                if wanted:
                    low, high = wanted.split("=", 1)[1].split("-")
                    first, last = int(low), (int(high) if high else len(body) - 1)
                    part, status = body[first:last + 1], 206
                self.send_response(status)
                if wanted:
                    self.send_header("Content-Range", f"bytes {first}-{first + len(part) - 1}/{len(body)}")
                self.send_header("Content-Length", str(len(part)))
                self.send_header("ETag", '"pinned"')
                self.send_header("Connection", "close")
                self.end_headers()
                if not head:
                    self.wfile.write(part[: len(part) // 2] if what == "short" else part)
                    self.wfile.flush()
                self.close_connection = True

            def do_GET(self):
                self.answer(False)

            def do_HEAD(self):
                self.answer(True)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def serve(self, path: str, body: bytes = BODY, plan: list[str] = ()) -> str:
        self.files[path] = body
        self.plans[path] = list(plan)
        return self.base + path

    def count(self, path: str) -> int:
        return sum(1 for _, seen in self.calls if seen == path)


@pytest.fixture(autouse=True)
def no_pause(monkeypatch):
    monkeypatch.setattr(net_retry, "_sleep", lambda seconds: None)


@pytest.fixture
def faulty():
    server = Faulty()
    yield server
    server.server.shutdown()
    server.server.server_close()


# ---- the rule itself --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("error,expected", [
    (urllib.error.HTTPError("u", 503, "busy", {}, None), True),
    (urllib.error.HTTPError("u", 429, "slow down", {}, None), True),
    (urllib.error.HTTPError("u", 404, "missing", {}, None), False),
    (urllib.error.HTTPError("u", 403, "forbidden", {}, None), False),
    (urllib.error.URLError(ConnectionResetError(104, "reset")), True),
    (urllib.error.URLError(socket.gaierror(socket.EAI_AGAIN, "try again")), True),
    (urllib.error.URLError(socket.gaierror(socket.EAI_NONAME, "unknown name")), False),
    (urllib.error.URLError("unknown url type: ftp"), False),
    (urllib.error.URLError(ssl.SSLCertVerificationError("untrusted")), False),
    (http.client.IncompleteRead(b"", 10), True),
    (http.client.RemoteDisconnected("closed"), True),
    (TimeoutError("timed out"), True),
    (FileNotFoundError(2, "no such file"), False),
    (PermissionError(13, "denied"), False),
    (ValueError("not a GRIB"), False),
])
def test_only_a_passing_fault_is_asked_again(error, expected):
    assert net_retry.transient(error) is expected


def test_the_last_failure_is_raised_as_it_came_after_every_try():
    tries = []

    def attempt():
        tries.append(1)
        raise ConnectionResetError(104, "reset")

    with pytest.raises(ConnectionResetError):
        net_retry.retrying(attempt)
    assert len(tries) == net_retry.ATTEMPTS


def test_a_permanent_answer_is_taken_at_once(faulty):
    url = faulty.serve("/gone", plan=["404"])
    with pytest.raises(urllib.error.HTTPError) as caught:
        net_retry.read_url(url, timeout=10)
    assert caught.value.code == 404 and faulty.count("/gone") == 1


# ---- each site ----------------------------------------------------------------------------------------------------

def test_cycle_probe_asks_again_after_a_reset(faulty):
    """global_cycle.head: one reset read as "not posted" passed over a newest cycle posted early."""
    url = faulty.serve("/gfs.t12z.pgrb2.0p25.f000", plan=["reset"])
    assert global_cycle.head(url) is True and faulty.count("/gfs.t12z.pgrb2.0p25.f000") == 2
    assert global_cycle.head(faulty.base + "/not-posted") is False and faulty.count("/not-posted") == 1


def test_s2s_climatology_fetch_takes_no_cut_body(faulty):
    url = faulty.serve("/normals.bin", plan=["short"])
    assert s2s_climatology._fetch(url) == BODY and faulty.count("/normals.bin") == 2
    with pytest.raises(urllib.error.HTTPError):
        s2s_climatology._fetch(faulty.base + "/absent")
    assert faulty.count("/absent") == 1       # a 404 was tried three times before


def test_s2s_energy_probe_asks_again_before_calling_an_object_missing(faulty):
    grib = b"GRIB" + BODY
    url = faulty.serve("/energy.grib2", grib, plan=["503"])
    found = s2s_energy.probe_object({"name": "energy", "urls": [url]})
    assert found["status"] == "available" and found["bytes"] == len(grib) and faulty.count("/energy.grib2") == 2


def test_s2s_fetched_window_climatology_is_whole(faulty, tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_S2S_ERA5_CLIMATOLOGY_URL", faulty.serve("/window.nc", plan=["short"]))
    path, how = s2s_products.climatology_path({"paths": {"work": str(tmp_path)}},
                                              types.SimpleNamespace(climatology=None), {})
    assert how == "ERA5 fetched window climatology" and Path(path).read_bytes() == BODY
    assert not (tmp_path / "era5-window-climatology.part").exists()


def test_s2s_olr_head_asks_again(faulty, tmp_path, monkeypatch):
    class Read(Exception):
        pass

    monkeypatch.setattr(s2s_reference, "OLR", faulty.serve("/olr.day.mean.nc", plan=["503"]))
    (tmp_path / "noaa-interpolated-olr.nc").write_bytes(BODY)      # held whole: only the HEAD is asked

    def transport(*args, **kwargs):
        raise Read
    monkeypatch.setattr(s2s_reference, "transport", transport)
    receipts = {}
    with pytest.raises(Read):
        s2s_reference.read_olr(None, tmp_path, [], [], receipts)
    assert receipts["olr_source"]["bytes"] == len(BODY) and faulty.count("/olr.day.mean.nc") == 2


def test_chemistry_file_is_fetched_again_when_cut(faulty, tmp_path, monkeypatch):
    url = faulty.serve("/dust.nc4", plan=["short"])
    monkeypatch.setattr(chem_emissions, "discover", lambda *a: url)
    receipt = chem_emissions.fetch({"id": "dust"}, 0, tmp_path / "dust.nc4")
    assert (tmp_path / "dust.nc4").read_bytes() == BODY and receipt["bytes"] == len(BODY)
    assert not (tmp_path / "dust.nc4.part").exists() and faulty.count("/dust.nc4") == 2


def test_chemistry_listing_is_asked_again_after_a_reset(monkeypatch):
    tries = []

    def listing(url, timeout):
        tries.append(url)
        if len(tries) == 1:
            raise urllib.error.URLError(ConnectionResetError(104, "Connection reset by peer"))
        return io.BytesIO(b'<a href="GEOS.fp.asm.tavg3_2d_adg_Nx.20261020_0030.V01.nc4">one</a>')
    monkeypatch.setattr(chem_emissions, "urlopen", listing)
    row = chem_emissions.source_row("geos-fp-gocart-dust")
    assert chem_emissions.discover(row, "2026-10-19T23:00:00Z").endswith("20261020_0030.V01.nc4")
    assert len(tries) == 2


def test_preset_asset_is_fetched_again_when_cut(faulty, tmp_path):
    url = faulty.serve("/asset.nc", plan=["short"])
    target = tmp_path / "asset.nc"
    record = preset_prepare.acquire(url, {"bytes": len(BODY), "s3_etag": "pinned"}, target)
    assert target.read_bytes() == BODY and record["file"]["sha256"] == hashlib.sha256(BODY).hexdigest()
    assert not (tmp_path / "asset.nc.partial").exists() and faulty.count("/asset.nc") == 2


def test_gefs_range_is_asked_again_after_a_503(faulty):
    url = faulty.serve("/gefs.pgrb2a", plan=["503"])
    assert gefs._get(url, (100, 199)) == BODY[100:200] and faulty.count("/gefs.pgrb2a") == 2


def test_era5_chunk_is_asked_again_after_a_reset(faulty):
    url = faulty.serve("/soil_type/0.0.0", plan=["reset"])
    assert era5._get(url) == BODY and faulty.count("/soil_type/0.0.0") == 2


def test_ibtracs_file_is_fetched_again_when_cut(faulty, tmp_path, monkeypatch):
    monkeypatch.setattr(moving_members, "IBTRACS_URL", faulty.base + "/ibtracs.{subset}.csv")
    faulty.serve("/ibtracs.NA.csv", plan=["short"])
    seen = []
    monkeypatch.setattr(moving_members, "best_track_from_ibtracs",
                        lambda path, sid: seen.append(Path(path).read_bytes()) or {"name": "X", "rows": []})
    moving_members._best_track({"storm": {"ibtracs_sid": "2024000N00000"}}, tmp_path, "NA", None, lambda text: None)
    assert seen == [BODY] and faulty.count("/ibtracs.NA.csv") == 2


def test_observation_referee_cache_asks_again_after_a_503(faulty, tmp_path):
    url = faulty.serve("/obs.bufr", plan=["503"])
    path = ContentAddressedCache(tmp_path).fetch(url=url, expected_sha256=hashlib.sha256(BODY).hexdigest(),
                                                 online=True)
    assert path.read_bytes() == BODY and faulty.count("/obs.bufr") == 2


def test_hrrr_surface_carry_index_cut_short_is_fetched_again(faulty, tmp_path, monkeypatch):
    """Its three tries caught a reset but not a body cut short (http.client.IncompleteRead)."""
    cycle = "2024052115"
    key = hrrr_surface_carry.SOURCES["hrrr"]["key"](cycle, 0)
    names = [spec[0] for spec in hrrr_surface_carry.SPECS["hrrr"]] + ["LAND"]
    lines = [f"{n + 1}:{10 * n}:d={cycle}:{name}:surface:anl:" for n, name in enumerate(names)]
    lines.append(f"{len(names) + 1}:{10 * len(names)}:d={cycle}:TRAILER:surface:anl:")
    grib = bytes(range(10 * (len(names) + 1)))
    faulty.serve(f"/{key}.idx", ("\n".join(lines) + "\n").encode(), plan=["short"])
    faulty.serve(f"/{key}", grib)
    monkeypatch.setitem(hrrr_surface_carry.SOURCES["hrrr"], "bucket", faulty.base)
    out = hrrr_surface_carry.fetch_records(cycle, 0, tmp_path / "land.grib2")
    assert out.read_bytes() == grib[: 10 * len(names)] and faulty.count(f"/{key}.idx") == 2


def test_stochastic_gfs_ranges_are_asked_again_after_a_reset(faulty, tmp_path, monkeypatch):
    valid = "2024-05-21T12:00:00Z"
    rows = [f"{n + 1}:{100 * n}:d=2024052112:{tag}:{level}:anl:"
            for n, (tag, level, *_rest) in enumerate(stochastic_gfs.SELECTORS.values())]
    rows.append(f"{len(rows) + 1}:{100 * len(rows)}:d=2024052112:TRAILER:surface:anl:")
    faulty.serve("/gfs.f000.idx", ("\n".join(rows) + "\n").encode(), plan=["reset"])
    faulty.serve("/gfs.f000", BODY[:100 * len(rows)])
    real = urllib.request.urlopen

    def local(request, timeout=None):     # the transport takes https only; the test server answers for that host
        return real(urllib.request.Request(request.full_url.replace("https://gfs.test", faulty.base),
                                           headers=dict(request.header_items())), timeout=timeout)
    monkeypatch.setattr(urllib.request, "urlopen", local)
    paths = stochastic_gfs.fetch_ranges("https://gfs.test/gfs.f000", valid, tmp_path, {})
    for n, key in enumerate(stochastic_gfs.SELECTORS):
        assert paths[key].read_bytes() == BODY[100 * n:100 * (n + 1)]
    assert faulty.count("/gfs.f000.idx") == 2


def test_bench_prepbufr_day_is_fetched_again_when_cut(faulty, tmp_path, monkeypatch):
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz") as archive:
        member = tarfile.TarInfo("gdas.t12z.prepbufr.nr")
        member.size = len(BODY)
        archive.addfile(member, io.BytesIO(BODY))
    faulty.serve("/prepbufr.20240521.nr.tar.gz", packed.getvalue(), plan=["short"])
    monkeypatch.setattr(bench_correction, "PREPBUFR_URL", faulty.base + "/prepbufr.{ymd}.nr.tar.gz")
    path = bench_correction.fetch_prepbufr_day(datetime(2024, 5, 21, 12), tmp_path)
    assert path.read_bytes() == packed.getvalue() and faulty.count("/prepbufr.20240521.nr.tar.gz") == 2
